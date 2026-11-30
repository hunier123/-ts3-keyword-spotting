"""TS-3 测试版自检脚本。

用法（在项目根目录执行）：
    python tools/smoke_check.py             # 常规自检，缺少可选依赖记为 SKIP
    python tools/smoke_check.py --strict    # 缺少可选依赖记为 FAIL

退出码：0 = 全部通过（允许 SKIP）；1 = 存在 FAIL。
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS: list[tuple[str, str, str]] = []


def record(status: str, name: str, detail: str = "") -> None:
    RESULTS.append((status, name, detail))
    suffix = f" — {detail}" if detail else ""
    print(f"[{status:4}] {name}{suffix}")


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_python_version() -> None:
    if sys.version_info >= (3, 9):
        record("PASS", "Python 版本", f"{sys.version.split()[0]}")
    else:
        record("FAIL", "Python 版本", f"{sys.version.split()[0]} < 3.9")


def check_manifest() -> None:
    manifest = ROOT / "tools" / "manifest.sha256"
    if not manifest.is_file():
        record("FAIL", "文件清单", "缺少 tools/manifest.sha256")
        return
    entries: list[tuple[str, str]] = []
    for line in manifest.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            record("FAIL", "文件清单格式", line[:60])
            return
        entries.append((parts[0].lower(), parts[1].strip()))

    missing, changed, total = [], [], 0
    for expected, rel in entries:
        path = ROOT / rel
        if not path.is_file():
            missing.append(rel)
            continue
        total += path.stat().st_size
        if sha256_of(path) != expected:
            changed.append(rel)
    ok = len(entries) - len(missing) - len(changed)
    if missing or changed:
        detail = f"{ok}/{len(entries)} 通过"
        if missing:
            detail += "；缺失 " + ", ".join(missing[:3])
        if changed:
            detail += "；内容变化 " + ", ".join(changed[:3])
        record("FAIL", "文件完整性", detail)
    else:
        record("PASS", "文件完整性", f"{ok}/{len(entries)} 个文件 · {total / 1024:.0f} KB")


def check_dependencies(strict: bool) -> dict[str, bool]:
    modules = {
        "numpy": "numpy",
        "scipy": "scipy.io.wavfile",
        "matplotlib": "matplotlib",
        "torch": "torch",
    }
    available = {}
    for name, dotted in modules.items():
        found = importlib.util.find_spec(dotted.split(".")[0]) is not None
        available[name] = found
        status = "PASS" if found else ("FAIL" if strict else "SKIP")
        record(status, f"依赖 {name}", "已安装" if found else "未安装（pip install -r requirements.txt）")
    return available


def check_model_config() -> None:
    config_path = ROOT / "outputs" / "training" / "full" / "model_config.json"
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        record("FAIL", "模型配置", f"读取失败：{exc}")
        return
    problems = []
    if config.get("architecture") != "keyword_cnn_v1":
        problems.append(f"architecture={config.get('architecture')}")
    if config.get("labels") != ["go", "yes", "unknown", "silence"]:
        problems.append(f"labels={config.get('labels')}")
    thresholds = config.get("thresholds") or {}
    if set(thresholds) != {"go", "yes"}:
        problems.append(f"thresholds={thresholds}")
    if problems:
        record("FAIL", "模型配置", "；".join(problems))
    else:
        record("PASS", "模型配置", f"thr go={thresholds['go']} yes={thresholds['yes']}")


def check_preprocessing_match(available: dict[str, bool], strict: bool) -> None:
    if not (available.get("numpy") and available.get("scipy")):
        record("FAIL" if strict else "SKIP", "预处理参数一致性", "需要 numpy 与 scipy")
        return
    sys.path.insert(0, str(ROOT))
    try:
        from audio_features import PREPROCESSING  # noqa: PLC0415

        config = json.loads(
            (ROOT / "outputs" / "training" / "full" / "model_config.json").read_text(encoding="utf-8")
        )
        if config.get("preprocessing") == PREPROCESSING:
            record("PASS", "预处理参数一致性", "audio_features 与 model_config 一致")
        else:
            record("FAIL", "预处理参数一致性", "audio_features.PREPROCESSING 与 model_config 不一致")
    except Exception as exc:  # noqa: BLE001
        record("FAIL", "预处理参数一致性", f"导入失败：{exc}")


def check_inference(available: dict[str, bool], strict: bool) -> None:
    needed = ("numpy", "scipy", "torch")
    if not all(available.get(name) for name in needed):
        record("FAIL" if strict else "SKIP", "模型推理", "需要 numpy、scipy、torch")
        return
    sys.path.insert(0, str(ROOT))
    try:
        from keyword_model import load_cpu_model, predict_wav  # noqa: PLC0415

        base = ROOT / "outputs" / "training" / "full"
        model, config = load_cpu_model(base / "best_model.pt", base / "model_config.json")
        samples = [
            ("go.wav", "go 样例"),
            ("yes.wav", "yes 样例"),
            ("other.wav", "其他词样例"),
            ("ambient.wav", "背景声样例"),
        ]
        print("       样例        预测    得分    触发")
        consistent = True
        for filename, label in samples:
            result = predict_wav(ROOT / "demo_samples" / filename, model, config)
            trigger = result["trigger"] or "-"
            print(f"       {label:<10} {result['label']:<7} {result['score']:.3f}   {trigger}")
            threshold = config["thresholds"].get(result["label"])
            expected = result["label"] if threshold is not None and result["score"] >= threshold else None
            if expected != result["trigger"]:
                consistent = False
        if consistent:
            record("PASS", "模型推理", "四个样例推理完成，阈值判定自洽")
        else:
            record("FAIL", "模型推理", "阈值判定与 predict_wav 返回不一致")
    except Exception as exc:  # noqa: BLE001
        record("FAIL", "模型推理", f"{type(exc).__name__}: {exc}")


def main() -> int:
    parser = argparse.ArgumentParser(description="TS-3 测试版自检")
    parser.add_argument("--strict", action="store_true", help="缺少可选依赖也视为失败")
    args = parser.parse_args()

    print(f"项目目录: {ROOT}")
    check_python_version()
    check_manifest()
    available = check_dependencies(args.strict)
    check_model_config()
    check_preprocessing_match(available, args.strict)
    check_inference(available, args.strict)

    failed = [item for item in RESULTS if item[0] == "FAIL"]
    skipped = [item for item in RESULTS if item[0] == "SKIP"]
    print("-" * 60)
    print(f"通过 {len(RESULTS) - len(failed) - len(skipped)} · 跳过 {len(skipped)} · 失败 {len(failed)}")
    if failed:
        print("失败项：" + "；".join(name for status, name, _ in RESULTS if status == "FAIL"))
        return 1
    print("自检通过。下一步：python demo.py，然后打开 http://127.0.0.1:8765/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
