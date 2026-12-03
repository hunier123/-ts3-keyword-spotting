"""Build the self-contained GitHub Pages inference demo from the PyTorch checkpoint."""

import json
import shutil
from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from torch.nn.utils import fuse_conv_bn_eval

from audio_features import MEL_FILTERS
from keyword_model import load_cpu_model

PROJECT = Path(__file__).resolve().parent
TRAINING = PROJECT / "outputs" / "training"
WEB = PROJECT / "demo_web"
DESTINATION = PROJECT / "docs"
REPOSITORY = "https://github.com/hunier123/-ts3-keyword-spotting"


def export_model(checkpoint):
    weights = checkpoint / "best_model.pt"
    model, config = load_cpu_model(weights, checkpoint / "model_config.json")
    layers = model.layers

    def serialize_convolution(conv, norm):
        fused = fuse_conv_bn_eval(conv, norm)
        return {
            "kernel": fused.kernel_size[0],
            "padding": fused.padding[0],
            "stride": fused.stride[0],
            "weights": fused.weight.detach().flatten().tolist(),
            "bias": fused.bias.detach().tolist(),
        }

    return {
        "config": config,
        "checkpoint_sha256": sha256(weights.read_bytes()).hexdigest(),
        "filters": [
            [[index, float(value)] for index, value in enumerate(row) if value > 0]
            for row in MEL_FILTERS
        ],
        "convolutions": [serialize_convolution(layers[i], layers[i + 1]) for i in (0, 3, 6)],
        "pool": layers[-3].output_size,
        "classifier": {
            "weights": layers[-1].weight.detach().flatten().tolist(),
            "bias": layers[-1].bias.detach().tolist(),
        },
    }


def export_html():
    page = (WEB / "index.html").read_text(encoding="utf-8")
    page = page.replace('href="/styles.css"', 'href="./styles.css"')
    page = page.replace('src="/workbench.js"', 'src="./workbench.js"')
    page = page.replace('  <script src="/app.js" defer></script>',
                        '  <script src="./browser_model.js" defer></script>\n'
                        '  <script src="./evaluation_import.js" defer></script>\n'
                        '  <script src="./app.js" defer></script>')
    page = page.replace('<body>', '<body data-runtime="pages">').replace('本机 PyTorch</span>', '在线推理</span>')
    page = page.replace('CPU 推理 · 初始完整训练', '浏览器推理 · 初始完整训练')
    page = page.replace('id="native-training-controls"', 'id="native-training-controls" hidden')
    navigation = f"""    <nav class="workbench-actions" aria-label="课程材料">
      <a href="{REPOSITORY}">项目与复现说明</a>
      <a href="{REPOSITORY}/tree/main/outputs/training/full">训练图表与测试结果</a>
      <a href="{REPOSITORY}/tree/main/outputs/defense">答辩材料</a>
    </nav>
"""
    return page.replace('  </main>\n', navigation + '  </main>\n')


def export_training_results():
    runs = {}
    for key, folder, model_name in (("baseline", "full", "model.json"), ("full", "gpu", "model-gpu.json")):
        checkpoint = TRAINING / folder
        assets = DESTINATION / "artifacts" / key
        assets.mkdir(parents=True, exist_ok=True)
        files = ("best_model.pt", "model_config.json", "test_metrics.json", "training_history.json",
                 "cpu_verification.json", "training_curves.png", "confusion_matrix.png")
        for name in files:
            shutil.copyfile(checkpoint / name, assets / name)
        runs[key] = {"files": files}
        for field, name in (("metrics", "test_metrics.json"), ("history", "training_history.json"),
                            ("cpu", "cpu_verification.json")):
            runs[key][field] = json.loads((checkpoint / name).read_text(encoding="utf-8"))
        write_json(DESTINATION / model_name, export_model(checkpoint))
    write_json(DESTINATION / "workbench.json", {"runs": runs, "job": None})


def write_json(path, value):
    path.write_text(json.dumps(value, separators=(",", ":")) + "\n", encoding="utf-8")


def export_windows_bundle():
    files = [
        "setup_training.cmd", "start_demo.cmd", "requirements.txt", "demo.py",
        "demo_workbench.py", "speech_data.py", "train_ts3.py", "keyword_model.py",
        "audio_features.py",
    ]
    files += ["demo_web/" + name for name in (
        "index.html", "app.js", "mic-processor.js", "styles.css", "workbench.js",
    )]
    files += sorted(p.relative_to(PROJECT).as_posix() for p in (PROJECT / "demo_samples").glob("*.wav"))
    files += ["demo_samples/sources.json", "demo_samples/quick_training_features.npz"]
    files += sorted(p.relative_to(PROJECT).as_posix() for p in (TRAINING / "full").iterdir() if p.is_file())
    with ZipFile(DESTINATION / "ts3-windows-training.zip", "w", ZIP_DEFLATED) as bundle:
        for name in files:
            source = PROJECT / name
            member = ZipInfo("TS3-Training/" + name)
            bundle.writestr(member, source.read_bytes(), compress_type=ZIP_DEFLATED)


def main():
    DESTINATION.mkdir(exist_ok=True)
    (DESTINATION / ".nojekyll").touch()
    (DESTINATION / "index.html").write_text(export_html(), encoding="utf-8")
    export_training_results()
    shutil.copyfile(PROJECT / "ts3_training.ipynb", DESTINATION / "training.ipynb")
    for name in ("app.js", "browser_model.js", "evaluation_import.js",
                 "mic-processor.js", "styles.css", "workbench.js"):
        shutil.copyfile(WEB / name, DESTINATION / name)
    shutil.copytree(WEB / "vendor", DESTINATION / "vendor", dirs_exist_ok=True)
    export_windows_bundle()
    for obsolete in ("quick-training.f32", "browser_training.js"):
        (DESTINATION / obsolete).unlink(missing_ok=True)
    samples = DESTINATION / "samples"
    samples.mkdir(exist_ok=True)
    for name in ("go.wav", "yes.wav", "other.wav", "ambient.wav", "go-2.wav", "yes-2.wav", "other-2.wav", "ambient-2.wav", "sources.json"):
        shutil.copyfile(PROJECT / "demo_samples" / name, samples / name)


if __name__ == "__main__":
    main()
