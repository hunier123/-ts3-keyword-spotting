"""Build the self-contained GitHub Pages inference demo from the PyTorch checkpoint."""

import json
import shutil
from hashlib import sha256
from pathlib import Path

from torch.nn.utils import fuse_conv_bn_eval

from audio_features import MEL_FILTERS
from keyword_model import load_cpu_model

PROJECT = Path(__file__).resolve().parent
CHECKPOINT = PROJECT / "outputs" / "training" / "full"
WEB = PROJECT / "demo_web"
DESTINATION = PROJECT / "docs"
REPOSITORY = "https://github.com/hunier123/-ts3-keyword-spotting"


def export_model():
    weights = CHECKPOINT / "best_model.pt"
    model, config = load_cpu_model(weights, CHECKPOINT / "model_config.json")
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
    head, main = page.split("  <main>\n", 1)
    _, inference = main.split('<div data-section="inference">', 1)
    head = head.replace('href="/styles.css"', 'href="./styles.css"')
    head = head.replace('  <script src="/workbench.js" defer></script>\n', '')
    head = head.replace('  <script src="/app.js" defer></script>',
                        '  <script src="./browser_model.js" defer></script>\n'
                        '  <script src="./app.js" defer></script>')
    head = head.replace('本地 CPU', '浏览器推理')
    inference = inference.replace("CPU 推理 · 初始完整训练",
                                  "浏览器运行完整训练权重。上传的 WAV 和麦克风音频均在本设备中处理。")
    navigation = f"""    <nav class="workbench-actions" aria-label="课程材料">
      <a href="{REPOSITORY}">项目与复现说明</a>
      <a href="{REPOSITORY}/tree/main/outputs/training/full">训练图表与测试结果</a>
      <a href="{REPOSITORY}/tree/main/outputs/defense">答辩材料</a>
    </nav>
    <p class="inference-model">试跑顺序：点击内置 yes → 开始识别 → go → 开始识别 → yes → 开始识别。也可以使用自己的麦克风。</p>
    <div data-section="inference">"""
    return head + "  <main>\n" + navigation + inference


def main():
    DESTINATION.mkdir(exist_ok=True)
    (DESTINATION / ".nojekyll").touch()
    (DESTINATION / "index.html").write_text(export_html(), encoding="utf-8")
    (DESTINATION / "model.json").write_text(
        json.dumps(export_model(), separators=(",", ":")) + "\n", encoding="utf-8"
    )
    for name in ("app.js", "browser_model.js", "mic-processor.js", "styles.css"):
        shutil.copyfile(WEB / name, DESTINATION / name)
    samples = DESTINATION / "samples"
    samples.mkdir(exist_ok=True)
    for name in ("go.wav", "yes.wav", "other.wav", "ambient.wav", "sources.json"):
        shutil.copyfile(PROJECT / "demo_samples" / name, samples / name)


if __name__ == "__main__":
    main()
