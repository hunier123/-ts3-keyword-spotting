"""Run the best checkpoint on CPU and process WAV files in order."""

import argparse
import json
from pathlib import Path

import torch

from data_loader import PREPROCESSING, log_mel_spectrogram, model_input, prepare_waveform
from model import ARCHITECTURE, KeywordCNN


def load_cpu_model(weights_path, config_path):
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config["architecture"] != ARCHITECTURE or config["preprocessing"] != PREPROCESSING:
        raise ValueError("The model config is incompatible with this inference code")
    model = KeywordCNN(len(config["labels"]))
    model.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
    return model.eval(), config


@torch.inference_mode()
def predict_wav(wav_path, model, config):
    feature = model_input(log_mel_spectrogram(prepare_waveform(wav_path)))
    probabilities = model(torch.from_numpy(feature)[None, None]).softmax(dim=1)[0]
    index = int(probabilities.argmax())
    label = config["labels"][index]
    score = float(probabilities[index])
    threshold = config["thresholds"].get(label)
    return {
        "label": label,
        "score": score,
        "trigger": label if threshold is not None and score >= threshold else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wavs", nargs="+", type=Path)
    parser.add_argument("--model-dir", type=Path, default=Path("outputs/training/full"))
    args = parser.parse_args()

    torch.set_num_threads(2)
    model, config = load_cpu_model(
        args.model_dir / "best_model.pt", args.model_dir / "model_config.json"
    )
    state = "待唤醒"
    for wav in args.wavs:
        prediction = predict_wav(wav, model, config)
        if state == "待唤醒" and prediction["trigger"] == "go":
            state = "已唤醒"
        elif state == "已唤醒" and prediction["trigger"] == "yes":
            state = "已打开识别记录"
        print(f"{wav.name}  {prediction['label']}  {prediction['score']:.1%}  {state}")


if __name__ == "__main__":
    main()
