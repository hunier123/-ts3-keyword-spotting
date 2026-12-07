"""Four-class CNN and portable CPU inference."""

import json

import torch
from torch import nn

from audio_features import PREPROCESSING, log_mel_spectrogram, model_input, prepare_waveform

ARCHITECTURE = "keyword_cnn_v1"


class KeywordCNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(1, 12, 5, stride=2, padding=2, bias=False),
            nn.BatchNorm2d(12),
            nn.ReLU(),
            nn.Conv2d(12, 24, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.ReLU(),
            nn.Conv2d(24, 32, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((2, 4)),
            nn.Flatten(),
            nn.Linear(32 * 2 * 4, num_classes),
        )

    def forward(self, inputs):
        return self.layers(inputs)


SEPARABLE = "keyword_ds_cnn_v1"


def create_model(architecture, num_classes):
    model = KeywordCNN(num_classes)
    if architecture == SEPARABLE:
        for index in (3, 6):
            conv = model.layers[index]
            model.layers[index] = nn.Sequential(
                nn.Conv2d(conv.in_channels, conv.in_channels, 3, stride=2, padding=1,
                          groups=conv.in_channels, bias=False),
                nn.Conv2d(conv.in_channels, conv.out_channels, 1, bias=False),
            )
    elif architecture != ARCHITECTURE:
        raise ValueError(f"Unsupported architecture: {architecture}")
    return model


def architecture_profiles():
    profiles = {}
    for architecture in (ARCHITECTURE, SEPARABLE):
        model = create_model(architecture, 4)
        profiles[architecture] = {
            "summary": str(model.layers),
            "parameters": sum(parameter.numel() for parameter in model.parameters()),
        }
    return profiles


def load_cpu_model(weights_path, config_path):
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config["preprocessing"] != PREPROCESSING:
        raise ValueError("The model config is incompatible with this inference code")
    model = create_model(config["architecture"], len(config["labels"]))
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
        "scores": dict(zip(config["labels"], probabilities.tolist())),
        "trigger": label if threshold is not None and score >= threshold else None,
    }
