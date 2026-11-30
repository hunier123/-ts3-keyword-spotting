"""Export a small, reproducible subset of the official train and validation features."""

from pathlib import Path

import numpy as np

from speech_data import prepare_cache
from train_ts3 import load_split

ROOT = Path(__file__).resolve().parent


def main():
    cache = prepare_cache(ROOT / "data")
    train, train_labels = load_split(cache, "train", smoke_limit=32)
    validation, validation_labels = load_split(cache, "validation", smoke_limit=16)
    np.savez_compressed(
        ROOT / "demo_samples" / "quick_training_features.npz",
        train_features=train,
        train_labels=train_labels,
        validation_features=validation,
        validation_labels=validation_labels,
    )


if __name__ == "__main__":
    main()
