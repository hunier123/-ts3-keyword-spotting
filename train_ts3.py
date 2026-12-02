"""Train, calibrate, export, and evaluate a four-class keyword CNN."""

import argparse
import json
import math
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

from audio_features import FEATURE_SHAPE, PREPROCESSING, model_input
from keyword_model import ARCHITECTURE, KeywordCNN, load_cpu_model
from speech_data import DATASET_URL, LABELS, NOISE_FILES, prepare_cache, verify_cache

TARGETS = ("go", "yes")
SEED = 42


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def load_split(cache, split, smoke_limit=None):
    features = np.load(cache / f"{split}_features.npy", mmap_mode="r")
    labels = np.load(cache / f"{split}_labels.npy")
    if smoke_limit is not None:
        rng = np.random.default_rng(SEED)
        candidates = rng.permutation(len(labels))
        selected = np.concatenate([
            candidates[labels[candidates] == label][:smoke_limit] for label in range(len(LABELS))
        ])
        return features[selected], labels[selected]
    return features, labels


def load_smoke_features(path):
    with np.load(path, allow_pickle=False) as pack:
        splits = []
        for split, count in (("train", 32), ("validation", 16)):
            features, labels = pack[f"{split}_features"], pack[f"{split}_labels"]
            expected = (count * len(LABELS), *FEATURE_SHAPE)
            if (features.shape != expected or features.dtype != np.float32 or not np.isfinite(features).all()
                    or labels.shape != (expected[0],) or labels.dtype != np.int64
                    or not np.array_equal(np.sort(labels), np.repeat(np.arange(len(LABELS)), count))):
                raise ValueError(f"Invalid quick-training {split} features or labels")
            splits.append((features, labels))
    return splits


def batches(data, indices, batch_size, device):
    features, labels = data
    for start in range(0, len(indices), batch_size):
        selection = indices[start:start + batch_size]
        inputs = torch.from_numpy(model_input(features[selection]))[:, None]
        targets = torch.from_numpy(labels[selection])
        yield inputs.to(device), targets.to(device)


@torch.inference_mode()
def evaluate(model, data, criterion, batch_size, device):
    model.eval()
    predictions = []
    running_loss = 0.0
    loss_weight = 0.0
    for inputs, targets in batches(data, np.arange(len(data[1])), batch_size, device):
        logits = model(inputs)
        running_loss += criterion(logits, targets).item()
        loss_weight += float(criterion.weight[targets].sum())
        predictions.append(logits.softmax(dim=1).cpu().numpy())
    return np.concatenate(predictions), running_loss / loss_weight


def confusion_matrix(truth, probabilities):
    encoded = len(LABELS) * truth + probabilities.argmax(axis=1)
    return np.bincount(encoded, minlength=len(LABELS) ** 2).reshape(len(LABELS), -1)


def macro_recall(matrix):
    return float(np.mean(np.diag(matrix) / matrix.sum(axis=1)))


def mask_training_batch(inputs, rng):
    # Each batch uses one random mask per axis. Zero is the normalized floor.
    for axis, maximum in ((2, 6), (3, 10)):
        width = int(rng.integers(maximum + 1))
        start = int(rng.integers(inputs.shape[axis] - width + 1))
        inputs.narrow(axis, start, width).zero_()


def fit(model, train, validation, criterion, epochs, batch_size, device, learning_rate=0.002,
        augment=False):
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    rng = np.random.default_rng(SEED)
    mask_rng = np.random.default_rng(SEED + 1)
    best_score = (-1.0, -np.inf)
    history = []
    for epoch in range(1, epochs + 1):
        started = time.perf_counter()
        model.train()
        loss_sum = torch.zeros((), device=device)
        weight_sum = torch.zeros((), device=device)
        for inputs, targets in batches(train, rng.permutation(len(train[1])), batch_size, device):
            if augment:
                mask_training_batch(inputs, mask_rng)
            optimizer.zero_grad(set_to_none=True)
            weights = criterion.weight[targets].sum()
            batch_loss = criterion(model(inputs), targets)
            (batch_loss / weights).backward()
            optimizer.step()
            loss_sum += batch_loss.detach()
            weight_sum += weights
        scheduler.step()
        probabilities, validation_loss = evaluate(model, validation, criterion, batch_size, device)
        matrix = confusion_matrix(validation[1], probabilities)
        score = macro_recall(matrix)
        row = {
            "epoch": epoch,
            "train_loss": float(loss_sum / weight_sum),
            "validation_loss": validation_loss,
            "validation_macro_recall": score,
            "validation_accuracy": float(np.trace(matrix) / matrix.sum()),
        }
        history.append(row)
        if (score, -validation_loss) > best_score:
            best_score = (score, -validation_loss)
            best_epoch = epoch
            best_weights = {key: tensor.detach().cpu().clone() for key, tensor in model.state_dict().items()}
        elapsed = time.perf_counter() - started
        print(f"Epoch {epoch}/{epochs} | train loss {row['train_loss']:.4f} | "
              f"validation loss {validation_loss:.4f} | accuracy {row['validation_accuracy']:.2%} | "
              f"macro recall {score:.2%} | {elapsed:.1f}s",
              flush=True)
    model.load_state_dict(best_weights)
    return best_weights, best_epoch, history


def triggered(probabilities, index, threshold):
    return (probabilities.argmax(axis=1) == index) & (probabilities[:, index] >= threshold)


def choose_thresholds(truth, probabilities):
    thresholds = {}
    for label in TARGETS:
        index = LABELS.index(label)
        positive = truth == index

        def score(threshold):
            fired = triggered(probabilities, index, threshold)
            recall = fired[positive].mean()
            false_rate = fired[~positive].mean()
            return (recall - false_rate, -false_rate, threshold)

        thresholds[label] = float(max(np.linspace(0, 1, 101), key=score))
    return thresholds


def rate(events, eligible):
    count = int(np.count_nonzero(events & eligible))
    total = int(np.count_nonzero(eligible))
    return {"count": count, "total": total, "rate": count / total}


def test_metrics(truth, probabilities, thresholds):
    go_true = truth == LABELS.index("go")
    yes_true = truth == LABELS.index("yes")
    go_fired = triggered(probabilities, LABELS.index("go"), thresholds["go"])
    yes_fired = triggered(probabilities, LABELS.index("yes"), thresholds["yes"])
    return {
        "go_miss_rate": rate(~go_fired, go_true),
        "go_false_trigger_rate": rate(go_fired, ~go_true),
        "go_false_trigger_by_label": {
            label: rate(go_fired, truth == index) for index, label in enumerate(LABELS) if label != "go"
        },
        "yes_success_rate_when_awake": rate(yes_fired, yes_true),
        "yes_false_trigger_rate_when_awake": rate(yes_fired, ~yes_true),
    }


def save_plots(output, history, matrix):
    epochs = [row["epoch"] for row in history]
    fig, (loss, recall) = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
    for key, label in (("train_loss", "Training"), ("validation_loss", "Validation")):
        loss.plot(epochs, [row[key] for row in history], marker="o", label=label)
    loss.set(xlabel="Epoch", ylabel="Weighted cross-entropy", title="Training and validation loss")
    loss.legend()
    recall.plot(epochs, [row["validation_macro_recall"] for row in history], marker="o")
    recall.set(xlabel="Epoch", ylabel="Macro recall", ylim=(0, 1), title="Validation recall")
    fig.savefig(output / "training_curves.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.6, 4.6), layout="constrained")
    proportions = matrix / matrix.sum(axis=1, keepdims=True)
    image = ax.imshow(proportions, cmap="Blues", vmin=0, vmax=1)
    ax.set(xticks=range(len(LABELS)), yticks=range(len(LABELS)),
           xticklabels=LABELS, yticklabels=LABELS, xlabel="Predicted class",
           ylabel="True class", title="Test confusion matrix (top-1)")
    for row, column in np.ndindex(matrix.shape):
        value = proportions[row, column]
        ax.text(column, row, f"{matrix[row, column]:,}\n{value:.1%}",
                ha="center", va="center", color="white" if value > 0.6 else "black")
    fig.colorbar(image, ax=ax, label="Fraction within true class")
    fig.savefig(output / "confusion_matrix.png", dpi=160)
    plt.close(fig)


def run(args):
    torch.manual_seed(SEED)
    torch.set_num_threads(args.cpu_threads)
    device_name = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    device = torch.device("cpu" if device_name == "auto" else device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        if torch.version.cuda is None:
            raise RuntimeError("This PyTorch build has no CUDA support. Install CUDA-enabled PyTorch in this environment.")
        raise RuntimeError("PyTorch cannot access the GPU. Check the NVIDIA driver and GPU visibility.")
    print(f"Training device: {device}", flush=True)
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(device)} | PyTorch {torch.__version__}", flush=True)
    smoke = args.mode == "smoke"
    if args.smoke_features is not None:
        print("Using the published Speech Commands v0.02 quick-training features.", flush=True)
        train, validation = load_smoke_features(args.smoke_features)
    else:
        cache = prepare_cache(args.data_dir)
        train = load_split(cache, "train", smoke_limit=32 if smoke else None)
        validation = load_split(cache, "validation", smoke_limit=16 if smoke else None)
    counts = np.bincount(train[1], minlength=len(LABELS))
    print(f"Training counts: {dict(zip(LABELS, counts.tolist()))}", flush=True)

    weights = torch.tensor(np.sqrt(counts.sum() / counts), dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weights, reduction="sum")
    model = KeywordCNN(len(LABELS)).to(device)
    epochs = 1 if smoke else args.epochs
    best_weights, best_epoch, history = fit(
        model, train, validation, criterion, epochs, args.batch_size, device, args.learning_rate, args.augment,
    )
    validation_predictions, _ = evaluate(model, validation, criterion, args.batch_size, device)
    thresholds = choose_thresholds(validation[1], validation_predictions)

    output = args.output_dir / args.mode
    output.mkdir(parents=True, exist_ok=True)
    weights_path = output / "best_model.pt"
    config_path = output / "model_config.json"
    torch.save(best_weights, weights_path)
    write_json(config_path, {
        "architecture": ARCHITECTURE,
        "labels": LABELS,
        "preprocessing": PREPROCESSING,
        "thresholds": thresholds,
        "training_mode": args.mode,
    })
    write_json(output / "training_history.json", {
        "best_epoch": best_epoch, "epochs": history,
        "settings": {"device": str(device), "batch_size": args.batch_size,
                     "learning_rate": args.learning_rate, "augmentation": args.augment},
    })

    cpu_model, _ = load_cpu_model(weights_path, config_path)
    probe = torch.from_numpy(model_input(validation[0][:8]))[:, None]
    with torch.inference_mode():
        torch.testing.assert_close(cpu_model(probe), model(probe.to(device)).cpu(), atol=1e-4, rtol=1e-4)
    print("Exported weights reloaded on CPU and logits match on validation clips.", flush=True)
    write_json(output / "cpu_verification.json", {"passed": True, "validation_clips": len(probe)})
    if smoke:
        return

    test = load_split(cache, "test")
    predictions, _ = evaluate(
        cpu_model, test, nn.CrossEntropyLoss(weight=weights.cpu(), reduction="sum"),
        args.batch_size, torch.device("cpu"),
    )
    matrix = confusion_matrix(test[1], predictions)
    metrics = {
        "dataset": DATASET_URL,
        "training_device": str(device),
        "seed": SEED,
        "dataset_counts": json.loads((cache / "manifest.json").read_text(encoding="utf-8")),
        "background_sources": NOISE_FILES,
        "best_epoch": best_epoch,
        "thresholds": thresholds,
        "test_accuracy_top1": float(np.trace(matrix) / matrix.sum()),
        "test_confusion_top1": matrix.tolist(),
        **test_metrics(test[1], predictions, thresholds),
    }
    write_json(output / "test_metrics.json", metrics)
    save_plots(output, history, matrix)
    print(json.dumps(test_metrics(test[1], predictions, thresholds), indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=0.002)
    parser.add_argument("--augment", action="store_true", help="Mask time frames and Mel bands during training")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--smoke-features", type=Path, help="Precomputed sample pack for one-epoch smoke training")
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/training"))
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.cpu_threads) < 1:
        parser.error("Epochs, batch size, and CPU thread count must be positive")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("Learning rate must be finite and positive")
    if args.smoke_features is not None and (args.mode != "smoke" or args.prepare_only):
        parser.error("--smoke-features is only available for smoke training")
    if args.prepare_only:
        cache = prepare_cache(args.data_dir)
        counts = verify_cache(args.data_dir, cache)
        output = args.output_dir / "prepare"
        output.mkdir(parents=True, exist_ok=True)
        write_json(output / "dataset_verification.json", {
            "dataset_counts": counts,
            "background_sources": NOISE_FILES,
        })
        print("Official splits, speakers, background recordings and feature cache verified.", flush=True)
        print(json.dumps(counts, indent=2), flush=True)
        return
    run(args)


if __name__ == "__main__":
    main()
