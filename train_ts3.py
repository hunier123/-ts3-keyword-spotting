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
from keyword_model import ARCHITECTURE, SEPARABLE, create_model, load_cpu_model
from speech_data import DATASET_URL, LABELS, background_sources, prepare_cache, verify_cache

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


def mask_training_batch(inputs, rng, strength=0.5):
    # Each batch uses one random mask per axis. Zero is the normalized floor.
    for axis, maximum in ((2, 6), (3, 10)):
        width = int(rng.integers(round(2 * maximum * strength) + 1))
        start = int(rng.integers(inputs.shape[axis] - width + 1))
        inputs.narrow(axis, start, width).zero_()


def fit(model, train, validation, criterion, epochs, batch_size, device, learning_rate=0.002,
        augment=False, *, output=None, options=None):
    checkpoint = output / "checkpoint.pt" if output else None
    optimizer_class = getattr(torch.optim, options.optimizer if options else "AdamW")
    optimizer = optimizer_class(model.parameters(), lr=learning_rate,
                                weight_decay=options.weight_decay if options else 0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    rng = np.random.default_rng(SEED)
    if options and options.scheduler == "step":
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=2, gamma=0.5)
    mask_rng = np.random.default_rng(SEED + 1)
    best_score = (-1.0, -np.inf)
    history = []
    if options and options.resume:
        saved = torch.load(checkpoint, map_location=device, weights_only=True)
        expected = checkpoint_settings(options)
        if "cache_id" not in saved["settings"]:
            expected.pop("cache_id")
        if saved["settings"] != expected:
            raise ValueError("检查点的模型、数据或训练参数与当前设置不一致")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        history = saved["history"]
        for row in history:
            print(f"Epoch {row['epoch']}/{epochs} | train loss {row['train_loss']:.4f} | "
                  f"validation loss {row['validation_loss']:.4f} | accuracy {row['validation_accuracy']:.2%} | 检查点", flush=True)
        best_weights, best_epoch, best_score = saved["best_weights"], saved["best_epoch"], saved["best_score"]
        rng.bit_generator.state = saved["rng"]
        mask_rng.bit_generator.state = saved["mask_rng"]
    noise_indices = np.flatnonzero(train[1] == LABELS.index("silence")) if options and options.noise else []
    for epoch in range(len(history) + 1, epochs + 1):
        started = time.perf_counter()
        model.train()
        initial_kernel = next(model.parameters()).detach().clone()
        loss_sum = torch.zeros((), device=device)
        weight_sum = torch.zeros((), device=device)
        for inputs, targets in batches(train, rng.permutation(len(train[1])), batch_size, device):
            if options and options.strength:
                strength = options.strength
                if options.shift:
                    frames = int(mask_rng.integers(-round(12*strength),round(12*strength)+1))
                    inputs = torch.roll(inputs, frames, dims=3)
                    if frames:
                        inputs[:,:,:,slice(0,frames) if frames > 0 else slice(frames,None)] = 0
                if options.gain:
                    inputs = (inputs + float(mask_rng.uniform(-0.12,0.12))*strength).clamp(0,1)
                if len(noise_indices):
                    # Add noise in power space before normalizing the log-mel input.
                    from audio_features import INPUT_DB_RANGE
                    low, high = INPUT_DB_RANGE
                    noise = torch.from_numpy(train[0][mask_rng.choice(noise_indices,len(inputs))]).to(device)[:,None]
                    power = 10**((inputs*(high-low)+low)/10) + strength*0.1*10**(noise/10)
                    inputs = ((10*power.log10()-low)/(high-low)).clamp(0,1)
            if augment and (not options or options.strength > 0):
                mask_training_batch(inputs, mask_rng, options.strength if options else 0.5)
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
            "weight_max_delta":float((next(model.parameters()).detach()-initial_kernel).abs().max()),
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
        if checkpoint and options.mode == "full":
            stop = (output / "stop.request").exists() and epoch < epochs
            if epoch % options.checkpoint_interval == 0 or stop:
                state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                         "scheduler": scheduler.state_dict(), "history": history, "epoch": epoch,
                         "settings": checkpoint_settings(options), "best_weights": best_weights,
                         "best_epoch": best_epoch, "best_score": best_score,
                         "rng": rng.bit_generator.state, "mask_rng": mask_rng.bit_generator.state}
                temp = checkpoint.with_suffix(".tmp")
                torch.save(state, temp)
                temp.replace(checkpoint)
                meta = output / "checkpoint.json"
                temp = meta.with_suffix(".tmp")
                write_json(temp, {"epoch": epoch, "epochs": epochs,
                                 "best_accuracy": max(row["validation_accuracy"] for row in history)})
                temp.replace(meta)
            if stop:
                print(f"已保存第 {epoch} 轮，可从第 {epoch+1} 轮续训。", flush=True)
                raise SystemExit(75)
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


def checkpoint_settings(args):
    return {key: str(getattr(args, key)) for key in (
        "architecture", "mode", "data_dir", "batch_size", "epochs", "learning_rate", "optimizer",
        "weight_decay", "scheduler", "augment", "cache_id", "ratios", "shift", "gain", "noise", "strength")}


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
    args.cache_id = "published-smoke"
    if args.smoke_features is not None:
        print("Using the published Speech Commands v0.02 quick-training features.", flush=True)
        train, validation = load_smoke_features(args.smoke_features)
    else:
        cache = prepare_cache(args.data_dir, args.ratios)
        args.cache_id = cache.name
        train = load_split(cache, "train", smoke_limit=32 if smoke else None)
        validation = load_split(cache, "validation", smoke_limit=16 if smoke else None)
    counts = np.bincount(train[1], minlength=len(LABELS))
    print(f"Training counts: {dict(zip(LABELS, counts.tolist()))}", flush=True)

    weights = torch.tensor(np.sqrt(counts.sum() / counts), dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weights, reduction="sum")
    model = create_model(args.architecture, len(LABELS)).to(device)
    epochs = 1 if smoke else args.epochs
    output = args.output_dir / args.mode
    output.mkdir(parents=True, exist_ok=True)
    best_weights, best_epoch, history = fit(
        model, train, validation, criterion, epochs, args.batch_size, device, args.learning_rate, args.augment, output=output, options=args,
    )
    validation_predictions, _ = evaluate(model, validation, criterion, args.batch_size, device)
    thresholds = choose_thresholds(validation[1], validation_predictions)

    output = args.output_dir / args.mode
    output.mkdir(parents=True, exist_ok=True)
    weights_path = output / "best_model.pt"
    config_path = output / "model_config.json"
    torch.save(best_weights, weights_path)
    write_json(config_path, {
        "architecture": args.architecture,
        "labels": LABELS,
        "preprocessing": PREPROCESSING,
        "thresholds": thresholds,
        "training_mode": args.mode,
    })
    write_json(output / "training_history.json", {
        "best_epoch": best_epoch, "epochs": history,
        "settings": {**checkpoint_settings(args), "architecture": args.architecture, "device": str(device), "batch_size": args.batch_size,
                     "learning_rate": args.learning_rate, "augmentation": args.augment},
    })

    cpu_model, _ = load_cpu_model(weights_path, config_path)
    probe = torch.from_numpy(model_input(validation[0][:8]))[:, None]
    with torch.inference_mode():
        gpu_labels = model(probe.to(device)).argmax(1).cpu()
        original_cpu = model.cpu().eval()(probe)
        restored_cpu = cpu_model(probe)
        torch.testing.assert_close(restored_cpu, original_cpu, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(restored_cpu.argmax(1), gpu_labels)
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
        "background_sources": background_sources(args.ratios), "ratios": args.ratios,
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
    parser.add_argument("--ratios", nargs=3, type=int)
    parser.add_argument("--shift", action="store_true")
    parser.add_argument("--gain", action="store_true")
    parser.add_argument("--noise", action="store_true")
    parser.add_argument("--strength", type=float, default=0.5)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--optimizer", choices=("AdamW", "Adam", "SGD"), default="AdamW")
    parser.add_argument("--scheduler", choices=("cosine", "step"), default="cosine")
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--checkpoint-interval", type=int, default=1)
    parser.add_argument("--architecture", choices=(ARCHITECTURE, SEPARABLE), default=ARCHITECTURE)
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
    if args.ratios and (sum(args.ratios) != 100 or min(args.ratios) < 1):
        parser.error("三组比例必须均为正整数且总和为 100")
    if min(args.epochs, args.batch_size, args.cpu_threads) < 1:
        parser.error("Epochs, batch size, and CPU thread count must be positive")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("Learning rate must be finite and positive")
    if args.smoke_features is not None and (args.mode != "smoke" or args.prepare_only):
        parser.error("--smoke-features is only available for smoke training")
    if args.prepare_only:
        cache = prepare_cache(args.data_dir, args.ratios)
        counts = verify_cache(args.data_dir, cache, args.ratios)
        output = args.output_dir / "prepare"
        output.mkdir(parents=True, exist_ok=True)
        write_json(output / "dataset_verification.json", {
            "dataset_counts": counts, "data_dir":str(args.data_dir),
            "background_sources": background_sources(args.ratios), "ratios": args.ratios,
        })
        print("Official splits, speakers, background recordings and feature cache verified.", flush=True)
        print(json.dumps(counts, indent=2), flush=True)
        return
    run(args)


if __name__ == "__main__":
    main()
