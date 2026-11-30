"""Download and load Speech Commands and prepare log-Mel input."""

import hashlib
import io
import json
import os
import shutil
import tarfile
import tempfile
from math import gcd
from pathlib import PurePosixPath
from urllib.request import urlopen

import numpy as np
import torch
from scipy.io import wavfile
from scipy.signal import resample_poly, windows

SEED = 42

SAMPLE_RATE = 16_000
CLIP_SAMPLES = SAMPLE_RATE
FFT_SIZE = 400
HOP_LENGTH = 160
MEL_BANDS = 64
MIN_HZ = 20
MAX_HZ = SAMPLE_RATE / 2
POWER_FLOOR = 1e-10
FEATURE_SHAPE = (MEL_BANDS, 1 + CLIP_SAMPLES // HOP_LENGTH)
INPUT_DB_RANGE = (-100.0, 0.0)

PREPROCESSING = {
    "sample_rate": SAMPLE_RATE,
    "clip_samples": CLIP_SAMPLES,
    "fft_size": FFT_SIZE,
    "hop_length": HOP_LENGTH,
    "mel_bands": MEL_BANDS,
    "min_hz": MIN_HZ,
    "max_hz": MAX_HZ,
    "power_floor": POWER_FLOOR,
    "feature_shape": list(FEATURE_SHAPE),
    "input_db_range": list(INPUT_DB_RANGE),
}


def read_mono(wav_source):
    input_rate, samples = wavfile.read(wav_source)
    if samples.size == 0:
        raise ValueError("Empty WAV")
    waveform = samples.astype(np.float32)
    if np.issubdtype(samples.dtype, np.integer):
        limits = np.iinfo(samples.dtype)
        if limits.min == 0:
            midpoint = (limits.max + 1) / 2
            waveform = (waveform - midpoint) / midpoint
        else:
            waveform /= -limits.min
    if waveform.ndim == 2:
        waveform = waveform.mean(axis=1)
    if input_rate != SAMPLE_RATE:
        divisor = gcd(input_rate, SAMPLE_RATE)
        waveform = resample_poly(waveform, SAMPLE_RATE // divisor, input_rate // divisor)
    return waveform


def prepare_waveform(wav_source):
    waveform = read_mono(wav_source)[:CLIP_SAMPLES]
    return np.pad(waveform, (0, CLIP_SAMPLES - len(waveform)))


def build_mel_filters():
    min_mel, max_mel = 2595 * np.log10(1 + np.array([MIN_HZ, MAX_HZ]) / 700)
    mel_points = np.linspace(min_mel, max_mel, MEL_BANDS + 2)
    hz_points = 700 * (10 ** (mel_points / 2595) - 1)
    frequencies = np.fft.rfftfreq(FFT_SIZE, d=1 / SAMPLE_RATE)
    rising = (frequencies - hz_points[:-2, None]) / np.diff(hz_points)[:-1, None]
    falling = (hz_points[2:, None] - frequencies) / np.diff(hz_points)[1:, None]
    return np.maximum(0, np.minimum(rising, falling))


MEL_FILTERS = build_mel_filters()
WINDOW = windows.hann(FFT_SIZE, sym=False)


def log_mel_spectrogram(waveform):
    padded = np.pad(waveform, FFT_SIZE // 2)
    frames = np.lib.stride_tricks.sliding_window_view(padded, FFT_SIZE)[::HOP_LENGTH]
    spectrum = np.fft.rfft(frames * WINDOW, axis=1)
    power = (np.abs(spectrum) / WINDOW.sum()) ** 2
    mel_power = MEL_FILTERS @ power.T
    return (10 * np.log10(np.maximum(mel_power, POWER_FLOOR))).astype(np.float32)


def model_input(log_mel):
    low, high = INPUT_DB_RANGE
    return (np.clip(log_mel, low, high) - low) / (high - low)


DATASET_URL = "https://storage.googleapis.com/download.tensorflow.org/data/speech_commands_v0.02.tar.gz"
ARCHIVE_NAME = "speech_commands_v0.02.tar.gz"
LABELS = ("go", "yes", "unknown", "silence")
SPLITS = ("train", "validation", "test")
OFFICIAL_LISTS = {"validation_list.txt": "validation", "testing_list.txt": "test"}
NOISE_FILES = {
    "train": ("doing_the_dishes.wav", "dude_miaowing.wav", "pink_noise.wav", "white_noise.wav"),
    "validation": ("exercise_bike.wav",),
    "test": ("running_tap.wav",),
}


def download_archive(data_dir):
    data_dir.mkdir(parents=True, exist_ok=True)
    destination = data_dir / ARCHIVE_NAME
    if destination.is_file():
        return destination

    print(f"Downloading {DATASET_URL}", flush=True)
    with tempfile.NamedTemporaryFile(dir=data_dir, delete=False) as target:
        partial_path = data_dir / os.path.basename(target.name)
        try:
            with urlopen(DATASET_URL, timeout=120) as response:
                shutil.copyfileobj(response, target, length=1024 * 1024)
            target.close()
            os.replace(partial_path, destination)
        finally:
            target.close()
            partial_path.unlink(missing_ok=True)
    return destination


def scan_archive(archive_path):
    speech_paths = []
    official_splits = {}
    noise_splits = {name: split for split, names in NOISE_FILES.items() for name in names}
    background = {split: [] for split in SPLITS}
    found_noise = set()

    with tarfile.open(archive_path, "r|gz", bufsize=256 * 1024) as archive:
        for member in archive:
            if not member.isfile():
                continue
            path = PurePosixPath(member.name)
            if path.name in OFFICIAL_LISTS and len(path.parts) == 1:
                with archive.extractfile(member) as source:
                    entries = source.read().decode("utf-8").splitlines()
                official_splits[OFFICIAL_LISTS[path.name]] = {
                    PurePosixPath(line.strip()).as_posix() for line in entries if line.strip()
                }
            elif path.suffix == ".wav" and path.parent.name == "_background_noise_":
                split = noise_splits[path.name]
                found_noise.add(path.name)
                with archive.extractfile(member) as source:
                    waveform = read_mono(io.BytesIO(source.read()))
                hop = CLIP_SAMPLES // 2 if split == "train" else CLIP_SAMPLES
                for start in range(0, len(waveform) - CLIP_SAMPLES + 1, hop):
                    background[split].append(log_mel_spectrogram(waveform[start:start + CLIP_SAMPLES]))
            elif path.suffix == ".wav" and len(path.parts) == 2:
                speech_paths.append(path.as_posix())

    if set(official_splits) != {"validation", "test"} or found_noise != set(noise_splits):
        raise ValueError("Expected the original v0.02 archive with official lists and six noise WAVs")
    validation = official_splits["validation"]
    test = official_splits["test"]
    speech_set = set(speech_paths)
    if validation & test or not validation or not test or not (validation | test) <= speech_set:
        raise ValueError("Official split lists overlap or reference unavailable speech files")
    if len(speech_set) != len(speech_paths):
        raise ValueError("Duplicate WAV paths in the archive")

    positions = {}
    labels = {split: [] for split in SPLITS}
    speaker_splits = {}
    for name in speech_paths:
        split = "validation" if name in validation else "test" if name in test else "train"
        word, filename = name.split("/")
        speaker = filename.split("_nohash_")[0]
        if speaker_splits.setdefault(speaker, split) != split:
            raise ValueError(f"Speaker crosses partitions: {speaker}")
        label = LABELS.index(word) if word in ("go", "yes") else LABELS.index("unknown")
        positions[name] = split, len(labels[split])
        labels[split].append(label)
    return positions, labels, background


def write_cache(archive_path, staging):
    print("Reading the official split lists and background recordings...", flush=True)
    positions, labels, background = scan_archive(archive_path)
    manifest = {}
    arrays = {}
    for split in SPLITS:
        speech_count = len(labels[split])
        noise_count = len(background[split])
        labels[split].extend([LABELS.index("silence")] * noise_count)
        encoded = np.asarray(labels[split], dtype=np.int64)
        np.save(staging / f"{split}_labels.npy", encoded)
        manifest[split] = dict(zip(LABELS, np.bincount(encoded, minlength=len(LABELS)).tolist()))
        features = np.lib.format.open_memmap(
            staging / f"{split}_features.npy", mode="w+", dtype=np.float32,
            shape=(len(encoded), *FEATURE_SHAPE),
        )
        features[speech_count:] = background[split]
        arrays[split] = features
    del features

    print(f"Computing log-Mel features for {len(positions):,} speech clips...", flush=True)
    processed = 0
    with tarfile.open(archive_path, "r|gz", bufsize=256 * 1024) as archive:
        for member in archive:
            position = positions.get(PurePosixPath(member.name).as_posix())
            if not member.isfile() or position is None:
                continue
            split, index = position
            with archive.extractfile(member) as source:
                waveform = prepare_waveform(io.BytesIO(source.read()))
            arrays[split][index] = log_mel_spectrogram(waveform)
            processed += 1
            if processed % 20_000 == 0:
                print(f"  {processed:,} / {len(positions):,}", flush=True)
    if processed != len(positions):
        raise ValueError("Some speech recordings were not processed")
    for features in arrays.values():
        features.flush()
    (staging / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def prepare_cache(data_dir):
    archive_path = download_archive(data_dir)
    stat = archive_path.stat()
    key = json.dumps([1, stat.st_size, stat.st_mtime_ns, PREPROCESSING, NOISE_FILES], sort_keys=True)
    cache = data_dir / f"features-{hashlib.sha256(key.encode()).hexdigest()[:12]}"
    if not (cache / "manifest.json").is_file():
        with tempfile.TemporaryDirectory(dir=data_dir) as temporary:
            staging = cache.parent / os.path.basename(temporary) / "features"
            staging.mkdir()
            write_cache(archive_path, staging)
            try:
                staging.rename(cache)
            except OSError:
                if not (cache / "manifest.json").is_file():
                    raise
    return cache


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


def batches(data, indices, batch_size, device):
    features, labels = data
    for start in range(0, len(indices), batch_size):
        selection = indices[start:start + batch_size]
        inputs = torch.from_numpy(model_input(features[selection]))[:, None]
        targets = torch.from_numpy(labels[selection])
        yield inputs.to(device), targets.to(device)
