"""Build a reusable feature cache from the official Speech Commands archive."""

import hashlib
import io
import json
import os
import shutil
import tarfile
import tempfile
from pathlib import PurePosixPath
from urllib.request import urlopen

import numpy as np

from audio_features import CLIP_SAMPLES, FEATURE_SHAPE, PREPROCESSING
from audio_features import log_mel_spectrogram, prepare_waveform, read_mono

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


def background_sources(ratios):
    if not ratios:
        return NOISE_FILES
    names = sorted(name for group in NOISE_FILES.values() for name in group)
    a = max(1, min(4, round(len(names) * ratios[0] / 100)))
    b = max(a + 1, min(5, round(len(names) * sum(ratios[:2]) / 100)))
    return dict(zip(SPLITS, (names[:a], names[a:b], names[b:])))


def scan_archive(archive_path, ratios=None):
    speech_paths = []
    official_splits = {}
    noise_splits = {name: split for split, names in background_sources(ratios).items() for name in names}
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
                if path.name not in noise_splits or path.name in found_noise:
                    raise ValueError(f"Unexpected or duplicate background recording: {path.name}")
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
        if ratios:
            bucket = int.from_bytes(hashlib.sha256(speaker.encode()).digest()[:8], "big") % 10000
            split = "train" if bucket < ratios[0]*100 else "validation" if bucket < sum(ratios[:2])*100 else "test"
        if speaker_splits.setdefault(speaker, split) != split:
            raise ValueError(f"Speaker crosses partitions: {speaker}")
        label = LABELS.index(word) if word in ("go", "yes") else LABELS.index("unknown")
        positions[name] = split, len(labels[split])
        labels[split].append(label)
    return positions, labels, background


def write_cache(archive_path, staging, ratios=None):
    print("Reading the official split lists and background recordings...", flush=True)
    positions, labels, background = scan_archive(archive_path, ratios)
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


def prepare_cache(data_dir, ratios=None):
    archive_path = download_archive(data_dir)
    stat = archive_path.stat()
    key = json.dumps([1, stat.st_size, stat.st_mtime_ns, PREPROCESSING, NOISE_FILES], sort_keys=True)
    if ratios:
        key += json.dumps(ratios)
    cache = data_dir / f"features-{hashlib.sha256(key.encode()).hexdigest()[:12]}"
    if not (cache / "manifest.json").is_file():
        with tempfile.TemporaryDirectory(dir=data_dir) as temporary:
            staging = cache.parent / os.path.basename(temporary) / "features"
            staging.mkdir()
            write_cache(archive_path, staging, ratios)
            try:
                staging.rename(cache)
            except OSError:
                if not (cache / "manifest.json").is_file():
                    raise
    return cache


def verify_cache(data_dir, cache, ratios=None):
    print("Verifying official split lists, speaker isolation and background recordings...", flush=True)
    _, speech_labels, background = scan_archive(data_dir / ARCHIVE_NAME, ratios)
    manifest = json.loads((cache / "manifest.json").read_text(encoding="utf-8"))
    counts = {}
    for split in SPLITS:
        expected = speech_labels[split] + [LABELS.index("silence")] * len(background[split])
        labels = np.load(cache / f"{split}_labels.npy")
        features = np.load(cache / f"{split}_features.npy", mmap_mode="r")
        if (not np.array_equal(labels, expected) or labels.dtype != np.int64
                or features.shape != (len(expected), *FEATURE_SHAPE) or features.dtype != np.float32):
            raise ValueError(f"{split}: cached labels or feature dimensions do not match the official split")
        counts[split] = dict(zip(LABELS, np.bincount(labels, minlength=len(LABELS)).tolist()))
    if counts != manifest:
        raise ValueError("Cached split counts do not match the split manifest")
    return counts
