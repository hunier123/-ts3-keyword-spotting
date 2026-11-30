"""Speech Commands preprocessing shared by training and CPU inference."""

from math import gcd

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly, windows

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
