"""Reproducible 5 dB colored-noise condition for public Mandarin clips."""
import hashlib
import subprocess

import numpy as np
from scipy.signal import lfilter

SAMPLE_RATE = 16000
SNR_DB = 5.0
SEED = 21752
POLE = 0.94


def decode(path):
    pcm = subprocess.check_output([
        'ffmpeg', '-v', 'error', '-i', str(path), '-ar', str(SAMPLE_RATE),
        '-ac', '1', '-f', 's16le', '-'
    ])
    return np.frombuffer(pcm, '<i2').astype(np.float32) / 32768


def add_colored_noise(samples, sample_id):
    """Return a paired clip and its SHA-256; do not change the input array."""
    if not len(samples):
        raise ValueError('empty audio')
    power = np.mean(samples.astype(np.float64) ** 2)
    if power <= 0:
        raise ValueError('silent audio has no defined signal-to-noise ratio')
    seed = hashlib.sha256(f'{SEED}:{sample_id}'.encode('utf-8')).digest()
    rng = np.random.default_rng(int.from_bytes(seed[:8], 'little'))
    noise = lfilter([1.0], [1.0, -POLE], rng.normal(size=len(samples)))
    noise *= np.sqrt(power / (10 ** (SNR_DB / 10)) / np.mean(noise ** 2))
    mixed = samples.astype(np.float64) + noise
    peak = np.max(np.abs(mixed))
    if peak > 0.99:
        mixed *= 0.99 / peak
    mixed = mixed.astype(np.float32)
    return mixed, hashlib.sha256(mixed.tobytes()).hexdigest()
