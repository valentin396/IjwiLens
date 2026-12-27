"""Loading ESC-50 sounds and CIFAR-10 images, and turning sounds into log-mel pictures."""
import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.io import wavfile
from scipy.signal import resample_poly

# image class (CIFAR-10) -> sound class (ESC-50)
PAIRS = {
    "airplane": "airplane",
    "automobile": "car_horn",
    "bird": "chirping_birds",
    "cat": "cat",
    "dog": "dog",
    "frog": "frog",
}
CLASSES = list(PAIRS)
SR, N_FFT, HOP, N_MELS = 22050, 1024, 512, 64


def mel_filters(sr=SR, n_fft=N_FFT, n_mels=N_MELS):
    to_mel = lambda f: 2595 * np.log10(1 + f / 700)
    to_hz = lambda m: 700 * (10 ** (m / 2595) - 1)
    edges = to_hz(np.linspace(to_mel(30), to_mel(sr / 2), n_mels + 2))
    freqs = np.linspace(0, sr / 2, n_fft // 2 + 1)
    up = (freqs[None] - edges[:-2, None]) / (edges[1:-1] - edges[:-2])[:, None]
    down = (edges[2:, None] - freqs[None]) / (edges[2:] - edges[1:-1])[:, None]
    return torch.tensor(np.maximum(0, np.minimum(up, down)), dtype=torch.float32)


def load_wav(path):
    """Read a wav file as mono float audio at 22.05 kHz."""
    sr, x = wavfile.read(path)
    if np.issubdtype(x.dtype, np.integer):
        x = x / float(np.iinfo(x.dtype).max)
    x = x.astype(np.float32)
    if x.ndim == 2:
        x = x.mean(1)
    if sr != SR:
        g = np.gcd(sr, SR)
        x = resample_poly(x, SR // g, sr // g)
    return x.astype(np.float32)


def add_noise(wave, snr_db, rng):
    """Add white noise. Lower snr_db means louder noise."""
    power = float(np.mean(wave**2)) + 1e-10
    noise = rng.standard_normal(len(wave)) * np.sqrt(power / 10 ** (snr_db / 10))
    return (wave + noise).astype(np.float32)


_FB = mel_filters()


def log_mel(wave, seconds=5):
    """Wave -> normalised log-mel picture of shape (1, 64, frames)."""
    n = SR * seconds
    wave = np.pad(wave[:n], (0, max(0, n - len(wave))))
    spec = torch.stft(torch.from_numpy(wave), N_FFT, HOP,
                      window=torch.hann_window(N_FFT), return_complex=True).abs() ** 2
    mel = torch.log(_FB @ spec + 1e-6)
    return ((mel - mel.mean()) / (mel.std() + 1e-5))[None]


def load_esc50(root):
    root = Path(root) / "ESC-50-master"
    with open(root / "meta" / "esc50.csv") as f:
        rows = list(csv.DictReader(f))
    waves = [load_wav(root / "audio" / r["filename"]) for r in rows]
    return {
        "files": [r["filename"] for r in rows],
        "waves": waves,
        "mels": torch.stack([log_mel(w) for w in waves]),
        "fold": np.array([int(r["fold"]) for r in rows]),
        "target": torch.tensor([int(r["target"]) for r in rows]),
        "category": [r["category"] for r in rows],
    }


def load_images(root, split):
    """Images of the six shared classes, as uint8 (N, 3, 32, 32), with labels and paths."""
    base = Path(root) / "CIFAR-10-images-master" / split
    xs, ys, paths = [], [], []
    for i, name in enumerate(CLASSES):
        for p in sorted((base / name).glob("*.jpg")):
            xs.append(np.asarray(Image.open(p).convert("RGB")))
            ys.append(i)
            paths.append(str(p))
    x = torch.from_numpy(np.stack(xs)).permute(0, 3, 1, 2)
    return x, torch.tensor(ys), paths


def norm_images(x):
    return (x.float() / 255 - 0.47) / 0.25
