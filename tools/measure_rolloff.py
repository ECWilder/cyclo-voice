"""Spectral rolloff — the number Narusya quoted, so we can compare directly.

Her Round 25: mean log-mel centroid, natural 6.7 vs her synth 14.9, i.e. the synth is roughly
twice as bright — "a parallel bank with fixed gains doesn't roll off above F1 like a real voiced
spectrum."

This computes the same family of measure on MY renders and on the natural reference (jo.wav), so
the comparison is apples to apples even if my mel implementation differs in detail. Both numbers
are reported, plus the plain spectral centroid in Hz, plus band energy, so nothing hides behind a
single scalar.
"""

from __future__ import annotations

import pathlib
import sys

import numpy as np
from scipy import signal

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from cyclo_voice.render import read_wav  # noqa: E402

SR = 16000
N_MELS = 80


def mel_filterbank(sr: int, n_fft: int, n_mels: int = N_MELS, fmin: float = 0.0, fmax: float | None = None):
    fmax = fmax or sr / 2
    def hz2mel(f):
        return 2595.0 * np.log10(1.0 + f / 700.0)

    def mel2hz(m):
        return 700.0 * (10.0 ** (m / 2595.0) - 1.0)

    mels = np.linspace(hz2mel(fmin), hz2mel(fmax), n_mels + 2)
    hzs = mel2hz(mels)
    bins = np.floor((n_fft + 1) * hzs / sr).astype(int)
    fb = np.zeros((n_mels, n_fft // 2 + 1))
    for m in range(1, n_mels + 1):
        a, b, c = bins[m - 1], bins[m], bins[m + 1]
        if b == a:
            b = a + 1
        if c == b:
            c = b + 1
        for k in range(a, min(b, fb.shape[1])):
            fb[m - 1, k] = (k - a) / max(b - a, 1)
        for k in range(b, min(c, fb.shape[1])):
            fb[m - 1, k] = (c - k) / max(c - b, 1)
    return fb


def logmel_centroid(x: np.ndarray, sr: int) -> tuple[float, float]:
    x = np.asarray(x, dtype=np.float64)
    if sr != SR:
        from math import gcd

        g = gcd(sr, SR)
        x = signal.resample_poly(x, SR // g, sr // g)
    n_fft, hop = 512, 160
    fb = mel_filterbank(SR, n_fft)
    win = np.hanning(n_fft)
    cents = []
    for start in range(0, len(x) - n_fft, hop):
        frame = x[start : start + n_fft] * win
        if np.sqrt(np.mean(frame**2)) < 1e-4:
            continue
        spec = np.abs(np.fft.rfft(frame)) ** 2
        mel = fb @ spec
        logmel = np.log(mel + 1e-10)
        logmel = logmel - logmel.min()
        total = logmel.sum()
        if total <= 0:
            continue
        cents.append(float(np.sum(np.arange(N_MELS) * logmel) / total))
    return (float(np.mean(cents)), float(np.std(cents))) if cents else (0.0, 0.0)


def spectral_centroid_hz(x: np.ndarray, sr: int) -> float:
    f, p = signal.welch(x, sr, nperseg=4096)
    m = f > 50
    return float(np.sum(f[m] * p[m]) / np.sum(p[m]))


def band_pct(x: np.ndarray, sr: int) -> list[float]:
    f, p = signal.welch(x, sr, nperseg=4096)
    edges = [(0, 500), (500, 1000), (1000, 2000), (2000, 4000), (4000, 8000)]
    out = []
    for lo, hi in edges:
        m = (f >= lo) & (f < hi)
        out.append(float(np.trapezoid(p[m], f[m])) if m.any() else 0.0)
    tot = sum(out) or 1.0
    return [100.0 * v / tot for v in out]


ITEMS = [
    ("natural (jo.wav)", pathlib.Path(
        r"C:/Users/riswi/AppData/Local/hermes/hermes-agent/speech/synthesis/neutts_samples/jo.wav")),
    ("mine  golden_01", pathlib.Path("F:/cyclo-voice/renders/golden_01.wav")),
    ("mine  golden_02", pathlib.Path("F:/cyclo-voice/renders/golden_02.wav")),
    ("mine  golden_05", pathlib.Path("F:/cyclo-voice/renders/golden_05.wav")),
]

print(f"{'source':<20} {'log-mel centroid':>17} {'sp.centroid Hz':>15}   band energy % (0-500 / 500-1k / 1-2k / 2-4k / 4-8k)")
print("-" * 108)
for label, path in ITEMS:
    if not path.exists():
        print(f"{label:<20} MISSING {path}")
        continue
    x, sr = read_wav(path)
    lm, lsd = logmel_centroid(x, sr)
    sc = spectral_centroid_hz(x, sr)
    bp = band_pct(x, sr)
    print(f"{label:<20} {lm:8.2f} ± {lsd:<5.2f} {sc:15.0f}   " + "  ".join(f"{v:6.1f}" for v in bp))

print()
print("Narusya's numbers for reference: natural 6.7, her synth 14.9 (roughly 2x too bright).")
print(f"my mel grid: {N_MELS} bands to Nyquist — hers may differ, so compare the RATIO to natural, not the raw value.")
