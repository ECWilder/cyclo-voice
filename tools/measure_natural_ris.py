"""Run the REAL analysis chain over a natural human recording, as a positive control.

Narusya's standing instruction: "Also run natural speech through your own analysis chain before
trusting that 39.9 percent."  This is that run, on Ris's own voice memo — the recording she sent for
exactly this purpose. It is a CONTROL, not a target timbre. The genome's F0 is 104 Hz; nothing here
asks the voice to sound like her.

Discipline inherited from tools/measure_slope.py: the known-tilt controls run FIRST and the tool
refuses to be quoted if they fail.
"""

from __future__ import annotations

import functools
import pathlib
import sys

import numpy as np
from scipy import signal

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from cyclo_voice.render import read_wav  # noqa: E402
from cyclo_voice.source import lf_template  # noqa: E402
from measure_slope import harmonic_tilt, welch_tilt, _f0_autocorr, _periodicity  # noqa: E402

SR = 48000
BAND = (150.0, 3000.0)
TARGET = pathlib.Path(sys.argv[1])

# ---------------------------------------------------------------- controls first
print("CONTROLS — known tilt, periodic and aperiodic. Must PASS or nothing below is quoted.")
n = int(3.0 * SR)
tmpl = lf_template(int(round(SR / 104.0)), SR, 1.5)
src = np.tile(tmpl - tmpl.mean(), int(np.ceil(n / tmpl.size)))[:n]
aperiodic = np.random.default_rng(5).standard_normal(n)


def shape(sig: np.ndarray, target_db_per_oct: float) -> np.ndarray:
    F = np.fft.rfft(sig)
    mag = np.abs(F)
    flat = np.divide(F, mag, out=np.zeros_like(F), where=mag > 1e-12)
    fr = np.fft.rfftfreq(len(sig), 1.0 / SR)
    sh = np.zeros_like(fr)
    m = fr > 0
    p_exp = target_db_per_oct / (10.0 * np.log10(2.0))
    sh[m] = (fr[m] / 1000.0) ** (p_exp / 2.0)
    return np.fft.irfft(flat * sh, len(sig))


ok = True
for label, base, est in (
    ("periodic", src, harmonic_tilt),
    ("aperiodic", aperiodic, functools.partial(welch_tilt, gate=False)),
):
    for target in (-6.0, 0.0, 6.0):
        got, npts = est(shape(base, target), SR, BAND)
        good = abs(got - target) < 1.0
        ok &= good
        print(f"  {label:<10s} target {target:+5.2f}  got {got:+6.2f} ({npts} pts) "
              f"{'PASS' if good else 'FAIL'}")
if not ok:
    print("*** CONTROL FAILED — do not quote the numbers below ***")
print()

# ---------------------------------------------------------------- the natural recording
x, xsr = read_wav(TARGET)
y = np.asarray(x, dtype=np.float64)
if y.ndim > 1:
    y = y.mean(axis=1)
if xsr != SR:
    from math import gcd
    g = gcd(int(xsr), SR)
    y = signal.resample_poly(y, SR // g, int(xsr) // g)
    print(f"resampled {xsr} -> {SR}")

dur = len(y) / SR
peak = float(np.max(np.abs(y)))
rms = float(np.sqrt(np.mean(y ** 2)))

# frame-level f0 / voicing
F = 2048
H = 512
f0s, per = [], []
for s in range(0, max(len(y) - F, 0), H):
    fr = y[s:s + F]
    if np.sqrt(np.mean(fr ** 2)) < 1e-4:
        continue
    p = _periodicity(fr, SR)
    per.append(p)
    f = _f0_autocorr(fr, SR)
    if f > 0:
        f0s.append(f)
per = np.array(per)
f0s = np.array(f0s)

print(f"NATURAL  {TARGET.name}  ({dur:.2f} s @ {SR} Hz, peak {peak:.3f}, rms {rms:.4f})")
print(f"  voiced frames: {len(f0s)}  ({100.0 * len(f0s) / max(len(per), 1):.1f}% of active frames)")
if len(f0s):
    print(f"  F0 median {np.median(f0s):.1f} Hz   range {np.percentile(f0s, 5):.1f}-"
          f"{np.percentile(f0s, 95):.1f}  min {f0s.min():.1f} max {f0s.max():.1f}")
    print(f"  F0 spread (95-5)/median: "
          f"{(np.percentile(f0s, 95) - np.percentile(f0s, 5)) / max(np.median(f0s), 1e-9):.3f}")

h, npts = harmonic_tilt(y, SR, BAND)
w, nfr = welch_tilt(y, SR, BAND)
print(f"\n  tilt  harmonic {h:+.2f} dB/oct ({npts} pts)   welch {w:+.2f} dB/oct ({nfr} frames)")
print(f"  the analyser disagreement on real speech: {abs(h - w):.2f} dB/oct")

# band energy shares, the 39.9%-style figure, measured on OUR grid
def band_share(sig: np.ndarray, lo: float, hi: float) -> float:
    f, p = signal.welch(sig, SR, nperseg=4096, noverlap=2048, window="hann", average="median")
    m = (f >= lo) & (f < hi)
    return 100.0 * float(np.sum(p[m])) / float(np.sum(p[f > 0]))


print("\n  band energy shares on our own Welch grid (what the 39.9 figure was):")
for lo, hi in ((0, 500), (500, 1500), (1500, 3000), (3000, 6000), (6000, 8000)):
    print(f"    {lo:5d}-{hi:5d} Hz  {band_share(y, lo, hi):5.1f}%  "
          f"{10 * np.log10(band_share(y, lo, hi) / 100.0 + 1e-30):+6.1f} dB")

# 4-8 kHz sibilant band, the one that read 0.0% before the parallel branch
def band_energy_db(sig: np.ndarray, lo: float, hi: float) -> float:
    f, p = signal.welch(sig, SR, nperseg=4096, noverlap=2048, window="hann", average="median")
    m = (f >= lo) & (f < hi)
    return 10.0 * np.log10(float(np.sum(p[m])) + 1e-30)


print(f"\n  4-8 kHz band energy: {band_energy_db(y, 4000, 8000):.1f} dB")
