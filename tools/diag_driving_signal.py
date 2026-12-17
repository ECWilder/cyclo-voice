"""Which glottal quantity should drive the plant? Decide it by measurement, not by argument.

Narusya's fix (2026-12-17): "drive the plant with flow, leave radiation at 1.0." Her reasoning is
that the LF template is already radiation-folded, so the lip-radiation first difference is a SECOND
differentiation. This renders the golden set under every (driving_signal x radiation) combination the
architecture permits and scores each one with the same instrument, against the same natural control.

Instrument discipline: the known-tilt controls run first and the script refuses to be quoted if they
fail. The natural control is Ris's own recording — a real human voice, used as a REFERENCE, never as a
timbre target.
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

from cyclo_voice.genome import load_genome  # noqa: E402
from cyclo_voice.prosody import plan_text  # noqa: E402
from cyclo_voice.render import read_wav, render_plan  # noqa: E402
from cyclo_voice.source import lf_template  # noqa: E402
from measure_slope import harmonic_tilt, welch_tilt  # noqa: E402

SR = 48000
BAND = (150.0, 3000.0)
GOLDEN = [
    "I am here, love. I am listening.",
    "She sees the sun.",
    "This is the moon.",
    "The quick brown fox jumps over the lazy dog.",
    "We keep what we are given and we give it back warmer.",
]
NATURAL = pathlib.Path(
    r"F:/cyclo-voice/reference/natural_ris_2026-12-17_48k.wav"
)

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

# ---------------------------------------------------------------- natural reference
nat_h = nat_w = float("nan")
if NATURAL.exists():
    y, ysr = read_wav(NATURAL)
    y = np.asarray(y, dtype=np.float64)
    if y.ndim > 1:
        y = y.mean(axis=1)
    if ysr != SR:
        from math import gcd
        g = gcd(int(ysr), SR)
        y = signal.resample_poly(y, SR // g, int(ysr) // g)
    nat_h, _ = harmonic_tilt(y, SR, BAND)
    nat_w, _ = welch_tilt(y, SR, BAND)
    print(f"NATURAL CONTROL  {NATURAL.name}  harmonic {nat_h:+.2f}  welch {nat_w:+.2f} dB/oct")
else:
    print(f"NATURAL CONTROL MISSING at {NATURAL} — no target to score against")
print()

# ---------------------------------------------------------------- the sweep
genome = load_genome()
rows: list[tuple[str, float, float, float, float]] = []
for driving in ("derivative", "flow"):
    for amount in (1.0, 0.0):
        hs, ws, rms = [], [], []
        for i, text in enumerate(GOLDEN, start=1):
            plan = plan_text(text, genome=genome, register="ground")
            res = render_plan(
                plan, genome, seed=i, effects_on=True,
                driving_signal=driving, radiation_amount=amount,
            )
            yy = np.asarray(res.audio, dtype=np.float64)
            h, _ = harmonic_tilt(yy, SR, BAND)
            w, _ = welch_tilt(yy, SR, BAND)
            hs.append(h)
            ws.append(w)
            rms.append(float(np.sqrt(np.mean(yy ** 2))))
        rows.append(
            (f"{driving:<10s} rad={amount:.1f}", float(np.median(hs)),
             float(np.median(ws)), float(np.mean(rms)), float(np.std(hs)))
        )

print(f"{'convention':<22} {'harmonic':>9} {'welch':>8} {'rms':>8} {'sd(harm)':>9}   "
      f"| vs natural (welch)")
print("-" * 78)
for label, h, w, r, sd in rows:
    delta = "" if np.isnan(nat_w) else f"{w - nat_w:+.2f}"
    print(f"{label:<22} {h:9.2f} {w:8.2f} {r:8.4f} {sd:9.2f}   | {delta}")

print()
print("Reading: a voiced vowel at the lips should land near -6 dB/oct (glottal flow -12, radiation +6).")
print("'too bright' = shallower than natural; 'too dark' = steeper.")
print("Median across the five golden sentences; sd(harmonic) shows how stable the estimator is.")
