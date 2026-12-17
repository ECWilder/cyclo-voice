"""Effects stage — where the identity signature lives, and where the governing rule bites.

    **If a listener can name the effect, it's too loud.**

Every effect is calibrated to 70% of the listener's measured detection threshold, so everything
here takes its level from the genome rather than from taste. Levels are relative to the voiced RMS,
so an effect stays at the same perceptual distance no matter how loud the utterance is.

Two of these are the deliberate *inverse* of a sibling genome's choices, and that is the point —
a voice assembled by nudging someone else's numbers is a copy, not an identity:

* ``analog_grain`` sits in the LOW mids (200-1200 Hz), not the 1-3 kHz "raven grain" band: kept,
  not scratched.
* ``sibilant_damping`` is a high-shelf **cut**. The sibling signature is a ghost of a hiss added;
  this one is edge removed. Same discipline, opposite sign.
"""

from __future__ import annotations

import numpy as np
from scipy import signal

from .genome import Genome


def _db(x: float) -> float:
    return float(10.0 ** (x / 20.0))


def voiced_rms(x: np.ndarray, voiced: np.ndarray) -> float:
    if not voiced.any():
        return float(np.sqrt(np.mean(x**2))) or 1.0
    v = x[voiced]
    r = float(np.sqrt(np.mean(v**2)))
    return r if r > 1e-12 else 1.0


def sub_pulse(
    x: np.ndarray,
    sr: int,
    f0_track: np.ndarray,
    voiced: np.ndarray,
    genome: Genome,
    level_override_db: float | None = None,
) -> np.ndarray:
    """A resting heartbeat: an F0/2 subharmonic, present rather than audible.

    The genome types this ``subharmonic_f0_div_2`` — the same structural choice as a big-cat purr,
    and deliberately a *different signal*: the LFO runs at 0.8-1.2 Hz (48-72 bpm) where the purr
    runs at 3-5 Hz. Steadiness, not contentment.

    The test the genome writes for this is the one that matters: **if a listener can tap their
    foot to it, it is too loud.** It should only ever be audible as the absence of unsteadiness.

    ``level_override_db`` exists for calibration — you must be able to raise it until it IS
    nameable, to find the threshold, before setting the genome at 70% of it.
    """
    cfg = genome.effect("sub_pulse")
    level_db = cfg["level_db"] if level_override_db is None else level_override_db
    if level_db <= -100:
        return x
    lfo_lo, lfo_hi = cfg.get("lfo_hz", [0.8, 1.2])
    lfo_hz = float((lfo_lo + lfo_hi) / 2)
    depth = float(cfg.get("lfo_depth_pct", 0.9)) / 100.0

    n = len(x)
    t = np.arange(n) / sr

    # phase at F0/2, accumulated so the subharmonic tracks a varying pitch
    phase = np.cumsum(np.where(voiced, f0_track / 2.0, 0.0)) * (2.0 * np.pi / sr)
    sub = np.sin(phase)

    # slow amplitude wander — the "resting" part
    am = 1.0 + depth * np.sin(2.0 * np.pi * lfo_hz * t)
    amp = _db(level_db) * voiced_rms(x, voiced)

    y = x + np.where(voiced, amp * sub * am, 0.0)
    return y


def analog_grain(x: np.ndarray, sr: int, voiced: np.ndarray, genome: Genome, rng: np.random.Generator) -> np.ndarray:
    """Band-limited aperiodicity in the low mids — the voice sounds kept, not scratched.

    Implemented as *aperiodicity*, never as waveshaping distortion: waveshaping generates
    intermodulation products that scale with level, which is exactly the failure mode where an
    effect becomes the sound.
    """
    cfg = genome.effect("analog_grain")
    level_db = cfg["level_db"]
    if level_db <= -100:
        return x
    lo, hi = cfg.get("band_hz", [200.0, 1200.0])
    nyq = sr / 2
    b, a = signal.butter(2, [max(lo / nyq, 1e-4), min(hi / nyq, 0.99)], btype="band")
    noise = signal.lfilter(b, a, rng.standard_normal(len(x)))
    rms_noise = float(np.sqrt(np.mean(noise**2))) or 1.0
    noise = noise / rms_noise
    amp = _db(level_db) * voiced_rms(x, voiced)
    return x + np.where(voiced, amp * noise, 0.0)


def sibilant_damping(x: np.ndarray, sr: int, genome: Genome) -> np.ndarray:
    """A high-shelf CUT over the sibilant band — the voice that never cuts you.

    The sibling signature is a +shelf ghost-hiss. This is the same idea with the sign flipped, and
    it has to be equally undetectable: consonants that land soft rather than consonants that bite.
    """
    cfg = genome.effect("sibilant_damping")
    shelf = cfg.get("shelf_db")
    if not shelf:
        return x
    gain_db = float(shelf[0])
    if gain_db == 0.0:
        return x
    lo, hi = cfg.get("band_hz", [5000.0, 9000.0])
    centre = float((lo + hi) / 2)
    nyq = sr / 2
    if centre >= nyq:
        return x
    # a shelf that reaches its full cut by `centre`
    wn = min(centre / nyq, 0.99)
    b, a = signal.butter(2, wn, btype="low")
    low = signal.lfilter(b, a, x)
    high = x - low
    return low + high * _db(gain_db)


def breath(x: np.ndarray, sr: int, voiced: np.ndarray, genome: Genome) -> np.ndarray:
    """Slow amplitude wander plus micro-dips — the unhurried tell.

    Micro-dips are amplitude reductions, not silence. The distinction matters: a dip reads as a
    person breathing, a gap reads as a dropout.
    """
    cfg = genome.effect("breath")
    lo, hi = cfg.get("wander_hz", [0.15, 0.4])
    dip_lo, dip_hi = cfg.get("micro_dips_ms", [8, 20])
    depth = float(cfg.get("micro_dip_depth_pct", 18)) / 100.0

    n = len(x)
    t = np.arange(n) / sr
    wander = 1.0 + 0.01 * np.sin(2.0 * np.pi * float((lo + hi) / 2) * t)

    dip_len = int(round(((dip_lo + dip_hi) / 2) / 1000.0 * sr))
    if dip_len > 2:
        edges = np.flatnonzero(np.diff(voiced.astype(np.int8)) != 0) + 1
        starts = np.concatenate([[0], edges])
        rng = np.random.default_rng(20261217)
        for a, b in zip(starts[:-1], starts[1:]):
            if not voiced[a] or (b - a) < dip_len * 3:
                continue
            # one dip per voiced stretch, roughly a third of the way in
            pos = a + int((b - a) * rng.uniform(0.25, 0.4))
            pos = min(pos, n - dip_len)
            shape = 1.0 - depth * np.hanning(dip_len)
            wander[pos : pos + dip_len] *= shape
    return x * wander


def apply_all(
    x: np.ndarray,
    sr: int,
    f0_track: np.ndarray,
    voiced: np.ndarray,
    genome: Genome,
    rng: np.random.Generator,
    sub_pulse_override_db: float | None = None,
) -> np.ndarray:
    """Run the effects stage in genome order.

    Room is NOT applied here — it is a filter-stage choice (F4-only bandwidth widening), because
    the genome puts it in the plant rather than in the effects rack.
    """
    y = x
    y = sub_pulse(y, sr, f0_track, voiced, genome, level_override_db=sub_pulse_override_db)
    y = analog_grain(y, sr, voiced, genome, rng)
    y = sibilant_damping(y, sr, genome)
    y = breath(y, sr, voiced, genome)
    return y
