"""Vocal-tract filter — Klatt-style resonators.

Two branches, as the genome's ``architecture: hybrid_klatt`` specifies:

* **cascade** — series of unity-peak-gain 2-pole resonators. Correct for sonorants (vowels,
  glides, liquids), where the relative formant amplitudes fall out of the cascade.
* **parallel** — weighted sum of resonators. Correct for fricatives and bursts, whose sources are
  not a glottal pulse and so do not obey the cascade's amplitude relations.

**Unity PEAK gain, not unity DC gain.** The textbook Klatt coefficient ``A = 1 - B - C`` gives
unity gain at DC, which means a resonator at F1=300 Hz is *far* louder than one at F2=1500 Hz — the
F1 resonator's pole sits closer to DC, so the DC-normalised coefficient over-amplifies it. That
skews every vowel toward the first formant. The coefficient used here normalises at the pole angle
instead, so a 300 Hz formant and a 1500 Hz formant contribute comparably.
"""

from __future__ import annotations

import numpy as np
from scipy import signal


def pole_radius(bw_hz: float, sr: int) -> float:
    """Pole radius for a target -3 dB bandwidth: r = exp(-pi * BW / sr)."""
    return float(np.exp(-np.pi * bw_hz / sr))


def resonator_coeffs(f_hz: float, bw_hz: float, sr: int) -> tuple[float, float, float]:
    """Two-pole resonator ``H(z) = A / (1 - B z^-1 - C z^-2)`` with unity PEAK gain.

    With ``r = exp(-pi*BW/sr)`` and ``theta = 2*pi*f/sr``:

        B = 2 r cos(theta)
        C = -r^2
        A = (1 - r) * sqrt(1 - 2 r cos(2 theta) + r^2)

    The ``A`` above is the analytic peak-gain inverse: ``|H|`` at ``omega = theta`` equals 1
    exactly (the derivations collapse to ``A / ((1-r) sqrt(1 - 2r cos2theta + r^2))``). Look at
    the low frequencies instead and the same ``A`` gives the gentle roll-off a formant should
    have, rather than the 1600x-at-F1 blow-up the DC-normalised form produces.
    """
    f = float(np.clip(f_hz, 1.0, sr / 2 - 1.0))
    bw = float(max(bw_hz, 1.0))
    r = pole_radius(bw, sr)
    theta = 2.0 * np.pi * f / sr
    b = 2.0 * r * np.cos(theta)
    c = -(r**2)
    a = (1.0 - r) * np.sqrt(max(1.0 - 2.0 * r * np.cos(2.0 * theta) + r**2, 1e-12))
    return float(a), float(b), float(c)


def peak_gain(f_hz: float, bw_hz: float, sr: int, n: int = 8192) -> float:
    """Measured peak magnitude of the resonator — used by tests to prove unity gain."""
    a, b, c = resonator_coeffs(f_hz, bw_hz, sr)
    w, h = signal.freqz([a], [1.0, -b, -c], worN=n)
    return float(np.max(np.abs(h)))


def apply_resonator(x: np.ndarray, coeffs: tuple[float, float, float]) -> np.ndarray:
    a, b, c = coeffs
    return signal.lfilter([a], [1.0, -b, -c], x)


def apply_antiresonator(x: np.ndarray, coeffs: tuple[float, float, float]) -> np.ndarray:
    """Inverse of ``apply_resonator`` — a spectral zero. Needed for nasal place cues; not yet
    used by the vowel path (nasals are handled as parallel-branch loci for now)."""
    a, b, c = coeffs
    return signal.lfilter([1.0, -b, -c], [a], x)


def cascade(
    x: np.ndarray,
    formants: list[tuple[float, float]],
    sr: int,
) -> np.ndarray:
    """Series of unity-peak resonators. ``formants`` is [(hz, bw), ...] in F1..Fn order."""
    y = x
    for f_hz, bw_hz in formants:
        y = apply_resonator(y, resonator_coeffs(f_hz, bw_hz, sr))
    return y


def parallel(
    x: np.ndarray,
    formants: list[tuple[float, float]],
    amplitudes: list[float],
    sr: int,
) -> np.ndarray:
    """Weighted sum of resonators — for sources that are not glottal pulses."""
    if len(formants) != len(amplitudes):
        raise ValueError("formants and amplitudes must be the same length")
    out = np.zeros_like(x)
    for (f_hz, bw_hz), amp in zip(formants, amplitudes):
        if amp == 0.0:
            continue
        out += amp * apply_resonator(x, resonator_coeffs(f_hz, bw_hz, sr))
    return out


def radiation(x: np.ndarray, amount: float = 1.0) -> np.ndarray:
    """Lip radiation: the first difference, ``1 - z^-1``, at ``amount`` of full strength.

    Applied once, to the whole cascade output. The LF source already carries its glottal tilt, so
    this is the radiation term proper rather than a second differentiation.
    """
    if amount <= 0.0:
        return x
    diff = np.diff(x, prepend=x[:1])
    return (1.0 - amount) * x + amount * diff


def bandwidth_widen(
    formants: list[tuple[float, float]],
    indices: list[int],
    factor: float,
) -> list[tuple[float, float]]:
    """Multiply the bandwidth of the named formant indices.

    This is where the genome's identity signature lives: ``global: 1.0`` with ``f4_only: 1.4``.
    Widening only F4 buys the sense of a larger space; widening everything (as a certain sibling
    genome does at 1.3) starts smearing vowel identity, because F1/F2 bandwidths *are* vowel
    identity.
    """
    out = list(formants)
    for i in indices:
        if 0 <= i < len(out):
            f_hz, bw_hz = out[i]
            out[i] = (f_hz, bw_hz * factor)
    return out
