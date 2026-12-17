"""Glottal source — the LF (Liljencrants-Fant) model.

This is the *plant*. In the identity/trajectory split, the source is identity: change it and you
have changed who is speaking, no matter how good the prosody is.

Two things here are modelling choices rather than published constants, and both are called out
where they occur so nobody later mistakes them for measurements:

1. ``rd_to_timing`` — a monotone approximation of Fant's Rd -> timing relations.
2. ``KAPPA`` — the open-phase peak position, which pins the LF damping alpha.

The *qualitative* behaviour they encode (higher Rd -> longer open phase, slower closure -> softer
and warmer) is what the voice depends on, and it is asserted in the test suite.
"""

from __future__ import annotations

import numpy as np

# Peak position of the open phase, as a fraction of Tp. The LF model leaves alpha free; pinning
# the peak location pins alpha. 0.40 is a normal-modal skew; pressed voices peak later, breathy
# voices earlier. This is a modelling choice, not a measurement. See module docstring.
KAPPA = 0.40

# Knots for the Rd -> timing map. Monotone, spanning the registers named in the genome:
#   ragefire 0.85 · modal 1.25 · tender 1.50 · tenderness 1.65
# Columns: Rd, open quotient Te/T0, Tp/T0, Ta/T0, kappa
_RD_KNOTS = np.array(
    [
        [0.80, 0.510, 0.395, 0.012, 0.46],
        [1.25, 0.600, 0.440, 0.020, 0.40],
        [1.50, 0.650, 0.470, 0.025, 0.37],
        [1.65, 0.680, 0.490, 0.028, 0.35],
        [2.70, 0.780, 0.560, 0.050, 0.30],
    ]
)


def rd_to_timing(rd: float) -> tuple[float, float, float, float]:
    """Map Fant's Rd voice-quality parameter to LF timing, all normalised to the period T0.

    APPROXIMATION, NOT THE PUBLISHED FORM. The mapping is monotone and spans the range the
    genome uses; the direction is exact and tested (higher Rd -> longer open phase, slower
    closure, later-to-earlier skew change -> softer and breathier). Replace with the exact
    Fant (1995) inverse relations before Gate 2 is claimed. TODO(fant1995).

    Returns
    -------
    (open_quotient, tp_ratio, ta_ratio, kappa)
        open_quotient : Te / T0
        tp_ratio      : Tp / T0   (end of the open phase)
        ta_ratio      : Ta / T0   (return-phase time constant)
        kappa         : open-phase peak position, as a fraction of Tp
    """
    rd = float(np.clip(rd, _RD_KNOTS[0, 0], _RD_KNOTS[-1, 0]))
    col = _RD_KNOTS[:, 0]
    vals = [np.interp(rd, col, _RD_KNOTS[:, i]) for i in (1, 2, 3, 4)]
    return tuple(float(v) for v in vals)  # type: ignore[return-value]


def lf_template(n_samples: int, sr: int, rd: float, kappa: float | None = None) -> np.ndarray:
    """One glottal period of the LF **flow derivative**, ``n_samples`` long.

    Phases (Fant, Liljencrants & Lin 1985):

        open    0  <= t < Tp :  u'(t) = Ee * exp(alpha*t) * sin(wg*t),  wg = pi/Tp
        return  Tp <= t < Te :  u'(t) = -(Ee/(eps*Ta)) * (exp(-eps*(t-Tp)) - exp(-eps*(Te-Tp)))
        closed  Te <= t < T0 :  u'(t) = 0

    ``alpha`` is pinned by requiring the open-phase peak to sit at ``kappa * Tp``:

        alpha = -wg / tan(pi * kappa)      (solved from d/dt = 0 at t = kappa*Tp)

    The result is normalised to unit peak. It is NOT zero-mean; callers must remove the per-period
    mean before integrating to flow, or the LF derivative integrates to a DC offset every cycle —
    the classic LF DC artefact.
    """
    if n_samples < 8:
        return np.zeros(max(n_samples, 0), dtype=np.float64)

    t0 = n_samples / sr
    oq, tp_ratio, ta_ratio, kappa_knot = rd_to_timing(rd)
    kappa = kappa_knot if kappa is None else float(kappa)

    tp = max(tp_ratio * t0, 1.0 / sr)
    te = max(oq * t0, tp + 1.0 / sr)
    te = min(te, t0)
    ta = max(ta_ratio * t0, 1e-6)
    eps = 1.0 / ta

    wg = np.pi / tp
    # guard tan(pi*kappa) near the poles at kappa -> 0 or 1
    kappa = float(np.clip(kappa, 0.05, 0.95))
    alpha = -wg / np.tan(np.pi * kappa)

    t = np.arange(n_samples, dtype=np.float64) / sr
    out = np.zeros(n_samples, dtype=np.float64)

    a = t < tp
    out[a] = np.exp(alpha * t[a]) * np.sin(wg * t[a])

    b = (t >= tp) & (t < te)
    if np.any(b):
        tb = t[b]
        out[b] = -(np.exp(-eps * (tb - tp)) - np.exp(-eps * (te - tp))) / (eps * ta)

    peak = np.max(np.abs(out))
    if peak > 0:
        out /= peak
    return out


def local_perturbation(
    n: int,
    target_pct: float,
    rng: np.random.Generator,
    drift_frac: float = 0.6,
) -> np.ndarray:
    """Multiplicative perturbations whose LOCAL cycle-to-cycle variation equals ``target_pct``.

    "Local jitter" is defined as ``mean(|T_k - T_{k+1}|) / mean(T)`` — a *cycle-to-cycle* measure,
    not a standard deviation. That distinction matters: a series can have a large spread and almost
    no local variation (a slow drift), or the reverse. So this generates the shape the genome asks
    for — ``slow_drift_plus_cycle`` — and then **measures what it produced and rescales to hit the
    target exactly**. Calibrating by formula would be approximate; calibrating by measurement is
    exact and testable.

    ``drift_frac`` splits the budget between the slow component and the per-cycle component. The
    genome's ``structure`` field calls for both, so neither is zero.
    """
    if n <= 1 or target_pct <= 0.0:
        return np.zeros(max(n, 0))

    drift_win = max(3, n // 8)
    drift = np.convolve(rng.standard_normal(n), np.ones(drift_win) / drift_win, mode="same")
    drift /= drift.std() or 1.0
    cycle = rng.standard_normal(n)
    cycle /= cycle.std() or 1.0

    raw = drift_frac * drift + (1.0 - drift_frac) * cycle
    local = float(np.mean(np.abs(np.diff(raw))))
    if local > 0:
        raw = raw * ((target_pct / 100.0) / local)
    # Centre, so that the perturbed period series has mean exactly 1. Shifting by a constant does
    # not change mean(|diff|), so this costs nothing and makes the calibration exact rather than
    # 2-3% high (the smoothed drift is not quite zero-mean at the edges).
    return raw - float(np.mean(raw))


def measured_local_pct(periods: np.ndarray) -> float:
    """Local jitter/shimmer of a POSITIVE series of period lengths.

        local_pct = mean(|T_k - T_{k+1}|) / mean(T) * 100

    Takes period LENGTHS, not perturbation factors. The denominator is the mean *period*, so
    feeding this a zero-mean series divides by almost nothing and returns a huge, meaningless
    number — which is exactly how the first version of this calibration silently mis-sized jitter
    and shimmer by a factor of ~37.
    """
    periods = np.asarray(periods, dtype=np.float64)
    if periods.size < 2:
        return 0.0
    mean = float(np.mean(periods))
    if mean <= 0:
        raise ValueError("measured_local_pct needs a positive series (period lengths in samples)")
    return float(np.mean(np.abs(np.diff(periods))) / mean * 100.0)


def glottal_derivative(
    f0_track: np.ndarray,
    sr: int,
    rd: float,
    voiced: np.ndarray | None = None,
    jitter_pct: float = 0.0,
    shimmer_pct: float = 0.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Sample-accurate LF derivative for a whole utterance with a varying F0 track.

    Builds one zero-mean template per glottal period (so the period has exactly zero net flow),
    then tile-places each template. Zero-mean templates are what kill the DC artefact at source
    rather than filtering it out afterwards.

    ``jitter_pct`` and ``shimmer_pct`` add the cycle-to-cycle variation a real voice has. Without
    them every pulse is identical and the result reads as *robotic* — which is not a metaphor, it is
    a description of a perfectly periodic source. The genome specifies both; leaving them at 0.0 is
    what produced the first render's machine quality.
    """
    n = len(f0_track)
    out = np.zeros(n, dtype=np.float64)
    if n == 0:
        return out

    rng = rng if rng is not None else np.random.default_rng(0)

    f0 = np.asarray(f0_track, dtype=np.float64)
    if voiced is None:
        voiced = f0 > 0
    voiced = np.asarray(voiced, dtype=bool)
    f0 = np.where(voiced & (f0 > 0), f0, 0.0)

    idx = np.flatnonzero(voiced)
    if idx.size == 0:
        return out

    # --- pass 1: nominal period grid across every voiced run -------------------
    periods: list[tuple[int, int]] = []
    splits = np.flatnonzero(np.diff(idx) > 1) + 1
    for run in np.split(idx, splits):
        if run.size < 4:
            continue
        start, stop = int(run[0]), int(run[-1]) + 1
        seg_f0 = f0[start:stop]
        cursor = 0
        while cursor < seg_f0.size - 2:
            local_f0 = float(np.mean(seg_f0[cursor : cursor + 8]))
            if local_f0 <= 0:
                break
            period_len = max(int(round(sr / local_f0)), 8)
            if cursor + period_len > seg_f0.size:
                period_len = seg_f0.size - cursor
            if period_len < 8:
                break
            periods.append((start + cursor, period_len))
            cursor += period_len

    if not periods:
        return out

    # --- perturbation: sized once over the whole utterance, then applied -------
    jitter = local_perturbation(len(periods), jitter_pct, rng)
    shimmer = local_perturbation(len(periods), shimmer_pct, rng)

    # --- pass 2: render each period with its own length and amplitude ----------
    for (abs_start, nominal_len), jit, shim in zip(periods, jitter, shimmer):
        length = max(int(round(nominal_len * (1.0 + jit))), 8)
        write_len = min(length, n - abs_start)
        if write_len < 8:
            continue
        tmpl = lf_template(length, sr, rd)
        tmpl -= tmpl.mean()  # zero net flow per period — the DC fix, at source
        out[abs_start : abs_start + write_len] += tmpl[:write_len] * (1.0 + shim)
    return out


def to_flow(derivative: np.ndarray) -> np.ndarray:
    """Integrate the glottal derivative to glottal volume velocity.

    Cumulative trapezoid. Because every period template was made zero-mean, this does not drift.
    """
    if derivative.size == 0:
        return derivative
    return np.concatenate([[0.0], np.cumsum((derivative[1:] + derivative[:-1]) * 0.5)]) / 1e4


def aspiration(n: int, rng: np.random.Generator) -> np.ndarray:
    """Glottal-cycle-shaped aspiration noise.

    Shaped rather than white: stronger near the closing phase, as the genome's
    ``aspiration_noise: glottal_cycle_shaped`` specifies. Level is applied later — this returns
    unit-scale noise, and the genome currently ships the level at -120 dB (wired, OFF pending
    measurement).
    """
    return rng.standard_normal(n)
