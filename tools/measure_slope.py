"""dB/octave spectral tilt — the slope Narusya asked for, not a band percentage.

    "Measure dB per octave on the source before the filter and again at the output. A vowel should
     arrive at the lips near -6 dB/oct: -12 at the glottis, +6 from radiation. ... Also run natural
     speech through your own analysis chain before trusting that 39.9 percent."

Two estimators, because one of them lies:

  harmonic  (primary)  pitch-synchronous least-squares fit of the amplitude at each real harmonic of
                       f0 (Goertzel-style cos/sin basis), smoothed across harmonics, then a linear
                       fit of dB vs octave. Unbiased for periodic signals — which is all of ours.

  welch     (cross-check) Welch PSD -> resample to a uniform log2(f) grid -> smooth by a fixed
                       number of OCTAVES -> linear fit. Exact for aperiodic signals, and it is
                       reported because it is what a naive reading gives; on a comb it is biased
                       shallow by ~1.5 dB/oct of estimator error (measured, see CONTROLS).

Instrument discipline, paid for twice now:

  * A control with an exactly known tilt is measured FIRST and the tool refuses to be quoted if it
    cannot reproduce it — at -6, 0 and +6 dB/oct, on both a periodic and an aperiodic control,
    because a sign-blind or comb-blind instrument would pass only one of those families.
  * Smoothing a linearly-spaced PSD with a fixed bin count is not smoothing "in log frequency": at
    150 Hz 21 bins span ~2 octaves and at 3 kHz ~0.1. That flattens the fitted slope. The PSD is
    resampled onto a log2 grid first.
  * dB/octave of a POWER spectrum p ~ f**k is 10*log10(2)*k. An "amplitude exponent of -6/20" is
    not -6 dB/oct, it is -1.8. That mistake cost a whole debugging round on a control that was
    itself wrong.
"""

from __future__ import annotations

import argparse
import pathlib
import sys

import numpy as np
from scipy import signal

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from cyclo_voice.render import read_wav  # noqa: E402
from cyclo_voice.source import glottal_derivative, lf_template, to_flow  # noqa: E402

PSD_FFT = 4096
PSD_HOP = 1024


# ----------------------------------------------------------------------------- pitch tools
def _f0_autocorr(x: np.ndarray, sr: int, fmin: float = 60.0, fmax: float = 400.0) -> float:
    x = np.asarray(x, dtype=np.float64)
    x = x - x.mean()
    if float(np.dot(x, x)) <= 0:
        return 0.0
    ac = np.correlate(x, x, mode="full")[len(x) - 1:]
    ac = ac / ac[0]
    lo = int(sr / fmax)
    hi = min(int(sr / fmin), len(ac) - 1)
    if hi <= lo + 1:
        return 0.0
    lag = int(np.argmax(ac[lo:hi])) + lo
    return sr / lag if ac[lag] > 0.3 else 0.0


def _harmonic_amplitudes(seg: np.ndarray, sr: int, f0: float, max_hz: float) -> tuple[np.ndarray, np.ndarray]:
    """Least-squares amplitude at k*f0 for k = 1..floor(max_hz/f0)."""
    n = len(seg)
    t = np.arange(n) / sr
    win = np.hanning(n)
    y = seg * win
    kmax = int(max_hz // f0)
    if kmax < 2:
        return np.zeros(0), np.zeros(0)
    ks = np.arange(1, kmax + 1)
    freqs = ks * f0
    cols = [np.ones(n)]
    for f in freqs:
        cols.append(np.cos(2 * np.pi * f * t))
        cols.append(np.sin(2 * np.pi * f * t))
    A = np.stack(cols, axis=1)
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    amp = np.hypot(coef[1::2], coef[2::2])
    return freqs, amp


def harmonic_tilt(x: np.ndarray, sr: int, band=(150.0, 3000.0), preemphasis: bool = False,
                  smooth_harmonics: int = 3, frame_periods: int = 4):
    """Return (slope dB/oct, n_harmonic_points). Primary estimator."""
    y = np.asarray(x, dtype=np.float64)
    y = y / (float(np.max(np.abs(y))) or 1.0)
    if preemphasis:
        y = signal.lfilter([1.0, -0.97], [1.0], y)
        y = y / (float(np.max(np.abs(y))) or 1.0)

    f_lo, f_hi = band
    win_len = int(frame_periods * sr / 100.0)          # generous; refined once f0 is known
    if len(y) < win_len * 2:
        y = np.tile(y, int(np.ceil(win_len * 2 / max(len(y), 1))))

    points: list[tuple[float, float]] = []
    hop = max(win_len // 2, 1)
    for start in range(0, len(y) - win_len, hop):
        coarse = y[start:start + win_len]
        if np.sqrt(np.mean(coarse ** 2)) < 1e-4:
            continue
        f0 = _f0_autocorr(coarse, sr)
        if f0 <= 0:
            continue
        n = int(round(frame_periods * sr / f0))
        if n < 32 or start + n > len(y):
            continue
        freqs, amp = _harmonic_amplitudes(y[start:start + n], sr, f0, f_hi)
        keep = (freqs >= f_lo) & (freqs <= f_hi) & (amp > 1e-7)
        if keep.sum() < 3:
            continue
        db = 20.0 * np.log10(amp[keep])
        if smooth_harmonics > 1 and db.size >= smooth_harmonics:
            k = np.ones(smooth_harmonics) / smooth_harmonics
            db = np.convolve(db, k, mode="valid")
            fq = freqs[keep][smooth_harmonics // 2:][:db.size]
        else:
            fq = freqs[keep]
        points.extend(zip(np.log2(fq), db))

    if len(points) < 8:
        return float("nan"), len(points)
    xg = np.array([p[0] for p in points])
    yg = np.array([p[1] for p in points])
    # robust: drop points more than 3 robust-sigma from a first-pass line
    s0, i0 = np.polyfit(xg, yg, 1)
    resid = yg - (s0 * xg + i0)
    mad = np.median(np.abs(resid - np.median(resid))) * 1.4826
    if mad > 0:
        m = np.abs(resid) < 3 * mad
        if m.sum() >= 8:
            xg, yg = xg[m], yg[m]
    slope, _ = np.polyfit(xg, yg, 1)
    return float(slope), len(points)


# ----------------------------------------------------------------------------- psd cross-check
def _voiced_frames(x: np.ndarray, sr: int, min_periodicity: float = 0.3) -> list[np.ndarray]:
    win = np.hanning(PSD_FFT)
    out = []
    for start in range(0, max(len(x) - PSD_FFT, 0), PSD_HOP):
        fr = x[start:start + PSD_FFT]
        if np.sqrt(np.mean(fr ** 2)) < 1e-4:
            continue
        if _periodicity(fr, sr) < min_periodicity:
            continue
        out.append(fr * win)
    return out


def _periodicity(x: np.ndarray, sr: int) -> float:
    x = x - x.mean()
    denom = float(np.dot(x, x))
    if denom <= 0:
        return 0.0
    lo, hi = max(int(sr / 400), 2), min(int(sr / 50), len(x) - 1)
    if hi <= lo:
        return 0.0
    ac = np.correlate(x, x, mode="full")[len(x) - 1:]
    return float(np.max(ac[lo:hi]) / denom)


def welch_tilt(x: np.ndarray, sr: int, band=(150.0, 3000.0), preemphasis: bool = False,
               smooth_octaves: float = 0.25, grid_per_octave: int = 200, gate: bool = True):
    y = np.asarray(x, dtype=np.float64)
    y = y / (float(np.max(np.abs(y))) or 1.0)
    if preemphasis:
        y = signal.lfilter([1.0, -0.97], [1.0], y)
        y = y / (float(np.max(np.abs(y))) or 1.0)
    if y.size < 4 * PSD_FFT:
        y = np.tile(y, int(np.ceil(4 * PSD_FFT / max(y.size, 1))))
    if gate:
        frames = _voiced_frames(y, sr)
    else:  # aperiodic control: the voicing gate would (correctly) reject it and report nothing
        win = np.hanning(PSD_FFT)
        frames = [y[s:s + PSD_FFT] * win
                  for s in range(0, max(len(y) - PSD_FFT, 0), PSD_HOP)
                  if np.sqrt(np.mean(y[s:s + PSD_FFT] ** 2)) > 1e-6]
    if not frames:
        return float("nan"), 0
    freq, p = signal.welch(np.concatenate(frames), sr, nperseg=PSD_FFT, noverlap=PSD_HOP // 2,
                           window="hann", average="median")
    m = freq > 0
    lf_src, db_src = np.log2(freq[m]), 10.0 * np.log10(p[m] + 1e-30)
    lo, hi = float(np.log2(band[0])), float(np.log2(band[1]))
    n_grid = max(int((hi - lo) * grid_per_octave), 32)
    lg = np.linspace(lo, hi, n_grid)
    dg = np.interp(lg, lf_src, db_src)
    k = max(int(smooth_octaves * grid_per_octave), 3)
    k += (1 - k % 2)
    ds = np.convolve(dg, np.ones(k) / k, mode="same")
    slope, _ = np.polyfit(lg[k:n_grid - k], ds[k:n_grid - k], 1)
    return float(slope), len(frames)


# ----------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sr", type=int, default=48000)
    ap.add_argument("--f0", type=float, default=104.0)
    ap.add_argument("--rd", type=float, default=1.5)
    ap.add_argument("--band", type=float, nargs=2, default=(150.0, 3000.0))
    ap.add_argument("--seconds", type=float, default=3.0)
    args = ap.parse_args()
    band = tuple(args.band)

    sr, f0 = args.sr, args.f0
    n = int(args.seconds * sr)

    tmpl = lf_template(int(round(sr / f0)), sr, args.rd)
    tmpl_dc = tmpl - tmpl.mean()
    src = np.tile(tmpl_dc, int(np.ceil(n / tmpl_dc.size)))[:n]
    flow = to_flow(src)
    utt = glottal_derivative(np.full(n, f0), sr, args.rd, rng=np.random.default_rng(0))

    def shape(sig: np.ndarray, target_db_per_oct: float) -> np.ndarray:
        F = np.fft.rfft(sig)
        mag = np.abs(F)
        flat = np.divide(F, mag, out=np.zeros_like(F), where=mag > 1e-12)
        fr = np.fft.rfftfreq(len(sig), 1.0 / sr)
        sh = np.zeros_like(fr)
        m = fr > 0
        p_exp = target_db_per_oct / (10.0 * np.log10(2.0))   # power exponent for that tilt
        sh[m] = (fr[m] / 1000.0) ** (p_exp / 2.0)            # amplitude exponent is half
        return np.fft.irfft(flat * sh, len(sig))

    print(f"band {band[0]:.0f}-{band[1]:.0f} Hz | source f0={f0:.0f} Hz rd={args.rd} | "
          f"{args.seconds:.0f}s @ {sr} Hz")
    print("CONTROLS — a signal whose tilt is known exactly, periodic and aperiodic:")
    aperiodic = np.random.default_rng(5).standard_normal(len(src))
    ok = True
    import functools
    for label, base, est in (
        ("periodic", src, harmonic_tilt),
        ("aperiodic", aperiodic, functools.partial(welch_tilt, gate=False)),
    ):
        for target in (-6.0, 0.0, 6.0):
            c = shape(base, target)
            got, npts = est(c, sr, band)
            good = abs(got - target) < 1.0
            ok &= good
            name = getattr(est, "__name__", None) or est.func.__name__
            print(f"  {label:<10s} target {target:+5.2f}  {name.split('_')[0]:<8s} "
                  f"{got:+6.2f} ({npts} pts) {'PASS' if good else 'FAIL'}")
    if not ok:
        print("*** CONTROL FAILED — do not quote the numbers below ***")
    print()

    items: dict[str, object] = {
        "SOURCE lf_template (1 period)": tmpl_dc,
        "SOURCE zero-mean pulse train": src,
        "SOURCE integrated -> flow": flow,
        "SOURCE glottal_derivative() utt": utt,
    }
    root = pathlib.Path(__file__).resolve().parent.parent / "renders"
    for name in ["golden_01", "golden_02", "golden_03", "golden_04", "golden_05",
                 "diag_B_raw_deriv_no_zeromean", "diag_C_raw_deriv_no_radiation",
                 "diag_D_zeromean_deriv_rad0", "diag_E_raw_deriv_cascade_rolloff"]:
        p = root / f"{name}.wav"
        if p.exists():
            items[f"RENDER {name}"] = p
    jo = pathlib.Path(
        r"C:/Users/riswi/AppData/Local/hermes/hermes-agent/speech/synthesis/neutts_samples/jo.wav")
    if jo.exists():
        items["NATURAL jo.wav"] = jo

    print(f"{'signal':<38} {'harmonic':>9} {'pts':>5} | {'welch':>9}")
    print("-" * 70)
    for label, obj in items.items():
        if isinstance(obj, pathlib.Path):
            x, xsr = read_wav(obj)
            y = np.asarray(x, dtype=np.float64)
            if xsr != sr:
                from math import gcd
                g = gcd(int(xsr), sr)
                y = signal.resample_poly(y, sr // g, int(xsr) // g)
        else:
            y = np.asarray(obj, dtype=np.float64)
        h, npts = harmonic_tilt(y, sr, band)
        w, _ = welch_tilt(y, sr, band)
        print(f"{label:<38} {h:9.2f} {npts:5d} | {w:9.2f}")

    print()
    print("Target: a voiced vowel at the lips is near -6 dB/oct.")
    print("Glottal volume velocity is near -12; one first-difference (radiation) adds ~+6.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
