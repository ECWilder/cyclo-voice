"""LPC formant measurement — a VALIDATED instrument.

This exists as a first-class tool because a broken version of it cost a whole debugging session.
The failure mode is worth stating precisely, since it is the exact trap the method warns about:

    A transposed design matrix still produced a valid least-squares solve, still produced roots,
    and still reported plausible-looking formant numbers — **identically wrong for every input**.
    It read 1068/2145/3190 for /ɑ/, /i/ AND /u/, which looked exactly like "the renderer has
    static formants" and sent the search after a renderer bug that did not exist.

So the rule here is the same as for Gate 1: **an instrument that cannot fail is not an instrument.**
``--selftest`` renders synthetic cascades with known formants and refuses to report anything else
unless it reads them back within tolerance.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from scipy import signal

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cyclo_voice.filter import resonator_coeffs  # noqa: E402
from cyclo_voice.render import read_wav  # noqa: E402

DS = 16000
ORDER = 16
TOL_HZ = 120.0

CONTROLS = {
    "aa": (780, 1250, 2700),
    "i": (400, 2400, 3200),
    "u": (430, 1000, 2500),
    "schwa": (500, 1480, 2450),
}


def lpc_formants(frame: np.ndarray, order: int = ORDER, fs: int = DS, pre: float = 0.97) -> list[float]:
    """Formants of one frame.

    The design matrix rows are ``[x[n-1] .. x[n-p]]`` predicting ``x[n]``, so the AR polynomial is
    ``1 - sum(c_k z^-k)``. Getting the row order wrong is silent — see the module docstring.
    """
    frame = np.asarray(frame, dtype=np.float64)
    frame = frame - frame.mean()
    if np.sqrt(np.mean(frame**2)) < 1e-9:
        return []
    a = signal.lfilter([1.0, -pre], [1.0], frame * np.hanning(len(frame)))
    n = len(a)
    if n <= order + 2:
        return []
    X = np.array([a[i + order - 1 :: -1][:order] for i in range(n - order)])
    coef, *_ = np.linalg.lstsq(X, a[order:], rcond=None)
    roots = np.roots(np.concatenate([[1.0], -coef]))
    out: list[float] = []
    for r in roots:
        if abs(np.imag(r)) < 1e-9:
            continue
        f = float(np.arctan2(np.imag(r), np.real(r)) * fs / (2 * np.pi))
        bw = -float(np.log(max(abs(r), 1e-12))) * fs / np.pi
        if 150.0 < f < 0.95 * fs / 2 and bw < 700.0:
            out.append(f)
    return sorted(out)


def synth_control(formants: tuple[float, float, float], fs: int = DS, n: int = 12000, f0: float = 104.0):
    exc = np.zeros(n)
    exc[:: int(round(fs / f0))] = 1.0
    y = exc
    for f, bw in zip(formants, (80, 100, 130)):
        A, B, C = resonator_coeffs(f, bw, fs)
        y = signal.lfilter([A], [1.0, -B, -C], y)
    return y


def selftest(verbose: bool = True) -> bool:
    all_ok = True
    for name, tgt in CONTROLS.items():
        meas = lpc_formants(synth_control(tgt))[:4]
        hits = sum(1 for t in tgt if any(abs(t - m) < TOL_HZ for m in meas))
        ok = hits == 3
        all_ok &= ok
        if verbose:
            print(
                f"  {name:<6} intended {list(tgt)}  measured {[round(v) for v in meas]}"
                f"   {hits}/3  {'OK' if ok else 'FAIL'}"
            )
    return all_ok


def track(path: str, hop_ms: float = 20.0, win_ms: float = 25.0) -> tuple[np.ndarray, np.ndarray, int]:
    """Frame-wise formant track. Rows are padded to 4 columns with NaN so the result is rectangular."""
    x, sr = read_wav(path)
    xd = signal.resample_poly(x, DS, sr)
    win, hop = int(win_ms / 1000 * DS), int(hop_ms / 1000 * DS)
    times, formants = [], []
    for start in range(0, len(xd) - win, hop):
        f = lpc_formants(xd[start : start + win])
        if len(f) >= 3:
            times.append(start / DS)
            formants.append([*f[:4], *([float("nan")] * 4)][:4])
    if not times:
        return np.zeros(0), np.zeros((0, 4)), DS
    return np.array(times), np.array(formants, dtype=np.float64), DS


def main() -> int:
    ap = argparse.ArgumentParser(description="LPC formant measurement (validated instrument).")
    ap.add_argument("wav", nargs="?", help="audio file to measure")
    ap.add_argument("--selftest", action="store_true", help="validate the instrument and exit")
    ap.add_argument("--hop-ms", type=float, default=20.0)
    args = ap.parse_args()

    print("instrument self-test (synthetic cascades, known formants):")
    valid = selftest()
    print("  INSTRUMENT:", "VALID" if valid else "BROKEN — do not trust any number below")
    if not valid:
        return 1
    if args.selftest or not args.wav:
        return 0

    print()
    t, f, fs = track(args.wav, hop_ms=args.hop_ms)
    print(f"{args.wav}: {len(t)} frames with >=3 formants")
    print(f"{'t(s)':>6} {'F1':>7} {'F2':>7} {'F3':>7} {'F4':>7}")
    for i in range(0, len(t), max(1, len(t) // 25)):
        row = f[i]
        print(f"{t[i]:6.3f} " + " ".join(f"{v:7.0f}" for v in row[:4]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
