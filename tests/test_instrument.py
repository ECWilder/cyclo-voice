"""Instrument tests — the measurement apparatus must itself be verifiable.

A transposed LPC design matrix once produced confident, plausible, *identically wrong* formant
numbers for three different inputs, and the search went after a renderer bug that did not exist.
So the instrument gets its own test, and it must be able to fail.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

_spec = importlib.util.spec_from_file_location("measure_formants", ROOT / "tools" / "measure_formants.py")
mf = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mf)


@pytest.mark.parametrize("name,targets", list(mf.CONTROLS.items()))
def test_lpc_reads_known_formants(name, targets):
    """Synthetic cascade with known formants must be read back within tolerance."""
    measured = mf.lpc_formants(mf.synth_control(targets))[:4]
    for t in targets:
        assert any(abs(t - m) < mf.TOL_HZ for m in measured), (
            f"{name}: intended {t} Hz not found in {[round(v) for v in measured]}"
        )


def test_instrument_fails_on_a_transposed_design_matrix():
    """Reproduce the historical bug and assert the instrument would have caught it.

    If this ever passes, the selftest has stopped being able to fail and every measurement it
    produces is worthless.
    """
    from scipy import signal

    def broken(frame, order=mf.ORDER, fs=mf.DS, pre=0.97):
        frame = frame - frame.mean()
        a = signal.lfilter([1.0, -pre], [1.0], frame * np.hanning(len(frame)))
        n = len(a)
        X = np.array([a[i : i + order] for i in range(n - order)])  # forward, not reversed
        coef, *_ = np.linalg.lstsq(X, a[order:], rcond=None)
        roots = np.roots(np.concatenate([[1.0], -coef]))
        out = []
        for r in roots:
            if abs(np.imag(r)) < 1e-9:
                continue
            f = float(np.arctan2(np.imag(r), np.real(r)) * fs / (2 * np.pi))
            if 150.0 < f < 0.95 * fs / 2:
                out.append(f)
        return sorted(out)

    readings = {n: broken(mf.synth_control(t))[:3] for n, t in mf.CONTROLS.items()}
    f1 = [v[0] for v in readings.values()]
    assert max(f1) - min(f1) < 100.0, (
        "the transposed version should be nearly INSENSITIVE to the input — that is its signature. "
        "If it now discriminates, the historical bug no longer reproduces and this test must be re-derived."
    )

    def passes(vals, targets):
        return sum(1 for t in targets if any(abs(t - v) < mf.TOL_HZ for v in vals)) == len(targets)

    broken_hits = sum(1 for n, t in mf.CONTROLS.items() if passes(readings[n], t))
    good_hits = sum(
        1 for n, t in mf.CONTROLS.items() if passes(mf.lpc_formants(mf.synth_control(t))[:3], t)
    )
    assert broken_hits <= 1, f"broken instrument unexpectedly passed {broken_hits}/4 controls"
    assert good_hits == len(mf.CONTROLS), f"fixed instrument only passed {good_hits}/4 controls"


def test_selftest_entry_point_passes():
    assert mf.selftest(verbose=False) is True
