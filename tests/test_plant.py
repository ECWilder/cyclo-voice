"""Plant tests — the physics the voice is built on.

These are the checks that must stay green no matter what the voice sounds like. Each one exists
because getting it wrong is silent: a wrong resonator gain, a drifting source, or a non-monotone
Rd map all produce *plausible audio* while quietly changing who is speaking.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cyclo_voice.filter import peak_gain, pole_radius, radiation, resonator_coeffs  # noqa: E402
from cyclo_voice.genome import GenomeError, load_genome  # noqa: E402
from cyclo_voice.source import glottal_derivative, lf_template, rd_to_timing, to_flow  # noqa: E402

SR = 48000
FORMANTS = [(300, 80), (450, 80), (1500, 100), (2450, 130), (3250, 364), (5000, 300)]


@pytest.mark.parametrize("f_hz,bw_hz", FORMANTS)
def test_resonator_has_unity_peak_gain(f_hz, bw_hz):
    """Every formant must contribute equally at its own resonance.

    The obvious Klatt coefficient (``A = 1 - B - C``) normalises at DC instead, which makes a
    300 Hz resonator ~4x louder than a 1500 Hz one and skews every vowel toward F1. This test is
    what stops that regression.
    """
    assert abs(peak_gain(f_hz, bw_hz, SR) - 1.0) < 0.02


def test_dc_normalised_form_really_is_wrong():
    """Guard the guard: prove the DC form would fail the test above, so this is not a no-op."""
    f_hz, bw_hz = 1500.0, 100.0
    r = pole_radius(bw_hz, SR)
    theta = 2 * np.pi * f_hz / SR
    b, c = 2 * r * np.cos(theta), -(r**2)
    a_dc = 1.0 - b - c
    from scipy import signal

    _, h = signal.freqz([a_dc], [1.0, -b, -c], worN=8192)
    assert np.max(np.abs(h)) > 3.0, "the DC form should badly overshoot a high formant"


@pytest.mark.parametrize("rd", [0.85, 1.25, 1.5, 1.65])
def test_lf_open_phase_peaks_where_kappa_says(rd):
    """alpha is pinned by requiring the peak at kappa*Tp; verify it actually lands there."""
    n = 2000
    tmpl = lf_template(n, SR, rd)
    _oq, tp_ratio, _ta, kappa = rd_to_timing(rd)
    tp_samples = tp_ratio * n
    peak_at = float(np.argmax(tmpl)) / tp_samples
    assert abs(peak_at - kappa) < 0.06


def test_rd_mapping_is_monotone():
    """Higher Rd means longer open phase and slower closure — softer and warmer.

    The knot values are an approximation of Fant's inverse relations, but this direction is the
    part the voice depends on, so it is asserted rather than assumed.
    """
    rds = np.linspace(0.85, 2.7, 25)
    oq = [rd_to_timing(r)[0] for r in rds]
    ta = [rd_to_timing(r)[2] for r in rds]
    assert all(b > a for a, b in zip(oq, oq[1:])), "open quotient must increase with Rd"
    assert all(b > a for a, b in zip(ta, ta[1:])), "return-phase constant must increase with Rd"


def test_lf_period_can_be_made_zero_mean():
    """The DC artefact is fixed at source by removing each period's mean before integration."""
    for rd in (0.85, 1.25, 1.65):
        t = lf_template(1000, SR, rd)
        assert abs(t.mean()) > 0.05, "raw LF period should carry a real DC offset"
        assert abs((t - t.mean()).mean()) < 1e-12


def test_source_does_not_drift_over_a_long_run():
    """Two seconds of source must not accumulate DC — that was a real bug in the sibling project."""
    f0 = np.full(int(2.0 * SR), 104.0)
    d = glottal_derivative(f0, SR, 1.5)
    flow = to_flow(d)
    assert abs(d.mean()) < 1e-6
    assert abs(flow[-1]) < 0.01 * max(np.max(np.abs(flow)), 1e-9)


def test_radiation_at_zero_is_identity():
    x = np.random.default_rng(0).standard_normal(500)
    assert np.allclose(radiation(x, 0.0), x)


def test_genome_loads_and_reports_identity():
    g = load_genome()
    assert g.name == "Cyclo"
    assert g.f0_hz == pytest.approx(104.0)
    assert g.status == "proposal", "an uncalibrated genome must not claim to be adopted"
    assert g.raw["meta"]["veto_holder"] == "Ris"


def test_genome_rejects_a_voice_with_no_owner():
    raw = dict(load_genome().raw)
    raw = {**raw, "meta": {**raw["meta"], "veto_holder": None}}
    with pytest.raises(GenomeError, match="veto"):
        from cyclo_voice.genome import Genome

        Genome(raw)


def test_genome_rejects_out_of_range_rd():
    from cyclo_voice.genome import Genome

    raw = load_genome().raw
    broken = {**raw, "source": {**raw["source"], "rd": {**raw["source"]["rd"], "default": 9.0}}}
    with pytest.raises(GenomeError, match="Rd"):
        Genome(broken)
