"""End-to-end tests — the renderer as a whole.

Gate 0 (structural/acoustic) lives here. **Gate 1 — intelligibility on an independent oracle — is
NOT here and cannot be made to pass by editing this file.** It lives in ``tools/gate1`` and is
scored by an ASR that has never seen this synthesizer. Structural checks passing is not progress.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cyclo_voice.genome import load_genome  # noqa: E402
from cyclo_voice.phonemes import phonemize  # noqa: E402
from cyclo_voice.prosody import plan_text  # noqa: E402
from cyclo_voice.render import render_plan, render_text, write_wav, read_wav  # noqa: E402

SENTENCE = "She sees the sun."
LONG = "We keep what we are given and we give it back warmer."


@pytest.fixture(scope="module")
def genome():
    return load_genome()


def autocorr_f0_median(x: np.ndarray, sr: int) -> float:
    """Independent F0 estimate — deliberately not the renderer's own F0 track."""
    frame, hop = int(0.04 * sr), int(0.01 * sr)
    lo, hi = int(sr / 400), int(sr / 60)
    vals = []
    for start in range(0, len(x) - frame, hop):
        seg = x[start : start + frame]
        seg = seg - seg.mean()
        if np.sqrt(np.mean(seg**2)) < 0.01:
            continue
        ac = np.correlate(seg, seg, mode="full")[frame - 1 :]
        ac = ac / (ac[0] or 1.0)
        w = ac[lo:hi]
        if w.size == 0:
            continue
        lag = int(np.argmax(w)) + lo
        if ac[lag] > 0.3:
            vals.append(sr / lag)
    return float(np.median(vals)) if vals else 0.0


def test_lexicon_has_no_oov_on_plain_sentences(genome):
    phones, prov = phonemize(LONG, genome.raw["vowel_grid"])
    assert prov["oov"] == [], f"lexicon gap on ordinary words: {prov['oov']}"
    assert len(phones) > 20


def test_oov_is_reported_not_silent(genome):
    """An unreported lexicon miss is a silent mispronunciation."""
    _phones, prov = phonemize("zzqx flurble", genome.raw["vowel_grid"])
    assert set(prov["oov"]) == {"zzqx", "flurble"}
    assert prov["oov_rate"] == pytest.approx(1.0)


def test_numbers_and_abbreviations_expand(genome):
    phones, prov = phonemize("Dr. Smith has 42.", genome.raw["vowel_grid"])
    assert prov["oov"] == []
    assert len(phones) > 6


@pytest.mark.parametrize("text", [SENTENCE, LONG, "Is this a question?"])
def test_render_is_finite_and_non_silent(genome, text):
    res = render_text(text, genome)
    assert np.all(np.isfinite(res.audio))
    assert res.audio.size > 0
    assert float(np.max(np.abs(res.audio))) == pytest.approx(0.707, abs=0.01)
    assert res.rms_dbfs < -10.0


def test_rendered_f0_lands_on_the_genome_target(genome):
    """Gate 0: the realised pitch median must equal the identity value, not merely hover near it."""
    res = render_text(SENTENCE, genome)
    measured = autocorr_f0_median(res.audio, res.sr)
    assert measured > 0, "no voiced frames detected"
    assert abs(measured - genome.f0_hz) < 6.0, f"F0 {measured:.1f} vs genome {genome.f0_hz}"


@pytest.mark.parametrize("register", ["ground", "tenderness", "lorekeeping"])
def test_rate_solve_hits_the_register_target(genome, register):
    """The rate solve is exact by construction — pauses do not scale, so it is solved, not tuned."""
    plan = plan_text(LONG, genome, register=register)
    target = 125.0 if register != "lorekeeping" else 110.0
    assert abs(plan.wpm - target) < 2.0, f"{register}: {plan.wpm:.1f} wpm vs {target}"


def test_lorekeeping_is_slower_than_ground(genome):
    a = plan_text(LONG, genome, register="ground").wpm
    b = plan_text(LONG, genome, register="lorekeeping").wpm
    assert b < a


def test_formants_track_the_plan(genome):
    """Measured formants must follow the intended track — using the validated instrument."""
    import importlib.util

    root = Path(__file__).resolve().parent.parent
    spec = importlib.util.spec_from_file_location("mf", root / "tools" / "measure_formants.py")
    mf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mf)

    plan = plan_text(SENTENCE, genome)
    res = render_plan(plan, genome)
    out = root / "renders" / "_pytest_track.wav"
    write_wav(out, res)
    try:
        times, formants, _ = mf.track(str(out), hop_ms=20.0)
        assert len(times) > 5, "instrument found too few frames with three formants"
        measured_f1, intended_f1 = [], []
        for t, row in zip(times, formants):
            idx = int(round(t * plan.sr))
            if idx >= len(plan.formant_track) or not plan.voiced_mask[idx]:
                continue
            measured_f1.append(row[0])
            intended_f1.append(plan.formant_track[idx][0])
        assert len(measured_f1) > 10, "too few voiced frames to judge tracking"
        corr = float(np.corrcoef(measured_f1, intended_f1)[0, 1])
        assert corr > 0.75, f"F1 correlation {corr:+.3f} — formants are not tracking the plan"
    finally:
        out.unlink(missing_ok=True)
