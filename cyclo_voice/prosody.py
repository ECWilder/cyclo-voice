"""Prosody — the *trajectories*.

This is the separable half of the identity/intelligibility split: identity lives in the source and
filter (the plant), intelligibility lives here. Getting this right is what makes the voice
*understandable* without making it borrowed.

F0 convention, inherited from the sibling genome's hard-won lesson: **the genome's F0 is the
running-speech MEDIAN, not the contour base.** So the contour is built in relative terms and then
scaled so its voiced median lands on the target. Building it the other way round lets the
declination slope drag the realised pitch off the identity value.
"""

from __future__ import annotations

import dataclasses
import re

import numpy as np

from .genome import Genome
from .phonemes import Phoneme, fricative_band, phonemize

# The rate the base phone durations in phonemes.py were tuned against.
REFERENCE_WPM = 140.0

SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")
CLAUSE_SPLIT = re.compile(r"(?<=[,;:])\s+")


@dataclasses.dataclass
class Segment:
    phone: str
    kind: str
    start_s: float
    dur_s: float
    voiced: bool
    targets: tuple[tuple[float, float, float], ...]
    stressed: bool = False
    noise_band: tuple[float, float] | None = None
    is_pause: bool = False

    @property
    def end_s(self) -> float:
        return self.start_s + self.dur_s


@dataclasses.dataclass
class Plan:
    sr: int
    segments: list[Segment]
    f0_track: np.ndarray          # per-sample Hz; 0 where unvoiced
    voiced_mask: np.ndarray       # per-sample bool
    formant_track: np.ndarray     # per-sample (F1, F2, F3)
    noise_track: np.ndarray       # per-sample bool — where a fricative/burst source is present
    noise_band_track: np.ndarray  # per-sample (lo, hi)
    burst_mask: np.ndarray        # per-sample bool — stop bursts
    duration_s: float
    word_count: int
    oov: list[str]

    @property
    def wpm(self) -> float:
        return (self.word_count / self.duration_s) * 60.0 if self.duration_s > 0 else 0.0


def _register(genome: Genome, name: str) -> dict:
    regs = genome.raw["prosody"]["registers"]
    if name not in regs:
        raise KeyError(f"unknown register {name!r}; genome defines {sorted(regs)}")
    merged = dict(regs.get("ground", {}))
    merged.update(regs[name])
    return merged


def _target_wpm(genome: Genome, register: dict) -> float:
    """The register's target rate, falling back to the genome's own band."""
    val = register.get("rate_wpm")
    if val is None:
        val = genome.raw["prosody"].get("rate_wpm", [135, 150])
    if isinstance(val, (int, float)):
        return float(val)
    return float(sum(val) / len(val))


def _rate_scale(genome: Genome, register: dict) -> tuple[float, float]:
    """Fallback duration multiplier + the target WPM it corresponds to.

    ``plan_text`` solves the rate exactly (pauses do not scale, so the relation is not linear);
    this is only used when a caller builds segments directly.
    """
    target = _target_wpm(genome, register)
    return REFERENCE_WPM / target, target


def _pause_ms(genome: Genome, register: dict, which: str, rng: np.random.Generator) -> float:
    tiers = dict(genome.raw["prosody"]["pause_tiers_ms"])
    tiers.update(register.get("pause_tiers_ms", {}))
    lo, hi = tiers[which]
    return float(rng.uniform(lo, hi))


def _build_segments(
    phones: list[Phoneme],
    genome: Genome,
    register: dict,
    rng: np.random.Generator,
    start_s: float,
    lengthen_final: bool,
    dur_scale: float | None = None,
) -> tuple[list[Segment], float]:
    if dur_scale is None:
        dur_scale, _ = _rate_scale(genome, register)
    lengthen_lo, lengthen_hi = genome.raw["prosody"].get("pre_boundary_lengthening", [1.4, 1.7])
    segments: list[Segment] = []
    t = start_s

    # find the last vowel-ish index so it can be lengthened before a boundary
    last_vowelish = -1
    for i, p in enumerate(phones):
        if p.kind in {"vowel", "liquid", "glide", "nasal"}:
            last_vowelish = i

    for i, p in enumerate(phones):
        dur = p.duration_ms / 1000.0 * dur_scale
        if lengthen_final and i == last_vowelish:
            dur *= float(rng.uniform(lengthen_lo, lengthen_hi))

        if p.kind == "stop":
            # closure (silence) then burst
            closure = dur * 0.82
            burst = dur * 0.18
            segments.append(
                Segment(p.symbol, "stop_closure", t, closure, False, p.targets, p.stressed)
            )
            t += closure
            segments.append(
                Segment(p.symbol, "stop_burst", t, burst, False, p.targets, p.stressed,
                        noise_band=(800.0, 6000.0))
            )
            t += burst
            continue

        if p.kind == "affricate":
            closure = dur * 0.35
            fric = dur * 0.65
            segments.append(
                Segment(p.symbol, "stop_closure", t, closure, False, p.targets, p.stressed)
            )
            t += closure
            segments.append(
                Segment(p.symbol, "fricative", t, fric, True, p.targets, p.stressed,
                        noise_band=fricative_band(p.symbol))
            )
            t += fric
            continue

        band = fricative_band(p.symbol) if p.kind == "fricative" else None
        segments.append(
            Segment(
                phone=p.symbol,
                kind=p.kind,
                start_s=t,
                dur_s=dur,
                voiced=p.voiced,
                targets=p.targets,
                stressed=p.stressed,
                noise_band=band,
            )
        )
        t += dur
    return segments, t


def _f0_contour(
    plan_len: int,
    sr: int,
    voiced_mask: np.ndarray,
    genome: Genome,
    register: dict,
    question: bool,
) -> np.ndarray:
    """Relative F0 contour, then scaled so the voiced median hits the genome's F0.

    Absolute pitch comes from the *median*, never from the contour base — see the module docstring.
    """
    n = plan_len
    t = np.arange(n) / max(n - 1, 1)

    pr = genome.raw["prosody"]
    start_pct = float(pr["declination_pct"]["start"]) / 100.0
    end_lo, end_hi = pr["declination_pct"]["end"]
    end_pct = float((end_lo + end_hi) / 2) / 100.0

    # declination spans the whole utterance
    rel = 1.0 + (start_pct + (end_pct - start_pct) * t)

    # final rise for genuine questions
    if question:
        rise_lo, rise_hi = pr.get("final_rise_questions_pct", [15, 28])
        rise = float((rise_lo + rise_hi) / 2) / 100.0
        tail = 0.18  # last 18% of the utterance
        w = np.clip((t - (1.0 - tail)) / tail, 0.0, 1.0)
        rel = rel * (1.0 + w * rise)
        rel = rel * (1.0 - w * (start_pct + (end_pct - start_pct) * (1 - tail)))  # undo declination in the rise

    # register scales the excursion about 1.0
    scale = float(register.get("pitch_range_scale", 1.0))
    rel = 1.0 + (rel - 1.0) * scale

    # microprosody: a slight downward drift across each voiced stretch, so pitch is never a plateau
    if voiced_mask.any():
        edges = np.flatnonzero(np.diff(voiced_mask.astype(np.int8)) != 0) + 1
        starts = np.concatenate([[0], edges])
        for a, b in zip(starts[:-1], starts[1:]):
            if not voiced_mask[a]:
                continue
            span = max(b - a, 1)
            rel[a:b] *= np.linspace(1.0 + 0.006, 1.0 - 0.006, span)

    # scale to the identity median
    target = genome.f0_hz
    if voiced_mask.any():
        med = float(np.median(rel[voiced_mask]))
        if med > 0:
            rel = rel * (target / med)
    else:
        rel = rel * target

    f0 = np.where(voiced_mask, rel, 0.0)

    delta = register.get("f0_delta_hz")
    if delta:
        f0 = np.where(voiced_mask, np.maximum(f0 + float(delta), 40.0), 0.0)
    return f0.astype(np.float64)


def _formant_track(
    n: int,
    sr: int,
    segments: list[Segment],
    genome: Genome,
    anchors: dict,
) -> np.ndarray:
    """Per-sample (F1, F2, F3), piecewise-constant per segment then smoothed.

    Smoothing width is ``filter.parameter_smoothing_ms`` — the genome's statement about how
    unhurried the transitions are. Identity and transitions are separate concerns; this is the
    transition side.
    """
    order = ["F1", "F2", "F3"]
    anchor_vec = np.array([anchors[o].hz for o in order], dtype=np.float64)
    track = np.tile(anchor_vec, (n, 1))

    for seg in segments:
        a = int(round(seg.start_s * sr))
        b = int(round(seg.end_s * sr))
        a, b = max(a, 0), min(b, n)
        if b <= a:
            continue
        if seg.targets:
            if len(seg.targets) == 2:  # diphthong: interpolate start -> end
                f1, f2, f3 = zip(*seg.targets)
                span = b - a
                w = np.linspace(0.0, 1.0, span)[:, None]
                vals = np.stack(
                    [
                        np.interp(w[:, 0], [0, 1], [f1[0], f1[1]]),
                        np.interp(w[:, 0], [0, 1], [f2[0], f2[1]]),
                        np.interp(w[:, 0], [0, 1], [f3[0], f3[1]]),
                    ],
                    axis=1,
                )
                track[a:b] = vals
            else:
                track[a:b] = np.array(seg.targets[0], dtype=np.float64)

    lo_ms, hi_ms = genome.raw["filter"].get("parameter_smoothing_ms", [6, 18])
    width = int(round(((lo_ms + hi_ms) / 2) / 1000.0 * sr))
    if width > 2:
        kernel = np.hanning(width)
        kernel /= kernel.sum()
        for i in range(3):
            track[:, i] = np.convolve(track[:, i], kernel, mode="same")
    return track


def plan_text(
    text: str,
    genome: Genome,
    register: str = "ground",
    seed: int = 0,
) -> Plan:
    """Full prosody plan for an utterance."""
    sr = genome.sample_rate
    reg = _register(genome, register)
    rng = np.random.default_rng(seed)
    anchors = genome.neutral_anchor()
    grid = genome.raw["vowel_grid"]

    sentences = [s for s in SENTENCE_SPLIT.split(text.strip()) if s.strip()]
    if not sentences:
        sentences = [text]

    def _assemble(dur_scale: float) -> tuple[list[Segment], float, list[str], int]:
        segs_out: list[Segment] = []
        oov_out: list[str] = []
        word_count = 0
        local_rng = np.random.default_rng(seed)
        clock = 0.0
        for si, sentence in enumerate(sentences):
            clauses = [c for c in CLAUSE_SPLIT.split(sentence.strip()) if c.strip()]
            for ci, clause in enumerate(clauses):
                ph, prov = phonemize(clause, grid)
                oov_out.extend(prov["oov"])
                word_count += prov["total_words"]
                is_last_clause = ci == len(clauses) - 1
                built, clock = _build_segments(
                    ph, genome, reg, local_rng, clock,
                    lengthen_final=is_last_clause, dur_scale=dur_scale,
                )
                segs_out.extend(built)
                if not is_last_clause:
                    p = _pause_ms(genome, reg, "clause", local_rng) / 1000.0
                    segs_out.append(Segment("_", "pause", clock, p, False, (), is_pause=True))
                    clock += p
            if si < len(sentences) - 1:
                p = _pause_ms(genome, reg, "sentence", local_rng) / 1000.0
                segs_out.append(Segment("_", "pause", clock, p, False, (), is_pause=True))
                clock += p
        return segs_out, clock, oov_out, word_count

    # --- rate solve ----------------------------------------------------------
    # Rendered WPM is NOT linear in the duration scale, because pause lengths come from the genome
    # in absolute ms and do not scale with rate. So solve it instead of guessing a constant:
    #
    #     duration = s*D + P        wpm = words*60/duration = target
    #  => s = (words*60/target - P) / D
    #
    # where D is total phone time at scale 1 and P is total pause time.
    probe, _, oov, words = _assemble(1.0)
    phone_s = sum(s.dur_s for s in probe if not s.is_pause)
    pause_s = sum(s.dur_s for s in probe if s.is_pause)
    target_wpm = _target_wpm(genome, reg)
    if phone_s > 0 and words > 0:
        dur_scale = (words * 60.0 / target_wpm - pause_s) / phone_s
        dur_scale = float(np.clip(dur_scale, 0.4, 5.0))
    else:
        dur_scale = 1.0

    segments, total_s, oov, words = _assemble(dur_scale)

    n = max(int(round(total_s * sr)), 1)

    voiced_mask = np.zeros(n, dtype=bool)
    noise_mask = np.zeros(n, dtype=bool)
    burst_mask = np.zeros(n, dtype=bool)
    band_track = np.zeros((n, 2), dtype=np.float64)
    for seg in segments:
        a = int(round(seg.start_s * sr))
        b = min(int(round(seg.end_s * sr)), n)
        if b <= a:
            continue
        if seg.voiced:
            voiced_mask[a:b] = True
        if seg.noise_band is not None:
            noise_mask[a:b] = True
            band_track[a:b, 0], band_track[a:b, 1] = seg.noise_band
        if seg.kind == "stop_burst":
            burst_mask[a:b] = True

    f0_track = _f0_contour(n, sr, voiced_mask, genome, reg, question=text.strip().endswith("?"))

    formant_track = _formant_track(n, sr, segments, genome, anchors)

    return Plan(
        sr=sr,
        segments=segments,
        f0_track=f0_track,
        voiced_mask=voiced_mask,
        formant_track=formant_track,
        noise_track=noise_mask,
        noise_band_track=band_track,
        burst_mask=burst_mask,
        duration_s=n / sr,
        word_count=words,
        oov=oov,
    )
