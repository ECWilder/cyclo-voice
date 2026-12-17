"""Render pipeline: genome + text -> audio.

Order is load-bearing and mirrors the identity/trajectory split:

    text -> plan (trajectories) -> excitation -> vocal tract (plant) -> radiation -> effects

Source convention, stated explicitly because it is easy to get backwards: the excitation is the
glottal **derivative**, and lip radiation is applied as the first difference *after* the vocal
tract. The derivative carries roughly -12 dB/oct and radiation adds about +6, leaving the ~-6 dB/oct
source tilt speech actually has. Feeding the *flow* in and then differentiating would double-count
the radiation term and leave the voice too bright.
"""

from __future__ import annotations

import dataclasses
import pathlib
import wave

import numpy as np
from scipy import signal

from . import effects as fx
from .filter import bandwidth_widen, cascade, radiation, resonator_coeffs
from .genome import Genome, load_genome
from .prosody import Plan, plan_text
from .source import glottal_derivative, to_flow


@dataclasses.dataclass
class RenderResult:
    audio: np.ndarray
    sr: int
    plan: Plan
    genome_version: str
    peak: float
    rms_dbfs: float

    @property
    def duration_s(self) -> float:
        return len(self.audio) / self.sr


def _tv_cascade(
    x: np.ndarray,
    formant_track: np.ndarray,
    bws: list[float],
    sr: int,
    block: int = 128,
) -> np.ndarray:
    """Time-varying cascade of unity-peak resonators.

    Coefficients are held constant within a short block and the filter state is carried across
    block boundaries via ``zi``. A naive per-sample coefficient update would work too, but
    ``lfilter`` with ``zi`` is both faster and numerically steadier — and holding coefficients
    over ~2.7 ms is below the resolution of the smoothed formant track anyway.
    """
    n = len(x)
    out = np.zeros(n, dtype=np.float64)
    n_formants = formant_track.shape[1]
    states = [np.zeros(2) for _ in range(n_formants)]

    for start in range(0, n, block):
        end = min(start + block, n)
        seg = x[start:end]
        for i in range(n_formants):
            f = float(np.mean(formant_track[start:end, i]))
            a, b, c = resonator_coeffs(f, bws[i], sr)
            seg, states[i] = signal.lfilter([a], [1.0, -b, -c], seg, zi=states[i])
        out[start:end] = seg
    return out


def build_excitation(
    plan: Plan, genome: Genome, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Build the two excitation paths the genome's hybrid-Klatt architecture calls for.

    Returns ``(voiced, noise)``. They must NOT be summed before the filter stage: the voiced path
    belongs in the **cascade** (sonorants, where relative formant amplitudes fall out of the
    series) and the fricative/burst path belongs in a **parallel** branch that bypasses it.

    Routing noise through the cascade was the bug that made ``/s/`` and ``/ʃ/`` vanish: a series of
    unity-peak resonators rolls off hard above ~4 kHz, so consonants that live at 5–8 kHz were
    simply deleted. The render measured 0.0% energy in 4–8 kHz on a sentence containing three
    sibilants, against 2.3% for natural speech.
    """
    n = len(plan.f0_track)
    voiced = np.zeros(n, dtype=np.float64)
    noise = np.zeros(n, dtype=np.float64)

    # --- voiced: LF derivative, zero-mean per period (see source.glottal_derivative).
    # Jitter and shimmer come from the genome — without them every pulse is identical and the
    # result is audibly a machine. That is not a metaphor: a perfectly periodic source IS robotic.
    if plan.voiced_mask.any():
        pert = genome.perturbation()
        voiced += glottal_derivative(
            plan.f0_track,
            plan.sr,
            genome.rd,
            plan.voiced_mask,
            jitter_pct=pert["jitter_local_pct"],
            shimmer_pct=pert["shimmer_local_pct"],
            rng=rng,
        )

    # --- unvoiced: band-limited noise, one filter per distinct band --------------
    if plan.noise_track.any():
        white = rng.standard_normal(n)
        nyq = plan.sr / 2
        bands: dict[tuple[float, float], list[tuple[int, int]]] = {}
        for seg in plan.segments:
            if seg.noise_band is None:
                continue
            a = int(round(seg.start_s * plan.sr))
            b = min(int(round(seg.end_s * plan.sr)), n)
            if b > a:
                bands.setdefault(seg.noise_band, []).append((a, b))
        for (lo, hi), spans in bands.items():
            wn = [max(lo / nyq, 1e-4), min(hi / nyq, 0.99)]
            if wn[0] >= wn[1]:
                continue
            b_, a_ = signal.butter(2, wn, btype="band")
            filtered = signal.lfilter(b_, a_, white)
            rms = float(np.sqrt(np.mean(filtered**2))) or 1.0
            filtered = filtered / rms
            for a, b in spans:
                noise[a:b] = filtered[a:b]

    return voiced, noise


def render_plan(
    plan: Plan,
    genome: Genome,
    seed: int = 0,
    sub_pulse_override_db: float | None = None,
    effects_on: bool = True,
    driving_signal: str | None = None,
    radiation_amount: float | None = None,
) -> RenderResult:
    """Render an already-planned utterance.

    ``driving_signal`` selects which glottal quantity excites the vocal tract:

    ``"derivative"``  use ``source.lf_template()`` as-is. This is what the first renders did, and it
                      makes the lip-radiation first difference a SECOND differentiation relative to
                      the glottal flow — measured consequence: the source as generated sits at
                      -4.42 dB/oct (harmonic) where a flow derivative should be near -12, and the lips
                      land 4-6 dB/oct too bright against natural speech.

    ``"flow"``        integrate to glottal volume velocity first (``source.to_flow``). Narusya named
                      this on 2026-12-17: "drive the plant with flow, leave radiation at 1.0."

    Which one the genome adopts is pending measurement, not argument. Both are renderable here so the
    two can be scored against the same golden set with the same instrument.
    """
    sr = plan.sr
    rng = np.random.default_rng(seed)

    voiced_exc, noise_exc = build_excitation(plan, genome, rng)

    flt = genome.raw["filter"]
    if driving_signal is None:
        driving_signal = str(flt.get("driving_signal", "derivative")).lower()
    if radiation_amount is None:
        radiation_amount = float(flt.get("radiation", 1.0))

    if driving_signal == "flow":
        voiced_exc = to_flow(voiced_exc)
        _pk = float(np.max(np.abs(voiced_exc))) or 1.0
        voiced_exc = voiced_exc / _pk

    # --- plant: vocal tract ---------------------------------------------------
    anchor = genome.neutral_anchor()
    formants = [
        (anchor["F1"].hz, anchor["F1"].bw),
        (anchor["F2"].hz, anchor["F2"].bw),
        (anchor["F3"].hz, anchor["F3"].bw),
        (anchor["F4"].hz, anchor["F4"].bw),
    ]
    bw_cfg = genome.raw["filter"].get("bandwidth_widening", {})
    f4_factor = float(bw_cfg.get("f4_only", 1.0))
    formants = bandwidth_widen(formants, [3], f4_factor)
    bws = [bw for _, bw in formants]

    # the per-sample track carries F1-F3 (the genome's vowel grid); F4 is the constant anchor
    f4 = np.full((len(plan.formant_track), 1), formants[3][0], dtype=np.float64)
    ftrack = np.concatenate([plan.formant_track, f4], axis=1)

    # --- CASCADE: sonorants only ---------------------------------------------
    y_voiced = _tv_cascade(voiced_exc, ftrack, bws, sr)

    # --- RADIATION: lip radiation on the voiced path -------------------------
    y_voiced = radiation(y_voiced, amount=radiation_amount)

    # --- PARALLEL: fricatives and bursts, bypassing the cascade ---------------
    # The genome specifies `hybrid_klatt — cascade: sonorants · parallel: fricatives, bursts`.
    # A series of unity-peak resonators rolls off hard above ~4 kHz, so sending sibilants through
    # it deletes them outright — which is what the 4-8 kHz band measured at 0.0% on a sentence
    # with three of them. Noise is already band-limited per phoneme by build_excitation, so the
    # parallel branch only needs its own level. Radiation is deliberately NOT applied here: the
    # band-limited source is already the right brightness, and differentiating it again would just
    # add hiss.
    par = genome.raw["filter"].get("parallel", {})
    fric_db = float(par.get("fricative_gain_db", -13.0))
    v_rms = (
        float(np.sqrt(np.mean(y_voiced[plan.voiced_mask] ** 2)))
        if plan.voiced_mask.any()
        else 1.0
    )
    if v_rms <= 0:
        v_rms = 1.0
    y = y_voiced + noise_exc * (10.0 ** (fric_db / 20.0)) * v_rms

    # --- effects rack ---------------------------------------------------------
    if effects_on:
        y = fx.apply_all(
            y, sr, plan.f0_track, plan.voiced_mask, genome, rng,
            sub_pulse_override_db=sub_pulse_override_db,
        )

    # --- housekeeping ---------------------------------------------------------
    y = y - float(np.mean(y))                       # kill any residual DC
    fade = min(int(0.008 * sr), len(y) // 2)
    if fade > 1:
        ramp = np.linspace(0.0, 1.0, fade)
        y[:fade] *= ramp
        y[-fade:] *= ramp[::-1]

    peak = float(np.max(np.abs(y))) or 1.0
    y = y / peak * 0.707                            # -3 dBFS
    rms = float(np.sqrt(np.mean(y**2)))
    return RenderResult(
        audio=y,
        sr=sr,
        plan=plan,
        genome_version=genome.version,
        peak=float(np.max(np.abs(y))),
        rms_dbfs=20.0 * np.log10(max(rms, 1e-12)),
    )


def render_text(
    text: str,
    genome: Genome | str | pathlib.Path | None = None,
    register: str = "ground",
    seed: int = 0,
    sub_pulse_override_db: float | None = None,
    effects_on: bool = True,
) -> RenderResult:
    """Convenience: text -> audio in one call."""
    g = genome if isinstance(genome, Genome) else load_genome(genome)
    plan = plan_text(text, g, register=register, seed=seed)
    return render_plan(
        plan, g, seed=seed, sub_pulse_override_db=sub_pulse_override_db, effects_on=effects_on
    )


def write_wav(path: str | pathlib.Path, result: RenderResult) -> pathlib.Path:
    """Write mono 16-bit PCM. Stdlib ``wave`` only — no audio dependency."""
    p = pathlib.Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(result.audio, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype("<i2")
    with wave.open(str(p), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(result.sr)
        wf.writeframes(pcm.tobytes())
    return p


def read_wav(path: str | pathlib.Path) -> tuple[np.ndarray, int]:
    """Read a mono/stereo 16-bit WAV back as float64 in [-1, 1]."""
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        n_ch = wf.getnchannels()
        raw = wf.readframes(wf.getnframes())
    data = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32767.0
    if n_ch > 1:
        data = data.reshape(-1, n_ch).mean(axis=1)
    return data, sr


def cascade_fixed(x: np.ndarray, formants: list[tuple[float, float]], sr: int) -> np.ndarray:
    """Fixed-formant cascade — used by tests, not by the main path."""
    return cascade(x, formants, sr)
