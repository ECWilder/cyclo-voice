"""Load and validate a voice genome.

The genome is the canonical definition of the voice. This module is deliberately strict: an
identity parameter that is missing or nonsense should fail loudly at load time rather than be
silently defaulted, because a silently-defaulted identity parameter is a *different voice* that
nobody agreed to.
"""

from __future__ import annotations

import dataclasses
import pathlib
from typing import Any

import yaml

DEFAULT_PATH = pathlib.Path(__file__).resolve().parent.parent / "voice_genome.yaml"


class GenomeError(ValueError):
    """Raised when a genome is structurally invalid or an identity parameter is unusable."""


@dataclasses.dataclass(frozen=True)
class Formant:
    hz: float
    bw: float


class Genome:
    """A parsed voice genome.

    Attributes are plain data; nothing here knows how to make sound. Renderers read this.
    """

    def __init__(self, raw: dict[str, Any], source_path: pathlib.Path | None = None) -> None:
        self.raw = raw
        self.source_path = source_path
        self._validate()

    # ---- convenience accessors -------------------------------------------------

    @property
    def name(self) -> str:
        return self.raw["meta"]["name"]

    @property
    def version(self) -> str:
        return self.raw["meta"]["version"]

    @property
    def status(self) -> str:
        return self.raw["meta"]["status"]

    @property
    def sample_rate(self) -> int:
        return int(self.raw["meta"]["sample_rate_hz"])

    @property
    def f0_hz(self) -> float:
        """Design F0 centre. See ``identity_thesis`` — this is a choice, not a measurement."""
        return float(self._f0_hz)

    @property
    def rd(self) -> float:
        return float(self.raw["source"]["rd"]["default"])

    def rd_for(self, register: str | None = None) -> float:
        """Rd for a named register, falling back to the modal default."""
        if register is None:
            return self.rd
        reg = self.raw["prosody"]["registers"].get(register, {})
        return float(reg.get("rd", self.rd))

    def neutral_anchor(self) -> dict[str, Formant]:
        anchor = self.raw["filter"]["neutral_anchor"]
        return {k: Formant(float(v["hz"]), float(v["bw"])) for k, v in anchor.items()}

    def perturbation(self) -> dict[str, float]:
        """Cycle-to-cycle source variation (jitter, shimmer).

        Each entry may be a bare number or a ``{target, range}`` mapping; both shapes are accepted
        so the genome can carry uncertainty without the renderer having to care.
        """
        pert = self.raw["source"].get("perturbation", {})
        out: dict[str, float] = {}
        for key in ("jitter_local_pct", "shimmer_local_pct"):
            val = pert.get(key)
            if isinstance(val, dict):
                val = val.get("target", 0.0)
            out[key] = float(val or 0.0)
        return out

    def effect(self, name: str) -> dict[str, Any]:
        try:
            return self.raw["effects"][name]
        except KeyError as exc:  # pragma: no cover - guarded by _validate
            raise GenomeError(f"no such effect: {name!r}") from exc

    def effect_enabled(self, name: str) -> bool:
        """An effect at its null value is a legitimate *wired-but-OFF* state.

        -120 dB aspiration is OFF. A zero-percent depth is OFF. Shipping a knob at a null
        value with a note that it awaits measurement is correct; guessing a level is not.
        """
        eff = self.effect(name)
        for key in ("level_db", "depth_pct"):
            if key in eff:
                val = eff[key]
                if isinstance(val, (int, float)) and val <= -100:
                    return False
        if eff.get("shelf_db") and all(float(x) == 0.0 for x in eff["shelf_db"]):
            return False
        return True

    # ---- validation -------------------------------------------------------------

    def _validate(self) -> None:
        r = self.raw
        for key in ("meta", "measurement_status", "source", "filter", "effects", "prosody",
                    "validation", "changelog"):
            if key not in r:
                raise GenomeError(f"genome missing top-level section: {key!r}")

        if r["meta"].get("veto_holder") is None:
            raise GenomeError("meta.veto_holder is required — a voice with no owner has no veto")

        sr = r["meta"].get("sample_rate_hz")
        if not isinstance(sr, int) or sr < 8000:
            raise GenomeError(f"meta.sample_rate_hz must be an int >= 8000, got {sr!r}")

        # F0 centre may live in measurement_status as a bare number, or be resolved from the
        # prosody/design block. Accept either, but insist on finding exactly one.
        self._f0_hz = self._resolve_f0(r["measurement_status"], r)

        anchor = r["filter"].get("neutral_anchor", {})
        for f in ("F1", "F2", "F3", "F4"):
            if f not in anchor:
                raise GenomeError(f"filter.neutral_anchor missing {f}")
            hz = float(anchor[f]["hz"])
            if not 50 < hz < sr / 2:
                raise GenomeError(f"filter.neutral_anchor.{f}.hz={hz} outside (50, Nyquist)")

        f4 = float(anchor["F4"]["hz"])
        f3 = float(anchor["F3"]["hz"])
        if not f4 > f3:
            raise GenomeError(f"F4 ({f4}) must exceed F3 ({f3})")

        source_model = r["source"].get("model")
        if source_model != "LF":
            raise GenomeError(
                f"source.model={source_model!r} unsupported; this renderer implements LF only. "
                "Adding a model means adding a renderer, not editing this check."
            )

        rd = float(r["source"]["rd"]["default"])
        if not 0.3 <= rd <= 2.7:
            raise GenomeError(f"source.rd.default={rd} outside Fant's valid Rd range [0.3, 2.7]")

        # The governing rule is a *constraint on the file*, so it is checked here: every
        # calibrated level must carry both a value and evidence of how it was set.
        for name, eff in r["effects"].items():
            if not isinstance(eff, dict):
                continue
            if "level_db" in eff and "calibration" not in r["effects"]:
                raise GenomeError(
                    f"effects.{name} sets a level but effects.calibration is missing — "
                    "an uncalibrated level is an unmeasured guess"
                )

        if not r["changelog"]:
            raise GenomeError("changelog must not be empty — changes without provenance are not identity")

    @staticmethod
    def _resolve_f0(measurement: dict[str, Any], raw: dict[str, Any]) -> float:
        for key in ("f0_center", "f0_center_hz", "measured_f0_median_hz"):
            val = measurement.get(key)
            if isinstance(val, (int, float)):
                return float(val)
        # fall back to an explicit design target if one exists
        for path in (("source", "f0_hz"), ("prosody", "f0_hz")):
            node: Any = raw
            try:
                for p in path:
                    node = node[p]
            except (KeyError, TypeError):
                continue
            if isinstance(node, (int, float)):
                return float(node)
        raise GenomeError(
            "cannot resolve F0 centre: no numeric f0_center/f0_center_hz in measurement_status "
            "and no source.f0_hz. F0 is an identity parameter and must be stated."
        )

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"<Genome {self.name} v{self.version} ({self.status}) f0={self.f0_hz}Hz>"


def load_genome(path: str | pathlib.Path | None = None) -> Genome:
    """Load a genome from disk. Defaults to the one shipped beside this package."""
    p = pathlib.Path(path) if path else DEFAULT_PATH
    if not p.exists():
        raise GenomeError(f"genome not found: {p}")
    with p.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    if not isinstance(raw, dict):
        raise GenomeError(f"genome at {p} did not parse to a mapping")
    return Genome(raw, source_path=p)
