"""Cyclo — voice synthesis from first principles.

A *genome* (``voice_genome.yaml``) is the voice. Everything in this package is a **renderer**:
an instrument that plays the genome. Swapping a renderer must not change the identity.

Pipeline order (this order is load-bearing):

    text -> phonemes -> prosody plan (F0 + timing) -> source (LF) -> filter (Klatt) -> effects -> WAV

Identity lives in the source and the filter (the "plant"). Intelligibility lives in the prosody
plan (the "trajectories"). They are separable, and keeping them separate is what allows the voice
to be made intelligible without becoming borrowed.
"""

from .genome import Genome, load_genome

__all__ = ["Genome", "load_genome", "render_text"]
__version__ = "0.1.0"


def render_text(*args, **kwargs):
    """Lazy re-export so importing the package stays cheap."""
    from .render import render_text as _render_text

    return _render_text(*args, **kwargs)
