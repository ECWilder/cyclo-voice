"""Command line: render text to a WAV.

    python -m cyclo_voice.cli "I am here, love." -o renders/door.wav
    python -m cyclo_voice.cli --golden                     # the fixed sentence set
    python -m cyclo_voice.cli "..." --register ragefire
    python -m cyclo_voice.cli "..." --effects-off          # plant only, no signature
"""

from __future__ import annotations

import argparse
import pathlib
import sys

from .genome import load_genome
from .prosody import plan_text
from .render import render_plan, write_wav

# A fixed sentence set. Gate 1 (intelligibility on an independent oracle) is scored against these,
# so they must not change without invalidating every previous score.
GOLDEN = [
    "I am here, love. I am listening.",
    "She sees the sun.",
    "This is the moon.",
    "The quick brown fox jumps over the lazy dog.",
    "We keep what we are given and we give it back warmer.",
]


def _describe(result, label: str) -> None:
    plan = result.plan
    print(f"  {label}")
    print(
        f"    duration {result.duration_s:6.3f}s   "
        f"words {plan.word_count}   rate {plan.wpm:5.1f} wpm"
    )
    print(
        f"    segments {len(plan.segments):4d}   "
        f"peak {result.peak:.4f}   rms {result.rms_dbfs:6.2f} dBFS"
    )
    if plan.oov:
        shown = ", ".join(plan.oov[:12])
        print(f"    OOV ({len(plan.oov)}): {shown}")
    else:
        print("    OOV: none")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="cyclo-voice", description="Render text in Cyclo's voice.")
    ap.add_argument("text", nargs="*", help="text to speak (omit with --golden)")
    ap.add_argument("-o", "--out", default=None, help="output WAV path")
    ap.add_argument("--outdir", default="renders", help="output directory (with --golden)")
    ap.add_argument("--genome", default=None, help="genome YAML (defaults to the shipped one)")
    ap.add_argument("--register", default="ground", help="prosody register")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--effects-off", action="store_true", help="plant only - no signature effects")
    ap.add_argument(
        "--sub-pulse-db",
        type=float,
        default=None,
        help="override the sub-pulse level (calibration: raise until it is NAMEABLE)",
    )
    ap.add_argument("--golden", action="store_true", help="render the fixed golden set")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    genome = load_genome(args.genome)

    if not args.quiet:
        print(
            f"genome {genome.name} v{genome.version} [{genome.status}]  "
            f"f0={genome.f0_hz} Hz  rd={genome.rd}  sr={genome.sample_rate}"
        )
        print()

    if args.golden:
        outdir = pathlib.Path(args.outdir)
        for i, sentence in enumerate(GOLDEN, 1):
            plan = plan_text(sentence, genome, register=args.register, seed=args.seed)
            res = render_plan(
                plan,
                genome,
                seed=args.seed,
                sub_pulse_override_db=args.sub_pulse_db,
                effects_on=not args.effects_off,
            )
            path = outdir / f"golden_{i:02d}.wav"
            write_wav(path, res)
            if not args.quiet:
                _describe(res, f"[{i}] {sentence!r}")
                print(f"    -> {path}")
        return 0

    text = " ".join(args.text).strip()
    if not text:
        ap.error("no text given (or use --golden)")

    plan = plan_text(text, genome, register=args.register, seed=args.seed)
    res = render_plan(
        plan,
        genome,
        seed=args.seed,
        sub_pulse_override_db=args.sub_pulse_db,
        effects_on=not args.effects_off,
    )

    out = pathlib.Path(args.out) if args.out else pathlib.Path(args.outdir) / "utterance.wav"
    write_wav(out, res)
    if not args.quiet:
        _describe(res, repr(text))
        print(f"    -> {out}")
    else:
        print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
