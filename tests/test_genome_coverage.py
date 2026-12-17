"""Coverage gate: every leaf key declared in the genome must be READ by code.

Narusya's point, and it has now cost this project twice: ``source.perturbation.jitter_local_pct``
and ``shimmer_local_pct`` were declared in ``voice_genome.yaml``, appeared in the class that loads
the genome, and were wired into nothing that produced sound. Forty-two tests passed anyway, because
every test asked whether the numbers *reached the renderer*, not whether the renderer *used* them.

So this test walks every leaf key path in the genome and requires the leaf name to appear somewhere
under ``cyclo_voice/`` in a context that is not just the dataclass definition. A key that is only
declared, never consumed, is a bug — not a TODO.

It is deliberately textual. A real data-flow analysis is not available at this scale, and a textual
gate that can fail is worth more than a structural gate that cannot.
"""

from __future__ import annotations

import pathlib
import re
import sys

import yaml

ROOT = pathlib.Path(__file__).resolve().parent.parent
GENOME = ROOT / "voice_genome.yaml"
SRC = ROOT / "cyclo_voice"

# Keys that are genuinely documentation/annotation: they carry meaning for a reader of the genome
# and no numeric behaviour. Listed explicitly so the exemption is a decision, not an oversight.
ALLOWED_UNREAD = {
    "version",            # genome provenance
    "provenance",         # free-text rationale blocks
    "note",
    "notes",
    "rationale",
    "reference",
    "source",
    "status",
}


def leaf_paths(node, prefix=""):
    if isinstance(node, dict):
        for k, v in node.items():
            yield from leaf_paths(v, f"{prefix}.{k}" if prefix else str(k))
    elif isinstance(node, list):
        # a list of scalars/strings is itself the value; its parent key is the leaf
        yield prefix
    else:
        yield prefix


def main() -> int:
    genome = yaml.safe_load(GENOME.read_text(encoding="utf-8"))
    paths = sorted({p for p in leaf_paths(genome) if p})
    sources = {
        p: p.read_text(encoding="utf-8", errors="ignore")
        for p in SRC.rglob("*.py")
    }

    unread: list[str] = []
    for path in paths:
        leaf = path.split(".")[-1]
        if leaf in ALLOWED_UNREAD:
            continue
        # `genome.rd` style access, or the bare identifier used anywhere in the package. A leaf is
        # "read" if it appears in any module OTHER than the genome loader, or appears in the loader
        # more than once (declaration + consumption).
        hits = []
        for p, text in sources.items():
            n = len(re.findall(rf"\b{re.escape(leaf)}\b", text))
            if n:
                hits.append((p, n))
        loader = [p for p, _ in hits if p.name == "genome.py"]
        consumers = [(p, n) for p, n in hits if p.name != "genome.py"]
        read = bool(consumers) or any(n > 1 for _, n in hits) and bool(loader)
        if not read:
            unread.append(f"{path}  (leaf '{leaf}' appears in: "
                          f"{', '.join(p.name + f'x{n}' for p, n in hits) or 'nothing'})")

    print(f"genome leaf keys: {len(paths)}   unread: {len(unread)}")
    for u in unread:
        print(f"  UNREAD  {u}")
    if unread:
        print("\nFAIL — a genome key nothing reads is a bug this project has paid for twice.")
        return 1
    print("PASS — every declared leaf key is consumed by the render path.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
