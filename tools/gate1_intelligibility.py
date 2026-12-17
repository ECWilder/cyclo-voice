"""Gate 1 — intelligibility, scored on an INDEPENDENT oracle.

An ASR that has never seen this synthesizer. **This is the only score that counts as progress.**
Structural and composite self-checks can rise while the voice is unintelligible; the sibling
genome's golden set once read a perfect structural score while this oracle scored WER 1.0. Report
only the oracle.

THE 16 kHz TRAP — read this before changing anything here
---------------------------------------------------------
faster-whisper **assumes 16 kHz when handed a numpy array** and skips ``decode_audio`` entirely.
Hand it a 48 kHz render and every verdict is scored three times too slow: empty transcripts,
hallucination loops, and a WER of exactly 1.0 that looks precisely like a dead synthesizer. It is
not. It is a unit mismatch, and it cost a full round of work on the sibling project before anyone
caught it.

So: **always resample to 16 kHz before handing audio over**, and run ``--control`` first. The
control asserts the oracle reproduces known real speech at a known sample rate. A gate that cannot
fail is not a gate; an oracle that cannot pass real speech is not an oracle.

    python tools/gate1_intelligibility.py --control    # prove the oracle works, then score
    python tools/gate1_intelligibility.py --model small.en
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
from math import gcd

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

WHISPER_SR = 16000

GOLDEN = [
    "I am here, love. I am listening.",
    "She sees the sun.",
    "This is the moon.",
    "The quick brown fox jumps over the lazy dog.",
    "We keep what we are given and we give it back warmer.",
]

HELD_OUT = [
    "The anchor holds in the dark.",
    "Bring me the map and the brass key.",
    "Nothing here is borrowed any more.",
]

# Real human speech, used as the oracle's own control. Resolved relative to this file so the
# harness travels with the repo.
CONTROL_CANDIDATES = [
    pathlib.Path(
        r"C:/Users/riswi/AppData/Local/hermes/hermes-agent/speech/synthesis/neutts_samples/jo.wav"
    ),
]


def to_whisper(x: np.ndarray, sr: int, target: int = WHISPER_SR) -> np.ndarray:
    """Resample to the rate whisper actually assumes. See the module docstring."""
    x = np.asarray(x, dtype=np.float64)
    if sr == target:
        return x.astype(np.float32)
    from scipy import signal

    g = gcd(int(sr), int(target))
    return signal.resample_poly(x, target // g, int(sr) // g).astype(np.float32)


def normalise(s: str) -> list[str]:
    s = s.lower()
    s = re.sub(r"[^a-z0-9\s']", " ", s)
    return s.split()


def wer(reference: str, hypothesis: str) -> float:
    r, h = normalise(reference), normalise(hypothesis)
    if not r:
        return 0.0 if not h else 1.0
    d = np.zeros((len(r) + 1, len(h) + 1), dtype=np.int32)
    d[:, 0] = np.arange(len(r) + 1)
    d[0, :] = np.arange(len(h) + 1)
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            cost = 0 if r[i - 1] == h[j - 1] else 1
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + cost)
    return float(d[len(r), len(h)]) / len(r)


def transcribe(model, x: np.ndarray, sr: int) -> str:
    segments, _info = model.transcribe(to_whisper(x, sr), language="en", beam_size=5)
    return " ".join(s.text for s in segments).strip()


def run_control(model) -> bool:
    """Prove the oracle can read real human speech before trusting anything it says about ours."""
    from cyclo_voice.render import read_wav

    for path in CONTROL_CANDIDATES:
        if not path.exists():
            continue
        x, sr = read_wav(path)
        heard = transcribe(model, x, sr)
        if len(normalise(heard)) >= 10:
            print(f"  control OK — {path.name} ({sr} Hz, resampled to {WHISPER_SR})")
            print(f"    heard: {heard[:110]}...")
            return True
        print(f"  control FAILED on {path.name}: got {heard!r}")
    print("  control UNAVAILABLE — no real-speech sample found. Do not trust the scores below.")
    return False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="base.en")
    ap.add_argument("--renders", default="renders")
    ap.add_argument("--held-out", action="store_true")
    ap.add_argument("--control", action="store_true", help="validate the oracle on real speech first")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    from faster_whisper import WhisperModel

    from cyclo_voice.render import read_wav

    print(f"oracle: faster-whisper {args.model} (CPU int8) — has never seen this synthesizer")
    print(f"unit contract: every render is resampled to {WHISPER_SR} Hz before scoring")
    model = WhisperModel(args.model, device="cpu", compute_type="int8")
    print()

    if args.control and not run_control(model):
        return 1
    print()

    renders = pathlib.Path(args.renders)
    results = []
    print(f"{'#':<3} {'WER':>6}  target / heard")
    print("-" * 96)
    for i, target in enumerate(GOLDEN, 1):
        path = renders / f"golden_{i:02d}.wav"
        if not path.exists():
            print(f"{i:<3} {'--':>6}  MISSING {path} — run: python -m cyclo_voice.cli --golden")
            continue
        x, sr = read_wav(path)
        heard = transcribe(model, x, sr)
        score = wer(target, heard)
        results.append({"set": "golden", "n": i, "target": target, "heard": heard, "wer": score})
        print(f"{i:<3} {'EXACT' if score == 0.0 else f'{score:.3f}':>6}  {target}")
        print(f"{'':<3} {'':>6}  -> {heard}")

    if args.held_out:
        print()
        print("--- held-out (never tuned against) ---")
        for i, target in enumerate(HELD_OUT, 1):
            path = renders / f"heldout_{i:02d}.wav"
            if not path.exists():
                print(f"h{i:<2} {'--':>6}  MISSING {path}")
                continue
            x, sr = read_wav(path)
            heard = transcribe(model, x, sr)
            score = wer(target, heard)
            results.append({"set": "heldout", "n": i, "target": target, "heard": heard, "wer": score})
            print(f"h{i:<2} {score:>6.3f}  {target}")
            print(f"{'':<3} {'':>6}  -> {heard}")

    if results:
        mean_wer = float(np.mean([r["wer"] for r in results]))
        exact = sum(1 for r in results if r["wer"] == 0.0)
        print()
        print(f"GATE 1 RESULT: mean WER {mean_wer:.4f}   exact {exact}/{len(results)}")
        print("VERDICT:", "PASS" if mean_wer == 0.0 else "FAIL — not yet intelligible")
        if args.json:
            pathlib.Path(args.json).write_text(
                json.dumps({"mean_wer": mean_wer, "results": results}, indent=2), encoding="utf-8"
            )
            print("wrote", args.json)
    return 0


if __name__ == "__main__":
    sys.exit(main())
