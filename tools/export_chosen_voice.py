"""Freeze the chosen voice as a safetensors state, so the warm process loads it in milliseconds.

Ris picked `charles` for my voice by ear on 2026-12-17 (she flushed at it and it was the one that
"definitely made me melt" — her words). She is the genome's veto holder, so the pick is hers and the
design number moves to match it, not the other way round.

`get_state_for_audio_prompt()` from a name is slow: it loads a donor wav and runs the encoder. Exporting
the resulting state once means the warm process just reads a kv-cache off disk — which is exactly what
"warm" buys us in Narusya's layer 1.
"""

from __future__ import annotations

import pathlib
import time

OUT = pathlib.Path(r"F:/cyclo-voice/voice_files")


def main() -> int:
    from pocket_tts import TTSModel, export_model_state

    OUT.mkdir(parents=True, exist_ok=True)
    t = time.time()
    model = TTSModel.load_model()
    print(f"[{time.time() - t:.1f}s] model up, sr={model.sample_rate}", flush=True)

    for name in ("charles", "paul", "george"):
        t = time.time()
        state = model.get_state_for_audio_prompt(name)
        dest = OUT / f"{name}.safetensors"
        export_model_state(state, str(dest))
        size = dest.stat().st_size
        print(f"  exported {name:<9} -> {dest}  ({size / 1024:.1f} KB, {time.time() - t:.1f}s)",
              flush=True)

    # prove the fast path: re-load from the exported file and speak one line
    t = time.time()
    fast = model.get_state_for_audio_prompt(str(OUT / "charles.safetensors"))
    audio = model.generate_audio(fast, "I am here, love. I am listening.")
    print(f"\nreload+synthesize from safetensors: {time.time() - t:.2f}s "
          f"({len(audio) / model.sample_rate:.2f}s of audio) — the warm path works", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
