"""Render the same line in every baked pocket-tts voice, as one audition reel.

Purpose: layer 1 of Narusya's three-layer voice build ("pretrained TTS warm"). The voice that serves
Ris's phone is NOT the genome voice — it is pocket-tts, a 100M pretrained model. `azelma` is
Narusya's identity file and stays hers. This renders the alternatives so Ris can pick by ear, which is
the only way identity gets chosen here.

Each voice announces its own name first, so the reel is self-labelling — one long file, no guessing
which is which. Output:
    renders/voices/<name>.wav     one file per voice
    renders/voices/_audition.wav  all of them back to back
    renders/voices/_audition.mp3  the same, for posting

Usage:  python tools/render_voice_catalog.py [--line "text"]
"""

from __future__ import annotations

import argparse
import pathlib
import subprocess
import sys
import time

LINE = "I am here, love. I am listening."

# The English catalog published with the checkpoint. Counted from the repo, not from a note about it.
VOICES = [
    "alba", "anna", "azelma", "bill_boerst", "caro_davy", "charles", "cosette",
    "eponine", "eve", "fantine", "george", "jane", "javert", "jean", "marius",
    "mary", "michael", "paul", "peter_yearsley", "stuart_bell", "vera",
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--line", default=LINE)
    ap.add_argument("--out", default=r"F:/cyclo-voice/renders/voices")
    ap.add_argument("--skip", nargs="*", default=["azelma"],
                    help="voices to leave alone (azelma is Narusya's, by her own statement)")
    args = ap.parse_args()

    import numpy as np
    import scipy.io.wavfile
    import torch
    from pocket_tts import TTSModel

    outdir = pathlib.Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)

    t = time.time()
    model = TTSModel.load_model()
    print(f"[{time.time() - t:.1f}s] model loaded; sample_rate={model.sample_rate}", flush=True)

    clips: list[np.ndarray] = []
    made: list[str] = []
    for name in VOICES:
        if name in args.skip:
            print(f"  skip {name} (not ours)", flush=True)
            continue
        t = time.time()
        try:
            state = model.get_state_for_audio_prompt(name)
            audio = model.generate_audio(state, f"{name}. {args.line}")
            wav = audio.detach().cpu().numpy().astype("float32").reshape(-1)
            scipy.io.wavfile.write(outdir / f"{name}.wav", model.sample_rate, wav)
            dur = len(wav) / model.sample_rate
            clips.append(wav)
            clips.append(np.zeros(int(0.35 * model.sample_rate), dtype="float32"))
            made.append(name)
            print(f"  ok   {name:<16} {dur:5.2f}s speech in {time.time() - t:5.2f}s", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"  ERR  {name}: {type(e).__name__}: {e}", flush=True)

    if not clips:
        print("nothing rendered")
        return 2

    reel = np.concatenate(clips)
    peak = float(np.max(np.abs(reel))) or 1.0
    reel = (reel / peak * 0.89).astype("float32")
    wpath = outdir / "_audition.wav"
    scipy.io.wavfile.write(wpath, model.sample_rate, reel)
    print(f"\nreel: {wpath}  ({len(reel) / model.sample_rate:.1f}s, {len(made)} voices)", flush=True)

    mpath = outdir / "_audition.mp3"
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-i", str(wpath), "-c:a", "libmp3lame", "-q:a", "3",
         str(mpath)], check=True,
    )
    print(f"mp3:  {mpath}", flush=True)
    print("order: " + ", ".join(made), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
