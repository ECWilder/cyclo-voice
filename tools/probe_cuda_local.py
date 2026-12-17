"""Load the big model from its LOCAL SNAPSHOT PATH, not by repo id.

Established so far:
  * CUDA backend is fine   -> tiny loads on cuda/float16 in 0.22 s
  * the failure is specific to the 1.6 GB model
  * it hung even with local_files_only=True

So the remaining question is whether the stall is in the HF *resolution* path (repo id -> snapshot ->
etag check) or in the weights actually reaching the GPU. Passing the absolute snapshot directory skips
resolution entirely; if this is fast, the fix is one line in the client.
"""

from __future__ import annotations

import os
import pathlib
import site
import sys
import time

T0 = time.time()


def log(msg: str) -> None:
    print(f"[{time.time() - T0:7.2f}s] {msg}", flush=True)


bins = []
for sp in site.getsitepackages():
    niv = pathlib.Path(sp) / "nvidia"
    if niv.is_dir():
        bins += [str(sub / "bin") for sub in sorted(niv.iterdir()) if (sub / "bin").is_dir()]
os.environ["PATH"] = os.pathsep.join(bins + [os.environ.get("PATH", "")])
log(f"PATH primed with {len(bins)} nvidia dirs")

SNAP = None
root = pathlib.Path(os.environ.get("WHISPER_MODEL_DIR", r"F:\hf-cache\whisper"))
for d in (root / "models--mobiuslabsgmbh--faster-whisper-large-v3-turbo" / "snapshots").glob("*"):
    if (d / "model.bin").exists():
        SNAP = d
        break
if SNAP is None:
    log("no snapshot with model.bin found")
    raise SystemExit(2)
log(f"snapshot: {SNAP}")
log(f"model.bin {SNAP.joinpath('model.bin').stat().st_size / 1e9:.3f} GB")

from faster_whisper import WhisperModel  # noqa: E402

log("faster_whisper imported")
for ct in ("float16", "int8_float16"):
    log(f"loading from local path, device=cuda compute_type={ct} ...")
    t = time.time()
    try:
        m = WhisperModel(str(SNAP), device="cuda", compute_type=ct, local_files_only=True)
        log(f"  OK loaded in {time.time() - t:.2f}s")
        probe = r"C:\Users\riswi\AppData\Local\hermes\cache\scratch\ris_voice\ris_voice_48k.wav"
        if not pathlib.Path(probe).exists():
            probe = r"F:\cyclo-voice\reference\natural_ris_2026-12-17_48k.wav"
        if pathlib.Path(probe).exists():
            log(f"transcribing real human speech: {probe}")
            t2 = time.time()
            segs, info = m.transcribe(probe, language="en", beam_size=1)
            words = " ".join(s.text.strip() for s in segs)
            el = time.time() - t2
            log(f"decoded {info.duration:.1f}s of audio in {el:.2f}s "
                f"({info.duration / max(el, 1e-9):.1f}x realtime)")
            log("TRANSCRIPT: " + words.strip())
        break
    except Exception as e:  # noqa: BLE001
        log(f"  ERR {type(e).__name__}: {e}")
