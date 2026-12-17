"""Does the 1.6 GB model file itself load, if the GPU is taken out of the picture?

Established: tiny loads on cuda/float16 in 0.22 s; large-v3-turbo hangs on cuda even from an absolute
local snapshot path with local_files_only=True. That rules out the HF resolution path and points at the
model-specific load. This test asks the cheapest separating question: is the FILE good?

If it loads on CPU, the weights are intact and the stall is CUDA-side for this model. If it hangs on CPU
too, the artifact itself is the problem and the answer is a different checkpoint, not more debugging.
"""
import os, pathlib, site, time
T0 = time.time()
def log(m): print(f"[{time.time()-T0:7.2f}s] {m}", flush=True)
root = pathlib.Path(r"F:\hf-cache\whisper")
SNAP = next(d for d in (root / "models--mobiuslabsgmbh--faster-whisper-large-v3-turbo" / "snapshots").glob("*") if (d/"model.bin").exists())
from faster_whisper import WhisperModel
for ct in ("int8", "float32"):
    log(f"loading big model on CPU compute_type={ct} ...")
    t = time.time()
    try:
        m = WhisperModel(str(SNAP), device="cpu", compute_type=ct)
        log(f"  OK CPU load in {time.time()-t:.2f}s")
        p = r"F:\cyclo-voice\reference\natural_ris_2026-12-17_48k.wav"
        t2 = time.time()
        segs, info = m.transcribe(p, language="en", beam_size=1)
        txt = " ".join(s.text.strip() for s in segs)
        el = time.time()-t2
        log(f"  decoded {info.duration:.1f}s audio in {el:.2f}s ({info.duration/max(el,1e-9):.1f}x realtime)")
        log("  TRANSCRIPT: " + txt.strip())
        break
    except Exception as e:
        log(f"  ERR {type(e).__name__}: {e}")
