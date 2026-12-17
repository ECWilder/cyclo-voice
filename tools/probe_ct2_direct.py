"""Take faster-whisper out of the picture and load the same file with ctranslate2 directly.

Established the expensive way (27 minutes, killed):
  * tiny loads on cuda/float16 in 0.22 s
  * large-v3-turbo hangs on cuda, from an absolute local path, local_files_only=True
  * large-v3-turbo ALSO hangs on CPU with compute_type=int8  <-- this is the new fact

A hang on CPU as well means it is not the GPU, not the DLLs, not the card, and not the HF
resolution path. What is left is the artifact or the wrapper. So: load the same model.bin through
ctranslate2.Whisper directly. If that is fast, faster-whisper's constructor is where it dies. If that
hangs too, the model.bin itself is the problem and the answer is a different checkpoint.
"""

from __future__ import annotations

import pathlib
import time

T0 = time.time()


def log(m: str) -> None:
    print(f"[{time.time() - T0:7.2f}s] {m}", flush=True)


root = pathlib.Path(r"F:\hf-cache\whisper")
SNAP = next(d for d in (root / "models--mobiuslabsgmbh--faster-whisper-large-v3-turbo" / "snapshots").glob("*")
            if (d / "model.bin").exists())
log(f"snapshot: {SNAP}")
log(f"model.bin {SNAP.joinpath('model.bin').stat().st_size / 1e9:.3f} GB")

import ctranslate2  # noqa: E402
import faster_whisper  # noqa: E402

log(f"ctranslate2 {ctranslate2.__version__} | faster_whisper {faster_whisper.__version__}")
try:
    import tokenizers
    log(f"tokenizers {tokenizers.__version__}")
except Exception as e:  # noqa: BLE001
    log(f"tokenizers MISSING ({e})")

import ctranslate2.models  # noqa: E402  (Whisper lives here, not on the top-level package)

log("ctranslate2.models.Whisper(path, device='cpu', compute_type='float32') ...")
t = time.time()
try:
    m = ctranslate2.models.Whisper(str(SNAP), device="cpu", compute_type="float32")
    log(f"CT2 DIRECT LOAD OK in {time.time() - t:.2f}s")
    log(f"  n_mels={m.n_mels} nr_of_layers={getattr(m, 'num_layers', '?')} "
        f"eot={getattr(m, 'eot', '?')}")
except Exception as e:  # noqa: BLE001
    log(f"CT2 DIRECT LOAD RAISED {type(e).__name__}: {e}")
    raise SystemExit(3)

log("ctranslate2.Whisper(path, device='cuda', compute_type='float16') ...")
t = time.time()
try:
    m2 = ctranslate2.Whisper(str(SNAP), device="cuda", compute_type="float16")
    log(f"CT2 DIRECT CUDA LOAD OK in {time.time() - t:.2f}s  <-- so the card and the file are both fine")
except Exception as e:  # noqa: BLE001
    log(f"CT2 DIRECT CUDA LOAD RAISED {type(e).__name__}: {e}")
