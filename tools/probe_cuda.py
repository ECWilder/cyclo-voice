"""Decide WHICH wall the CUDA whisper load hit, before spending another 13 minutes guessing.

The stall to explain (2026-12-17): every model file present and complete, then no `model= ... load=`
line for 13+ minutes, process alive, ~18 s CPU, ~878 MB working set.

Three suspects, and this separates them in seconds rather than minutes:

  a) the CUDA backend is unavailable and ctranslate2 falls into a slow path
  b) cudnn/cublas DLL resolution is failing or taking a slow path on Windows
  c) the model load itself stalls (HF hub HEAD/etag check, or first-run kernel init)

Order matters: ctranslate2's native extension binds cuBLAS at IMPORT time, so the nvidia bin
directories must be on PATH BEFORE `import faster_whisper`. `os.add_dll_directory()` is too late.

Every step prints with an explicit elapsed time and is flushed, so if it hangs, the last line tells us
exactly where — which is the whole point.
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


# ---------------------------------------------------------------- 1. PATH first
log("python " + sys.version.split()[0] + " @ " + sys.executable)
bins = []
for sp in site.getsitepackages():
    niv = pathlib.Path(sp) / "nvidia"
    if niv.is_dir():
        for sub in sorted(niv.iterdir()):
            b = sub / "bin"
            if b.is_dir():
                bins.append(str(b))
log(f"nvidia bin dirs found: {len(bins)}")
for b in bins:
    log(f"    {b}")
os.environ["PATH"] = os.pathsep.join(bins + [os.environ.get("PATH", "")])

# ---------------------------------------------------------------- 2. ctranslate2 (the binding)
log("importing ctranslate2 ...")
import ctranslate2  # noqa: E402

log(f"ctranslate2 {ctranslate2.__version__}")

try:
    n = ctranslate2.get_cuda_device_count()
    log(f"get_cuda_device_count() = {n}   <-- 0 means the backend cannot see the card at all")
except Exception as e:  # noqa: BLE001
    log(f"get_cuda_device_count() RAISED {type(e).__name__}: {e}")
    n = 0

try:
    types = ctranslate2.get_supported_compute_types("cuda")
    log(f"get_supported_compute_types('cuda') = {sorted(types)}")
except Exception as e:  # noqa: BLE001
    log(f"get_supported_compute_types RAISED {type(e).__name__}: {e}")
    types = set()

if n == 0:
    log("VERDICT (a): the CUDA backend is unavailable. Nothing downstream can be fast.")
    raise SystemExit(3)
if "float16" not in types:
    log("VERDICT (b): CUDA is up but float16 is unsupported — use a type from the list above.")

# ---------------------------------------------------------------- 3. DLLs actually resolve?
log("importing torch only to report its CUDA state ...")
try:
    import torch  # noqa: E402

    log(f"torch {torch.__version__}  cuda_available={torch.cuda.is_available()}  "
        f"device={torch.cuda.get_device_name(0) if torch.cuda.is_available() else '-'}")
except Exception as e:  # noqa: BLE001
    log(f"torch not usable here ({type(e).__name__}: {e}) — ctranslate2 does not need it, continuing")

# ---------------------------------------------------------------- 4. the load, offline, timed
import faster_whisper  # noqa: E402

log(f"faster_whisper imported ({time.time() - T0:.2f}s elapsed)")
MODEL = os.environ.get("WHISPER_MODEL_DIR", r"F:\hf-cache\whisper")
log(f"loading large-v3-turbo from {MODEL} device=cuda compute_type=float16 local_files_only=True ...")
t = time.time()
m = faster_whisper.WhisperModel(
    "large-v3-turbo", device="cuda", compute_type="float16",
    download_root=MODEL, local_files_only=True,
)
log(f"MODEL LOADED in {time.time() - t:.2f}s   <-- under a minute means (c) was the HF hub")

# ---------------------------------------------------------------- 5. prove it decodes
probe = os.environ.get("PROBE_WAV", r"C:\Users\riswi\AppData\Local\hermes\cache\scratch\ris_voice\ris_voice_48k.wav")
if pathlib.Path(probe).exists():
    log(f"transcribing real human speech: {probe}")
    t = time.time()
    segs, info = m.transcribe(probe, language="en", beam_size=1)
    text = " ".join(s.text.strip() for s in segs)
    log(f"decoded in {time.time() - t:.2f}s  ({info.duration:.1f}s audio, "
        f"speed factor {info.duration / max(time.time() - t, 1e-9):.1f}x realtime)")
    log("transcript: " + text.strip())
else:
    log(f"no probe wav at {probe} — skipping the decode proof")
