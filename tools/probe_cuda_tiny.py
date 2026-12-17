"""Isolate the hang: does ANY model load on CUDA here, or only the 1.6 GB one?

Previous probe result (decisive on two of three suspects):
  * get_cuda_device_count() = 1                       -> backend sees the RTX 5070
  * get_supported_compute_types('cuda') has float16   -> path is available
  * the large-v3-turbo load STILL hung with local_files_only=True -> suspect (c), the HF hub
    HEAD/etag check, is RULED OUT. So is (a).

That leaves (b): DLL/kernel resolution or first-run init. A tiny model separates them — it is the same
code path, ~75 MB instead of 1.6 GB, and it either comes up in seconds or it does not.

Every attempt is bounded and the elapsed time is printed, so a hang localises itself.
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
log(f"PATH primed with {len(bins)} nvidia bin dirs")

from faster_whisper import WhisperModel  # noqa: E402

log("faster_whisper imported")

MODEL = os.environ.get("WHISPER_MODEL_DIR", r"F:\hf-cache\whisper")

for label, kwargs in (
    ("tiny   cuda float32 ", dict(model_size_or_path="tiny", device="cuda", compute_type="float32")),
    ("tiny   cuda int8_f16", dict(model_size_or_path="tiny", device="cuda", compute_type="int8_float16")),
    ("tiny   cuda float16 ", dict(model_size_or_path="tiny", device="cuda", compute_type="float16")),
    ("tiny   cpu  int8    ", dict(model_size_or_path="tiny", device="cpu", compute_type="int8")),
):
    log(f"attempt: {label} ...")
    t = time.time()
    try:
        m = WhisperModel(download_root=MODEL, **kwargs)
        log(f"  OK  {label} loaded in {time.time() - t:.2f}s")
        del m
    except Exception as e:  # noqa: BLE001
        log(f"  ERR {label} {type(e).__name__}: {e}")
