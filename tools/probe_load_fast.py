"""The same load, from the NVMe instead of the USB HDD. Timed, and it proves the decode.

Proven upstream of this: F: is a 5 TB USB HDD measured at ~27 MB/s; C: is an NVMe SSD at 2.2+ GB/s.
The 1.6 GB model load that "hung" for 13 and then 27 minutes was I/O-bound, not broken.
"""
import pathlib, site, sys, time
T0 = time.time()
def log(m): print(f"[{time.time()-T0:7.2f}s] {m}", flush=True)
bins = []
for sp in site.getsitepackages():
    niv = pathlib.Path(sp) / "nvidia"
    if niv.is_dir():
        bins += [str(s / "bin") for s in sorted(niv.iterdir()) if (s / "bin").is_dir()]
import os
os.environ["PATH"] = os.pathsep.join(bins + [os.environ.get("PATH", "")])
log(f"PATH primed with {len(bins)} nvidia dirs")
from faster_whisper import WhisperModel
SRC = r"C:\Users\riswi\AppData\Local\hermes\cache\whisper-model"
for dev, ct in (("cuda", "float16"), ("cpu", "int8")):
    log(f"loading large-v3-turbo from NVMe, device={dev} compute_type={ct} ...")
    t = time.time()
    m = WhisperModel(SRC, device=dev, compute_type=ct, local_files_only=True)
    log(f"  LOADED in {time.time()-t:.2f}s")
    for label, p in (("ris (28s, real human)", r"F:\cyclo-voice\reference\natural_ris_2026-12-17_48k.wav"),):
        if pathlib.Path(p).exists():
            t2 = time.time()
            segs, info = m.transcribe(p, language="en", beam_size=1)
            txt = " ".join(s.text.strip() for s in segs)
            el = time.time()-t2
            log(f"  {label}: {info.duration:.1f}s audio in {el:.2f}s "
                f"({info.duration/max(el,1e-9):.1f}x realtime)")
            log("  TRANSCRIPT: " + txt.strip())
    if dev == "cuda":
        pass
