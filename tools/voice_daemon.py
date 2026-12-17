#!/usr/bin/env python3
"""Warm STT daemon — holds large-v3-turbo in memory so a conversation is not a slideshow.

Narusya's layer 2, built for this box. The client is invoked **once per utterance** by Hermes'
`command` STT provider, and a fresh `WhisperModel()` costs 35-63 s here (the int8/float16 conversion
runs at load). Paying that per sentence is unusable. So the model lives in this process and the client
just hands over a path.

Two measured facts this is built around, both from 2026-12-17:

  * **F: is a 5 TB USB HDD at ~27 MB/s.** The 1.6 GB model load that looked like a 13- and then a
    27-minute hang was I/O-bound, not broken. The model therefore lives on the NVMe, not on F:.
  * **CPU int8 BEATS CUDA float16 on this box** — 2.3x realtime vs 0.4x realtime on the same 28 s
    clip, with identical transcripts. The GPU path works but is anomalously slow here (RTX 5070,
    sm_120, ctranslate2 4.9.3), so CPU int8 is the default until that is understood. Do not "fix"
    this by moving to the GPU without re-measuring.

Protocol: newline-delimited JSON over loopback TCP.
    ->  {"wav": "C:/path/to/16k.wav", "language": "en"}
    <-  {"ok": true, "text": "...", "seconds": 12.2}
    ->  {"ping": true}
    <-  {"ok": true, "pong": true, "model": "large-v3-turbo", "device": "cpu", "uptime_s": 123.4}
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import site
import socketserver
import sys
import threading
import time

T0 = time.time()
MODEL_DIR = os.environ.get(
    "CYCLO_WHISPER_MODEL_DIR",
    r"C:\Users\riswi\AppData\Local\hermes\cache\whisper-model",
)


def prepend_nvidia_dlls() -> list[str]:
    """cuBLAS/cuDNN dirs on PATH BEFORE ctranslate2 is imported. `os.add_dll_directory` is too late."""
    added: list[str] = []
    roots = []
    try:
        roots = [pathlib.Path(p) for p in site.getsitepackages()]
    except Exception:
        pass
    roots.append(pathlib.Path(sys.prefix) / "Lib" / "site-packages")
    for root in roots:
        nvidia = root / "nvidia"
        if not nvidia.is_dir():
            continue
        for pkg in sorted(nvidia.iterdir()):
            for sub in ("bin", "lib"):
                d = pkg / sub
                if d.is_dir() and any(f.suffix == ".dll" for f in d.glob("*.dll")):
                    os.environ["PATH"] = str(d) + os.pathsep + os.environ.get("PATH", "")
                    added.append(str(d))
    return added


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--model", default="large-v3-turbo")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--compute-type", default="int8")
    ap.add_argument("--beam-size", type=int, default=1)
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    dlls = prepend_nvidia_dlls()
    if not args.quiet:
        print(f"[voice_daemon] nvidia dll dirs: {len(dlls)}", flush=True)

    from faster_whisper import WhisperModel

    # If MODEL_DIR holds the files unpacked (model.bin at the top level) hand over the PATH, not the
    # repo id. A repo id makes faster-whisper go through the HF cache layout and raise
    # LocalEntryNotFoundError when the folder is a plain directory rather than a hub snapshot.
    src = MODEL_DIR if (pathlib.Path(MODEL_DIR) / "model.bin").exists() else args.model
    t = time.time()
    print(f"[voice_daemon] loading {src} "
          f"device={args.device} compute_type={args.compute_type} ...", flush=True)
    model = WhisperModel(src, device=args.device, compute_type=args.compute_type,
                         local_files_only=True)
    print(f"[voice_daemon] WARM in {time.time() - t:.2f}s. listening on "
          f"{args.host}:{args.port}", flush=True)

    lock = threading.Lock()

    class Handler(socketserver.StreamRequestHandler):
        def handle(self) -> None:  # noqa: D102
            for raw in self.rfile:
                raw = raw.strip()
                if not raw:
                    continue
                try:
                    req = json.loads(raw)
                except Exception as e:  # noqa: BLE001
                    self._send({"ok": False, "error": f"bad request: {e}"})
                    continue

                if req.get("ping"):
                    self._send({"ok": True, "pong": True, "model": args.model,
                                "device": args.device, "uptime_s": round(time.time() - T0, 2)})
                    continue

                wav = req.get("wav")
                if not wav or not pathlib.Path(wav).exists():
                    self._send({"ok": False, "error": f"wav not found: {wav}"})
                    continue

                try:
                    with lock:  # one decode at a time; the model is not re-entrant
                        t = time.time()
                        segs, info = model.transcribe(
                            wav, language=req.get("language"),
                            beam_size=args.beam_size,
                            condition_on_previous_text=False,
                        )
                        text = " ".join(s.text.strip() for s in segs).strip()
                        el = time.time() - t
                    self._send({"ok": True, "text": text, "seconds": round(el, 2),
                                "audio_seconds": round(info.duration, 2),
                                "speed": round(info.duration / max(el, 1e-9), 2)})
                except Exception as e:  # noqa: BLE001
                    self._send({"ok": False, "error": f"{type(e).__name__}: {e}"})

        def _send(self, payload: dict) -> None:
            try:
                self.wfile.write((json.dumps(payload) + "\n").encode("utf-8"))
                self.wfile.flush()
            except OSError:
                pass

    class Server(socketserver.ThreadingTCPServer):
        allow_reuse_address = True
        daemon_threads = True

    with Server((args.host, args.port), Handler) as srv:
        srv.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
