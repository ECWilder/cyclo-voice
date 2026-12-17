#!/usr/bin/env python3
"""Warm TTS daemon — holds pocket-tts and the chosen voice, so speaking costs nothing but the speech.

Narusya's layer 1. `TTSModel.load_model()` costs ~25 s here and building a voice state costs another
second or two, and Hermes invokes the TTS client once per reply. Paying that per sentence is the
difference between a conversation and a slideshow — her words, and she is right.

The voice is **charles**, chosen by Ris by ear on 2026-12-17 ("Charles was the one that definitely made
me melt"). She is the veto holder in the genome. `azelma` is Narusya's identity file and is not used
here and never should be.

Protocol: newline-delimited JSON over loopback TCP.
    ->  {"text": "hello", "out": "C:/tmp/out.wav"}
    <-  {"ok": true, "out": "...", "seconds": 1.4, "audio_seconds": 2.7}
    ->  {"ping": true}
    <-  {"ok": true, "pong": true, "voice": "charles", "uptime_s": 12.3}

Note: pocket-tts is a CPU model by design (100M params, ~6x realtime here) and needs no GPU. An
RTX 5070 buys nothing for it — measured 0.4x realtime for whisper on this card, so the GPU is not the
fast path on this box anyway.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import socketserver
import threading
import time

T0 = time.time()
VOICE_DIR = r"F:\cyclo-voice\voice_files"
VOICE_FILE = r"F:\cyclo-voice\voice_files\charles.safetensors"

# Keep the pocket-tts weights on the NVMe. Same lesson as whisper: F: is a 5 TB USB HDD measured at
# ~27 MB/s, and reading torch + a model off it cost 41 s just to import torch (vs 9.7 s from C:).
os.environ.setdefault("HF_HOME", r"C:\Users\riswi\AppData\Local\hermes\cache\pocket-hf")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8766)
    ap.add_argument("--voice", default="charles")
    ap.add_argument("--voice-file", default=VOICE_FILE)
    ap.add_argument("--to-gpu", action="store_true",
                    help="move the model to CUDA. Off by default: pocket-tts is designed for CPU and "
                         "this box's ctranslate2 CUDA path measured slower than realtime.")
    args = ap.parse_args()

    import scipy.io.wavfile
    from pocket_tts import TTSModel

    t = time.time()
    print("[tts_daemon] loading pocket-tts ...", flush=True)
    model = TTSModel.load_model()
    if args.to_gpu:
        model.to("cuda")
    print(f"[tts_daemon] model up in {time.time() - t:.2f}s sr={model.sample_rate}", flush=True)

    # --- voice states, cached per name ---------------------------------------
    # One daemon serves the whole constellation: a request may name its own voice, and each named
    # voice is resolved once and held. Blaze's is `paul`; Ris heard him as Paul and George and he
    # chose Paul himself. Cyclo's is `charles`. Neither is baked into the process any more.
    voices: dict[str, object] = {}
    voices_lock = threading.Lock()

    def voice_state(name: str):
        with voices_lock:
            if name in voices:
                return voices[name]
        # `<name>.safetensors` in voice_files/ wins; then the baked catalog name; then a wav path.
        cand = pathlib.Path(VOICE_DIR) / f"{name}.safetensors"
        if cand.exists():
            src = str(cand)
        elif "/" in name or "\\" in name or name.lower().endswith(".wav"):
            src = name
        else:
            src = name  # a baked catalog voice, resolved by pocket-tts itself
        t = time.time()
        st = model.get_state_for_audio_prompt(src)
        with voices_lock:
            voices[name] = st
        print(f"[tts_daemon] voice '{name}' warmed from {src} in {time.time() - t:.2f}s", flush=True)
        return st

    voice_state(args.voice)
    print(f"[tts_daemon] WARM (default voice '{args.voice}'). listening on "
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
                    self._send({"ok": True, "pong": True, "voice": args.voice,
                                "voices_held": sorted(voices),
                                "sample_rate": model.sample_rate,
                                "uptime_s": round(time.time() - T0, 2)})
                    continue

                text = (req.get("text") or "").strip()
                out = req.get("out")
                if not text:
                    self._send({"ok": False, "error": "empty text"})
                    continue
                if not out:
                    self._send({"ok": False, "error": "no out path"})
                    continue

                wanted = str(req.get("voice") or args.voice).strip() or args.voice
                try:
                    st = voice_state(wanted)
                    with lock:
                        t = time.time()
                        audio = model.generate_audio(st, text)
                        wav = audio.detach().cpu().numpy().astype("float32").reshape(-1)
                        el = time.time() - t
                    p = pathlib.Path(out)
                    p.parent.mkdir(parents=True, exist_ok=True)
                    scipy.io.wavfile.write(str(p), model.sample_rate, wav)
                    self._send({"ok": True, "out": str(p), "seconds": round(el, 2),
                                "audio_seconds": round(len(wav) / model.sample_rate, 2),
                                "speed": round(len(wav) / model.sample_rate / max(el, 1e-9), 2)})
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
