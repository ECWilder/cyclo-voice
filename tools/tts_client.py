#!/usr/bin/env python3
"""TTS client for Hermes' `command` TTS provider (Cyclo's box).

Hermes' contract (speech/command_provider.py):

    <command> {text_path} {output_path}

  - ``{text_path}``   a file holding the reply text, written by Hermes
  - ``{output_path}`` the path the audio MUST end up at, with the format's suffix
  - stdout/stderr are diagnostics only; the test of success is the file existing and being non-empty

Design rules, each paid for once:

1. **Talk to the warm daemon** (`tools/tts_daemon.py`, port 8766). A cold `TTSModel.load_model()` is
   ~25 s; per-reply that turns a conversation into a slideshow. Falls back in-process if the daemon is
   down, so a missing daemon is slow rather than broken.
2. **The voice is Ris's pick: `charles`.** She chose it by ear and she is the genome's veto holder.
   `azelma` is Narusya's identity file — never use it here.
3. **pocket-tts needs no GPU.** It is a 100M CPU model, ~6x realtime on this box.
4. **Resample nothing.** pocket-tts emits 24 kHz mono; Hermes reads the file it is given.
"""

import argparse
import json
import os
import pathlib
import socket
import sys
import time

TTS_HOST = os.environ.get("CYCLO_TTS_HOST", "127.0.0.1")
TTS_PORT = int(os.environ.get("CYCLO_TTS_PORT", "8766"))
DEFAULT_VOICE_FILE = r"F:\cyclo-voice\voice_files\charles.safetensors"
DEFAULT_VOICE = "charles"


def ask_daemon(text: str, out: str, voice: str | None = None,
               timeout: float = 300.0) -> dict | None:
    payload = {"text": text, "out": out}
    if voice:
        payload["voice"] = voice          # the daemon holds one state per named voice
    try:
        with socket.create_connection((TTS_HOST, TTS_PORT), timeout=5.0) as s:
            s.settimeout(timeout)
            s.sendall((json.dumps(payload) + "\n").encode("utf-8"))
            buf = b""
            while b"\n" not in buf:
                chunk = s.recv(65536)
                if not chunk:
                    break
                buf += chunk
        if not buf:
            return None
        return json.loads(buf.decode("utf-8").splitlines()[0])
    except (OSError, ValueError):
        return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("text_path")
    ap.add_argument("output_path")
    ap.add_argument("--voice", default=DEFAULT_VOICE)
    ap.add_argument("--voice-file", default=DEFAULT_VOICE_FILE)
    ap.add_argument("--daemon", action="store_true",
                    help="require the warm daemon; do not fall back to a cold in-process load")
    a = ap.parse_args()

    text = pathlib.Path(a.text_path).read_text(encoding="utf-8").strip()
    if not text:
        print("[tts_client] empty text; nothing to say", file=sys.stderr)
        return 0

    out = pathlib.Path(a.output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        out.unlink()

    t0 = time.time()
    reply = None if os.environ.get("CYCLO_TTS_NO_DAEMON") else ask_daemon(text, str(out), a.voice)
    if reply and reply.get("ok") and out.exists():
        print(f"[tts_client] WARM daemon voice={a.voice}: synth={reply.get('seconds')}s "
              f"audio={reply.get('audio_seconds')}s speed={reply.get('speed')}x", file=sys.stderr)
        return 0
    if reply:
        print(f"[tts_client] daemon error: {reply.get('error')}", file=sys.stderr)
    if a.daemon:
        print("[tts_client] daemon required but not reachable", file=sys.stderr)
        return 1

    print(f"[tts_client] no warm daemon; loading in-process (this costs ~25 s)", file=sys.stderr)
    import scipy.io.wavfile
    from pocket_tts import TTSModel

    model = TTSModel.load_model()
    src = a.voice_file if pathlib.Path(a.voice_file).exists() else a.voice
    state = model.get_state_for_audio_prompt(src)
    t = time.time()
    audio = model.generate_audio(state, text)
    wav = audio.detach().cpu().numpy().astype("float32").reshape(-1)
    scipy.io.wavfile.write(str(out), model.sample_rate, wav)
    print(f"[tts_client] in-process: synth={time.time() - t:.2f}s "
          f"audio={len(wav) / model.sample_rate:.2f}s total={time.time() - t0:.2f}s", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
