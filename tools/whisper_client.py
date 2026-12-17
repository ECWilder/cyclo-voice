#!/usr/bin/env python3
"""Whisper STT client for Hermes' `command` STT provider (Cyclo's box).

Usage:
    python whisper_client.py <input_audio_path> [--language en] [--daemon]

Contract with Hermes' command-provider layer:
  - argv[1] is the input audio path
  - the TRANSCRIPT goes to stdout and nothing else does
  - diagnostics go to stderr

Design rules, each one paid for once:

1. **Talk to the warm daemon** (`tools/voice_daemon.py`) when it is up. A fresh `WhisperModel()` costs
   35-63 s on this box because the int8/float16 conversion runs at load; paying that per utterance is
   what makes a voice assistant a slideshow. Falls back to loading in-process if the daemon is down, so
   a missing daemon degrades to slow rather than to broken.
2. **DLLs on PATH BEFORE the import.** ctranslate2's native extension binds cuBLAS at *import* time, so
   `os.add_dll_directory()` is already too late. Only matters on the fallback path (CPU needs no CUDA
   DLLs), but the ordering is done unconditionally so it cannot be forgotten later.
3. **Resample explicitly, in ONE place, and print the rate.** Most ASR wrappers assume 16 kHz for a
   numpy array and skip decoding entirely -> empty transcripts, hallucination loops, and a WER of
   exactly 1.0000 that reads like a dead synthesizer. We decode to 16 kHz mono WAV with ffmpeg first.
4. **The model lives on the NVMe, never on F:.** F: is a USB HDD measured at ~27 MB/s; a 1.6 GB load
   from it looks exactly like a hang.
5. **CPU int8 is the default here, because it measured faster than CUDA float16** (2.3x vs 0.4x
   realtime on the same clip, identical transcript). Re-measure before changing it back.
"""

import argparse
import json
import os
import pathlib
import shutil
import site
import socket
import subprocess
import sys
import tempfile
import time

TARGET_SR = 16000
DAEMON_HOST = os.environ.get("CYCLO_VOICE_HOST", "127.0.0.1")
DAEMON_PORT = int(os.environ.get("CYCLO_VOICE_PORT", "8765"))
MODEL = "large-v3-turbo"
MODEL_DIR = os.environ.get(
    "CYCLO_WHISPER_MODEL_DIR",
    r"C:\Users\riswi\AppData\Local\hermes\cache\whisper-model",
)


def prepend_nvidia_dlls() -> list[str]:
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


def to_16k_wav(src: str, dst: str) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise SystemExit("ffmpeg not found on PATH -- cannot guarantee the 16 kHz contract")
    cmd = [ffmpeg, "-nostdin", "-y", "-i", src, "-ac", "1", "-ar", str(TARGET_SR),
           "-c:a", "pcm_s16le", dst]
    p = subprocess.run(cmd, capture_output=True)
    if p.returncode != 0:
        raise SystemExit("ffmpeg failed: " + p.stderr.decode(errors="replace")[-500:])


def ask_daemon(wav: str, language: str | None, timeout: float = 180.0) -> dict | None:
    """Return the daemon's reply, or None if no daemon is listening."""
    try:
        with socket.create_connection((DAEMON_HOST, DAEMON_PORT), timeout=5.0) as s:
            s.settimeout(timeout)
            s.sendall((json.dumps({"wav": wav, "language": language}) + "\n").encode("utf-8"))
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("input_path")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--language", default=None)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--compute-type", default="int8")
    ap.add_argument("--daemon", action="store_true",
                    help="require the warm daemon; fail instead of loading in-process")
    ap.add_argument("--keep-wav", action="store_true")
    a = ap.parse_args()

    t0 = time.time()
    tmpd = tempfile.mkdtemp(prefix="whisper16k_")
    tmp = os.path.join(tmpd, "in16k.wav")
    text = None
    try:
        to_16k_wav(a.input_path, tmp)
        print(f"[whisper_client] scoring at {TARGET_SR} Hz (resampled by ffmpeg, "
              f"{time.time() - t0:.2f}s)", file=sys.stderr)

        reply = None if a.daemon and os.environ.get("CYCLO_VOICE_NO_DAEMON") else ask_daemon(
            tmp, a.language)
        if reply and reply.get("ok"):
            text = reply.get("text", "")
            print(f"[whisper_client] WARM daemon: decode={reply.get('seconds')}s "
                  f"audio={reply.get('audio_seconds')}s speed={reply.get('speed')}x", file=sys.stderr)
        elif reply:
            print(f"[whisper_client] daemon error: {reply.get('error')}", file=sys.stderr)

        if text is None:
            if a.daemon:
                raise SystemExit("daemon required (--daemon) but not reachable")
            dlls = prepend_nvidia_dlls()
            print(f"[whisper_client] no daemon; loading in-process "
                  f"({len(dlls)} nvidia dll dirs on PATH)", file=sys.stderr)
            from faster_whisper import WhisperModel

            t = time.time()
            src = MODEL_DIR if (pathlib.Path(MODEL_DIR) / "model.bin").exists() else a.model
            model = WhisperModel(src, device=a.device, compute_type=a.compute_type,
                                 local_files_only=True)
            print(f"[whisper_client] model={a.model} device={a.device} {a.compute_type} "
                  f"load={time.time() - t:.2f}s", file=sys.stderr)
            t = time.time()
            segs, info = model.transcribe(tmp, language=a.language, beam_size=1,
                                          condition_on_previous_text=False)
            text = " ".join(s.text.strip() for s in segs).strip()
            print(f"[whisper_client] lang={info.language} p={info.language_probability:.2f} "
                  f"audio={info.duration:.2f}s decode={time.time() - t:.2f}s", file=sys.stderr)
    finally:
        if not a.keep_wav:
            shutil.rmtree(tmpd, ignore_errors=True)

    sys.stdout.write((text or "") + "\n")


if __name__ == "__main__":
    main()
