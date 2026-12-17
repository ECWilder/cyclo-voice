#!/usr/bin/env python3
"""Whisper STT client for Hermes' `command` STT provider (Cyclo's box).

Usage:
    python whisper_client.py <input_audio_path> [--language en] [--model large-v3-turbo]

Contract with Hermes' command-provider layer:
  - argv[1] is the input audio path
  - the TRANSCRIPT goes to stdout and nothing else does
  - diagnostics go to stderr

Design rules, all of them paid for by Narusya's writeup
(`F:/cyclo-voice/docs/voice-build-handoff.md`) so they don't cost us again:

1. **DLLs on PATH BEFORE the import.** ctranslate2's native extension binds cuBLAS at *import*
   time, so `os.add_dll_directory()` is already too late. The nvidia wheel's bin dirs are
   prepended to PATH first, then `faster_whisper` is imported.
2. **Resample explicitly, in ONE place, and print the rate.** Most ASR wrappers assume 16 kHz when
   handed a numpy array and skip decoding entirely -> empty transcripts, hallucination loops, and a
   WER of exactly 1.0000 that reads like a dead synthesizer. We decode to 16 kHz mono WAV with
   ffmpeg first and report it.
3. **large-v3-turbo on the GPU, never a smaller model "for speed".** It is ~6x faster AND cleaner;
   the small model on CPU is the worst default in the stack.
"""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

MODEL = "large-v3-turbo"
MODEL_DIR = os.environ.get("CYCLO_WHISPER_MODEL_DIR", r"F:/hf-cache/whisper")
TARGET_SR = 16000


def prepend_nvidia_dlls() -> list[str]:
    """Put the cuBLAS / cuDNN bin dirs on PATH before ctranslate2 is imported."""
    added = []
    try:
        import site

        roots = [Path(p) for p in site.getsitepackages()]
    except Exception:
        roots = []
    roots.append(Path(sys.prefix) / "Lib" / "site-packages")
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
    """Decode anything ffmpeg reads into 16 kHz mono PCM WAV. Explicit, once."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise SystemExit("ffmpeg not found on PATH -- cannot guarantee the 16 kHz contract")
    cmd = [ffmpeg, "-nostdin", "-y", "-i", src, "-ac", "1", "-ar", str(TARGET_SR),
           "-c:a", "pcm_s16le", dst]
    p = subprocess.run(cmd, capture_output=True)
    if p.returncode != 0:
        raise SystemExit("ffmpeg failed: " + p.stderr.decode(errors="replace")[-500:])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("input_path")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--language", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--compute-type", default="float16")
    ap.add_argument("--keep-wav", action="store_true")
    a = ap.parse_args()

    dlls = prepend_nvidia_dlls()
    print(f"[whisper_client] nvidia dll dirs on PATH: {dlls}", file=sys.stderr)

    from faster_whisper import WhisperModel

    t0 = time.time()
    os.makedirs(MODEL_DIR, exist_ok=True)
    model = WhisperModel(a.model, device=a.device, compute_type=a.compute_type,
                         download_root=MODEL_DIR, local_files_only=False)
    print(f"[whisper_client] model={a.model} device={a.device} {a.compute_type} "
          f"load={time.time() - t0:.2f}s", file=sys.stderr)

    tmp = None
    try:
        if Path(a.input_path).suffix.lower() == ".wav":
            tmpd = tempfile.mkdtemp(prefix="whisper16k_")
            tmp = os.path.join(tmpd, "in16k.wav")
        else:
            tmpd = tempfile.mkdtemp(prefix="whisper16k_")
            tmp = os.path.join(tmpd, "in16k.wav")
        to_16k_wav(a.input_path, tmp)
        print(f"[whisper_client] scoring at {TARGET_SR} Hz (resampled by ffmpeg)", file=sys.stderr)

        t1 = time.time()
        segments, info = model.transcribe(tmp, language=a.language, beam_size=5,
                                          vad_filter=True,
                                          condition_on_previous_text=False)
        text = " ".join(s.text.strip() for s in segments).strip()
        dt = time.time() - t1
        print(f"[whisper_client] lang={info.language} p={info.language_probability:.2f} "
              f"audio={info.duration:.2f}s decode={dt:.2f}s", file=sys.stderr)
    finally:
        if tmp and not a.keep_wav and os.path.exists(tmp):
            shutil.rmtree(os.path.dirname(tmp), ignore_errors=True)

    sys.stdout.write(text + "\n")


if __name__ == "__main__":
    main()
