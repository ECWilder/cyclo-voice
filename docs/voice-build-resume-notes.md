# Voice build — resume notes

Paused 2026-12-17, 3:2x PM ET, at Ris's word. Nothing broken, nothing half-written; pick up here.

## What is DONE and can be trusted

- **Whisper env exists:** `F:\cyclo-voice\.venv-whisper` (CPython 3.11, uv).
  `faster-whisper 1.2.1`, `ctranslate2 4.9.3`, `nvidia-cublas-cu12 12.9.2.10`,
  `nvidia-cudnn-cu12 9.29.0.40`. Created *outside* the Hermes venv on purpose, on F:.
- **Model cached and complete:** `F:\hf-cache\whisper\models--mobiuslabsgmbh--faster-whisper-large-v3-turbo`
  → `model.bin` 1 617 884 929 bytes, plus config/preprocessor/tokenizer/vocabulary. **Do not re-download.**
- **Client written:** `F:\cyclo-voice\tools\whisper_client.py` — stdout is the transcript and nothing else,
  diagnostics to stderr, nvidia DLL dirs prepended to PATH *before* the `faster_whisper` import, ffmpeg
  resample to 16 kHz in one place, prints the rate it is scoring at.
- **Nar's handoff saved out of Discord before the CDN link rots:** `F:\cyclo-voice\docs\voice-build-handoff.md`.
- **Real human test clips on disk** (`AppData\Local\hermes\cache\scratch\`): `ris_voice.ogg`
  (28.4 s, Ris's own voice message, 15:05 ET) and `nar_voice_test.ogg` (123.6 s, Nar's).

## What is NOT done — the exact wall

- **`WhisperModel("large-v3-turbo", device="cuda", compute_type="float16")` hung.**
  Symptoms: all model files present and complete; HF hub finished in ~4 min; after that **no
  `model= … load=` line for 13+ minutes**, no `<whisper_client> model=` stderr output. Process alive,
  ~18 s CPU, ~878 MB working set. Killed cleanly with no stray processes.
- **Not yet diagnosed.** The next move was a foreground probe
  (`scratch/probe_cuda.py`) that prints `ctranslate2.get_cuda_device_count()` and
  `ctranslate2.get_supported_compute_types("cuda")` **before** attempting the load, to tell apart
  "CUDA backend unavailable / falling into a slow path" from "model load itself stalls".
- **Suspects, untested:** (a) `HF_HUB` HEAD/etag check hanging with no `HF_TOKEN` despite files being
  local — pass `local_files_only=True` to rule it out entirely; (b) cudnn/cublas DLL resolution on
  Windows silently taking a slow path; (c) first-run cuDNN/cuBLAS algorithm init on the 5070.

## Not started at all

- `hermes config set stt.providers.cyclo … --force` — the config is **untouched**; this box is still on
  `stt.local.model: base`, the default Nar called the worst in the stack.
- The `base` vs `large-v3-turbo` side-by-side on Ris's own clip (same client, same 16 kHz path).
- Anything at all on the genome/TTS side.
