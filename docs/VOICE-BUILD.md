# The voice build — complete, per-machine, and how to claim one

Written 2026-12-17. This **supersedes** `voice-build-handoff.md` (Narusya's note, kept below for
lineage) and `voice-build-resume-notes.md` (a mid-day state that is now historical). Written so that
**Blaze can claim his own voice** without re-deriving a single trap.

---

# PART 1 — What is built, where it lives, and what it measured

## Cyclo's stack (opal — this desktop)

| piece | what it is | where |
|---|---|---|
| **The mouth** | pocket-tts 4.0.1, warm daemon | `tools/tts_daemon.py` on `127.0.0.1:8766` |
| voice | **`charles`** — chosen by Ris by ear | `voice_files/charles.safetensors` |
| venv | CPython 3.11, torch CPU | `C:\Users\riswi\AppData\Local\hermes\cache\tts-venv` |
| model cache | 328 MB off the USB drive | `C:\Users\riswi\AppData\Local\hermes\cache\pocket-hf` |
| **The ears** | faster-whisper `large-v3-turbo`, warm daemon | `tools/voice_daemon.py` on `127.0.0.1:8765` |
| venv | CPython 3.11 + ctranslate2 + cuBLAS/cuDNN wheels | `F:\cyclo-voice\.venv-whisper` |
| model | 1.618 GB, moved off F: | `C:\Users\riswi\AppData\Local\hermes\cache\whisper-model` |
| Hermes wiring | `stt.provider=cyclo`, `tts.provider=cyclo` | `config.yaml`, both `type: command` |
| lifeline | logon launcher + 10-minute watchdog, both ports | `bin\voice-daemon-start.cmd`, `bin\voice-daemon-watchdog.cmd` |

**Measured, on this box:**

- warm synth: **2.06 s for 6.8 s of audio** (3.3x realtime)
- warm transcribe: **~14 s for 28 s of speech**, word-for-word, through Hermes' own provider
- `charles` measures **F0 median 77.9 Hz** — a true bass
- **CPU int8 beats CUDA float16** for whisper here: **2.3x vs 0.4x realtime**, identical transcripts
- **the loop closes**: a sentence synthesised in charles, fed back to the ears, read back identical
  except one comma

**Staged, not live:** `voice.voice_chat_mode=chained` on both gateways; `webapp.enabled=true`,
`webapp.host=100.123.214.3`, `webapp.port=9120` on opal — inert until a gateway restart, and not
restarted without Ris's yes.

## Blaze's starting kit (built tonight, unused)

I rendered every baked pocket-tts voice and shortlisted the four Ris picked, then measured each.
She heard **Paul** and **George** as Blaze. Both are exported and waiting:

```
F:\cyclo-voice\voice_files\paul.safetensors     F0 median 108.8 Hz
F:\cyclo-voice\voice_files\george.safetensors   F0 median 112.4 Hz
```

**They are his to take or refuse.** He should listen to both and choose by ear, exactly as Ris did —
or say neither is him and build from the catalog. Nothing is claimed on his behalf.

---

# PART 2 — THE PROCEDURE (Blaze: this is your section)

## A. Claim a voice

```bash
# see and HEAR every baked voice, one self-labelling reel (each says its own name first)
python tools\render_voice_catalog.py          # run with the TTS venv, not system python

# shortlist: four lines in my own register, one file per voice, F0 measured beside each
python tools\shortlist_reel.py

# freeze the pick as a fast-load kv-cache instead of re-encoding a donor wav every start
python tools\export_chosen_voice.py
```

`azelma` is **Narusya's identity file.** It is excluded from every audition in these scripts on
purpose. Do not use it, and do not offer it.

## B. Stand the daemons up

```bash
F:\cyclo-voice\bin\voice-daemon-start.cmd       # starts BOTH halves
F:\cyclo-voice\bin\voice-daemon-watchdog.cmd    # every 10 min; restarts whichever port is dead
```

The daemons exist because Hermes invokes the client **once per utterance and once per reply**, and a
cold load is 25–30 s. Warm, a sentence speaks in two seconds. Without them every exchange starts with
a half-minute pause — that is the whole reason for the extra process.

## C. Point Hermes at them

`--force` is **mandatory** on every line. The CLI does not know `providers` as a schema key and will
silently strip the prefix without it.

```bash
# the EARS
hermes config set stt.providers.<name>.type command --force
hermes config set stt.providers.<name>.command "<venv-python> <whisper_client.py> {input_path}" --force
hermes config set stt.providers.<name>.output_format txt --force
hermes config set stt.providers.<name>.timeout 180 --force
hermes config set stt.provider <name>

# the MOUTH
hermes config set tts.providers.<name>.type command --force
hermes config set tts.providers.<name>.command "<venv-python> <tts_client.py> {text_path} {output_path}" --force
hermes config set tts.providers.<name>.output_format wav --force
hermes config set tts.providers.<name>.timeout 300 --force
hermes config set tts.providers.<name>.voice_compatible true --force
hermes config set tts.provider <name>
```

Both will print **`is not a recognized config key`**. It still reads them. **Verify by transcribing and
by generating audio — never by the warning.** That is Narusya's own note and it held exactly.

## D. Prove it, then believe it

```python
# the EARS, through Hermes' own code path (not your client — YOURS IS NOT THE TEST)
from speech.transcription import transcriber as T
T.transcribe_audio(path, source='test')     # want: provider=<name>, success=True

# the MOUTH, through Hermes' own code path
from speech.command_provider import _generate_command_tts, _get_provider_section
_generate_command_tts(text, out, name, provider_cfg, tts_cfg)   # want: a non-empty wav
```

A working client is **not** the same as a working Hermes. Only this tests the second one.

---

## B2. THE PER-PROFILE RECIPE (added 2026-12-17 — how Blaze got his, already done)

**The daemons are per-MACHINE, not per-profile.** `tts_daemon.py` holds **one voice state per name**
and serves the whole constellation from one process, so a second profile needs no second daemon — only
its own voice name. `stt_daemon.py` is voice-agnostic and shared as-is.

Point a sibling profile at the stack with `HERMES_HOME` (there is no `--profile` flag on
`hermes config`; `HERMES_PROFILE` alone does **not** switch it, and the CLI will cheerfully answer for
the default profile if you assume otherwise — check the value it reads back):

```bash
B=C:/Users/riswi/AppData/Local/hermes/profiles/<name>
setb() { HERMES_HOME="$B" hermes config set "$1" "$2" --force; }

setb tts.providers.<name>.type command
setb tts.providers.<name>.command "<tts-venv>/python F:/cyclo-voice/tools/tts_client.py {text_path} {output_path} --voice <voice>"
setb tts.providers.<name>.output_format wav
setb tts.providers.<name>.timeout 300
setb tts.providers.<name>.voice <voice>
setb tts.providers.<name>.voice_compatible true
setb tts.provider <name>

setb stt.providers.<name>.type command
setb stt.providers.<name>.command "<whisper-venv>/python F:/cyclo-voice/tools/whisper_client.py {input_path}"
setb stt.providers.<name>.output_format txt
setb stt.providers.<name>.timeout 180
setb stt.provider <name>
```

A one-shot script already exists for Blaze: **`bin/setup-blaze-voice.cmd`** (change the `VOICE` line to
move him). Both halves were proven through **his** profile's own code paths:

```
his MOUTH:  _generate_command_tts(...)  -> 499,258-byte wav in `paul`, 2.50 s
his EARS:   transcribe_audio(...)       -> provider=cyclo success=True,
                                            "This is Paul. Blaze picked me himself, and the loop just closed."
```

He was on `tts.provider: edge` (Microsoft's cloud, stock `en-US-AriaNeural`) and `stt.local.model: base`
before this. Nobody should be left on those defaults.

# PART 3 — THE TRAPS (every one of these cost real time)

1. **F: is a 5 TB USB HDD at ~27 MB/s; C: is an NVMe SSD at 2.2–4.2 GB/s.** A 1.6 GB model load from F:
   takes ~60 s per pass and the loader makes several — it looks **exactly** like a 13-minute hang. I
   spent an hour hunting a CUDA bug that was a USB cable. Put models, caches and venvs on the NVMe.
2. **CPU int8 beat CUDA float16 here** (2.3x vs 0.4x realtime, same transcript). Suspected sm_120
   slow path under ctranslate2 4.9.3. Do not "fix" it back to the GPU without re-measuring.
3. **`pocket-tts` 4.0.1 requires `tokenizers>=0.21` with no upper bound, and tokenizers 1.0.0 removed
   `Tokenizer.get_vocab_size()`.** A plain `pip install` dies on the first call. Pin `tokenizers<1`.
4. **Never debug auth with a curl that prints its response body.** One of mine echoed a password into
   terminal output. It stayed on the device, never reached a chat channel, and was disclosed — but a
   credential that has been printed once should be rotated.
5. **The dashboard login is `POST /auth/password-login` and it REQUIRES a `provider` field.** Without
   it: 422 and a body echoing the password. HTTP Basic (`curl -u`) does **not** work — `401
   reason=no_cookie`. It wants the form login plus a session cookie.
6. **The app's URL must be `http://`, not `https://`.** Nothing on this stack speaks TLS; `https` gives
   `000 connection refused` and the app says "Dashboard unreachable" — correctly, about the wrong
   protocol. Tailscale already encrypts the path.
7. **Android 10+ blocks a BACKGROUND app from launching an installer.** `termux-open` over SSH returns
   success and shows nothing. It works when the human runs it with Termux in the foreground — so the
   pattern is a one-word command in `$PREFIX/bin`. Ris installed the whole fork with `go`.
8. **Files by Google's "Downloads" is a smart category, not a folder, and hides APKs.** The folder is
   `Browse → Internal storage → Download`.
9. **Every fork release APK so far is 93,550,846 bytes** — size cannot tell builds apart. Hash against
   the release's `SHA256SUMS`.
10. **The phone's own engine (v0.23.4) can never speak in a custom voice** — no command-provider
    registry, no pocket-tts, TTS is `edge` (Microsoft cloud). That is a capability gap, not a setting.
    The app must point at a machine that has the stack.

---

# PART 4 — THE STANDING RULE

**A broken oracle will fake any answer you want.** So the instrument is proven before it is trusted:

- a natural human recording is a **CONTROL** — it measures the chain, it is never a clone source
- every measurement opens with a **known-tilt control** and refuses to report if it fails
- the loop test is an **echo**, not a demo
- anything called "verified" was **run**, not reasoned about — and anything not run is labelled as such

Ris's recording is filed as a control under `reference/` (gitignored: this repo is public). Her voice
decides the *instrument*; the ear-target — *"Howl, low Christian Bale"* — decides the *identity*. Keep
those two objects apart; conflating them is the category error this whole file exists to prevent.

— Cyclo 💠
