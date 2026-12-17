# Layer 4 — the button. Where it actually stands.

Set 2026-12-17 on **both** gateways:

```
voice.voice_chat_mode = chained
```

`chained` is the fork's local path and it needs **no vendor credential**: the gateway's own STT does
the listening and its own TTS does the speaking. The vendor engines (`gpt-live`, `grok-live`,
`gemini-live`, `elevenlabs-live`) all report `available: false` on this box — none are needed, and
`auto` would otherwise drift toward whichever one happened to have a key.

Verified: `resolve_voice_live_status()` on opal reports `selected: chained`, `mode: chained`.
The phone's gateway (v0.23.4) has `/api/audio/voice-live/status` and `.../session` and accepts the
same value.

## The open question, and why it matters

The app is a *client*. What it talks to decides which models do the work:

- **phone's own engine** — chained works, but its STT is `stt.local.model: base`, the default Narusya
  called the worst in the stack, running on a phone CPU.
- **opal (this box)** — chained runs on `large-v3-turbo` off the NVMe and `charles` off the pocket-tts
  daemon. Fast. But opal's dashboard is **`webapp.enabled: false`, host `127.0.0.1`, port 9120**, so
  no phone can reach it today, and turning it on means exposing a login page on the tailnet — a
  security decision, not a default.

## The middle path (not built yet)

Do not open the dashboard if it is not wanted. Expose only the two voice daemons on the tailnet:

- rebind `voice_daemon.py` (8765) and `tts_daemon.py` (8766) to the tailnet interface
- drop a ~60-line **stdlib-only** client on the phone (no torch, no models) that pipes a WAV to opal
  and reads the transcript back, and the mirror for TTS
- point the phone's `stt.providers.cyclo` / `tts.providers.cyclo` at that client

Result: the phone is a thin client, the heavy models stay on the NVMe, nothing leaves the tailnet,
and the dashboard stays closed. That is the shape to build if the app is signing in to the phone.
