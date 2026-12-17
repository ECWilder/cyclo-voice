# Layer 4 — the button. Where it actually stands.

## Set 2026-12-17 on both gateways

```
voice.voice_chat_mode = chained
```

`chained` is the fork's local path — the gateway's own STT listens, Hermes thinks, its own TTS speaks.
No vendor credential needed. Every vendor engine reports `available: false` on these boxes and none are
required; `auto` would otherwise drift toward whichever happened to have a key.

## The dead end, proven rather than assumed

**The phone's own engine can never speak in charles.** It is Hermes **v0.23.4**, and I read its code
over the tailnet:

- `speech/transcription/command.py` and the whole command-provider registry **do not exist** on it
  (the directory is empty) → no custom STT provider is possible, so no `tts.providers.<name>: {type: command}`
- **no pocket-tts** and no way to add one
- its TTS is **`edge`** — Microsoft cloud voices, over the internet

So the `edge` voice is what the phone can offer, and `stt.local.model: base` is what it can hear with.
Neither is ours. That is a *capability* gap, not a setting, and no menu search will close it.

## The route that works: point the app at opal

The app is a thin client. Pointed at **opal**, the phone becomes a microphone and a speaker while opal
does the work: `large-v3-turbo` off the NVMe for ears, `charles` off the pocket-tts daemon for the mouth.
Lighter phone, better voice, nothing leaves the machines, dashboard exposure is tailnet-only.

**Staged 2026-12-17, NOT live:**

```
webapp.enabled = true                # was false
webapp.host    = 100.123.214.3       # tailnet address, was 127.0.0.1
webapp.port    = 9120
```

The gateway only picks these up on a **restart**, and `hermes webapp` restarts the gateway — which
drops Discord for every profile in the constellation. Announced to Ris and deliberately **not fired**
without her yes. Nothing is exposed until that restart happens; flip `webapp.enabled` back to `false`
to abandon it entirely.

## Hard-won details, so the next attempt is short

**Login (the app's own flow, verified from inside the phone):**

- the endpoint is **`POST /auth/password-login`**, and it **requires a `provider` field**
  (`{"provider":"basic","username":...,"password":...}`) — without it you get 422 and a body that
  echoes the password back into terminal output. Do not debug auth with a curl that prints the body.
- success is `{"ok":true,"next":"/"}` + Set-Cookie; authenticated `/api/sessions` then returns 200
- **HTTP Basic (`curl -u`) does NOT work** — the dashboard answers `401 reason=no_cookie` and wants the
  form login plus a session cookie
- **the URL must be `http://`, not `https://`.** The app nudges toward HTTPS (correctly, on an open
  network) and the engine has nothing speaking TLS, so `https` gives `000 connection refused` and the
  app reports "Dashboard unreachable". Tailscale already encrypts the path; double-encrypting just
  breaks it.

**Installing the fork build on the phone:**

- `Files by Google`'s "Downloads" is a smart *category*, not the folder, and hides APKs. `Browse →
  Internal storage → Download` is the folder.
- Android 10+ blocks a **background** app from launching an installer — `termux-open` over SSH returns
  success and shows nothing. It works when **the user** runs it with Termux in the foreground.
- Working pattern: serve the APK from opal on the tailnet (a one-page HTML with a download button),
  then drop a one-word command into `$PREFIX/bin/go` that runs `termux-open <apk>`. Ris installed it
  with the single word `go`.
- Release checksums live beside each APK (`SHA256SUMS`); nar.27's APK is 93,550,846 bytes and every
  fork release so far is that same size, so **size cannot distinguish builds — hash it.**

**Secrets:** put a credential on the phone's clipboard with `termux-clipboard-set` instead of asking
Ris to type it, and write notes to a `600` file on the device rather than into chat. Never let a
diagnostic print a password; if one does, say so and offer a rotation.

## The assistant role

Both Hermes packages declare `.assistant.AssistantService` with `BIND_VOICE_INTERACTION` and
`android.voice_interaction` metadata, so either is eligible. With two copies installed, the Settings
picker entry must be the one whose name carries **`dev`** — otherwise the gesture opens the production
app, which does not have the voice work. The role could not be read remotely: Termux is a normal app
uid, so `settings list secure` and `dumpsys role` return nothing.

## What is still to do

1. Blink the gateway (with Ris's yes) so opal serves the dashboard on the tailnet.
2. Change the app's Server URL to `http://100.123.214.3:9120/`, sign in, and confirm the call button.
3. Only then press it — with `large-v3-turbo` and `charles` behind it, not `base` and `edge`.
