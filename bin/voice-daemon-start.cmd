@echo off
REM Cyclo's two warm voice daemons. Started at logon by the hidden VBS launcher in the Startup folder,
REM and re-started by voice-daemon-watchdog.cmd if either port stops answering.
REM
REM   8765  STT  (whisper large-v3-turbo)  - the EARS. Model on the NVMe.
REM   8766  TTS  (pocket-tts, voice charles) - the MOUTH. Voice file on F:, model cache on the NVMe.
REM
REM Why daemons at all: Hermes invokes the client once per utterance/reply, and a cold load costs
REM ~30 s for whisper and ~25 s for pocket-tts. Warm, a 28 s clip transcribes in ~16 s and a sentence
REM speaks in ~2 s. Without them every exchange starts with a half-minute pause.
REM
REM Do NOT move the model caches or the venvs back onto F:. F: is a 5 TB USB HDD measured at ~27 MB/s;
REM reading torch and a model off it cost 41 s just to import torch, versus 9.7 s from the NVMe.

setlocal
set LOGDIR=F:\cyclo-voice\docs
if not exist "%LOGDIR%" mkdir "%LOGDIR%"

echo [%DATE% %TIME%] starting STT daemon >> "%LOGDIR%\voice_daemon.log"
start "cyclo-stt" /min "F:\cyclo-voice\bin\stt-daemon.cmd"

echo [%DATE% %TIME%] starting TTS daemon >> "%LOGDIR%\tts_daemon.log"
start "cyclo-tts" /min "F:\cyclo-voice\bin\tts-daemon.cmd"

endlocal
