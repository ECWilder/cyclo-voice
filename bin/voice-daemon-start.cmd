@echo off
REM Cyclo's warm STT daemon. Started at logon by the CycloVoiceDaemon scheduled task, and re-started
REM by voice-daemon-watchdog.cmd if the port stops answering.
REM
REM Why a daemon at all: Hermes invokes the STT client once per utterance, and a cold
REM WhisperModel() costs ~30 s here (the int8 conversion runs at load). With the model warm, a
REM 28 s clip transcribes in ~16 s. Without it, every sentence would start with a half-minute pause.
REM
REM Do NOT move this off the NVMe onto F:. F: is a USB HDD measured at ~27 MB/s and a 1.6 GB model
REM load from it looks exactly like a hang.

setlocal
set VENV_PY=F:\cyclo-voice\.venv-whisper\Scripts\python.exe
set SCRIPT=F:\cyclo-voice\tools\voice_daemon.py
set LOGDIR=F:\cyclo-voice\docs
set LOG=%LOGDIR%\voice_daemon.log

if not exist "%LOGDIR%" mkdir "%LOGDIR%"
echo [%DATE% %TIME%] starting voice daemon >> "%LOG%"
"%VENV_PY%" "%SCRIPT%" --port 8765 >> "%LOG%" 2>&1
echo [%DATE% %TIME%] voice daemon exited with %ERRORLEVEL% >> "%LOG%"
endlocal
