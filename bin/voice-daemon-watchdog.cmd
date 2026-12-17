@echo off
REM Silence-when-healthy watchdog for Cyclo's warm STT daemon.
REM
REM Checks the loopback port the daemon serves on. If it does not answer, start it again. Prints
REM NOTHING on the healthy path, so it can run every few minutes without generating noise.
REM
REM Reads the port from CYCLO_VOICE_PORT (default 8765), the same variable the client uses, so the
REM two cannot drift apart.

setlocal enabledelayedexpansion
set PORT=8765
if not "%CYCLO_VOICE_PORT%"=="" set PORT=%CYCLO_VOICE_PORT%
set VENV_PY=F:\cyclo-voice\.venv-whisper\Scripts\python.exe
set LOG=F:\cyclo-voice\docs\voice-daemon-watchdog.log

"%VENV_PY%" -c "import socket,sys;s=socket.socket();s.settimeout(3);sys.exit(0 if s.connect_ex(('127.0.0.1',%PORT%))==0 else 1)"
if %ERRORLEVEL%==0 (
  exit /b 0
)

echo [%DATE% %TIME%] daemon not answering on %PORT% - starting it >> "%LOG%"
start "" /b "F:\cyclo-voice\bin\voice-daemon-start.cmd"
exit /b 0
