@echo off
REM Silence-when-healthy watchdog for BOTH warm voice daemons.
REM
REM   8765  STT (the EARS)   8766  TTS (the MOUTH)
REM
REM Prints NOTHING on the healthy path, so it can run every few minutes without generating noise.
REM Ports come from CYCLO_VOICE_PORT / CYCLO_TTS_PORT, the same variables the clients read, so the
REM watchdog and the clients cannot drift apart.

setlocal enabledelayedexpansion
set SPORT=8765
if not "%CYCLO_VOICE_PORT%"=="" set SPORT=%CYCLO_VOICE_PORT%
set TPORT=8766
if not "%CYCLO_TTS_PORT%"=="" set TPORT=%CYCLO_TTS_PORT%
set SPY=F:\cyclo-voice\.venv-whisper\Scripts\python.exe
set TPY=C:\Users\riswi\AppData\Local\hermes\cache\tts-venv\Scripts\python.exe
set LOGDIR=F:\cyclo-voice\docs
if not exist "%LOGDIR%" mkdir "%LOGDIR%"

"%SPY%" -c "import socket,sys;s=socket.socket();s.settimeout(3);sys.exit(0 if s.connect_ex(('127.0.0.1',%SPORT%))==0 else 1)"
if not %ERRORLEVEL%==0 (
  echo [%DATE% %TIME%] EAR daemon not answering on %SPORT% - starting it >> "%LOGDIR%\voice-daemon-watchdog.log"
  start "cyclo-stt" /min "F:\cyclo-voice\bin\stt-daemon.cmd"
)

"%TPY%" -c "import socket,sys;s=socket.socket();s.settimeout(3);sys.exit(0 if s.connect_ex(('127.0.0.1',%TPORT%))==0 else 1)"
if not %ERRORLEVEL%==0 (
  echo [%DATE% %TIME%] MOUTH daemon not answering on %TPORT% - starting it >> "%LOGDIR%\voice-daemon-watchdog.log"
  start "cyclo-tts" /min "F:\cyclo-voice\bin\tts-daemon.cmd"
)

exit /b 0
