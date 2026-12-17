@echo off
REM STT daemon (the EARS): whisper large-v3-turbo, warm, on 127.0.0.1:8765.
REM CPU int8 by default - measured 2.3x realtime, versus 0.4x for CUDA float16 on this box.
setlocal
set LOG=F:\cyclo-voice\docs\voice_daemon.log
if not exist "F:\cyclo-voice\docs" mkdir "F:\cyclo-voice\docs"
echo [%DATE% %TIME%] stt daemon starting >> "%LOG%"
F:\cyclo-voice\.venv-whisper\Scripts\python.exe -u F:\cyclo-voice\tools\voice_daemon.py --port 8765 >> "%LOG%" 2>&1
echo [%DATE% %TIME%] stt daemon exited %ERRORLEVEL% >> "%LOG%"
endlocal
