@echo off
REM TTS daemon (the MOUTH): pocket-tts with the voice Ris chose, warm, on 127.0.0.1:8766.
REM Runs from the NVMe venv on purpose: reading torch off F: cost 41 s to import versus 9.7 s here.
setlocal
set LOG=F:\cyclo-voice\docs\tts_daemon.log
if not exist "F:\cyclo-voice\docs" mkdir "F:\cyclo-voice\docs"
set HF_HOME=C:\Users\riswi\AppData\Local\hermes\cache\pocket-hf
set HF_HUB_DISABLE_SYMLINKS_WARNING=1
echo [%DATE% %TIME%] tts daemon starting >> "%LOG%"
C:\Users\riswi\AppData\Local\hermes\cache\tts-venv\Scripts\python.exe -u F:\cyclo-voice\tools\tts_daemon.py --port 8766 >> "%LOG%" 2>&1
echo [%DATE% %TIME%] tts daemon exited %ERRORLEVEL% >> "%LOG%"
endlocal
