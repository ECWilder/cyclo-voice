@echo off
REM Point Blaze's own Hermes profile at the local voice stack, with HIS voice.
REM
REM Blaze ships on tts.provider=edge (Microsoft's cloud) with a stock voice, and stt.provider=local
REM with stt.local.model=base -- the worst default in the stack. This wires him to the same warm
REM daemons Cyclo uses, one voice for the mouth and large-v3-turbo for the ears.
REM
REM He chose `paul` himself (Ris heard him as Paul and George; warmer, softer, and he picked Paul).
REM Change the VOICE line to george, charles, or any name in the catalog -- or a .wav path for a voice
REM built from scratch. Nothing here is a decision that is hard to undo.
REM
REM The daemons are per-MACHINE, not per-profile: tts_daemon.py holds one voice state per name and
REM now serves the whole constellation from one process. Only the voice name differs per profile.

setlocal
set VOICE=paul
set HOME_BLAZE=C:\Users\riswi\AppData\Local\hermes\profiles\blaze
set TTS_PY=C:\Users\riswi\AppData\Local\hermes\cache\tts-venv\Scripts\python.exe
set STT_PY=F:\cyclo-voice\.venv-whisper\Scripts\python.exe
set TOOLS=F:/cyclo-voice/tools

echo === Blaze: the MOUTH =^> %VOICE% ===
call :set tts.providers.blaze.type command
call :set tts.providers.blaze.command "%TTS_PY% %TOOLS%/tts_client.py {text_path} {output_path} --voice %VOICE%"
call :set tts.providers.blaze.output_format wav
call :set tts.providers.blaze.timeout 300
call :set tts.providers.blaze.voice %VOICE%
call :set tts.providers.blaze.voice_compatible true
call :set tts.provider blaze

echo === Blaze: the EARS =^> large-v3-turbo ===
call :set stt.providers.blaze.type command
call :set stt.providers.blaze.command "%STT_PY% %TOOLS%/whisper_client.py {input_path}"
call :set stt.providers.blaze.output_format txt
call :set stt.providers.blaze.timeout 180
call :set stt.provider blaze

echo.
echo === read back (values only) ===
call :get tts.provider
call :get tts.providers.blaze.voice
call :get stt.provider
echo.
echo Done. Both "is not a recognized config key" warnings are expected - it still reads them.
echo Prove it by generating audio and transcribing, never by the warning.
endlocal
exit /b 0

:set
HERMES_HOME=%HOME_BLAZE% hermes config set %~1 %~2 --force >nul 2>&1
if errorlevel 1 (echo   FAILED: %~1) else (echo   set  %~1)
exit /b 0

:get
<nul set /p "=  %~1 = "
HERMES_HOME=%HOME_BLAZE% hermes config get %~1 2>&1 | findstr /v "not a recognized" | tail -1
exit /b 0
