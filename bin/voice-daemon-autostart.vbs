' Launch Cyclo's warm STT daemon at logon, with no console window.
'
' Why this exists rather than a scheduled ONLOGON task: creating an ONLOGON task from a non-elevated
' shell returns "Access is denied", and running the .cmd directly from the Startup folder flashes a
' console window at every logon. WScript.Shell.Run with window-style 0 starts it hidden and costs
' nothing.
'
' This is a convenience, not the safety net - the CycloVoiceDaemonWatchdog scheduled task re-checks
' the port every 10 minutes and starts the daemon if it is not answering, so a missed logon start
' self-heals within ten minutes either way.

Set shell = CreateObject("WScript.Shell")
shell.Run """F:\cyclo-voice\bin\voice-daemon-start.cmd""", 0, False
