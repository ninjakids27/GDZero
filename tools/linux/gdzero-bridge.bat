@echo off
rem GDZero bridge, Wine side (Linux only). The mod's "Python executable" setting points here
rem (tools/linux/install-bridge.sh does that), so the pause menu's Practice / Normal / Watch
rem buttons run this inside Wine instead of Python. It hands the trainer's arguments to the Linux
rem service (python -m gdzero bridge, systemd user unit gdzero-bridge), which starts the real
rem trainer, and waits until that trainer exits. While this window lives it writes a heartbeat;
rem when the mod stops it (Stop, or GD closing), the service stops the trainer too.
setlocal
set "Q=%~dp0..\..\trainer\runs\.bridge"
if not exist "%Q%" mkdir "%Q%"
set "ID=%RANDOM%%RANDOM%%RANDOM%"
echo.> "%Q%\%ID%.beat"
echo %*> "%Q%\%ID%.tmp"
ren "%Q%\%ID%.tmp" "%ID%.req"
echo GDZero: asking the Linux bridge to start the trainer (request %ID%)...
set /a WAITED=0

:wait
if exist "%Q%\%ID%.done" goto done
if exist "%Q%\%ID%.ack" goto beat
set /a WAITED+=1
if %WAITED% GEQ 15 goto noservice
:beat
echo.> "%Q%\%ID%.beat"
timeout /t 1 /nobreak > nul 2>&1 || ping -n 2 127.0.0.1 > nul 2>&1
goto wait

:noservice
del "%Q%\%ID%.req" > nul 2>&1
echo.
echo The GDZero bridge service isn't running, so the trainer can't start.
echo In a Linux terminal:  systemctl --user start gdzero-bridge
echo (first time: tools/linux/install-bridge.sh)
exit /b 1

:done
type "%Q%\%ID%.done"
set "CODE=1"
if exist "%Q%\%ID%.code" set /p CODE=<"%Q%\%ID%.code"
exit /b %CODE%
