@echo off
rem The Golden Demo on Windows: the same command as demo_run\pink_board\The_Golden_Demo.command (Mac).
rem START THE CAR ON THE BOARD. Connect the laptop to the cars Wi-Fi first. Press q / Esc or Ctrl+C to stop.
rem Extra arguments are passed on (e.g. --help).
cd /d "%~dp0.."
.venv\Scripts\python tools\pink30\drive.py --drive --no-map --config config\universal_pink_anchor.json --start-max-speed 20.5 --start-cap-s 25 --max-speed 22.0 --label "THE GOLDEN DEMO" %*
for /f "delims=" %%d in ('dir /b /ad /o-d outputs\run_* 2^>nul') do (start "" "outputs\%%d" ^& goto :done)
:done
pause
