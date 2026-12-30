@echo off
rem Finds Strata, then lets start.py do the rest with the Python that Strata installed.
title Integrata
setlocal
set "HERE=%~dp0"
:find
set "STRATA="
for /f "usebackq tokens=1* delims==" %%A in ("%HERE%settings.txt") do for /f "tokens=1" %%K in ("%%A") do if /i "%%K"=="STRATA_FOLDER" for /f "tokens=*" %%V in ("%%B") do if /i not "%%V"=="auto" set "STRATA=%%V"
if not defined STRATA set "STRATA=%LOCALAPPDATA%\Strata"
set "PY="
for /d %%D in ("%STRATA%\components\control\*") do if exist "%%D\python\python.exe" set "PY=%%D\python\python.exe"
if defined PY goto run

echo.
echo  Strata isn't installed, or I couldn't find it in:
echo    %STRATA%
echo.
echo  Download it here:  https://github.com/Niko1221/Strata/releases/latest
echo  Or install it from here with Strata's own command:
echo    irm https://github.com/Niko1221/Strata/releases/latest/download/install.ps1 ^| iex
echo.
set "ANSWER="
set /p "ANSWER= Run that command now? (y/n) "
if /i not "%ANSWER%"=="y" goto end
powershell -NoProfile -ExecutionPolicy Bypass -Command "irm -TimeoutSec 120 https://github.com/Niko1221/Strata/releases/latest/download/install.ps1 | iex"
if errorlevel 1 (echo. & echo  That didn't work. Please use the download link above. & goto end)
goto find

:run
"%PY%" "%HERE%start.py" "%STRATA%"
if not errorlevel 1 exit /b 0
:end
echo.
pause
