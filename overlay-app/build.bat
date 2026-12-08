@echo off
rem Builds dist\CampusCaptionOverlay-Setup.exe (one-click installer). Needs Node.js: https://nodejs.org
cd /d "%~dp0"
call npm install || exit /b 1
call npm test || exit /b 1
call npm run build || exit /b 1
echo.
echo Done: %~dp0dist\CampusCaptionOverlay-Setup.exe
