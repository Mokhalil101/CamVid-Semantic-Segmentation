@echo off
cd /d "%~dp0"
set CSC=%WINDIR%\Microsoft.NET\Framework64\v4.0.30319\csc.exe
if not exist "%CSC%" (echo [ERROR] .NET Framework compiler not found. & pause & exit /b 1)
"%CSC%" /nologo /target:exe /out:CAMVISION.exe scripts\launcher.cs
if errorlevel 1 (echo [ERROR] Build failed. & pause & exit /b 1)
echo.
echo Done: CAMVISION.exe created. Double-click it to start the app.
echo Keep it in this folder, next to start.bat. Right-click ^> Send to ^> Desktop ^(shortcut^) if you want it on the desktop.
pause
