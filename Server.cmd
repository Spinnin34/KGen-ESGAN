@echo off
setlocal
"%~dp0kgen.exe" serve --fast --port 5000
if errorlevel 1 pause
