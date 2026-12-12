@echo off
setlocal
set "PATH=%~dp0libtorch\lib;%PATH%"
"%~dp0TrainDetail.exe" %*
exit /b %errorlevel%

