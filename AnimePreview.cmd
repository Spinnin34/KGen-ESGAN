@echo off
setlocal
set /p best=<"%~dp0training\runs\anime\best.txt"
set "model=%~dp0training\runs\anime\%best%\AnimePreview_x4.onnx"
if not exist "%model%" exit /b 1
if "%~1"=="" (
 echo Arrastra una imagen, una carpeta o un video sobre este archivo.
 pause
 exit /b 1
)
if exist "%~1\*" (
 "%~dp0kgen.exe" --fast -n "%model%" --margin 6 -i "%~f1" -o "%~f1_Preview"
) else (
 set "format=png"
 for %%E in (.mp4 .mov .avi .mkv .webm) do if /i "%~x1"=="%%E" set "format=mp4"
 goto process
)
pause
exit /b
:process
"%~dp0kgen.exe" --fast -n "%model%" --margin 6 -i "%~f1" -o "%~dpn1_Preview.%format%"
pause
exit /b



