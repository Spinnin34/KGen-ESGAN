@echo off
setlocal
if "%~1"=="" (
 echo Arrastra una imagen, una carpeta o un video sobre este archivo.
 pause
 exit /b 1
)
if exist "%~1\*" (
 "%~dp0kgen.exe" --config "%~dp0profiles\anime.json" -i "%~f1" -o "%~f1_AnimeRefined"
) else (
 set "format=png"
 for %%E in (.mp4 .mov .avi .mkv .webm) do if /i "%~x1"=="%%E" set "format=mp4"
 goto process
)
pause
exit /b
:process
"%~dp0kgen.exe" --config "%~dp0profiles\anime.json" -i "%~f1" -o "%~dpn1_AnimeRefined.%format%"
pause
exit /b


