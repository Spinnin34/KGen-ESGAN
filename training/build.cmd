@echo off
setlocal
cd /d "%~dp0"
set "LIBTORCH=%CD%\libtorch"
set "PATH=%LIBTORCH%\lib;%PATH%"
if not exist "%LIBTORCH%\lib\torch_cpu.dll" (
 echo No se encuentra LibTorch. Consulta TRAINING.md.
 exit /b 1
)
cargo build --release --locked || exit /b 1
cargo test --release --locked || exit /b 1
copy /y target\release\train.exe TrainDetail.exe >nul

