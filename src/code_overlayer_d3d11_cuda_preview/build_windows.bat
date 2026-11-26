@echo off
setlocal
where cmake >nul 2>nul
if errorlevel 1 (
  echo ERROR: CMake was not found. Install CMake or add it to PATH.
  exit /b 1
)
cmake -S "%~dp0." -B "%~dp0build" -A x64
if errorlevel 1 exit /b 1
cmake --build "%~dp0build" --config Release
if errorlevel 1 exit /b 1
if not exist "%~dp0co_d3d11_cuda_preview.dll" (
  echo ERROR: DLL was not produced.
  exit /b 1
)
echo.
echo Built: %~dp0co_d3d11_cuda_preview.dll
echo Copy this DLL beside code_overlayer_cuda_d3d11_preview.py
endlocal
