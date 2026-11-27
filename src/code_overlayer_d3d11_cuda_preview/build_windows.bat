@echo off
setlocal EnableExtensions

rem Build the native CUDA <-> Direct3D 11 preview bridge (x64).
rem Run from an "x64 Native Tools Command Prompt for VS".
call "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat"

where cl >nul 2>nul
if errorlevel 1 (
    echo ERROR: MSVC compiler "cl.exe" was not found.
    echo Open "x64 Native Tools Command Prompt for Visual Studio" and run this file again.
    exit /b 1
)

if defined VSCMD_ARG_TGT_ARCH if /I not "%VSCMD_ARG_TGT_ARCH%"=="x64" (
    echo ERROR: This build must target x64. Current target: %VSCMD_ARG_TGT_ARCH%
    echo Open the x64 Native Tools Command Prompt for Visual Studio.
    exit /b 1
)

set "SRC=%~dp0co_d3d11_cuda_preview.c"
set "OUT=%~dp0co_d3d11_cuda_preview.dll"

if not exist "%SRC%" (
    echo ERROR: Source file not found: "%SRC%"
    exit /b 1
)

pushd "%~dp0"
echo Building native bridge...
cl.exe /nologo /LD /O2 /W3 /D_CRT_SECURE_NO_WARNINGS "%SRC%" /link /OUT:"%OUT%" d3d11.lib dxgi.lib dxguid.lib d3dcompiler.lib user32.lib
set "RC=%ERRORLEVEL%"
popd

if not "%RC%"=="0" (
    echo.
    echo BUILD FAILED. Check the compiler and linker messages above.
    exit /b %RC%
)

echo.
echo BUILD SUCCEEDED:
echo "%OUT%"

if not exist "..\..\lib" mkdir "..\..\lib"
copy /Y "co_d3d11_cuda_preview.dll" "W:\PROJECTS\code_overlayer\src\lib\" >nul
if errorlevel 1 (
    echo ERROR: Failed to copy co_d3d11_cuda_preview.dll to ..\..\lib\
    exit /b 1
)
echo Copied co_d3d11_cuda_preview.dll to ..\..\lib\

echo Copy this folder under the project root as:
echo   code_overlayer_d3d11_cuda_preview
exit /b 0