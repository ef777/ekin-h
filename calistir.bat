@echo off
rem Windows + Intel Arc icin: MSVC ortami + ortam degiskenleri + venv python. CPU/CUDA icin gerekmez, dogrudan python kullanin.
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul 2>nul
set CXX=cl
set CC=cl
set OverrideDefaultFP64Settings=1
set IGC_EnableDPEmulation=1
set EKIN_TORCH_GDN=1
cd /d "%~dp0"
"%~dp0.venv\Scripts\python.exe" %*
