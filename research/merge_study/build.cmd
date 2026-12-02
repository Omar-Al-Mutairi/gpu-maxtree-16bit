@echo off
rem Build research\merge_study\merge_sim.exe with MSVC 2022 Build Tools (no CUDA needed).
setlocal
set "VCVARS=C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
set "PATH=C:\Program Files (x86)\Microsoft Visual Studio\Installer;%PATH%"
call "%VCVARS%" >nul || exit /b 1
set "HERE=%~dp0"
cl /nologo /O2 /EHsc /std:c++17 /W3 "%HERE%merge_sim.cpp" /Fe:"%HERE%merge_sim.exe" /Fo:"%HERE%merge_sim.obj" || exit /b 1
del "%HERE%merge_sim.obj"
echo built %HERE%merge_sim.exe
