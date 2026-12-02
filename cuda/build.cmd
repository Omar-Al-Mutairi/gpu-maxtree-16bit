@echo off
rem Build the benchmark on Windows: CUDA 13.1 (redist archives, no admin needed) + MSVC 2022 Build Tools.
rem   cuda\build.cmd            -> cuda\build\maxtree_bench.exe        (release, device asserts off)
rem   cuda\build.cmd assert     -> cuda\build\maxtree_bench_assert.exe (device asserts on, for correctness runs)
rem   cuda\build.cmd paired     -> cuda\build\maxtree_bench_paired.exe (experiment: paired loads in the chain walk)
rem   cuda\build.cmd paired_assert -> both
rem   cuda\build.cmd cas          -> cuda\build\maxtree_bench_cas.exe    (packed records linked with CAS, A/B for A2)
setlocal
if "%CUDA_PATH%"=="" set "CUDA_PATH=%USERPROFILE%\tools\cuda-13.1.2"
set "VCVARS=C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
if not exist "%CUDA_PATH%\bin\nvcc.exe" (echo nvcc not found under %CUDA_PATH% & exit /b 1)
set "PATH=C:\Program Files (x86)\Microsoft Visual Studio\Installer;%PATH%"
call "%VCVARS%" >nul || exit /b 1
set "PATH=%CUDA_PATH%\bin;%PATH%"

set "HERE=%~dp0"
set "OUT=%HERE%build"
if not exist "%OUT%" mkdir "%OUT%"

set "NAME=maxtree_bench"
set "NDEBUG=-DNDEBUG"
set "EXTRA="
if /i "%1"=="assert" (set "NAME=maxtree_bench_assert" & set "NDEBUG=")
if /i "%1"=="paired" (set "NAME=maxtree_bench_paired" & set "EXTRA=-DMAXTREE_PAIRED_LOADS=1")
if /i "%1"=="cas" (set "NAME=maxtree_bench_cas" & set "EXTRA=-DPK_USE_CAS=1")
if /i "%1"=="stats" (set "NAME=maxtree_bench_stats" & set "EXTRA=-DPK_JUMP_STATS=1")
if /i "%1"=="paired_assert" (set "NAME=maxtree_bench_paired_assert" & set "NDEBUG=" & set "EXTRA=-DMAXTREE_PAIRED_LOADS=1")

rem c2f\maxtree_c2f.cu includes third_party\blin\all.cu: one translation unit for their kernels and ours.
rem __BYTE_ORDER__ macros: GCC defines them, MSVC does not (see third_party/blin/README.md).
nvcc -std=c++20 -O3 -lineinfo %NDEBUG% %EXTRA% ^
  -gencode arch=compute_120,code=sm_120 -gencode arch=compute_120,code=compute_120 ^
  --expt-relaxed-constexpr -Xptxas -warn-spills ^
  -D__BYTE_ORDER__=1234 -D__ORDER_LITTLE_ENDIAN__=1234 -D__ORDER_BIG_ENDIAN__=4321 ^
  -Xcompiler "/EHsc /utf-8 /Zc:__cplusplus /Zc:preprocessor /W1" ^
  -I "%HERE%shim" ^
  "%HERE%c2f\maxtree_c2f.cu" "%HERE%bench\maxtree_bench.cu" ^
  -o "%OUT%\%NAME%.exe" || exit /b 1
echo built %OUT%\%NAME%.exe
