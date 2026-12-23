@echo off
setlocal
if "%YOGO_CUDA_ARCH%"=="" set YOGO_CUDA_ARCH=sm_86
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
if not exist build mkdir build
echo [YogoBuild] Compiling yogo-engine.exe (%YOGO_CUDA_ARCH%)...
nvcc -O3 -std=c++17 -arch=%YOGO_CUDA_ARCH% -use_fast_math -Xcompiler /arch:AVX2 -Isrc src/engine.cu -o build/yogo-engine.exe -lws2_32
if errorlevel 1 exit /b 1
echo [YogoBuild] Compiling pack_qwen35_pg24.exe (%YOGO_CUDA_ARCH%)...
nvcc -O3 -std=c++17 -arch=%YOGO_CUDA_ARCH% -use_fast_math -Isrc tools/pack_qwen35_pg24.cu -o build/pack_qwen35_pg24.exe
if errorlevel 1 exit /b 1
echo [YogoBuild] Compiling pack_pg24.exe (%YOGO_CUDA_ARCH%)...
nvcc -O3 -std=c++17 -arch=%YOGO_CUDA_ARCH% -use_fast_math -Isrc tools/pack_pg24.cu -o build/pack_pg24.exe
if errorlevel 1 exit /b 1
echo [YogoBuild] Build complete! Run: yogo doctor
