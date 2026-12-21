@echo off
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
if not exist build mkdir build
nvcc -O3 -std=c++17 -arch=sm_86 -use_fast_math -Xcompiler /arch:AVX2 -Isrc src/engine.cu -o build/yogo-engine.exe -lws2_32
