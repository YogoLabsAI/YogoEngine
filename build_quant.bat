@echo off
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
if not exist build mkdir build
nvcc -O3 -std=c++17 -arch=sm_86 -use_fast_math -Isrc tools/yogo_quant.cu -o build/yogo-quant.exe
