@echo off
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
if not exist build mkdir build
nvcc -O3 -std=c++17 -arch=sm_86 -use_fast_math -Isrc tools/yogo_quant.cu -o build/yogo-quant.exe
nvcc -O3 -std=c++17 -arch=sm_86 -allow-unsupported-compiler -Isrc tools/pack_htrq_e12.cu -o build/pack_htrq_e12.exe
