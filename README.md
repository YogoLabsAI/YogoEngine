# YogoEngine + YogoLattice E8-16bit

**Standalone pure-CUDA dual-GPU inference engine** (zero `llama.cpp` / `ggml` runtime dependency) engineered for running **95B 512-expert MoE models** (`NemoChonk-Nano-95B-A7B`, Mistral 5) at **39.06 tok/s lossless decode** and **90.6 tok/s batched prefill** with **128K context** on modest consumer hardware (`RTX 3080 Ti 12 GB + RTX 3060 12 GB + 64 GB DDR4`).

- **Technical Paper (PDF):** [paper/YogoLattice_YogoEngine_Paper.pdf](paper/YogoLattice_YogoEngine_Paper.pdf)
- **Website:** [https://yogolabs.io](https://yogolabs.io)
- **License:** MIT

![YogoLattice and YogoEngine Benchmarks](paper/fig1_yogolattice_speed.png)

## Verified Benchmarks (`NemoChonk-Nano-95B-A7B`, 512/512 Experts Alive)

Measured on a consumer desktop (`RTX 3080 Ti 12 GB + RTX 3060 12 GB + Ryzen 7 5800X + 64 GB DDR4-3200`, Windows 11, CUDA 12.5):

| Engine / Configuration | MoE Precision | Dense Precision | MoE Size | Decode `tok/s` | Speedup vs CPU | Quality (Wiki / Code PPL) |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| Stock `llama.cpp` CPU MoE | MXFP4 (`4.25 bpw`) | `Q8_0` | 49.72 GiB | `3.11 tok/s` | `1.00×` | `7.07 / 2.82` (ref) |
| Stock `llama.cpp` Dual-GPU | MXFP4 (`4.25 bpw`) | `Q8_0` | 49.72 GiB | `9.80 tok/s` | `3.15×` | `7.07 / 2.82` (ref) |
| `llama_yogo` + YogoHBP v5 | Scalar `2.50 bpw` | `Q8_0` | 26.25 GiB | `17.78 tok/s` | `5.72×` | `8.80 / 3.36` |
| `llama_yogo` + YogoLattice E8 | **E8-16bit (`2.063 bpw`)** | `Q8_0` | **21.66 GiB** | `23.36 tok/s` | `7.51×` | **`8.78 / 3.31`** |
| **YogoEngine v2.1 (Pure CUDA)** | **E8-16bit (`2.063 bpw`)** | **`Q8_0`** | **21.66 GiB** | **`39.06 tok/s`** | **`12.56×`** | **100% lossless E8** |
| **YogoEngine v3.4 (Hybrid MLPs)** | **E8-16bit (`2.063 bpw`)** | `Q8_0` Attn/GDP/LM + `Q4_0` MLPs | **21.66 GiB** | **`36.63 tok/s`** | **`11.78×`** | **Crisp CoT & C code** |
| **YogoBatch-E8 (`B=16`)** | **Unique-Expert-Grouped E8** | `Q8_0 + Q4_0` | **21.66 GiB** | **`79.5–90.6 tok/s`** | **`25–29×`** | **`8/8` & `320/320` exact** |

![Quality Pareto and Falsification](paper/fig2_yogolattice_pareto_spec.png)

## Key Architectural Innovations

1. **YogoLattice E8-16bit (`2.063 bpw`):** Building on Hadamard-rotated $E_8$ lattice quantization (*QuIP#*, Tseng et al. ICML 2024), packs 8 FWHT-rotated weights into 16 bits decoded branchlessly via a `4 KB` `__shared__`-memory LUT with bit-63 precomputed parity (`src/kernels_e8_moe.cuh`). Shrinks 95B MoE storage `-56.5%` (49.72 → 21.66 GiB) with zero calibration data.
2. **Zero-Split PCIe 4.0 GPU-Direct Streaming:** Spilled experts stream from pinned host RAM directly into `GPU0` (PCIe 4.0 x16) at **`23.0 GB/s`** (`92%` of physical PCIe peak), eliminating CPU DDR4 compute.
3. **Standalone Pure-CUDA Runtime (`src/engine.cu`):**
   - **3 Single-GPU WDDM CUDA Graphs** (`GPU0[0..14] → GPU1[15..29] (100% VRAM, 0 PCIe 3.0) → GPU0[30..39+LM]`).
   - **Dual-Stream Shortcut MoE Overlap** running routed E8 MoE concurrently with native `128×64` Gated DeltaProduct (GDP-SSM) linear attention.
   - **Linearity-Exploited Super-Kernels:** `10×` fewer inverse FWHTs across top-10 experts + fused `iFWHT → ReLU² → FWHT_quant`.
   - **128K Context (`131,072` tokens)** + `31.5 MB` GDP-SSM Prefix State Caching (`TTFT 6.31s → 0.48s`).
4. **YogoBatch-E8 & YogoSpec-Ring (`src/kernels_batch.cuh`):** Unique-expert-grouped batched E8 GEMM (`79.5 tok/s` verify, `90.6 tok/s` prefill at `B=16`) + an inline 8-slot VRAM GDP-SSM state ring for **40-µs zero-recompute speculative rollback**, verified **320/320 (100.0%) bit-exact**.
5. **OpenAI-Compatible Server & Lightweight CLI (`src/server.hpp`, `yogo_cli.py`):** Full streaming SSE, Mistral v15 `tools`/`tool_calls`, API key auth, GFM Markdown Web Chat UI, and a zero-dependency terminal harness.

## Build & Run (Windows + CUDA 12.x, `sm_86`)

```powershell
# Build yogo-engine.exe (requires Visual Studio 2022 + CUDA Toolkit)
.\build.bat

# Benchmark 128-token decode
.\build\yogo-engine.exe <NemoChonk-Nano-95B-shard1.gguf> <e8_dir> --bench 128

# Benchmark B=1..16 YogoBatch-E8 scaling & exactness
.\build\yogo-engine.exe <NemoChonk-Nano-95B-shard1.gguf> <e8_dir> --bench-batch

# Benchmark YogoSpec-Ring 320/320 bit-exact SSM rollback
.\build\yogo-engine.exe <NemoChonk-Nano-95B-shard1.gguf> <e8_dir> --bench-spec --bench 320

# Serve OpenAI API + Web Chat UI (128K context, tools, streaming)
.\build\yogo-engine.exe <NemoChonk-Nano-95B-shard1.gguf> <e8_dir> --serve 8080 --ctx 131072
```
