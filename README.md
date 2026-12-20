# YogoEngine + YogoLattice

**Run huge 95B+ open-weight AI models at real-time speed on a normal consumer desktop. Completely private, offline, and 12.6× faster than standard CPU offloading.**

- **Technical Paper (PDF):** [paper/YogoLattice_YogoEngine_Paper.pdf](paper/YogoLattice_YogoEngine_Paper.pdf)
- **Open `.yogo` Format Spec:** [docs/FORMAT_SPEC.md](docs/FORMAT_SPEC.md)
- **Research Page:** [https://yogolabs.io/#research](https://yogolabs.io/#research)
- **License:** MIT

---

## Overview

Today, running frontier open-weight AI models (like 95B+ parameter Mixture-of-Experts models) locally forces an ugly trade-off:
- **Standard 4-bit models (`Q4_K` / `MXFP4`):** Smart, but **~50 GB+**. That is way too big for consumer GPUs, so they spill into system RAM and crawl at an unusable **`~3 tokens/sec`**.
- **Standard 2-bit models (`Q2_K` / `IQ2`):** Small enough to fit, but rounding weights one number at a time causes **"2-bit brain damage"** (hallucinations, broken code, garbled tool calls).
- **Offloading engines (e.g., `llama.cpp` / Strata):** Move experts between RAM and GPU, which helps, but they still have to haul fat 4-bit weights over slow PCIe lanes.

**Yogo Labs solves this with two complementary pieces:**
1. **`YogoLattice` (the `.yogo` compression format):** Pure post-training weight compression (no retraining or fine-tuning) that shrinks Mixture-of-Experts weights **~2.1× smaller than 4-bit (`2.06 bits/weight`)** by keeping sensitive dense layers at high precision (`Q8_0`) and packing MoE experts **8 weights at a time** into the mathematically optimal 8-dimensional $E_8$ lattice. The model fits in consumer memory **without losing its reasoning, coding, or tool-calling ability**.
2. **`YogoEngine` (the standalone CUDA runtime):** A lightweight, pure-CUDA C++ engine written from scratch with no third-party inference dependencies, built specifically to decode `.yogo` models directly inside GPU registers at full hardware speed. On a modest dual-GPU desktop (`RTX 3080 Ti 12 GB + RTX 3060 12 GB`), it delivers **`39.1 tok/s` generation**, **`90.6 tok/s` prompt reading**, a **`128K` context window**, and a drop-in OpenAI-compatible API with tool calling and a built-in Web Chat UI.

![YogoLattice and YogoEngine Throughput Benchmarks](paper/fig1_yogolattice_speed.png)

---

## Our 3 Core Contributions

### 1. 2-Bit Geometry Compression (`YogoLattice E8-16bit`): *56.5% Smaller*
Instead of compressing weights one-by-one (which wrecks model quality below ~2.5 bits), **YogoLattice** builds on Hadamard-rotated $E_8$ lattice theory (*QuIP#*, ICML 2024) to pack **8 weights together into 16 bits (`2.063 bits/weight`)** with zero calibration data:
- Shrinks `NemoChonk-Nano-95B`'s expert weights from **`49.72 GiB` → `21.66 GiB`** in ~6 minutes.
- Keeps **all 512/512 experts active** while actually beating 2.5-bit scalar perplexity (`8.78` WikiText-2 / `3.31` Code PPL).
- Streams the small leftover weights directly from system RAM to GPU over PCIe 4.0 x16 at **`23.0 GB/s`** (`92%` of physical hardware speed).

### 2. Custom Pure-CUDA Dual-GPU Engine (`YogoEngine`): *12.6× Faster*
Generic inference frameworks lose nearly 2× speed to CPU launch overhead, per-layer GPU-to-GPU round-trips, and redundant transforms. **YogoEngine** is written from scratch in pure CUDA C++17:
- **Zero-split 3-Graph Dual-GPU execution:** Runs `GPU0 → GPU1 (100% VRAM, 0 slow PCIe 3.0) → GPU0` with only two `36 KB` transfers per token.
- **Concurrent execution:** Overlaps expert streaming and attention math simultaneously across dual CUDA streams, with `10×` fewer inverse Walsh-Hadamard transforms.
- **128K context + instant follow-ups:** Stores native `128×64` linear-attention states (`31.5 MB` total across 32 layers) and caches system/tool prompt prefixes in `~2 ms`, cutting follow-up TTFT from `6.31s` → **`0.48s`**.

### 3. Smart Expert Batching & Memory Checkpoints (`YogoBatch-E8` + `YogoSpec-Ring`): *3.3× Faster Reading*
- **Unique-expert grouping:** When reading long prompts or verifying multiple tokens at once, tokens routed to the same expert share a **single weight fetch and decode**, tripling prompt prefill to **`90.6 tok/s`** and scaling batched verification to **`79.5 tok/s`** (`B=16`).
- **0.04 ms zero-recompute rollback:** Snapshots all 32 linear-attention layers into an inline 8-slot VRAM state ring during batched verification, enabling exact speculative rollback verified **`320/320` (100.0%) bit-exact** against single-token decoding.

![YogoLattice Memory Compression and Quality Preservation](paper/fig2_yogolattice_quality_memory.png)

---

## Verified Benchmarks (`NemoChonk-Nano-95B-A7B`, 512/512 Experts)

Measured on `RTX 3080 Ti (12 GB) + RTX 3060 (12 GB) + Ryzen 7 5800X + 64 GB DDR4-3200` (Windows 11, CUDA 12.5):

| System / Breakthrough | MoE Format | Throughput (95B) | Speedup vs CPU | Quality (Wiki / Code PPL) |
| :--- | :--- | :---: | :---: | :--- |
| Stock `llama.cpp` CPU MoE offload | MXFP4 (`49.7 GiB`) | `3.11 tok/s` | `1.00×` | `7.07 / 2.82` (baseline) |
| Stock `llama.cpp` Dual-GPU split | MXFP4 (`49.7 GiB`) | `9.80 tok/s` | `3.15×` | `7.07 / 2.82` (baseline) |
| `YogoHBP v5` (`llama_yogo`) | `2.50 bpw` (`26.3 GiB`) | `17.78 tok/s` | `5.72×` | `8.80 / 3.36` |
| `YogoLattice E8` + PCIe 4.0 (`llama_yogo`) | `2.06 bpw` (`21.7 GiB`) | `23.36 tok/s` | `7.51×` | **`8.78 / 3.31`** |
| **YogoEngine (Pure CUDA + 3 Graphs)** | **`2.06 bpw` (`21.7 GiB`)** | **`39.06 tok/s`** | **`12.56×`** | **Lossless E8 · 128K ctx** |
| **YogoBatch-E8 + YogoSpec-Ring (`B=16`)** | **Grouped E8 + SSM Ring** | **`79.5–90.6 tok/s`** | **`25–29×`** | **`8/8` & `320/320` bit-exact** |

---

## Quick Start (Windows + CUDA 12.x, `sm_86`)

```powershell
# 1. Build standalone yogo-engine.exe and pure-CUDA yogo-quant.exe (Visual Studio 2022 + CUDA Toolkit)
.\build.bat
.\build_quant.bat

# 2. Quantize any MoE GGUF into a single-file .yogo pack on GPU (verified alpha=2.25, -8.9% MSE vs 2.85)
.\build\yogo-quant.exe --gguf <model-shard1.gguf> --out <model-YogoLattice-2.06bpw.yogo> --alpha 2.25

# 3. Launch OpenAI-compatible API + built-in Markdown Web Chat UI (accepts a single `.yogo` file or legacy E8 dir)
.\build\yogo-engine.exe <model-shard1.gguf> <model-YogoLattice-2.06bpw.yogo> --serve 8080 --ctx 131072

# Optional: inspect or bit-exact SWAR verify any .yogo file
python tools/yogo_quant.py inspect <model-YogoLattice-2.06bpw.yogo>
python tools/yogo_quant.py verify --yogo <model-YogoLattice-2.06bpw.yogo>

# Optional: enable LAN access + API key auth
.\build\yogo-engine.exe <NemoChonk-Nano-95B-shard1.gguf> <e8_dir> --serve 8080 --ctx 131072 --host-all --api-key YOUR_KEY

# Optional: connect with the ultra-lightweight terminal harness
.\yogo.bat
```

### Verification & Benchmark Flags

```powershell
# 128-token single-stream decode benchmark
.\build\yogo-engine.exe <shard1.gguf> <e8_dir> --bench 128

# B=1..16 YogoBatch-E8 scaling & 8/8 exactness check
.\build\yogo-engine.exe <shard1.gguf> <e8_dir> --bench-batch

# 320-token YogoSpec-Ring zero-recompute SSM rollback exactness check
.\build\yogo-engine.exe <shard1.gguf> <e8_dir> --bench-spec --bench 320
```

---

## Repository Structure

| File | Description |
| :--- | :--- |
| `src/engine.cu` | Standalone dual-GPU runtime, auto-dispatch (`mistral5`, `qwen3moe`, `olmoe`), 3-graph CUDA Graphs, 128K KV/SSM & CLI |
| `src/moe_transformer.cuh` | Standard Transformer MoE engine (`qwen3moe`, `olmoe`, Mixtral-style) with GQA, QK-Norm, NeoX RoPE, SwiGLU E8-16bit & PCIe fallback |
| `src/yogo_tier_cache.cuh` | Universal tiered MoE cache header: Asymmetric GPU vault, adaptive prior cache, `Host-Shadow Ring` & cold-only `CORG` |
| `src/kernels_e8_moe.cuh` | `YogoLattice E8-16bit` 4 KB `__shared__` bit-63 parity SWAR `__dp4a` GEMV, Softmax/Sigmoid routers & fused SwiGLU/FWHT kernels |
| `src/kernels_batch.cuh` | `YogoBatch-E8` unique-expert-grouped batched GEMM + `YogoSpec-Ring` inline 8-slot VRAM GDP-SSM ring |
| `src/kernels_dense.cuh` | Coalesced `Q8_0`/`Q4_0` SoA GEMVs, native `128×64` GDP-SSM, NoPE MQA attention, and GPU Top-32 sampler |
| `src/gguf.hpp` | Direct multi-shard GGUF v3 + memory-mapped `.yogo` (`YOGOLAT1`) & legacy E8 loader |
| `src/tokenizer.hpp` | Exact GPT-2 / Tekken Byte-Level BPE tokenizer (532K merges) & Mistral v15 reasoning/tool chat formatter |
| `src/server.hpp` | Zero-dependency Winsock2 OpenAI streaming API (`/v1/chat/completions`, `tools`/`tool_calls`) + Markdown Web UI |
| `tools/yogo_quant.cu` | Standalone pure-CUDA `YogoLattice E8-16bit` (`2.06 bpw`, `alpha=2.25`) quantizer (`6.44B` params in `31s` on RTX 3080 Ti) |
| `tools/yogo_quant.py` | Python `.yogo` packer, inspector, reference quantizer, and bit-exact SWAR verifier |
| `docs/FORMAT_SPEC.md` | Open MIT binary specification for the `.yogo` (`YOGOLAT1`) container & E8-16bit bit layout |
| `docs/HF_MODEL_CARD_TEMPLATE.md` | Plain-English HuggingFace model card template for `YogoLattice` model releases |
| `yogo_cli.py` | Lightweight streaming terminal & local agent harness |
| `paper/` | Technical report PDF & 300-DPI benchmark figures |
