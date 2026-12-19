---
license: apache-2.0
tags:
  - yogolattice
  - yogoengine
  - moe
  - quantization
  - e8-lattice
  - 2-bit
  - local-llm
---

# NemoChonk-Nano-95B-A7B (YogoLattice E8-16bit, `2.06 bpw`)

**Run a 95-billion-parameter reasoning and tool-calling MoE model at `39 tok/s` on a consumer 24 GB dual-GPU desktop: 12.6× faster than standard CPU offload, with zero "2-bit brain damage."**

- **Engine & Source Code:** [YogoLabsAI/YogoEngine](https://github.com/YogoLabsAI/YogoEngine) (MIT License)
- **Technical Paper:** [YogoLattice & YogoEngine PDF](https://github.com/YogoLabsAI/YogoEngine/blob/main/paper/YogoLattice_YogoEngine_Paper.pdf)
- **Research Overview:** [https://yogolabs.io/#research](https://yogolabs.io/#research)

---

## What Makes a YogoLattice Model Different?

Standard 4-bit MoE models (`Q4_K`, `MXFP4`) are smart, but a 95B model is still **~50 GiB**. That is too big for consumer GPUs, forcing CPU/RAM offloading at an unusable `~3 tok/s`. Standard 2-bit quants (`Q2_K`, `IQ2`) shrink the file, but rounding weights one at a time wrecks reasoning, code, and tool calling.

**YogoLattice (`E8-16bit`)** compresses MoE expert weights **~2.1× smaller than 4-bit** (`49.72 GiB → 21.66 GiB`) while preserving near-4-bit intelligence:
1. **High-precision brainstem:** Attention, linear-attention (GDP-SSM), routers, embeddings, and the LM head stay at `Q8_0`.
2. **8D Geometry Compression:** MoE experts are Hadamard-rotated and packed **8 weights at a time** into the 8-dimensional $E_8$ lattice (`2.0625 bits/weight`), with no calibration dataset or fine-tuning required.
3. **Zero-overhead GPU decode:** Dequantized on the fly inside GPU registers via branchless SWAR `__dp4a` kernels.

---

## Verified Benchmarks (`RTX 3080 Ti 12 GB + RTX 3060 12 GB + 64 GB DDR4`)

| Configuration | Expert Size | Decode Speed | Speedup vs CPU | WikiText-2 / Code PPL |
| :--- | :---: | :---: | :---: | :---: |
| Stock `llama.cpp` CPU MoE offload (`MXFP4`) | `49.72 GiB` | `3.11 tok/s` | `1.00×` | `7.07 / 2.82` (baseline) |
| Stock `llama.cpp` Dual-GPU split (`MXFP4`) | `49.72 GiB` | `9.80 tok/s` | `3.15×` | `7.07 / 2.82` (baseline) |
| **YogoEngine + YogoLattice (`2.06 bpw`)** | **`21.66 GiB`** | **`39.06 tok/s`** | **`12.56×`** | **`8.78 / 3.31`** (beats 2.5b scalar) |
| **YogoBatch-E8 Prefill / Verify (`B=16`)** | **`21.66 GiB`** | **`79.5–90.6 tok/s`** | **`25–29×`** | **`8/8` & `320/320` bit-exact** |

---

## Quick Start

1. Download `NemoChonk-Nano-95B-YogoLattice-2.06bpw.yogo` (`21.66 GiB`) and the base GGUF dense weights.
2. Build or download [`yogo-engine.exe`](https://github.com/YogoLabsAI/YogoEngine).
3. Launch the OpenAI-compatible API server (`128K` context, native reasoning + tool calling + Markdown Web UI):

```powershell
.\build\yogo-engine.exe NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE-00001-of-00002.gguf NemoChonk-Nano-95B-YogoLattice-2.06bpw.yogo --serve 8080 --ctx 131072
```

*Note: YogoLattice is pure post-training weight compression. It does not retrain or alter the base model's knowledge or license.*
