# YogoEngine

Standalone pure-CUDA + AVX2 inference engine for running **95B to 320B+ sparse Mixture-of-Experts (MoE)** models locally on consumer desktops with **zero steady-state NVMe SSD streaming**.

On a dual-GPU consumer PC (`RTX 3080 Ti 12 GiB + RTX 3060 12 GiB + Ryzen 7 5800X + 64 GiB DDR4`), YogoEngine fits all 12,096 experts of 320B `GLM-5.3-Flash` into **65.87 GiB** of VRAM + RAM (`0.00 GiB` NVMe during decode) and runs at **10.9 to 15.2 tok/s** zero-drop (`rdte=0.00`) and **18.0 to 19.4 tok/s** balanced (`rdte=0.08`, `14.55 tok/s` interactive 16-task mean), **2.20x to 2.48x faster than static caching with lower perplexity on both Code and WikiText-2**.

[Quick Start](#quick-start) | [How It Works](#how-it-works) | [Hardware Requirements](#hardware-requirements) | [320B Benchmarks](#320b-benchmarks-glm-53-flash) | [Cross-Architecture & Quality](#cross-architecture-and-quantization-ablations) | [95B Benchmarks](#95b-benchmarks-nemochonk-nano-95b) | [Reproducibility](#reproducibility) | [FAQ](#faq-and-troubleshooting) | [Paper (PDF)](paper/YogoSieve_HTRQ_320B_Paper.pdf)

![Predictive Prompt Sieve Visual Concept](paper/prompt_sieve_hero.jpg)
*Conceptual illustration: during prompt prefill, the Predictive Prompt Sieve uses the model's own router activations to promote frequently requested experts into GPU VRAM over PCIe, while remaining experts stay compressed in system RAM for parallel CPU AVX2 execution.*

---

## Quick Start

Requires Windows 10/11, Visual Studio 2022 Build Tools, CUDA Toolkit 12.x (`sm_86`), and Python 3 (for the auto-detect launcher and benchmark suite). GGUF packing via `yogo-quant.exe` / `pack_htrq_e12.exe` uses `ggml-base.dll` from `llama.cpp`.

**1. Build engine and GPU packers:**
```powershell
.\build.bat
.\build_quant.bat
```

**2. Pack 320B `GLM-5.3-Flash` into two-tier E8 lattice format (`2.0625 bpw` hot + `1.53125 bpw` cold):**
```powershell
# Hot E8-16b experts (.yogo)
.\build\yogo-quant.exe --gguf GLM-5.3-Flash-UD-IQ3_XXS-00001-of-00004.gguf `
  --out GLM-5.3-Flash-YogoLattice-2.06bpw.yogo

# Cold E8-12b v2 experts (.e12, packed directly from GGUF with clamped unbiased scaling)
.\build\pack_htrq_e12.exe --from-gguf-trunk `
  GLM-5.3-Flash-UD-IQ3_XXS-00001-of-00004.gguf GLM-5.3-Flash-E8-12b-direct.e12
```

**3. Launch Web Chat UI + OpenAI API (`http://127.0.0.1:8080/`) with auto-detected VRAM/RAM budgets:**
```powershell
python yogo_launch.py `
  --gguf GLM-5.3-Flash-UD-IQ3_XXS-00001-of-00004.gguf `
  --yogo GLM-5.3-Flash-YogoLattice-2.06bpw.yogo `
  --cold-e12 GLM-5.3-Flash-E8-12b-direct.e12 `
  --mode balanced
```
Use `--mode zero-drop` for `0%` expert dropping (`rdte=0.00`), or `--dry-run` to inspect the resolved `yogo-engine.exe` command.

---

## Hardware Requirements

| Target Model | GPU VRAM | Host RAM | Steady-State SSD I/O | Resident Weights | Expected Decode |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **GLM-5.3-Flash 320B** (`12,096` experts) | 24 GiB (e.g. 3080 Ti + 3060) | 64 GiB DDR4+ | `0.00 GiB` | `65.87 GiB` (`13.19` VRAM + `46.00` RAM + `6.68` dense) | `10.9-15.2 tok/s` zero-drop / `18.0-19.4 tok/s` balanced |
| **NemoChonk-Nano 95B** (`512` experts) | 24 GiB (dual 12 GiB or 3090) | 32-64 GiB | `0.00 GiB` | `21.66 GiB` MoE (`E8-16b`) | `39.1 tok/s` decode (`90.6 tok/s` `B=16` prefill, 128K ctx) |

*Note on Windows WDDM VRAM headroom:* Keep ~1.2-1.7 GiB free on GPU 0 (which drives desktop compositing and the 6.68 GiB dense trunk) to prevent Windows WDDM VRAM-to-RAM paging. `yogo_launch.py` computes this headroom automatically (`--dyn-gb 2.60` on a 12 GiB GPU 0).

---

## How It Works

Standard 3-bit to 4-bit GGUFs of a 320B MoE take ~106 to 142 GiB, forcing consumer desktops to stream from NVMe (`2.51 tok/s`, `258.7 MB/tok` from disk). Even after compressing all experts into RAM, a static GPU cache only hits ~20% of routed calls (~6 tok/s zero-drop). YogoEngine breaks both walls with four co-designed techniques:

1. **Zero-Training Predictive Prompt Sieve (`src/glm5_next.cuh`):** During prefill, YogoEngine records each MoE layer's normalized hard routing weights (`H_hat`) and full 288-expert inverse-temperature soft routing distribution (`P_hat = softmax(20 * [sigma(r) + b])`, `beta = 20`), scoring every expert via `S(l,e) = 0.55 H_hat + 0.25 P_hat + 0.20 pi_hat`. Right after prefill, format-constrained 1-to-1 PCIe swaps (`E8-16b <-> E8-16b`, `E8-12b <-> E8-12b`) complete in **0.96 to 2.62s** with no additional persistent RAM allocation and zero disk I/O, lifting VRAM call hits from `20.1-20.3%` static to **`49.3-61.8%`** (`62.6%` Hard-Only).
2. **Heterogeneous Tiered Rotational Quantization (HTRQ):** Pairs `2.0625 bpw` (`E8-16b`, 6.1875 MiB/expert) hot experts with a deterministic 4,096-point `1.53125 bpw` (`E8-12b`, 4.59375 MiB/expert) cold tier whose signed `int8[8]` codebook is exactly **32 KiB** (CPU L1D-sized). Startup layout (`--dyn-gb 2.60 --vault-gb 10.6 --ram-gb 46`): `2,445` VRAM experts (`430` GPU 0 + `2,015` GPU 1 = `13.19 GiB`) + `9,651` RAM experts (`1,737 E16 + 7,914 E12` = `46.00 GiB`) + `6.68 GiB` dense = **`65.87 GiB`** total (`0.00 GiB` NVMe).
3. **Clamped Unbiased + 0.86 Runtime Lattice Scaling (`tools/pack_htrq_e12.cu`):** Packs directly from GGUF (`Cos 0.8464 -> 0.8806`) storing `s_pack = FP16(clip(s_unb, s_ls, 1.40 * s_ls))` with a `0.86` runtime norm-matching multiplier across the 42 MoE layers.
4. **Concurrent GPU/CPU Execution + CUDA Graphs + Zero-Renorm RDTE:** Captures 45 per-layer dense CUDA Graphs + shared-expert graphs with spin-polling, runs GPU VRAM hits and CPU AVX2 misses in parallel, optionally skips low-weight RAM misses without renormalization (`--rdte-ram`, CLI default `0.00`, recommended balanced `0.08`), and auto-refreshes VRAM in server mode whenever an eligible window (`>=16` tokens, 48-token cooldown) drops below `40%` VRAM hits.

![Three-Stage Predictive Prompt Sieve Architecture](paper/fig1_prompt_sieve_architecture.png)

---

## 320B Benchmarks (`GLM-5.3-Flash`)

### Controlled 7-Mode Perplexity & Speed Sweep (Fresh Static Controls First)

Measured on `RTX 3080 Ti (12 GiB) + RTX 3060 (12 GiB) + Ryzen 7 5800X + 64 GiB DDR4` (`--dyn-gb 2.60 --vault-gb 10.6 --ram-gb 46 --vram-e12`, `0.0 MB/tok` steady-state SSD, zero external prior file, after the Ampere `sm_86` `__syncwarp()` fix in `src/kernels_glm5.cuh:1114`). Raw receipt: [benchmarks/results/glm5_ppl_sweep_syncfix.txt](benchmarks/results/glm5_ppl_sweep_syncfix.txt).

| Mode (`0.0 MB/tok` steady SSD) | CODE PPL | CODE tok/s (post-sieve) | CODE VRAM | WT2 PPL | WT2 tok/s (post-sieve) | WT2 VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Historical NVMe Ref (`258.7 MB/tok` SSD) | n/a | `2.51` | `~20.0%` | n/a | `2.51` | `~20.0%` |
| Control: No-Sieve Static (`rdte=0.00`) | `18.41` | `5.92` | `20.3%` | `13.62` | `6.04` | `20.1%` |
| Control: No-Sieve Static (`rdte=0.08`) | `20.20` | `8.20` | `20.3%` | `14.69` | `7.82` | `20.1%` |
| Control: No-Sieve Static (`rdte=0.10`) | `20.62` | `9.05` | `20.3%` | `16.10` | `8.94` | `20.1%` |
| **Sieve Zero-Drop (`rdte=0.00`)** | **`18.47`** | **`10.89`** | **`49.3%`** | **`13.54`** | **`15.23`** | **`61.5%`** |
| Ablation: Sieve Hard-Only (`0.80/0/0.20, 0.08`) | `19.47` | `18.88` | `50.6%` | `14.20` | `20.80` | `62.6%` |
| **Sieve Balanced (`0.55/0.25/0.20, rdte=0.08`)** | **`19.83`** | **`18.02`** | **`49.8%`** | **`14.08`** | **`19.38`** | **`61.7%`** |
| Sieve Fast (`0.55/0.25/0.20, rdte=0.10`) | `19.62` | `19.73` | `50.4%` | `13.96` | `21.94` | `61.8%` |

### Interactive 16-Task Autoregressive HTTP Suite (`--serve 8080`, `temp=0.0`)

Verified end-to-end across 6 GSM8K-style math tasks, 6 live Python `exec()` unit tests, and 4 technical prompts with a 420-token generation cap (automated n-gram repetition detector + manual review). Raw JSON receipts: [bench_rdte000.json](benchmarks/results/bench_rdte000.json) | [bench_rdte008_clean.json](benchmarks/results/bench_rdte008_clean.json) | [bench_rdte010.json](benchmarks/results/bench_rdte010.json).

| Operating Point (`--dyn-gb 2.60`) | Math (`6`) | Python `exec()` (`6`) | 420-tok-Cap Audit (`4`) | Interactive Mean (Peak) | Mean TTFT |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Sieve Zero-Drop (`rdte=0.00`)** | `4 / 6` | **`6 / 6` (100%)** | **`4 / 4` loop-free** | `9.84 (12.62) tok/s` | `7.55 s` |
| **Sieve Balanced (`rdte=0.08`)** | `4 / 6` | **`5 / 6` (83%)** | **`4 / 4` loop-free** | **`14.55 (18.80) tok/s`** | **`5.68 s`** |
| Sieve Fast (`rdte=0.10`) | `5 / 6` | `5 / 6` (83%) | `2 / 4` (2 looped >250t) | `15.56 (19.78) tok/s` | `5.29 s` |

![320B Controlled Sweep and Independent Softmax OLMoE Validation](paper/fig2_glm5_320b_pareto_sieve.png)

---

## Cross-Architecture and Quantization Ablations

- **Softmax `OLMoE-1B-7B` Prompt Sieve Validation (`benchmarks/exp35_olmoe_sieve_universal.cu`):** Shape-validated all-token trace extraction (`16` layers x `512` tokens, aligned suffix tokens `80-511`, raw receipt [exp35_olmoe_aligned.txt](benchmarks/results/exp35_olmoe_aligned.txt)). At 19% VRAM, Adaptive Sieve reaches **46.4% call hits / 51.5% weight mass** (**93.2%** of the weight-ranked reference vs. `36.1%` static LOO); at 25% VRAM, **53.4% call hits** (**92.7%** of reference vs. `43.4%` static LOO).
- **Simulated 1.53-bpw Scaling Ablation (`benchmarks/exp36_olmoe_e12_ppl.cu`):** Replacing shrunk L2 scaling (`s_ls`) with unbiased projection scaling (`s_unb`) drops 100% `E8-12b` `OLMoE` Code PPL **20.7x** (`626.46 -> 30.33`) and WT2 PPL **11.9x** (`715.76 -> 60.14`). Raw receipt: [exp36_olmoe_e12.txt](benchmarks/results/exp36_olmoe_e12.txt).

![OLMoE Simulated E8-12b Scale Ablation and 320B RDTE Audit](paper/fig3_unbiased_e12_and_stability_knee.png)

---

## 95B Benchmarks (`NemoChonk-Nano-95B-A7B`)

On 95B hybrid SSM-MoE models (`512` experts), `YogoLattice E8-16b` (`2.0625 bpw`) shrinks MoE weights by **56.5%** (`49.72 -> 21.66 GiB`) and runs at **39.06 tok/s** decode (**12.6x** faster than CPU offload) and **90.6 tok/s** batched prompt reading (`128K` context, `0.48s` follow-up TTFT, `320/320` bit-exact SSM ring rollback). Foundational paper: [paper/YogoLattice_YogoEngine_Paper.pdf](paper/YogoLattice_YogoEngine_Paper.pdf).

| System / Breakthrough | MoE Format | Throughput (95B) | Speedup vs CPU | Quality (Wiki / Code PPL) |
| :--- | :--- | :---: | :---: | :--- |
| Stock `llama.cpp` CPU MoE offload | MXFP4 (`49.7 GiB`) | `3.11 tok/s` | `1.00x` | `7.07 / 2.82` (baseline) |
| Stock `llama.cpp` Dual-GPU split | MXFP4 (`49.7 GiB`) | `9.80 tok/s` | `3.15x` | `7.07 / 2.82` (baseline) |
| `YogoLattice E8` + PCIe 4.0 (`llama_yogo`) | `2.06 bpw` (`21.7 GiB`) | `23.36 tok/s` | `7.51x` | **`8.78 / 3.31`** |
| **YogoEngine (Pure CUDA + 3 Graphs)** | **`2.06 bpw` (`21.7 GiB`)** | **`39.06 tok/s`** | **`12.56x`** | **Zero-Drop E8, 128K ctx** |
| **YogoBatch-E8 + YogoSpec-Ring (`B=16`)** | **Grouped E8 + SSM Ring** | **`79.5-90.6 tok/s`** | **`25-29x`** | **`8/8` & `320/320` bit-exact** |

---

## Reproducibility

- **LaTeX Paper + arXiv Submission Bundle:** [paper/arxiv/](paper/arxiv/) (`main.tex`, `references.bib`, `main.bbl`, `main.pdf`, `arxiv_submission.tar.gz`)
- **Open `.yogo` Format Spec:** [docs/FORMAT_SPEC.md](docs/FORMAT_SPEC.md)
- **Research Breakdown:** [https://yogolabs.io/research/prompt-sieve.html](https://yogolabs.io/research/prompt-sieve.html)
- **Raw Benchmark Logs:** [benchmarks/results/](benchmarks/results/)

Reproduce the controlled 7-mode 320B sweep directly (zero external prior CSV required):
```powershell
.\build\yogo-engine.exe GLM-5.3-Flash-UD-IQ3_XXS-00001-of-00004.gguf `
  GLM-5.3-Flash-YogoLattice-2.06bpw.yogo `
  --cold-e12 GLM-5.3-Flash-E8-12b-direct.e12 `
  --ram-gb 46 --vault-gb 10.6 --dyn-gb 2.60 --sieve --vram-e12 `
  --ppl-chunks 3 --ppl-ctx 256 --ppl-sweep eval_code_sec.txt eval_general.txt
```

---

## FAQ and Troubleshooting

**Why did decode drop to ~6 tok/s on Windows?**
You likely filled GPU 0 close to 12 GiB alongside browser/desktop apps, triggering Windows WDDM VRAM-to-RAM paging. Lower `--dyn-gb` to `2.60` (or use `python yogo_launch.py`), leaving ~1.2+ GiB free on GPU 0.

**Does Prompt Sieve require an offline `trace.csv` prior file?**
No. All controlled 320B sweeps and interactive runs require no external prior file (omitting `--prior` falls back to a uniform `1/E` prior).

**What about Linux and macOS (Apple Silicon)?**
Current binaries target Windows + NVIDIA CUDA (`sm_86`) + AVX2. The algorithms and E8 formats are hardware-agnostic: porting to Linux requires thin POSIX file/socket shims (and removes WDDM overhead), and a Metal/MLX port would fit 59 GiB 320B expert weights on 64+ GiB Unified Memory Macs.

**License:** MIT
