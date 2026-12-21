# YogoEngine + YogoLattice + Predictive Prompt Sieve

**Run 95B to 320B+ open-weight MoE AI models locally on a consumer desktop. Completely private, offline, with zero steady-state NVMe SSD streaming.**

- **Technical Paper (320B Prompt Sieve + HTRQ, PDF):** [paper/YogoSieve_HTRQ_320B_Paper.pdf](paper/YogoSieve_HTRQ_320B_Paper.pdf)
- **Foundational Paper (95B YogoLattice + YogoEngine, PDF):** [paper/YogoLattice_YogoEngine_Paper.pdf](paper/YogoLattice_YogoEngine_Paper.pdf)
- **Raw Benchmark Logs:** [benchmarks/results/](benchmarks/results/)
- **Open `.yogo` Format Spec:** [docs/FORMAT_SPEC.md](docs/FORMAT_SPEC.md)
- **Research Page:** [https://yogolabs.io/#research](https://yogolabs.io/#research)
- **License:** MIT

![Predictive Prompt Sieve Visual Concept](paper/prompt_sieve_hero.jpg)
*The Predictive Prompt Sieve uses router activity observed during prompt processing to predict which experts will be needed during generation. Frequently requested experts are promoted into GPU memory, while the remaining experts stay available in system RAM for parallel CPU execution.*

---

## Latest Breakthrough: Zero-NVMe 320B MoE Inference on 24 GB VRAM + 64 GB RAM

Running a 320-billion-parameter sparse Mixture-of-Experts model (`GLM-5.3-Flash`, 42 MoE layers x 288 experts = 12,096 experts) on a consumer PC (`RTX 3080 Ti 12 GiB + RTX 3060 12 GiB + Ryzen 7 5800X + 64 GiB DDR4`) normally spills ~65 GiB onto NVMe SSD and stalls at **2.51 tok/s** (`258.7 MB/tok` from disk in our historical NVMe reference). Even after fitting all experts into memory, static index-order placement only catches **20.1% to 20.3%** of routed calls in VRAM (`6.01 - 6.11 tok/s` zero-drop).

**YogoEngine solves both memory and bandwidth walls with four techniques:**

1. **Zero-Training Predictive Prompt Sieve:** During prefill, YogoEngine records layer-normalized hard routing weights (`H_hat`) and the full 288-expert inverse-temperature-scaled softmax distribution (`P_hat = softmax(20 * [sigma(r) + b])`, `beta = 20`) and scores every expert via `S(l,e) = 0.55 H_hat + 0.25 P_hat + 0.20 pi_hat`. Before decoding begins, it executes format-constrained 1-to-1 PCIe swaps (`E8-16b <-> E8-16b`, `E8-12b <-> E8-12b`) in **0.89 to 2.55 seconds** with no additional persistent expert-weight RAM allocation and zero steady-state disk I/O, lifting VRAM call hits from `20.1-20.3%` static to **`49.3-61.7%`**. Cross-architecture validation on `OLMoE-1B-7B` (Softmax router, `E=64`) reaches `91.3%` of the weight-ranked reference (Adaptive evaluated on tokens `80-511`, reference on `64-511`).
2. **Heterogeneous Tiered Rotational Quantization (HTRQ):** Packs hot VRAM and warm RAM experts in `2.0625 bpw` (`E8-16b`) and cold experts in a deterministic 4,096-point `1.53125 bpw` (`E8-12b`, 32 KiB L1D-sized codebook). Exact resident memory for 320B `GLM-5.3-Flash` (`--dyn-gb 2.60 --vault-gb 10.6 --ram-gb 46`): `2,445` VRAM experts (`13.19 GiB`: `430` GPU 0 + `2,015` GPU 1) + `9,651` RAM experts (`46.00 GiB`: `1,737 E16 + 7,914 E12`) = **`59.19 GiB`** experts + `6.68 GiB` dense trunk = **`65.87 GiB`** total weights (`0.00 GiB` NVMe during decode).
3. **Clamped Unbiased + 0.86 Runtime Lattice Scaling:** Motivated by an `OLMoE-1B-7B` simulated 1.53-bpw ablation showing **20.7x** lower Code perplexity (`626.5 -> 30.3`) vs. shrunk L2 scaling (`s_ls`), `tools/pack_htrq_e12.cu` packs directly from GGUF (`Cos 0.8464 -> 0.8806`) with `s_pack = FP16(clip(s_unb, s_ls, 1.40 * s_ls))` and `YogoEngine` applies a `0.86` runtime multiplier (`~0.977` norm ratio) to match co-resident `E8-16b` VRAM experts across 45 layers.
4. **Zero-Renorm RDTE + 45 Dense CUDA Graphs + Server Adaptive Refresh:** Captures 45 per-layer dense CUDA Graphs + shared-expert graphs with spin-polling, optionally skips low-weight RAM misses without renormalization (`--rdte-ram`, CLI default `0.00`, recommended balanced `0.08`), and auto-refreshes VRAM in server mode whenever an eligible window (>=16 tokens, 48-token cooldown) drops below `40%` VRAM hits.

![Three-Stage Predictive Prompt Sieve Architecture](paper/fig1_prompt_sieve_architecture.png)

### Controlled 320B Sweep (`GLM-5.3-Flash`, Fresh Static Controls First, Zero External Prior)

Measured on `RTX 3080 Ti (12 GiB) + RTX 3060 (12 GiB) + Ryzen 7 5800X + 64 GiB DDR4` (`--dyn-gb 2.60 --vault-gb 10.6 --ram-gb 46 --vram-e12`, `0.0 MB/tok` steady-state SSD, raw log in [benchmarks/results/glm5_ppl_sweep_clean.txt](benchmarks/results/glm5_ppl_sweep_clean.txt)):

| Mode (`0.0 MB/tok` steady-state SSD) | CODE PPL | CODE tok/s (post-sieve) | CODE VRAM | WT2 PPL | WT2 tok/s (post-sieve) | WT2 VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Historical NVMe Reference (`258.7 MB/tok` SSD) | ref | `2.51` | `~20.0%` | ref | `2.51` | `~20.0%` |
| Control: No-Sieve Static (`rdte=0.00`) | `18.33` | `6.01` | `20.3%` | `13.33` | `6.11` | `20.1%` |
| Control: No-Sieve Static (`rdte=0.08`) | `20.19` | `8.29` | `20.3%` | `14.35` | `8.01` | `20.1%` |
| Control: No-Sieve Static (`rdte=0.10`) | `20.40` | `9.11` | `20.3%` | `16.32` | `8.99` | `20.1%` |
| **Sieve Zero-Drop (`rdte=0.00`)** | **`19.01`** | **`11.90`** | **`49.3%`** | **`13.36`** | **`15.20`** | **`61.7%`** |
| Ablation: Sieve Hard-Only (`0.80/0/0.20, 0.08`) | `19.29` | `18.68` | `50.5%` | `14.15` | `20.52` | `62.5%` |
| **Sieve Balanced (`0.55/0.25/0.20, rdte=0.08`)** | **`19.27`** | **`18.48`** | **`49.8%`** | **`14.06`** | **`19.74`** | **`61.5%`** |
| Sieve Fast (`0.55/0.25/0.20, rdte=0.10`) | `19.54` | `21.17` | `50.4%` | `14.53` | `22.55` | `61.7%` |

### Interactive 16-Task Autoregressive Suite (`benchmarks/exp37_glm5_benchmark_suite.py`)

Evaluated via `--serve 8080` at `temp=0.0` (exact raw JSON outputs in `benchmarks/results/bench_rdte*.json`):

| Operating Point (`--dyn-gb 2.60`) | Math (`6`) | Python `exec()` (`6`) | 420-tok-Cap Audit (`4`) | Interactive Mean (Peak) | Mean TTFT |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Sieve Zero-Drop (`rdte=0.00`)** | `4 / 6` | **`6 / 6` (100%)** | **`4 / 4` loop-free** | `9.84 (12.62) tok/s` | `7.55 s` |
| **Sieve Balanced (`rdte=0.08`)** | `4 / 6` | **`5 / 6` (83%)** | **`4 / 4` loop-free** | **`14.55 (18.80) tok/s`** | **`5.68 s`** |
| Sieve Fast (`rdte=0.10`) | `5 / 6` | `5 / 6` (83%) | `2 / 4` (2 looped >250t) | `15.56 (19.78) tok/s` | `5.29 s` |

![320B Controlled Sweep and Cross-Architecture Validation](paper/fig2_glm5_320b_pareto_sieve.png)

![OLMoE Simulated E8-12b Scale Ablation and 320B RDTE Audit](paper/fig3_unbiased_e12_and_stability_knee.png)

---

## Verified 95B Benchmarks (`NemoChonk-Nano-95B-A7B`, 512/512 Experts)

On 95B hybrid SSM-MoE models, pure `YogoLattice E8-16bit` (`2.0625 bpw`) shrinks MoE weights by **56.5%** (`49.72 -> 21.66 GiB`) and runs at **39.06 tok/s** decode (**12.6x** faster than CPU offload) and **90.6 tok/s** batched prompt reading (`128K` context, `0.48s` follow-up TTFT, `320/320` bit-exact SSM ring rollback):

| System / Breakthrough | MoE Format | Throughput (95B) | Speedup vs CPU | Quality (Wiki / Code PPL) |
| :--- | :--- | :---: | :---: | :--- |
| Stock `llama.cpp` CPU MoE offload | MXFP4 (`49.7 GiB`) | `3.11 tok/s` | `1.00x` | `7.07 / 2.82` (baseline) |
| Stock `llama.cpp` Dual-GPU split | MXFP4 (`49.7 GiB`) | `9.80 tok/s` | `3.15x` | `7.07 / 2.82` (baseline) |
| `YogoLattice E8` + PCIe 4.0 (`llama_yogo`) | `2.06 bpw` (`21.7 GiB`) | `23.36 tok/s` | `7.51x` | **`8.78 / 3.31`** |
| **YogoEngine (Pure CUDA + 3 Graphs)** | **`2.06 bpw` (`21.7 GiB`)** | **`39.06 tok/s`** | **`12.56x`** | **Zero-Drop E8, 128K ctx** |
| **YogoBatch-E8 + YogoSpec-Ring (`B=16`)** | **Grouped E8 + SSM Ring** | **`79.5-90.6 tok/s`** | **`25-29x`** | **`8/8` & `320/320` bit-exact** |

---

## Quick Start (Windows + CUDA 12.x, `sm_86`)

```powershell
# 1. Build standalone engine and both E8-16b / E8-12b GPU packers (VS 2022 + CUDA Toolkit)
.\build.bat
.\build_quant.bat

# 2. Pack hot E8-16b experts (.yogo, 2.0625 bpw) and cold E8-12b v2 experts (.e12, 1.53125 bpw) from GGUF
.\build\yogo-quant.exe GLM-5.3-Flash-UD-IQ3_XXS-00001-of-00004.gguf GLM-5.3-Flash-YogoLattice-2.06bpw.yogo
.\build\pack_htrq_e12.exe --from-gguf-trunk GLM-5.3-Flash-UD-IQ3_XXS-00001-of-00004.gguf GLM-5.3-Flash-E8-12b-direct.e12

# 3. Launch 320B Zero-NVMe Web Chat UI + OpenAI API (http://127.0.0.1:8080/, Balanced --rdte-ram 0.08; Zero-Drop: 0.00)
.\build\yogo-engine.exe GLM-5.3-Flash-UD-IQ3_XXS-00001-of-00004.gguf GLM-5.3-Flash-YogoLattice-2.06bpw.yogo `
  --cold-e12 GLM-5.3-Flash-E8-12b-direct.e12 `
  --ram-gb 46 --vault-gb 10.6 --dyn-gb 2.60 --sieve --vram-e12 --rdte-ram 0.08 --ctx 4096 --serve 8080

# 4. Reproduce the controlled 7-mode PPL + speed sweep (No-Sieve static controls first; --prior is optional):
.\build\yogo-engine.exe GLM-5.3-Flash-UD-IQ3_XXS-00001-of-00004.gguf GLM-5.3-Flash-YogoLattice-2.06bpw.yogo `
  --cold-e12 GLM-5.3-Flash-E8-12b-direct.e12 `
  --ram-gb 46 --vault-gb 10.6 --dyn-gb 2.60 --sieve --vram-e12 --ppl-chunks 3 --ppl-ctx 256 `
  --ppl-sweep eval_code_sec.txt eval_general.txt
```

### Standalone `OLMoE-1B-7B` & Automated Suite Benchmarks (`benchmarks/`)
- `benchmarks/exp35_olmoe_sieve_universal.cu <OLMoE-Q4_K_M.gguf> <eval_code.txt> <eval_wt2.txt>`: Reproduces the Softmax `OLMoE-1B-7B` Prompt Sieve evaluation (`91.3%` of weight-ranked reference; Adaptive on tokens 80-511, reference on 64-511).
- `benchmarks/exp36_olmoe_e12_ppl.cu <OLMoE-Q4_K_M.gguf> <eval_code.txt> <eval_wt2.txt>`: Reproduces the simulated 1.53-bpw `OLMoE-1B-7B` scaling ablation (`20.7x` lower Code PPL vs. shrunk L2 scale).
- `benchmarks/exp37_glm5_benchmark_suite.py`: Reproduces the 16-task GSM8K Math + executable Python `exec()` + 420-token-cap Systems QA evaluation with automated n-gram repetition detection against `--serve 8080`.

### Proposed Portability (Linux & macOS)
Current builds target Windows + NVIDIA CUDA (`sm_86`) + AVX2. The quantization format and Prompt Sieve algorithms are hardware-agnostic: porting to Linux requires replacing Windows file/socket calls with POSIX shims (and removes WDDM overhead), while a future macOS Metal/MLX port would bring 59 GiB 320B expert storage to 64+ GiB Unified Memory Macs and Unified-Memory <-> NVMe sieving to 671B+ models.
