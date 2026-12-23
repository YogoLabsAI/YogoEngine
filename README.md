# YogoEngine v2.6

**Run 397B and 320B frontier Mixture-of-Experts (MoE) models at 40 to 53 tok/s on modest consumer hardware with zero SSD streaming and zero expert dropping.**

Standalone pure-CUDA + AVX2 inference engine and unified `yogo` CLI implementing **Progressive Golay-24 (`P-G24`, 1.50 bpw)**, **Zero-Training Predictive Prompt Sieve**, **`Sieve-Gravity`**, and **Native MTP Regime-Flip Speculative Decoding**.

Measured live on a 5-year-old consumer desktop (`RTX 3080 Ti 12 GiB @ 200W + RTX 3060 12 GiB @ 120W + Ryzen 7 5800X + 64 GiB DDR4`, **`0.00 GiB` steady-state SSD I/O**, **`0%` expert dropping**):
- **`Qwen3.5-397B-A17B` (397B, 512 experts/layer):** **`40.05 to 45.16 tok/s`** matched 4-prompt mean (**`5.21x to 5.87x`** vs static offload, peak **`53.20 tok/s`**), **`90.5%`** live VRAM hit rate from just `20.3%` VRAM capacity (`8.52x` fewer cold RAM misses).
- **`GLM-5.3-Flash 320B` (Dual-GPU):** **`35.49 tok/s`** sustained across 100 official OpenAI `HumanEval-50 + GSM8K-50` evaluations (`88/100` vs `89/100` exact control at `13.36 tok/s`; `37.38 tok/s` Code, `41.07 tok/s` multi-turn chat).
- **`GLM-5.3-Flash 320B` (Single 12 GB GPU Mode):** **`19.82 tok/s`** (`B=1`) to **`24.65 tok/s`** (`MTP K=3`, peak `27.69 tok/s`) on a **single RTX 3080 Ti 12 GB + 64 GB DDR4** with Zero SSD (`7.3x` VRAM hit amplification: `9.6% -> 70.3%`).
- **`OLMoE-1B-7B` (Zero Shared Expert, 2-Minute Repro):** Prompt-Sieved `Sieve-Gravity` beats Static-Cache Gravity by **`-1.14` WT2 PPL** and beats `RDTE` expert dropping by **`-7.23` WT2 PPL**.

[2-Minute Repro](#2-minute-single-gpu-verification-no-c-build) | [Quick Start (397B / 320B)](#quick-start-run-qwen35-397b-or-glm-53-320b) | [How It Works](#how-it-works) | [Benchmarks](#benchmarks) | [Research Paper (PDF)](paper/YogoSieveGravity_RegimeFlip_Paper.pdf) | [Web Explainer](https://yogolabs.io/research/regime-flip.html)

![The Regime-Flip Phase Boundary Editorial Art](paper/figures/regime_flip_hero.jpg)

---

## 2-Minute Verification (Works on macOS Apple Silicon, Linux & Windows)

Want to verify `Sieve-Gravity` and the 4-token speculative cold-union collapse (`U_cold(4)`) yourself on a **Mac (Apple Silicon `mps`)**, Linux box, or Windows PC (8 to 12 GB GPU or Unified Memory, zero C++ build required) without downloading a 220 GB model?

```bash
git clone https://github.com/YogoLabsAI/YogoEngine.git
cd YogoEngine
pip install torch transformers accelerate
python3 yogo.py repro-olmoe      # auto-detects Apple Silicon MPS, NVIDIA CUDA, or CPU
```

This runs a bit-exact `delta = 0.0` hook identity check on `allenai/OLMoE-1B-7B-0125-Instruct` (Softmax router, zero shared expert, 25% VRAM budget) and compares Static-Cache Gravity, `RDTE` expert dropping, and Prompt-Sieved `Sieve-Gravity` side by side.

---

## Quick Start: Run `Qwen3.5-397B` or `GLM-5.3-320B` (Windows & Linux NVIDIA CUDA)

Supports **Windows 10/11** (Visual Studio 2022 Build Tools + CUDA 12.x) and **Linux** (GCC/G++ + CUDA 12.x + AVX2). Defaults to `sm_86` (RTX 30-series); pass `--arch sm_89` for RTX 40-series or `--arch sm_120` for RTX 50-series. The `yogo` CLI requires Python 3.9+ with zero external dependencies.

**1. Install CLI and build (`build.bat` on Windows, `build_linux.sh` on Linux):**
```bash
pip install -e .        # adds `yogo` to PATH (or use python3 yogo.py / .\yogo.bat)
yogo doctor
yogo build              # compiles yogo-engine + pack_qwen35_pg24 + pack_pg24
```

**2. Pack `Qwen3.5-397B-A17B` from clean `MXFP4_MOE` GGUF (+ optional BF16 MTP shards) to `1.50 bpw` P-G24 (`72.07 GiB`):**
```powershell
yogo pack qwen35 `
  --gguf .\Qwen3.5-397B-A17B-MXFP4_MOE-00001-of-00006.gguf `
  --out .\qwen35_397b_pg24 `
  --mtp-dir .\mtp_bf16
```

**3. Launch the Web Chat UI (`http://127.0.0.1:8080/`) + OpenAI-compatible API:**
```powershell
# Default Golden Knee (Sieve-Gravity 1.00 + Native MTP K=3, 0% expert dropping)
yogo run .\qwen35_397b_pg24 --profile balanced --ctx 16384 --port 8080

# Exact unbiased routing (grav = 0.0, B = 1)
yogo run .\qwen35_397b_pg24 --profile exact

# Single 12 GB GPU mode (for GLM-5.3-Flash 320B Zero-SSD, 1x 12 GB GPU + 64 GB RAM)
yogo run .\glm53_320b_pg24 --profile balanced --single-gpu

# Optional streaming terminal chat client against a running server
yogo chat --url http://127.0.0.1:8080 --effort none --temp 0.0
```

### Routing Profiles (`--profile`)

| Profile | `Qwen3.5-397B` (pre-softmax logit) | `GLM-5.3 320B` (post-sigmoid) | Native MTP | Tradeoff |
| :--- | :---: | :---: | :---: | :--- |
| `exact` | `grav = 0.00` | `grav = 0.00` | off | Unbiased exact routing (`~12-14 tok/s` Prompt Sieve `B=1`) |
| `balanced` *(default)* | `grav = 1.00` (`2.72x` odds tilt) | `grav = 0.15` (`0.12` 1-GPU) | `K = 3` | Verified Golden Knee (`40-41+ tok/s` 397B, `35.5+ tok/s` 320B) |
| `turbo` | `grav = 1.25` | `grav = 0.18` | `K = 3` | Max speed (`45-53 tok/s`), slight multi-step math tradeoff |
| `protected` | `grav = 1.50, prot = 2` | `grav = 0.15, prot = 2` | `K = 3` | Protects top-2 exact specialists unconditionally |

---

## How It Works

![Three-Stage Regime-Flip Runtime Architecture](paper/figures/fig1_regime_flip_architecture.png)

1. **Progressive Golay-24 (`P-G24`, 1.50 bpw) + Fused-3P INT8 `dp4a`:** Packs 30,720 `Qwen3.5-397B` experts into `72.07 GiB` (`2.402 MiB/exp`) using FWHT-256 + 3 progressive extended Golay-24 planes (`16:12:9`). Our register-fused INT8 `dp4a` kernel (`src/kernels_pg24.cuh`) runs **`2.11x` faster** on RTX 3060 (`17.31 ms` vs `36.59 ms`, bit-exact `0.000e+00`), outperforming Four-Russians LUTs and INT8 TensorCore `mma.sync` on 264-byte uncoalesced rows.
2. **Zero-Training Predictive Prompt Sieve + `Sieve-Gravity`:** Records native prefill router activations to move the prompt's active sub-brain into VRAM over PCIe, then applies a selection-only additive bias `delta` to VRAM-resident experts while keeping final expert weights **100% unbiased** and **never dropping experts (`0%` drop)**. Genuine cold specialists whose raw score beats VRAM by more than `delta` still execute at full `1.50 bpw` precision.
3. **The Regime-Flip Theorem:** Below ~85% VRAM hits (Regime I), verifying 4 speculative tokens multiplies slow RAM trips (`0.74x` slowdown on 320B prose). Crossing ~85% VRAM hits (Regime II) cuts cold RAM misses by `8.52x`, hiding host AVX2 execution behind GPU dense + Vault compute and unlocking **5.2x to 5.9x** speculative acceleration.

---

## Benchmarks

![Qwen3.5-397B and GLM-5.3 320B Live Benchmark Comparison](paper/figures/fig2_qwen35_397b_silicon.png)

![Cross-Architecture Proof on GLM-5.3 320B and OLMoE-1B-7B](paper/figures/fig3_regime_boundary_cross_arch.png)

Hardware: `RTX 3080 Ti 12 GiB (200W cap) + RTX 3060 12 GiB (120W cap) + Ryzen 7 5800X + 64 GiB DDR4`, `0.00 GiB` steady-state SSD I/O, `0%` expert dropping.

### 1. `Qwen3.5-397B-A17B` Matched 4-Prompt Phase Diagram (`C01 Dijkstra`, `C04 Merge`, `R01 Rust Scraper`, `L01 Essay`)

| Mode (`Qwen3.5-397B`, `1.50 bpw`, Zero SSD, `0%` Drop) | Mean tok/s | Peak tok/s | vs Static | VRAM Hit % *(20.3% cap)* | MTP Accept |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `0. Static DDR4 Offload (B=1)` | `7.69` | `8.66` | `1.00x` | `19.1%` | off |
| `1. Prompt Sieve Only (B=1, grav=0.0)` | `13.77` | `15.37` | `1.79x` | `49.5%` | off |
| `2. Regime I (Sieve + MTP K=3, grav=0.0)` | `16.95` | `17.31` | `2.20x` | `44.2%` | `80.5%` |
| `3. Sieve-Gravity (B=1, grav=1.0)` | `23.10` | `23.61` | `3.00x` | `88.3%` | off |
| **`5. Regime II Golden Knee (grav=1.0 + MTP K=3)`** | **`40.05`** | **`45.55`** | **`5.21x`** | **`85.5%`** | **`78.5%`** |
| **`6. Regime II Turbo (grav=1.5 + MTP K=3)`** | **`45.16`** | **`53.20`** | **`5.87x`** | **`93.8%`** | `77.2%` |
| `8. Top-2 Protected (grav=2.0, prot=2 + MTP K=3)` | `44.24` | `49.23` | `5.75x` | `88.8%` | `80.1%` |

### 2. Official OpenAI Public Benchmarks (`HumanEval` + `GSM8K`)

<!-- README_FINAL_HE164_GSM100_START -->
| Model & Mode (`1.50 bpw`, Zero SSD, `0%` Drop) | `HumanEval` (`pass@1`) | `GSM8K` Exact | Combined | Sustained Speed | Matched Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Qwen3.5-397B` Exact Control (`Sieve B=1, grav=0.0`) | **`140/164 (85.37%)`** | **`96/100 (96.00%)`** | **`236/264 (89.39%)`** | `8.76 tok/s` *(12.35 warm)* | `1.00x` |
| **`Qwen3.5-397B` Golden Knee (`grav=1.0, MTP K=3`)** | **`132/164 (80.49%)`** | **`91/100 (91.00%)`** | **`223/264 (84.47%)`** | **`41.30 tok/s`** | **`4.71x`** *(2.28x wall)* |
| `GLM-5.3 320B` Exact Control (`Sieve B=1, grav=0.0`) | `43/50 (86.0%)` | `46/50 (92.0%)` | `89/100 (89.0%)` | `13.36 tok/s` | `1.00x` |
| **`GLM-5.3 320B` Regime II (`grav=0.15, MTP K=3`)** | **`40/50 (80.0%)`** | **`48/50 (96.0%)`** | **`88/100 (88.0%)`** | **`35.49 tok/s`** | **`2.66x`** |
| **`GLM-5.3 320B` Single 12 GB GPU (`1x 3080 Ti`)** | `3/3 Python exec` | `2/2 Clean Essays` | `70.3% VRAM hit` | **`19.8 - 24.7 tok/s`** | **`2.59 - 3.22x`** |

*Paired McNemar on `Qwen3.5-397B` (`528` paired evaluations, `103,509` decoded tokens): `93.56%` pass/fail agreement (`221` both pass, `15` A-only, `2` B-only, `26` both fail, `-4.92 pp`, exact McNemar `p = 0.0024`). 3-Turn Topic Switch (`Python -> History -> Rust`): `3.56-4.43s` PCIe carve, `37.86 / 26.89 / 34.56 tok/s` vs `11.43 / 12.67 / 12.96 tok/s` warm exact `B=1`.*
<!-- README_FINAL_HE164_GSM100_END -->

---

## Honest Limitations

- **Near-lossless, not strictly identical to exact routing:** Pushing gravity past the Golden Knee (`grav = 1.25` on Qwen3.5) trades multi-step arithmetic accuracy for extra speed. Use `--profile exact` when you need zero routing perturbation.
- **Topic-switch PCIe latency:** Switching to a completely unrelated domain swaps VRAM experts over PCIe (~4 to 8 seconds on Turn 1; amortized across multi-turn conversations on the same topic).
- **Tight 64 GiB RAM margin on 397B:** Zero-SSD `Qwen3.5-397B` uses ~59.7 GiB of host RAM (57.5 GiB experts + 1.2 GiB MTP + 1.0 GiB embeddings). Close heavy background browser tabs before launching on 64 GiB systems.
- **Short-context GQA tuning:** Current `Qwen3.5` GQA kernels are optimized for short-to-medium contexts (up to 16K); long-context (64K to 128K) Qwen3.5 benchmarks are future work.

---

## Papers, Specs & Raw Receipts

- **Flagship Paper (397B + 320B + 7B Regime-Flip):** [paper/YogoSieveGravity_RegimeFlip_Paper.pdf](paper/YogoSieveGravity_RegimeFlip_Paper.pdf)
- **Prior Paper (320B Prompt Sieve + HTRQ):** [paper/YogoSieve_HTRQ_320B_Paper.pdf](paper/YogoSieve_HTRQ_320B_Paper.pdf)
- **Foundational Paper (95B YogoLattice + YogoEngine):** [paper/YogoLattice_YogoEngine_Paper.pdf](paper/YogoLattice_YogoEngine_Paper.pdf)
- **Web Explainer:** [https://yogolabs.io/research/regime-flip.html](https://yogolabs.io/research/regime-flip.html)
- **License:** MIT
