import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ENG_FIGS = r"C:\Users\james\Dev\YogoEngine\paper\figures"
ARX_FIGS = r"C:\Users\james\Dev\YogoEngine\paper\arxiv_regime_flip\figures"
os.makedirs(ENG_FIGS, exist_ok=True)
os.makedirs(ARX_FIGS, exist_ok=True)

# Exact INTELLECT-4 / NeurIPS academic figure styling:
# Pure white paper, whisper-thin slate axes, charcoal baselines, ONE signature Yogo Sapphire accent.
PAPER = "#ffffff"
WASH = "#f7f8fa"
INK = "#14171f"
INK_2 = "#4b5262"
INK_3 = "#7a8294"
LINE = "#dfe3ec"
SAPPHIRE = "#3552d6"
SAPPHIRE_FILL = "#eef1fd"
SLATE_BAR = "#c8cfd9"
AMBER = "#b45309"

plt.rcParams.update({
    "figure.facecolor": PAPER,
    "axes.facecolor": PAPER,
    "savefig.facecolor": PAPER,
    "text.color": INK,
    "axes.edgecolor": "#c5cbd6",
    "axes.linewidth": 0.85,
    "axes.labelcolor": INK_2,
    "xtick.color": INK_2,
    "ytick.color": INK_2,
    "grid.color": "#ebedf2",
    "grid.linewidth": 0.65,
    "font.family": "DejaVu Sans",
})


def save_both(fig, name):
    for d in (ENG_FIGS, ARX_FIGS):
        fig.savefig(os.path.join(d, name), dpi=300, bbox_inches="tight", pad_inches=0.06, facecolor=PAPER)
    plt.close(fig)
    print("Saved academic figure:", name)


def make_acad_fig1_cover_pareto():
    """Page-1 INTELLECT-4-style 3-panel summary figure (zero banners, crisp academic monospace/sans)."""
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(11.2, 3.25), dpi=300)
    fig.subplots_adjust(wspace=0.32, top=0.82, bottom=0.19, left=0.065, right=0.985)

    # Top centered compact legend (just like INTELLECT-4 Figure 1!)
    fig.text(0.22, 0.945, "◆", color=SAPPHIRE, fontsize=9.5, ha="center", va="center")
    fig.text(0.232, 0.945, "Regime II (Sieve-Gravity + MTP)", color=SAPPHIRE, fontsize=8.3, fontweight="bold", ha="left", va="center")
    fig.text(0.50, 0.945, "●", color=INK_2, fontsize=8.5, ha="center", va="center")
    fig.text(0.512, 0.945, "Exact / Static / Regime I Baselines", color=INK_2, fontsize=8.3, ha="left", va="center")
    fig.text(0.77, 0.945, "--", color=SAPPHIRE, fontsize=9.5, family="DejaVu Sans Mono", ha="center", va="center")
    fig.text(0.785, 0.945, "Pareto / Phase Boundary", color=INK_2, fontsize=8.3, ha="left", va="center")

    # Panel 1: 397B Phase Transition (Speed vs VRAM Hit Rate)
    ax1.grid(True, linestyle="--", alpha=0.75, zorder=0)
    ax1.axvline(85.0, color=SAPPHIRE, linestyle="--", linewidth=0.9, alpha=0.55, zorder=1)
    bx = [19.1, 49.5, 44.2, 88.3]
    by = [7.69, 13.77, 16.95, 23.10]
    ax1.plot([19.1, 49.5, 88.3, 89.8, 93.8], [7.69, 13.77, 23.10, 41.30, 45.16],
             color="#9aa8e8", linestyle="-", linewidth=1.3, zorder=2)
    ax1.scatter(bx, by, color=INK_2, s=26, zorder=4)
    ax1.scatter([89.8, 93.8], [41.30, 45.16], color=SAPPHIRE, marker="D", s=40, zorder=5)
    ax1.scatter([93.8], [53.20], facecolor=PAPER, edgecolor=SAPPHIRE, marker="D", s=34, linewidth=1.2, zorder=5)

    ax1.text(20.5, 9.8, "Static\n7.7 t/s", fontsize=7.2, color=INK_2)
    ax1.text(44.2, 19.6, "Regime I MTP\n17.0 t/s", fontsize=7.0, color=INK_2, ha="center")
    ax1.text(83.2, 41.3, "Golden Knee\n41.3 t/s", fontsize=7.5, fontweight="bold", color=SAPPHIRE, ha="right", va="center")
    ax1.text(83.2, 53.2, "Peak 53.2", fontsize=7.2, fontweight="bold", color=SAPPHIRE, ha="right", va="center")
    ax1.text(86.4, 56.5, "h*≈85%", fontsize=6.9, color=SAPPHIRE, family="DejaVu Sans Mono", ha="left")

    ax1.set_title("Qwen3.5-397B Phase Flip", fontsize=9.0, fontweight="bold", pad=7)
    ax1.set_xlabel("Live VRAM hit rate (%)", fontsize=8.0)
    ax1.set_ylabel("Decode throughput (tok/s)", fontsize=8.0)
    ax1.set_xlim(12, 101)
    ax1.set_ylim(0, 59)

    # Panel 2: Full Paired Official HumanEval-164 + GSM8K-100 Pareto
    ax2.grid(True, linestyle="--", alpha=0.75, zorder=0)
    ax2.plot([8.76, 41.30], [89.39, 84.47], color=SAPPHIRE, linestyle="--", linewidth=1.2, zorder=2)
    ax2.plot([13.36, 35.49], [89.00, 88.00], color=INK_3, linestyle=":", linewidth=1.1, zorder=2)
    ax2.scatter([8.76, 13.36], [89.39, 89.00], color=INK_2, s=30, zorder=4)
    ax2.scatter([41.30, 35.49], [84.47, 88.00], color=SAPPHIRE, marker="D", s=40, zorder=5)

    ax2.text(9.4, 90.4, "397B Exact\n89.4% (8.8 t/s)", fontsize=7.1, color=INK_2, va="bottom")
    ax2.text(14.0, 86.8, "320B Exact\n89.0%", fontsize=7.0, color=INK_3, va="top")
    ax2.text(35.49, 89.2, "320B Reg. II\n88.0% @ 35.5", fontsize=7.1, color=SAPPHIRE, ha="center", va="bottom")
    ax2.text(41.30, 82.8, "397B Golden Knee\n84.5% @ 41.3 t/s", fontsize=7.3, fontweight="bold", color=SAPPHIRE, ha="center", va="top")

    ax2.set_title("HumanEval + GSM8K Pareto", fontsize=9.0, fontweight="bold", pad=7)
    ax2.set_xlabel("Sustained decode (tok/s)", fontsize=8.0)
    ax2.set_ylabel("Combined pass rate (%)", fontsize=8.0)
    ax2.set_xlim(5, 48)
    ax2.set_ylim(78.5, 94.8)

    # Panel 3: Cross-Architecture Speedups (397B Dual, 320B Dual, 320B Single 12 GB GPU)
    ax3.grid(axis="x", linestyle="--", alpha=0.75, zorder=0)
    labels = ["320B 1×12 GB\nCode", "320B 2×12 GB\nLong Prose", "320B 2×12 GB\nCode", "397B 2×12 GB\nFull Suite", "397B 2×12 GB\nTurbo Mean"]
    base_v = [7.66, 6.25, 6.26, 8.76, 7.69]
    fast_v = [24.65, 26.93, 37.38, 41.30, 45.16]
    y = np.arange(len(labels))
    ax3.barh(y - 0.17, base_v, height=0.31, color=SLATE_BAR, zorder=3)
    ax3.barh(y + 0.17, fast_v, height=0.31, color=SAPPHIRE, zorder=3)
    for i, (bv, fv) in enumerate(zip(base_v, fast_v)):
        ax3.text(fv + 0.9, i + 0.17, f"{fv+1e-6:.1f} ({fv/bv:.1f}×)", va="center", ha="left",
                 fontsize=7.1, fontweight="bold", color=SAPPHIRE)
    ax3.set_yticks(y)
    ax3.set_yticklabels(labels, fontsize=7.1)
    ax3.set_xlim(0, 62)
    ax3.set_xlabel("Decode throughput (tok/s)", fontsize=8.0)
    ax3.set_title("Cross-Hardware Speedup", fontsize=9.0, fontweight="bold", pad=7)

    for ax in (ax1, ax2, ax3):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(labelsize=7.5)

    save_both(fig, "acad_fig1_cover_pareto.png")


def make_acad_fig2_architecture():
    """Minimal INTELLECT-4-style clean vector-look system diagram (white paper, hairlines, sapphire accent)."""
    fig, ax = plt.subplots(figsize=(11.2, 3.65), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    def box(x, y, w, h, tag, title, lines, accent=False):
        fc = SAPPHIRE_FILL if accent else WASH
        ec = SAPPHIRE if accent else "#cfd5e0"
        lw = 1.35 if accent else 0.95
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.012",
                           facecolor=fc, edgecolor=ec, linewidth=lw, zorder=2)
        ax.add_patch(p)
        if h > 0.5:
            ax.text(x + 0.014, y + h - 0.055, tag, color=SAPPHIRE if accent else INK_3,
                    fontsize=7.0, family="DejaVu Sans Mono", fontweight="bold", va="top")
            ax.text(x + 0.014, y + h - 0.125, title, color=SAPPHIRE if accent else INK,
                    fontsize=9.2, fontweight="bold", va="top")
            yy = y + h - 0.220
            step = 0.095
        else:
            ax.text(x + 0.014, y + h - 0.036, tag, color=SAPPHIRE if accent else INK_3,
                    fontsize=6.8, family="DejaVu Sans Mono", fontweight="bold", va="top")
            ax.text(x + 0.014, y + h - 0.092, title, color=SAPPHIRE if accent else INK,
                    fontsize=8.9, fontweight="bold", va="top")
            yy = y + h - 0.165
            step = 0.062
        for ln in lines:
            is_mono = ln.startswith("s_sel") or ln.startswith("w(e)") or ln.startswith("S =")
            ax.text(x + 0.014, yy, ln, color=INK if is_mono else INK_2,
                    fontsize=7.3 if is_mono else 7.45,
                    family="DejaVu Sans Mono" if is_mono else "DejaVu Sans", va="top")
            yy -= step

    # Stage 1
    box(0.01, 0.16, 0.24, 0.76, "01 STORAGE & PREFILL", "P-G24 + Prompt Sieve", [
        "30,720 experts -> 72.07 GiB",
        "1.50 bpw Golay-24 (0.00 SSD)",
        "S = 0.70 H_hat + 0.30 P_hat",
        "1-to-1 PCIe carve (3.6-4.4 s)",
        "6,224 VRAM · 24,496 RAM",
    ], accent=False)

    # Stage 2
    box(0.285, 0.16, 0.28, 0.76, "02 ROUTER TIE-BREAKER", "Sieve-Gravity (0% Drop)", [
        "Selection-only VRAM bias:",
        "s_sel(e) = z(e) + d*I[e in V]",
        "100% unbiased final weights:",
        "w(e) = Renorm(Softmax(z_raw))",
        "Hits: 19.1% -> 89.8% (+4.7×)",
    ], accent=True)

    # Stage 3A GPU
    box(0.60, 0.56, 0.295, 0.36, "03A GPU VRAM (86-91% HITS)", "Parallel Verify (B = 4)", [
        "3080 Ti dense + Dyn · 3060 Vault",
        "Fused-3P INT8 dp4a (2.11× faster)",
        "60-layer CUDA Graphs + MTP K=3",
    ], accent=True)

    # Stage 3B CPU
    box(0.60, 0.16, 0.295, 0.35, "03B HOST RAM (<10% MISSES)", "Hidden AVX2 Specialists", [
        "57.47 GiB DDR4 (0% NVMe I/O)",
        "U_cold(4) < 1-2 experts / layer",
        "T_cpu <= T_gpu behind verify",
    ], accent=False)

    # Merge circle
    from matplotlib.patches import Ellipse
    ax.add_patch(Ellipse((0.952, 0.54), 0.044, 0.125, facecolor=INK, edgecolor="none", zorder=4))
    ax.text(0.952, 0.54, "+", color=PAPER, fontsize=14, fontweight="bold", ha="center", va="center", zorder=5)
    ax.text(0.952, 0.39, "Regime II\n41.3-53.2\ntok/s", color=SAPPHIRE, fontsize=8.0, fontweight="bold", ha="center", va="top")

    # Arrows
    kw = dict(arrowstyle="-|>,head_length=0.45,head_width=0.28", lw=1.35)
    ax.annotate("", xy=(0.283, 0.54), xytext=(0.252, 0.54), arrowprops=dict(color=INK_2, **kw))
    ax.annotate("", xy=(0.598, 0.72), xytext=(0.567, 0.60), arrowprops=dict(color=SAPPHIRE, **kw))
    ax.annotate("", xy=(0.598, 0.34), xytext=(0.567, 0.48), arrowprops=dict(color=INK_2, **kw))
    ax.annotate("", xy=(0.930, 0.57), xytext=(0.897, 0.72), arrowprops=dict(color=SAPPHIRE, connectionstyle="arc3,rad=-0.16", **kw))
    ax.annotate("", xy=(0.930, 0.51), xytext=(0.897, 0.34), arrowprops=dict(color=INK_2, connectionstyle="arc3,rad=0.16", **kw))

    # Subtle bottom phase-boundary bar
    ax.text(0.50, 0.055,
            "Phase boundary h* ≈ 85%: below h* (Regime I), B=4 verification multiplies cold RAM fetches 3-4× and stalls; above h* (Regime II), host work hides behind GPU compute.",
            color=INK_2, fontsize=7.6, ha="center", va="center", style="italic")

    save_both(fig, "acad_fig2_architecture.png")


def make_acad_fig3_phase_sweep():
    """Clean academic 2-panel Qwen3.5-397B matched 4-prompt progression + kernel ablation."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 3.55), dpi=300)
    fig.subplots_adjust(wspace=0.52, top=0.88, bottom=0.22, left=0.060, right=0.970)

    stages = ["Static\nDDR4", "Prompt\nSieve", "Reg. I\nMTP", "Sieve-\nGrav", "Golden\nKnee", "Turbo\ng=1.5", "Prot-2\ng=2.0"]
    means = [7.69, 13.77, 16.95, 23.10, 40.05, 45.16, 44.24]
    hits = [19.1, 49.5, 44.2, 88.3, 85.5, 93.8, 88.8]
    cols = [SLATE_BAR, SLATE_BAR, "#e5e7eb", "#9db0f2", SAPPHIRE, "#1e3a8a", "#4e6cf0"]
    x = np.arange(len(stages))

    ax1.grid(axis="y", linestyle="--", alpha=0.75, zorder=0)
    bars = ax1.bar(x, means, width=0.56, color=cols, edgecolor=INK_3, linewidth=0.5, zorder=3)
    for i, (b, v) in enumerate(zip(bars, means)):
        ax1.text(b.get_x() + b.get_width()/2, v + 0.9, f"{v+1e-6:.1f}", ha="center", va="bottom",
                 fontsize=7.3, fontweight="bold" if i >= 4 else "normal",
                 color=SAPPHIRE if i == 4 else INK)
    ax1_r = ax1.twinx()
    ax1_r.plot(x, hits, color=INK, marker="o", linewidth=1.35, markersize=4.0, zorder=5, label="VRAM hit %")
    ax1_r.axhline(85.0, color=SAPPHIRE, linestyle=":", linewidth=0.9, alpha=0.7)
    ax1_r.set_ylim(0, 108)
    ax1_r.set_ylabel("Live VRAM hit rate (%)", fontsize=8.0, color=INK)
    ax1_r.tick_params(labelsize=7.4, colors=INK)
    ax1_r.spines["top"].set_visible(False)

    ax1.set_xticks(x)
    ax1.set_xticklabels(stages, fontsize=7.2)
    ax1.set_ylim(0, 66)
    ax1.set_ylabel("Matched 4-prompt mean (tok/s)", fontsize=8.0)
    ax1.set_title("(a) Qwen3.5-397B 9-Config Progression", fontsize=8.8, fontweight="bold", pad=7)
    ax1.spines["top"].set_visible(False)
    ax1.tick_params(labelsize=7.4)

    # Panel B: RTX 3060 Fused-3P INT8 dp4a vs LUTs & TensorCores (Negative Law #3)
    ax2.grid(axis="x", linestyle="--", alpha=0.75, zorder=0)
    k_lbls = [
        "Four-Russians 6-bit\nSMEM LUT",
        "Direct Bit-Extract\nScalar Baseline",
        "INT8 TensorCore\nmma.sync.m16n8k32",
        "Four-Russians 4-bit\nSMEM LUT",
        "Fused-3P INT8\ndp4a (Ours)",
    ]
    k_ms = [46.8, 36.59, 33.6, 30.2, 17.31]
    k_cols = [SLATE_BAR, SLATE_BAR, SLATE_BAR, SLATE_BAR, SAPPHIRE]
    yk = np.arange(len(k_lbls))
    ax2.barh(yk, k_ms, height=0.52, color=k_cols, edgecolor=INK_3, linewidth=0.5, zorder=3)
    for i, ms in enumerate(k_ms):
        suf = "  (2.11×, bit-exact)" if i == 4 else ""
        ax2.text(ms + 0.8, i, f"{ms:.2f} ms{suf}" if i in (1, 4) else f"{ms:.1f} ms",
                 va="center", ha="left", fontsize=7.3,
                 fontweight="bold" if i == 4 else "normal",
                 color=SAPPHIRE if i == 4 else INK_2)
    ax2.set_yticks(yk)
    ax2.set_yticklabels(k_lbls, fontsize=7.3)
    ax2.set_xlim(0, 62)
    ax2.set_xlabel("42-layer B=4 Vault latency on RTX 3060 (ms, lower is better)", fontsize=8.0)
    ax2.set_title("(b) P-G24 Kernel Ablation (Negative Law 3)", fontsize=8.8, fontweight="bold", pad=7)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.tick_params(labelsize=7.4)

    save_both(fig, "acad_fig3_phase_and_kernel.png")


def make_acad_fig4_cross_arch():
    """Clean academic 2-panel cross-architecture proof: 320B Regime I -> II + OLMoE 7B PPL."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 3.45), dpi=300)
    fig.subplots_adjust(wspace=0.28, top=0.88, bottom=0.20, left=0.065, right=0.98)

    # Panel A: GLM-5.3 320B Dual & Single 12GB
    cats = ["Static\n(2 GPU)", "Prompt\nSieve", "Reg. I\nMTP g=0", "Reg. II\n(2 GPU)", "Single 12G\n(1 GPU)"]
    code = [6.26, 12.42, 13.37, 37.38, 24.65]
    prose = [6.25, 14.01, 10.41, 26.93, 18.62]
    x = np.arange(len(cats))
    w = 0.35
    ax1.grid(axis="y", linestyle="--", alpha=0.75, zorder=0)
    b1 = ax1.bar(x - w/2, code, width=w, color=SAPPHIRE, label="Code (tok/s)", zorder=3)
    b2 = ax1.bar(x + w/2, prose, width=w, color=SLATE_BAR, label="Long 300-tok prose", zorder=3)
    b2[2].set_color("#d97706")  # highlight 0.74x Regime I collapse cleanly

    for b, v in zip(b1, code):
        ax1.text(b.get_x() + b.get_width()/2, v + 0.7, f"{v+1e-6:.1f}", ha="center", va="bottom", fontsize=7.0, color=INK)
    for i, (b, v) in enumerate(zip(b2, prose)):
        ax1.text(b.get_x() + b.get_width()/2, v + 0.7, f"{v+1e-6:.1f}", ha="center", va="bottom", fontsize=7.0,
                 color=AMBER if i == 2 else INK_2, fontweight="bold" if i == 2 else "normal")
    ax1.annotate("0.74× collapse", xy=(2 + w/2, 13.8), xytext=(2.0, 23.0),
                 fontsize=7.2, fontweight="bold", color=AMBER, ha="center",
                 arrowprops=dict(arrowstyle="->", color=AMBER, lw=0.9))

    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, fontsize=7.3)
    ax1.set_ylim(0, 44)
    ax1.set_ylabel("Decode throughput (tok/s)", fontsize=8.0)
    ax1.set_title("(a) GLM-5.3-Flash 320B (Sigmoid, 288 Experts)", fontsize=8.8, fontweight="bold", pad=7)
    ax1.legend(loc="upper left", fontsize=7.3, frameon=True, facecolor=PAPER, edgecolor=LINE)

    # Panel B: OLMoE-1B-7B WikiText-2 PPL vs Cold RAM Calls
    ax2.grid(True, linestyle="--", alpha=0.75, zorder=0)
    # Prompt-Sieved Sieve-Gravity (0% drop): Exact (50.6% cold, 13.85) -> g=0.60 (29.6% cold, 14.39) -> g=1.00 (19.8% cold, 15.70)
    sg_x = [50.6, 29.6, 19.8]
    sg_y = [13.85, 14.39, 15.70]
    ax2.plot(sg_x, sg_y, color=SAPPHIRE, marker="D", markersize=5.2, linewidth=1.6, zorder=4, label="Prompt-Sieved Sieve-Gravity (0% drop)")
    ax2.scatter([28.5], [15.53], color=INK_2, marker="s", s=38, zorder=5, label="Static-Cache Gravity (no Sieve)")
    ax2.scatter([14.0], [22.93], color=AMBER, marker="X", s=54, zorder=5, label="RDTE Expert Drop (35.6% dropped)")

    ax2.text(50.6, 13.2, "Exact\n13.85", fontsize=7.0, color=INK_2, ha="center", va="top")
    ax2.text(29.6, 13.4, "g=0.60\n14.39", fontsize=7.2, fontweight="bold", color=SAPPHIRE, ha="center", va="top")
    ax2.text(18.6, 15.6, "g=1.00\n15.70", fontsize=7.2, fontweight="bold", color=SAPPHIRE, ha="left", va="center")
    ax2.text(30.4, 16.5, "Static-Cache\n15.53 (+1.14)", fontsize=7.0, color=INK_2, ha="right", va="bottom")
    ax2.text(16.0, 22.8, "RDTE drop\n22.93 (+7.23)", fontsize=7.1, fontweight="bold", color=AMBER, ha="right", va="center")

    ax2.set_xlim(56, 8)  # inverted: lower cold RAM calls -> faster on right
    ax2.set_ylim(11.8, 25.0)
    ax2.set_xlabel("Cold RAM expert calls (%, right is faster)", fontsize=8.0)
    ax2.set_ylabel("WikiText-2 perplexity (lower is better)", fontsize=8.0)
    ax2.set_title("(b) OLMoE-1B-7B (Softmax, Zero Shared Expert)", fontsize=8.8, fontweight="bold", pad=7)
    ax2.legend(loc="upper left", fontsize=7.0, frameon=True, facecolor=PAPER, edgecolor=LINE)

    for ax in (ax1, ax2):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(labelsize=7.4)

    save_both(fig, "acad_fig4_cross_arch.png")


if __name__ == "__main__":
    make_acad_fig1_cover_pareto()
    make_acad_fig2_architecture()
    make_acad_fig3_phase_sweep()
    make_acad_fig4_cross_arch()
