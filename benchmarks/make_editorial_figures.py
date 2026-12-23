"""Generate sleek, Swiss-editorial 300-DPI research figures matching Yogo Labs' exact design system:
Paper (#ffffff), Wash (#f6f7f9), Hairlines (#e3e5ea), Ink (#0d1016), and Yogo Sapphire (#3552d6).
"""
import os
import shutil
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle
import numpy as np

ART_DIR  = r"C:\Users\james\.gemini\antigravity-cli\brain\c5054fdc-1e9a-42a4-bdc0-5f4016b6d821"
SITE_DIR = r"C:\Users\james\Dev\YogoSite\public\research"
ENG_DIR  = r"C:\Users\james\Dev\YogoEngine\paper\figures"

# Exact Yogo Labs palette from styles.css
PAPER        = "#ffffff"
WASH         = "#f6f7f9"
LINE         = "#e3e5ea"
LINE_STRONG  = "#cfd3da"
INK          = "#0d1016"
INK_2        = "#4b515c"
INK_3        = "#868c98"
SAPPHIRE     = "#3552d6"
SAPPHIRE_MID = "#5c76e8"
SAPPHIRE_WSH = "#eef1fd"
TEAL         = "#0f766e"
TEAL_WSH     = "#edf7f6"
AMBER        = "#b45309"
AMBER_WSH    = "#fef6eb"
SLATE        = "#94a3b8"
SLATE_DARK   = "#64748b"

plt.rcParams.update({
    "figure.facecolor": PAPER,
    "axes.facecolor": PAPER,
    "axes.edgecolor": LINE_STRONG,
    "axes.linewidth": 0.9,
    "axes.labelcolor": INK,
    "xtick.color": INK_2,
    "ytick.color": INK_2,
    "text.color": INK,
    "grid.color": LINE,
    "grid.linewidth": 0.7,
    "font.family": "DejaVu Sans",
})


def save_all(fig, fname):
    p_art = os.path.join(ART_DIR, fname)
    fig.savefig(p_art, dpi=300, bbox_inches="tight", facecolor=PAPER)
    shutil.copy2(p_art, os.path.join(SITE_DIR, fname))
    shutil.copy2(p_art, os.path.join(ENG_DIR, fname))
    plt.close(fig)
    print(f"Saved {fname} -> art, site, engine")


def draw_badge(ax, x, y, text, bg, fg, w=None, h=0.048):
    if w is None:
        w = max(0.085, len(text) * 0.0082 + 0.022)
    box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.008",
                         facecolor=bg, edgecolor="none", zorder=4)
    ax.add_patch(box)
    ax.text(x + w / 2, y + h / 2, text, color=fg, fontsize=7.6, fontweight="bold",
            ha="center", va="center", zorder=5)


def make_fig1_architecture():
    fig, ax = plt.subplots(figsize=(14.5, 7.2), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Header (exact match to fig1_prompt_sieve_architecture.png)
    ax.text(0.015, 0.965, "YOGO LABS  |  RUNTIME ARCHITECTURE", color=SAPPHIRE,
            fontsize=9.5, fontweight="bold", ha="left", va="top")
    ax.text(0.015, 0.922, "Sieve-Gravity & The Regime-Flip: Zero-SSD 397B Speculative MoE Engine",
            color=INK, fontsize=17.5, fontweight="bold", ha="left", va="top")
    ax.text(0.015, 0.872,
            "Qwen3.5-397B-A17B (60 layers x 512 experts = 30,720 experts, top-10)  |  72.07 GiB P-G24 (1.50 bpw)  |  0.00 GiB SSD  |  0% Expert Drop",
            color=INK_2, fontsize=9.6, ha="left", va="top")

    # Stage headers + subtle hairlines
    stages = [
        (0.015, 0.255, "STAGE 1: 1.50 BPW COMPRESSION & SIEVE"),
        (0.285, 0.560, "STAGE 2: SELECTION-ONLY SIEVE-GRAVITY"),
        (0.590, 0.985, "STAGE 3: REGIME II PARALLEL VERIFY (B = 4)"),
    ]
    for x0, x1, title in stages:
        ax.text((x0 + x1) / 2, 0.815, title, color=INK_3, fontsize=8.5, fontweight="bold", ha="center", va="center")
        ax.plot([x0, x1], [0.793, 0.793], color=LINE, lw=1.2)

    # Box 1: Stage 1 (Wash)
    b1 = FancyBboxPatch((0.015, 0.19), 0.240, 0.575, boxstyle="round,pad=0.006,rounding_size=0.014",
                        facecolor=WASH, edgecolor=LINE_STRONG, lw=1.2, zorder=2)
    ax.add_patch(b1)
    draw_badge(ax, 0.032, 0.702, "ZERO-SSD FIT", INK, PAPER, w=0.105)
    ax.text(0.032, 0.665, "P-G24 + Prompt Sieve", color=INK, fontsize=12.0, fontweight="bold", va="top")
    lines1 = [
        ("Progressive Golay-24 (1.50 bpw):", True),
        ("Packs 30,720 experts from clean", False),
        ("MXFP4_MOE (221 GB -> 72.07 GiB).", False),
        ("Cos = 0.9052, SQNR = 7.21 dB.", False),
        ("", False),
        ("Zero-Training Prompt Sieve:", True),
        ("Scores prefill router activations", False),
        ("S = 0.70 H_hat + 0.30 P_hat", False),
        ("and swaps the top 6,224 experts", False),
        ("(20.3% cap) into VRAM over PCIe.", False),
        ("", False),
        ("0.00 GiB steady-state NVMe I/O.", True),
    ]
    yy = 0.618
    for txt, bold in lines1:
        if txt:
            ax.text(0.032, yy, txt, color=INK if bold else INK_2,
                    fontsize=8.6, fontweight="bold" if bold else "normal", va="top", zorder=4)
        yy -= 0.035

    # Box 2: Stage 2 (Sapphire Wash)
    b2 = FancyBboxPatch((0.285, 0.19), 0.275, 0.575, boxstyle="round,pad=0.006,rounding_size=0.014",
                        facecolor=SAPPHIRE_WSH, edgecolor=SAPPHIRE, lw=1.8, zorder=2)
    ax.add_patch(b2)
    draw_badge(ax, 0.303, 0.702, "0% EXPERT DROP", SAPPHIRE, PAPER, w=0.125)
    ax.text(0.303, 0.665, "Prompt-Sieved Sieve-Gravity", color=SAPPHIRE, fontsize=12.0, fontweight="bold", va="top")
    lines2 = [
        ("Selection-only VRAM tie-breaker:", True),
        ("s_sel(e) = z(e) + delta * I[e in VRAM]", False),
        ("Final weights 100% UNBIASED:", True),
        ("w(e) = Renorm( Softmax(z_raw) )", False),
        ("", False),
        ("Pre-softmax logit delta = +1.00", True),
        ("gives VRAM a 2.72x odds nudge on", False),
        ("flat top-10 ties, while strong cold", False),
        ("RAM specialists (>2.72x odds) still", False),
        ("break through at full 1.50 bpw.", False),
        ("", False),
        ("VRAM hits: 19.1% -> 90.5% (+4.5x)", True),
        ("Cold RAM misses cut by 8.52x", True),
    ]
    yy = 0.618
    for txt, bold in lines2:
        if txt:
            is_eq = "s_sel" in txt or "w(e)" in txt
            ax.text(0.303, yy, txt,
                    color=SAPPHIRE if "VRAM hits" in txt or "Cold RAM" in txt else (INK if bold or is_eq else INK_2),
                    fontsize=8.3 if is_eq else 8.6,
                    family="DejaVu Sans Mono" if is_eq else "DejaVu Sans",
                    fontweight="bold" if bold else "normal", va="top", zorder=4)
        yy -= 0.032

    # Box 3A: Stage 3 Top (GPU VRAM Branch)
    b3a = FancyBboxPatch((0.585, 0.495), 0.312, 0.270, boxstyle="round,pad=0.006,rounding_size=0.014",
                         facecolor=PAPER, edgecolor=SAPPHIRE, lw=1.6, zorder=2)
    ax.add_patch(b3a)
    draw_badge(ax, 0.600, 0.706, "FAST CUDA PATH  (86-91% HITS)", INK, PAPER, w=0.220)
    ax.text(0.600, 0.668, "GPU VRAM Branch (6,224 experts)", color=INK, fontsize=11.0, fontweight="bold", va="top")
    g_lines = [
        "GPU 0 (3080 Ti): 5.55 GiB dense + 1,691 Dyn (3.97 GiB)",
        "GPU 1 (3060): 4,533 Vault (10.63 GiB), Fused-3P dp4a",
        "60-layer CUDA Graphs + Native MTP (K=3, 90% acc)",
        "Exact Gated DeltaNet checkpoint & replay rollback",
    ]
    yy = 0.625
    for txt in g_lines:
        ax.text(0.600, yy, txt, color=INK_2, fontsize=8.1, va="top", zorder=4)
        yy -= 0.031

    # Box 3B: Stage 3 Bottom (Hidden CPU RAM Branch)
    b3b = FancyBboxPatch((0.585, 0.190), 0.312, 0.270, boxstyle="round,pad=0.006,rounding_size=0.014",
                         facecolor=TEAL_WSH, edgecolor=TEAL, lw=1.5, zorder=2)
    ax.add_patch(b3b)
    draw_badge(ax, 0.600, 0.402, "HIDDEN AVX2 PATH  (<10% MISSES)", TEAL, PAPER, w=0.235)
    ax.text(0.600, 0.364, "CPU RAM Specialists (24,496 exps)", color=TEAL, fontsize=11.0, fontweight="bold", va="top")
    c_lines = [
        "RAM Pool: 57.47 GiB P-G24 (0.00 GiB NVMe reads)",
        "Crosses ~85% boundary: <1-2 cold experts / layer",
        "Ryzen AVX2 hides behind GPU verify (T_cpu <= T_gpu)",
        "Full 3P (1.50 bpw) kept on all cold breakthroughs",
    ]
    yy = 0.321
    for txt in c_lines:
        ax.text(0.600, yy, txt, color=INK_2, fontsize=8.1, va="top", zorder=4)
        yy -= 0.031

    # Merge badge + Output (truly circular in aspect via Ellipse)
    from matplotlib.patches import Ellipse
    circ = Ellipse((0.946, 0.48), width=0.038, height=0.076, facecolor=INK, edgecolor="none", zorder=5)
    ax.add_patch(circ)
    ax.text(0.946, 0.48, "+", color=PAPER, fontsize=16, fontweight="bold", ha="center", va="center", zorder=6)
    ax.text(0.946, 0.375, "Regime II\nOutput\n40-53 tok/s", color=SAPPHIRE, fontsize=8.7, fontweight="bold",
            ha="center", va="top", linespacing=1.25)

    # Clean Arrows
    arr_kw = dict(arrowstyle="-|>,head_length=0.55,head_width=0.35", lw=2.0)
    ax.annotate("", xy=(0.283, 0.48), xytext=(0.258, 0.48), arrowprops=dict(color=SAPPHIRE, ls="--", **arr_kw))
    ax.annotate("", xy=(0.583, 0.63), xytext=(0.562, 0.54), arrowprops=dict(color=SAPPHIRE, **arr_kw))
    ax.annotate("", xy=(0.583, 0.33), xytext=(0.562, 0.42), arrowprops=dict(color=TEAL, **arr_kw))
    ax.annotate("", xy=(0.935, 0.520), xytext=(0.900, 0.61), arrowprops=dict(color=INK, connectionstyle="arc3,rad=-0.18", **arr_kw))
    ax.annotate("", xy=(0.935, 0.440), xytext=(0.900, 0.35), arrowprops=dict(color=TEAL, connectionstyle="arc3,rad=0.18", **arr_kw))

    # Bottom Regime-Flip callout ribbon
    rib = FancyBboxPatch((0.015, 0.065), 0.970, 0.082, boxstyle="round,pad=0.004,rounding_size=0.010",
                         facecolor=AMBER_WSH, edgecolor="#e6c39c", lw=1.1, zorder=2)
    ax.add_patch(rib)
    ax.text(0.030, 0.120, "THE REGIME-FLIP PHASE BOUNDARY (~85% VRAM HIT RATE):", color=AMBER,
            fontsize=8.5, fontweight="bold", va="center")
    ax.text(0.030, 0.089,
            "Below ~85% hits (Regime I), B=4 verify expands cold RAM 3-4x and stalls (0.74x on 320B prose). "
            "Above ~85% (Regime II), T_cpu hides behind T_gpu -> 5.2x-5.9x speedup.",
            color=INK_2, fontsize=8.3, va="center")

    # Subtle bottom footer
    ax.text(0.015, 0.022,
            "Hardware verified: RTX 3080 Ti 12 GiB (200W) + RTX 3060 12 GiB (120W) + Ryzen 7 5800X + 64 GiB DDR4  |  MIT Open Source",
            color=INK_3, fontsize=8.0, va="center")

    save_all(fig, "fig1_regime_flip_architecture.png")


def make_fig2_silicon(q35_pts=None):
    """2-panel Swiss editorial silicon benchmark chart.
    q35_pts: optional dict with final HE-164 + GSM8K-100 numbers when ready.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 6.0), dpi=300)
    fig.subplots_adjust(top=0.76, bottom=0.14, left=0.06, right=0.95, wspace=0.28)

    fig.text(0.06, 0.955, "YOGO LABS  |  LIVE SILICON BENCHMARKS", color=SAPPHIRE,
             fontsize=9.2, fontweight="bold", ha="left", va="top")
    fig.text(0.06, 0.915, "Qwen3.5-397B Regime-Flip Progression & Official OpenAI Public Benchmark Pareto",
             color=INK, fontsize=15.0, fontweight="bold", ha="left", va="top")
    fig.text(0.06, 0.870,
             "RTX 3080 Ti 12 GiB (200W) + RTX 3060 12 GiB (120W) + 64 GiB DDR4  |  1.50 bpw P-G24  |  0.00 GiB SSD  |  0% Expert Dropping",
             color=INK_2, fontsize=9.0, ha="left", va="top")

    # ---- PANEL A: Matched 4-Prompt Qwen3.5-397B Phase Diagram ----
    stages = [
        "Static\nDDR4\n(B=1)",
        "Prompt\nSieve\n(B=1)",
        "Regime I:\nMTP K=3\n(g=0.0)",
        "Sieve-\nGravity\n(B=1, g=1)",
        "Regime II:\nGolden Knee\n(g=1.0+MTP)",
        "Regime II:\nTurbo\n(g=1.5+MTP)",
    ]
    mean_tps = [7.69, 13.77, 16.95, 23.10, 40.05, 45.16]
    peak_tps = [8.66, 15.37, 17.31, 23.61, 45.55, 53.20]
    vram_hit = [19.1, 49.5, 44.2, 88.3, 85.5, 93.8]
    bar_cols = ["#d1d5db", "#cbd5e1", "#e5e7eb", "#93a8f4", SAPPHIRE, "#1e3a8a"]
    bar_edge = ["#9ca3af", "#94a3b8", AMBER, SAPPHIRE, SAPPHIRE, "#1e3a8a"]

    x = np.arange(len(stages))
    bars = ax1.bar(x, mean_tps, width=0.56, color=bar_cols, edgecolor=bar_edge, linewidth=1.2, zorder=3,
                   label="Matched 4-prompt mean (tok/s)")
    ax1.scatter(x[4:], peak_tps[4:], color=INK, s=46, marker="D", zorder=5, label="Peak prompt (tok/s)")

    for i, (b, mt, pt) in enumerate(zip(bars, mean_tps, peak_tps)):
        ax1.text(b.get_x() + b.get_width() / 2, mt + 0.9, f"{mt + 1e-6:.1f}",
                 ha="center", va="bottom", fontsize=8.8,
                 fontweight="bold" if i >= 4 else "normal",
                 color=SAPPHIRE if i == 4 else INK)
        if i >= 4:
            ax1.text(x[i], pt + 1.4, f"peak {pt + 1e-6:.1f}", ha="center", va="bottom",
                     fontsize=7.8, fontweight="bold", color=INK_2)

    ax1_r = ax1.twinx()
    ax1_r.plot(x, vram_hit, color=TEAL, marker="o", linewidth=2.0, markersize=5.8, zorder=4,
               label="Live VRAM hit % (20.3% cap)")
    ax1_r.axhline(20.3, color=TEAL, linestyle=":", linewidth=1.1, alpha=0.6)
    ax1_r.text(3.35, 16.0, "Physical VRAM cap: 20.3%", color=TEAL, fontsize=7.6, style="italic",
               bbox=dict(boxstyle="round,pad=0.2", facecolor=PAPER, edgecolor="none", alpha=0.85))
    ax1_r.set_ylim(0, 108)
    ax1_r.set_ylabel("Live Expert VRAM Hit Rate (%)", color=TEAL, fontsize=9.2, fontweight="bold")
    ax1_r.tick_params(axis="y", colors=TEAL, labelsize=8.5)
    ax1_r.spines["top"].set_visible(False)
    ax1_r.spines["right"].set_color(TEAL)
    ax1_r.spines["left"].set_visible(False)

    ax1.set_xticks(x)
    ax1.set_xticklabels(stages, fontsize=7.9)
    ax1.set_ylim(0, 62)
    ax1.set_ylabel("Decode Throughput (tokens / sec)", fontsize=9.2, fontweight="bold")
    ax1.set_title("A. Qwen3.5-397B Matched 4-Prompt Regime-Flip", fontsize=10.5, fontweight="bold", pad=10, loc="left")
    ax1.grid(axis="y", zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.7, frameon=True,
               facecolor=PAPER, edgecolor=LINE)

    # ---- PANEL B: Official OpenAI Public Benchmarks Pareto ----
    if q35_pts is None:
        q35_lbl = "Qwen3.5-397B (HE-164 + GSM-100)"
        pts_q35 = [
            (8.76,  89.39, "397B Exact Control (g=0.0)\nHE-164: 85.4% · GSM-100: 96.0%", SLATE_DARK, "o", 1.2, 3.0),
            (41.30, 84.47, "397B Golden Knee (g=1.0, K=3)\nHE-164: 80.5% · GSM-100: 91.0%\n41.3 tok/s (4.71x matched)", SAPPHIRE, "*", -13.5, -4.4),
        ]
        ymin, ymax = 74.5, 96.0
    else:
        q35_lbl = q35_pts["legend"]
        pts_q35 = q35_pts["pts"]
        ymin, ymax = q35_pts["ylim"]

    pts_glm = [
        (13.36, 89.00, "320B Exact Control (HE-50+GSM-50)\nHE 86% · GSM 92%", SLATE_DARK, "s", 1.2, -5.2),
        (35.49, 88.00, "320B Regime II (g=0.15, K=3)\nHE 80% · GSM 96% · 35.5 t/s", TEAL, "D", -5.5, 3.8),
    ]

    ax2.plot([p[0] for p in pts_q35], [p[1] for p in pts_q35], color=SAPPHIRE, linestyle="--", lw=1.8, zorder=2, label=q35_lbl)
    ax2.plot([p[0] for p in pts_glm], [p[1] for p in pts_glm], color=TEAL, linestyle=":", lw=1.8, zorder=2, label="GLM-5.3 320B (HE-50 + GSM-50)")

    for sp, acc, lbl, col, mk, dx, dy in pts_q35 + pts_glm:
        sz = 195 if mk == "*" else 68
        ax2.scatter([sp], [acc], color=col, s=sz, marker=mk, edgecolor=PAPER, linewidth=1.0, zorder=5)
        ax2.annotate(
            lbl, xy=(sp, acc), xytext=(sp + dx, acc + dy),
            fontsize=7.7, fontweight="bold" if mk in ("*", "D") else "normal",
            color=INK,
            arrowprops=dict(arrowstyle="->", color=col, lw=0.9, alpha=0.8),
            bbox=dict(boxstyle="round,pad=0.28", facecolor=SAPPHIRE_WSH if col == SAPPHIRE else (TEAL_WSH if col == TEAL else WASH),
                      edgecolor=col, lw=0.85),
            zorder=6,
        )

    ax2.axvline(24.65, color=INK_3, linestyle="-.", linewidth=1.1, alpha=0.7, zorder=2)
    ax2.annotate(
        "Single 12 GB GPU Proof:\n320B @ 24.65 tok/s Code (0 SSD)",
        xy=(24.65, ymin + 2.3), xytext=(28.8, ymin + 1.5),
        color=INK_2, fontsize=7.6, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=INK_3, lw=0.9),
        bbox=dict(boxstyle="round,pad=0.28", facecolor=WASH, edgecolor=LINE_STRONG, lw=0.9),
        zorder=6,
    )

    ax2.set_xlim(6, 51)
    ax2.set_ylim(ymin, ymax)
    ax2.set_xlabel("Sustained Decode Throughput (tokens / sec)", fontsize=9.2, fontweight="bold")
    ax2.set_ylabel("Combined Official HumanEval + GSM8K (%)", fontsize=9.2, fontweight="bold")
    ax2.set_title("B. Official OpenAI Speed vs Accuracy Pareto", fontsize=10.5, fontweight="bold", pad=10, loc="left")
    ax2.grid(True, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="lower left", fontsize=7.7, frameon=True, facecolor=PAPER, edgecolor=LINE)

    save_all(fig, "fig2_qwen35_397b_silicon.png")


def make_fig3_cross_arch():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.8), dpi=300)
    fig.subplots_adjust(top=0.76, bottom=0.15, left=0.06, right=0.96, wspace=0.24)

    fig.text(0.06, 0.955, "YOGO LABS  |  CROSS-ARCHITECTURE UNIVERSALITY", color=SAPPHIRE,
             fontsize=9.2, fontweight="bold", ha="left", va="top")
    fig.text(0.06, 0.915, "Verified Across Sigmoid 320B (Dual & Single 12 GB GPU) and Zero-Shared-Expert OLMoE 7B",
             color=INK, fontsize=14.6, fontweight="bold", ha="left", va="top")
    fig.text(0.06, 0.870,
             "Independent architectures confirm Regime I collapse, Regime II acceleration, and 0%-drop superiority over Static-Cache Gravity & RDTE",
             color=INK_2, fontsize=9.0, ha="left", va="top")

    # ---- PANEL A: GLM-5.3 320B Dual & Single 12 GB GPU ----
    cats = ["Static\nDDR4\n(2 GPU)", "Prompt\nSieve\n(2 GPU)", "Regime I\nMTP K=3\n(g=0.0)", "Regime II\nGolden\n(2 GPU)", "Single\n12 GB\n(1 GPU)"]
    code_v = [6.26, 12.42, 13.37, 37.38, 24.65]
    long_v = [6.25, 14.01, 10.41, 26.93, 18.62]
    x = np.arange(len(cats))
    w = 0.36
    b1 = ax1.bar(x - w / 2, code_v, width=w, color=SAPPHIRE, edgecolor=SAPPHIRE, label="Python Code (tok/s)", zorder=3)
    b2 = ax1.bar(x + w / 2, long_v, width=w, color="#cbd5e1", edgecolor=SLATE_DARK, label="Long 300-tok Prose (tok/s)", zorder=3)
    # Highlight Regime I collapse bar in muted amber
    b2[2].set_facecolor(AMBER_WSH)
    b2[2].set_edgecolor(AMBER)
    b2[2].set_linewidth(1.5)

    for b in b1:
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.7, f"{b.get_height():.1f}",
                 ha="center", va="bottom", fontsize=7.9, fontweight="bold", color=SAPPHIRE)
    for idx, b in enumerate(b2):
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.7, f"{b.get_height():.1f}",
                 ha="center", va="bottom", fontsize=7.9,
                 fontweight="bold" if idx == 2 else "normal",
                 color=AMBER if idx == 2 else INK_2)

    ax1.annotate("Regime I Collapse:\n0.74x slower than B=1!", xy=(2 + w / 2, 10.6), xytext=(1.55, 24.5),
                 fontsize=7.8, fontweight="bold", color=AMBER,
                 arrowprops=dict(arrowstyle="->", color=AMBER, lw=1.1),
                 bbox=dict(boxstyle="round,pad=0.25", facecolor=AMBER_WSH, edgecolor=AMBER, lw=0.85))
    ax1.annotate("5.97x vs Static\n(88/100 HE+GSM)", xy=(3 - w / 2, 37.5), xytext=(2.85, 42.2),
                 fontsize=7.7, fontweight="bold", color=SAPPHIRE, ha="center")

    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, fontsize=8.0)
    ax1.set_ylim(0, 47)
    ax1.set_ylabel("Decode Throughput (tokens / sec)", fontsize=9.2, fontweight="bold")
    ax1.set_title("A. GLM-5.3-Flash 320B (Sigmoid, 288 Exp, Zero SSD)", fontsize=10.5, fontweight="bold", pad=10, loc="left")
    ax1.grid(axis="y", zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper left", fontsize=7.8, frameon=True, facecolor=PAPER, edgecolor=LINE)

    # ---- PANEL B: OLMoE-1B-7B (Zero Shared Expert) WT2 PPL vs Cold-RAM % ----
    methods = [
        ("Exact Baseline\n(0% drop)", 60.6, 13.80, SLATE_DARK, "o", -13.0, 1.1),
        ("Static-Cache + Grav\n(TollRoute w/o Sieve)", 28.5, 15.53, AMBER, "s", 16.5, 1.8),
        ("Prompt-Sieve + RDTE\n(35.6% expert drop)", 13.1, 22.93, "#b91c1c", "X", 28.0, -0.6),
        ("Prompt-Sieve +\nSieve-Gravity (0.60)", 29.6, 14.39, SAPPHIRE, "D", 4.5, -1.9),
        ("Prompt-Sieve +\nSieve-Gravity (1.00)", 19.8, 15.70, TEAL, "*", -2.0, 2.3),
    ]
    # Connect Sieve-Gravity Pareto
    ax2.plot([60.6, 29.6, 19.8], [13.80, 14.39, 15.70], color=SAPPHIRE, ls="--", lw=1.7, zorder=2,
             label="Prompt-Sieved Sieve-Gravity (0% drop)")

    for lbl, cold, ppl, col, mk, dx, dy in methods:
        sz = 180 if mk == "*" else 80
        ax2.scatter([cold], [ppl], color=col, s=sz, marker=mk, edgecolor=PAPER, lw=1.0, zorder=5)
        ax2.annotate(
            f"{lbl}\nPPL {ppl:.2f}", xy=(cold, ppl), xytext=(cold + dx, ppl + dy),
            fontsize=7.6, fontweight="bold" if col in (SAPPHIRE, TEAL, "#b91c1c") else "normal",
            color=INK,
            arrowprops=dict(arrowstyle="->", color=col, lw=0.9),
            bbox=dict(boxstyle="round,pad=0.25",
                      facecolor=SAPPHIRE_WSH if col == SAPPHIRE else (TEAL_WSH if col == TEAL else WASH),
                      edgecolor=col, lw=0.85),
            zorder=6,
        )

    ax2.text(28.0, 19.8, "-7.23 PPL better\nthan RDTE drop!", color=TEAL, fontsize=8.0, fontweight="bold")
    ax2.set_xlim(6, 68)
    ax2.set_ylim(11.8, 25.0)
    ax2.invert_xaxis()  # Lower cold % (faster) to the right!
    ax2.set_xlabel("Cold RAM Expert Calls (%)  [Lower = Faster ->]", fontsize=9.2, fontweight="bold")
    ax2.set_ylabel("WikiText-2 Perplexity  [Lower = Better]", fontsize=9.2, fontweight="bold")
    ax2.set_title("B. OLMoE-1B-7B (Softmax, Zero Shared Expert, 25% VRAM)", fontsize=10.5, fontweight="bold", pad=10, loc="left")
    ax2.grid(True, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper left", fontsize=7.8, frameon=True, facecolor=PAPER, edgecolor=LINE)

    save_all(fig, "fig3_regime_boundary_cross_arch.png")


if __name__ == "__main__":
    make_fig1_architecture()
    make_fig2_silicon()
    make_fig3_cross_arch()
