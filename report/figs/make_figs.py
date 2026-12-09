"""Figures for the final report. Run: python make_figs.py  (writes PDFs next to this file).

Sources (all on master):
  results/ext/target8b/e2e/*.jsonl      end-to-end ms per token, fused C decoder, 16 threads
  results/ext/target8b/scores/*.json    acceptance on testbig (128 sequences), converted drafters
  results/ext/target8b/train/*.json     acceptance after table training
  results/ext/e2e_c17/*.jsonl           larger targets, C decode loop, 8 threads (supplement)
Values are copied here so the script runs without the result files.
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "STIXGeneral"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
    "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "lines.linewidth": 1.2,
    "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "savefig.dpi": 300,
})
BLUE, GREY, LIGHT, DARK, ORANGE = "#0072B2", "#8c8c8c", "#cfcfcf", "#333333", "#D55E00"


def save(fig, name):
    fig.savefig(os.path.join(HERE, name), bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


# ---------------------------------------------------------------- Fig. 1b: end-to-end time per token
# Same job (e2e3_q8_l2k32_t16.jsonl), three interleaved rounds. "other" = the same configuration in the
# other four timing jobs (e2e3_c8_l2k16, e2e3_col, e2e3_q8_l2k16, e2e3_q8_l2k64 last three rounds).
E2E = [
    ("Qwen3-8B alone", [98.9, 92.5, 106.7], [109.7, 104.0, 95.8, 92.4, 118.7, 109.6, 106.3, 107.2, 93.2, 97.8, 95.9], LIGHT),
    ("+ dense drafter\n(16-bit weights)", [68.0, 80.7, 66.1], [66.2, 72.9, 66.5, 69.3, 68.1, 67.6, 77.1, 73.1, 73.7, 70.8, 65.9], GREY),
    ("+ GLUT drafter\n(lookup tables)", [66.2, 58.6, 60.2], [], BLUE),
]


def fig_e2e():
    fig, ax = plt.subplots(figsize=(2.75, 1.6))
    base = np.mean(E2E[0][1])
    for i, (name, rounds, other, col) in enumerate(E2E):
        y = len(E2E) - 1 - i
        m = np.mean(rounds)
        ax.barh(y, m, height=0.56, color=col, edgecolor="none", zorder=1)
        if other:
            ax.scatter(other, np.full(len(other), y - 0.17), s=5, color="white", edgecolor=DARK, linewidth=0.4, zorder=3)
        ax.scatter(rounds, np.full(3, y + 0.12), s=9, color=DARK, linewidth=0, zorder=4)
        lab = f"{m:.1f} ms" + ("" if i == 0 else f"  ({base / m:.2f}$\\times$)")
        ax.text(128, y, lab, va="center", ha="left", fontsize=8, color=BLUE if i == 2 else DARK,
                fontweight="bold" if i == 2 else "normal")
    ax.set_yticks(range(len(E2E)))
    ax.set_yticklabels([e[0] for e in E2E][::-1])
    ax.set_xlim(0, 176)
    ax.set_xticks([0, 25, 50, 75, 100, 125])
    ax.set_xlabel("Time per generated token (ms)", x=0.36)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.spines["bottom"].set_bounds(0, 125)
    save(fig, "fig_e2e.pdf")


# ---------------------------------------------------------------- Fig. 2: acceptance vs prototypes per chunk
# (alpha, lo, hi) on testbig against Qwen3-8B.
SHAPE = {
    4: {"conv": {16: (0.3685, 0.3622, 0.3746), 32: (0.3835, 0.3710, 0.3955), 64: (0.4174, 0.4067, 0.4269)},
        "train": {16: (0.4025, 0.3957, 0.4094)}},
    2: {"conv": {16: (0.4727, 0.4648, 0.4798), 32: (0.5202, 0.5130, 0.5263), 64: (0.5549, 0.5497, 0.5604)},
        "train": {16: (0.5014, 0.4944, 0.5079), 32: (0.5376, 0.5310, 0.5441), 64: (0.5563, 0.5506, 0.5620)}},
}
DENSE, DENSE_FT = 0.5584, 0.6282


def fig_shape():
    fig, ax = plt.subplots(figsize=(3.4, 1.8))
    xs = {16: 0, 32: 1, 64: 2}
    ax.axhline(DENSE_FT, color=GREY, lw=0.8, ls=(0, (1, 1.5)), zorder=1)
    ax.axhline(DENSE, color=DARK, lw=0.8, ls=(0, (4, 2)), zorder=1)
    ax.text(2.42, DENSE_FT - 0.007, "dense, fine-tuned (source of the tables)", ha="right", va="top", fontsize=7, color=GREY)
    ax.text(-0.38, DENSE + 0.006, "dense, as released", ha="left", va="bottom", fontsize=7, color=DARK)
    for L, col, mk in ((2, BLUE, "o"), (4, ORANGE, "s")):
        c = SHAPE[L]["conv"]; t = SHAPE[L]["train"]
        kx = [xs[k] for k in c]
        ax.plot(kx, [c[k][0] for k in c], color=col, lw=1.0, zorder=2)
        for k, (a, lo, hi) in c.items():
            ax.errorbar(xs[k], a, yerr=[[a - lo], [hi - a]], color=col, lw=0.8, capsize=1.5, zorder=2)
            ax.scatter(xs[k], a, s=22, marker=mk, facecolor="white", edgecolor=col, linewidth=1.0, zorder=3)
        for k, (a, lo, hi) in t.items():
            ax.errorbar(xs[k] + 0.1, a, yerr=[[a - lo], [hi - a]], color=col, lw=0.8, capsize=1.5, zorder=2)
            ax.scatter(xs[k] + 0.1, a, s=22, marker=mk, color=col, zorder=3)
    ax.text(1.45, 0.522, "$L=2$: reads 0.26–0.29$\\times$", color=BLUE, fontsize=7.5, rotation=15, ha="center", va="top")
    ax.text(0.95, 0.366, "$L=4$: reads 0.14–0.17$\\times$", color=ORANGE, fontsize=7.5, rotation=5, ha="center", va="top")
    # marker legend
    ax.scatter([-0.3], [0.682], s=22, marker="o", facecolor="white", edgecolor=DARK, linewidth=1.0)
    ax.text(-0.2, 0.682, "after conversion", fontsize=7, va="center")
    ax.scatter([0.72], [0.682], s=22, marker="o", color=DARK)
    ax.text(0.82, 0.682, "after table training", fontsize=7, va="center")
    ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["16", "32", "64"])
    ax.set_xlim(-0.42, 2.45); ax.set_ylim(0.32, 0.70)
    ax.set_yticks([0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65])
    ax.set_xlabel("Prototypes per chunk, $K$  (table storage grows with $K$; bytes read do not)")
    ax.set_ylabel("Acceptance rate $\\alpha$ vs. Qwen3-8B")
    save(fig, "fig_shape.pdf")


# ---------------------------------------------------------------- Supplement: every timing round
ROUNDS = [  # (label, [ms per token for each round], color)
    ("Qwen3-8B alone", E2E[0][1] + E2E[0][2], GREY),
    ("Dense, $\\gamma=3$ (always first in its process)", [71.5, 78.7, 75.1, 71.0, 80.1, 72.2, 82.0, 77.3, 82.0, 77.7, 73.1, 80.9, 85.8, 76.8], GREY),
    ("Dense, $\\gamma=4$", E2E[1][1] + E2E[1][2], DARK),
    ("GLUT $L4\\,K16$, $\\gamma=3$", [81.9, 70.7, 85.7, 72.9, 85.6, 72.3, 71.4, 71.5, 70.2, 69.7, 70.8, 71.2, 86.6, 89.1], ORANGE),
    ("GLUT $L2\\,K16$, $\\gamma=3$", [67.6, 77.2, 66.0], BLUE),
    ("GLUT $L2\\,K32$, $\\gamma=2$ (first)", [75.9, 80.6, 80.4], LIGHT),
    ("GLUT $L2\\,K32$, $\\gamma=3$", [66.2, 58.6, 60.2], BLUE),
    ("GLUT $L2\\,K32$, $\\gamma=4$", [64.3, 68.7, 77.7], BLUE),
    ("GLUT $L2\\,K64$, $\\gamma=2$ (first)", [77.8, 78.0, 82.1], LIGHT),
    ("GLUT $L2\\,K64$, $\\gamma=3$", [62.9, 62.9, 64.8], BLUE),
    ("GLUT $L2\\,K64$, $\\gamma=4$", [63.7, 73.6, 63.6], BLUE),
]


def fig_rounds():
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    rng = np.random.default_rng(0)
    n = len(ROUNDS)
    for i, (name, v, col) in enumerate(ROUNDS):
        y = n - 1 - i
        ax.scatter(v, y + rng.uniform(-0.16, 0.16, len(v)), s=8, color=col, edgecolor=DARK, linewidth=0.3, zorder=3)
        ax.plot([np.mean(v)] * 2, [y - 0.3, y + 0.3], color=DARK, lw=1.0, zorder=2)
    ax.set_yticks(range(n)); ax.set_yticklabels([r[0] for r in ROUNDS][::-1], fontsize=7)
    ax.set_xlabel("Time per generated token (ms); one dot per repeat, bar = mean")
    ax.set_xlim(55, 122)
    ax.grid(axis="x", color="#e6e6e6", lw=0.5, zorder=0)
    ax.tick_params(axis="y", length=0)
    save(fig, "fig_rounds.pdf")



# ---------------------------------------------------------------- Fig. 1b (new): end-to-end speedup
# One timing run (e2e3_q8_l2k32_t16.jsonl): target alone 99.4 ms, 16-bit drafter (gamma 4) 71.6, GLUT L2 K32
# (gamma 3) 61.7. 2-bit GPTQ was not timed in this decoder: estimate = (16-bit draft step 10.7 ms + one target
# pass 99.4 ms) / (1 + 0.066) tokens per cycle at gamma 1, with 2-bit acceptance 0.066 (Qwen3-1.7B target).
SPEED = [("2-bit GPTQ drafter", "0.14$\\times$ bytes", 99.4 / ((10.7 + 99.4) / 1.066), DARK, True),
         ("16-bit drafter", "1$\\times$ bytes", 99.4 / 71.6, GREY, False),
         ("GLUT drafter", "0.27$\\times$ bytes", 99.4 / 61.7, BLUE, False)]


def fig_speedup():
    fig, ax = plt.subplots(figsize=(2.9, 1.5))
    n = len(SPEED)
    for i, (name, sub, sp, col, est) in enumerate(SPEED):
        y = n - 1 - i
        ax.barh(y, sp - 1.0, left=1.0, height=0.55, color="white" if est else col, edgecolor=col,
                hatch="/////" if est else None, linewidth=0.8, zorder=2)
        glut = col == BLUE
        ax.text(0.28, y + 0.10, name, ha="left", va="center", fontsize=8, color=BLUE if glut else DARK,
                fontweight="bold" if glut else "normal")
        ax.text(0.28, y - 0.25, sub, ha="left", va="center", fontsize=6.8, color=GREY)
        lab = f"{sp:.2f}$\\times$" + (" (est.)" if est else "")
        if sp >= 1:
            ax.text(sp + 0.015, y, lab, ha="left", va="center", fontsize=8.5 if glut else 8,
                    color=BLUE if glut else DARK, fontweight="bold" if glut else "normal")
        else:
            ax.text(1.03, y, lab, ha="left", va="center", fontsize=8, color=DARK)
    ax.plot([1.0, 1.0], [-0.5, n - 0.62], color=DARK, lw=0.9, zorder=3)
    ax.text(1.0, n - 0.55, "Qwen3-8B alone = 1$\\times$", ha="center", va="bottom", fontsize=7.2, color=DARK)
    ax.text(0.985, -0.72, "$\\leftarrow$ slower", ha="right", va="center", fontsize=6.8, color=GREY)
    ax.text(1.015, -0.72, "faster $\\rightarrow$", ha="left", va="center", fontsize=6.8, color=GREY)
    ax.set_xlim(0.28, 1.86); ax.set_ylim(-0.95, n - 0.1)
    ax.axis("off")
    save(fig, "fig_speedup.pdf")


# ---------------------------------------------------------------- Fig. 2 (new): time follows bytes read
# Targets: target alone in the C decode loop, 8 threads (results/ext/e2e_c, e2e_c17). Drafter: the 196
# projections per token, kernels called from Python at 8 threads (EXTENSIONS.md section 2).
GB = {"1.7B": 3.441, "4B": 8.044, "8B": 15.136, "14B": 27.980, "32B": 63.968}
MS = {"1.7B": 46.0, "4B": 110.1, "8B": 200.3, "14B": 376.9, "32B": 844.4}


def fig_bytes():
    fig, ax = plt.subplots(figsize=(3.4, 1.7))
    xx = np.array([0.07, 110])
    ax.plot(xx, xx / 75 * 1000, ls=(0, (4, 2)), color=LIGHT, lw=0.9, zorder=1)
    ax.text(40, 40 / 75 * 1000 * 0.52, "75 GB/s", rotation=31, ha="center", va="center", fontsize=7, color=GREY)
    for k in GB:
        ax.scatter(GB[k], MS[k], s=16, color=DARK, zorder=4)
        ax.text(GB[k] * 0.82, MS[k] * 1.12, k + (" target" if k == "32B" else ""), ha="right", va="bottom", fontsize=7, color=DARK)
    # drafter projections
    ax.scatter(0.881, 15.4, s=22, color=DARK, zorder=4)
    ax.text(0.881 * 1.25, 15.4 * 0.95, "16-bit drafter", ha="left", va="top", fontsize=7.5, color=DARK)
    ax.scatter(0.124, 15.0, s=26, marker="X", color=DARK, zorder=4, linewidth=0)
    ax.text(0.104, 15.0 * 1.30, "2-bit: 7$\\times$ fewer bytes, no faster", ha="left", va="bottom", fontsize=7.5, color=DARK)
    ax.annotate("", xy=(0.15, 15.0), xytext=(0.74, 15.35), arrowprops=dict(arrowstyle="-|>", color=DARK, lw=0.7, mutation_scale=6))
    ax.scatter(0.124, 6.1, s=34, color=BLUE, zorder=5)
    ax.text(0.155, 6.1, "GLUT: same bytes, 2.5$\\times$ faster", ha="left", va="center", fontsize=7.5, color=BLUE, fontweight="bold")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(0.07, 110); ax.set_ylim(1.0, 1700)
    ax.set_xticks([0.1, 1, 10, 100]); ax.set_xticklabels(["0.1", "1", "10", "100"])
    ax.set_yticks([1, 10, 100, 1000]); ax.set_yticklabels(["1", "10", "100", "1,000"])
    ax.minorticks_off()
    ax.set_xlabel("Weights read per token (GB)")
    ax.set_ylabel("Time per token (ms)")
    save(fig, "fig_bytes.pdf")


# ---------------------------------------------------------------- Fig. 3 (new): acceptance vs drafter bytes
# README.md baselines (Qwen3-1.7B target, test set of 16 sequences); GLUT 0.502 from EXTENSIONS.md.
def fig_size():
    fig, ax = plt.subplots(figsize=(3.4, 1.55))
    xs = [0, 1, 2, 3]; ys = [0.650, 0.565, 0.527, 0.066]
    ax.fill_between(xs, ys, color="#f0f0f0", zorder=0)
    ax.plot(xs, ys, color=DARK, lw=1.1, zorder=2)
    ax.scatter(xs, ys, s=22, facecolor="white", edgecolor=DARK, linewidth=1.0, zorder=3)
    for x, y in zip(xs[:3], ys[:3]):
        ax.text(x, y + 0.035, f"{y:.2f}", ha="center", va="bottom", fontsize=7.5, color=DARK)
    ax.text(2.92, 0.066, "2-bit GPTQ 0.07", ha="right", va="center", fontsize=7.5, color=DARK)
    ax.text(1.0, 0.25, "weight quantization", ha="center", va="center", fontsize=7.5, color=GREY)
    ax.annotate("", xy=(3, 0.47), xytext=(3, 0.10), arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=1.0, mutation_scale=7))
    ax.scatter(3, 0.502, s=40, color=BLUE, zorder=4)
    ax.text(3.12, 0.512, "GLUT 0.50", ha="left", va="center", fontsize=8.5, color=BLUE, fontweight="bold")
    ax.text(3.08, 0.28, "7.6$\\times$", ha="left", va="center", fontsize=8, color=BLUE)
    ax.set_xticks(xs); ax.set_xticklabels(["16-bit\n1$\\times$", "4-bit\n0.27$\\times$", "3-bit\n0.20$\\times$", "2-bit\n0.14$\\times$"])
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.3, 3.75); ax.set_ylim(0, 0.76); ax.set_yticks([0, 0.2, 0.4, 0.6])
    ax.set_xlabel("Drafter bytes read (relative to 16-bit)")
    ax.set_ylabel("Acceptance rate $\\alpha$")
    save(fig, "fig_size.pdf")


# ---------------------------------------------------------------- Fig. 2 (map): acceptance vs draft step
# Points: acceptance on testbig against Qwen3-8B; steady-state draft step (fused decoder, 16 threads).
# Grey lines: modelled speedup over the target alone, T / min_gamma (gamma*s + V(gamma)) / E[tokens],
# E[tokens] = (1 - a^(gamma+1)) / (1 - a). T = 99.4 ms (target alone). V(gamma) = time to verify gamma+1
# positions: 104 ms for 4 and 115 ms for 5 (steady-state, pooled), extended linearly; 2 and 3 positions
# interpolated between one target pass (99.4 ms) and 4 positions.
VER = {1: 100.0, 2: 102.0, 3: 104.0, 4: 115.0, 5: 126.0}


def model_speedup(a, s, T=99.4):
    a = np.clip(a, 1e-6, 0.999)
    best = np.full(np.shape(a), np.inf)
    for g, v in VER.items():
        tok = (1 - a ** (g + 1)) / (1 - a)
        best = np.minimum(best, (g * s + v) / tok)
    return T / best


def fig_map():
    fig, ax = plt.subplots(figsize=(3.4, 2.0))
    S, A = np.meshgrid(np.linspace(2, 14, 300), np.linspace(0.30, 0.70, 300))
    Z = model_speedup(A, S)
    levels = [1.3, 1.4, 1.5, 1.6, 1.7]
    cs = ax.contour(S, A, Z, levels=levels, colors=LIGHT, linewidths=0.7, zorder=1)
    aa = np.linspace(0.30, 0.70, 2001)
    pos = []
    for lv in levels:  # label each line where it meets x = 12.9, or the top edge
        z = model_speedup(aa, 12.9)
        k = np.argmin(np.abs(z - lv))
        if abs(z[k] - lv) < 0.01:
            pos.append((12.9, aa[k]))
        else:
            ss = np.linspace(2, 14, 2001); z2 = model_speedup(np.full_like(ss, 0.675), ss)
            pos.append((ss[np.argmin(np.abs(z2 - lv))], 0.675))
    ax.clabel(cs, fmt=lambda v: f"{v:.1f}$\\times$", fontsize=6.8, inline=True, inline_spacing=3, manual=pos, colors=GREY)
    # 16-bit drafter
    ax.scatter(10.7, 0.558, s=36, color=GREY, zorder=4)
    ax.text(10.7, 0.578, "16-bit drafter", ha="center", va="bottom", fontsize=7.5, color=DARK)
    # GLUT shapes
    ax.scatter(5.2, 0.403, s=30, color=DARK, zorder=4)
    ax.text(5.0, 0.385, "GLUT at 2-bit bytes\n($L{=}4$, $K{=}16$)", ha="center", va="top", fontsize=7, color=DARK)
    for s, a in ((6.7, 0.501), (7.0, 0.556)):
        ax.scatter(s, a, s=14, color=BLUE, alpha=0.55, zorder=4, linewidth=0)
    ax.text(7.25, 0.501, "$K{=}16$", ha="left", va="center", fontsize=6.5, color=BLUE)
    ax.text(7.25, 0.562, "$K{=}64$", ha="left", va="center", fontsize=6.5, color=BLUE)
    ax.scatter(6.7, 0.538, s=48, color=BLUE, edgecolor="white", linewidth=0.6, zorder=5)
    ax.text(6.4, 0.548, "GLUT", ha="right", va="bottom", fontsize=9, color=BLUE, fontweight="bold")
    ax.text(6.4, 0.546, "$L{=}2$, $K{=}32$", ha="right", va="top", fontsize=7, color=BLUE)
    ax.annotate("", xy=(6.55, 0.522), xytext=(5.3, 0.418),
                arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=0.9, mutation_scale=7, shrinkA=2, shrinkB=2))
    ax.set_xlim(2, 14); ax.set_ylim(0.30, 0.70)
    ax.set_xticks([2, 4, 6, 8, 10, 12, 14])
    ax.set_xlabel("Draft step (ms, 16 threads; lower is faster)")
    ax.set_ylabel("Acceptance $\\alpha$ vs. Qwen3-8B")
    save(fig, "fig_map.pdf")

if __name__ == "__main__":
    fig_e2e(); fig_shape(); fig_rounds(); fig_speedup(); fig_bytes(); fig_size(); fig_map()
    print("wrote", [f for f in sorted(os.listdir(HERE)) if f.endswith(".pdf")])
