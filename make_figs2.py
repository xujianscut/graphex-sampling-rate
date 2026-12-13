"""
Paper figures: fig_alpha, fig_cluster, fig_gen.

  fig_alpha  : estimated versus true tail index on synthetic graphexes
               (saturation curve, Fig. 2), with the alpha range fitted on real
               sparse networks overlaid
  fig_cluster: transitivity of generated graphs versus the real networks
  fig_gen    : relative edge-count error of generation at two subsampling
               fractions, ours versus graphon

Colours: Okabe-Ito subset (colour-blind safe), as in make_figs.py.

Usage:
    python make_figs2.py figs
"""

import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, VERM, GREEN = "#0072B2", "#D55E00", "#009E73"
INK, MUTED = "#1a1a1a", "#6b6b6b"

plt.rcParams.update({
    "font.family": "serif", "font.size": 8,
    "axes.edgecolor": "#bfbfbf", "axes.linewidth": 0.6,
    "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "grid.color": "#e8e8e8", "grid.linewidth": 0.5,
    "legend.frameon": False, "figure.dpi": 200,
})


def finish(ax, xlabel, ylabel):
    ax.grid(True, alpha=0.9, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)


# fig_alpha: saturation of the tail-index estimate
def fig_alpha(out):
    at = np.array([1.3, 1.7, 2.2, 2.8, 3.4])
    ah = np.array([1.34, 1.72, 1.98, 2.19, 2.24])          # values from slope_reg.py at gamma=0
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    ax.axvspan(1.28, 1.75, color="#e9f1f7", zorder=0)       # alpha range fitted on real sparse networks
    ax.text(1.515, 1.13, "range spanned by\nreal sparse networks",
            fontsize=6.5, color=BLUE, ha="center", va="bottom")
    ax.plot([1.1, 3.6], [1.1, 3.6], "--", color=MUTED, lw=1.0,
            label="unbiased", zorder=2)
    ax.plot(at, ah, "-o", color=BLUE, lw=1.4, ms=4.5, label="estimated", zorder=4)
    ax.annotate(r"saturates near $\alpha\approx2.2$", xy=(3.4, 2.24),
                xytext=(2.35, 1.42), fontsize=7, color=INK,
                arrowprops=dict(arrowstyle="->", color=MUTED, lw=0.7))
    finish(ax, r"true tail index $\alpha$", r"estimated $\hat\alpha$")
    ax.set_xlim(1.1, 3.6); ax.set_ylim(1.1, 3.6)
    ax.legend(loc="upper left", fontsize=7)
    fig.tight_layout(pad=0.3); fig.savefig(out); plt.close(fig)
    print("wrote", out)


# fig_cluster: transitivity of generated versus real networks
def fig_cluster(out):
    # (name, real, ours, graphon): values from real_generate.py at s=0.10
    D = [("ca-GrQc",        0.6298, 0.0078, 0.0162),
         ("ca-HepTh",       0.2840, 0.0027, 0.0086),
         ("ca-CondMat",     0.2643, 0.0031, 0.0049),
         ("p2p-Gnutella08", 0.0207, 0.0053, 0.0137),
         ("as20000102",     0.0096, 0.0324, 0.0637),
         ("oregon1",        0.0096, 0.0251, 0.0892),
         ("p2p-Gnutella25", 0.0045, 0.0017, 0.0034)]
    real = np.array([d[1] for d in D])
    ours = np.array([d[2] for d in D])
    grph = np.array([d[3] for d in D])
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    lim = [8e-4, 1.1]
    ax.plot(lim, lim, "--", color=MUTED, lw=1.0, label="perfect recovery", zorder=2)
    ax.scatter(real, grph, s=17, facecolor="none", edgecolor=VERM, lw=1.0,
               label="graphon baseline", zorder=3)
    ax.scatter(real, ours, s=18, color=BLUE, lw=0, label="ours", zorder=4)
    ax.axvspan(0.15, 1.1, color="#f7ecec", zorder=0)
    ax.text(0.42, 1.4e-3, "clustering-driven\nnetworks", fontsize=6.5,
            color=VERM, ha="center")
    finish(ax, "transitivity of the real network", "transitivity of generated graphs")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(*lim); ax.set_ylim(*lim)
    ax.legend(loc="upper left", fontsize=7)
    fig.tight_layout(pad=0.3); fig.savefig(out); plt.close(fig)
    print("wrote", out)


# fig_gen: relative edge-count error of generation
def fig_gen(out):
    names = ["ca-GrQc", "ca-HepTh", "ca-CondMat", "as20000102",
             "oregon1", "p2p-G08", "p2p-G25"]
    # relative edge-count errors (%): values from real_generate.py at s=0.10 and s=0.25
    o10 = np.array([33.4, 44.4, 66.4, 43.4, 48.2, 41.3, 49.9])
    g10 = np.array([700, 763, 415, 1735, 1490, 524, 859])
    o25 = np.array([39.6, 50.3, 143.3, 45.8, 44.3, 56.3, 65.2])
    g25 = np.array([189, 185, 100, 397, 375, 157, 244])
    y = np.arange(len(names))[::-1]
    fig, ax = plt.subplots(figsize=(3.5, 3.15))
    for i, (a, b, c, d) in enumerate(zip(o10, o25, g10, g25)):
        yy = y[i]
        ax.plot([a, b], [yy + 0.13, yy + 0.13], "-", color=BLUE, lw=0.9,
                alpha=0.55, zorder=2)
        ax.plot([c, d], [yy - 0.13, yy - 0.13], "-", color=VERM, lw=0.9,
                alpha=0.55, zorder=2)
    ax.scatter(o10, y + 0.13, s=17, color=BLUE, lw=0, zorder=4, label="ours, $s{=}0.10$")
    ax.scatter(o25, y + 0.13, s=17, facecolor="none", edgecolor=BLUE, lw=1.0,
               zorder=4, label="ours, $s{=}0.25$")
    ax.scatter(g10, y - 0.13, s=17, color=VERM, lw=0, zorder=4,
               label="graphon, $s{=}0.10$")
    ax.scatter(g25, y - 0.13, s=17, facecolor="none", edgecolor=VERM, lw=1.0,
               zorder=4, label="graphon, $s{=}0.25$")
    ax.axvline(100, color="#d5d5d5", lw=0.7, zorder=1)
    ax.set_yticks(y); ax.set_yticklabels(names, fontsize=7)
    ax.set_xscale("log")
    finish(ax, "relative edge-count error (%)", "")
    ax.set_xlim(20, 2600)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.20), fontsize=6.5,
              ncol=2, columnspacing=1.0, handletextpad=0.3)
    fig.tight_layout(pad=0.3); fig.savefig(out); plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    base = sys.argv[1] if len(sys.argv) > 1 else "."
    fig_alpha(f"{base}/fig_alpha.pdf")
    fig_cluster(f"{base}/fig_cluster.pdf")
    fig_gen(f"{base}/fig_gen.pdf")
