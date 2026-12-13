"""
Paper figures: fig_path, fig_real, fig_prop.

  fig_path : tail index along geometric versus arithmetic interpolation paths
  fig_real : relative edge-count error on real networks, ours versus graphon,
             against edge density (parsed from the real_adequacy.py log)
  fig_prop : predicted versus measured relative error of edge-count
             extrapolation (error propagation)

Colours: Okabe-Ito subset (colour-blind safe), assigned in a fixed order.

Usage:
    python make_figs.py figs
"""

import re, sys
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


# fig_path: interpolation-path diagnostic
def fig_path(out):
    t = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    geo = np.array([1.278, 1.580, 1.882, 2.184, 2.486])
    ari = np.array([1.278, 1.279, 1.279, 1.280, 2.486])
    fig, ax = plt.subplots(figsize=(3.3, 2.4))
    ax.plot(t, (1 - t) * geo[0] + t * geo[-1], "-", color="#b9b9b9", lw=3.2,
            solid_capstyle="round", label="linear reference", zorder=2)
    ax.plot(t, geo, "-o", color=BLUE, lw=1.4, ms=4.0, label="geometric", zorder=4)
    ax.plot(t, ari, "-s", color=VERM, lw=1.4, ms=4.0, label="arithmetic", zorder=3)
    ax.annotate("pinned at the heavier tail", xy=(0.5, 1.279), xytext=(0.30, 1.62),
                fontsize=7, color=VERM,
                arrowprops=dict(arrowstyle="->", color=VERM, lw=0.7))
    finish(ax, "interpolation time $t$", r"tail index $\alpha_t$")
    ax.set_xlim(-0.03, 1.03)
    ax.legend(loc="upper left", fontsize=7)
    fig.tight_layout(pad=0.3); fig.savefig(out); plt.close(fig)
    print("wrote", out)


# fig_real: real networks
def fig_real(log_path, out):
    rows = []
    pat = re.compile(r"^\s*(\S+)\s+(\d+)\s+(\d+)\s+([\d.]+)\s*\|\s*([\d.]+)\s+(\d+)\s+"
                     r"([\d.]+)\s+([\d.]+)\s+([\d.]+)\s*\|\s*([\d.]+)%\s+(\d+)%")
    for line in open(log_path):
        m = pat.match(line)
        if m:
            rows.append((m.group(1), float(m.group(4)),
                         float(m.group(10)), float(m.group(11))))
    if not rows:
        print("no rows parsed from", log_path); return
    en = np.array([r[1] for r in rows])
    ours = np.array([r[2] for r in rows])
    gr = np.array([r[3] for r in rows])
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    ax.axhline(100, color="#d5d5d5", lw=0.7, zorder=1)
    ax.scatter(en, gr, s=17, facecolor="none", edgecolor=VERM, lw=1.0,
               label="graphon baseline", zorder=3)
    ax.scatter(en, ours, s=17, color=BLUE, lw=0, label="ours", zorder=4)
    ax.axvspan(12, 17, color="#f2f2f2", zorder=0)
    ax.text(14.2, 4.2, "dense\ncontrol", fontsize=6.5, color=MUTED,
            ha="center", va="bottom")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xticks([2, 3, 5, 10, 16]); ax.set_xticklabels(["2", "3", "5", "10", "16"])
    finish(ax, r"edge density $e/n$", "relative edge-count error (%)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.56, -0.02),
              fontsize=7, handletextpad=0.4)
    ax.set_ylim(2.2, 4200)
    fig.tight_layout(pad=0.3); fig.savefig(out); plt.close(fig)
    print(f"wrote {out}  ({len(rows)} settings)")


# fig_prop: error propagation
def fig_prop(out):
    # values from theory_check.py: (predicted, measured), R in {2,5,10,25} x |da| in {0.1,0.3,0.6}
    pred = np.array([0.0269, 0.0797, 0.1591, 0.0606, 0.1825, 0.3634,
                     0.0867, 0.2625, 0.5206, 0.1127, 0.3372, 0.6743])
    meas = np.array([0.0862, 0.1334, 0.1750, 0.1173, 0.2652, 0.4412,
                     0.1974, 0.3484, 0.6888, 0.2710, 0.5696, 1.0124])
    da = np.tile([0.1, 0.3, 0.6], 4)
    fig, ax = plt.subplots(figsize=(3.3, 2.5))
    lim = [0.02, 1.3]
    ax.plot(lim, lim, "--", color=MUTED, lw=1.0, label="identity", zorder=2)
    for v, mk, lab in ((0.1, "o", r"$|\Delta\alpha|=0.1$"),
                       (0.3, "s", r"$|\Delta\alpha|=0.3$"),
                       (0.6, "^", r"$|\Delta\alpha|=0.6$")):
        m = da == v
        ax.scatter(pred[m], meas[m], s=22, marker=mk, color=BLUE, lw=0,
                   alpha=0.85, label=lab, zorder=4)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(*lim); ax.set_ylim(*lim)
    ax.annotate("sampling floor", xy=(0.028, 0.088), xytext=(0.055, 0.037),
                fontsize=7, color=MUTED,
                arrowprops=dict(arrowstyle="->", color=MUTED, lw=0.7))
    finish(ax, "predicted relative error", "measured relative error")
    ax.legend(loc="lower right", fontsize=7)
    fig.tight_layout(pad=0.3); fig.savefig(out); plt.close(fig)
    print("wrote", out, f"(r = {np.corrcoef(pred, meas)[0,1]:.3f})")


if __name__ == "__main__":
    base = sys.argv[1] if len(sys.argv) > 1 else "."
    fig_path(f"{base}/fig_path.pdf")
    fig_real("results/real_adequacy_v2.log", f"{base}/fig_real.pdf")
    fig_prop(f"{base}/fig_prop.pdf")
