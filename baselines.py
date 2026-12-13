"""
Baselines for the source of the sparsity exponent on real networks.

Reproduces Table 2 of "Partially Observed Sparse Graphs: The Unknown Sampling
Rate is a Tail Index". On the same 13 SNAP networks x 3 subsampling fractions
(39 settings) as the main experiment, the full-graph edge count is extrapolated
with the same rule e_pred = e_s * (n_1/n_s)^beta for every method; only the
source of beta differs.

Methods
  const-deg : beta = 1 (constant mean degree)
  graphon   : beta = 2 (identity for a fixed graphon)
  loglog    : subsample the observed subgraph further and regress log e ~ beta log n
  hill      : classical Hill tail-index estimate (here P(D>=d) ~ d^{-1/alpha}, so the
              Hill mean estimates alpha), then beta = 2a/(a+1)
  ours      : degfit degree-distribution fit -> alpha -> beta

Usage:
    python baselines.py --data data --fracs 0.10 0.20 0.30 --reps 15
"""

import argparse, math, os
import numpy as np
import torch
import degfit as D
import graphex_fm as G
from real_adequacy import load_snap, subsample


def beta_loglog(edges_sub, n_sub, rng,
                fracs=(0.15, 0.22, 0.32, 0.46, 0.68, 1.0), min_n=20):
    """Subsample the observed subgraph further and regress log e ~ beta log n."""
    ns, es = [], []
    for t in fracs:
        keep = rng.random(n_sub) < t
        m = keep[edges_sub[:, 0]] & keep[edges_sub[:, 1]]
        sub = edges_sub[m]
        if sub.shape[0] < 10:
            continue
        nn = np.unique(sub).size
        if nn >= min_n:
            ns.append(nn); es.append(sub.shape[0])
    if len(ns) < 3:
        return float("nan")
    b = float(np.polyfit(np.log(ns), np.log(es), 1)[0])
    return float(np.clip(b, 1.0, 2.0))      # clip to the valid sparse exponent range


def beta_hill(deg, k_frac=0.15):
    """Hill estimator: P(D>=d) ~ d^{-1/alpha}, so the Hill mean estimates alpha. Returns beta."""
    d = np.sort(deg)[::-1].astype(float)
    n = d.size
    k = max(8, int(k_frac * n)); k = min(k, n - 1)
    top = np.log(np.maximum(d[:k + 1], 1.0))
    a = float((top[:k] - top[k]).mean())
    if not np.isfinite(a):
        return float("nan")
    a = float(np.clip(a, 1.02, 6.0))        # clip rather than drop, so every setting is compared
    return 2 * a / (a + 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, default="data")
    ap.add_argument("--fracs", type=float, nargs="+", default=[0.10, 0.20, 0.30])
    ap.add_argument("--reps", type=int, default=15)
    ap.add_argument("--R", type=float, default=100.0)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    sp = G.Spec(B=16, R=a.R)
    files = sorted(f for f in os.listdir(a.data) if f.endswith(".txt.gz"))
    # the same 13 datasets as the main table
    keep_sets = {"as20000102", "ca-AstroPh", "ca-CondMat", "ca-GrQc", "ca-HepPh",
                 "ca-HepTh", "email-Eu-core", "oregon1_010331", "oregon1_010526",
                 "p2p-Gnutella04", "p2p-Gnutella08", "p2p-Gnutella25",
                 "p2p-Gnutella31"}
    files = [f for f in files if f.replace(".txt.gz", "") in keep_sets]

    methods = ["const-deg", "graphon", "loglog", "hill", "ours"]
    err = {m: [] for m in methods}
    print(f"{'dataset':>16} {'s':>5} {'ratio':>6} | "
          + " ".join(f"{m:>10}" for m in methods))
    print("-" * 84)
    for fn in files:
        edges, n1 = load_snap(os.path.join(a.data, fn))
        e1 = edges.shape[0]
        for s in a.fracs:
            per = {m: [] for m in methods}
            for r in range(a.reps):
                rng = np.random.default_rng(100 * r + 7)
                keep = rng.random(n1) < s
                m_ = keep[edges[:, 0]] & keep[edges[:, 1]]
                sub = edges[m_]
                if sub.shape[0] < 30:
                    continue
                ids, inv = np.unique(sub.reshape(-1), return_inverse=True)
                sub_re = inv.reshape(-1, 2)
                ns, es = ids.size, sub.shape[0]
                if ns < 80:
                    continue
                deg = np.bincount(inv, minlength=ns)
                R = n1 / ns
                betas = {"const-deg": 1.0, "graphon": 2.0,
                         "loglog": beta_loglog(sub_re, ns, np.random.default_rng(r)),
                         "hill": beta_hill(deg)}
                # ours
                K = int(min(max(deg.max() + 5, 40), 600))
                H = D.deg_hist(torch.as_tensor(deg, device=dev, dtype=torch.float32), K)
                _, ah = D.fit_degree_dist(H[None, :], sp, dev)
                al = float(ah[0])
                betas["ours"] = (2 * al / (al + 1)) if np.isfinite(al) and al > 1.02 \
                    else float("nan")
                for mname, b in betas.items():
                    if not np.isfinite(b):
                        continue
                    per[mname].append(abs(es * R ** b - e1) / e1)
            row = []
            for mname in methods:
                if per[mname]:
                    v = float(np.mean(per[mname])); err[mname].append(v)
                    row.append(f"{v*100:9.1f}%")
                else:
                    row.append(f"{'--':>10}")
            Rm = n1 / max(ns, 1)
            print(f"{fn.replace('.txt.gz',''):>16} {s:5.2f} {Rm:6.1f} | "
                  + " ".join(row), flush=True)
        print()

    print("=" * 84)
    print(f"{'method':>12} {'median err':>10} {'mean err':>10} {'settings beating ours':>16}")
    ours = np.array(err["ours"])
    for mname in methods:
        v = np.array(err[mname])
        if v.size == 0:
            continue
        n_cmp = min(len(v), len(ours))
        win = int(np.sum(v[:n_cmp] < ours[:n_cmp])) if mname != "ours" else 0
        print(f"{mname:>12} {np.median(v)*100:9.1f}% {v.mean()*100:9.1f}% "
              f"{win:>13}/{n_cmp}")
    # paired test: ours vs each baseline on the same subsamples
    print("\n" + "=" * 84)
    print("Paired comparison (each setting uses the same subsamples for all methods)")
    print(f"{'comparison':>22} {'median diff (base-ours)':>18} {'Wilcoxon p':>12} {'ours better':>10}")
    try:
        from scipy.stats import wilcoxon
    except Exception:
        wilcoxon = None
    for mname in methods:
        if mname == "ours":
            continue
        v = np.array(err[mname]); o = np.array(err["ours"])
        n = min(len(v), len(o)); v, o = v[:n], o[:n]
        d = v - o
        if wilcoxon is not None and n >= 6 and np.any(d != 0):
            try:
                p_ = float(wilcoxon(v, o).pvalue)
            except Exception:
                p_ = float("nan")
        else:
            p_ = float("nan")
        print(f"{mname + ' vs ours':>22} {np.median(d)*100:17.1f}% {p_:12.2e} "
              f"{int((o < v).sum()):>7}/{n}")
    print("\nReading: a non-significant paired difference for loglog vs ours means the two are comparable;")
    print("         a significant positive difference means ours is more accurate than that baseline.")


if __name__ == "__main__":
    main()
