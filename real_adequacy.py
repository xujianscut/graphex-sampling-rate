"""
Edge-count extrapolation on real sparse networks.

Reproduces the real-network experiment of "Partially Observed Sparse Graphs: The
Unknown Sampling Rate is a Tail Index" (Sec. 6.2, Table 1, Fig. 1).

Protocol (fit on a small subgraph, predict the full graph)
  1. Load a SNAP network and keep each vertex independently with probability s;
     the induced subgraph, with isolated vertices discarded, is a valid graphex
     sample at size s*nu by projectivity.
  2. Fit degfit on the subgraph only -> (m, alpha) -> beta = 2a/(a+1).
  3. Extrapolate the full-graph edge count: e_pred = e_s * (n_1/n_s)^beta.
  4. Compare with the true e_1. Reference: a fixed graphon has e proportional to N^2,
     so e_pred = e_s * (n_1/n_s)^2.

The test is out of sample: only the subgraph is used for fitting, and the
prediction is made at the unseen full-graph size.

Usage:
    python real_adequacy.py --data data --fracs 0.10 0.20 0.30 --reps 3
"""

import argparse, gzip, math, os
import numpy as np
import torch
import degfit as D
import graphex_fm as G


def load_snap(path):
    """Read a SNAP edge list -> edge array [E,2] of the simple undirected graph (relabelled 0..n-1)."""
    op = gzip.open if path.endswith(".gz") else open
    src, dst = [], []
    with op(path, "rt") as f:
        for line in f:
            if line.startswith("#"):
                continue
            p = line.split()
            if len(p) < 2:
                continue
            a, b = int(p[0]), int(p[1])
            if a == b:
                continue
            src.append(a); dst.append(b)
    e = np.stack([np.minimum(src, dst), np.maximum(src, dst)], 1)
    e = np.unique(e, axis=0)                                  # deduplicate and symmetrise
    ids, inv = np.unique(e.reshape(-1), return_inverse=True)
    return inv.reshape(-1, 2), ids.size


def subsample(edges, n_nodes, s, rng):
    """Keep a fraction s of vertices uniformly at random and take the induced subgraph
    (isolated vertices discarded). Returns (n_obs, e_obs, degrees)."""
    keep = rng.random(n_nodes) < s
    m = keep[edges[:, 0]] & keep[edges[:, 1]]
    sub = edges[m]
    if sub.shape[0] < 20:
        return 0, 0, None
    ids, inv = np.unique(sub.reshape(-1), return_inverse=True)
    deg = np.bincount(inv, minlength=ids.size)
    return ids.size, sub.shape[0], deg


def fit_beta(deg, sp, dev, K=None):
    """Fit degfit to a degree sequence and return (alpha, beta)."""
    K = K or int(min(max(deg.max() + 5, 30), 600))
    h = D.deg_hist(torch.as_tensor(deg, device=dev, dtype=torch.float32), K)
    m, a = D.fit_degree_dist(h[None, :], sp, dev)
    al = float(a[0])
    if not np.isfinite(al) or al <= 1.02:
        return float("nan"), float("nan")
    return al, 2.0 * al / (al + 1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, default="data")
    ap.add_argument("--fracs", type=float, nargs="+", default=[0.10, 0.20, 0.30])
    ap.add_argument("--reps", type=int, default=3)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    sp = G.Spec(B=16)
    files = sorted(f for f in os.listdir(a.data) if f.endswith(".txt.gz"))
    print(f"[dev] {dev}  {len(files)} datasets\n")

    hdr = (f"{'dataset':>18} {'n':>7} {'e':>8} {'e/n':>5} | {'s':>5} {'n_s':>6} "
           f"{'ratio':>5} {'alpha':>6} {'beta':>5} | {'ours err':>9} {'graphon err':>11}")
    print(hdr); print("-" * len(hdr))
    summary = []
    for fn in files:
        edges, n1 = load_snap(os.path.join(a.data, fn))
        e1 = edges.shape[0]
        name = fn.replace(".txt.gz", "")
        for s in a.fracs:
            oe, ge, betas, rows = [], [], [], []
            for r in range(a.reps):
                rng = np.random.default_rng(100 * r + 7)
                ns, es, deg = subsample(edges, n1, s, rng)
                if deg is None or ns < 80:
                    continue
                al, be = fit_beta(deg, sp, dev)
                if not np.isfinite(be):
                    continue
                R = n1 / ns
                pred_ours = es * R ** be
                pred_gr = es * R ** 2.0
                oe.append(abs(pred_ours - e1) / e1)
                ge.append(abs(pred_gr - e1) / e1)
                betas.append(be); rows.append((ns, al, R))
            if not oe:
                continue
            ns_m = np.mean([r[0] for r in rows]); al_m = np.mean([r[1] for r in rows])
            R_m = np.mean([r[2] for r in rows])
            print(f"{name:>18} {n1:>7} {e1:>8} {e1/n1:5.2f} | {s:5.2f} {ns_m:6.0f} "
                  f"{R_m:5.1f} {al_m:6.2f} {np.mean(betas):5.3f} | "
                  f"{np.mean(oe)*100:8.1f}% {np.mean(ge)*100:10.0f}%", flush=True)
            summary.append((name, s, np.mean(oe), np.mean(ge)))
        print()

    if summary:
        o = np.array([x[2] for x in summary]); g = np.array([x[3] for x in summary])
        print("=" * 78)
        print(f"All {len(summary)} settings: ours median error {np.median(o)*100:.1f}%  "
              f"graphon median error {np.median(g)*100:.0f}%  "
              f"ours better in {(o < g).mean()*100:.0f}%")
        print("\nReading: errors of ours comparable to graphon would mean the networks are not described by this model class;")
        print("         markedly smaller errors mean the model class has empirical support on real sparse networks.")


if __name__ == "__main__":
    main()
