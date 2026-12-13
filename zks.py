"""
Inverse-problem baseline for degree-distribution recovery (Sec. 6.4, Table 3).

Implements the inverse estimator of Zhang, Kolaczyk and Spencer ("Estimating
network degree distributions under sampling: an inverse problem", AoAS
9(1):166-199, 2015) under induced-subgraph node p-sampling.

Setting:
Let N = (N_1,...,N_D) be the true degree counts. A node of true degree d is kept
with probability s, and its observed degree is then Binomial(d, s). The observed
degree counts n = (n_1,...,n_K) therefore satisfy

    E[n_k] = s * sum_d N_d * C(d,k) s^k (1-s)^{d-k},   k >= 1

(k >= 1 because isolated nodes are not observed, as elsewhere in the paper).
Writing E[n] = A N with an ill-conditioned A, the estimator solves the
non-negative weighted penalized least-squares problem

    min_{N>=0}  || W^{1/2}(n - A N) ||^2 + lambda || L N ||^2

with L a second-difference (smoothing) operator, W = diag(1/max(n_k,1))
(Poisson variance), and lambda chosen by Monte-Carlo SURE. The support is a
geometric grid in d (--nbins points rounded to distinct integers, roughly 40-50
support points), and the constraint sum_d N_d = n_1 is added as a heavily
weighted row.

By default the true s is supplied (oracle form); with --shat, s is replaced by
an estimate computed from the subsample alone.

Evaluation: 1-Wasserstein distance on log(1+d) between the estimated and the
true full-graph degree distributions, as in the rest of the paper.

Usage:
    python zks.py --data data --s 0.10 --out results/zks.json
"""

import argparse, json, time
import numpy as np
from scipy.optimize import nnls
from real_adequacy import load_snap, subsample

Q = np.linspace(0.01, 0.99, 99)


def w1_log(true_deg, pmf, dgrid):
    """1-Wasserstein on log(1+d) between true degree samples and an estimated pmf on dgrid."""
    p = np.clip(pmf, 0, None)
    if p.sum() <= 0:
        return float("nan")
    p = p / p.sum()
    cdf = np.cumsum(p)
    xe = np.log1p(dgrid)[np.searchsorted(cdf, Q, side="left").clip(0, len(p) - 1)]
    xt = np.quantile(np.log1p(true_deg), Q)
    return float(np.abs(xt - xe).mean())


def degree_grid(D, nbins=None):
    """Support grid. nbins=None uses every integer degree (original method); otherwise a geometric grid.

    On a linear grid the second-difference penalty is a poor prior for power-law
    degree distributions: it heavily penalizes the spike at small d and spreads
    mass into a smooth ramp. A geometric grid applies the penalty in log d."""
    if nbins is None:
        return np.arange(1, D + 1, dtype=float)
    g = np.unique(np.round(np.geomspace(1, D, nbins)).astype(int))
    return g.astype(float)


def build_A(K, grid, s):
    """A[k-1, j] = s * P(Binomial(d_j, s) = k)."""
    from scipy.stats import binom
    k = np.arange(1, K + 1)[:, None]
    return s * binom.pmf(k, grid[None, :].round().astype(int), s)


def solve_zks(n_obs, A, lam, L, n_full=None):
    """Non-negative weighted least squares with smoothing penalty, solved by NNLS on the augmented system.

    If n_full is given, an extra row enforces sum_d N_d = n_full. The full-graph
    node count n_1 is known in the paper's observation model and is also used by
    our estimator."""
    w = 1.0 / np.sqrt(np.maximum(n_obs, 1.0))
    rows = [A * w[:, None], np.sqrt(lam) * L]
    ys = [n_obs * w, np.zeros(L.shape[0])]
    if n_full is not None:
        g = 1e3 / max(n_full, 1.0)                     # heavily weighted total-count constraint
        rows.append(g * np.ones((1, A.shape[1])))
        ys.append(np.array([g * n_full]))
    M = np.vstack(rows); y = np.concatenate(ys)
    N, _ = nnls(M, y, maxiter=3 * M.shape[1])
    return N


def second_diff(D, edge_weight=1.0):
    """Second-difference operator plus right-boundary rows.

    The null space of a pure second difference contains constant and linear
    functions, so an unpenalized linear ramp can grow up to D and push almost all
    mass to high degrees. Two extra rows penalizing the right-end values make the
    null space trivial."""
    L = np.zeros((D - 2 + 2, D))
    for i in range(D - 2):
        L[i, i] = 1.0; L[i, i + 1] = -2.0; L[i, i + 2] = 1.0
    L[D - 2, D - 2] = edge_weight
    L[D - 1, D - 1] = edge_weight
    return L


def fit_zks(deg_obs, s, D, lams, rng, mc_probes=1, n_full=None, nbins=None):
    """Select lambda by MC-SURE; return (N_hat, grid, lambda)."""
    K = int(deg_obs.max())
    n_obs = np.bincount(deg_obs, minlength=K + 1)[1:K + 1].astype(float)
    grid = degree_grid(D, nbins)
    A = build_A(K, grid, s)
    L = second_diff(len(grid))
    var = np.maximum(n_obs, 1.0)                      # Poisson variance
    best, best_N, best_lam = np.inf, None, None
    for lam in lams:
        N = solve_zks(n_obs, A, lam, L, n_full)
        resid = n_obs - A @ N
        # Monte-Carlo estimate of the divergence (trace of d(A N_hat)/d n)
        div = 0.0
        for _ in range(mc_probes):
            b = rng.standard_normal(K)
            eps = 0.05 * np.sqrt(var).mean()
            Np = solve_zks(n_obs + eps * b, A, lam, L, n_full)
            div += float(b @ (A @ Np - A @ N) / eps)
        div /= max(mc_probes, 1)
        sure = float((resid ** 2 / var).sum()) + 2.0 * div - K
        if sure < best:
            best, best_N, best_lam = sure, N, lam
    return best_N, grid, best_lam


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, default="data")
    ap.add_argument("--nets", type=str, nargs="+",
                    default=["as20000102", "oregon1_010526", "ca-GrQc",
                             "p2p-Gnutella25", "p2p-Gnutella08", "ca-HepTh",
                             "ca-CondMat"])
    ap.add_argument("--s", type=float, default=0.10)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--Dmax", type=int, default=1200)
    ap.add_argument("--nbins", type=int, default=60,
                    help="number of geometric grid points; 0 uses every integer degree (original method)")
    ap.add_argument("--shat", action="store_true",
                    help="use the estimated s_hat instead of the true s (same information as our estimator)")
    ap.add_argument("--out", type=str, default="results/zks.json")
    a = ap.parse_args()
    if a.nbins == 0:
        a.nbins = None
    lams = [1e-2, 1e-1, 1e0, 1e1, 1e2, 1e3]
    rows = []
    print(f"{'network':>16} {'D':>6} {'lambda':>8} {'ZKS w1':>9} {'sec/rep':>8}")
    print("-" * 54)
    for fn in a.nets:
        edges, n1 = load_snap(f"{a.data}/{fn}.txt.gz")
        ids, inv = np.unique(edges.reshape(-1), return_inverse=True)
        dfull = np.bincount(inv, minlength=ids.size)
        vals, lam_used, t0 = [], [], time.time()
        for r in range(a.reps):
            rng = np.random.default_rng(100 * r + 7)
            ns, es, deg = subsample(edges, n1, a.s, rng)
            if deg is None or ns < 80:
                continue
            if a.shat:
                # sigma from the degree-one fraction (the p->1 limit of the NRSV
                # estimator), then s_hat = (n_s/n_1)^{1/(1+sigma)}.
                sg = float(np.clip((deg == 1).mean(), 0.02, 0.98))
                s_use = float(np.clip((ns / len(dfull)) ** (1.0 / (1.0 + sg)),
                                      1e-3, 0.99))
            else:
                s_use = a.s
            D = int(min(max(deg.max() / s_use * 2.0, 200), a.Dmax))
            N, grid, lam = fit_zks(deg.astype(int), s_use, D, lams,
                                   np.random.default_rng(1000 + r),
                                   n_full=len(dfull), nbins=a.nbins)
            vals.append(w1_log(dfull, N, grid))
            lam_used.append(lam)
        if not vals:
            continue
        row = {"net": fn, "zks": float(np.mean(vals)), "shat_mode": bool(a.shat),
               "lam_median": float(np.median(lam_used)), "reps": len(vals)}
        rows.append(row)
        print(f"{fn:>16} {D:6d} {row['lam_median']:8.2g} {row['zks']:9.3f} "
              f"{(time.time()-t0)/max(len(vals),1):8.1f}", flush=True)
    v = np.array([r["zks"] for r in rows])
    json.dump({"rows": rows, "median": float(np.median(v)), "s": a.s},
              open(a.out, "w"), indent=1)
    print(f"\nZKS median {np.median(v):.3f}")
    print("Reference values: ours 0.38, sample as-is 0.63, thinning d/s 1.18, graphon 2.17")
    print(f"Results written to {a.out}")


if __name__ == "__main__":
    main()
