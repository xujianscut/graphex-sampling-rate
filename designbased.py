"""
Design-based baselines and diagnostics for edge-count extrapolation
(Sec. 4.2-4.3, Table 2, and the sampling-budget curve of Sec. 6.3).

All quantities are computed on the same 39 settings (13 networks x 3 sampling
fractions) x 15 seeds:

  oracle-s : E_hat = e_s / s^2 with s known from the design; unbiased under
             uniform node p-sampling.
  plugin-s : when s is unknown, the only observable substitute is
             s_hat = n_s/n_1, which gives e_s (n_1/n_s)^2. This equals the
             beta = 2 graphon baseline; the script checks the identity numerically.
  nrsv     : the tail-index estimator of Naulet, Roy, Sharma and Veitch
             (EJS 15(1):282-325, 2021),
             sigma_hat_p = [log N_1 - log N_p]/(-log p) - 1,  N_p = p sum_j d_j (1-(1-p)^j),
             plugged into the reduction e_s (n_1/n_s)^{2/(1+sigma)} (sigma = 1/alpha).
  hybrid   : NRSV tail index in the same prediction; for the edge count this is
             identical to nrsv, since the bulk fit does not enter the prediction.
  ours     : tail index alpha from the degree fit, beta = 2 alpha/(alpha+1).

The script also reports the naive ratio (n_s/n_1)/s (column 'discard') and the
decay rate of the standard deviation of alpha_hat across seeds as n_s grows.

Implementation note: fit_degree_dist is batched over [M,K], and a fixed K=600
gives exactly the same alpha as a per-sample K=min(max(dmax+5,40),600), so the
15 seeds for each (net, s) are fitted in one batch.

Usage:
    python designbased.py --data data --out results/designbased.json
"""

import argparse, os, json
import numpy as np
import torch
import degfit as D
import graphex_fm as G
from real_adequacy import load_snap

KEEP = {"as20000102", "ca-AstroPh", "ca-CondMat", "ca-GrQc", "ca-HepPh",
        "ca-HepTh", "email-Eu-core", "oregon1_010331", "oregon1_010526",
        "p2p-Gnutella04", "p2p-Gnutella08", "p2p-Gnutella25", "p2p-Gnutella31"}
KFIX = 600


def sigma_nrsv(deg, p):
    j = np.arange(1, deg.max() + 1)
    d_j = np.bincount(deg, minlength=deg.max() + 1)[1:]
    N1 = float(d_j.sum())
    Np = float(p * np.sum(d_j * (1.0 - (1.0 - p) ** j)))
    if Np < 1.0 or N1 <= 0:
        return float("nan")
    return (np.log(N1) - np.log(Np)) / (-np.log(p)) - 1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, default="data")
    ap.add_argument("--fracs", type=float, nargs="+", default=[0.10, 0.20, 0.30])
    ap.add_argument("--reps", type=int, default=15)
    ap.add_argument("--p_nrsv", type=float, default=0.8)
    ap.add_argument("--R", type=float, default=100.0)
    ap.add_argument("--out", type=str, default="results/designbased.json")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    sp = G.Spec(B=16, R=a.R)
    files = sorted(f for f in os.listdir(a.data)
                   if f.endswith(".txt.gz") and f.replace(".txt.gz", "") in KEEP)

    methods = ["oracle-s", "plugin-s", "graphon", "nrsv", "ours", "hybrid"]
    agg = {m: [] for m in methods}
    paired = {m: [] for m in methods}          # paired per (net, s, seed), for tests
    disc, stab, rows, alpha_pairs = [], [], [], []

    print(f"{'dataset':>16} {'s':>5} {'ns/(s n1)':>10} | "
          + " ".join(f"{m:>9}" for m in methods) + f" {'sd(a)':>7}")
    print("-" * 96)
    for fn in files:
        edges, n1 = load_snap(os.path.join(a.data, fn))
        e1 = edges.shape[0]
        for s in a.fracs:
            Hs, info = [], []
            for r in range(a.reps):
                rng = np.random.default_rng(100 * r + 7)   # same seeds as baselines.py
                keep = rng.random(n1) < s
                m_ = keep[edges[:, 0]] & keep[edges[:, 1]]
                sub = edges[m_]
                if sub.shape[0] < 30:
                    continue
                ids, inv = np.unique(sub.reshape(-1), return_inverse=True)
                ns, es = ids.size, sub.shape[0]
                if ns < 80:
                    continue
                deg = np.bincount(inv, minlength=ns)
                Hs.append(D.deg_hist(torch.as_tensor(deg, device=dev,
                                                     dtype=torch.float32), KFIX))
                info.append((ns, es, sigma_nrsv(deg, a.p_nrsv)))
            if not Hs:
                continue
            _, ah = D.fit_degree_dist(torch.stack(Hs), sp, dev)   # batched
            als = ah.cpu().numpy()

            per = {m: [] for m in methods}
            keep_al, keep_ns, gaps = [], [], []
            for (ns, es, sg), al in zip(info, als):
                if not (np.isfinite(al) and al > 1.02):
                    continue
                Rr = n1 / ns; shat = ns / n1
                b_ours = 2 * al / (al + 1)
                sg_c = float(np.clip(sg, 0.02, 0.98)) if np.isfinite(sg) else np.nan
                b_nrsv = 2.0 / (1.0 + sg_c) if np.isfinite(sg_c) else np.nan
                pred = {"oracle-s": es / s ** 2,
                        "plugin-s": es / shat ** 2,
                        "graphon":  es * Rr ** 2.0,
                        "nrsv":     es * Rr ** b_nrsv if np.isfinite(b_nrsv) else np.nan,
                        "ours":     es * Rr ** b_ours,
                        "hybrid":   es * Rr ** b_nrsv if np.isfinite(b_nrsv) else np.nan}
                for m in methods:
                    if np.isfinite(pred[m]):
                        e_ = abs(pred[m] - e1) / e1
                        per[m].append(e_); paired[m].append(e_)
                keep_al.append(al); keep_ns.append(ns); gaps.append(shat / s)
                if np.isfinite(sg_c):
                    alpha_pairs.append((float(al), 1.0 / sg_c))
            if not per["ours"]:
                continue
            row = {"net": fn.replace(".txt.gz", ""), "s": s,
                   "n_s": float(np.mean(keep_ns)), "discard": float(np.mean(gaps)),
                   "sd_alpha": float(np.std(keep_al)),
                   "mean_alpha": float(np.mean(keep_al))}
            for m in methods:
                if per[m]:
                    v = float(np.mean(per[m])); row[m] = v; agg[m].append(v)
            rows.append(row); disc.append(row["discard"])
            stab.append((row["n_s"], row["sd_alpha"]))
            print(f"{row['net']:>16} {s:5.2f} {row['discard']:10.3f} | "
                  + " ".join(f"{row.get(m, float('nan'))*100:8.1f}%" for m in methods)
                  + f" {row['sd_alpha']:7.3f}", flush=True)
        print()

    ns_arr = np.array([x[0] for x in stab]); sd_arr = np.array([x[1] for x in stab])
    ok = sd_arr > 0
    rate = float(np.polyfit(np.log(ns_arr[ok]), np.log(sd_arr[ok]), 1)[0]) \
        if ok.sum() > 3 else float("nan")
    ident = float(np.max(np.abs(np.array(agg["plugin-s"]) - np.array(agg["graphon"]))))
    ap_arr = np.array(alpha_pairs)
    out = {"rows": rows,
           "median": {m: float(np.median(agg[m])) for m in methods if agg[m]},
           "mean": {m: float(np.mean(agg[m])) for m in methods if agg[m]},
           "discard_median": float(np.median(disc)),
           "identity_max_abs_diff": ident,
           "sd_alpha_decay_rate": rate,
           "alpha_ours_vs_nrsv_corr": float(np.corrcoef(ap_arr.T)[0, 1])
           if len(ap_arr) > 3 else float("nan"),
           "alpha_ours_median": float(np.median(ap_arr[:, 0])) if len(ap_arr) else None,
           "alpha_nrsv_median": float(np.median(ap_arr[:, 1])) if len(ap_arr) else None,
           "p_nrsv": a.p_nrsv}
    json.dump(out, open(a.out, "w"), indent=1)

    print("=" * 96)
    for m in methods:
        v = np.array(agg[m])
        if v.size:
            print(f"{m:>10} median {np.median(v)*100:7.1f}%  mean {v.mean()*100:7.1f}%"
                  f"  groups {v.size}")
    try:
        from scipy.stats import wilcoxon
        o = np.array(paired["ours"])
        print("\nPaired per sample (same subsamples, n = %d)" % len(o))
        for m in methods:
            if m == "ours":
                continue
            v = np.array(paired[m]); n = min(len(v), len(o))
            if n >= 6 and np.any(v[:n] != o[:n]):
                print(f"  {m:>10} vs ours: median diff {np.median(v[:n]-o[:n])*100:+6.1f}pt"
                      f"  p = {wilcoxon(v[:n], o[:n]).pvalue:.2e}"
                      f"  ours better {int((o[:n] < v[:n]).sum())}/{n}")
    except Exception as ex:
        print("  (test skipped:", ex, ")")
    print(f"\nplugin-s vs graphon max abs diff = {ident:.3e} (should be 0: algebraic identity)")
    print(f"   s_hat / s median = {np.median(disc):.3f} (<1: dropping isolated nodes underestimates s)")
    print(f"sd(alpha_hat) ~ n_s^{rate:.3f} (-0.5 is the parametric rate)")
    if len(ap_arr):
        print(f"   alpha median: ours {np.median(ap_arr[:,0]):.3f}  "
              f"NRSV 1/sigma {np.median(ap_arr[:,1]):.3f}  "
              f"corr {np.corrcoef(ap_arr.T)[0,1]:.3f}")
    print(f"\nResults written to {a.out}")


if __name__ == "__main__":
    main()
