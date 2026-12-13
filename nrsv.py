"""
Tail-index baseline for edge-count extrapolation (Table 2, NRSV columns).

Uses the graphex tail-index estimator of Naulet, Roy, Sharma and Veitch
("Bootstrap estimators for the tail-index and for the count statistics of
graphex processes", EJS 15(1):282-325, 2021), which is based on a p-subsampling
bootstrap of the degree counts:

    N_p(G) = p * sum_j d_j(G) * (1 - (1-p)^j)       # expected node count after p-sampling
    sigma_hat_p = [log N_1(G) - log N_p(G)] / (-log p) - 1

where d_j is the number of nodes of degree j and N_1(G) is the number of
non-isolated nodes. Their sigma relates to our alpha by sigma = 1/alpha
(n_nu grows as nu^{1+sigma} = nu^{1+1/alpha}), so beta = 2/(1+sigma).
The estimated tail index is plugged into the reduction e_s (n_1/n_s)^beta to
predict the full-graph edge count. CPU only.

Usage:
    python nrsv.py --data data --out results/nrsv.json
"""

import argparse, os, json
import numpy as np
from real_adequacy import load_snap

KEEP = {"as20000102", "ca-AstroPh", "ca-CondMat", "ca-GrQc", "ca-HepPh",
        "ca-HepTh", "email-Eu-core", "oregon1_010331", "oregon1_010526",
        "p2p-Gnutella04", "p2p-Gnutella08", "p2p-Gnutella25", "p2p-Gnutella31"}


def sigma_nrsv(deg, p):
    """Tail-index estimator of Naulet et al. (2021). deg: degree array of the observed subgraph (all >= 1)."""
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
    ap.add_argument("--ps", type=float, nargs="+", default=[0.2, 0.5, 0.8])
    ap.add_argument("--out", type=str, default="results/nrsv.json")
    a = ap.parse_args()
    files = sorted(f for f in os.listdir(a.data)
                   if f.endswith(".txt.gz") and f.replace(".txt.gz", "") in KEEP)
    cols = [f"nrsv-p{p:g}" for p in a.ps] + ["nrsv-best"]
    agg = {c: [] for c in cols}
    rows = []

    print(f"{'dataset':>16} {'s':>5} | " + " ".join(f"{c:>11}" for c in cols))
    print("-" * 74)
    for fn in files:
        edges, n1 = load_snap(os.path.join(a.data, fn))
        e1 = edges.shape[0]
        for s in a.fracs:
            per = {c: [] for c in cols}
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
                R = n1 / ns
                errs = []
                for p, c in zip(a.ps, cols):
                    sg = sigma_nrsv(deg, p)
                    if not np.isfinite(sg):
                        errs.append(np.nan); continue
                    sg = float(np.clip(sg, 0.02, 0.98))    # sigma in (0,1)
                    b = 2.0 / (1.0 + sg)
                    err = abs(es * R ** b - e1) / e1
                    per[c].append(err); errs.append(err)
                errs = [x for x in errs if np.isfinite(x)]
                if errs:
                    per["nrsv-best"].append(min(errs))     # oracle choice of p (lower bound)
            if not per[cols[0]]:
                continue
            row = {"net": fn.replace(".txt.gz", ""), "s": s}
            for c in cols:
                if per[c]:
                    v = float(np.mean(per[c])); row[c] = v; agg[c].append(v)
            rows.append(row)
            print(f"{row['net']:>16} {s:5.2f} | "
                  + " ".join(f"{row.get(c,float('nan'))*100:10.1f}%" for c in cols),
                  flush=True)

    out = {"rows": rows,
           "median": {c: float(np.median(agg[c])) for c in cols if agg[c]},
           "mean": {c: float(np.mean(agg[c])) for c in cols if agg[c]}}
    json.dump(out, open(a.out, "w"), indent=1)
    print("\n" + "=" * 74)
    for c in cols:
        if agg[c]:
            v = np.array(agg[c])
            print(f"{c:>12} median {np.median(v)*100:7.1f}%  mean {v.mean()*100:7.1f}%"
                  f"  groups {v.size}")
    print("\nReference (baselines.py run): ours median 26.8%, loglog 35.0%, graphon 260%")
    print(f"Results written to {a.out}")


if __name__ == "__main__":
    main()
