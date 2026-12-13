"""
Degree-one tail index and recovered sampling rates (Sec. 4.2-4.3, Table 2).

On the same 39 settings x 15 seeds as designbased.py (identical subsampling
seeds), computes

  deg1  : the reduction e_s (n_1/n_s)^{2/(1+sigma)} with sigma estimated by the
          fraction of degree-one vertices d_1/n_s, i.e. the p -> 1 limit of the
          Naulet-Roy-Sharma-Veitch estimator (Eq. 6); writes results/deg1.json
          with the mean relative edge error per (network, s).
  shat  : the recovered sampling rate s_hat = (n_s/n_1)^{1/(1+sigma)} with sigma
          from our degree fit, and the naive n_s/n_1, both divided by the true s;
          also checks numerically that e_s/s_hat^2 equals e_s R^beta (the
          identity of Eq. 5). Writes results/shat.json.

Usage:
    python deg1_shat.py --data data
"""

import argparse, os, json
import numpy as np
import torch
import degfit as D
import graphex_fm as G
from real_adequacy import load_snap
from designbased import KEEP, KFIX


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, default="data")
    ap.add_argument("--fracs", type=float, nargs="+", default=[0.10, 0.20, 0.30])
    ap.add_argument("--reps", type=int, default=15)
    ap.add_argument("--R", type=float, default=100.0)
    ap.add_argument("--outdir", type=str, default="results")
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    sp = G.Spec(B=16, R=a.R)
    files = sorted(f for f in os.listdir(a.data)
                   if f.endswith(".txt.gz") and f.replace(".txt.gz", "") in KEEP)

    rows_d1, rows_sh, ident = [], [], 0.0
    for fn in files:
        net = fn.replace(".txt.gz", "")
        edges, n1 = load_snap(os.path.join(a.data, fn))
        e1 = edges.shape[0]
        for s in a.fracs:
            Hs, info = [], []
            for r in range(a.reps):
                rng = np.random.default_rng(100 * r + 7)   # same seeds as designbased.py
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
                info.append((ns, es, float((deg == 1).sum()) / ns))
            if not Hs:
                continue
            _, ah = D.fit_degree_dist(torch.stack(Hs), sp, dev)
            als = ah.cpu().numpy()

            err_d1, r_hat, r_naive = [], [], []
            for (ns, es, sg1), al in zip(info, als):
                R = n1 / ns
                sg1 = float(np.clip(sg1, 0.02, 0.98))
                err_d1.append(abs(es * R ** (2.0 / (1.0 + sg1)) - e1) / e1)
                if np.isfinite(al) and al > 1.02:
                    sig = 1.0 / al
                    shat = (ns / n1) ** (1.0 / (1.0 + sig))
                    r_hat.append(shat / s)
                    r_naive.append((ns / n1) / s)
                    beta = 2.0 / (1.0 + sig)
                    ident = max(ident, abs(es / shat ** 2 - es * R ** beta)
                                / (es * R ** beta))
            rows_d1.append({"net": net, "s": s, "deg1": float(np.mean(err_d1))})
            if r_hat:
                rows_sh.append({"net": net, "s": s,
                                "shat_over_s": float(np.mean(r_hat)),
                                "snaive_over_s": float(np.mean(r_naive))})
            print(f"{net:>16} {s:5.2f}  deg1 err {rows_d1[-1]['deg1']*100:6.1f}%  "
                  f"s_hat/s {rows_sh[-1]['shat_over_s'] if r_hat else float('nan'):.3f}",
                  flush=True)

    json.dump({"rows": rows_d1}, open(os.path.join(a.outdir, "deg1.json"), "w"), indent=1)
    sh = {"rows": rows_sh,
          "shat_over_s_median": float(np.median([r["shat_over_s"] for r in rows_sh])),
          "snaive_over_s_median": float(np.median([r["snaive_over_s"] for r in rows_sh])),
          "identity_max": float(ident)}
    json.dump(sh, open(os.path.join(a.outdir, "shat.json"), "w"), indent=1)
    print(f"\nmedian deg1 error {np.median([r['deg1'] for r in rows_d1])*100:.1f}%  "
          f"s_hat/s {sh['shat_over_s_median']:.3f}  naive {sh['snaive_over_s_median']:.3f}  "
          f"identity residual {ident:.1e}")


if __name__ == "__main__":
    main()
