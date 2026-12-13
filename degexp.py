"""
Expected full-graph degree counts of the fitted graphex (Sec. 6.4).

Computes our degree-distribution estimate as expected degree counts, the same
kind of object returned by the inverse estimator of Zhang, Kolaczyk and Spencer
(AoAS 2015), rather than the degree distribution of one sampled full-size graph
(which carries extra sampling noise). The closed-form E[N_k] of Eq. (14) is
evaluated directly at full size.

Pipeline: subsample at s=10% -> degfit gives (mu, alpha) -> solve for nu so that
the expected number of non-isolated nodes equals n_1 -> model_Nk gives E[N_k]
-> 1-Wasserstein distance on log(1+d) to the true degree distribution.

With --alpha_from deg1 the tail index is fixed from the degree-one fraction
(the p->1 limit of the tail-index estimator of Naulet, Roy, Sharma and Veitch,
EJS 2021) and only the bulk is fitted.

Usage:
    python degexp.py --data data --alpha_from fit --out results/degexp.json
"""

import argparse, json
import numpy as np
import torch
import degfit as D
import graphex_fm as G
from real_adequacy import load_snap, subsample

Q = np.linspace(0.01, 0.99, 99)


def w1_log(true_deg, pmf, dgrid):
    p = np.clip(np.asarray(pmf, float), 0, None)
    if p.sum() <= 0:
        return float("nan")
    p /= p.sum()
    idx = np.searchsorted(np.cumsum(p), Q, side="left").clip(0, len(p) - 1)
    return float(np.abs(np.quantile(np.log1p(true_deg), Q)
                        - np.log1p(dgrid)[idx]).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, default="data")
    ap.add_argument("--nets", type=str, nargs="+",
                    default=["as20000102", "oregon1_010526", "ca-GrQc",
                             "p2p-Gnutella25", "p2p-Gnutella08", "ca-HepTh",
                             "ca-CondMat"])
    ap.add_argument("--s", type=float, default=0.10)
    ap.add_argument("--reps", type=int, default=15)
    ap.add_argument("--K", type=int, default=1500)
    ap.add_argument("--R", type=float, default=100.0)
    ap.add_argument("--alpha_from", type=str, default="fit",
                    choices=["fit", "deg1"],
                    help="fit: tail index from our grid fit; deg1: sigma from the degree-one fraction "
                         "(p->1 limit of the NRSV estimator), used in the sigma slot of the reduction")
    ap.add_argument("--out", type=str, default="results/degexp.json")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    sp = G.Spec(B=16, R=a.R)
    kk = torch.arange(1, a.K + 1, device=dev, dtype=torch.float32)
    ed = torch.as_tensor(sp.edges, device=dev, dtype=torch.float32)
    dx = ed[1:].exp() - ed[:-1].exp()
    dgrid = np.arange(1, a.K + 1)
    rows = []
    print(f"{'network':>16} {'alpha':>7} {'ours (expected)':>16}")
    print("-" * 44)
    for fn in a.nets:
        edges, n1 = load_snap(f"{a.data}/{fn}.txt.gz")
        ids, inv = np.unique(edges.reshape(-1), return_inverse=True)
        dfull = np.bincount(inv, minlength=ids.size)
        Hs, alt = [], []
        for r in range(a.reps):
            rng = np.random.default_rng(100 * r + 7)
            ns, es, deg = subsample(edges, n1, a.s, rng)
            if deg is None or ns < 80:
                continue
            Hs.append(D.deg_hist(torch.as_tensor(deg, device=dev,
                                                 dtype=torch.float32), 600))
            sg = float(np.clip((deg == 1).mean(), 0.02, 0.98))
            alt.append(1.0 / sg)                                  # alpha = 1/sigma
        if not Hs:
            continue
        H = torch.stack(Hs)
        if a.alpha_from == "fit":
            mh, ah = D.fit_degree_dist(H, sp, dev)                # batched
        else:
            # fix alpha at the degree-one estimate and fit only the bulk
            mh = torch.zeros(H.shape[0], sp.B, device=dev)
            ah = torch.as_tensor(alt, device=dev, dtype=torch.float32)
            for i in range(H.shape[0]):
                m_i, _ = D.fit_degree_dist(H[i:i + 1], sp, dev,
                                           alpha_grid=np.array([float(alt[i])]))
                mh[i] = m_i[0]
        vals, als = [], []
        for i in range(mh.shape[0]):
            al = float(ah[i])
            if not (np.isfinite(al) and al > 1.02):
                continue
            lam = mh[i].detach().cpu().numpy()
            try:
                nu = G.nu_for_n(lam, al, sp, len(dfull), dev)     # solve for full size
            except Exception:
                continue
            m_full = torch.as_tensor(lam + np.log(nu), device=dev,
                                     dtype=torch.float32)[None, :]
            Nk = D.model_Nk(m_full, al, kk, dx, sp.U_R)[0].detach().cpu().numpy()
            v = w1_log(dfull, Nk, dgrid)
            if np.isfinite(v):
                vals.append(v); als.append(al)
        if not vals:
            continue
        row = {"net": fn, "ours_expected": float(np.mean(vals)),
               "alpha": float(np.mean(als)), "reps": len(vals)}
        rows.append(row)
        print(f"{fn:>16} {row['alpha']:7.2f} {row['ours_expected']:16.3f}", flush=True)
    v = np.array([r["ours_expected"] for r in rows])
    json.dump({"rows": rows, "median": float(np.median(v))}, open(a.out, "w"), indent=1)
    print(f"\nours (expected degree counts) median {np.median(v):.3f}")
    print("Reference values: ours (sampled graph) 0.38  ZKS (oracle s) 0.244  ZKS (s_hat) 0.311")
    print("      sample as-is 0.63  thinning d/s 1.18  graphon 2.17")


if __name__ == "__main__":
    main()
