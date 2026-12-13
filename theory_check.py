"""
Numerical checks of two theoretical results (Proposition 7(ii), Proposition 4,
Sec. 6.6, Fig. 4).

Part 1 (clustering of rank-one graphexes, Proposition 7(ii)):
For a rank-one graphex with p_ij = psi_i psi_j, S = sum psi and S2 = sum psi^2:
    #triangles ~ S2^3/6,  #connected triples ~ S^2 S2/2
    => transitivity = (S2/S)^2 -> (int psi^2 / int psi)^2
This does not depend on nu and is fully determined by the degree profile, so
once the degree distribution is matched the clustering coefficient has no
remaining freedom. The script compares the analytic prediction with the
transitivity measured on sampled graphs.

Part 2 (propagation of alpha error to edge-count error, Proposition 4):
With beta = 2a/(a+1), dbeta/da = 2/(a+1)^2 and extrapolation factor R:
    |relative edge-count error| = |R^{beta_hat-beta} - 1| ~ |a_hat-a| * 2 ln R / (a+1)^2
The script sweeps (alpha error, R) on synthetic graphexes and compares the
measured error with this first-order prediction.

Usage:
    python theory_check.py --M 60
"""

import argparse
import numpy as np
import torch
import degfit as D
import graphex_fm as G


def predicted_transitivity(lam_bulk, alpha, sp):
    """(int psi^2 / int psi)^2, bulk summed per bin plus analytic tail."""
    lb = np.asarray(lam_bulk, float); a = float(alpha)
    dx = np.exp(sp.edges[1:]) - np.exp(sp.edges[:-1])
    S1 = float((np.exp(lb) * dx).sum())
    S2 = float((np.exp(2 * lb) * dx).sum())
    # tail: psi = e^{lb[-1]} e^{-a(u-U_R)}, dx = e^u du
    S1 += math_exp(lb[-1] + sp.U_R) / (a - 1.0)
    S2 += math_exp(2 * lb[-1] + sp.U_R) / (2 * a - 1.0)
    return (S2 / S1) ** 2


def math_exp(x):
    return float(np.exp(x))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--M", type=int, default=60)
    ap.add_argument("--n_list", type=int, nargs="+", default=[300, 1000, 3000])
    ap.add_argument("--R_list", type=float, nargs="+", default=[2.0, 5.0, 10.0, 25.0])
    ap.add_argument("--R", type=float, default=100.0)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    gen = torch.Generator(device=dev); gen.manual_seed(0)
    sp = G.Spec(B=16, R=a.R)

    # Part 1
    print("=== Part 1: transitivity = (int psi^2 / int psi)^2, independent of nu ===")
    print(f"{'n':>7} {'pred':>9} {'measured':>9} {'ratio':>7} {'samples':>6}")
    TH = G.synth_theta(a.M, sp, np.random.default_rng(5))
    # pure rank-one (kappa=0) to match the assumption of the result
    for n_t in a.n_list:
        pr, ms = [], []
        for m in range(a.M):
            lam, al, _ = sp.unpack(TH[m])
            lt = torch.as_tensor(lam, device=dev, dtype=torch.float32)
            kt = torch.zeros(sp.B, sp.B, device=dev)
            try:
                nu = G.nu_for_n(lam, float(al), sp, n_t, dev)
                nn, ee, dg, ei = G.sample_graph(lt, float(al), kt, sp, nu, dev, gen,
                                                return_edges=True)
            except Exception:
                continue
            if nn < 100 or ei is None or ei.shape[1] < 100:
                continue
            st = G.graph_stats(ei, dev)
            if not st or not np.isfinite(st.get("transitivity", np.nan)):
                continue
            # S = sum psi ~ nu*int psi and S2 ~ nu*int psi^2, so nu cancels in
            # (S2/S)^2 and the prediction uses psi directly without nu scaling.
            pr.append(predicted_transitivity(lam, al, sp))
            ms.append(st["transitivity"])
        if pr:
            pr, ms = np.array(pr), np.array(ms)
            print(f"{n_t:>7} {pr.mean():9.5f} {ms.mean():9.5f} "
                  f"{ms.mean()/max(pr.mean(),1e-12):7.2f} {len(pr):6d}", flush=True)
    print("  (a ratio near 1 that does not drift with n means the formula holds and is independent of nu)\n")

    # Part 2
    print("=== Part 2: |relative edge-count error| ~ |da| * 2 lnR / (a+1)^2 ===")
    print(f"{'R':>6} {'|da|':>6} {'pred err':>9} {'meas err':>9} {'ratio':>7}")
    rows = []
    for Rext in a.R_list:
        for da in [0.1, 0.3, 0.6]:
            errs, preds = [], []
            for m in range(min(a.M, 40)):
                lam, al, kap = sp.unpack(TH[m])
                lt = torch.as_tensor(lam, device=dev, dtype=torch.float32)
                kt = torch.as_tensor(np.minimum(kap, 0.0), device=dev, dtype=torch.float32)
                try:
                    nu_s = G.nu_for_n(lam, float(al), sp, 400, dev)
                    n_s, e_s, _ = G.sample_graph(lt, float(al), kt, sp, nu_s, dev, gen)
                    nu_b = nu_s * Rext
                    n_b, e_b, _ = G.sample_graph(lt, float(al), kt, sp, nu_b, dev, gen)
                except Exception:
                    continue
                if n_s < 60 or n_b <= n_s or e_s < 20 or e_b < 20:
                    continue
                Rn = n_b / n_s
                b_true = 2 * al / (al + 1)
                b_hat = 2 * (al + da) / (al + da + 1)
                e_pred = e_s * Rn ** b_hat
                errs.append(abs(e_pred - e_b) / e_b)
                preds.append(abs(da) * 2 * np.log(Rn) / (al + 1) ** 2)
            if errs:
                e_, p_ = np.mean(errs), np.mean(preds)
                print(f"{Rext:6.1f} {da:6.2f} {p_:9.4f} {e_:9.4f} {e_/max(p_,1e-9):7.2f}",
                      flush=True)
                rows.append((p_, e_))
    if len(rows) > 3:
        p = np.array([r[0] for r in rows]); e = np.array([r[1] for r in rows])
        print(f"\n  predicted vs measured correlation r = {np.corrcoef(p, e)[0,1]:.4f}")
        print("  (the first-order expansion is accurate only for small |da| lnR; for large errors the measured error should exceed the prediction)")


if __name__ == "__main__":
    main()
