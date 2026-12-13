"""
Bulk-capacity ablation over R (Sec. 6.9, Table 9).

Under the nu = 1 convention the number of non-isolated bulk vertices is at
most int_0^{U_R} e^u du = e^{U_R} - 1 = R, independent of graph size, so kappa
is estimated from at most about R vertices. A larger R gives more bulk
capacity (more expressible structure) but leaves fewer vertices in the tail
(less data for alpha). Since the flow requires all graphexes to share one
parameter space, R is a single value per dataset rather than per graph.

For a fixed training size n_train the script sweeps R and reports:
  - mean number of bulk vertices
  - beta accuracy (true vs estimated, MAE)
  - structure recovery: transitivity, assortativity, degree W1

Usage:
    python R_sweep.py --Rs 25 50 100 200 400 --n_train 300
"""

import argparse
import numpy as np
import torch
import degfit as D
import graphex_fm as G


def run_R(R, n_train, M, dev, gen, seed=3, eval_lim=100):
    sp = G.Spec(B=16, R=R)
    TH = G.synth_theta(M, sp, np.random.default_rng(seed))
    H, keep, EIs = [], [], []
    for m in range(M):
        lam, al, kap = sp.unpack(TH[m])
        lt = torch.as_tensor(lam, device=dev, dtype=torch.float32)
        kt = torch.as_tensor(np.minimum(kap, 0.0), device=dev, dtype=torch.float32)
        try:
            nu = G.nu_for_n(lam, float(al), sp, n_train, dev)
            n, e, deg, ei = G.sample_graph(lt, float(al), kt, sp, nu, dev, gen,
                                           return_edges=True)
        except Exception:
            n = 0
        if n < 40 or ei is None or ei.shape[1] < 40:
            continue
        H.append(D.deg_hist(deg, 400)); keep.append(m); EIs.append(ei)
    if len(keep) < 30:
        return None
    H = torch.stack(H); keep = np.array(keep)
    mh, ah = D.fit_degree_dist(H, sp, dev)
    TH_e = D.m_alpha_to_theta(mh, ah, sp)
    mnp = mh.cpu().numpy(); anp = ah.cpu().numpy()
    nbulk = []
    for i in range(len(keep)):
        kh = D.estimate_kappa(EIs[i], mnp[i], float(anp[i]), sp, dev)
        TH_e[i] = sp.pack(TH_e[i][:sp.B], TH_e[i][sp.B], kh)
        e_np = EIs[i].cpu().numpy().reshape(-1)
        ds = np.sort(np.bincount(np.unique(e_np, return_inverse=True)[1]))[::-1]
        u = D.assign_positions(ds.astype(float), mnp[i], float(anp[i]), sp)
        nbulk.append(int((u <= sp.U_R).sum()))
    ok = np.all(np.isfinite(TH_e), axis=1)
    st_t = G.eval_pop(TH[keep][ok], sp, dev, gen, n_train, 4.5, "t", eval_lim, eval_lim)
    st_e = G.eval_pop(TH_e[ok], sp, dev, gen, n_train, 4.5, "e", eval_lim, eval_lim)
    at = sp.unpack(TH[keep][ok])[1]; ae = sp.unpack(TH_e[ok])[1]
    bt = 2 * at / (at + 1); be = 2 * ae / (ae + 1)
    # degree-distribution W1 (true vs estimated)
    d1 = st_t.get("_degpool", np.zeros(0)); d2 = st_e.get("_degpool", np.zeros(0))
    q = np.linspace(0.01, 0.99, 99)
    w1 = (float(np.abs(np.quantile(np.log1p(d1), q) - np.quantile(np.log1p(d2), q)).mean())
          if len(d1) > 50 and len(d2) > 50 else float("nan"))
    return dict(R=R, nbulk=np.mean(nbulk), beta_mae=float(np.abs(be - bt).mean()),
                beta_t=st_t["beta_real"], beta_e=st_e["beta_real"],
                tr_t=st_t["transitivity"], tr_e=st_e["transitivity"],
                as_t=st_t["assortativity"], as_e=st_e["assortativity"], w1=w1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--Rs", type=float, nargs="+", default=[25, 50, 100, 200, 400])
    ap.add_argument("--n_train", type=int, default=300)
    ap.add_argument("--M", type=int, default=150)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    gen = torch.Generator(device=dev); gen.manual_seed(0)
    print(f"n_train={a.n_train}  M={a.M}\n")
    hdr = (f"{'R':>6} {'n_bulk':>9} | {'beta_t':>7} {'beta_e':>7} {'MAE':>6} | "
           f"{'trans_t':>8} {'trans_e':>8} | {'assort_t':>9} {'assort_e':>9} | {'degW1':>7}")
    print(hdr); print("-" * len(hdr))
    for R in a.Rs:
        r = run_R(R, a.n_train, a.M, dev, gen)
        if r is None:
            print(f"{R:>6.0f}  (too few samples)"); continue
        print(f"{r['R']:>6.0f} {r['nbulk']:9.0f} | {r['beta_t']:7.3f} {r['beta_e']:7.3f} "
              f"{r['beta_mae']:6.3f} | {r['tr_t']:8.4f} {r['tr_e']:8.4f} | "
              f"{r['as_t']:9.4f} {r['as_e']:9.4f} | {r['w1']:7.4f}", flush=True)
    print("\n_t = true parameters, _e = estimated parameters.")
    print("      Larger R: more bulk vertices (structure capacity), fewer tail vertices (alpha accuracy).")


if __name__ == "__main__":
    main()
