"""
Single-pass rank-one inversion versus iterating to marginal consistency
(Sec. 6.9, Table 10).

The degree likelihood constrains the marginal mu(x) = int W(x,y) dy, and the
single-pass estimator inverts psi from the rank-one relation mu = psi * int psi.
In general mu(x) = psi(x) int psi(y) K(x,y) dy, so with a non-trivial K the
rank-one inversion is not self-consistent. The iterated variant is

  psi^{t+1}(x) = mu_hat(x) / int psi^t(y) K(x,y) dy      (enforce marginal consistency)

with K held at its estimate (estimate_kappa depends only on the fitted
marginal and alpha, so re-running it returns the same K). The script reports beta MAE, beta, transitivity,
assortativity, mean degree and degree W1 for single-pass (0 iterations) and
for several iteration counts.

Usage:
    python fixedpoint.py --iters 0 1 3 8
"""

import argparse, math
import numpy as np
import torch
import degfit as D
import graphex_fm as G


def psi_from_mu_K(mu_bulk, alpha, kap, sp, iters=1):
    """Given mu (bulk bin values + tail exponent) and K, iterate psi towards
    marginal consistency mu(x) = psi(x) * int psi(y) K(x,y) dy.
    Returns lambda = log psi (bulk bin values)."""
    dx = np.exp(sp.edges[1:]) - np.exp(sp.edges[:-1])
    mu = np.exp(np.asarray(mu_bulk, float))
    a = float(alpha)
    # initial value: rank-one inversion
    Imu = float((mu * dx).sum() + math.exp(mu_bulk[-1] + sp.U_R) / max(a - 1.0, 1e-6))
    psi = mu / math.sqrt(max(Imu, 1e-12))
    K = np.exp(np.minimum(np.asarray(kap, float), 0.0))
    for _ in range(iters):
        # int psi(y) K(x,y) dy: sum over bulk bins; in the tail K=1 and the integral is analytic
        tail_int = psi[-1] * math.exp(sp.U_R) / max(a - 1.0, 1e-6)
        denom = (K * (psi * dx)[None, :]).sum(1) + tail_int
        psi = mu / np.clip(denom, 1e-12, None)
    lam = np.log(np.clip(psi, 1e-12, None))
    return np.minimum.accumulate(np.minimum(lam, -0.02))


def evaluate(TH, sp, dev, gen, n_small, ratio, tag, lim=120):
    st = G.eval_pop(TH, sp, dev, gen, n_small, ratio, tag, lim, lim)
    return st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--M", type=int, default=250)
    ap.add_argument("--n_small", type=int, default=300)
    ap.add_argument("--ratio", type=float, default=4.5)
    ap.add_argument("--iters", type=int, nargs="+", default=[0, 1, 3, 8])
    ap.add_argument("--R", type=float, default=100.0)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    gen = torch.Generator(device=dev); gen.manual_seed(0)
    sp = G.Spec(B=16, R=a.R)

    TH_true = G.synth_theta(a.M, sp, np.random.default_rng(3))
    H, keep, EIs = [], [], []
    for m in range(a.M):
        lam, al, kap = sp.unpack(TH_true[m])
        lt = torch.as_tensor(lam, device=dev, dtype=torch.float32)
        kt = torch.as_tensor(np.minimum(kap, 0.0), device=dev, dtype=torch.float32)
        try:
            nu = G.nu_for_n(lam, float(al), sp, a.n_small, dev)
            n, e, deg, ei = G.sample_graph(lt, float(al), kt, sp, nu, dev, gen,
                                           return_edges=True)
        except Exception:
            n = 0
        if n < 40 or ei is None or ei.shape[1] < 40:
            continue
        H.append(D.deg_hist(deg, 400)); keep.append(m); EIs.append(ei)
    H = torch.stack(H); keep = np.array(keep)
    mh, ah = D.fit_degree_dist(H, sp, dev)
    mnp = mh.cpu().numpy(); anp = ah.cpu().numpy()

    st_t = evaluate(TH_true[keep], sp, dev, gen, a.n_small, a.ratio, "true")
    at = sp.unpack(TH_true[keep])[1]
    bt = 2 * at / (at + 1)
    print(f"true: beta {st_t['beta_real']:.3f}  trans {st_t['transitivity']:.4f}  "
          f"assort {st_t['assortativity']:.4f}  meandeg {st_t['mean_deg']:.2f}\n")
    print(f"{'method':>8} {'beta MAE':>9} {'beta':>7} {'trans':>8} {'assort':>9} "
          f"{'meandeg':>8} {'degW1':>7}")
    print("-" * 66)

    dtrue = st_t.get("_degpool", np.zeros(0))
    q = np.linspace(0.01, 0.99, 99)
    for it in a.iters:
        TH_e = np.zeros((len(keep), sp.dim))
        for i in range(len(keep)):
            kh = D.estimate_kappa(EIs[i], mnp[i], float(anp[i]), sp, dev)
            if it == 0:                                   # single-pass: rank-one inversion
                th = D.m_alpha_to_theta(mh[i:i+1], ah[i:i+1], sp)[0]
                lam_i = th[:sp.B]
            else:                                         # iterate to marginal consistency
                lam_i = psi_from_mu_K(mnp[i], float(anp[i]), kh, sp, iters=it)
                # re-estimate K (estimate_kappa takes the fitted marginal and alpha as inputs)
                kh = D.estimate_kappa(EIs[i], mnp[i], float(anp[i]), sp, dev)
            TH_e[i] = sp.pack(lam_i, float(np.clip(anp[i], 1.05, 4.0)), kh)
        ok = np.all(np.isfinite(TH_e), axis=1)
        st = evaluate(TH_e[ok], sp, dev, gen, a.n_small, a.ratio, f"it{it}")
        ae = sp.unpack(TH_e[ok])[1]; be = 2 * ae / (ae + 1)
        mae = float(np.abs(be - bt[ok]).mean())
        dp = st.get("_degpool", np.zeros(0))
        w1 = (float(np.abs(np.quantile(np.log1p(dtrue), q)
                           - np.quantile(np.log1p(dp), q)).mean())
              if len(dtrue) > 50 and len(dp) > 50 else float("nan"))
        tagn = "single-pass" if it == 0 else f"fixed-pt x{it}"
        print(f"{tagn:>8} {mae:9.4f} {st['beta_real']:7.3f} {st['transitivity']:8.4f} "
              f"{st['assortativity']:9.4f} {st['mean_deg']:8.2f} {w1:7.4f}", flush=True)

    print("\nRows close to single-pass: the rank-one approximation has little effect;")
    print("      differences across rows: effect of enforcing marginal consistency.")


if __name__ == "__main__":
    main()
