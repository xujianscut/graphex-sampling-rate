"""
Anchored generation (Sec. 5.2, Eq. 15; Sec. 6.8, Table 8).

Naive generation solves for nu so that the expected number of non-isolated
vertices equals n_full. Then e ~ nu^2 ~ n_full^beta, so

    e_gen / e_real ~ n_full^(beta_hat - beta),

i.e. the effective extrapolation factor is n_full itself rather than the
subsampling ratio n_full / n_s, which makes naive generation sensitive to
errors in alpha_hat.

Anchored generation fixes two targets at once:
  edges    : e = e_s * R^beta, with R = n_full / n_s (the extrapolation formula)
  vertices : n = n_full
It rescales psi -> c * psi (a constant shift of lambda) and solves for (nu, c).
Scale errors cancel in the ratio, leaving only the effect of the exponent error
over n_full / n_s.

The script reports, for each network and subsampling fraction, the ratio
e_gen / e_real and its absolute error for naive and anchored generation.

Usage:
    python anchor_test.py --data data --fracs 0.10 0.25
"""

import argparse, math, os
import numpy as np
import torch
import degfit as D
import graphex_fm as G
from real_adequacy import load_snap, subsample


def fit_pool(edges, n_full, s, sp, dev, M, seed0=1000):
    """Fit M subsampled graphs in batch; returns (TH, mean n_s, mean e_s)."""
    Hs, ns_l, es_l = [], [], []
    for m in range(M):
        rng = np.random.default_rng(seed0 + m)
        ns, es, deg = subsample(edges, n_full, s, rng)
        if deg is None or ns < 80:
            continue
        Hs.append(D.deg_hist(torch.as_tensor(deg, device=dev, dtype=torch.float32), 400))
        ns_l.append(ns); es_l.append(es)
    if len(Hs) < 20:
        return None, None, None
    mh, ah = D.fit_degree_dist(torch.stack(Hs), sp, dev)
    TH = D.m_alpha_to_theta(mh, ah, sp)
    ok = np.all(np.isfinite(TH), axis=1)
    return TH[ok], float(np.mean(ns_l)), float(np.mean(es_l))


def n_of(lam, alpha, sp, nu, c):
    """Number of non-isolated vertices at scale nu after rescaling
    psi -> c*psi (so mu -> c^2 mu)."""
    lb = np.asarray(lam, float); a = float(alpha)
    S = G.S_of(lb, a, sp, "cpu")
    U = np.linspace(0.0, sp.U_R + 40.0 / max(a, 1e-3), 4000)
    lamv = np.where(U <= sp.U_R,
                    lb[np.clip(np.searchsorted(sp.edges[1:-1], U), 0, sp.B - 1)],
                    lb[-1] - a * (U - sp.U_R))
    mu = np.exp(lamv) * S * c ** 2
    return nu * np.trapezoid((1.0 - np.exp(-nu * mu)) * np.exp(U), U)


def anchor2(lam, alpha, sp, dev, n_s, e_s_obs, n_full):
    """
    Anchored generation constraining both the vertex count and the edge count.
      edge constraint  : e = nu^2 (cS)^2 / 2 = e_tgt  =>  nu*c = sqrt(2 e_tgt)/S =: A (fixed)
      vertex constraint: n(nu, c=A/nu) = n_full       =>  1-D root finding in nu
    e_tgt is the extrapolation e_s_obs * R^beta (Eq. 15).
    Returns (shifted lambda, nu).
    """
    a = float(alpha)
    R = n_full / max(n_s, 1.0)
    beta = 2 * a / (a + 1)
    e_tgt = e_s_obs * R ** beta
    S = G.S_of(np.asarray(lam, float), a, sp, dev)
    A = math.sqrt(2.0 * e_tgt) / max(S, 1e-12)
    lo, hi = A * 1e-4, A * 1e4                       # search interval for nu
    for _ in range(80):
        mid = math.sqrt(lo * hi)
        if n_of(lam, a, sp, mid, A / mid) < n_full:
            lo = mid
        else:
            hi = mid
    nu = math.sqrt(lo * hi)
    c = A / nu
    return np.minimum(np.asarray(lam, float) + math.log(max(c, 1e-12)), -0.02), nu


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, default="data")
    ap.add_argument("--nets", type=str, nargs="+",
                    default=["ca-CondMat", "p2p-Gnutella25", "ca-GrQc",
                             "as20000102", "oregon1_010526", "ca-HepTh",
                             "p2p-Gnutella08"])
    ap.add_argument("--fracs", type=float, nargs="+", default=[0.10, 0.25])
    ap.add_argument("--M", type=int, default=120)
    ap.add_argument("--R", type=float, default=100.0)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    gen = torch.Generator(device=dev); gen.manual_seed(0)
    sp = G.Spec(B=16, R=a.R)

    # columns: e_gen/e_real (naive, anchored) | absolute error in % (naive, anchored)
    print(f"{'network':>16} {'s':>5} {'alpha':>6} | {'naive':>9} {'anchored':>10} | "
          f"{'naive%':>8} {'anchored%':>9}")
    print("-" * 76)
    raw_all, anc_all = [], []
    for net in a.nets:
        path = os.path.join(a.data, net + ".txt.gz")
        if not os.path.exists(path):
            continue
        edges, n_full = load_snap(path)
        e_real = edges.shape[0]
        for s in a.fracs:
            TH, n_s, e_s = fit_pool(edges, n_full, s, sp, dev, a.M)
            if TH is None:
                continue
            lam_m, al_m, _ = sp.unpack(TH)
            j = int(np.argsort(al_m)[len(al_m) // 2])
            lam, al = lam_m[j], float(al_m[j])
            kt = torch.zeros(sp.B, sp.B, device=dev)

            # naive generation
            nu = G.nu_for_n(lam, al, sp, n_full, dev)
            _, e_raw, _ = G.sample_graph(
                torch.as_tensor(lam, device=dev, dtype=torch.float32),
                al, kt, sp, nu, dev, gen)
            # anchored generation (vertex count + edge count from the extrapolation formula)
            lam_a, nu_a = anchor2(lam, al, sp, dev, n_s, e_s, n_full)
            _, e_anc, _ = G.sample_graph(
                torch.as_tensor(lam_a, device=dev, dtype=torch.float32),
                al, kt, sp, nu_a, dev, gen)

            r_raw, r_anc = e_raw / e_real, e_anc / e_real
            raw_all.append(abs(r_raw - 1)); anc_all.append(abs(r_anc - 1))
            print(f"{net:>16} {s:5.2f} {al:6.2f} | {r_raw:9.2f} {r_anc:10.2f} | "
                  f"{abs(r_raw-1)*100:7.0f}% {abs(r_anc-1)*100:8.0f}%", flush=True)
        print()
    if raw_all:
        print(f"median error: naive {np.median(raw_all)*100:.0f}%   "
              f"anchored {np.median(anc_all)*100:.0f}%   "
              f"fraction where anchored is better {np.mean(np.array(anc_all) < np.array(raw_all))*100:.0f}%")
        print("Ratios e/real well above 1 indicate over-generation of edges.")


if __name__ == "__main__":
    main()
