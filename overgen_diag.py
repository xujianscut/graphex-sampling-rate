"""
Diagnostic for naive generation (Sec. 6.8): analytic versus sampled edge counts.

For each network and subsampling fraction, the script fits the subsampled
graphs, takes the parameter with the median alpha, solves for the scale nu
that gives n_full vertices, and reports:
  - the analytic edge count nu^2 S^2 / 2 (S = int psi)
  - the edge count of a sampled graph
  - whether the sampler's point cap (max_pts = 3e6) is triggered
    (expected number of points lam_pois versus the cap)
  - the ratios of analytic and sampled edge counts to the real edge count

If the analytic and sampled counts agree, the edge-count error of naive
generation comes from the estimated parameters (S), not from the sampler.
If the analytic count is close to the real one while the sampled count is
not, or the cap is triggered, the sampler is responsible.

Usage:
    python overgen_diag.py --data data --fracs 0.10 0.25
"""

import argparse, math, os
import numpy as np
import torch
import degfit as D
import graphex_fm as G
from real_adequacy import load_snap, subsample


def analytic_e(lam, alpha, sp, nu):
    """e_nu = nu^2 (int psi)^2 / 2 (leading rank-1 term; kappa <= 0 only reduces it)."""
    S = G.S_of(np.asarray(lam, float), float(alpha), sp, "cpu")
    return 0.5 * nu ** 2 * S ** 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, default="data")
    ap.add_argument("--nets", type=str, nargs="+",
                    default=["ca-CondMat", "p2p-Gnutella25", "ca-GrQc", "as20000102"])
    ap.add_argument("--fracs", type=float, nargs="+", default=[0.10, 0.25])
    ap.add_argument("--M", type=int, default=120)
    ap.add_argument("--R", type=float, default=100.0)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    gen = torch.Generator(device=dev); gen.manual_seed(0)
    sp = G.Spec(B=16, R=a.R)

    print(f"{'network':>16} {'s':>5} {'n_s':>6} {'alpha':>6} {'nu':>9} "
          f"{'N points':>10} {'trunc?':>6} {'e_analyt':>10} {'e_sampled':>10} {'e_real':>9} "
          f"{'an/real':>8} {'smp/real':>8}")
    print("-" * 118)
    for net in a.nets:
        path = os.path.join(a.data, net + ".txt.gz")
        if not os.path.exists(path):
            continue
        edges, n_full = load_snap(path)
        e_real = edges.shape[0]
        for s in a.fracs:
            Hs, ns_l = [], []
            for m in range(a.M):
                rng = np.random.default_rng(1000 + m)
                ns, es, deg = subsample(edges, n_full, s, rng)
                if deg is None or ns < 80:
                    continue
                Hs.append(D.deg_hist(torch.as_tensor(deg, device=dev,
                                                     dtype=torch.float32), 400))
                ns_l.append(ns)
            if len(Hs) < 20:
                continue
            mh, ah = D.fit_degree_dist(torch.stack(Hs), sp, dev)
            TH = D.m_alpha_to_theta(mh, ah, sp)
            ok = np.all(np.isfinite(TH), axis=1)
            TH = TH[ok]
            lam_m, al_m, _ = sp.unpack(TH)
            # use the parameter with the median alpha as representative
            j = int(np.argsort(al_m)[len(al_m) // 2])
            lam, al = lam_m[j], float(al_m[j])
            lt = torch.as_tensor(lam, device=dev, dtype=torch.float32)
            kt = torch.zeros(sp.B, sp.B, device=dev)
            nu = G.nu_for_n(lam, al, sp, n_full, dev)
            e_an = analytic_e(lam, al, sp, nu)
            # number of points and truncation check inside the sampler (same logic as sample_graph)
            S = G.S_of(lam, al, sp, dev)
            u_max = sp.U_R + (math.log(nu * S / 2e-3) + float(lam[-1])) / al
            x_max = math.exp(max(u_max, sp.U_R + 1.0)) - 1.0
            lam_pois = nu * x_max
            trunc = lam_pois > 3_000_000
            n_sm, e_sm, _ = G.sample_graph(lt, al, kt, sp, nu, dev, gen)
            print(f"{net:>16} {s:5.2f} {np.mean(ns_l):6.0f} {al:6.2f} {nu:9.2f} "
                  f"{lam_pois:10.3g} {'YES' if trunc else 'no':>6} "
                  f"{e_an:10.0f} {e_sm:10d} {e_real:9d} "
                  f"{e_an/e_real:8.2f} {e_sm/e_real:8.2f}", flush=True)
        print()

    print("analytic ~ sampled, both far from real -> error comes from the estimated S;")
    print("      analytic close to real but sampled not, or trunc=YES -> sampler issue.")


if __name__ == "__main__":
    main()
