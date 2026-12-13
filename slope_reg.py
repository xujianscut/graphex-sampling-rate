"""
Tail-index estimation on synthetic graphexes with known alpha.

Graphs are sampled at size n from synthetic graphexes with a fixed alpha
(synth_fixed_alpha from alpha_calib.py) over a grid of true alphas, the degree
distribution is fitted, and the script reports, for each gamma, the slope of
alpha_hat regressed on alpha_true (1 = no shrinkage), the beta bias and MAE,
the correlation, and the mean alpha_hat per true alpha.

With gamma = 0 this is the plain degree fit and gives the saturation curve of
Fig. 2. gamma > 0 adds an optional penalty gamma * (last bulk slope - alpha)^2
that enforces slope continuity at the bulk/tail boundary u = U_R; this
penalty is not used in the paper.

Usage:
    python slope_reg.py --gammas 0 --alphas 1.3 1.7 2.2 2.8 3.4 --n 300
"""

import argparse, math
import numpy as np
import torch
import degfit as D
import graphex_fm as G


def fit_with_slope_reg(hist, sp, dev, gamma, alpha_grid=None, steps=260, lr=0.08):
    """degfit.fit_degree_dist with an optional slope-continuity penalty at the
    bulk/tail boundary (gamma = 0 disables it)."""
    M, K = hist.shape
    B = sp.B
    kk = torch.arange(1, K + 1, device=dev, dtype=torch.float32)
    ed = torch.as_tensor(sp.edges, device=dev, dtype=torch.float32)
    dx = ed[1:].exp() - ed[:-1].exp()
    H = torch.as_tensor(hist, device=dev, dtype=torch.float32)
    if alpha_grid is None:
        alpha_grid = np.linspace(1.08, 4.2, 30)
    ctr = torch.as_tensor(sp.ctr, device=dev, dtype=torch.float32)
    du = float(ctr[-1] - ctr[-2])

    best_loss = torch.full((M,), float("inf"), device=dev)
    best_m = torch.zeros(M, B, device=dev)
    best_a = torch.full((M,), float("nan"), device=dev)
    d_mean = (H * kk[None, :]).sum(1) / H.sum(1).clamp_min(1.0)

    for alpha in alpha_grid:
        m0 = torch.log(d_mean.clamp_min(0.3))[:, None] - alpha * ctr[None, :]
        head = m0[:, :1].clone().requires_grad_(True)
        delta = torch.zeros(M, B - 1, device=dev, requires_grad=True)
        with torch.no_grad():
            d0 = (m0[:, :-1] - m0[:, 1:]).clamp_min(1e-3)
            delta.copy_(torch.log(torch.expm1(d0).clamp_min(1e-6)))
        opt = torch.optim.Adam([head, delta], lr=lr)
        for t in range(steps):
            m = torch.cat([head, head - torch.cumsum(
                torch.nn.functional.softplus(delta), 1)], 1)
            N = D.model_Nk(m, float(alpha), kk, dx, sp.U_R).clamp_min(1e-12)
            loss = (N - H * torch.log(N)).sum(1)
            if gamma > 0:                                   # last bulk slope vs alpha
                slope = (m[:, -2] - m[:, -1]) / du
                loss = loss + gamma * (slope - float(alpha)) ** 2
            opt.zero_grad(); loss.sum().backward(); opt.step()
        with torch.no_grad():
            m = torch.cat([head, head - torch.cumsum(
                torch.nn.functional.softplus(delta), 1)], 1)
            N = D.model_Nk(m, float(alpha), kk, dx, sp.U_R).clamp_min(1e-12)
            L = (N - H * torch.log(N)).sum(1)
            if gamma > 0:
                slope = (m[:, -2] - m[:, -1]) / du
                L = L + gamma * (slope - float(alpha)) ** 2
            upd = L < best_loss
            best_loss = torch.where(upd, L, best_loss)
            best_a = torch.where(upd, torch.full_like(best_a, float(alpha)), best_a)
            best_m = torch.where(upd[:, None], m, best_m)
    return best_m, best_a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gammas", type=float, nargs="+", default=[0, 0.3, 1, 3, 10, 30, 100])
    ap.add_argument("--alphas", type=float, nargs="+", default=[1.3, 1.7, 2.2, 2.8, 3.4])
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--M", type=int, default=24)
    ap.add_argument("--R", type=float, default=100.0)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    gen = torch.Generator(device=dev); gen.manual_seed(0)
    sp = G.Spec(B=16, R=a.R)

    # synthetic data with fixed alpha (over the alpha grid), to measure shrinkage
    from alpha_calib import synth_fixed_alpha
    degs, atr = [], []
    for al in a.alphas:
        TH = synth_fixed_alpha(al, a.M, sp, np.random.default_rng(int(al * 1000)))
        for m in range(a.M):
            lam, a_, kap = sp.unpack(TH[m])
            lt = torch.as_tensor(lam, device=dev, dtype=torch.float32)
            kt = torch.as_tensor(np.minimum(kap, 0.0), device=dev, dtype=torch.float32)
            try:
                nu = G.nu_for_n(lam, float(a_), sp, a.n, dev)
                nn, ee, dg = G.sample_graph(lt, float(a_), kt, sp, nu, dev, gen)
            except Exception:
                nn = 0
            if nn < 40:
                continue
            degs.append(dg.cpu().numpy()); atr.append(al)
    K = int(min(max(max(d.max() for d in degs) + 5, 40), 600))
    H = torch.stack([D.deg_hist(torch.as_tensor(d, device=dev, dtype=torch.float32), K)
                     for d in degs])
    atr = np.array(atr)
    print(f"n={a.n}  samples {len(degs)}  true alphas {a.alphas}\n")
    print(f"{'gamma':>7} {'slope':>9} {'bias':>8} {'MAE':>7} {'corr':>6} | "
          + " ".join(f"{al:>6.1f}" for al in a.alphas))
    print("-" * 78)
    for g in a.gammas:
        _, ah = fit_with_slope_reg(H, sp, dev, g)
        av = np.clip(ah.cpu().numpy(), 1.02, 6.0)
        ok = np.isfinite(av)
        # shrinkage slope: slope of alpha_hat regressed on alpha_true (1 = no shrinkage)
        sl = np.polyfit(atr[ok], av[ok], 1)[0]
        bt = 2 * atr / (atr + 1); be = 2 * av / (av + 1)
        means = [av[ok & (atr == al)].mean() for al in a.alphas]
        print(f"{g:>7.1f} {sl:9.3f} {(be-bt)[ok].mean():+8.4f} "
              f"{np.abs(be-bt)[ok].mean():7.4f} {np.corrcoef(av[ok],atr[ok])[0,1]:6.3f} | "
              + " ".join(f"{x:6.2f}" for x in means), flush=True)
    print("\nslope: regression slope of alpha_hat on alpha_true (1 = no shrinkage); bias/MAE on beta."
          "\n      Right-hand columns: mean alpha_hat for each true alpha.")


if __name__ == "__main__":
    main()
