"""
Synthetic graphexes with a fixed tail index.

synth_fixed_alpha(alpha, M, sp, rng) draws M graphexes with the given alpha
and random remaining parameters; it is used by slope_reg.py.

Running this script additionally builds an empirical calibration map
(alpha_hat, n) -> alpha_true on synthetic data, checks it on held-out synthetic
samples, and applies it to edge-count extrapolation on real networks. This
calibration experiment is not used in the paper.

Usage:
    python alpha_calib.py --data data
"""

import argparse, json, os
import numpy as np
import torch
import degfit as D
import graphex_fm as G
from real_adequacy import load_snap, subsample


def synth_fixed_alpha(alpha, M, sp, rng):
    """Generate M graphexes with fixed alpha (other parameters random)."""
    out = np.zeros((M, sp.dim))
    for m in range(M):
        logc = rng.uniform(-1.2, -0.15)
        bump = 0.25 * np.sin(rng.uniform(0, 2 * np.pi) + 2.0 * sp.ctr) * rng.uniform(0, 1)
        lam = np.minimum(logc - alpha * sp.ctr + bump, -0.05)
        lam = np.minimum.accumulate(lam)
        z = (sp.ctr > rng.uniform(0.3, 0.7) * sp.U_R).astype(float)
        kap = -rng.uniform(0.0, 1.4) * np.abs(z[:, None] - z[None, :])
        kap -= rng.uniform(0.0, 0.3) * np.abs(sp.ctr[:, None] - sp.ctr[None, :])
        out[m] = sp.pack(lam, alpha, kap)
    return out


def fit_batch(degs, sp, dev):
    K = int(min(max(max(d.max() for d in degs) + 5, 40), 600))
    H = torch.stack([D.deg_hist(torch.as_tensor(d, device=dev, dtype=torch.float32), K)
                     for d in degs])
    _, ah = D.fit_degree_dist(H, sp, dev)
    return ah.cpu().numpy()


def build_calibration(sp, dev, gen, alphas, ns, M, rng):
    """Return calib[n] = (hat_means [sorted], alpha_trues [matching])."""
    calib = {}
    for n in ns:
        degs, atr = [], []
        for al in alphas:
            TH = synth_fixed_alpha(al, M, sp, np.random.default_rng(rng.integers(1 << 30)))
            for m in range(M):
                lam, a_, kap = sp.unpack(TH[m])
                lt = torch.as_tensor(lam, device=dev, dtype=torch.float32)
                kt = torch.as_tensor(np.minimum(kap, 0.0), device=dev, dtype=torch.float32)
                try:
                    nu = G.nu_for_n(lam, float(a_), sp, n, dev)
                    nn, ee, deg = G.sample_graph(lt, float(a_), kt, sp, nu, dev, gen)
                except Exception:
                    nn = 0
                if nn < 40:
                    continue
                degs.append(deg.cpu().numpy()); atr.append(al)
        if len(degs) < 20:
            continue
        ah = fit_batch(degs, sp, dev)
        atr = np.array(atr)
        hats, trues = [], []
        for al in alphas:
            m = (atr == al) & np.isfinite(ah)
            if m.sum() >= 5:
                hats.append(float(np.mean(ah[m]))); trues.append(al)
        if len(hats) >= 3:
            o = np.argsort(hats)
            calib[n] = (np.array(hats)[o], np.array(trues)[o])
            print(f"  n={n:>5}: " + "  ".join(
                f"{t:.1f}->{h:.2f}" for h, t in zip(calib[n][0], calib[n][1])), flush=True)
    return calib


def correct_alpha(a_hat, n_obs, calib):
    """Bilinear: interpolate hat->true at each n, then interpolate over log n."""
    if not np.isfinite(a_hat):
        return a_hat
    ns = sorted(calib)
    vals = [np.interp(a_hat, calib[n][0], calib[n][1]) for n in ns]
    return float(np.interp(np.log(max(n_obs, 1)), np.log(ns), vals))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alphas", type=float, nargs="+",
                    default=[1.2, 1.5, 1.8, 2.2, 2.6, 3.2])
    ap.add_argument("--ns", type=int, nargs="+", default=[100, 200, 400, 800, 1600, 3200])
    ap.add_argument("--M", type=int, default=25)
    ap.add_argument("--data", type=str, default="data")
    ap.add_argument("--fracs", type=float, nargs="+", default=[0.10, 0.20, 0.30])
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    gen = torch.Generator(device=dev); gen.manual_seed(0)
    rng = np.random.default_rng(0)
    sp = G.Spec(B=16)

    print("=== 1) Calibrate on synthetic data (alpha_true -> alpha_hat) ===")
    calib = build_calibration(sp, dev, gen, a.alphas, a.ns, a.M, rng)
    json.dump({str(k): [v[0].tolist(), v[1].tolist()] for k, v in calib.items()},
              open("alpha_calib.json", "w"), indent=1)

    print("\n=== 2) Check the correction on held-out synthetic samples ===")
    ho_alphas = [1.35, 1.65, 2.0, 2.4, 2.9]
    for n in [200, 400, 1600]:
        raw, cor, tru = [], [], []
        for al in ho_alphas:
            TH = synth_fixed_alpha(al, 12, sp, np.random.default_rng(rng.integers(1 << 30)))
            degs, cnt = [], []
            for m in range(12):
                lam, a_, kap = sp.unpack(TH[m])
                lt = torch.as_tensor(lam, device=dev, dtype=torch.float32)
                kt = torch.as_tensor(np.minimum(kap, 0.0), device=dev, dtype=torch.float32)
                try:
                    nu = G.nu_for_n(lam, float(a_), sp, n, dev)
                    nn, ee, deg = G.sample_graph(lt, float(a_), kt, sp, nu, dev, gen)
                except Exception:
                    nn = 0
                if nn < 40:
                    continue
                degs.append(deg.cpu().numpy()); cnt.append(nn)
            if not degs:
                continue
            ah = fit_batch(degs, sp, dev)
            for h, c in zip(ah, cnt):
                if np.isfinite(h):
                    raw.append(h); cor.append(correct_alpha(h, c, calib)); tru.append(al)
        raw, cor, tru = map(np.array, (raw, cor, tru))
        bt = 2 * tru / (tru + 1)
        br, bc = 2 * raw / (raw + 1), 2 * cor / (cor + 1)
        print(f"  n={n:>5}  raw bias {br.mean()-bt.mean():+.4f} MAE {np.abs(br-bt).mean():.4f}"
              f"   |  corrected bias {bc.mean()-bt.mean():+.4f} MAE {np.abs(bc-bt).mean():.4f}",
              flush=True)

    print("\n=== 3) Edge-count extrapolation on real networks (raw vs corrected) ===")
    files = sorted(f for f in os.listdir(a.data) if f.endswith(".txt.gz"))
    print(f"  {'dataset':>18} {'s':>5} {'R':>5} {'a_raw':>6} {'a_cor':>6} "
          f"{'err_raw':>8} {'err_cor':>8} {'graphon':>9}")
    agg_r, agg_c, agg_g = [], [], []
    for fn in files:
        edges, n1 = load_snap(os.path.join(a.data, fn))
        e1 = edges.shape[0]
        for s in a.fracs:
            ns, es, deg = subsample(edges, n1, s, np.random.default_rng(7))
            if deg is None or ns < 80:
                continue
            ah = fit_batch([deg], sp, dev)[0]
            if not np.isfinite(ah):
                continue
            ac = correct_alpha(ah, ns, calib)
            R = n1 / ns
            er = abs(es * R ** (2 * ah / (ah + 1)) - e1) / e1
            ec = abs(es * R ** (2 * ac / (ac + 1)) - e1) / e1
            eg = abs(es * R ** 2 - e1) / e1
            agg_r.append(er); agg_c.append(ec); agg_g.append(eg)
            print(f"  {fn.replace('.txt.gz',''):>18} {s:5.2f} {R:5.1f} {ah:6.2f} {ac:6.2f} "
                  f"{er*100:7.1f}% {ec*100:7.1f}% {eg*100:8.0f}%", flush=True)
    if agg_r:
        print(f"\n  median error: raw {np.median(agg_r)*100:.1f}%   "
              f"corrected {np.median(agg_c)*100:.1f}%   graphon {np.median(agg_g)*100:.0f}%")


if __name__ == "__main__":
    main()
