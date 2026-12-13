"""
Generation on real networks (Sec. 6.8, Table 7, Fig. 6): train the flow on
subsamples of one real network and generate graphs at the full network size.

Protocol:
  1. Take a real network with n_full vertices.
  2. Keep each vertex independently with probability s_train, M times,
     giving a training corpus of graphs with about s_train * n_full vertices.
  3. Estimate theta (degree fit + kappa) on each training graph.
  4. Train the flow on theta (linear path in log space).
  5. Generate thetas and sample graphs at the full size (extrapolation by 1/s).
  6. Compare with the real full graph: n, e, transitivity, assortativity,
     largest connected component, W1 distance between log-degree distributions.

Baseline:
  graphon: a step graphon built from sorted degrees of the training graphs
  (sort-and-smooth), sampled at N = n_full. A fixed graphon has e ~ N^2.

Usage:
    python real_generate.py --data data --nets ca-GrQc ca-HepTh --s_train 0.10
"""

import argparse, os
import numpy as np
import torch
import degfit as D
import graphex_fm as G
from real_adequacy import load_snap, subsample


def graph_stats_np(edges):
    """Structural statistics from an edge array (same definitions as
    graphex_fm.graph_stats)."""
    import scipy.sparse as spa
    from scipy.sparse.csgraph import connected_components
    if edges.shape[0] < 3:
        return {}
    pairs = np.unique(np.sort(edges, axis=1), axis=0)
    ids, inv = np.unique(pairs.reshape(-1), return_inverse=True)
    n = ids.size
    r, c = inv.reshape(-1, 2).T
    A = spa.coo_matrix((np.ones(r.size), (r, c)), shape=(n, n)).tocsr()
    A = ((A + A.T) > 0).astype(np.float64)
    deg = np.asarray(A.sum(1)).ravel()
    tri = (A @ A @ A).diagonal().sum() / 6.0
    triples = float((deg * (deg - 1) / 2.0).sum())
    du, dv = deg[r], deg[c]
    x = np.concatenate([du, dv]); y = np.concatenate([dv, du])
    _, lab = connected_components(A, directed=False)
    return {"n": n, "e": int(pairs.shape[0]),
            "transitivity": float(3 * tri / triples) if triples > 0 else float("nan"),
            "assortativity": float(np.corrcoef(x, y)[0, 1]) if x.std() > 0 else float("nan"),
            "lcc_frac": float(np.bincount(lab).max() / n),
            "mean_deg": float(deg.mean()), "deg": deg}


def w1_deg(d1, d2):
    if len(d1) < 50 or len(d2) < 50:
        return float("nan")
    q = np.linspace(0.01, 0.99, 99)
    return float(np.abs(np.quantile(np.log1p(d1), q) - np.quantile(np.log1p(d2), q)).mean())


def graphon_baseline(deg_train, n_train, e_train, n_full, rng, nbin=32):
    """Step graphon from sorted degrees (sort-and-smooth), sampled at N = n_full."""
    order = np.argsort(-deg_train)
    d = deg_train[order]
    # mean degree per bin -> connection propensity of that bin (rank-1 step approximation)
    idx = np.minimum((np.arange(len(d)) * nbin) // len(d), nbin - 1)
    f = np.array([d[idx == b].mean() if (idx == b).any() else 0.0 for b in range(nbin)])
    f = f / max(np.sqrt(f.sum() * len(d) / nbin), 1e-9)          # normalize to probability scale
    # assign the n_full vertices to bins with the same proportions
    gb = np.minimum((np.arange(n_full) * nbin) // n_full, nbin - 1)
    p = np.clip(f[gb], 0, 1)
    # the dense upper triangle is too large: sample edges with a Poisson approximation (p_i p_j << 1)
    S = p.sum()
    lam = 0.5 * S ** 2
    E = rng.poisson(lam)
    if E == 0:
        return np.zeros((0, 2), dtype=int)
    w = p / max(S, 1e-12)
    a = rng.choice(n_full, size=E, p=w); b = rng.choice(n_full, size=E, p=w)
    m = a != b
    return np.stack([a[m], b[m]], 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, default="data")
    ap.add_argument("--nets", type=str, nargs="+",
                    default=["ca-GrQc", "ca-HepTh", "as20000102"])
    ap.add_argument("--s_train", type=float, default=0.15)
    ap.add_argument("--M", type=int, default=400)
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--n_gen", type=int, default=40)
    ap.add_argument("--R", type=float, default=50.0)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    gen = torch.Generator(device=dev); gen.manual_seed(0)
    sp = G.Spec(B=16, R=a.R)

    for net in a.nets:
        path = os.path.join(a.data, net + ".txt.gz")
        if not os.path.exists(path):
            continue
        edges, n_full = load_snap(path)
        real = graph_stats_np(edges)
        print(f"\n===== {net}: real full graph n={real['n']} e={real['e']} "
              f"(e/n={real['e']/real['n']:.2f}) =====", flush=True)

        # 1) Training corpus: M independent subsamples
        Hs, EIs, ns_list, deg_list = [], [], [], []
        for m in range(a.M):
            rng = np.random.default_rng(1000 + m)
            ns, es, deg = subsample(edges, n_full, a.s_train, rng)
            if deg is None or ns < 80:
                continue
            Hs.append(D.deg_hist(torch.as_tensor(deg, device=dev, dtype=torch.float32), 400))
            ns_list.append(ns); deg_list.append(deg)
            keep = rng.random(n_full) < a.s_train
            mm = keep[edges[:, 0]] & keep[edges[:, 1]]
            sub = edges[mm]
            ids, inv = np.unique(sub.reshape(-1), return_inverse=True)
            EIs.append(torch.as_tensor(inv.reshape(-1, 2).T, device=dev))
        if len(Hs) < 50:
            print("  not enough training graphs"); continue
        H = torch.stack(Hs)
        print(f"  training corpus: {len(Hs)} graphs, mean n={np.mean(ns_list):.0f} "
              f"(extrapolation factor {n_full/np.mean(ns_list):.1f}x)", flush=True)

        # 2) Estimate theta
        mh, ah = D.fit_degree_dist(H, sp, dev)
        TH = D.m_alpha_to_theta(mh, ah, sp)
        mnp = mh.cpu().numpy(); anp = ah.cpu().numpy()
        for i in range(len(Hs)):
            kh = D.estimate_kappa(EIs[i], mnp[i], float(anp[i]), sp, dev)
            TH[i] = sp.pack(TH[i][:sp.B], TH[i][sp.B], kh)
        ok = np.all(np.isfinite(TH), axis=1)
        TH = TH[ok]
        al_m = float(np.mean(sp.unpack(TH)[1]))
        print(f"  estimated thetas: {TH.shape[0]}, alpha={al_m:.2f} "
              f"beta={2*al_m/(al_m+1):.3f}", flush=True)

        # 3) Train the flow and generate thetas
        net_fm, mu, sd = G.train_fm(TH, dev, steps=a.steps, seed=0)
        Gth = G.gen_fm(net_fm, mu, sd, a.n_gen, TH.shape[1], dev, seed=1)

        # 4) Sample graphs at the full size
        rows = []
        for m in range(Gth.shape[0]):
            lam, al, kap = sp.unpack(Gth[m])
            if not (1.05 < al < 6.0) or not np.all(np.isfinite(lam)):
                continue
            lt = torch.as_tensor(lam, device=dev, dtype=torch.float32)
            kt = torch.as_tensor(np.minimum(kap, 0.0), device=dev, dtype=torch.float32)
            try:
                nu = G.nu_for_n(lam, float(al), sp, n_full, dev)
                nn, ee, dg, ei = G.sample_graph(lt, float(al), kt, sp, nu, dev, gen,
                                                return_edges=True)
            except Exception:
                continue
            if nn < 100 or ei is None or ei.shape[1] < 100:
                continue
            st = graph_stats_np(ei.cpu().numpy().T)
            if st:
                rows.append(st)
        if not rows:
            print("  generation failed"); continue

        # 5) Graphon baseline
        rng = np.random.default_rng(0)
        gb_rows = []
        for m in range(min(8, len(deg_list))):
            ge = graphon_baseline(deg_list[m], ns_list[m], None, n_full, rng)
            st = graph_stats_np(ge)
            if st:
                gb_rows.append(st)

        def agg(rs, key):
            v = [r[key] for r in rs if np.isfinite(r.get(key, np.nan))]
            return float(np.mean(v)) if v else float("nan")

        dpool = np.concatenate([r["deg"] for r in rows])[:20000]
        gpool = (np.concatenate([r["deg"] for r in gb_rows])[:20000]
                 if gb_rows else np.zeros(0))
        print(f"  {'':>12} {'n':>7} {'e':>8} {'trans':>8} {'assort':>8} "
              f"{'lcc':>7} {'meandeg':>8} {'degW1':>7}")
        print(f"  {'real':>12} {real['n']:7d} {real['e']:8d} {real['transitivity']:8.4f} "
              f"{real['assortativity']:8.4f} {real['lcc_frac']:7.3f} "
              f"{real['mean_deg']:8.2f} {0.0:7.3f}")
        print(f"  {'ours':>12} {agg(rows,'n'):7.0f} {agg(rows,'e'):8.0f} "
              f"{agg(rows,'transitivity'):8.4f} {agg(rows,'assortativity'):8.4f} "
              f"{agg(rows,'lcc_frac'):7.3f} {agg(rows,'mean_deg'):8.2f} "
              f"{w1_deg(real['deg'], dpool):7.3f}")
        if gb_rows:
            print(f"  {'graphon':>12} {agg(gb_rows,'n'):7.0f} {agg(gb_rows,'e'):8.0f} "
                  f"{agg(gb_rows,'transitivity'):8.4f} {agg(gb_rows,'assortativity'):8.4f} "
                  f"{agg(gb_rows,'lcc_frac'):7.3f} {agg(gb_rows,'mean_deg'):8.2f} "
                  f"{w1_deg(real['deg'], gpool):7.3f}")
        er_o = abs(agg(rows, 'e') - real['e']) / real['e']
        er_g = abs(agg(gb_rows, 'e') - real['e']) / real['e'] if gb_rows else float('nan')
        print(f"  relative edge-count error: ours {er_o*100:.1f}%   graphon {er_g*100:.0f}%", flush=True)


if __name__ == "__main__":
    main()
