"""
Theta-space generator helpers and a multi-snapshot corpus experiment.

Helpers (used by theta_baselines.py):
  gen_theta    : draw theta samples from a flow (CFM) or from simple theta-space
                 baselines (full-covariance Gaussian, diagonal Gaussian, KDE,
                 bootstrap)
  theta_valid  : validity check of theta as a graphex (alpha in range,
                 monotone non-increasing lambda, ell <= 0)
  energy_dist  : energy distance between two theta samples (sensitive to the
                 joint structure, not only to marginal spread)

Running the script builds a corpus from several snapshots of the same network
family (subsampling each snapshot, estimating theta, training the flow) and
compares the spread of generated alpha with the spread of the corpus, the
validity rate, the energy distance to held-out snapshots, and leave-one-out
coverage.

Usage:
    python corpus_fm.py --data data --families "oregon1_*" "p2p-Gnutella*"
"""

import argparse, os, glob
import numpy as np
import torch
import degfit as D
import graphex_fm as G
from real_adequacy import load_snap, subsample


def corpus_theta(files, sp, dev, s, per_net, K=400):
    """Subsample per_net graphs from each snapshot and estimate theta in batch.
    Returns (TH, index of the snapshot each row comes from, meta)."""
    Hs, owner, meta = [], [], []
    for fi, path in enumerate(files):
        edges, n_full = load_snap(path)
        for m in range(per_net):
            rng = np.random.default_rng(7000 + 131 * fi + m)
            ns, es, deg = subsample(edges, n_full, s, rng)
            if deg is None or ns < 80:
                continue
            Hs.append(D.deg_hist(torch.as_tensor(deg, device=dev,
                                                 dtype=torch.float32), K))
            owner.append(fi)
        meta.append((os.path.basename(path).replace(".txt.gz", ""), n_full,
                     edges.shape[0]))
    if len(Hs) < 30:
        return None, None, meta
    mh, ah = D.fit_degree_dist(torch.stack(Hs), sp, dev)
    TH = D.m_alpha_to_theta(mh, ah, sp)
    owner = np.array(owner)
    ok = np.all(np.isfinite(TH), axis=1)
    return TH[ok], owner[ok], meta


def gen_alphas(TH, sp, dev, steps, n_gen, seed=0):
    net, mu, sd = G.train_fm(TH, dev, steps=steps, seed=seed)
    Gth = G.gen_fm(net, mu, sd, n_gen, TH.shape[1], dev, seed=100 + seed)
    _, al, _ = sp.unpack(Gth)
    al = al[np.isfinite(al) & (al > 1.02) & (al < 6.0)]
    return al


def gen_simple(TH, sp, n_gen, kind, seed=0):
    """Simple theta-space baselines (gauss, diag, kde, bootstrap).
    Returns the alpha values of the generated samples."""
    rng = np.random.default_rng(seed)
    if kind == "gauss":                       # full-covariance Gaussian
        mu = TH.mean(0); C = np.cov(TH.T) + 1e-6 * np.eye(TH.shape[1])
        S = rng.multivariate_normal(mu, C, size=n_gen)
    elif kind == "diag":                      # diagonal Gaussian (independent dims)
        S = TH.mean(0) + rng.normal(size=(n_gen, TH.shape[1])) * TH.std(0)
    elif kind == "kde":                       # Gaussian KDE (Scott bandwidth)
        idx = rng.integers(0, TH.shape[0], n_gen)
        h = TH.shape[0] ** (-1.0 / (TH.shape[1] + 4))
        S = TH[idx] + rng.normal(size=(n_gen, TH.shape[1])) * TH.std(0) * h
    elif kind == "bootstrap":                 # resample training thetas (memorization reference)
        S = TH[rng.integers(0, TH.shape[0], n_gen)]
    else:
        raise ValueError(kind)
    _, al, _ = sp.unpack(S)
    return al[np.isfinite(al) & (al > 1.02) & (al < 6.0)]


def theta_valid(TH, sp):
    """Whether each theta is a valid graphex: alpha in range, lambda
    non-increasing, ell <= 0."""
    lam, al, kap = sp.unpack(TH)
    ok = np.isfinite(TH).all(1) & (al > 1.05) & (al < 6.0)
    ok &= (np.diff(lam, axis=1) <= 1e-6).all(1)                  # non-increasing
    ell = lam[:, :, None] + lam[:, None, :] + np.minimum(kap, 0.0)
    ok &= (ell <= 1e-6).all((1, 2))                              # ell <= 0
    return ok


def energy_dist(X, Y, rng, m=400):
    """Energy distance over the full theta space (sensitive to joint
    structure, unlike the marginal spread)."""
    X = X[rng.choice(len(X), min(m, len(X)), replace=False)]
    Y = Y[rng.choice(len(Y), min(m, len(Y)), replace=False)]
    def pd(A, B):
        return np.sqrt(np.maximum(((A[:, None, :] - B[None, :, :]) ** 2).sum(-1), 0))
    return float(2 * pd(X, Y).mean() - pd(X, X).mean() - pd(Y, Y).mean())


def gen_theta(TH, sp, dev, steps, n_gen, kind, seed=0):
    """Return a matrix of generated thetas (not only alpha), for the validity
    and energy-distance metrics."""
    if kind == "flow":
        net, mu, sd = G.train_fm(TH, dev, steps=steps, seed=seed)
        return G.gen_fm(net, mu, sd, n_gen, TH.shape[1], dev, seed=100 + seed)
    rng = np.random.default_rng(seed)
    if kind == "gauss":
        C = np.cov(TH.T) + 1e-6 * np.eye(TH.shape[1])
        return rng.multivariate_normal(TH.mean(0), C, size=n_gen)
    if kind == "diag":
        return TH.mean(0) + rng.normal(size=(n_gen, TH.shape[1])) * TH.std(0)
    if kind == "kde":
        h = TH.shape[0] ** (-1.0 / (TH.shape[1] + 4))
        return TH[rng.integers(0, len(TH), n_gen)] + \
            rng.normal(size=(n_gen, TH.shape[1])) * TH.std(0) * h
    if kind == "bootstrap":
        return TH[rng.integers(0, len(TH), n_gen)]
    raise ValueError(kind)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, default="data")
    ap.add_argument("--families", type=str, nargs="+",
                    default=["oregon1_*", "p2p-Gnutella*"])
    ap.add_argument("--s", type=float, default=0.25)
    ap.add_argument("--per_net", type=int, default=60)
    ap.add_argument("--steps", type=int, default=25000)
    ap.add_argument("--n_gen", type=int, default=400)
    ap.add_argument("--R", type=float, default=100.0)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    sp = G.Spec(B=16, R=a.R)

    for fam in a.families:
        files = sorted(glob.glob(os.path.join(a.data, fam + ".txt.gz")))
        if len(files) < 3:
            continue
        print(f"\n===== corpus family {fam}: {len(files)} snapshots =====", flush=True)
        TH, owner, meta = corpus_theta(files, sp, dev, a.s, a.per_net)
        if TH is None:
            print("  not enough corpus samples"); continue
        _, al_corpus, _ = sp.unpack(TH)
        # median alpha per snapshot: the actual heterogeneity of the corpus
        per_net_alpha = np.array([np.median(al_corpus[owner == i])
                                  for i in range(len(files))
                                  if (owner == i).sum() > 3])
        print(f"  training thetas: {TH.shape[0]}; per-snapshot median alpha "
              f"{np.array2string(per_net_alpha, precision=2)}")
        print(f"  corpus alpha: mean {al_corpus.mean():.3f}  std {al_corpus.std():.3f}"
              f"   (between-snapshot std {per_net_alpha.std():.3f})", flush=True)

        # Flow trained on the corpus
        ag = gen_alphas(TH, sp, dev, a.steps, a.n_gen)
        # Control: corpus collapsed to its mean (lower reference for the spread)
        TH_c = np.repeat(TH.mean(0, keepdims=True), TH.shape[0], axis=0)
        ac = gen_alphas(TH_c, sp, dev, a.steps, a.n_gen, seed=1)

        def summarize(av, name):
            if len(av) < 10:
                print(f"  {name:>14}: (too few samples)"); return
            lo, hi = np.percentile(av, [5, 95])
            cov = float(np.mean((per_net_alpha >= lo) & (per_net_alpha <= hi)))
            print(f"  {name:>14}: std {av.std():.3f}  "
                  f"spread ratio {av.std()/max(al_corpus.std(),1e-9):.2f}  "
                  f"[5%,95%]=[{lo:.2f},{hi:.2f}]  coverage {cov*100:.0f}%", flush=True)
        summarize(ag, "flow (ours)")
        summarize(ac, "collapse ctrl")
        for kind in ["gauss", "diag", "kde", "bootstrap"]:
            summarize(gen_simple(TH, sp, a.n_gen, kind), kind)

        # Joint-structure metrics: validity rate and energy distance to held-out snapshots.
        # Energy distance to the training corpus would reward memorization
        # (bootstrap gets 0 by construction), so snapshots are held out.
        n_hold = max(2, len(files) // 3)
        held = set(range(len(files))[-n_hold:])
        tr = np.array([o not in held for o in owner])
        TH_tr, TH_ho = TH[tr], TH[~tr]
        print(f"\n  held out {n_hold} snapshots (train {tr.sum()} / held-out {(~tr).sum()} thetas)")
        print(f"  {'generator':>14} {'valid':>8} {'energy (held-out)':>18}")
        rng_e = np.random.default_rng(0)
        for kind in ["flow", "gauss", "diag", "kde", "bootstrap"]:
            Gt = gen_theta(TH_tr, sp, dev, a.steps, a.n_gen, kind)
            v = theta_valid(Gt, sp)
            ed = energy_dist(Gt[v] if v.sum() > 20 else Gt, TH_ho, rng_e)
            print(f"  {kind:>14} {v.mean()*100:7.0f}% {ed:18.4f}", flush=True)
        print(f"  {'(train corpus)':>14} {'':>8} "
              f"{energy_dist(TH_tr, TH_ho, rng_e):18.4f}   <- attainable floor", flush=True)

        # Leave-one-snapshot-out coverage
        if len(files) >= 5:
            covers = []
            for held in range(len(files)):
                m = owner != held
                if m.sum() < 30 or (owner == held).sum() < 4:
                    continue
                agh = gen_alphas(TH[m], sp, dev, max(a.steps // 3, 4000),
                                 a.n_gen, seed=2 + held)
                lo_h, hi_h = np.percentile(agh, [5, 95])
                a_held = float(np.median(al_corpus[owner == held]))
                covers.append(lo_h <= a_held <= hi_h)
            if covers:
                print(f"  leave-one-out coverage = {np.mean(covers)*100:.0f}%  "
                      f"({sum(covers)}/{len(covers)} held-out snapshots covered)",
                      flush=True)

    print("\nSpread ratio (generated/corpus) near 1: the flow reproduces within-family heterogeneity;")
    print("      a ratio near the collapse control: the generated alpha collapses to the mean.")


if __name__ == "__main__":
    main()
