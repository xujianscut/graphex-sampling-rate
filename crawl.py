"""
Edge-count extrapolation under non-uniform crawl designs (Sec. 6.5).

Applies the same estimators to two crawl-based sampling designs and compares
them with uniform independent node p-sampling (unif):
  bfs : breadth-first search (snowball) from random seeds until a fraction s of
        the nodes is covered; the induced subgraph is observed.
  rw  : random walk with restart (PageRank-style crawl); the induced subgraph on
        the visited nodes is observed.

The design-based oracle-s = e_s/s^2 is reported as well; s^2 is the edge
inclusion probability only under the uniform independent design, so it is not
expected to hold under crawls. The script also reports the density ratio
(sampled density / full-graph density) as a measure of degree bias. Together
these delimit where the method applies under non-uniform sampling.

Usage:
    python crawl.py --data data --out results/crawl.json
"""

import argparse, os, json
from collections import deque
import numpy as np
import torch
import degfit as D
import graphex_fm as G
from real_adequacy import load_snap

KEEP = {"as20000102", "ca-AstroPh", "ca-CondMat", "ca-GrQc", "ca-HepPh",
        "ca-HepTh", "email-Eu-core", "oregon1_010331", "oregon1_010526",
        "p2p-Gnutella04", "p2p-Gnutella08", "p2p-Gnutella25", "p2p-Gnutella31"}


def adjacency(edges, n):
    """CSR adjacency used by the crawlers."""
    both = np.concatenate([edges, edges[:, ::-1]], 0)
    order = np.argsort(both[:, 0], kind="stable")
    both = both[order]
    ptr = np.searchsorted(both[:, 0], np.arange(n + 1))
    return ptr, both[:, 1]


def crawl_nodes(ptr, nbr, n, target, rng, kind):
    """Return the mask of nodes visited by the crawl (about target nodes)."""
    seen = np.zeros(n, bool)
    order = rng.permutation(n)
    got, oi = 0, 0
    if kind == "bfs":
        q = deque()
        while got < target and oi < n:
            if not q:                                  # jump to a new component
                while oi < n and seen[order[oi]]:
                    oi += 1
                if oi >= n:
                    break
                v = order[oi]; oi += 1
                seen[v] = True; got += 1; q.append(v)
            v = q.popleft()
            for u in nbr[ptr[v]:ptr[v + 1]]:
                if not seen[u]:
                    seen[u] = True; got += 1; q.append(u)
                    if got >= target:
                        break
    elif kind == "rw":                                  # random walk with restart
        v = order[0]; seen[v] = True; got = 1
        steps = 0
        while got < target and steps < 60 * target:
            steps += 1
            if rng.random() < 0.15 or ptr[v + 1] == ptr[v]:
                while oi < n and seen[order[oi]]:
                    oi += 1
                v = order[oi] if oi < n else order[0]
            else:
                v = int(nbr[ptr[v] + rng.integers(ptr[v + 1] - ptr[v])])
            if not seen[v]:
                seen[v] = True; got += 1
    else:
        raise ValueError(kind)
    return seen


def induced(edges, seen):
    m = seen[edges[:, 0]] & seen[edges[:, 1]]
    sub = edges[m]
    if sub.shape[0] < 30:
        return None, None, None
    ids, inv = np.unique(sub.reshape(-1), return_inverse=True)
    return ids.size, sub.shape[0], np.bincount(inv, minlength=ids.size)


KFIX = 600


def sigma_nrsv(deg, p=0.8):
    """Tail-index estimator of Naulet, Roy, Sharma and Veitch (EJS 15(1):282-325, 2021). sigma = 1/alpha."""
    j = np.arange(1, deg.max() + 1)
    d_j = np.bincount(deg, minlength=deg.max() + 1)[1:]
    N1 = float(d_j.sum())
    Np = float(p * np.sum(d_j * (1.0 - (1.0 - p) ** j)))
    if Np < 1.0 or N1 <= 0:
        return float("nan")
    return (np.log(N1) - np.log(Np)) / (-np.log(p)) - 1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, default="data")
    ap.add_argument("--fracs", type=float, nargs="+", default=[0.10, 0.20, 0.30])
    ap.add_argument("--reps", type=int, default=8)
    ap.add_argument("--R", type=float, default=100.0)
    ap.add_argument("--nets", type=str, nargs="+", default=None,
                    help="run only these networks (default: all 13)")
    ap.add_argument("--out", type=str, default="results/crawl.json")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    sp = G.Spec(B=16, R=a.R)
    sel = set(a.nets) if a.nets else KEEP
    files = sorted(f for f in os.listdir(a.data)
                   if f.endswith(".txt.gz") and f.replace(".txt.gz", "") in sel)

    designs = ["unif", "bfs", "rw"]
    methods = ["oracle-s", "graphon", "nrsv", "ours"]
    agg = {(d, m): [] for d in designs for m in methods}
    dens = {d: [] for d in designs}
    alph = {d: [] for d in designs}
    rows = []

    for fn in files:
        edges, n1 = load_snap(os.path.join(a.data, fn))
        e1 = edges.shape[0]
        ptr, nbr = adjacency(edges, n1)
        for s in a.fracs:
            for dz in designs:
                per = {m: [] for m in methods}
                dl, al_l = [], []
                Hs, info = [], []
                for r in range(a.reps):
                    rng = np.random.default_rng(1000 * r + 13)
                    if dz == "unif":
                        seen = rng.random(n1) < s
                    else:
                        seen = crawl_nodes(ptr, nbr, n1, int(s * n1), rng, dz)
                    ns, es, deg = induced(edges, seen)
                    if ns is None or ns < 80:
                        continue
                    Hs.append(D.deg_hist(torch.as_tensor(deg, device=dev,
                                                         dtype=torch.float32), KFIX))
                    info.append((ns, es, sigma_nrsv(deg)))
                if not Hs:
                    continue
                _, ah = D.fit_degree_dist(torch.stack(Hs), sp, dev)   # batched
                for (ns, es, sg), al in zip(info, ah.cpu().numpy()):
                    if not (np.isfinite(al) and al > 1.02):
                        continue
                    b = 2 * al / (al + 1); Rr = n1 / ns
                    sg_c = float(np.clip(sg, 0.02, 0.98)) if np.isfinite(sg) else np.nan
                    pred = {"oracle-s": es / s ** 2, "graphon": es * Rr ** 2.0,
                            "nrsv": es * Rr ** (2.0 / (1.0 + sg_c))
                            if np.isfinite(sg_c) else np.nan,
                            "ours": es * Rr ** b}
                    for m in methods:
                        if np.isfinite(pred[m]):
                            per[m].append(abs(pred[m] - e1) / e1)
                    dl.append((es / ns) / (e1 / n1))     # sampled density / full-graph density
                    al_l.append(al)
                if not per["ours"]:
                    continue
                row = {"net": fn.replace(".txt.gz", ""), "s": s, "design": dz,
                       "dens_ratio": float(np.mean(dl)),
                       "alpha": float(np.mean(al_l))}
                for m in methods:
                    v = float(np.mean(per[m])); row[m] = v; agg[(dz, m)].append(v)
                rows.append(row); dens[dz].append(row["dens_ratio"])
                alph[dz].append(row["alpha"])
        print(f"  {fn.replace('.txt.gz',''):>16} done", flush=True)

    out = {"rows": rows,
           "median": {f"{d}|{m}": float(np.median(agg[(d, m)]))
                      for d in designs for m in methods if agg[(d, m)]},
           "dens_ratio_median": {d: float(np.median(dens[d])) for d in designs if dens[d]},
           "alpha_median": {d: float(np.median(alph[d])) for d in designs if alph[d]}}
    json.dump(out, open(a.out, "w"), indent=1)

    print("\n" + "=" * 78)
    print(f"{'design':>8} {'dens ratio':>8} {'alpha median':>10} | "
          + " ".join(f"{m:>12}" for m in methods))
    print("-" * 78)
    for d in designs:
        if not dens[d]:
            continue
        print(f"{d:>8} {np.median(dens[d]):8.2f} {np.median(alph[d]):10.3f} | "
              + " ".join(f"{np.median(agg[(d,m)])*100:11.1f}%" for m in methods))
    print(f"\nResults written to {a.out}")
    print("Note: a density ratio >1 means the crawled subgraph is denser than the full graph (degree bias);")
    print("      large errors under bfs/rw indicate that the estimators assume uniform p-sampling.")


if __name__ == "__main__":
    main()
