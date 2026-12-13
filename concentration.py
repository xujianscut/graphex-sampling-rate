"""
Numerical check of the count concentration rates (Proposition 2, Sec. 6.6).

Theory:
For Poisson functionals, the Poincare inequality Var(F) <= E int (D_x F)^2 lambda(dx)
applies. Adding one point changes the edge count by at most its own degree and
the number of non-isolated nodes by at most 1+deg (only when deg>=1), so

    Var(e_nu) <= 2 e_nu + nu^3 int mu^2
    Var(n_nu) <= 8 e_nu + 4 nu^3 int mu^2

Combined with e_nu ~ nu^2 and n_nu ~ nu^{1+1/alpha}, the relative standard
deviations are

    sd(e)/E[e] = O(nu^{-1/2})            (for all alpha>1)
    sd(n)/E[n] = O(nu^{1/2 - 1/alpha})   (vanishes only when alpha<2)

The script samples rank-one graphexes over a range of nu and alpha and fits the
log-log slopes of the coefficients of variation. Expected slopes: about -0.5 for
e, and 1/2-1/alpha for n (positive, i.e. no concentration, when alpha>2).

Usage:
    python concentration.py --out results/concentration.json
"""
import argparse, json
import numpy as np, torch
import graphex_fm as G

ap = argparse.ArgumentParser()
ap.add_argument("--alphas", type=float, nargs="+",
                default=[1.3, 1.5, 1.7, 1.9, 2.2, 2.6])
ap.add_argument("--nus", type=float, nargs="+", default=[20, 40, 80, 160, 320])
ap.add_argument("--reps", type=int, default=40)
ap.add_argument("--R", type=float, default=100.0)
ap.add_argument("--out", type=str, default="results/concentration.json")
a = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
gen = torch.Generator(device=dev); gen.manual_seed(0)
sp = G.Spec(B=16, R=a.R)
rows = []
print(f"{'alpha':>6} {'slope n':>9} {'pred':>8} {'slope e':>9} {'pred':>7}")
print("-" * 46)
for al in a.alphas:
    lam = -al * np.asarray(sp.ctr, dtype=float) - 0.5      # single power-law bulk
    lam = np.minimum.accumulate(np.minimum(lam, -0.02))
    lt = torch.as_tensor(lam, device=dev, dtype=torch.float32)
    kt = torch.zeros(sp.B, sp.B, device=dev)               # K = 1 (rank-one)
    cn, ce, keep_nu = [], [], []
    for nu in a.nus:
        ns, es = [], []
        for r in range(a.reps):
            try:
                n, e, deg = G.sample_graph(lt, al, kt, sp, nu, dev, gen)
            except Exception:
                continue
            if n > 20:
                ns.append(n); es.append(e)
        if len(ns) < 8:
            continue
        ns = np.array(ns, float); es = np.array(es, float)
        cn.append(ns.std() / max(ns.mean(), 1e-9))
        ce.append(es.std() / max(es.mean(), 1e-9))
        keep_nu.append(nu)
    if len(keep_nu) < 3:
        continue
    lv = np.log(keep_nu)
    sn = float(np.polyfit(lv, np.log(np.maximum(cn, 1e-12)), 1)[0])
    se = float(np.polyfit(lv, np.log(np.maximum(ce, 1e-12)), 1)[0])
    rows.append({"alpha": al, "slope_n": sn, "pred_n": 0.5 - 1.0 / al,
                 "slope_e": se, "pred_e": -0.5,
                 "cv_n": cn, "cv_e": ce, "nus": keep_nu})
    print(f"{al:6.2f} {sn:9.3f} {0.5-1.0/al:8.3f} {se:9.3f} {-0.5:7.2f}", flush=True)
json.dump(rows, open(a.out, "w"), indent=1)
print(f"\nResults written to {a.out}")
print("Expected: the n slope goes from negative to positive as alpha grows (zero at alpha=2); the e slope stays near -0.5.")
