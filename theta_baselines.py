"""
Comparison of generators over theta-space (Sec. 6.7, Table 6).

Generators:
  flow      : conditional flow matching on theta (linear path in log space)
  gauss     : full-covariance Gaussian on theta
  diag      : diagonal Gaussian (independent dimensions)
  kde       : Gaussian KDE (Scott bandwidth)
  bootstrap : resampling the training thetas (memorization reference, not a model)

Metrics:
  valid%          : fraction of generated thetas that are valid graphexes
                    (alpha in range, lambda non-increasing, ell <= 0)
  alpha mean/sd   : whether the population heterogeneity is reproduced
  energy          : energy distance to held-out thetas (computed against
                    held-out data because bootstrap scores 0 on the training set)
  beta_real       : scaling exponent measured on graphs sampled from the
                    generated thetas at the enlarged size

Usage:
    python theta_baselines.py --out results/theta_baselines.json
"""

import argparse, json
import numpy as np
import torch
import graphex_fm as G
from corpus_fm import gen_theta, theta_valid, energy_dist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--M", type=int, default=3000)
    ap.add_argument("--steps", type=int, default=25000)
    ap.add_argument("--n_gen", type=int, default=600)
    ap.add_argument("--n_small", type=int, default=300)
    ap.add_argument("--ratio", type=float, default=4.5)
    ap.add_argument("--R", type=float, default=100.0)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--out", type=str, default="results/theta_baselines.json")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    gen = torch.Generator(device=dev); gen.manual_seed(0)
    sp = G.Spec(B=16, R=a.R)

    TH = G.synth_theta(a.M, sp, np.random.default_rng(3))
    n_ho = a.M // 4
    TH_tr, TH_ho = TH[:-n_ho], TH[-n_ho:]
    _, al_true, _ = sp.unpack(TH_ho)
    ok_t = np.isfinite(al_true) & (al_true > 1.02) & (al_true < 6.0)
    al_true = al_true[ok_t]
    bt = 2 * al_true / (al_true + 1)
    print(f"train {TH_tr.shape[0]} / held-out {TH_ho.shape[0]} thetas")
    print(f"true: alpha {al_true.mean():.3f}±{al_true.std():.3f}  "
          f"beta {bt.mean():.3f}±{bt.std():.3f}\n")

    st_true = G.eval_pop(TH_ho, sp, dev, gen, a.n_small, a.ratio, "true")
    print(f"true beta_real {st_true['beta_real']:.3f}  "
          f"trans {st_true['transitivity']:.4f}  meandeg {st_true['mean_deg']:.2f}\n")

    kinds = ["flow", "gauss", "diag", "kde", "bootstrap"]
    print(f"{'generator':>10} {'valid%':>7} {'alpha mean':>11} {'alpha sd':>9} "
          f"{'energy':>8} {'beta_real':>10}")
    print("-" * 62)
    rng_e = np.random.default_rng(0)
    rows = []
    for kind in kinds:
        ams, ass, evs, brs, vrs = [], [], [], [], []
        for s in range(a.seeds if kind == "flow" else a.seeds):
            Gt = gen_theta(TH_tr, sp, dev, a.steps, a.n_gen, kind, seed=s)
            v = theta_valid(Gt, sp)
            _, al, _ = sp.unpack(Gt)
            m = np.isfinite(al) & (al > 1.02) & (al < 6.0)
            vrs.append(float(v.mean()))
            if m.sum() > 20:
                ams.append(float(al[m].mean())); ass.append(float(al[m].std()))
            evs.append(energy_dist(Gt[v] if v.sum() > 20 else Gt, TH_ho, rng_e))
            keep = Gt[v] if v.sum() > 30 else Gt
            try:
                st = G.eval_pop(keep, sp, dev, gen, a.n_small, a.ratio, kind)
                brs.append(float(st["beta_real"]))
            except Exception:
                pass
        row = {"kind": kind, "valid": float(np.mean(vrs)),
               "alpha_mean": float(np.mean(ams)) if ams else float("nan"),
               "alpha_sd": float(np.mean(ass)) if ass else float("nan"),
               "energy": float(np.mean(evs)),
               "beta_real": float(np.mean(brs)) if brs else float("nan")}
        rows.append(row)
        print(f"{kind:>10} {row['valid']*100:6.0f}% {row['alpha_mean']:11.3f} "
              f"{row['alpha_sd']:9.3f} {row['energy']:8.4f} {row['beta_real']:10.3f}",
              flush=True)

    floor = energy_dist(TH_tr, TH_ho, rng_e)
    print(f"{'(train set)':>10} {'':>7} {'':>11} {'':>9} {floor:8.4f}   <- attainable floor")
    json.dump({"rows": rows, "energy_floor": float(floor),
               "true": {"alpha_mean": float(al_true.mean()),
                        "alpha_sd": float(al_true.std()),
                        "beta_real": float(st_true["beta_real"])}},
              open(a.out, "w"), indent=1)
    print(f"\ntrue alpha {al_true.mean():.3f}±{al_true.std():.3f}, "
          f"beta_real {st_true['beta_real']:.3f}")
    print("bootstrap resamples the training thetas and serves as a memorization reference.")
    print(f"results written to {a.out}")


if __name__ == "__main__":
    main()
