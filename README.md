# Partially Observed Sparse Graphs: The Unknown Sampling Rate is a Tail Index

Code for the paper *Partially Observed Sparse Graphs: The Unknown Sampling Rate is a
Tail Index* (Jian Xu, Delu Zeng, John Paisley, Qibin Zhao).

When only a vertex-sampled subgraph of a large network is observed and the sampling
rate `s` is unknown, the full-graph edge count can still be recovered: under a graphex
model the unknown rate is determined by the tail index `sigma = 1/alpha` of the degree
distribution, through `s_hat = (n_s/n_1)^{1/(1+sigma)}`, which gives the estimate
`e_hat = e_s * R^beta` with `R = n_1/n_s` and `beta = 2/(1+sigma)`. The repository contains
the estimators, the parametric graphex fit, the flow-matching generator over graphex
parameters, all baselines, and the scripts behind every table and figure.

## Installation

```bash
pip install -r requirements.txt      # numpy, scipy, torch, matplotlib
bash data/download_snap.sh           # 13 SNAP edge lists into data/
mkdir -p results figs
```

A GPU is used automatically when available; all real-network experiments also run on CPU.
Tested with Python 3.10, PyTorch 2.5, NumPy 2.0, SciPy 1.14.

## Library modules

| file | content |
|---|---|
| `graphex_fm.py` | parameterisation `W = psi psi K` (Sec. 5.1), graphex sampler, conditional flow matching over the parameters, synthetic round trip |
| `degfit.py` | closed-form expected degree counts (Eq. 14), Poisson-likelihood fit of `(lambda, alpha)` from a degree histogram, bulk kernel estimate |
| `corpus_fm.py` | parameter-space generators and validity / energy-distance helpers |
| `alpha_calib.py` | synthetic graphexes with a fixed tail index (used by `slope_reg.py`) |

## Reproducing the paper

| paper | script | command |
|---|---|---|
| Table 1, Fig. 1 (Sec. 6.2) | `real_adequacy.py` | `python real_adequacy.py --data data --fracs 0.10 0.20 0.30 --reps 3 \| tee results/real_adequacy_v2.log` |
| Table 2 (Sec. 4.2-4.3, 6.2) | `baselines.py` | `python baselines.py --data data --reps 15 \| tee results/baselines3.log` |
|  | `designbased.py` | `python designbased.py --data data --out results/designbased.json` |
|  | `nrsv.py` | `python nrsv.py --data data --out results/nrsv.json` |
|  | `deg1_shat.py` | `python deg1_shat.py --data data` (writes `results/deg1.json`, `results/shat.json`) |
|  | `merge.py` | `python merge.py` (collects the five files above into Table 2) |
| Sampling budget (Sec. 6.3) | `designbased.py` | as above |
| Table 3 (Sec. 6.4) | `zks.py`, `degexp.py` | `python zks.py --data data --s 0.10 --out results/zks.json`; `python degexp.py --data data --alpha_from fit --out results/degexp.json` |
| Non-uniform sampling (Sec. 6.5) | `crawl.py` | `python crawl.py --data data --out results/crawl.json` |
| Prop. 2 check (Sec. 6.6) | `concentration.py` | `python concentration.py --out results/concentration.json` |
| Prop. 4 and Prop. 7(ii) checks, Fig. 4 (Sec. 6.6) | `theory_check.py` | `python theory_check.py --M 60` |
| Fig. 2 (tail-index saturation) | `slope_reg.py` | `python slope_reg.py --gammas 0 --alphas 1.3 1.7 2.2 2.8 3.4 --n 300` |
| Tables 4-5, Fig. 5 (Sec. 6.7) | `graphex_fm.py` | `python graphex_fm.py --est_mode degfit --kappa_mode est --M 5000 --steps 40000 --seeds 3` |
| Table 6 (Sec. 6.7) | `theta_baselines.py` | `python theta_baselines.py --out results/theta_baselines.json` |
| Table 7, Fig. 6 (Sec. 6.8) | `real_generate.py` | `python real_generate.py --data data --nets ca-GrQc ca-HepTh --s_train 0.10` |
| Table 8 (Sec. 6.8) | `anchor_test.py`, `overgen_diag.py` | `python anchor_test.py --data data --fracs 0.10 0.25`; `python overgen_diag.py --data data --fracs 0.10 0.25` |
| Table 9 (Sec. 6.9) | `R_sweep.py` | `python R_sweep.py --Rs 25 50 100 200 400 --n_train 300` |
| Table 10 (Sec. 6.9) | `fixedpoint.py` | `python fixedpoint.py --iters 0 1 3 8` |
| Figures | `make_figs.py`, `make_figs2.py` | `python make_figs.py figs`; `python make_figs2.py figs` |

Notes:

* `merge.py` reads the printed output of `baselines.py` from `results/baselines3.log`, so
  keep the `tee` in the command above. `make_figs.py` likewise parses
  `results/real_adequacy_v2.log`.
* `make_figs2.py` and `make_figs.py` contain the numbers they plot as constants taken from
  the outputs of the scripts listed in their comments; rerun those scripts to regenerate them.
* Random seeds are fixed in every script (GPU runs may differ in the last digits); the edge-count experiments use 13 networks x 3 sampling
  fractions x 15 seeds (39 settings), and the synthetic experiments use 3 training seeds.

## Data

All networks are public SNAP datasets (https://snap.stanford.edu/data/):
`as20000102`, `oregon1_010331`, `oregon1_010526`, `p2p-Gnutella04/08/25/31`, `ca-GrQc`,
`ca-HepTh`, `ca-CondMat`, `ca-HepPh`, `ca-AstroPh`, `email-Eu-core`. They are read as
undirected simple graphs.

## License

MIT, see `LICENSE`.
