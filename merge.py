"""Collect the edge-count extrapolation results into the numbers reported in Table 2.

Reads designbased.json, nrsv.json, deg1.json, shat.json and baselines3.log from
the results directory, pairs all methods per (network, s) setting (39 settings),
and reports the median and mean relative error, network-level Wilcoxon
signed-rank tests against our estimator, and a sparse/dense split by edge
density (e/n < 3 versus e/n >= 3), since the model targets genuinely sparse graphs.

Usage:
    python merge.py
"""
import json, re, numpy as np, os
from scipy.stats import wilcoxon

B = "results/"
db = json.load(open(B + "designbased.json"))
nr = json.load(open(B + "nrsv.json"))
d1 = json.load(open(B + "deg1.json"))
sh = json.load(open(B + "shat.json"))

# e/n of the full graph, used for the sparse/dense split
EN = {"as20000102": 1.94, "oregon1_010331": 2.06, "oregon1_010526": 2.09,
      "p2p-Gnutella31": 2.36, "p2p-Gnutella25": 2.41, "ca-HepTh": 2.63,
      "ca-GrQc": 2.76, "p2p-Gnutella08": 3.30, "p2p-Gnutella04": 3.68,
      "ca-CondMat": 4.04, "ca-HepPh": 9.87, "ca-AstroPh": 10.6,
      "email-Eu-core": 16.3}

# baselines3.log columns: dataset s ratio | const-deg graphon loglog hill ours
BL = {}
for L in open(B + "baselines3.log"):
    m = re.match(r"\s*(\S+)\s+([\d.]+)\s+[\d.]+\s+\|(.+)", L)
    if not m:
        continue
    v = [float(x.strip('%')) / 100 for x in m.group(3).split()]
    if len(v) == 5:
        BL[(m.group(1), round(float(m.group(2)), 2))] = dict(
            zip(["const-deg", "graphon", "loglog", "hill", "ours"], v))

key = lambda r: (r["net"], round(r["s"], 2))
DB = {key(r): r for r in db["rows"]}
NR = {key(r): r for r in nr["rows"]}
D1 = {key(r): r["deg1"] for r in d1["rows"]}
keys = sorted(set(DB) & set(NR) & set(D1) & set(BL))

series = {
    "constant mean degree": [BL[k]["const-deg"] for k in keys],
    "Hill": [BL[k]["hill"] for k in keys],
    "fixed graphon": [BL[k]["graphon"] for k in keys],
    "log-log regression": [BL[k]["loglog"] for k in keys],
    "NRSV p=0.8": [NR[k]["nrsv-p0.8"] for k in keys],
    "NRSV p->1 (deg-1 frac)": [D1[k] for k in keys],
    "ours (degree fit)": [BL[k]["ours"] for k in keys],
    "oracle-s (knows s)": [DB[k]["oracle-s"] for k in keys],
}
ours = np.array(series["ours (degree fit)"])
en = np.array([EN[k[0]] for k in keys])
sparse = en < 3.0

print(f"n = {len(keys)} settings\n")
print(f"{'method':>26} {'median':>8} {'mean':>8} {'p vs ours':>11} "
      f"{'ours better':>12} | {'median|sparse':>13} {'median|dense':>12}")
print("-" * 100)
for name, v in series.items():
    v = np.array(v)
    if name.startswith("ours"):
        p, w = float("nan"), ""
    else:
        p = float(wilcoxon(v, ours).pvalue)
        w = f"{int((ours < v).sum())}/{len(v)}"
    print(f"{name:>26} {np.median(v)*100:7.1f}% {v.mean()*100:7.1f}% "
          f"{p:11.1e} {w:>12} | {np.median(v[sparse])*100:12.1f}% "
          f"{np.median(v[~sparse])*100:11.1f}%")

print(f"\nSparse (e/n<3): {int(sparse.sum())} settings, dense: {int((~sparse).sum())} settings")
print(f"\ns_hat/s: model-based {sh['shat_over_s_median']:.3f}  naive n_s/n1 "
      f"{sh['snaive_over_s_median']:.3f}   identity residual {sh['identity_max']:.1e}")
print(f"plugin-s vs graphon max diff {db['identity_max_abs_diff']:.1e}")
print(f"sd(alpha) ~ n_s^{db['sd_alpha_decay_rate']:.3f}")
print(f"alpha median: ours {db.get('alpha_ours_median')}, "
      f"NRSV 1/sigma {db.get('alpha_nrsv_median')}, "
      f"corr {db.get('alpha_ours_vs_nrsv_corr')}")
print(f"\\hat s/s discard diagnostic: n_s/(s n1) median {db['discard_median']:.3f}")
