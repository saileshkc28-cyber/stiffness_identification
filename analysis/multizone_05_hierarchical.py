"""Multi-zone step 4b - hierarchical population inference (axial), core/hierarchical.py.

Case: cases/beam_3_zones_axial_hierarchical. Unknowns: mu_k and sd_k of alpha per zone
(6 numbers). Data: the 1000 noisy specimens in damaged_system/population_samples.csv.
Each specimen's own alpha is integrated out on a 7 x 7 x 7 Gauss-Hermite grid placed on
its surrogate best fit; the sampler only reweights that fixed table (0 Kratos solves).

Writes:
  Q1_population_posterior.png  posterior of the 6 population parameters vs the realised population
  Q2_spread.png                why the spread of per-specimen best fits overestimates the population sd
Run from the repository root:  python analysis/multizone_05_hierarchical.py
"""
import csv
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from style import INK, INK_2, ZONE

ROOT = Path(__file__).resolve().parents[1]
CASE = ROOT / "cases" / "beam_3_zones_axial_hierarchical"
H = CASE / "bayesian_inference" / "output" / "hierarchical"
OUT = ROOT / "analysis" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
E_REF = 206.9

s = json.loads((H / "summary.json").read_text())
d = np.load(H / "posterior.npz", allow_pickle=True)
names = [str(n) for n in d["names"]]
post = d["posterior"]
truth_mu = np.array(s["truth_for_comparison"]["alpha_realised_mean"])
truth_sd = np.array(s["truth_for_comparison"]["alpha_realised_std"])
fits = list(csv.DictReader(open(H / "best_fits.csv")))
a_fit = np.array([[float(r[f"alpha_{k}"]) for k in (1, 2, 3)] for r in fits])
sd_fit = np.array([[float(r[f"sd_{k}"]) for k in (1, 2, 3)] for r in fits])

print(f"Hierarchical: {s['n_specimens']} specimens, {s['nodes_per_zone']}^3 grid points each, "
      f"{s['n_likelihood_calls']} likelihood calls, {len(s['tempering_q'])} tempering values, "
      f"{s['n_forward_solves']} Kratos solves while sampling")
print(f"  grid points outside the surrogate range: {100*s['grid_points_outside']:.2f} %, "
      f"best fits at the edge: {s['best_fits_at_edge']}")
print("\nparam   posterior (alpha)          posterior (E, GPa)       realised    error     error/SD   inside 95%")
for k, n in enumerate(names):
    z = k // 2
    t = truth_mu[z] if n.startswith("mu") else truth_sd[z]
    p = s["posterior"][n]
    print(f"  {n}  {p['mean']:.5f} ± {p['sd']:.5f}     {E_REF*p['mean']:7.2f} ± {E_REF*p['sd']:4.2f}"
          f"        {E_REF*t:7.2f}   {100*(p['mean']/t-1):+5.2f} %   {(p['mean']-t)/p['sd']:+5.2f}"
          f"      {p['p2.5'] <= t <= p['p97.5']}")
naive = a_fit.std(0, ddof=1)
fit_typ = np.sqrt(np.mean(sd_fit ** 2, axis=0))
print("\nspread [GPa]  realised   sd of best fits   typical fit sd   sqrt(best^2 - fit^2)   hierarchical")
for z in range(3):
    print(f"  zone {z+1}      {E_REF*truth_sd[z]:5.2f}       {E_REF*naive[z]:5.2f}            {E_REF*fit_typ[z]:5.2f}"
          f"              {E_REF*np.sqrt(naive[z]**2 - fit_typ[z]**2):5.2f}              "
          f"{E_REF*s['posterior'][f'sd_{z+1}']['mean']:5.2f}")

# ---------- Q1 ----------
fig, axes = plt.subplots(2, 3, figsize=(12, 5.8), constrained_layout=True)
for z in range(3):
    for r, kind in enumerate(("mu", "sd")):
        ax = axes[r, z]
        k = names.index(f"{kind}_{z+1}")
        v = E_REF * post[:, k]
        t = E_REF * (truth_mu[z] if kind == "mu" else truth_sd[z])
        ax.hist(v, bins=35, color=ZONE[z], alpha=0.85 if kind == "mu" else 0.5, lw=0)
        ax.axvline(t, color=INK, lw=1.6, ls="--")
        p = s["posterior"][f"{kind}_{z+1}"]
        label = r"$\mu_E$" if kind == "mu" else r"$\sigma_E$"
        ax.set_title(f"zone {z+1} {label}: {E_REF*p['mean']:.2f} ± {E_REF*p['sd']:.2f}  (realised {t:.2f})",
                     loc="left", fontsize=10, color=ZONE[z])
        ax.set_yticks([])
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("GPa")
fig.suptitle("Hierarchical inference: all six population parameters, inferred from the 1000 specimens "
             "(dashed: realised population)", x=0.01, ha="left", color=INK, fontsize=12)
fig.savefig(OUT / "Q1_population_posterior.png")
plt.close(fig)

# ---------- Q2 ----------
fig, ax = plt.subplots(figsize=(8.5, 4.2), constrained_layout=True)
w = 0.26
labels = ["sd of the 1000 best fits", "hierarchical σ_E", "realised population sd"]
for z in range(3):
    vals = [E_REF * naive[z], E_REF * s["posterior"][f"sd_{z+1}"]["mean"], E_REF * truth_sd[z]]
    for j, v in enumerate(vals):
        x = z + (j - 1) * w
        if j == 2:
            ax.bar(x, v, width=w - 0.03, facecolor="white", edgecolor=INK, lw=1.5, hatch="//")
        else:
            ax.bar(x, v, width=w - 0.03, color=ZONE[z], alpha=[0.35, 1.0][j], edgecolor="white", lw=1.5)
        ax.text(x, v + 0.3, f"{v:.1f}", ha="center", fontsize=9, color=INK)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(facecolor=INK_2, alpha=0.35, label=labels[0]),
                   Patch(facecolor=INK_2, label=labels[1]),
                   Patch(facecolor="white", edgecolor=INK, hatch="//", label=labels[2])],
          loc="upper center", ncol=3, fontsize=8.5, bbox_to_anchor=(0.5, 1.0))
ax.set_xticks(range(3))
ax.set_xticklabels([f"zone {z+1}" for z in range(3)])
ax.set_ylabel("spread of E  [GPa]")
ax.set_ylim(0, 28)
ax.grid(axis="x", visible=False)
ax.set_title("Fitting each specimen and taking the sd adds fitting noise; the hierarchical model removes it",
             loc="left", fontsize=11, pad=22)
fig.savefig(OUT / "Q2_spread.png")
plt.close(fig)
print(f"\nfigures written to {OUT}")
