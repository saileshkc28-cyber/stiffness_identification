"""Multi-zone step 2 - mean-only population run (axial), cases/beam_3_zones_axial_population.

What the run does:
  1. population_phase1.py draws 1000 beams, alpha_k ~ N(alpha_true_k, 0.1^2) per zone,
     solves each in Kratos and adds sensor noise -> damaged_system/population_samples.csv
  2. it averages the 1000 noisy readings into one measured_data.csv
  3. MainBayesian.py fits ONE beam (3 alphas) to that average, with the single-sensor sigma

Writes:
  P1_population_vs_posterior.png  the 1000 beams' E per zone vs what mean-only recovers
  P2_averaged_readings.png        1000 reading curves and the one average the inference sees

Run from the repository root:  python analysis/multizone_02_mean_only.py
"""
import csv
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from style import INK, INK_2, ZONE
import beam_theory as bt

ROOT = Path(__file__).resolve().parents[1]
CASE = ROOT / "cases" / "beam_3_zones_axial_population"
OUT = ROOT / "analysis" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
E_REF = 206.9                                    # GPa
E_PRESCRIBED = np.array([206.9, 180.0, 150.0])   # GPa

rows = list(csv.DictReader(open(CASE / "damaged_system" / "population_samples.csv")))
alpha = np.array([[float(r[f"alpha_{k}"]) for k in (1, 2, 3)] for r in rows])
u_hat = np.array([[float(r[f"u_hat_disp_x_{i}"]) for i in range(1, 10)] for r in rows])
E_pop = E_REF * alpha
x = np.arange(1, 10) / 9
sigma = json.loads((CASE / "noise_sigma.json").read_text())["sigma"]
summary = json.loads((CASE / "bayesian_inference" / "output" / "summary.json").read_text())
lv = np.load(CASE / "bayesian_inference" / "output" / "smc_levels.npz")
post = E_REF * lv[sorted(k for k in lv.files if k.startswith("level_"))[-1]]

E_mean = E_pop.mean(0)
E_sd = E_pop.std(0, ddof=1)
E_harm = 1.0 / np.mean(1.0 / E_pop, axis=0)
u_avg = u_hat.mean(0)

print(f"Mean-only, axial: {len(rows)} beams, {summary['n_forward_solves']} Kratos solves for the inference "
      f"(+{len(rows)} to create the beams)")
print(f"Averaged reading: true noise on the average is sigma/sqrt({len(rows)}) = {sigma/np.sqrt(len(rows)):.2e} m,"
      f" but the likelihood uses sigma = {sigma:.2e} m\n")
print("zone   prescribed   population mean   population sd   harmonic mean   mean-only result")
for k in range(3):
    z = summary["zones"][k]
    print(f"  {k+1}     {E_PRESCRIBED[k]:6.1f}         {E_mean[k]:6.1f}            {E_sd[k]:5.1f}"
          f"          {E_harm[k]:6.1f}       {E_REF*z['alpha_mean']:6.1f} ± {E_REF*z['alpha_std']:4.1f}"
          f"  (vs harmonic {100*(E_REF*z['alpha_mean']/E_harm[k]-1):+.1f} %,"
          f" vs mean {100*(E_REF*z['alpha_mean']/E_mean[k]-1):+.1f} %)")

# ---------- P1: population vs mean-only posterior ----------
fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), sharey=False, constrained_layout=True)
for k, ax in enumerate(axes):
    bins = np.linspace(E_PRESCRIBED[k] - 75, E_PRESCRIBED[k] + 75, 46)
    ax.hist(E_pop[:, k], bins=bins, density=True, color=ZONE[k], alpha=0.30, lw=0,
            label="the 1000 beams (truth)")
    ax.hist(post[:, k], bins=bins, density=True, histtype="step", color=ZONE[k], lw=2,
            label="mean-only posterior")
    ax.axvline(E_mean[k], color=INK, lw=1.5, label=f"population mean {E_mean[k]:.1f}")
    ax.axvline(E_harm[k], color=INK, lw=1.5, ls=":", label=f"harmonic mean {E_harm[k]:.1f}")
    z = summary["zones"][k]
    ax.set_title(f"zone {k+1}: mean-only gives {E_REF*z['alpha_mean']:.1f} ± {E_REF*z['alpha_std']:.1f} GPa",
                 loc="left", fontsize=10.5, color=ZONE[k])
    ax.text(0.02, 0.97, f"population spread\nsd = {E_sd[k]:.1f} GPa\n→ not recovered",
            transform=ax.transAxes, va="top", fontsize=9, color=INK_2)
    ax.set_xlabel("E  [GPa]")
    ax.set_yticks([])
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper right", fontsize=8)
fig.suptitle("Mean-only: one value per zone, close to the harmonic mean; the spread of the 1000 beams is lost",
             x=0.01, ha="left", color=INK, fontsize=12)
fig.savefig(OUT / "P1_population_vs_posterior.png")
plt.close(fig)

# ---------- P2: 1000 readings -> 1 average ----------
fig, ax = plt.subplots(figsize=(9, 4.6), constrained_layout=True)
for k in range(3):
    ax.axvspan(bt.ZONE_EDGES[k], bt.ZONE_EDGES[k + 1], color=ZONE[k], alpha=0.07, lw=0)
    ax.text((bt.ZONE_EDGES[k] + bt.ZONE_EDGES[k + 1]) / 2, 1.0, f"zone {k+1}", transform=ax.get_xaxis_transform(),
            ha="center", va="bottom", color=ZONE[k], fontsize=10)
for u in u_hat[::5]:
    ax.plot(x, u * 1e9, color=INK_2, lw=0.6, alpha=0.12)
ax.plot([], [], color=INK_2, lw=1, alpha=0.5, label="readings of individual beams (every 5th of 1000)")
ax.plot(x, u_avg * 1e9, "o-", color=INK, lw=2.2, ms=6, label="the one averaged reading the inference sees")
ax.errorbar(x, u_avg * 1e9, yerr=sigma * 1e9, fmt="none", ecolor=INK, capsize=3, lw=1.2)
ax.set_xlim(0, 1.02)
ax.set_xlabel("sensor position x [m]")
ax.set_ylabel(r"$u_x$  [nm]")
ax.set_title("1000 beams → one averaged curve (error bars: the σ the likelihood assumes)", loc="left", pad=18)
ax.legend(loc="upper left", fontsize=9)
fig.savefig(OUT / "P2_averaged_readings.png")
plt.close(fig)
print(f"\nfigures written to {OUT}")
