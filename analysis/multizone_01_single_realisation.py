"""Multi-zone step 1 - one beam, three zones, bending vs axial load.

Cases:  cases/beam_3_zones        (tip shear load, u_y sensors)
        cases/beam_3_zones_axial  (axial end load, u_x sensors)
Truth:  alpha = 1.000 / 0.870 / 0.725   (E = 206.9 / 180 / 150 GPa)

Writes four figures to analysis/figures/:
  M1a_data.png          what the 9 sensors measured, per load case
  M1b_sensitivity.png   how strongly each sensor 'feels' each zone (beam theory)
  M1c_posteriors.png    SMC posterior per zone, with the beam-theory check
  M1d_tradeoff.png      zone-vs-zone scatter: why neighbouring zones trade off

Run from the repository root:  python analysis/multizone_01_single_realisation.py
"""
import csv
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from style import INK, INK_2, ZONE, GRID
import beam_theory as bt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

CASES = {"bending": "beam_3_zones", "axial": "beam_3_zones_axial"}
UNIT = {"bending": (1e6, "µm"), "axial": (1e9, "nm")}


def load_case(name):
    case = ROOT / "cases" / name
    mats = json.loads((case / "damaged_system" / "StructuralMaterials.json").read_text())
    E = [p["Material"]["Variables"]["YOUNG_MODULUS"] for p in mats["properties"][1:]]
    noise = json.loads((case / "damaged_system" / "noise_model.json").read_text())
    sensors = json.loads((case / "sensor_placement" / "sensor_data.json").read_text())
    lv = np.load(case / "bayesian_inference" / "output" / "smc_levels.npz")
    last = sorted(k for k in lv.files if k.startswith("level_"))[-1]
    summary = json.loads((case / "bayesian_inference" / "output" / "summary.json").read_text())
    return dict(
        alpha_true=np.array(E) / bt.E_REF,
        x=np.array([s["location"][0] for s in sensors["list_of_sensors"]]),
        sigma=noise["sigma"], u_true=np.array(noise["u_true"]), u_hat=np.array(noise["u_hat"]),
        post=lv[last], q=lv["q"], summary=summary)


data = {load: load_case(c) for load, c in CASES.items()}

# ---------- printed summary ----------
for load, d in data.items():
    sd_lin, corr_lin = bt.linearised_posterior(d["alpha_true"], d["x"], d["sigma"], load)
    d["sd_lin"], d["corr_lin"] = sd_lin, corr_lin
    p = d["post"]
    corr = np.corrcoef(p.T)
    print(f"\n{load.upper()}  ({CASES[load]}), sigma = {d['sigma']:.3e} m, "
          f"{d['summary']['n_forward_solves']} Kratos solves, {len(d['q'])} tempering levels")
    print("  zone  truth   SMC mean   SMC sd   beam-theory sd   truth within 95%")
    for k in range(3):
        z = d["summary"]["zones"][k]
        inside = z["alpha_p2.5"] <= d["alpha_true"][k] <= z["alpha_p97.5"]
        print(f"   {k+1}    {d['alpha_true'][k]:.3f}   {z['alpha_mean']:.3f}     {z['alpha_std']:.3f}"
              f"     {sd_lin[k]:.3f}            {inside}")
    print(f"  correlation 1-2 / 1-3 / 2-3:  SMC {corr[0,1]:+.2f} {corr[0,2]:+.2f} {corr[1,2]:+.2f}"
          f"   beam theory {corr_lin[0,1]:+.2f} {corr_lin[0,2]:+.2f} {corr_lin[1,2]:+.2f}")


def shade_zones(ax, labels=True):
    for k in range(3):
        ax.axvspan(bt.ZONE_EDGES[k], bt.ZONE_EDGES[k + 1], color=ZONE[k], alpha=0.07, lw=0)
        if labels:
            ax.text((bt.ZONE_EDGES[k] + bt.ZONE_EDGES[k + 1]) / 2, 1.0, f"zone {k+1}",
                    transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                    color=ZONE[k], fontsize=10)


# ---------- M1a: measured data ----------
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
xf = np.linspace(0, 1, 300)
for ax, (load, d) in zip(axes, data.items()):
    f, unit = UNIT[load]
    shade_zones(ax)
    ax.plot(xf, bt.displacement(d["alpha_true"], xf, load) * f, color=INK_2, lw=1, ls=":",
            label="beam theory")
    ax.plot(d["x"], d["u_true"] * f, color=INK_2, lw=2, label="Kratos, noise free")
    ax.errorbar(d["x"], d["u_hat"] * f, yerr=d["sigma"] * f, fmt="o", ms=6, color=INK,
                capsize=3, lw=1.2, label=r"measured $\hat u$ ± σ")
    ax.set_xlabel("position along beam  x [m]")
    ax.set_ylabel(f"{'$u_y$' if load == 'bending' else '$u_x$'}  [{unit}]")
    ax.set_title(f"{load} load: 9 sensors, noise σ = 2 % of tip value", loc="left", pad=18)
    ax.set_xlim(0, 1.02)
axes[0].legend(loc="lower left", fontsize=9)
fig.suptitle(r"Truth: $\alpha$ = 1.000 / 0.870 / 0.725 in zones 1 / 2 / 3", x=0.01, ha="left",
             color=INK, fontsize=12)
fig.savefig(OUT / "M1a_data.png")
plt.close(fig)

# ---------- M1b: sensitivity ----------
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True, constrained_layout=True)
for ax, (load, d) in zip(axes, data.items()):
    shade_zones(ax)
    S = np.abs(bt.jacobian(d["alpha_true"], d["x"], load)) / d["sigma"]
    for k in range(3):
        ax.plot(d["x"], S[:, k], "o-", color=ZONE[k], ms=6, label=f"zone {k+1}")
    ax.axhline(1, color=INK, lw=1, ls="--")
    ax.text(0.01, 1.15, "noise level", fontsize=9, color=INK_2)
    ax.set_xlabel("sensor position x [m]")
    ax.set_title(f"{load}: |∂u/∂α| / σ  per sensor", loc="left", pad=18)
    ax.set_xlim(0, 1.02)
axes[0].set_ylabel("signal from changing α, in units of σ")
axes[0].legend(loc="upper left", fontsize=9)
axes[0].text(0.12, 23, "zone 3: at most 3.6 σ, last sensors only\n(the moment goes to 0 at the tip)",
             fontsize=9.5, color=INK)
axes[1].text(0.30, 31, "each zone adds its own slope:\nsame axial force in every zone",
             fontsize=9.5, color=INK)
fig.suptitle("Why bending can't separate the zones but axial loading can (beam theory)",
             x=0.01, ha="left", color=INK, fontsize=12)
fig.savefig(OUT / "M1b_sensitivity.png")
plt.close(fig)

# ---------- M1c: posteriors ----------
fig, axes = plt.subplots(2, 3, figsize=(11, 5.6), sharex="col", constrained_layout=True)
xlims = [(0.75, 1.25), (0.45, 1.95), (0.2, 2.0)]
for r, (load, d) in enumerate(data.items()):
    for k in range(3):
        ax = axes[r, k]
        z = d["summary"]["zones"][k]
        bins = np.linspace(*xlims[k], 50)
        ax.axhline(1 / 1.8, color=INK_2, lw=1, ls=(0, (1, 2)))           # uniform prior density
        ax.hist(d["post"][:, k], bins=bins, density=True, color=ZONE[k], alpha=0.85, lw=0)
        g = np.linspace(*xlims[k], 400)
        ax.plot(g, np.exp(-0.5 * ((g - d["alpha_true"][k]) / d["sd_lin"][k]) ** 2)
                / (d["sd_lin"][k] * np.sqrt(2 * np.pi)), color=INK, lw=1.3)
        ax.axvline(d["alpha_true"][k], color=INK, lw=1.3, ls="--")
        ax.set_yticks([])
        ax.grid(axis="y", visible=False)
        ax.set_title(f"{load}, zone {k+1}:  {z['alpha_mean']:.3f} ± {z['alpha_std']:.3f}",
                     loc="left", fontsize=10.5)
        ax.set_xlim(*xlims[k])
    axes[r, 0].set_ylabel("density")
for k in range(3):
    axes[1, k].set_xlabel(rf"$\alpha_{k+1}$   (dashed: truth {data['axial']['alpha_true'][k]:.3f})")
fig.suptitle("SMC posteriors (bars), beam-theory Gaussian (line), flat prior (dotted)",
             x=0.01, ha="left", color=INK, fontsize=12)
fig.savefig(OUT / "M1c_posteriors.png")
plt.close(fig)

# ---------- M1d: zone trade-off ----------
fig, axes = plt.subplots(2, 2, figsize=(9, 8), constrained_layout=True)
for r, (load, d) in enumerate(data.items()):
    for c, (i, j) in enumerate([(0, 1), (1, 2)]):
        ax = axes[r, c]
        p = d["post"]
        ax.plot(p[:, i], p[:, j], "o", ms=2.5, color=INK_2, alpha=0.35, mew=0)
        ax.plot(d["alpha_true"][i], d["alpha_true"][j], "*", ms=16, color=INK, mec="white")
        rho = np.corrcoef(p[:, i], p[:, j])[0, 1]
        ax.set_title(f"{load}: ρ = {rho:+.2f} (beam theory {d['corr_lin'][i, j]:+.2f})",
                     loc="left", fontsize=10.5)
        ax.set_xlabel(rf"$\alpha_{i+1}$", color=ZONE[i])
        ax.set_ylabel(rf"$\alpha_{j+1}$", color=ZONE[j])
fig.suptitle("Neighbouring zones trade off: a softer zone 1 can be hidden by a stiffer zone 2",
             x=0.01, ha="left", color=INK, fontsize=12)
fig.savefig(OUT / "M1d_tradeoff.png")
plt.close(fig)
print(f"\nfigures written to {OUT}")
