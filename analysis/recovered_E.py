"""Recovered E per zone, for every multi-zone run, next to the prescribed E.

Reads each case's output/ (see the results map) and converts alpha to E with
E = alpha * E_ref, E_ref = 206.9 GPa.

Writes analysis/figures/R1_recovered_E_mean.png, R2_recovered_E_spread.png
and analysis/figures/recovered_E.csv. Run from the repository root:
    python analysis/recovered_E.py
"""
import csv
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from style import INK, INK_2, ZONE

ROOT = Path(__file__).resolve().parents[1]
CASES = ROOT / "cases"
OUT = ROOT / "analysis" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
E_REF = 206.9                                    # GPa
E_TRUE = np.array([206.9, 180.0, 150.0])         # GPa, damaged_system/StructuralMaterials.json


def js(path):
    return json.loads(path.read_text())


pop = js(CASES / "beam_3_zones_axial_population" / "damaged_system" / "population_summary.json")
E_real_mean = E_REF * np.array(pop["alpha_realised_mean"])
E_real_sd = E_REF * np.array(pop["alpha_realised_std"])
E_harm = E_REF * np.array(pop["alpha_harmonic_mean"])

runs = []   # one dict per run: label, kind, mean[3], lo[3], hi[3], spread[3] or None, spread_lo/hi


def smc_run(label, case, kind, compare):
    s = js(CASES / case / "bayesian_inference" / "output" / "summary.json")
    z = s["zones"]
    runs.append(dict(label=label, case=case, kind=kind, compare=compare,
                     mean=E_REF * np.array([q["alpha_mean"] for q in z]),
                     sd=E_REF * np.array([q["alpha_std"] for q in z]),
                     lo=E_REF * np.array([q["alpha_p2.5"] for q in z]),
                     hi=E_REF * np.array([q["alpha_p97.5"] for q in z]),
                     spread=None, solves=s["n_forward_solves"]))


smc_run("1 beam, bending", "beam_3_zones", "single", "prescribed E")
smc_run("1 beam, axial", "beam_3_zones_axial", "single", "prescribed E")
smc_run("mean-only, bending", "beam_3_zones_population", "mean-only", "harmonic mean")
smc_run("mean-only, axial", "beam_3_zones_axial_population", "mean-only", "harmonic mean")

gh = js(CASES / "beam_3_zones_axial_hermite" / "bayesian_inference" / "output" / "gauss_hermite" / "summary.json")
runs.append(dict(label="Gauss–Hermite, axial", case="beam_3_zones_axial_hermite", kind="population",
                 compare="prescribed population",
                 mean=E_REF * np.array([z["recovered_mean"] for z in gh["zones"]]),
                 sd=None, lo=None, hi=None,
                 spread=E_REF * np.array([z["recovered_sd"] for z in gh["zones"]]),
                 spread_lo=None, spread_hi=None, solves=gh["forward_solves_inference"]))

h = js(CASES / "beam_3_zones_axial_hierarchical" / "bayesian_inference" / "output" / "hierarchical" / "summary.json")
rep = js(CASES / "beam_3_zones_axial_hierarchical" / "bayesian_inference" / "output" / "surrogate" / "report.json")
P = h["posterior"]
runs.append(dict(label="hierarchical, axial", case="beam_3_zones_axial_hierarchical", kind="population",
                 compare="realised population",
                 mean=E_REF * np.array([P[f"mu_{k}"]["mean"] for k in (1, 2, 3)]),
                 sd=E_REF * np.array([P[f"mu_{k}"]["sd"] for k in (1, 2, 3)]),
                 lo=E_REF * np.array([P[f"mu_{k}"]["p2.5"] for k in (1, 2, 3)]),
                 hi=E_REF * np.array([P[f"mu_{k}"]["p97.5"] for k in (1, 2, 3)]),
                 spread=E_REF * np.array([P[f"sd_{k}"]["mean"] for k in (1, 2, 3)]),
                 spread_lo=E_REF * np.array([P[f"sd_{k}"]["p2.5"] for k in (1, 2, 3)]),
                 spread_hi=E_REF * np.array([P[f"sd_{k}"]["p97.5"] for k in (1, 2, 3)]),
                 solves=rep["kratos_solves"]))

# ---------- table ----------
target = {"prescribed E": E_TRUE, "harmonic mean": E_harm,
          "prescribed population": E_TRUE, "realised population": E_real_mean}
print(f"Prescribed E [GPa]:            {E_TRUE.round(1)}")
print(f"Population, realised mean:     {E_real_mean.round(1)}   realised sd: {E_real_sd.round(1)}")
print(f"Population, harmonic mean:     {E_harm.round(1)}\n")
rows = []
for r in runs:
    t = target[r["compare"]]
    print(f"{r['label']}   ({r['case']}, {r['solves']} Kratos solves; compare with {r['compare']})")
    for k in range(3):
        line = f"   zone {k+1}: E = {r['mean'][k]:6.1f} GPa"
        if r["sd"] is not None:
            line += f" ± {r['sd'][k]:5.1f}   95% [{r['lo'][k]:6.1f}, {r['hi'][k]:6.1f}]"
        line += f"   target {t[k]:6.1f}   error {100*(r['mean'][k]/t[k]-1):+5.1f} %"
        if r["spread"] is not None:
            line += f"   | spread sd_E = {r['spread'][k]:5.1f} GPa (realised {E_real_sd[k]:.1f})"
        print(line)
        rows.append([r["label"], r["case"], k + 1, E_TRUE[k], round(t[k], 2), round(r["mean"][k], 2),
                     "" if r["sd"] is None else round(r["sd"][k], 2),
                     "" if r["lo"] is None else round(r["lo"][k], 2),
                     "" if r["hi"] is None else round(r["hi"][k], 2),
                     "" if r["spread"] is None else round(r["spread"][k], 2), r["solves"]])
with open(OUT / "recovered_E.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["run", "case", "zone", "E_prescribed_GPa", "E_target_GPa", "E_recovered_GPa", "E_sd_GPa",
                "E_p2.5_GPa", "E_p97.5_GPa", "spread_sd_E_GPa", "kratos_solves"])
    w.writerows(rows)

# ---------- R1: recovered mean E ----------
labels = [r["label"] for r in runs]
ylims = [(150, 260), (110, 250), (90, 230)]
fig, axes = plt.subplots(1, 3, figsize=(13, 5.2), constrained_layout=True)
for k, ax in enumerate(axes):
    ax.axhline(E_TRUE[k], color=INK, lw=1.4, label="prescribed E")
    ax.axhline(E_harm[k], color=INK_2, lw=1.2, ls=":", label="harmonic mean of the 1000 beams")
    for i, r in enumerate(runs):
        y = r["mean"][k]
        failed = r["label"].endswith("bending") and k > 0
        if r["lo"] is not None:
            lo, hi = r["lo"][k], r["hi"][k]
            ax.plot([i, i], [max(lo, ylims[k][0]), min(hi, ylims[k][1])], color=ZONE[k],
                    lw=2.5, alpha=0.35 if failed else 1.0, solid_capstyle="round")
            if hi > ylims[k][1] or lo < ylims[k][0]:
                ax.text(i + 0.12, ylims[k][1] - 4, f"95 %:\n{lo:.0f}–{hi:.0f}", fontsize=8, color=INK_2, va="top")
        ax.plot(i, y, "o", ms=9, color="white" if failed else ZONE[k], mec=ZONE[k], mew=2, zorder=5)
        ax.text(i, ylims[k][0] + 3, f"{y:.0f}", ha="center", fontsize=9, color=INK)
    ax.set_xticks(range(len(runs)))
    ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=9)
    ax.set_ylim(*ylims[k])
    ax.grid(axis="x", visible=False)
    ax.set_title(f"zone {k+1}: prescribed {E_TRUE[k]:.1f} GPa", loc="left", color=ZONE[k])
axes[0].set_ylabel("recovered E  [GPa]   (bar: 95 % interval)")
axes[0].legend(loc="upper right", fontsize=8.5)
fig.suptitle("Recovered E per zone: mean-only lands on the harmonic mean; hollow = not identified (bending)",
             x=0.01, ha="left", color=INK, fontsize=12)
fig.savefig(OUT / "R1_recovered_E_mean.png")
plt.close(fig)

# ---------- R2: recovered spread ----------
pop_runs = [r for r in runs if r["spread"] is not None]
fig, ax = plt.subplots(figsize=(8.5, 4.4), constrained_layout=True)
w = 0.32
for j, r in enumerate(pop_runs):
    for k in range(3):
        xpos = k + (j - 0.5) * w
        ax.bar(xpos, r["spread"][k], width=w - 0.04, color=ZONE[k], alpha=0.45 if j == 0 else 1.0,
               edgecolor="white", lw=1.5)
        if r.get("spread_lo") is not None:
            ax.plot([xpos, xpos], [r["spread_lo"][k], r["spread_hi"][k]], color=INK, lw=1.5)
        ax.text(xpos, 1.0, f"{r['spread'][k]:.1f}", ha="center", fontsize=9, color="white")
for k in range(3):
    ax.plot([k - 0.4, k + 0.4], [E_real_sd[k]] * 2, color=INK, lw=1.4)
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
handles = [Line2D([], [], color=INK, lw=1.4, label="realised sd of the 1000 beams"),
           Patch(facecolor=INK_2, alpha=0.35, label="Gauss–Hermite (pale)"),
           Patch(facecolor=INK_2, label="hierarchical (solid, with 95 %)")]
ax.set_xticks(range(3))
ax.set_xticklabels([f"zone {k+1}" for k in range(3)])
ax.set_ylabel("recovered spread  sd(E)  [GPa]")
ax.set_ylim(0, 26)
ax.grid(axis="x", visible=False)
ax.legend(handles=handles, loc="upper center", ncol=3, fontsize=8.5, bbox_to_anchor=(0.5, 1.0))
ax.set_title("Spread of E across the population (mean-only methods cannot give this)", loc="left",
             color=INK, pad=22)
fig.savefig(OUT / "R2_recovered_E_spread.png")
plt.close(fig)
print(f"\nfigures and recovered_E.csv written to {OUT}")
