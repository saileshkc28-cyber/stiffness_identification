"""Multi-zone step 4a - the surrogate behind the hierarchical run.

Case: cases/beam_3_zones_axial_hierarchical, built by core/build_surrogate.py.
Uses only the saved Kratos runs (no scikit-learn needed):
  output/surrogate/training_runs.csv  base + 3 x 9 single-zone runs + 2 x 16 pair runs
  output/surrogate/check_runs.csv     30 full runs, all zones changed, with the surrogate error
  output/surrogate/report.json        settings, curves-only error, pass/fail

Writes:
  U1_design.png       where the 90 Kratos runs were placed in (alpha_1, alpha_2, alpha_3)
  U2_interaction.png  how much two neighbouring zones interact (exact, from Kratos)
  U3_check.png        surrogate error in the 30 check runs vs the 0.05 sigma gate
Run from the repository root:  python analysis/multizone_04_surrogate.py
"""
import csv
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from style import INK, INK_2, ZONE

ROOT = Path(__file__).resolve().parents[1]
CASE = ROOT / "cases" / "beam_3_zones_axial_hierarchical"
SUR = CASE / "bayesian_inference" / "output" / "surrogate"
OUT = ROOT / "analysis" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

rep = json.loads((SUR / "report.json").read_text())
cfg = json.loads((CASE / "case.json").read_text())["surrogate"]
sigma = rep["sigma"]
anchor, lo, hi = map(np.array, (rep["anchor"], rep["alpha_low"], rep["alpha_high"]))
n_z = len(anchor)

rows = list(csv.reader(open(SUR / "training_runs.csv")))[1:]
u_of = lambda r: np.array([float(v) for v in r[2:]])
u_base = u_of(rows[0])
curves = {z: [] for z in range(n_z)}                    # zone -> [(alpha, u)]
pair_rows = {}
for r in rows[1:]:
    if "+" in r[0]:
        pair_rows.setdefault(r[0], []).append(u_of(r))
    else:
        curves[int(r[0].split("_")[1]) - 1].append((float(r[1]), u_of(r)))
grid = {z: np.array([a for a, _ in curves[z]]) for z in curves}
change = {z: np.array([u - u_base for _, u in curves[z]]) for z in curves}
centre = len(grid[0]) // 2                              # the anchor is the middle grid point
step = (cfg["points_per_zone"] - 1) // (cfg["points_per_pair_axis"] - 1)

# rebuild the pair runs' alphas in the order build_surrogate.py made them, and the exact interaction
pairs = {}
for name, us in pair_rows.items():
    i, j = (int(t.split("_")[1]) - 1 for t in name.split("+"))
    pts, miss, k = [], [], 0
    for p in range(0, len(grid[i]), step):
        for q in range(0, len(grid[j]), step):
            if p == centre or q == centre:
                continue
            a = anchor.copy(); a[i], a[j] = grid[i][p], grid[j][q]
            pts.append(a)
            miss.append((us[k] - u_base - change[i][p] - change[j][q]) / sigma)
            k += 1
    pairs[(i, j)] = (np.array(pts), np.array(miss))

check = list(csv.DictReader(open(SUR / "check_runs.csv")))
a_check = np.array([[float(r[f"alpha_{z+1}"]) for z in range(n_z)] for r in check])
err = np.array([[float(r[f"error_over_sigma_disp_x_{s}"]) for s in range(1, 10)] for r in check])

n_curve = sum(len(v) for v in curves.values())
n_pair = sum(len(v[0]) for v in pairs.values())
print(f"Kratos solves: 1 base + {n_curve} single-zone + {n_pair} pair + {len(check)} check = "
      f"{1 + n_curve + n_pair + len(check)}  (report: {rep['kratos_solves']})")
print(f"Range per zone: alpha {lo.round(3)} to {hi.round(3)}  (anchor {anchor}, = the mean-only result)")
print(f"A full 3-D grid at {cfg['points_per_zone']} points per zone would need {cfg['points_per_zone']**n_z} solves")
for (i, j), (pts, miss) in pairs.items():
    worst = np.abs(miss).max(axis=1)
    print(f"Interaction zones {i+1}+{j+1} (exact, Kratos): max {np.abs(miss).max():.3f} sigma, "
          f"worst sensor {np.abs(miss).max(axis=0).argmax()+1}")
print(f"Check runs: curves only worst {rep['max_error_over_sigma_curves_only']:.3f} sigma -> FAIL vs gate "
      f"{rep['gate_error_over_sigma']}; with pair corrections worst {rep['max_error_over_sigma']:.3f} sigma -> "
      f"{'PASS' if rep['passed'] else 'FAIL'}")

# ---------- U1: design ----------
fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), constrained_layout=True)
for ax, (i, j) in zip(axes, [(0, 1), (1, 2), (0, 2)]):
    ax.add_patch(plt.Rectangle((lo[i], lo[j]), hi[i] - lo[i], hi[j] - lo[j], fill=False,
                               ec=INK_2, ls="--", lw=1))
    ax.plot(a_check[:, i], a_check[:, j], "x", color=INK_2, ms=6, mew=1.2, label="30 check runs (all zones move)")
    ax.plot(grid[i], np.full_like(grid[i], anchor[j]), "o", color=ZONE[i], ms=6,
            label=f"zone {i+1} alone (9 runs)")
    ax.plot(np.full_like(grid[j], anchor[i]), grid[j], "o", color=ZONE[j], ms=6,
            label=f"zone {j+1} alone (9 runs)")
    if (i, j) in pairs:
        p = pairs[(i, j)][0]
        ax.plot(p[:, i], p[:, j], "s", color=INK, ms=5, label=f"pair {i+1}+{j+1} (16 runs)")
    ax.plot(anchor[i], anchor[j], "*", color=INK, ms=16, mec="white", label="anchor (base run)")
    ax.set_xlabel(rf"$\alpha_{i+1}$", color=ZONE[i])
    ax.set_ylabel(rf"$\alpha_{j+1}$", color=ZONE[j])
    ax.set_title(f"zones {i+1} and {j+1}" + ("" if (i, j) in pairs else "  (not neighbours: no pair runs)"),
                 loc="left", fontsize=10.5)
handles = {}
for ax in axes:
    for h, l in zip(*ax.get_legend_handles_labels()):
        key = "zone alone (9 runs each)" if "alone" in l else ("neighbour pair (16 runs each)" if "pair" in l else l)
        if key not in handles:
            handles[key] = h
fig.legend(handles.values(), handles.keys(), loc="lower center", ncol=4, fontsize=9, bbox_to_anchor=(0.5, -0.08))
fig.suptitle(f"Where the {rep['kratos_solves']} Kratos runs went: one line per zone + a coarse grid per "
             f"neighbouring pair  (a full 9×9×9 grid would be {cfg['points_per_zone']**n_z})",
             x=0.01, ha="left", color=INK, fontsize=12)
fig.savefig(OUT / "U1_design.png")
plt.close(fig)

# ---------- U2: interaction ----------
fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), constrained_layout=True)
for ax, ((i, j), (pts, miss)) in zip(axes, pairs.items()):
    worst = np.abs(miss).max(axis=1)
    vals = sorted(set(np.round(pts[:, i], 6))), sorted(set(np.round(pts[:, j], 6)))
    M = np.full((len(vals[1]), len(vals[0])), np.nan)
    for a, w in zip(pts, worst):
        M[vals[1].index(round(a[j], 6)), vals[0].index(round(a[i], 6))] = w
    im = ax.imshow(M, origin="lower", cmap="Greys", vmin=0, vmax=0.12, aspect="auto")
    for r in range(M.shape[0]):
        for c in range(M.shape[1]):
            ax.text(c, r, f"{M[r, c]:.3f}", ha="center", va="center", fontsize=9,
                    color="white" if M[r, c] > 0.06 else INK)
    ax.set_xticks(range(len(vals[0])))
    ax.set_xticklabels([f"{v:.2f}" for v in vals[0]])
    ax.set_yticks(range(len(vals[1])))
    ax.set_yticklabels([f"{v:.2f}" for v in vals[1]])
    ax.set_xlabel(rf"$\alpha_{i+1}$", color=ZONE[i])
    ax.set_ylabel(rf"$\alpha_{j+1}$", color=ZONE[j])
    ax.grid(False)
    ax.set_title(f"zones {i+1}+{j+1}: what the single-zone curves miss, worst sensor [σ]", loc="left", fontsize=10.5)
fig.colorbar(im, ax=axes, shrink=0.85, label="interaction / σ   (gate 0.05)")
fig.suptitle("Two neighbouring zones changed together ≠ the sum of each changed alone: "
             "a small interaction (from Kratos, no fitting)", x=0.01, ha="left", color=INK, fontsize=12)
fig.savefig(OUT / "U2_interaction.png")
plt.close(fig)

# ---------- U3: check ----------
fig, ax = plt.subplots(figsize=(9, 4.4), constrained_layout=True)
xs = np.arange(1, 10)
for s in range(9):
    jitter = (np.random.default_rng(s).random(len(err)) - 0.5) * 0.35
    ax.plot(xs[s] + jitter, err[:, s], "o", ms=4, color=INK_2, alpha=0.6)
ax.plot(xs, err.max(axis=0), "_", ms=22, mew=2.5, color=INK, label="worst of the 30 checks (with pair corrections)")
gate = rep["gate_error_over_sigma"]
ax.axhline(gate, color=INK, ls="--", lw=1.2)
ax.text(0.6, gate + 0.002, f"gate {gate} σ", fontsize=9, color=INK)
ax.axhline(rep["max_error_over_sigma_curves_only"], color=ZONE[1], lw=1.5)
ax.text(9.4, rep["max_error_over_sigma_curves_only"] + 0.002, ha="right", s=
        f"curves only: worst {rep['max_error_over_sigma_curves_only']:.3f} σ → FAIL", fontsize=9, color=ZONE[1])
ax.set_xticks(xs)
ax.set_xticklabels([f"sensor {s}" for s in xs], rotation=30, fontsize=9)
ax.set_ylabel("|surrogate − Kratos| / σ")
ax.set_ylim(0, 0.08)
ax.set_title(f"Check: 30 full Kratos runs, every zone changed at once → worst {rep['max_error_over_sigma']:.3f} σ (PASS)",
             loc="left", fontsize=11)
ax.legend(loc="center right", fontsize=8.5)
fig.savefig(OUT / "U3_check.png")
plt.close(fig)
print(f"\nfigures written to {OUT}")
