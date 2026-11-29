"""The 3-zone beam model: where each zone is and what stiffness it was given.

Reads the mesh (Beam_3_zones.mdpa), the planted truth (damaged_system/StructuralMaterials.json),
the reference used in the inference (bayesian_inference/StructuralMaterialsBayes.json),
the prior (BayesianParameters.json) and the sensors, and draws them.

Writes analysis/figures/S1_model_setup.png and prints the zone table.
Run from the repository root:  python analysis/model_setup.py
"""
import json
import re
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, FancyArrow

from style import INK, INK_2, ZONE

ROOT = Path(__file__).resolve().parents[1]
CASE = ROOT / "cases" / "beam_3_zones_axial"          # all six 3-zone cases share this mesh
OUT = ROOT / "analysis" / "figures"
OUT.mkdir(parents=True, exist_ok=True)


def read_mdpa(path):
    text = path.read_text()
    nodes = {}
    block = re.search(r"Begin Nodes(.*?)End Nodes", text, re.S).group(1)
    for line in block.strip().splitlines():
        i, x, y, _ = line.split()
        nodes[int(i)] = (float(x), float(y))
    tris = {}
    for name, body in re.findall(r"Begin Geometries Triangle2D3 // GUI group identifier: (\S+)(.*?)End Geometries",
                                 text, re.S):
        tris[name] = [tuple(map(int, l.split()[1:])) for l in body.strip().splitlines()]
    return nodes, tris


def materials(path):
    props = json.loads(path.read_text())["properties"][1:]
    return {p["model_part_name"].split(".")[-1]: p["Material"]["Variables"] for p in props}


nodes, tris = read_mdpa(CASE / "Beam_3_zones.mdpa")
truth = materials(CASE / "damaged_system" / "StructuralMaterials.json")
ref = materials(CASE / "bayesian_inference" / "StructuralMaterialsBayes.json")
bayes = json.loads((CASE / "bayesian_inference" / "BayesianParameters.json").read_text())
prior = {p["target_sub_model_part"].split(".")[-1]: p["prior"]["parameters"] for p in bayes["parameters"]}
sensors = json.loads((CASE / "sensor_placement" / "sensor_data.json").read_text())["list_of_sensors"]
population = json.loads((ROOT / "cases" / "beam_3_zones_axial_population" / "case.json").read_text())["population"]

zones = sorted(tris)
print(f"Mesh: {len(nodes)} nodes, {sum(len(t) for t in tris.values())} linear triangles, "
      f"{len(next(iter(tris.values())))} per zone, one element row through the 0.1 m depth")
print(f"Material: plane stress, thickness 1 m, Poisson 0.29, density 7850 kg/m3\n")
print("zone   x-range [m]     elements   E_true [GPa]   alpha_true   E_ref [GPa]   prior on E [GPa]")
rows = []
for k, z in enumerate(zones):
    xs = [nodes[n][0] for tri in tris[z] for n in tri]
    E_t, E_r = truth[z]["YOUNG_MODULUS"], ref[z]["YOUNG_MODULUS"]
    lo, hi = prior[z]
    rows.append((k + 1, min(xs), max(xs), E_t, E_t / E_r, E_r, lo * E_r, hi * E_r))
    print(f"  {k+1}    {min(xs):.3f}-{max(xs):.3f}     {len(tris[z])} tri      {E_t/1e9:7.1f}"
          f"        {E_t/E_r:.3f}       {E_r/1e9:6.1f}       {lo*E_r/1e9:.1f} - {hi*E_r/1e9:.1f}")
sd = population["alpha_std"]
print(f"\nPopulation cases: each of {population['n_samples']} beams draws alpha_k ~ N(alpha_true_k, {sd}^2),"
      f" i.e. E_k ~ N(E_true_k, ({sd * 206.9:.2f} GPa)^2)")

# ---------- figure ----------
fig, ax = plt.subplots(figsize=(12, 4.6))
for k, z in enumerate(zones):
    for tri in tris[z]:
        ax.add_patch(Polygon([nodes[n] for n in tri], closed=True, facecolor=ZONE[k], alpha=0.22,
                             edgecolor=ZONE[k], lw=1.0))
    _, x0, x1, E_t, a_t, E_r, plo, phi = rows[k]
    xm = (x0 + x1) / 2
    ax.text(xm, 0.165, f"zone {k+1}", ha="center", fontsize=12, color=ZONE[k], weight="bold")
    ax.text(xm, 0.128, f"x = {x0:.3f} – {x1:.3f} m", ha="center", fontsize=9.5, color=INK_2)
    ax.text(xm, -0.045, f"E = {E_t/1e9:.1f} GPa", ha="center", fontsize=12, color=INK)
    ax.text(xm, -0.078, rf"$\alpha$ = {a_t:.3f}  ({100*(1-a_t):.0f} % loss)"
            if a_t < 0.999 else rf"$\alpha$ = 1.000  (intact)", ha="center", fontsize=10, color=INK)
    ax.text(xm, -0.108, f"population: N({E_t/1e9:.0f}, {sd*E_r/1e9:.1f}²) GPa",
            ha="center", fontsize=9, color=INK_2)
for x in (1 / 3, 2 / 3):
    ax.plot([x, x], [-0.005, 0.105], color=INK, lw=1.5, ls="--")

# clamp at x = 0
for y in np.linspace(0, 0.1, 6):
    ax.plot([-0.025, 0], [y - 0.012, y], color=INK, lw=1)
ax.plot([0, 0], [0, 0.1], color=INK, lw=3)
ax.text(-0.03, 0.05, "clamped\nu_x = u_y = 0", ha="right", va="center", fontsize=9.5, color=INK)

# loads at x = 1 (both cases, both drawn)
ax.add_patch(FancyArrow(1.005, 0.05, 0.07, 0, width=0.003, head_width=0.014, head_length=0.015,
                        color=INK, length_includes_head=True))
ax.text(1.09, 0.05, "axial:\n1000 N/m → 100 N", va="center", fontsize=9.5, color=INK)
ax.add_patch(FancyArrow(1.0, 0.19, 0, -0.075, width=0.003, head_width=0.016, head_length=0.014,
                        color=INK_2, length_includes_head=True))
ax.text(1.015, 0.165, "bending case\n(old): downward", fontsize=9, color=INK_2)

# sensors
sx = [s["location"][0] for s in sensors]
sy = [s["location"][1] for s in sensors]
ax.plot(sx, sy, "^", ms=9, color=INK, mec="white", mew=1.2, zorder=5)
ax.text(0.5, -0.135, r"$\alpha$ = E / E$_{ref}$,  E$_{ref}$ = 206.9 GPa      ▲ 9 displacement sensors on the mid-line (u_x in axial cases, u_y in bending cases)",
        ha="center", fontsize=9.5, color=INK)

ax.set_xlim(-0.16, 1.27)
ax.set_ylim(-0.15, 0.21)
ax.set_aspect("equal")
ax.axis("off")
ax.set_title(f"3-zone beam: 1.0 m × 0.1 m, plane stress, {sum(len(t) for t in tris.values())} linear triangles;"
             f" inference starts from E_ref = {rows[0][5]/1e9:.1f} GPa, prior "
             f"{rows[0][6]/1e9:.0f}–{rows[0][7]/1e9:.0f} GPa per zone",
             loc="left", fontsize=11, color=INK)
fig.savefig(OUT / "S1_model_setup.png")
plt.close(fig)
print(f"\nfigure written to {OUT / 'S1_model_setup.png'}")
