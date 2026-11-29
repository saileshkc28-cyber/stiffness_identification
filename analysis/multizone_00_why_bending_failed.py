"""Why the bending cantilever (cases/beam_3_zones) could not identify zones 2 and 3.

Three figures, built on beam theory (analysis/beam_theory.py, ~2 % from Kratos)
and on the stored SMC particles of the bending run:
  W1_load_path.png       bending moment vs axial force, and each zone's share of the tip value
  W2_detectability.png   how much stiffness loss each zone needs before the sensors notice
  W3_same_readings.png   very different beams from the posterior that fit the data as well as the truth

Run from the repository root:  python analysis/multizone_00_why_bending_failed.py
"""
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
X = np.arange(1, 10) / 9                                   # sensor positions
ALPHA_TRUE = np.array([206.9, 180.0, 150.0]) / 206.9
SIGMA = {load: json.loads((ROOT / "cases" / c / "damaged_system" / "noise_model.json").read_text())["sigma"]
         for load, c in CASES.items()}


def tip_shares(load):
    """Fraction of the undamaged tip displacement produced by each zone."""
    tip = np.array([1.0])
    u1 = bt.displacement([1, 1, 1], tip, load)[0]
    shares = []
    for k in range(3):
        a = [1.0, 1.0, 1.0]
        a[k] = 1e9                                         # make zone k rigid: its contribution vanishes
        shares.append(1 - bt.displacement(a, tip, load)[0] / u1)
    return np.array(shares)


def signal(load, k, loss):
    """Combined signal of all 9 sensors, in sigma, when zone k loses `loss` of its stiffness."""
    u0 = bt.displacement([1, 1, 1], X, load)
    a = [1.0, 1.0, 1.0]
    a[k] = 1 - loss
    return np.linalg.norm((bt.displacement(a, X, load) - u0) / SIGMA[load])


def shade_zones(ax, labels=True):
    for k in range(3):
        ax.axvspan(bt.ZONE_EDGES[k], bt.ZONE_EDGES[k + 1], color=ZONE[k], alpha=0.07, lw=0)
        if labels:
            ax.text((bt.ZONE_EDGES[k] + bt.ZONE_EDGES[k + 1]) / 2, 1.0, f"zone {k+1}",
                    transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                    color=ZONE[k], fontsize=10)


shares = {load: tip_shares(load) for load in CASES}
print("Share of the tip displacement per zone (undamaged beam):")
for load in CASES:
    print(f"  {load:8s} " + "  ".join(f"zone {k+1}: {100*s:5.1f} %" for k, s in enumerate(shares[load]))
          + f"   (noise sigma = {100 * SIGMA[load] / abs(bt.displacement([1,1,1], np.array([1.0]), load)[0]):.1f} % of tip)")

# ---------- W1: load path ----------
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True,
                         gridspec_kw={"width_ratios": [1.25, 1]})
ax = axes[0]
shade_zones(ax)
xf = np.linspace(0, 1, 200)
ax.plot(xf, 1 - xf, color=INK, lw=2, label="bending moment  M(x) = F (L − x)")
ax.plot(xf, np.ones_like(xf), color=INK_2, lw=2, ls="--", label="axial force  N(x) = F")
ax.set_ylim(0, 1.15)
ax.set_xlim(0, 1)
ax.set_xlabel("position along beam  x [m]")
ax.set_ylabel("internal force / its maximum")
ax.set_title("What each zone carries", loc="left", pad=18)
ax.legend(loc="lower left", fontsize=9)

ax = axes[1]
w = 0.38
for i, load in enumerate(CASES):
    pos = np.arange(3) + (i - 0.5) * w
    bars = ax.bar(pos, 100 * shares[load], width=w - 0.03, color=ZONE,
                  alpha=1.0 if load == "bending" else 0.45, edgecolor="white", lw=1.5)
    for p, s in zip(pos, shares[load]):
        ax.text(p, 100 * s + 1.2, f"{100*s:.0f}%" if s > 0.05 else f"{100*s:.1f}%",
                ha="center", fontsize=9, color=INK)
ax.axhline(2, color=INK, lw=1, ls=":")
ax.text(1.6, 50, "dotted line: noise σ ≈ 2 % of the tip value\nzone 3 in bending sits below 2σ", fontsize=9, color=INK_2, ha="center")
ax.set_xticks(np.arange(3))
ax.set_xticklabels(["zone 1", "zone 2", "zone 3"])
ax.set_ylabel("share of tip displacement [%]")
ax.set_ylim(0, 80)
ax.grid(axis="x", visible=False)
ax.set_title("Who makes the tip move  (solid: bending, pale: axial)", loc="left", pad=18)
fig.suptitle("Cantilever in bending: the tip zone carries almost no moment, so it barely bends",
             x=0.01, ha="left", color=INK, fontsize=12)
fig.savefig(OUT / "W1_load_path.png")
plt.close(fig)

# ---------- W2: detectability ----------
loss = np.linspace(0, 0.8, 161)
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True, constrained_layout=True)
print("\nStiffness loss needed for a 3-sigma signal (all 9 sensors combined):")
for ax, load in zip(axes, CASES):
    line, notes = [], []
    for k in range(3):
        s = np.array([signal(load, k, d) for d in loss])
        ax.plot(100 * loss, s, color=ZONE[k], lw=2, label=f"zone {k+1}")
        needed = loss[np.argmax(s >= 3)] if (s >= 3).any() else np.nan
        line.append(f"zone {k+1}: {100*needed:4.1f} %")
        true_loss = 1 - ALPHA_TRUE[k]
        if true_loss > 0:
            st = signal(load, k, true_loss)
            ax.plot(100 * true_loss, st, "o", ms=9, color=ZONE[k], mec="white", mew=2, zorder=5)
            notes.append(f"zone {k+1}: {100*true_loss:.0f} % loss → {st:.1f} σ")
    ax.text(0.98, 0.04, "● damage in this case\n" + "\n".join(notes), transform=ax.transAxes,
            ha="right", va="bottom", fontsize=9, color=INK)
    print(f"  {load:8s} " + "   ".join(line))
    ax.axhline(3, color=INK, lw=1, ls="--")
    ax.text(79, 3.6, "3 σ: clearly detectable", fontsize=9, color=INK_2, ha="right")
    ax.set_yscale("log")
    ax.set_ylim(0.1, 300)
    ax.set_xlim(0, 80)
    ax.set_xlabel("stiffness loss in one zone [%]   (other zones intact)")
    ax.set_title(f"{load} load", loc="left")
axes[0].set_ylabel("signal at the 9 sensors  [σ]")
axes[0].legend(loc="upper left", fontsize=9)
fig.suptitle("How much damage before the sensors notice? Zone 3 in bending needs more than half its stiffness gone",
             x=0.01, ha="left", color=INK, fontsize=12)
fig.savefig(OUT / "W2_detectability.png")
plt.close(fig)

# ---------- W3: different beams, same readings ----------
levels = np.load(ROOT / "cases" / CASES["bending"] / "bayesian_inference" / "output" / "smc_levels.npz")
post = levels[sorted(k for k in levels.files if k.startswith("level_"))[-1]]
noise = json.loads((ROOT / "cases" / CASES["bending"] / "damaged_system" / "noise_model.json").read_text())
picks = [post[:, 2].argmin(), post[:, 2].argmax(), post[:, 1].argmax()]
u_ref = bt.displacement(ALPHA_TRUE, X, "bending")
sig = SIGMA["bending"]
actual_noise = (np.array(noise["u_hat"]) - np.array(noise["u_true"])) / sig

fig, ax = plt.subplots(figsize=(9, 4.6), constrained_layout=True)
shade_zones(ax)
ax.axhspan(-1, 1, color=INK_2, alpha=0.10, lw=0)
ax.axhline(0, color=INK, lw=1.2)
ax.plot(X, actual_noise, "o:", color=INK_2, ms=5, lw=1,
        label=f"the actual noise in this run   |r| = {np.linalg.norm(actual_noise):.1f} σ")
styles = ["-", "--", "-."]
print("\nPosterior particles of the bending run, compared with the truth (beam theory):")
for m, (idx, ls) in enumerate(zip(picks, styles)):
    a = post[idx]
    r = (bt.displacement(a, X, "bending") - u_ref) / sig
    print(f"  alpha = {a.round(3)}   readings differ from the truth beam by {np.linalg.norm(r):.1f} sigma in total")
    ax.plot(X, r, ls, marker="o", ms=5, color=INK, lw=1.6,
            label=rf"$\alpha$ = ({a[0]:.2f}, {a[1]:.2f}, {a[2]:.2f})   |r| = {np.linalg.norm(r):.1f} σ")
ax.set_xlim(0, 1.02)
ax.set_ylim(-4, 4)
ax.set_xlabel("sensor position x [m]")
ax.set_ylabel("reading minus truth-beam reading  [σ]")
ax.set_title("Three posterior beams vs the true beam (1.00, 0.87, 0.73): differences no larger than the noise",
             loc="left", fontsize=11, pad=18)
ax.legend(loc="lower left", fontsize=8.5)
fig.savefig(OUT / "W3_same_readings.png")
plt.close(fig)
print(f"\nfigures written to {OUT}")
