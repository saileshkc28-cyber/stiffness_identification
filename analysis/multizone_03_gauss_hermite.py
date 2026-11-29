"""Multi-zone step 3 - Gauss-Hermite check (axial), cases/beam_3_zones_axial_hermite.

What gauss_hermite.py does:
  * assumes the population is KNOWN: alpha_k ~ N(mu_k, 0.1^2), mu = prescribed alpha
  * builds 7 beams: the centre (all zones at mu) and, for each zone, a low and a high
    beam at mu_k -/+ sqrt(3) * 0.1, the other zones held at mu
  * makes NOISE-FREE readings for each (7 Kratos solves) and runs one full SMC
    inversion per beam (7 x 16,000 = 112,000 solves)
  * per zone, combines centre/low/high with weights 2/3, 1/6, 1/6 into a mean and sd

Writes:
  H1_quadrature_points.png  where the 7 beams sit on each zone's population curve
  H2_inversions.png         what each inversion returned vs what it was given
Run from the repository root:  python analysis/multizone_03_gauss_hermite.py
"""
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from style import INK, INK_2, ZONE

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "cases" / "beam_3_zones_axial_hermite" / "bayesian_inference" / "output" / "gauss_hermite"
OUT = ROOT / "analysis" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
E_REF = 206.9

s = json.loads((RUN / "summary.json").read_text())
sd_pop = s["alpha_std"]
pts = s["points"]
true = np.array([p["alpha_true"] for p in pts]) * E_REF
mean = np.array([p["posterior_mean"] for p in pts]) * E_REF
sdev = np.array([p["posterior_sd"] for p in pts]) * E_REF
mu = true[0]
W = {"centre": 2 / 3, "low": 1 / 6, "high": 1 / 6}

print(f"Gauss-Hermite: {s['n_inversions']} inversions, {s['forward_solves_data']} solves for the data, "
      f"{s['forward_solves_inference']} for the inference; readings {s['measurement']}")
print("\npoint            E given to the beam [GPa]      E returned by the inversion [GPa]")
for p, t, m, d in zip(pts, true, mean, sdev):
    print(f"  {p['name']:12s}  {t.round(1)}   ->   " + "  ".join(f"{a:6.1f}±{b:4.1f}" for a, b in zip(m, d)))
print("\nzone   target mean / sd [GPa]    recovered mean / sd [GPa]    max shift when other zones move")
for z in s["zones"]:
    print(f"  {z['zone']}      {E_REF*z['target_mean']:6.1f} / {E_REF*z['target_sd']:4.1f}"
          f"            {E_REF*z['recovered_mean']:6.1f} / {E_REF*z['recovered_sd']:4.1f}"
          f"                {E_REF*z['max_shift_when_other_zones_move']:4.1f} GPa")

# ---------- H1: the quadrature points ----------
fig, axes = plt.subplots(1, 3, figsize=(13, 4.0), constrained_layout=True)
for k, ax in enumerate(axes):
    m, sd = mu[k], sd_pop * E_REF
    g = np.linspace(m - 4 * sd, m + 4 * sd, 300)
    pdf = np.exp(-0.5 * ((g - m) / sd) ** 2) / (sd * np.sqrt(2 * np.pi))
    ax.fill_between(g, pdf, color=ZONE[k], alpha=0.15, lw=0)
    ax.plot(g, pdf, color=ZONE[k], lw=1.5, label=f"assumed population N({m:.0f}, {sd:.1f}²)")
    top = pdf.max()
    for name, x in (("low", m - np.sqrt(3) * sd), ("centre", m), ("high", m + np.sqrt(3) * sd)):
        h = top * 1.25 * W[name] / W["centre"] * 0.8
        ax.plot([x, x], [0, h], color=INK, lw=2.5)
        ax.plot(x, h, "o", ms=8, color=INK)
        ax.text(x, h + top * 0.05, f"{x:.1f} GPa\nweight {W[name]:.2f}", ha="center", fontsize=8.5, color=INK)
    ax.set_ylim(0, top * 1.35)
    ax.set_yticks([])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("E  [GPa]")
    ax.set_title(f"zone {k+1}: 3 beams (others held at their mean)", loc="left", fontsize=10.5, color=ZONE[k])
    ax.legend(loc="upper right", fontsize=8)
fig.suptitle("Gauss–Hermite replaces each zone's population curve by 3 weighted beams: μ − √3σ, μ, μ + √3σ "
             "(centre shared → 7 beams)", x=0.01, ha="left", color=INK, fontsize=12)
fig.savefig(OUT / "H1_quadrature_points.png")
plt.close(fig)

# ---------- H2: what each inversion returned ----------
fig, axes = plt.subplots(1, 3, figsize=(13, 4.3), constrained_layout=True)
for k, ax in enumerate(axes):
    lo, hi = mu[k] - 55, mu[k] + 55
    ax.plot([lo, hi], [lo, hi], color=INK_2, lw=1, ls="--", label="returned = given")
    own = [0, 1 + 2 * k, 2 + 2 * k]                  # centre, this zone low, this zone high
    other = [i for i in range(1, len(pts)) if i not in own]
    ax.errorbar(true[own, k], mean[own, k], yerr=sdev[own, k], fmt="o", ms=8, color=ZONE[k],
                capsize=4, lw=1.5, label="this zone moved (centre, low, high)")
    ax.plot(true[other, k], mean[other, k], "x", ms=8, mew=2, color=INK,
            label="another zone moved, this one held at μ")
    for i in own:
        ax.annotate(f"{mean[i, k] - true[i, k]:+.1f}", (true[i, k], mean[i, k]), xytext=(8, -12),
                    textcoords="offset points", fontsize=8.5, color=INK)
    z = s["zones"][k]
    ax.set_title(f"zone {k+1}:  mean {E_REF*z['recovered_mean']:.1f} (target {E_REF*z['target_mean']:.1f}),"
                 f"  sd {E_REF*z['recovered_sd']:.1f} (target {E_REF*z['target_sd']:.1f})",
                 loc="left", fontsize=10, color=ZONE[k])
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    ax.set_xlabel("E given to the beam  [GPa]")
    ax.legend(loc="upper left", fontsize=7.8)
axes[0].set_ylabel("E returned by the inversion  [GPa]\n(bar: posterior sd)")
fig.suptitle("7 inversions on noise-free readings: each returns (nearly) the E it was given → combined mean and sd "
             "match the assumed population", x=0.01, ha="left", color=INK, fontsize=12)
fig.savefig(OUT / "H2_inversions.png")
plt.close(fig)
print(f"\nfigures written to {OUT}")
