"""Branch 1 - solver/single_realisation: one beam, one sensor, one unknown alpha.

Reads the stored run in beam/ (no Kratos needed) and writes three figures:
  01a_problem.png    the inverse problem in data space: u(alpha) = u_ref / alpha
  01b_tempering.png  how SMC moves 1000 particles from prior to posterior
  01c_posterior.png  posterior of alpha vs truth, plus an analytic check

Run from the repository root:  python analysis/branch_01_single_realisation.py
"""
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from style import INK, INK_2, BLUE, ORANGE, AQUA

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "beam"
OUT = ROOT / "analysis" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# ---------- load the stored run ----------
noise = json.loads((RUN / "damaged_system" / "noise_model.json").read_text())
summary = json.loads((RUN / "bayesian_inference" / "output" / "summary.json").read_text())
levels = np.load(RUN / "bayesian_inference" / "output" / "smc_levels.npz")

sigma = noise["sigma"]                   # sensor noise [m]
u_true = noise["u_true"][0]              # tip deflection of the undamaged beam [m]
u_hat = noise["u_hat"][0]                # the one noisy reading [m]
alpha_true = 1.0                         # StructuralMaterials.json uses E = E_ref
q = levels["q"]                          # tempering exponents
n_levels = len(q)
post = levels[f"level_{n_levels - 1:02d}"][:, 0]
zone = summary["zones"][0]

# Linear elasticity: u is proportional to 1/E, so u(alpha) = u_true / alpha.
# Inverting the single reading gives the alpha the data point to on their own.
alpha_hat = u_true / u_hat
z_noise = (u_hat - u_true) / sigma
# First-order (delta-method) posterior width: d alpha = alpha * d u / u
sd_analytic = alpha_hat * sigma / abs(u_hat)

print("Branch 1 - single realisation")
print(f"  u_true  = {u_true:.4e} m,  u_hat = {u_hat:.4e} m,  sigma = {sigma:.3e} m")
print(f"  noise draw            = {z_noise:+.2f} sigma")
print(f"  alpha implied by data = {alpha_hat:.4f}")
print(f"  posterior (SMC)       = {zone['alpha_mean']:.4f} +/- {zone['alpha_std']:.4f}"
      f"   95% [{zone['alpha_p2.5']:.4f}, {zone['alpha_p97.5']:.4f}]")
print(f"  analytic width        = {sd_analytic:.4f}")
print(f"  truth inside 95% CI   = {zone['alpha_p2.5'] <= alpha_true <= zone['alpha_p97.5']}")
print(f"  tempering q           = {np.round(q, 4).tolist()}")
print(f"  forward solves        = {summary['n_forward_solves']}  (log evidence {summary['logcE']:.3f})")

um = 1e6  # plot displacements in micrometres

# ---------- 01a: the inverse problem in data space ----------
fig, ax = plt.subplots(figsize=(7.2, 4.4))
a = np.linspace(0.85, 1.15, 300)
ax.axhspan((u_hat - 2 * sigma) * um, (u_hat + 2 * sigma) * um, color=ORANGE, alpha=0.10, lw=0)
ax.axhspan((u_hat - sigma) * um, (u_hat + sigma) * um, color=ORANGE, alpha=0.18, lw=0)
ax.plot(a, u_true / a * um, color=INK_2, lw=2, label=r"forward model  $u(\alpha)=u_{\mathrm{ref}}/\alpha$")
ax.axhline(u_hat * um, color=ORANGE, lw=2, label=r"measured $\hat u$  ($\pm1\sigma$, $\pm2\sigma$ bands)")
ax.plot([alpha_true], [u_true * um], "o", ms=9, color=INK, zorder=5, label=r"truth  $\alpha=1$")
ax.plot([alpha_hat], [u_hat * um], "o", ms=9, color=ORANGE, mec="white", mew=2, zorder=5)
ax.annotate(rf"measured: data alone give $\alpha$ = {alpha_hat:.3f}", (alpha_hat, u_hat * um),
            xytext=(0.86, (u_hat - 4.0 * sigma) * um), color=INK, fontsize=10,
            arrowprops=dict(arrowstyle="-", color=INK_2, lw=1))
ax.annotate(f"truth; the noise moved the reading by {z_noise:+.2f} σ", (alpha_true, u_true * um),
            xytext=(0.965, (u_true + 3.2 * sigma) * um), color=INK, fontsize=10,
            arrowprops=dict(arrowstyle="-", color=INK_2, lw=1))
ax.set_xlabel(r"stiffness factor  $\alpha = E/E_{\mathrm{ref}}$")
ax.set_ylabel(r"tip deflection $u_y$  [µm]")
ax.set_title("One sensor, one unknown: reading the stiffness off the deflection", loc="left")
ax.legend(loc="lower right", fontsize=9)
fig.savefig(OUT / "01a_problem.png")
plt.close(fig)

# ---------- 01b: SMC tempering, prior -> posterior ----------
fig, axes = plt.subplots(n_levels, 1, figsize=(7.2, 1.55 * n_levels + 0.8), sharex=True,
                         constrained_layout=True)
bins = np.linspace(0.2, 2.0, 181)
for j, ax in enumerate(axes):
    x = levels[f"level_{j:02d}"][:, 0]
    ax.hist(x, bins=bins, color=BLUE, alpha=0.85, lw=0)
    ax.axvline(alpha_true, color=INK, lw=1.2, ls="--")
    ax.set_yticks([])
    ax.grid(axis="y", visible=False)
    name = "prior" if j == 0 else ("posterior" if j == n_levels - 1 else f"level {j}")
    ax.set_title(f"{name}:  β = {q[j]:.3f}    mean {x.mean():.3f}    sd {x.std():.3f}",
                 loc="left", fontsize=9.5, color=INK, pad=3)
fig.suptitle(r"SMC: 1000 particles move from the prior to the posterior as $\beta$ goes 0 → 1",
             x=0.01, ha="left", color=INK, fontsize=12)
axes[-1].set_xlabel(r"stiffness factor $\alpha$   (dashed: truth)")
fig.supylabel("particle count", color=INK_2, fontsize=11)
fig.savefig(OUT / "01b_tempering.png")
plt.close(fig)

# ---------- 01c: posterior vs truth vs analytic check ----------
fig, ax = plt.subplots(figsize=(7.2, 4.4))
lo, hi = zone["alpha_p2.5"], zone["alpha_p97.5"]
ax.axvspan(lo, hi, color=BLUE, alpha=0.08, lw=0)
ax.hist(post, bins=40, density=True, color=BLUE, alpha=0.85, lw=0,
        label=f"SMC posterior  {zone['alpha_mean']:.3f} ± {zone['alpha_std']:.3f}")
g = np.linspace(post.min() - 0.01, post.max() + 0.01, 300)
ax.plot(g, np.exp(-0.5 * ((g - alpha_hat) / sd_analytic) ** 2) / (sd_analytic * np.sqrt(2 * np.pi)),
        color=AQUA, lw=2, label=rf"analytic check  N({alpha_hat:.3f}, {sd_analytic:.3f}²)")
ax.axvline(alpha_true, color=INK, lw=1.5, ls="--", label=r"truth $\alpha$ = 1")
ax.axvline(zone["alpha_mean"], color=BLUE, lw=1.5)
ax.text(lo, ax.get_ylim()[1] * 0.98, " 95 % interval", va="top", fontsize=9, color=INK_2)
ax.set_xlabel(r"stiffness factor $\alpha$")
ax.set_ylabel("density")
ax.set_title("Posterior covers the truth: the 1.6 % offset comes from the noise draw",
             loc="left")
ax.legend(loc="upper right", fontsize=9)
fig.savefig(OUT / "01c_posterior.png")
plt.close(fig)

print(f"  figures written to {OUT}")
