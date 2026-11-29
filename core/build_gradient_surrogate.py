"""Build the 1/alpha gradient surrogate for a case, then check it.

1. u and the slopes J = du/dalpha at the anchor (e.g. the mean-only result; never the
   truth), by the adjoint (1 primal + 1 adjoint solve per sensor) or by central
   differences ("sensitivity": "adjoint" or "finite_difference").
2. Self-check at the anchor: J against central differences (skipped when J already is
   central differences), and the identity sum_z alpha_z J_iz = -u_i, which holds for
   any linear elastic model.
3. Surrogate u_i(alpha) = sum_z c_iz / alpha_z with c_iz = -anchor_z^2 * J_iz. Exact
   when every zone's force follows from statics alone (statically determinate).
4. Check: full Kratos runs at the same points as build_surrogate.py (same box, same
   sampling code and seed), error in units of the noise sigma against the gate.

Run from the case's bayesian_inference folder. Settings come from the "surrogate" block
of ../case.json: anchor, half_width, alpha_floor, n_check, max_error_over_sigma, seed,
and optionally sensitivity.
"""
import csv
import json
import os
import sys

import joblib
import numpy as np
import KratosMultiphysics as Kratos
from adjoint_sensitivity import AdjointSensitivity
from gradient_surrogate import GradientSurrogate

OUTPUT = os.path.join("output", "surrogate")
IDENTITY_TOL = 1e-6   # |sum_z alpha_z J_iz + u_i| / |u_i|
FD_TOL = 1e-3         # |J - J_fd| / max |J_fd| of the column

with open("BayesianParameters.json") as f:
    settings = Kratos.Parameters(f.read())
with open("../case.json") as f:
    cfg = json.load(f)["surrogate"]
with open("../noise_sigma.json") as f:
    sigma = json.load(f)["sigma"]
method = cfg.get("sensitivity", "adjoint")

try:
    kratos_version = Kratos.Kernel.Version()
except Exception:
    kratos_version = "unknown"
print(f"Kratos {kratos_version}; sensitivity by {method}")

sens = AdjointSensitivity(settings, method)
zone_names, sensor_names = sens.zone_names, sens.sensor_names
if sens.adjoint_model:
    print(f"adjoint model: {sens.adjoint_model}")
n_zones = sens.n_zones

anchor = np.array(cfg["anchor"], float)
if anchor.size != n_zones:
    raise RuntimeError(f"anchor has {anchor.size} values for {n_zones} zones")
lo = np.maximum(anchor - cfg["half_width"], cfg["alpha_floor"])
hi = anchor + cfg["half_width"]
gate = cfg["max_error_over_sigma"]
os.makedirs(OUTPUT, exist_ok=True)
for name in ("surrogate.joblib", "check_runs.csv"):
    stale = os.path.join(OUTPUT, name)
    if os.path.exists(stale):
        os.remove(stale)      # a failed run must not leave older results behind
        print(f"removed old {stale}")

report = {"method": "gradient: u_i = sum_z c_iz / alpha_z, c from the slopes at the anchor",
          "sensitivity": method, "adjoint_model": sens.adjoint_model,
          "kratos_version": kratos_version,
          "zone_names": zone_names, "sensor_names": sensor_names,
          "anchor": anchor.tolist(), "alpha_low": lo.tolist(), "alpha_high": hi.tolist(),
          "sigma": sigma, "n_check": cfg["n_check"], "gate_error_over_sigma": gate,
          "max_error_over_sigma": None, "passed": False}


def finish(n_check_solves=0):
    """Solve counts into the report, then write it."""
    solves = {**sens.counts(), "check": n_check_solves}
    if sum(v for k, v in solves.items() if k != "adjoint") != sens.n_forward_solves():
        raise RuntimeError(f"solve counts {solves} do not add up to the forward model's "
                           f"{sens.n_forward_solves()}")
    report["solves"] = solves
    report["kratos_solves"] = sum(solves.values())
    sens.Finalize()
    with open(os.path.join(OUTPUT, "report.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(f"\n{report['kratos_solves']} Kratos solves: {solves['primal']} primal"
          + (" (one of the 3D twin)" if sens.twin is not None else "") + ", "
          f"{solves['adjoint']} adjoint, {solves['finite_difference']} finite difference, "
          f"{solves['check']} check runs")
    print(f"written: {OUTPUT}")


# 1. u and J at the anchor
u0, J = sens.evaluate(anchor)
report.update({"u_anchor": u0.tolist(), "J": J.tolist()})

# 2. self-check
floor = 1e-12 * np.abs(u0).max()
identity = np.abs(J @ anchor + u0) / np.maximum(np.abs(u0), floor)
# central differences carry a relative error of about (H / alpha)^2, 1e-4 at alpha 1,
# so with method finite_difference the identity holds only to FD_TOL
identity_tol = IDENTITY_TOL if method == "adjoint" else FD_TOL
check = {"identity_residual": identity.tolist(), "identity_tol": identity_tol,
         "fd_tol": FD_TOL}
ok = bool(identity.max() <= identity_tol)
if method == "adjoint":
    J_fd = sens.finite_difference(anchor)
    column = np.abs(J_fd).max(axis=0)
    column[column == 0.0] = 1.0
    diff = np.abs(J - J_fd) / column[None, :]
    rel = np.abs(J - J_fd) / np.where(J_fd == 0.0, 1.0, np.abs(J_fd))
    check.update({"J_fd": J_fd.tolist(), "relative_difference": rel.tolist(),
                  "difference_over_column_max": diff.tolist(),
                  "max_difference_over_column_max": float(diff.max())})
    ok = ok and bool(diff.max() <= FD_TOL)
check["passed"] = ok
report["self_check"] = check

print(f"\n{'sensor':<16}{'u':>14}" + "".join(f"{'J ' + z:>16}" for z in zone_names)
      + f"{'identity':>12}")
for i, name in enumerate(sensor_names):
    print(f"{name:<16}{u0[i]:>14.6e}" + "".join(f"{v:>16.6e}" for v in J[i])
          + f"{identity[i]:>12.2e}")
if method == "adjoint":
    print("|J - J_fd| / max |J_fd| of the column:", np.array2string(diff, precision=2))
print(f"self-check: identity worst {identity.max():.2e} (tol {identity_tol:g})"
      + (f", J vs FD worst {diff.max():.2e} (tol {FD_TOL:g})" if method == "adjoint" else "")
      + f"   {'PASS' if ok else 'FAIL'}")
if not ok:
    finish()
    sys.exit("self-check failed: the slopes at the anchor are wrong, no surrogate built")

# 3. surrogate
c = -anchor ** 2 * J
surrogate = GradientSurrogate(c, anchor, lo, hi, zone_names, sensor_names, u0, method)
report["c"] = c.tolist()

# 4. check against full runs, at the points build_surrogate.py draws
rng = np.random.default_rng(cfg["seed"])
points = rng.uniform(lo, hi, (cfg["n_check"], n_zones))
before = sens.fm.n_solves
u_full = np.array([sens.fm.Evaluate(a) for a in points], float)
n_check_solves = sens.fm.n_solves - before

err = np.abs(surrogate.predict(points) - u_full) / sigma     # (n_check, n_sensors)
worst = float(err.max())
passed = worst < gate
i_worst = int(err.max(axis=1).argmax())
report.update({"max_error_over_sigma": worst, "check_passed": passed, "passed": passed,
               "per_sensor_max_error_over_sigma": err.max(axis=0).tolist(),
               "worst_check_alpha": points[i_worst].tolist()})

with open(os.path.join(OUTPUT, "check_runs.csv"), "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow([f"alpha_{z + 1}" for z in range(n_zones)]
                    + [f"u_{n}" for n in sensor_names]
                    + [f"error_over_sigma_{n}" for n in sensor_names])
    for a, u, e in zip(points, u_full, err):
        writer.writerow([repr(float(v)) for v in list(a) + list(u) + list(e)])
if passed:
    joblib.dump(surrogate, os.path.join(OUTPUT, "surrogate.joblib"))

print("\ncheck, max error per sensor in sigma:",
      np.array2string(err.max(axis=0), precision=4))
print(f"worst {worst:.4f} sigma at alpha {np.array2string(points[i_worst], precision=3)}"
      f"   gate {gate}   {'PASS' if passed else 'FAIL'}")
finish(n_check_solves)
if not passed:
    sys.exit("gradient surrogate failed the check: the 1/alpha form is not exact for this "
             "model (zones interact), a correction term is needed. Do not use it for the "
             "hierarchical run.")
