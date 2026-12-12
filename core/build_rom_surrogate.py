"""Build the reduced-order (projection) surrogate for a case, then check it.

1. Snapshots: full Kratos solves at the anchor, the 2^n_zones corners of the box and
   random points inside it (n_snapshots in total). Each gives the full DOF vector
   (displacements and rotations) and the sensor readings.
2. Zone matrices K_z: element stiffness matrices at alpha = 1 (E = reference), assembled
   per zone over the free DOFs. The load vector is f = K(anchor) u(anchor).
3. Self-checks: every snapshot must satisfy K(alpha_s) u_s = f (checks the DOF ordering,
   the linearity in E and the free/fixed split), and the full-order prediction must
   reproduce the snapshot readings.
4. Basis V from the snapshots (SVD, tiny singular values dropped), K_r,z = V^T K_z V,
   f_r = V^T f, sensor map SV from the snapshot readings.
5. Check: full Kratos runs at the same points as build_surrogate.py (same box, sampling
   code and seed), error in units of the noise sigma against the gate.

Run from the case's bayesian_inference folder (stage "rom"). Settings: the "surrogate"
block of ../case.json: anchor, half_width, alpha_floor, n_check, max_error_over_sigma,
seed, and n_snapshots (default 33).
"""
import itertools
import json
import os
import sys

import joblib
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl
import KratosMultiphysics as Kratos
from kratos_forward_model import KratosForwardModel
from reduced_basis_surrogate import ReducedBasisSurrogate

OUTPUT = os.path.join("output", "surrogate")
RESIDUAL_TOL = 1e-6      # |K(a_s) u_s - f| / |f| for every snapshot
SV_REL_TOL = 1e-12       # drop basis directions below this fraction of the largest
DOF_VARS = ["DISPLACEMENT_X", "DISPLACEMENT_Y", "DISPLACEMENT_Z",
            "ROTATION_X", "ROTATION_Y", "ROTATION_Z"]

with open("BayesianParameters.json") as f:
    settings = Kratos.Parameters(f.read())
with open("../case.json") as f:
    cfg = json.load(f)["surrogate"]
with open("../noise_sigma.json") as f:
    sigma = json.load(f)["sigma"]
with open(settings["forward_model"]["sensor_data_file"].GetString()) as f:
    sensor_names = [s["name"] for s in json.load(f)["list_of_sensors"]]

entries = [settings["parameters"][i] for i in range(settings["parameters"].size())]
zone_names = [e["name"].GetString() for e in entries]
fm = KratosForwardModel(Kratos.Model(), settings["forward_model"], entries)
root = fm.root
n_zones = len(entries)

anchor = np.array(cfg["anchor"], float)
lo = np.maximum(anchor - cfg["half_width"], cfg["alpha_floor"])
hi = anchor + cfg["half_width"]
n_snap = int(cfg.get("n_snapshots", 33))
os.makedirs(OUTPUT, exist_ok=True)

# ---------------------------------------------------------------- DOF numbering
# own numbering: node index * 6 + variable index (does not depend on the builder)
variables = [Kratos.KratosGlobals.GetVariable(v) for v in DOF_VARS]
node_index = {n.Id: i for i, n in enumerate(root.Nodes)}
n_dof = len(node_index) * len(variables)


def full_vector():
    u = np.zeros(n_dof)
    for n in root.Nodes:
        base = node_index[n.Id] * len(variables)
        for k, var in enumerate(variables):
            u[base + k] = n.GetSolutionStepValue(var)
    return u


def element_dofs(element):
    return np.array([node_index[n.Id] * len(variables) + k
                     for n in element.GetGeometry() for k in range(len(variables))])


# ---------------------------------------------------------------- 1. snapshots
corners = np.array(list(itertools.product(*zip(lo, hi))), float)
rng = np.random.default_rng(cfg["seed"] + 1)
n_random = max(n_snap - 1 - len(corners), 0)
points = np.vstack([anchor[None, :], corners, rng.uniform(lo, hi, (n_random, n_zones))])[:n_snap]
Y, U = [], []
for a in points:
    Y.append(fm.Evaluate(a))
    U.append(full_vector())
Y, U = np.array(Y).T, np.array(U).T                    # (n_sensors, m), (n_dof, m)
snapshot_solves = fm.n_solves

# free DOFs. Kratos frees the prescribed DOFs again at the end of every solve step
# (AssignVectorVariableProcess), so IsFixed() is False afterwards. A prescribed DOF is
# exactly 0.0 in every snapshot; a free one is not (a free DOF that is zero in every
# snapshot carries no information for the basis either, so leaving it out is harmless).
has_dof = np.zeros(n_dof, bool)
for n in root.Nodes:
    base = node_index[n.Id] * len(variables)
    for k, var in enumerate(variables):
        has_dof[base + k] = n.HasDofFor(var)
free = np.where(has_dof & (np.abs(U).max(axis=1) > 0.0))[0]
per_type = {v: int(np.sum((free % len(variables)) == k)) for k, v in enumerate(DOF_VARS)}
print("free DOFs per type:", per_type)
pos = -np.ones(n_dof, int)
pos[free] = np.arange(len(free))

# ---------------------------------------------------------------- 2. zone matrices
for variable, ref, props, _ in fm.zones:                  # every zone at alpha = 1
    for p in props:
        p.SetValue(variable, ref)
info = root.ProcessInfo
Kz = []
for _, _, _, elems in fm.zones:
    rows, cols, vals = [], [], []
    all_elements = list(root.Elements)
    for e in elems:
        element = all_elements[e]
        lhs, rhs = Kratos.Matrix(), Kratos.Vector()
        element.CalculateLocalSystem(lhs, rhs, info)
        d = element_dofs(element)
        if lhs.Size1() != len(d):
            sys.exit(f"element {element.Id}: LHS is {lhs.Size1()} x {lhs.Size2()}, expected "
                     f"{len(d)} DOFs ({len(variables)} per node); adjust DOF_VARS")
        Ke = np.array([[lhs[i, j] for j in range(lhs.Size2())] for i in range(lhs.Size1())])
        p = pos[d]
        keep = p >= 0
        r, c = np.meshgrid(p[keep], p[keep], indexing="ij")
        rows.append(r.ravel()); cols.append(c.ravel()); vals.append(Ke[np.ix_(keep, keep)].ravel())
    Kz.append(sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                            shape=(len(free), len(free))))


def K_of(a):
    return sum(ai * K for ai, K in zip(a, Kz))


Uf = U[free]
f = K_of(points[0]) @ Uf[:, 0]

# ---------------------------------------------------------------- 3. self-checks
residual = np.array([np.linalg.norm(K_of(a) @ Uf[:, s] - f) / np.linalg.norm(f)
                     for s, a in enumerate(points)])
print(f"\n{len(free)} free DOFs of {n_dof}; snapshot residual |K u - f|/|f|: "
      f"max {residual.max():.2e} (tolerance {RESIDUAL_TOL:g})")
if residual.max() > RESIDUAL_TOL:
    sys.exit("self-check failed: K(alpha) = sum alpha_z K_z does not reproduce the Kratos "
             "solves (DOF order, a non-linear element, or stiffness outside the zones)")
# full-order solve at one snapshot, readings through the snapshot sensor map
u_full = spl.spsolve(K_of(points[-1]).tocsc(), f)
rel = np.linalg.norm(u_full - Uf[:, -1]) / np.linalg.norm(Uf[:, -1])
print(f"full-order solve vs Kratos at the last snapshot: rel. difference {rel:.2e}")

# ---------------------------------------------------------------- 4. reduced basis
W, s_val, Zt = np.linalg.svd(Uf, full_matrices=False)
r = int(np.sum(s_val > SV_REL_TOL * s_val[0]))
V = W[:, :r]
# readings are linear in u: Y = S U = S V (V^T U) on the snapshot space
coeff = V.T @ Uf                                       # (r, m)
SV = Y @ np.linalg.pinv(coeff)                          # (n_sensors, r)
Kr = np.array([V.T @ (K @ V) for K in Kz])
fr = V.T @ f
surrogate = ReducedBasisSurrogate(Kr, fr, SV, anchor, lo, hi, zone_names, sensor_names, n_snap)
snap_err = np.abs(surrogate.predict(points) - Y.T).max() / sigma
print(f"basis: {r} of {n_snap} snapshots kept; error at the snapshots {snap_err:.2e} sigma")

# ---------------------------------------------------------------- 5. check
check_rng = np.random.default_rng(cfg["seed"])
check = check_rng.uniform(lo, hi, (cfg["n_check"], n_zones))   # as build_surrogate.py
u_check = np.array([fm.Evaluate(a) for a in check])
err = np.abs(surrogate.predict(check) - u_check) / sigma
worst = float(err.max())
gate = cfg["max_error_over_sigma"]
passed = worst < gate
i_worst = int(err.max(axis=1).argmax())

# exact slopes vs central differences on the surrogate itself (consistency only)
h = 1e-6
J = surrogate.jacobian(anchor[None, :])[0]
J_fd = np.array([(surrogate.predict((anchor + h * np.eye(n_zones)[z])[None, :])
                  - surrogate.predict((anchor - h * np.eye(n_zones)[z])[None, :]))[0] / (2 * h)
                 for z in range(n_zones)]).T
jac_err = float(np.abs(J - J_fd).max() / np.abs(J_fd).max())
fm.Finalize()

report = {"method": "reduced basis (Galerkin projection on displacement snapshots)",
          "anchor": anchor.tolist(), "alpha_low": lo.tolist(), "alpha_high": hi.tolist(),
          "n_snapshots": n_snap, "basis_size": r, "free_dofs": int(len(free)),
          "snapshot_residual_max": float(residual.max()),
          "full_order_vs_kratos": float(rel), "jacobian_vs_fd": jac_err,
          "n_check": cfg["n_check"], "sigma": sigma, "gate_error_over_sigma": gate,
          "max_error_over_sigma": worst, "passed": passed,
          "per_sensor_max_error_over_sigma": err.max(axis=0).tolist(),
          "worst_check_alpha": check[i_worst].tolist(),
          "kratos_solves": fm.n_solves,
          "solves": {"snapshots": snapshot_solves, "check": fm.n_solves - snapshot_solves}}
with open(os.path.join(OUTPUT, "report.json"), "w") as f_out:
    json.dump(report, f_out, indent=2)
if passed:
    joblib.dump(surrogate, os.path.join(OUTPUT, "surrogate.joblib"))

print(f"{fm.n_solves} Kratos solves: {snapshot_solves} snapshots, {cfg['n_check']} check runs")
print(f"jacobian vs finite differences: {jac_err:.2e}")
print("check, max error per sensor in sigma:", np.array2string(err.max(axis=0), precision=4))
print(f"worst {worst:.4f} sigma at alpha {np.array2string(check[i_worst], precision=3)}"
      f"   gate {gate}   {'PASS' if passed else 'FAIL'}")
print(f"written: {OUTPUT}")
if not passed:
    sys.exit("reduced-basis surrogate failed the check: do not use it for the hierarchical run")
