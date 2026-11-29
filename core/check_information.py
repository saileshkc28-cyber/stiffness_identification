"""Information check for a case. Run from the case's bayesian_inference folder.

Each zone moves the sensors in its own pattern (a column of the sensitivity
matrix, in units of noise sigma). A zone is identifiable only by the part of its
sensor pattern that the other zones cannot reproduce. That leftover part, after a
least-squares fit with the other zones' patterns, gives the linearised posterior
sd of the zone: sd = 1 / norm(leftover).
"""
import json
import os

import numpy as np
import KratosMultiphysics as Kratos
from kratos_forward_model import KratosForwardModel
import sensors as sensor_tools

H = 0.01      # absolute step in alpha for the central difference
SHOW = 0.1    # report sensor movement for a change of 0.1 in alpha

with open("BayesianParameters.json") as f:
    settings = Kratos.Parameters(f.read())
with open("../damaged_system/StructuralMaterials.json") as f:
    blocks = json.load(f)["properties"]
with open("../noise_sigma.json") as f:
    sigma = json.load(f)["sigma"]

entries = [settings["parameters"][i] for i in range(settings["parameters"].size())]
model = Kratos.Model()
fm = KratosForwardModel(model, settings["forward_model"], entries)
n_zones = len(entries)

truth = {b["properties_id"]: b["Material"]["Variables"]["YOUNG_MODULUS"]
         for b in blocks if "YOUNG_MODULUS" in b["Material"]["Variables"]}
alpha_true = np.array([truth[ids[0]] / ref for ids, ref in zip(fm.prop_ids, fm.refs)])
print("\ntrue alpha:", np.round(alpha_true, 4))
print(f"noise sigma = {sigma:.6e} m")

sensor_list = sensor_tools.read_sensors(settings["forward_model"]["sensor_data_file"].GetString())
x_sensor = np.array([s["location"][0] for s in sensor_list])

# 1 + 2 * n_zones solves
u0 = fm.Evaluate(alpha_true)
J = np.zeros((len(u0), n_zones))
for k in range(n_zones):
    step = np.zeros(n_zones)
    step[k] = H
    J[:, k] = (fm.Evaluate(alpha_true + step) - fm.Evaluate(alpha_true - step)) / (2 * H)
Js = J / sigma   # sigma per unit alpha

print(f"\nsensor movement in sigma when alpha_k changes by {SHOW}")
print(f"{'sensor':>6} {'x':>8} " + " ".join(f"{'zone ' + str(k + 1):>9}" for k in range(n_zones)))
for i in range(len(u0)):
    print(f"{i + 1:>6} {x_sensor[i]:>8.4f} "
          + " ".join(f"{Js[i, k] * SHOW:>9.3f}" for k in range(n_zones)))

# Prior sd of a uniform prior on [a, b]
prior_sd = []
for entry in entries:
    bounds = entry["prior"]["parameters"]
    a, b = bounds[0].GetDouble(), bounds[1].GetDouble()
    prior_sd.append((b - a) / np.sqrt(12))
prior_sd = np.array(prior_sd)

# SMC posterior sd, if a run with per-zone alpha_std exists
smc_std = [None] * n_zones
if os.path.exists("output/summary.json"):
    with open("output/summary.json") as f:
        summary = json.load(f)
    for z in summary.get("zones", []):
        if "alpha_std" in z and 1 <= z.get("zone", 0) <= n_zones:
            smc_std[z["zone"] - 1] = z["alpha_std"]

totals, uniques, coefficients, sds = [], [], [], []
print("\nper zone (movement for a change of 0.1 in alpha, in sigma)")
for k in range(n_zones):
    total = np.linalg.norm(Js[:, k])
    others = np.delete(Js, k, axis=1)
    if others.shape[1] > 0:
        c = np.linalg.lstsq(others, Js[:, k], rcond=None)[0]
    else:
        c = np.zeros(0)
    leftover = Js[:, k] - others @ c
    unique = np.linalg.norm(leftover)
    sd = 1.0 / unique
    totals.append(total)
    uniques.append(unique)
    coefficients.append(c)
    sds.append(sd)

    other_names = [f"zone {j + 1}" for j in range(n_zones) if j != k]
    mix = ", ".join(f"{name}: {v:+.4f}" for name, v in zip(other_names, c)) or "none"
    smc = f"{smc_std[k]:.4f}" if smc_std[k] is not None else "n/a"
    print(f"zone {k + 1}: total {total * SHOW:.3f}, unique {unique * SHOW:.3f}, "
          f"unique/total {100 * unique / total:.1f} %")
    print(f"        mixing coefficients ({mix})")
    print(f"        sd from information {sd:.4f}, SMC std {smc}, prior sd {prior_sd[k]:.4f}")

s = np.linalg.svd(Js, compute_uv=False)
cond = s[0] / s[-1]
print("\nsingular values of Js:", np.array2string(s, precision=4))
print(f"condition number = {cond:.4e}")

os.makedirs("output", exist_ok=True)
result = {"step_h": H, "sigma": sigma, "alpha_true": alpha_true.tolist(),
          "sensor_x": x_sensor.tolist(), "u0": u0.tolist(),
          "J": J.tolist(), "Js": Js.tolist(),
          "zones": [{"zone": k + 1, "total": float(totals[k]),
                     "unique": float(uniques[k]),
                     "unique_over_total": float(uniques[k] / totals[k]),
                     "mixing_coefficients": coefficients[k].tolist(),
                     "sd_information": float(sds[k]),
                     "sd_prior": float(prior_sd[k]),
                     "sd_smc": smc_std[k]}
                    for k in range(n_zones)],
          "singular_values": s.tolist(), "condition_number": float(cond),
          "n_forward_solves": fm.n_solves}
with open("output/information_check.json", "w") as f:
    json.dump(result, f, indent=2)
print("written: output/information_check.json")

fm.Finalize()
