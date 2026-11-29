"""Run every multi-zone solver on one case, from deterministic to hierarchical.

Usage: python run_all.py <case>              run everything, then write the tables
       python run_all.py <case> --summary    only rewrite the tables from finished runs
       python run_all.py <case> --gradient   run only step 5, from a finished step 2

<case> is a finished deterministic case folder under cases/ (model, materials,
sensors, BayesianParameters). From it this script makes four population cases
next to it and runs, in order:

  1. <case>               deterministic   check -> phase1 -> infer
  2. <case>_population    mean-only       check -> population -> infer
  3. <case>_hermite       Gauss-Hermite   check -> hermite
  4. <case>_hierarchical  hierarchical    check -> population -> surrogate -> hierarchical
  5. <case>_gradient      hierarchical    check -> population -> gradient -> hierarchical
                          on the adjoint 1/alpha surrogate instead of the GP surrogate

The population cases get copies of the base case's input files and their own
case.json. Population, surrogate and hierarchical settings come from the base
case.json if it has those blocks, otherwise from DEFAULTS below. Step 5 uses the
box, check runs and gate of the surrogate block, plus the "gradient_surrogate" block
(base case.json, else DEFAULTS), e.g. "sensitivity": "finite_difference". The
surrogate anchor of steps 4 and 5 is the mean-only result from step 2, so the truth
is never used.

Each stage runs through run_case.py, exactly as by hand. The script stops at the
first stage that fails and prints a summary table at the end.
"""
import copy
import json
import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
CASES = os.path.join(ROOT, "cases")

# Same settings as cases/beam_3_zones_hierarchical; the anchor is filled in later.
DEFAULTS = {
    "population": {"n_samples": 1000, "alpha_std": 0.1, "seed": 20260802},
    "surrogate": {"half_width": 0.45, "alpha_floor": 0.2, "points_per_zone": 9,
                  "pairs": "neighbours", "points_per_pair_axis": 5, "n_check": 30,
                  "max_error_over_sigma": 0.05, "gp_jitter": 1e-10, "n_restarts": 8,
                  "seed": 20260911},
    "hierarchical": {"observations_file": "../damaged_system/population_samples.csv",
                     "nodes_per_zone": 7, "widen": 1.0, "sd_prior": [0.01, 0.3],
                     "sampler": {"python_module": "smc_acs_robust_sampler",
                                 "Parameters": {"n_particles": 1000, "p": 1, "burn": 2,
                                                "target_cov": 1.5,
                                                "random_seed": 20260802}}},
    "gradient_surrogate": {"sensitivity": "adjoint"},
}
# Surrogate settings the gradient stage reads, besides the anchor.
GRADIENT_KEYS = ("half_width", "alpha_floor", "n_check", "max_error_over_sigma", "seed")

# Files that stages write; never copied into a new case.
RESULTS = {"noise_sigma.json", "noise_model.json", "measured_data.csv",
           "population_samples.csv", "population_summary.json"}
FOLDERS = ["damaged_system", "bayesian_inference", "sensor_placement"]


def run(case, stage):
    print(f"\n{'=' * 70}\n  {case}: {stage}\n{'=' * 70}", flush=True)
    result = subprocess.run([sys.executable, os.path.join(ROOT, "run_case.py"), case, stage],
                            cwd=ROOT)
    if result.returncode != 0:
        sys.exit(f"\nstopped: '{stage}' failed for {case}. Fix it, then run again.")


def make_case(base, name, case_json):
    """Copy the base case's input files into cases/<name> and write its case.json."""
    src, dst = os.path.join(CASES, base), os.path.join(CASES, name)
    for folder in [""] + FOLDERS:
        os.makedirs(os.path.join(dst, folder), exist_ok=True)
        for f in os.listdir(os.path.join(src, folder)):
            path = os.path.join(src, folder, f)
            if (os.path.isfile(path) and f not in RESULTS and f != "case.json"
                    and f.endswith((".mdpa", ".json"))):
                shutil.copy2(path, os.path.join(dst, folder, f))
    with open(os.path.join(dst, "case.json"), "w") as f:
        json.dump(case_json, f, indent=4)
    print(f"case ready: cases/{name}")


def load(case, *parts):
    with open(os.path.join(CASES, case, *parts)) as f:
        return json.load(f)


def result_files(base):
    """Result files the tables read, per case."""
    hierarchical = [("bayesian_inference", "output", "hierarchical", "summary.json"),
                    ("bayesian_inference", "output", "surrogate", "report.json")]
    return {base: [("bayesian_inference", "output", "summary.json")],
            f"{base}_population": [("damaged_system", "population_summary.json"),
                                   ("bayesian_inference", "output", "summary.json")],
            f"{base}_hermite": [("bayesian_inference", "output", "gauss_hermite",
                                 "summary.json")],
            f"{base}_hierarchical": hierarchical,
            f"{base}_gradient": hierarchical}


def finished(case, files):
    return all(os.path.exists(os.path.join(CASES, case, *f)) for f in files)


def mean_only_anchor(base, population_case):
    """Surrogate anchor: the mean-only result of step 2, rounded."""
    if not finished(population_case, [("bayesian_inference", "output", "summary.json")]):
        sys.exit(f"no mean-only result in cases/{population_case}/bayesian_inference/output: "
                 f"finish step 2 first ('python run_all.py {base}' runs steps 1 to 5)")
    mean_only = load(population_case, "bayesian_inference", "output", "summary.json")
    return [round(z["alpha_mean"], 3) for z in mean_only["zones"]]


def run_gradient(base, gradient_case, anchor, noise, blocks):
    """Step 5: like step 4, with the gradient surrogate."""
    surrogate = {"anchor": anchor,
                 **{k: blocks["surrogate"][k] for k in GRADIENT_KEYS},
                 **{k: v for k, v in blocks["gradient_surrogate"].items() if k != "anchor"}}
    make_case(base, gradient_case, {**noise, "population": blocks["population"],
                                    "surrogate": surrogate,
                                    "hierarchical": blocks["hierarchical"]})
    for stage in ("check", "population", "gradient", "hierarchical"):
        run(gradient_case, stage)


def main():
    if len(sys.argv) not in (2, 3) or (len(sys.argv) == 3
                                       and sys.argv[2] not in ("--summary", "--gradient")):
        sys.exit(__doc__)
    base = sys.argv[1]
    if not os.path.isdir(os.path.join(CASES, base)):
        sys.exit(f"no case folder: cases/{base}")
    population_case = f"{base}_population"
    hermite_case = f"{base}_hermite"
    hierarchical_case = f"{base}_hierarchical"
    gradient_case = f"{base}_gradient"
    if len(sys.argv) == 3 and sys.argv[2] == "--summary":
        write_summary(base, population_case, hermite_case, hierarchical_case, gradient_case)
        return
    settings = load(base, "case.json")
    noise = {"noise_percent": settings.get("noise_percent", 2.0)}
    blocks = {k: copy.deepcopy(settings.get(k, v)) for k, v in DEFAULTS.items()}
    blocks["gradient_surrogate"] = {**DEFAULTS["gradient_surrogate"],
                                    **settings.get("gradient_surrogate", {})}

    if len(sys.argv) == 3:      # --gradient: step 5 only
        run_gradient(base, gradient_case, mean_only_anchor(base, population_case), noise,
                     blocks)
        missing = [c for c, files in result_files(base).items()
                   if c != gradient_case and not finished(c, files)]
        if missing:
            print(f"\ntables not rewritten: no finished results for {', '.join(missing)}")
        else:
            write_summary(base, population_case, hermite_case, hierarchical_case,
                          gradient_case)
        return

    # 1. deterministic
    for stage in ("check", "phase1", "infer"):
        run(base, stage)

    # 2. mean-only
    make_case(base, population_case, {**noise, "population": blocks["population"]})
    for stage in ("check", "population", "infer"):
        run(population_case, stage)

    # 3. Gauss-Hermite
    make_case(base, hermite_case, {**noise, "population": blocks["population"]})
    for stage in ("check", "hermite"):
        run(hermite_case, stage)

    # 4. hierarchical, centred on the mean-only result
    anchor = mean_only_anchor(base, population_case)
    surrogate = {"anchor": anchor, **{k: v for k, v in blocks["surrogate"].items()
                                      if k != "anchor"}}
    make_case(base, hierarchical_case, {**noise, "population": blocks["population"],
                                        "surrogate": surrogate,
                                        "hierarchical": blocks["hierarchical"]})
    for stage in ("check", "population", "surrogate", "hierarchical"):
        run(hierarchical_case, stage)

    # 5. hierarchical on the gradient surrogate, same anchor
    run_gradient(base, gradient_case, anchor, noise, blocks)

    write_summary(base, population_case, hermite_case, hierarchical_case, gradient_case)


def zone_values(case, bayes, materials_file):
    """YOUNG_MODULUS per zone, in the zone order of BayesianParameters.json."""
    blocks = {b["model_part_name"]: b["Material"]["Variables"]
              for b in load(case, *materials_file)["properties"]}
    return [blocks[p["target_sub_model_part"]]["YOUNG_MODULUS"] for p in bayes["parameters"]]


def write_summary(base, population_case, hermite_case, hierarchical_case, gradient_case):
    """Tables like the thesis Tables 2 and 3, one pair per zone; printed and saved.
    The gradient row is left out until step 5 has finished."""
    bayes = load(base, "bayesian_inference", "BayesianParameters.json")
    e_ref = zone_values(base, bayes, ("bayesian_inference", "StructuralMaterialsBayes.json"))
    e_true = zone_values(base, bayes, ("damaged_system", "StructuralMaterials.json"))
    det = load(base, "bayesian_inference", "output", "summary.json")
    pop = load(population_case, "damaged_system", "population_summary.json")
    mo = load(population_case, "bayesian_inference", "output", "summary.json")
    gh = load(hermite_case, "bayesian_inference", "output", "gauss_hermite", "summary.json")
    hi = load(hierarchical_case, "bayesian_inference", "output", "hierarchical",
              "summary.json")["posterior"]
    sur = load(hierarchical_case, "bayesian_inference", "output", "surrogate", "report.json")
    gr = gr_sur = None
    if finished(gradient_case, result_files(base)[gradient_case]):
        gr = load(gradient_case, "bayesian_inference", "output", "hierarchical",
                  "summary.json")["posterior"]
        gr_sur = load(gradient_case, "bayesian_inference", "output", "surrogate",
                      "report.json")
        counts = gr_sur["solves"]
        gr_solves = (f"{gr_sur['kratos_solves']:,} = {counts['primal']} primal + "
                     f"{counts['adjoint']} adjoint + "
                     + (f"{counts['finite_difference']} FD + "
                        if counts["finite_difference"] else "")
                     + f"{counts['check']} check")
        method = gr_sur["sensitivity"].replace("_", "-")
        gr_label = f"Gradient: {method} 1/alpha surrogate + hierarchical"

    def row(label, mean, sd, ref, solves):
        e_mean = f"{mean * ref / 1e9:.4f}"
        e_sd = "-" if sd is None else f"{sd * ref / 1e9:.4f}"
        return (f"| {label:<42} | {mean:.6f} | {'-' if sd is None else f'{sd:.6f}':>8} | "
                f"{e_mean:>9} | {e_sd:>8} | {solves:>13} |")

    head = ("| Stage / method                             | Mean a   | SD a     | "
            "Mean E GPa | SD E GPa | Kratos solves |\n"
            "|---|---|---|---|---|---|")
    lines = [f"# All solvers: {base}", ""]
    for z, ref in enumerate(e_ref):
        n = z + 1
        lines += [f"## Zone {n}", "",
                  f"Deterministic stiffness (E_ref = {ref / 1e9:.1f} GPa)", "", head,
                  row("Phase 1: prescribed stiffness", e_true[z] / ref, None, ref, "-"),
                  row("Single-realisation inference", det["zones"][z]["alpha_mean"],
                      det["zones"][z]["alpha_std"], ref, f"{det['n_forward_solves']:,}"),
                  "", f"Uncertain stiffness (E_ref = {ref / 1e9:.1f} GPa)", "", head,
                  row("Phase 1: prescribed distribution", pop["alpha_target_mean"][z],
                      pop["alpha_target_std"], ref, "-"),
                  row(f"Phase 1: {pop['n_samples']} drawn specimens",
                      pop["alpha_realised_mean"][z], pop["alpha_realised_std"][z], ref,
                      f"{pop['n_forward_solves']:,}"),
                  row("Phase 1: harmonic mean (mean-only target)",
                      pop["alpha_harmonic_mean"][z], None, ref, "-"),
                  row("Mean-only pass", mo["zones"][z]["alpha_mean"],
                      mo["zones"][z]["alpha_std"], ref, f"{mo['n_forward_solves']:,}"),
                  row("Mean + SD: three-point GH", gh["zones"][z]["recovered_mean"],
                      gh["zones"][z]["recovered_sd"], ref,
                      f"{gh['forward_solves_inference']:,}"),
                  row("Surrogate: hierarchical inference", hi[f"mu_{n}"]["mean"],
                      hi[f"sd_{n}"]["mean"], ref, f"{sur['kratos_solves']:,}")]
        if gr:
            lines.append(row(gr_label, gr[f"mu_{n}"]["mean"], gr[f"sd_{n}"]["mean"], ref,
                             gr_solves))
        lines.append("")
    lines += ["Mean-only and single-realisation SD is posterior uncertainty, not a population "
              "spread. GH and hierarchical SD is the population spread. Phase 1 population "
              "solves make the synthetic data and are not part of any method's cost.",
              f"Surrogate check: worst error {sur['max_error_over_sigma']:.4f} sigma "
              f"(gate {sur['gate_error_over_sigma']}), "
              f"{'PASS' if sur['passed'] else 'FAIL'}."]
    if gr:
        lines.append(f"Gradient surrogate check: worst error "
                     f"{gr_sur['max_error_over_sigma']:.4f} sigma "
                     f"(gate {gr_sur['gate_error_over_sigma']}), "
                     f"{'PASS' if gr_sur['passed'] else 'FAIL'}."
                     + (" FD solves are the finite-difference self-check of the adjoint "
                        "slopes at the anchor." if gr_sur["sensitivity"] == "adjoint" else
                        " FD solves are the slopes at the anchor."))
    text = "\n".join(lines)
    path = os.path.join(CASES, base, "all_solvers_summary.md")
    with open(path, "w") as f:
        f.write(text + "\n")
    print(f"\n{text}\n\nwritten: cases/{base}/all_solvers_summary.md")

if __name__ == "__main__":
    main()
