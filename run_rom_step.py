"""plate_d70: hierarchical population inference on the reduced-order surrogate.
Replaces steps 4-5 on the plate (the additive and 1/alpha surrogates fail the gate there).
Needs step 2 (mean-only) finished. Put next to run_all.py, run from the repo root:
    python run_rom_step.py            (default case plate_d70)
    python run_rom_step.py <base>"""
import copy
import sys
import run_all as r

base = sys.argv[1] if len(sys.argv) > 1 else "plate_d70"
pop, case = base + "_population", base + "_rom"
settings = r.load(base, "case.json")
noise = {"noise_percent": settings.get("noise_percent", 2.0)}
blocks = {k: copy.deepcopy(settings.get(k, v)) for k, v in r.DEFAULTS.items()}

anchor = r.mean_only_anchor(base, pop)
print("anchor from mean-only:", anchor)
surrogate = {"anchor": anchor, **{k: blocks["surrogate"][k] for k in r.GRADIENT_KEYS},
             "n_snapshots": settings.get("rom_snapshots", 33)}
r.make_case(base, case, {**noise, "population": blocks["population"], "surrogate": surrogate,
                         "hierarchical": blocks["hierarchical"]})
for stage in ("check", "population", "rom", "hierarchical"):
    r.run(case, stage)
print(f"\ndone: cases/{case}/bayesian_inference/output/surrogate/report.json and "
      f"output/hierarchical/summary.json")
