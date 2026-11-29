# All solvers: ss_beam_2_zones

## Zone 1

Deterministic stiffness (E_ref = 210.0 GPa)

| Stage / method                             | Mean a   | SD a     | Mean E GPa | SD E GPa | Kratos solves |
|---|---|---|---|---|---|
| Phase 1: prescribed stiffness              | 1.000000 |        - |  210.0000 |        - |             - |
| Single-realisation inference               | 0.912541 | 0.056254 |  191.6336 |  11.8134 |        13,000 |

Uncertain stiffness (E_ref = 210.0 GPa)

| Stage / method                             | Mean a   | SD a     | Mean E GPa | SD E GPa | Kratos solves |
|---|---|---|---|---|---|
| Phase 1: prescribed distribution           | 1.000000 | 0.100000 |  210.0000 |  21.0000 |             - |
| Phase 1: 1000 drawn specimens              | 0.999526 | 0.098934 |  209.9005 |  20.7761 |         1,000 |
| Phase 1: harmonic mean (mean-only target)  | 0.989672 |        - |  207.8311 |        - |             - |
| Mean-only pass                             | 0.996901 | 0.067565 |  209.3493 |  14.1887 |        13,000 |
| Mean + SD: three-point GH                  | 1.007034 | 0.104039 |  211.4771 |  21.8483 |        68,000 |
| Surrogate: hierarchical inference          | 0.998823 | 0.096075 |  209.7528 |  20.1758 |            65 |
| Gradient: adjoint 1/alpha surrogate + hierarchical | 0.998812 | 0.096026 |  209.7505 |  20.1656 | 39 = 2 primal + 3 adjoint + 4 FD + 30 check |

## Zone 2

Deterministic stiffness (E_ref = 210.0 GPa)

| Stage / method                             | Mean a   | SD a     | Mean E GPa | SD E GPa | Kratos solves |
|---|---|---|---|---|---|
| Phase 1: prescribed stiffness              | 0.600000 |        - |  126.0000 |        - |             - |
| Single-realisation inference               | 0.633194 | 0.027083 |  132.9707 |   5.6874 |        13,000 |

Uncertain stiffness (E_ref = 210.0 GPa)

| Stage / method                             | Mean a   | SD a     | Mean E GPa | SD E GPa | Kratos solves |
|---|---|---|---|---|---|
| Phase 1: prescribed distribution           | 0.600000 | 0.100000 |  126.0000 |  21.0000 |             - |
| Phase 1: 1000 drawn specimens              | 0.597231 | 0.099283 |  125.4186 |  20.8494 |         1,000 |
| Phase 1: harmonic mean (mean-only target)  | 0.579693 |        - |  121.7355 |        - |             - |
| Mean-only pass                             | 0.579441 | 0.022524 |  121.6826 |   4.7301 |        13,000 |
| Mean + SD: three-point GH                  | 0.601426 | 0.102942 |  126.2994 |  21.6179 |        68,000 |
| Surrogate: hierarchical inference          | 0.597306 | 0.101346 |  125.4342 |  21.2826 |            65 |
| Gradient: adjoint 1/alpha surrogate + hierarchical | 0.597493 | 0.101484 |  125.4735 |  21.3116 | 39 = 2 primal + 3 adjoint + 4 FD + 30 check |

Mean-only and single-realisation SD is posterior uncertainty, not a population spread. GH and hierarchical SD is the population spread. Phase 1 population solves make the synthetic data and are not part of any method's cost.
Surrogate check: worst error 0.0335 sigma (gate 0.05), PASS.
Gradient surrogate check: worst error 0.0001 sigma (gate 0.05), PASS. FD solves are the finite-difference self-check of the adjoint slopes at the anchor.
