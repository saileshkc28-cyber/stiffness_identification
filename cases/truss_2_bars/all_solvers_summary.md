# All solvers: truss_2_bars

## Zone 1

Deterministic stiffness (E_ref = 210.0 GPa)

| Stage / method                             | Mean a   | SD a     | Mean E GPa | SD E GPa | Kratos solves |
|---|---|---|---|---|---|
| Phase 1: prescribed stiffness              | 1.000000 |        - |  210.0000 |        - |             - |
| Single-realisation inference               | 1.006198 | 0.029702 |  211.3016 |   6.2374 |        16,000 |

Uncertain stiffness (E_ref = 210.0 GPa)

| Stage / method                             | Mean a   | SD a     | Mean E GPa | SD E GPa | Kratos solves |
|---|---|---|---|---|---|
| Phase 1: prescribed distribution           | 1.000000 | 0.100000 |  210.0000 |  21.0000 |             - |
| Phase 1: 1000 drawn specimens              | 0.999526 | 0.098934 |  209.9005 |  20.7761 |         1,000 |
| Phase 1: harmonic mean (mean-only target)  | 0.989672 |        - |  207.8311 |        - |             - |
| Mean-only pass                             | 0.995019 | 0.028793 |  208.9539 |   6.0466 |        16,000 |
| Mean + SD: three-point GH                  | 1.000476 | 0.100008 |  210.0999 |  21.0018 |        71,000 |
| Surrogate: hierarchical inference          | 0.999124 | 0.097440 |  209.8160 |  20.4625 |            65 |
| Gradient: adjoint 1/alpha surrogate + hierarchical | 0.999313 | 0.097462 |  209.8557 |  20.4669 | 37 = 1 primal + 2 adjoint + 4 FD + 30 check |

## Zone 2

Deterministic stiffness (E_ref = 210.0 GPa)

| Stage / method                             | Mean a   | SD a     | Mean E GPa | SD E GPa | Kratos solves |
|---|---|---|---|---|---|
| Phase 1: prescribed stiffness              | 0.600000 |        - |  126.0000 |        - |             - |
| Single-realisation inference               | 0.587574 | 0.010016 |  123.3904 |   2.1034 |        16,000 |

Uncertain stiffness (E_ref = 210.0 GPa)

| Stage / method                             | Mean a   | SD a     | Mean E GPa | SD E GPa | Kratos solves |
|---|---|---|---|---|---|
| Phase 1: prescribed distribution           | 0.600000 | 0.100000 |  126.0000 |  21.0000 |             - |
| Phase 1: 1000 drawn specimens              | 0.597231 | 0.099283 |  125.4186 |  20.8494 |         1,000 |
| Phase 1: harmonic mean (mean-only target)  | 0.579693 |        - |  121.7355 |        - |             - |
| Mean-only pass                             | 0.580162 | 0.009738 |  121.8340 |   2.0450 |        16,000 |
| Mean + SD: three-point GH                  | 0.601164 | 0.100236 |  126.2445 |  21.0496 |        71,000 |
| Surrogate: hierarchical inference          | 0.597164 | 0.099450 |  125.4045 |  20.8844 |            65 |
| Gradient: adjoint 1/alpha surrogate + hierarchical | 0.597139 | 0.099680 |  125.3991 |  20.9328 | 37 = 1 primal + 2 adjoint + 4 FD + 30 check |

Mean-only and single-realisation SD is posterior uncertainty, not a population spread. GH and hierarchical SD is the population spread. Phase 1 population solves make the synthetic data and are not part of any method's cost.
Surrogate check: worst error 0.0336 sigma (gate 0.05), PASS.
Gradient surrogate check: worst error 0.0000 sigma (gate 0.05), PASS. FD solves are the finite-difference self-check of the adjoint slopes at the anchor.
