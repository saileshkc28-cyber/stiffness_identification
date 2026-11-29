"""Euler-Bernoulli / bar theory for the 1 m x 0.1 m cantilever with zone-wise E.

A hand check for the Kratos results, not a replacement: it ignores shear
deformation and the local effects at the clamp and at the loaded edge, so it
agrees with Kratos to about 2 % away from the ends.

Linearising u(alpha) around alpha_0 gives the classic "Fisher" estimate of the
posterior: covariance = (J^T J / sigma^2)^-1, with J = du/dalpha.
"""
import numpy as np

E_REF, H, B, L = 206.9e9, 0.1, 1.0, 1.0
F = 1000.0 * H                     # 1000 N/m line load on the 0.1 m end edge -> 100 N
I, A = B * H**3 / 12, B * H
ZONE_EDGES = np.array([0.0, 1 / 3, 2 / 3, 1.0])
_N = 20000
_t = (np.arange(_N) + 0.5) / _N * L
_dt = L / _N
_zone_of_t = np.minimum(np.searchsorted(ZONE_EDGES, _t, side="right") - 1, 2)


def displacement(alpha, x, load="bending"):
    """Sensor displacements [m] at positions x for zone factors alpha (length 3)."""
    alpha = np.asarray(alpha, float)[_zone_of_t]
    if load == "bending":       # u'' = M / EI, M = F (L - t), clamped at t = 0
        curvature = F * (L - _t) / (E_REF * alpha * I)
        u = -np.cumsum(np.cumsum(curvature) * _dt) * _dt
    else:                       # axial bar: u' = N / EA
        u = np.cumsum(F / (E_REF * alpha * A)) * _dt
    return np.interp(x, _t, u)


def jacobian(alpha, x, load="bending", step=1e-6):
    alpha = np.asarray(alpha, float)
    u0 = displacement(alpha, x, load)
    J = np.empty((len(x), len(alpha)))
    for k in range(len(alpha)):
        a = alpha.copy()
        a[k] += step
        J[:, k] = (displacement(a, x, load) - u0) / step
    return J


def linearised_posterior(alpha, x, sigma, load="bending"):
    """Gaussian approximation of the posterior: (sd per zone, correlation matrix)."""
    Jn = jacobian(alpha, x, load) / sigma
    C = np.linalg.inv(Jn.T @ Jn)
    sd = np.sqrt(np.diag(C))
    return sd, C / np.outer(sd, sd)
