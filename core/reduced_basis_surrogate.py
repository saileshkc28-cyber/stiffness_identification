"""Reduced-order (projection) surrogate for zone stiffness factors.

Linear elasticity with one factor per zone: K(alpha) = sum_z alpha_z K_z exactly.
With an orthonormal basis V of displacement snapshots (free DOFs):
    K_r(alpha) = sum_z alpha_z (V^T K_z V),   u_r = K_r(alpha)^-1 (V^T f),   readings = SV u_r
Zone interactions are exact inside the snapshot space. Exact slopes:
    d readings / d alpha_z = -SV K_r^-1 (V^T K_z V) u_r
Same interface as GradientSurrogate (predict, jacobian, alpha_low/high, anchor, names),
so hierarchical.py uses it unchanged. Pure numpy: pickles with joblib.
"""
import numpy as np

CHUNK = 20000      # points per batched solve (memory: CHUNK * m * m * 8 bytes)


class ReducedBasisSurrogate:
    def __init__(self, Kr, fr, SV, anchor, alpha_low, alpha_high, zone_names, sensor_names,
                 n_snapshots):
        self.Kr = np.asarray(Kr, float)              # (n_zones, m, m)
        self.fr = np.asarray(fr, float)              # (m,)
        self.SV = np.asarray(SV, float)              # (n_sensors, m)
        self.anchor = np.asarray(anchor, float)
        self.alpha_low = np.asarray(alpha_low, float)
        self.alpha_high = np.asarray(alpha_high, float)
        self.zone_names = list(zone_names)
        self.sensor_names = list(sensor_names)
        self.n_snapshots = int(n_snapshots)
        self.method = "reduced_basis"

    def _checked(self, alpha):
        a = np.atleast_2d(np.asarray(alpha, float))
        if a.shape[1] != len(self.zone_names):
            raise ValueError(f"expected {len(self.zone_names)} zones, got {a.shape[1]}")
        tol = 1e-9 * (self.alpha_high - self.alpha_low)
        if np.any(a < self.alpha_low - tol) or np.any(a > self.alpha_high + tol):
            raise ValueError(f"alpha outside the surrogate range {self.alpha_low} to "
                             f"{self.alpha_high}")
        return a

    def _reduced(self, a):
        """a (n, n_zones) -> K_r (n, m, m), u_r (n, m)."""
        K = np.einsum("nz,zij->nij", a, self.Kr)
        u = np.linalg.solve(K, np.broadcast_to(self.fr, (len(a), len(self.fr)))[..., None])[..., 0]
        return K, u

    def predict(self, alpha):
        """alpha (n_points, n_zones) -> readings (n_points, n_sensors)."""
        a = self._checked(alpha)
        out = np.empty((len(a), self.SV.shape[0]))
        for s in range(0, len(a), CHUNK):
            _, u = self._reduced(a[s:s + CHUNK])
            out[s:s + CHUNK] = u @ self.SV.T
        return out

    def jacobian(self, alpha):
        """alpha (n_points, n_zones) -> d readings / d alpha (n_points, n_sensors, n_zones)."""
        a = self._checked(alpha)
        out = np.empty((len(a), self.SV.shape[0], len(self.zone_names)))
        for s in range(0, len(a), CHUNK):
            K, u = self._reduced(a[s:s + CHUNK])
            rhs = -np.einsum("zij,nj->niz", self.Kr, u)              # (n, m, n_zones)
            du = np.linalg.solve(K, rhs)                              # (n, m, n_zones)
            out[s:s + CHUNK] = np.einsum("sm,nmz->nsz", self.SV, du)
        return out
