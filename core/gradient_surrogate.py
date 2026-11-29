"""Surrogate from the slopes at one point: u_i(alpha) = sum over zones of c_iz / alpha_z.

For a statically determinate structure with E scaled per zone this is exact (unit-load
method). The coefficients come from the slopes J at the anchor: alpha_z * du_i/dalpha_z
= -c_iz / alpha_z, so c_iz = -anchor_z^2 * J_iz. build_gradient_surrogate.py checks the
form against full Kratos runs.

Same box as the GP surrogate (anchor +/- half_width, not below alpha_floor); predict
refuses alpha outside it.
"""
import numpy as np


class GradientSurrogate:
    def __init__(self, c, anchor, alpha_low, alpha_high, zone_names, sensor_names,
                 u_anchor=None, method=""):
        self.c = np.asarray(c, float)                 # (n_sensors, n_zones)
        self.anchor = np.asarray(anchor, float)
        self.alpha_low = np.asarray(alpha_low, float)
        self.alpha_high = np.asarray(alpha_high, float)
        self.zone_names = list(zone_names)
        self.sensor_names = list(sensor_names)
        self.u_anchor = None if u_anchor is None else np.asarray(u_anchor, float)
        self.method = method
        if self.c.shape != (len(self.sensor_names), len(self.zone_names)):
            raise ValueError(f"c has shape {self.c.shape} for {len(self.sensor_names)} "
                             f"sensors and {len(self.zone_names)} zones")

    def _checked(self, alpha):
        a = np.atleast_2d(np.asarray(alpha, float))
        if a.shape[1] != len(self.zone_names):
            raise ValueError(f"expected {len(self.zone_names)} zones, got {a.shape[1]}")
        tol = 1e-9 * (self.alpha_high - self.alpha_low)
        if np.any(a < self.alpha_low - tol) or np.any(a > self.alpha_high + tol):
            raise ValueError(f"alpha outside the surrogate range {self.alpha_low} to "
                             f"{self.alpha_high}")
        return a

    def predict(self, alpha):
        """alpha (n_points, n_zones) -> readings (n_points, n_sensors)."""
        return (1.0 / self._checked(alpha)) @ self.c.T

    def jacobian(self, alpha):
        """alpha (n_points, n_zones) -> du/dalpha (n_points, n_sensors, n_zones)."""
        a = self._checked(alpha)
        return -self.c[None, :, :] / a[:, None, :] ** 2
