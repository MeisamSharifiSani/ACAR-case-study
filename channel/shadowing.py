"""Spatially correlated log-normal shadowing.

A zero-mean Gaussian random field S(x) with standard deviation sigma [dB]
and (approximately) exponential spatial autocorrelation
    rho(delta) = exp(-delta / d_corr)
is synthesized with the sum-of-sinusoids method: wavenumber magnitudes are
drawn from the radial spectral density of the exponential ACF in 2D
(inverse-CDF sampling), directions uniformly. The field is *static in
space* — obstacles do not move — so temporal correlation of a moving link
arises naturally from the vehicles' motion through the field, and nearby
links (evaluated at nearby midpoints) share correlated attenuation, as
required by Section II-C.

Link shadowing is evaluated at the link midpoint (standard simplification
for common-obstruction correlation).
"""

from __future__ import annotations

import numpy as np


class ShadowingField:
    def __init__(self, sigma_db: float, d_corr_m: float, seed: int,
                 n_sinusoids: int = 160):
        self.sigma = float(sigma_db)
        self.d_corr = float(d_corr_m)
        rng = np.random.default_rng(seed)
        # inverse-CDF of p(k) ~ k (1 + (k dc)^2)^(-3/2):
        #   F(k) = 1 - (1 + (k dc)^2)^(-1/2)  ->  k = sqrt(1/(1-U)^2 - 1)/dc
        u = rng.random(n_sinusoids)
        k_mag = np.sqrt(1.0 / (1.0 - u) ** 2 - 1.0) / self.d_corr
        theta = rng.uniform(0.0, 2.0 * np.pi, n_sinusoids)
        self.kx = k_mag * np.cos(theta)
        self.ky = k_mag * np.sin(theta)
        self.phase = rng.uniform(0.0, 2.0 * np.pi, n_sinusoids)
        self.amp = self.sigma * np.sqrt(2.0 / n_sinusoids)

    def value(self, xy: np.ndarray) -> np.ndarray:
        """Field value(s) [dB] at points xy of shape (..., 2)."""
        xy = np.asarray(xy, dtype=float)
        arg = (xy[..., 0, None] * self.kx + xy[..., 1, None] * self.ky
               + self.phase)
        return self.amp * np.cos(arg).sum(axis=-1)

    def link_value(self, pos_a: np.ndarray, pos_b: np.ndarray) -> np.ndarray:
        """Shadowing [dB] for link(s) a->b, evaluated at the midpoint."""
        return self.value((np.asarray(pos_a) + np.asarray(pos_b)) / 2.0)
