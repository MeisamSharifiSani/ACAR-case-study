"""Path-loss models — executable form of Section II-C (Table: pathloss).

All functions are vectorized over distance arrays [m] and return loss [dB].
"""

from __future__ import annotations

import numpy as np

C = 299_792_458.0  # speed of light [m/s]


def fspl_db(d_m: np.ndarray, f_hz: float) -> np.ndarray:
    """Free-space path loss."""
    d = np.maximum(np.asarray(d_m, dtype=float), 1e-3)
    return 20.0 * np.log10(4.0 * np.pi * d * f_hz / C)


def dual_slope_db(d_m: np.ndarray, f_hz: float, n1: float, n2: float,
                  d_c: float, d0: float = 1.0) -> np.ndarray:
    """Urban dual-slope model.

    PL(d) = PL0(d0) + 10 n1 log10(d/d0)                    , d <= d_c
          = PL0(d0) + 10 n1 log10(d_c/d0) + 10 n2 log10(d/d_c), d > d_c
    with PL0 the free-space loss at the reference distance d0.
    """
    d = np.maximum(np.asarray(d_m, dtype=float), d0)
    pl0 = float(fspl_db(np.array(d0), f_hz))
    near = pl0 + 10.0 * n1 * np.log10(d / d0)
    far = (pl0 + 10.0 * n1 * np.log10(d_c / d0)
           + 10.0 * n2 * np.log10(d / d_c))
    return np.where(d <= d_c, near, far)


def two_ray_db(d_m: np.ndarray, f_hz: float, h_t: float, h_r: float
               ) -> np.ndarray:
    """Highway two-ray ground-reflection model with breakpoint.

    Below the breakpoint d_b = 4*pi*h_t*h_r/lambda the direct path dominates
    (free-space); beyond it the classical 40 log10(d) two-ray asymptote
    PL = 40 log10(d) - 20 log10(h_t h_r) applies. Continuity is enforced at
    d_b by construction of the asymptote.
    """
    d = np.maximum(np.asarray(d_m, dtype=float), 1.0)
    lam = C / f_hz
    d_b = 4.0 * np.pi * h_t * h_r / lam
    near = fspl_db(d, f_hz)
    far = 40.0 * np.log10(d) - 20.0 * np.log10(h_t * h_r)
    # shift the far branch so the two branches meet at d_b (no jump)
    offset = float(fspl_db(np.array(d_b), f_hz)) - (
        40.0 * np.log10(d_b) - 20.0 * np.log10(h_t * h_r))
    return np.where(d <= d_b, near, far + offset)


def make_pathloss(cfg_channel: dict):
    """Factory: returns pl(d_m) -> dB for the scenario config block."""
    f_hz = float(cfg_channel["carrier_frequency_hz"])
    p = cfg_channel["path_loss"]
    if p["model"] == "dual_slope":
        return lambda d: dual_slope_db(
            d, f_hz, p["n1"], p["n2"], p["critical_distance_m"],
            p.get("reference_distance_m", 1.0))
    if p["model"] == "two_ray":
        return lambda d: two_ray_db(
            d, f_hz, p["antenna_height_tx_m"], p["antenna_height_rx_m"])
    raise ValueError(f"unknown path-loss model: {p['model']}")
