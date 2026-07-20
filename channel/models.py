"""Small-scale fading, LoS/NLoS assignment, SINR, MCS success, ETX, LET.

Executable form of the remaining Section II-C / II-D elements.
Power gains are normalized to unit mean so that path loss and shadowing
carry the mean level.
"""

from __future__ import annotations

import hashlib

import numpy as np
from scipy.special import gammaincc
from scipy.stats import ncx2

# --------------------------------------------------------------------------- #
# small-scale fading (unit-mean power gains)
# --------------------------------------------------------------------------- #


def nakagami_power_gain(m: float, size, rng: np.random.Generator
                        ) -> np.ndarray:
    """Nakagami-m envelope -> power gain ~ Gamma(shape=m, scale=1/m)."""
    return rng.gamma(shape=m, scale=1.0 / m, size=size)


def rician_power_gain(k_db: float, size, rng: np.random.Generator
                      ) -> np.ndarray:
    """Rician with K-factor [dB]; |h|^2 with E[|h|^2] = 1."""
    k = 10.0 ** (k_db / 10.0)
    mean_re = np.sqrt(k / (k + 1.0))
    std = np.sqrt(1.0 / (2.0 * (k + 1.0)))
    re = mean_re + std * rng.standard_normal(size)
    im = std * rng.standard_normal(size)
    return re ** 2 + im ** 2


def make_fading(cfg_channel: dict):
    f = cfg_channel["fading"]
    if f["model"] == "nakagami":
        m = float(f["m"])
        return lambda size, rng: nakagami_power_gain(m, size, rng)
    if f["model"] == "rician":
        k_db = float(f["k_db"])
        return lambda size, rng: rician_power_gain(k_db, size, rng)
    raise ValueError(f"unknown fading model: {f['model']}")


# --------------------------------------------------------------------------- #
# LoS / NLoS state — probabilistic per link, stable within a time block
# --------------------------------------------------------------------------- #


def los_state(id_a: str, id_b: str, block: int, p_los: float,
              run_seed: int) -> bool:
    """Deterministic per-(link, time-block) LoS draw.

    Hash of (unordered link id, block index, run seed) -> uniform in [0,1).
    Symmetric in the endpoints; changes only across blocks, so a link does
    not flip LoS state at the fading timescale.
    """
    a, b = sorted((str(id_a), str(id_b)))
    key = f"{a}|{b}|{block}|{run_seed}".encode()
    h = int.from_bytes(hashlib.sha256(key).digest()[:8], "big")
    return (h / 2 ** 64) < p_los


# --------------------------------------------------------------------------- #
# SINR and MCS success
# --------------------------------------------------------------------------- #

# minimal NR-style MCS ladder: (SINR threshold [dB], spectral eff. [b/s/Hz])
MCS_TABLE = [
    (2.0, 0.6),    # QPSK, low rate — robust default
    (8.0, 1.5),    # 16QAM
    (15.0, 3.0),   # 64QAM
]


def noise_dbm(bandwidth_hz: float, noise_figure_db: float) -> float:
    return (-174.0 + 10.0 * np.log10(float(bandwidth_hz))
            + float(noise_figure_db))


def sinr_db(prx_dbm: np.ndarray, interf_dbm: np.ndarray | None,
            bandwidth_hz: float, noise_figure_db: float) -> np.ndarray:
    """SINR from received power and aggregate interference (both dBm)."""
    n_mw = 10.0 ** (noise_dbm(bandwidth_hz, noise_figure_db) / 10.0)
    i_mw = 0.0 if interf_dbm is None else 10.0 ** (
        np.asarray(interf_dbm, dtype=float) / 10.0)
    s_mw = 10.0 ** (np.asarray(prx_dbm, dtype=float) / 10.0)
    return 10.0 * np.log10(s_mw / (n_mw + i_mw))


def tx_success(sinr_db_val: np.ndarray, mcs_index: int = 0) -> np.ndarray:
    """Link-to-system abstraction: success iff SINR >= MCS threshold."""
    thr = MCS_TABLE[mcs_index][0]
    return np.asarray(sinr_db_val) >= thr


# --------------------------------------------------------------------------- #
# derived routing metrics: ETX and LET (Section II-D / Eq. (2) features)
# --------------------------------------------------------------------------- #


def etx(p_success_fwd: float, p_success_rev: float | None = None) -> float:
    """Expected transmission count; reverse defaults to forward (symmetric)."""
    pf = float(np.clip(p_success_fwd, 1e-6, 1.0))
    pr = pf if p_success_rev is None else float(
        np.clip(p_success_rev, 1e-6, 1.0))
    return 1.0 / (pf * pr)


def let(pos_a, vel_a, pos_b, vel_b, tx_range_m: float) -> float:
    """Link Expiration Time (Su, Lee, Gerla): time until |dp + dv t| = R
    under first-order constant-velocity extrapolation. Returns +inf if the
    vehicles never separate beyond R (e.g., identical velocities in range).
    """
    dp = np.asarray(pos_b, float) - np.asarray(pos_a, float)
    dv = np.asarray(vel_b, float) - np.asarray(vel_a, float)
    a = float(dv @ dv)
    b = 2.0 * float(dp @ dv)
    c = float(dp @ dp) - tx_range_m ** 2
    if c > 0:
        return 0.0                      # already out of range
    if a < 1e-12:
        return np.inf                   # no relative motion
    disc = b * b - 4.0 * a * c          # >= 0 whenever c <= 0
    return (-b + np.sqrt(max(disc, 0.0))) / (2.0 * a)


def success_prob_analytic(cfg_fading: dict, snr_mean_db, thr_db: float
                          ) -> np.ndarray:
    """Closed-form P(SNR_mean + fading >= thr) for unit-mean power fading:
    Nakagami-m: gain ~ Gamma(m, 1/m) -> P = Q(m, m*g_req)
    Rician-K  : 2(K+1) gain ~ ncx2(df=2, nc=2K) -> ncx2.sf(2(K+1) g_req)
    """
    g_req = 10.0 ** ((thr_db - np.asarray(snr_mean_db, float)) / 10.0)
    if cfg_fading["model"] == "nakagami":
        m = float(cfg_fading["m"])
        return np.clip(gammaincc(m, m * g_req), 1e-2, 1.0)
    k = 10.0 ** (float(cfg_fading["k_db"]) / 10.0)
    return np.clip(ncx2.sf(2.0 * (k + 1.0) * g_req, 2, 2.0 * k), 1e-2, 1.0)
