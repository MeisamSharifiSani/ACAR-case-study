"""Analytic verification of the channel module (no SUMO needed).

Every component is checked against its closed-form theory:
  pathloss  : exact values + slope changes at the breakpoints
  shadowing : variance == sigma^2, correlation(d_corr) ~ exp(-1)
  fading    : unit mean; Nakagami var = 1/m; Rician var = (2K+1)/(K+1)^2
  LoS       : empirical frequency ~ p_los; symmetric; block-stable
  SINR      : matches hand-computed value; noise floor = -92 dBm @20MHz/NF9
  LET       : quadratic-geometry cases
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from channel.pathloss import dual_slope_db, two_ray_db, fspl_db  # noqa: E402
from channel.shadowing import ShadowingField                      # noqa: E402
from channel import models as M                                   # noqa: E402

F = 5.9e9
rng = np.random.default_rng(0)


def test_pathloss():
    pl0 = float(fspl_db(np.array(1.0), F))
    # dual-slope, urban params: n1=2.1, n2=3.8, dc=200
    d = np.array([1.0, 100.0, 200.0, 400.0])
    pl = dual_slope_db(d, F, 2.1, 3.8, 200.0)
    assert abs(pl[0] - pl0) < 1e-9
    assert abs(pl[1] - (pl0 + 21.0 * np.log10(100))) < 1e-9
    # slope beyond dc: PL(400)-PL(200) = 38*log10(2)
    assert abs((pl[3] - pl[2]) - 38.0 * np.log10(2.0)) < 1e-9
    # monotone increasing
    dd = np.linspace(1, 500, 500)
    assert np.all(np.diff(dual_slope_db(dd, F, 2.1, 3.8, 200.0)) > 0)

    # two-ray: FSPL branch below breakpoint; 40log10 slope above; continuous
    lam = 299_792_458.0 / F
    d_b = 4 * np.pi * 1.5 * 1.5 / lam          # ~556 m
    below = two_ray_db(np.array([d_b * 0.5]), F, 1.5, 1.5)
    assert abs(below[0] - float(fspl_db(np.array([d_b * 0.5]), F)[0])) < 1e-9
    far = two_ray_db(np.array([d_b * 2, d_b * 4]), F, 1.5, 1.5)
    assert abs((far[1] - far[0]) - 40.0 * np.log10(2.0)) < 1e-9
    jump = (two_ray_db(np.array([d_b * 1.001]), F, 1.5, 1.5)[0]
            - two_ray_db(np.array([d_b * 0.999]), F, 1.5, 1.5)[0])
    assert abs(jump) < 0.1
    print("  pathloss                OK")


def test_shadowing():
    fld = ShadowingField(sigma_db=7.0, d_corr_m=20.0, seed=1)
    pts = rng.uniform(0, 2000, size=(20000, 2))
    v = fld.value(pts)
    assert abs(v.mean()) < 0.3, v.mean()
    assert abs(v.std() - 7.0) < 0.5, v.std()
    # correlation at separation = d_corr should be near exp(-1)=0.368
    d = 20.0
    ang = rng.uniform(0, 2 * np.pi, len(pts))
    pts2 = pts + d * np.stack([np.cos(ang), np.sin(ang)], axis=1)
    v2 = fld.value(pts2)
    rho = np.corrcoef(v, v2)[0, 1]
    assert 0.25 < rho < 0.50, rho
    # long separation -> decorrelated
    pts3 = pts + np.array([300.0, 0.0])
    rho3 = np.corrcoef(v, fld.value(pts3))[0, 1]
    assert abs(rho3) < 0.12, rho3
    print(f"  shadowing               OK  (std={v.std():.2f} dB, "
          f"rho(d_corr)={rho:.3f}, rho(300m)={rho3:.3f})")


def test_fading():
    n = 400_000
    g = M.nakagami_power_gain(1.5, n, rng)
    assert abs(g.mean() - 1.0) < 0.01
    assert abs(g.var() - 1.0 / 1.5) < 0.02          # Gamma var = 1/m
    k_db = 8.0
    k = 10 ** (k_db / 10)
    g2 = M.rician_power_gain(k_db, n, rng)
    assert abs(g2.mean() - 1.0) < 0.01
    assert abs(g2.var() - (2 * k + 1) / (k + 1) ** 2) < 0.02
    print("  fading                  OK")


def test_los():
    draws = [M.los_state("v1", "v2", b, 0.4, run_seed=7) for b in range(4000)]
    freq = np.mean(draws)
    assert 0.37 < freq < 0.43, freq
    assert (M.los_state("a", "b", 5, 0.4, 7)
            == M.los_state("b", "a", 5, 0.4, 7))          # symmetric
    assert (M.los_state("a", "b", 5, 0.4, 7)
            == M.los_state("a", "b", 5, 0.4, 7))          # deterministic
    print(f"  los assignment          OK  (freq={freq:.3f} vs p=0.400)")


def test_sinr():
    n_floor = M.noise_dbm(20e6, 9.0)
    assert abs(n_floor - (-174 + 73.0103 + 9)) < 0.01     # ~ -91.99 dBm
    # signal -80 dBm, no interference -> SINR ~ 11.99 dB
    s = M.sinr_db(np.array([-80.0]), None, 20e6, 9.0)
    assert abs(s[0] - (-80.0 - n_floor)) < 1e-9
    # interference equal to noise power -> 3 dB worse
    s2 = M.sinr_db(np.array([-80.0]), np.array([n_floor]), 20e6, 9.0)
    assert abs((s[0] - s2[0]) - 3.0103) < 0.01
    assert M.tx_success(np.array([5.0]))[0]
    assert not M.tx_success(np.array([1.0]))[0]
    print(f"  sinr/mcs                OK  (noise floor={n_floor:.2f} dBm)")


def test_etx_let():
    assert abs(M.etx(1.0) - 1.0) < 1e-12
    assert abs(M.etx(0.5) - 4.0) < 1e-12              # 1/(0.5*0.5)
    # head-on approach then separation: gap 100 m, closing 20 m/s, R=500
    t = M.let([0, 0], [10, 0], [100, 0], [-10, 0], 500.0)
    # relative pos 100, rel vel -20; |100-20t|=500 -> t=30
    assert abs(t - 30.0) < 1e-9
    assert M.let([0, 0], [10, 0], [100, 0], [10, 0], 500.0) == np.inf
    assert M.let([0, 0], [0, 0], [600, 0], [0, 0], 500.0) == 0.0
    print("  etx/let                 OK")


if __name__ == "__main__":
    print("channel component verification:")
    test_pathloss()
    test_shadowing()
    test_fading()
    test_los()
    test_sinr()
    test_etx_let()
    print("ALL CHANNEL TESTS PASSED")
