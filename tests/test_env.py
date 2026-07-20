"""Synthetic verification of env/simulator.py (no SUMO needed).

Scenario: 5 static vehicles on a line, spacing 150 m (chain 0-1-2-3-4).
With range 500 m every node reaches up to +-3 neighbors, so GEO should
deliver 0->4 in 1-2 hops via the farthest-progress relay; a detached node
forces a void drop. Energy split must equal slot-energy bookkeeping.
"""

import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from env.simulator import PacketSim, Packet, SLOT_S      # noqa: E402
from agents.baselines import GEO_W, CAH_W                # noqa: E402
from mobility.trace_loader import Snapshot, FCDTrace      # noqa: E402


def make_line_trace(n=5, spacing=150.0, steps=30, t0=100.0):
    snaps = []
    for k in range(steps):
        pos = np.stack([np.arange(n) * spacing, np.zeros(n)], axis=1)
        snaps.append(Snapshot(
            time=t0 + k * 1.0,
            ids=[f"s{i}" for i in range(n)],
            pos=pos, speed=np.zeros(n), vel=np.zeros((n, 2))))
    return FCDTrace(snaps)


def load_cfg():
    root = Path(__file__).resolve().parents[1]
    return yaml.safe_load(open(root / "configs" / "highway.yaml",
                               encoding="utf-8"))


def test_delivery_and_metrics():
    cfg = load_cfg()
    sim = PacketSim(cfg, seed=5)
    tr = make_line_trace()
    for w, name in [(GEO_W, "GEO"), (CAH_W, "CA-H")]:
        m = PacketSim(cfg, seed=5).run(tr, w)
        assert m["generated"]["safety"] + m["generated"]["nonsafety"] > 20
        assert m["pdr_total"] > 0.85, (name, m["pdr_total"])
        assert m["mean_hops"] >= 1.0
        assert m["mean_delay_ms"] < 50.0, m["mean_delay_ms"]
        e = m["energy_j"]
        assert e["data"] > 0 and e["control"] > 0
        print(f"  {name:5s}: pdr={m['pdr_total']:.3f} "
              f"hops={m['mean_hops']:.2f} delay={m['mean_delay_ms']:.2f} ms "
              f"drops={m['drops']}")


def test_void_drop():
    """Isolated destination (2 km away, out of range) -> void/hop drops,
    zero delivery for those packets."""
    cfg = load_cfg()
    n = 3
    pos = np.array([[0.0, 0], [150.0, 0], [2000.0, 0]])
    snaps = [Snapshot(time=100.0 + k, ids=["a", "b", "far"],
                      pos=pos, speed=np.zeros(n), vel=np.zeros((n, 2)))
             for k in range(40)]
    tr = FCDTrace(snaps)
    m = PacketSim(cfg, seed=9).run(tr, GEO_W)
    # any packet destined to 'far' cannot be delivered
    assert m["drops"]["void"] + m["drops"]["hop_budget"] > 0
    print(f"  void  : drops={m['drops']} pdr={m['pdr_total']:.3f}")


def test_energy_bookkeeping():
    cfg = load_cfg()
    sim = PacketSim(cfg, seed=1)
    e_slot = sim.e_slot_j
    # 23 dBm ~ 0.19953 W ; slot 0.5 ms -> ~0.09977 mJ per attempt
    assert abs(e_slot - 10 ** (23 / 10) / 1000 * SLOT_S) < 1e-12
    m = sim.run(make_line_trace(), GEO_W)
    e = m["energy_j"]
    total_attempt_j = e["data"] + e["retx"]
    assert abs(total_attempt_j - m["tx_attempts"] * e_slot) < 1e-9
    print(f"  energy: attempts={m['tx_attempts']} "
          f"data+retx={total_attempt_j*1e3:.3f} mJ (exact bookkeeping)")


if __name__ == "__main__":
    print("packet-simulator verification:")
    test_delivery_and_metrics()
    test_void_drop()
    test_energy_bookkeeping()
    print("ALL ENV TESTS PASSED")
