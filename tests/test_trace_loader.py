"""Synthetic-data verification of mobility/trace_loader.py (no SUMO needed)."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mobility.trace_loader import FCDTrace  # noqa: E402

SYNTHETIC = """<?xml version="1.0" encoding="UTF-8"?>
<fcd-export>
    <timestep time="0.00">
        <vehicle id="v0" x="0.0" y="0.0" speed="10.0" angle="90.0"/>
        <vehicle id="v1" x="100.0" y="0.0" speed="20.0" angle="0.0"/>
    </timestep>
    <timestep time="0.10">
        <vehicle id="v0" x="1.0" y="0.0" speed="10.0" angle="90.0"/>
        <vehicle id="v1" x="100.0" y="2.0" speed="20.0" angle="0.0"/>
        <vehicle id="v2" x="50.0" y="50.0" speed="15.0" angle="180.0"/>
    </timestep>
    <timestep time="0.20">
        <vehicle id="v0" x="2.0" y="0.0" speed="10.0" angle="90.0"/>
    </timestep>
</fcd-export>
"""


def main() -> None:
    p = Path(__file__).parent / "_synthetic.fcd.xml"
    p.write_text(SYNTHETIC, encoding="utf-8")

    tr = FCDTrace.from_file(p)
    assert len(tr) == 3, f"expected 3 timesteps, got {len(tr)}"

    s0 = tr.at(0.0)
    assert s0.n == 2 and s0.ids == ["v0", "v1"]
    # angle=90 (east): vx=+speed, vy~0
    assert np.allclose(s0.vel[0], [10.0, 0.0], atol=1e-9)
    # angle=0 (north): vx~0, vy=+speed
    assert np.allclose(s0.vel[1], [0.0, 20.0], atol=1e-9)

    s1 = tr.at(0.1)
    assert s1.n == 3
    # angle=180 (south): vy=-speed
    assert np.allclose(s1.vel[2], [0.0, -15.0], atol=1e-9)

    # window filtering: skip t=0 as "warmup"
    tr_w = FCDTrace.from_file(p, t_min=0.05)
    assert len(tr_w) == 2 and tr_w.snapshots[0].time == 0.10

    print("summary:", tr.summary())
    print("ALL LOADER TESTS PASSED")


if __name__ == "__main__":
    main()
