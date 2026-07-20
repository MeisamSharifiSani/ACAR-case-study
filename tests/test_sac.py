"""Smoke verification of the SAC stack on a synthetic urban-like cloud."""

import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agents.sac import (SAC, SACPolicyHook, Replay, state_dim,   # noqa: E402
                        FULL_COLS, BLIND_COLS)
from env.simulator import PacketSim                              # noqa: E402
from mobility.trace_loader import Snapshot, FCDTrace              # noqa: E402


def cloud_trace(n=30, steps=25, seed=0):
    rng = np.random.default_rng(seed)
    pos0 = rng.uniform(0, 1200, (n, 2)); vel = rng.normal(0, 5, (n, 2))
    return FCDTrace([Snapshot(time=100.0 + k,
                              ids=[f"u{i}" for i in range(n)],
                              pos=pos0 + vel * k,
                              speed=np.linalg.norm(vel, axis=1), vel=vel)
                     for k in range(steps)])


def run_variant(blind: bool):
    cfg = yaml.safe_load(open(Path(__file__).resolve().parents[1]
                              / "configs" / "urban.yaml", encoding="utf-8"))
    cols = BLIND_COLS if blind else FULL_COLS
    agent = SAC(state_dim(cols), len(cols), seed=1)
    buf = Replay()
    tr = cloud_trace()
    rewards = []
    for ep in range(4):
        hook = SACPolicyHook(agent, blind=blind, train=True, buffer=buf,
                             warmup=200, seed=ep)
        m = PacketSim(cfg, seed=100 + ep).run(tr, hook)
        assert hook.pending == [] and hook.last is None   # clean hand-off
        rewards.append(np.mean(hook.ep_rewards))
    assert len(buf) > 300, len(buf)
    s, a, r, s2, d = buf.sample(64, np.random.default_rng(0))
    assert s.shape == (64, state_dim(cols)) and a.shape == (64, len(cols))
    assert np.isfinite(r).all() and set(np.unique(d)) <= {0.0, 1.0}
    # at least one gradient update happened and losses are finite
    losses = agent.update(buf.sample(256, np.random.default_rng(1)))
    assert all(np.isfinite(v) for v in losses.values())
    # deterministic eval action is in (0,1)^A
    w = agent.act(s[0], deterministic=True)
    assert w.shape == (len(cols),) and (w > 0).all() and (w < 1).all()
    tag = "SAC-B " if blind else "SAC-aw"
    print(f"  {tag}: state_dim={state_dim(cols)} act_dim={len(cols)} "
          f"buffer={len(buf)} mean_r per ep={['%.2f' % x for x in rewards]}")


if __name__ == "__main__":
    print("SAC stack verification:")
    run_variant(blind=False)
    run_variant(blind=True)
    print("ALL SAC TESTS PASSED")
