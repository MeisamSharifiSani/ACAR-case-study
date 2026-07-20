"""Verification of the cognitive-module plumbing WITHOUT a live LLM.

Uses stub responses (clearly labeled placeholders) to test:
  * validator: valid JSON, clipping, malformed -> None, default path
  * cache round-trip via get_phi with a stub client
  * Phi wiring: apply_phi changes admission/hop budget in the simulator
NOTE: nothing produced here is 'LLM-generated'; real Phi comes from the
user's local Ollama run (scripts/gen_phi.py).
"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agents.llm_config import (validate_phi, get_phi, DEFAULT_PHI,  # noqa
                               serialize_context)
from env.simulator import PacketSim                                 # noqa
from agents.sac import SACPolicyHook, SAC, state_dim, FULL_COLS     # noqa


def test_validator():
    ok, iss = validate_phi(
        '{"alpha":[0.5,0.2,0.2,0.1],"gamma_min_db":5,"h_max":8,'
        '"pi_cls":{"safety":0.8,"nonsafety":0.2}}')
    assert ok and abs(sum(ok["alpha"]) - 1) < 1e-9 and ok["h_max"] == 8
    ok2, iss2 = validate_phi(
        'text before {"alpha":[2,-1,0.5,0.5],"gamma_min_db":99,'
        '"h_max":1,"pi_cls":{"safety":1,"nonsafety":0}} after')
    assert ok2["gamma_min_db"] == 12.0 and ok2["h_max"] == 4
    assert max(ok2["alpha"]) <= 1.0 and min(ok2["alpha"]) >= 0.0
    bad, ib = validate_phi("no json here")
    assert bad is None
    bad2, _ = validate_phi('{"alpha": "oops"}')
    assert bad2 is None
    print("  validator               OK")


class StubClient:
    model = "stub-placeholder"
    def __init__(self, replies): self.replies = list(replies)
    def chat(self, s, u): return self.replies.pop(0)


def test_cache_and_reprompt():
    root = Path(tempfile.mkdtemp())
    cfg = yaml.safe_load(open(Path(__file__).resolve().parents[1]
                              / "configs" / "urban.yaml", encoding="utf-8"))
    good = ('{"alpha":[0.6,0.15,0.1,0.15],"gamma_min_db":6,"h_max":7,'
            '"pi_cls":{"safety":0.9,"nonsafety":0.1}}')
    phi = get_phi(cfg, "urban", "I1", root, client=StubClient([good]))
    assert phi["h_max"] == 7
    # cache hit: no client needed
    phi2 = get_phi(cfg, "urban", "I1", root, client=None)
    assert phi2 == phi
    # invalid then valid -> re-prompt path
    phi3 = get_phi(cfg, "urban", "I2", root,
                   client=StubClient(["garbage", good]))
    assert phi3["h_max"] == 7
    # invalid twice -> conservative default
    phi4 = get_phi(cfg, "highway", "I1", root,
                   client=StubClient(["x", "y"]))
    assert phi4 == DEFAULT_PHI
    print("  cache/re-prompt/default OK")


def test_phi_wiring():
    cfg = yaml.safe_load(open(Path(__file__).resolve().parents[1]
                              / "configs" / "urban.yaml", encoding="utf-8"))
    sim = PacketSim(cfg, seed=1)
    assert sim.gamma_min_db == -np.inf
    sim.apply_phi({"alpha": [0.5, 0.2, 0.2, 0.1], "gamma_min_db": 6.0,
                   "h_max": 5, "pi_cls": {"safety": 0.8, "nonsafety": 0.2}})
    assert sim.gamma_min_db == 6.0 and sim.h_max == 5
    ctx = serialize_context(cfg, "urban", kpi={"pdr_safety": 0.71})
    assert "latest_kpi_report" in ctx and "feasible_ranges" in ctx
    print("  phi wiring / context    OK")


if __name__ == "__main__":
    print("cognitive-module verification (stub, no live LLM):")
    test_validator()
    test_cache_and_reprompt()
    test_phi_wiring()
    print("ALL LLM-PLUMBING TESTS PASSED")
