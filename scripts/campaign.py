r"""
Phase-4 final campaign runner (resumable; designed for overnight runs).

Protocol (= paper Table VI):
  Training : {SAC-B, ACAR-I1, ACAR-I2} x {urban, highway} x 5 training
             seeds (42..46), on the mid-density trace of each scenario.
  Eval     : {GEO, CA-H, SAC-B, ACAR-I1, ACAR-I2} x all densities x 20
             evaluation runs; learning schemes cycle over the 5 training
             seeds (4 eval runs each). Eval randomness covers fading,
             LoS, traffic, interference, and the sampled trace window.
  Output   : data/campaign/results.csv (one row per completed run) +
             training curves/checkpoints under data/train/.

Usage:
    python scripts\campaign.py --stage traces
    python scripts\campaign.py --stage train
    python scripts\campaign.py --stage eval
    python scripts\campaign.py --stage all
Already-completed work is skipped, so the command can be re-run safely.
"""
import argparse
import csv
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from agents.baselines import BASELINES                              # noqa
from agents.llm_config import get_phi                               # noqa
from agents.sac import (SAC, SACPolicyHook, state_dim,              # noqa
                        FULL_COLS, BLIND_COLS)
from env.simulator import PacketSim                                 # noqa
from mobility.trace_loader import FCDTrace                          # noqa

TRAIN_SEEDS = [42, 43, 44, 45, 46]
EVAL_RUNS = 20
EVAL_STEPS = 120                       # sampled seconds per eval run
TRAIN_DENSITY = {"urban": 60, "highway": 40}
MOBILITY_SEED = 42                     # SUMO trace seed (documented)
LEARN_SCHEMES = ["SAC-B", "ACAR-I1", "ACAR-I2"]
ALL_SCHEMES = ["GEO", "CA-H"] + LEARN_SCHEMES

CSV_FIELDS = ["scenario", "scheme", "density", "eval_seed", "train_seed",
              "pdr_total", "pdr_safety", "pdr_nonsafety",
              "deadline_ratio_safety", "mean_delay_ms", "mean_hops",
              "drop_void", "drop_retx", "drop_hop",
              "e_data_j", "e_retx_j", "e_ctrl_j", "energy_per_dlv_mj",
              "generated"]


def cfg_of(scenario):
    return yaml.safe_load(open(ROOT / "configs" / f"{scenario}.yaml",
                               encoding="utf-8"))


def trace_path(scenario, n):
    return ROOT / "data" / "traces" / \
        f"{scenario}_n{n}_seed{MOBILITY_SEED}" / "trace.fcd.xml"


# ---------------------------------------------------------------- traces --- #
def stage_traces():
    for scenario in ["urban", "highway"]:
        for n in cfg_of(scenario)["mobility"]["vehicle_counts"]:
            if trace_path(scenario, n).exists():
                print(f"[traces] {scenario} n={n}: exists, skip")
                continue
            print(f"[traces] generating {scenario} n={n} ...", flush=True)
            subprocess.run([sys.executable,
                            str(ROOT / "mobility" / "generate_scenarios.py"),
                            "--scenario", scenario, "--n", str(n),
                            "--seed", str(MOBILITY_SEED)], check=True)


# ----------------------------------------------------------------- train --- #
def train_dir(scenario, scheme, seed):
    tag = {"SAC-B": f"{scenario}_blind_seed{seed}",
           "ACAR-I1": f"{scenario}_acar_I1_seed{seed}",
           "ACAR-I2": f"{scenario}_acar_I2_seed{seed}"}[scheme]
    return ROOT / "data" / "train" / tag


def _ckpt_compatible(scenario, scheme, seed) -> bool:
    """A checkpoint counts as done only if it matches the CURRENT state
    layout; stale layouts (e.g., pre-class-flag) trigger retraining."""
    ck = train_dir(scenario, scheme, seed) / "model.pt"
    if not ck.exists():
        return False
    cols = BLIND_COLS if scheme == "SAC-B" else FULL_COLS
    try:
        st = torch.load(ck, map_location="cpu")
        w0 = st["actor"]["body.net.0.weight"]
        return w0.shape[1] == state_dim(cols)
    except Exception:
        return False


def stage_train(episodes, window):
    for scenario in ["urban", "highway"]:
        tr = str(trace_path(scenario, TRAIN_DENSITY[scenario]))
        for scheme in LEARN_SCHEMES:
            for seed in TRAIN_SEEDS:
                ck = train_dir(scenario, scheme, seed) / "model.pt"
                if _ckpt_compatible(scenario, scheme, seed):
                    print(f"[train] {scenario}/{scheme}/s{seed}: done, skip")
                    continue
                if ck.exists():
                    print(f"[train] {scenario}/{scheme}/s{seed}: stale "
                          f"layout -> retraining")
                print(f"[train] {scenario}/{scheme}/seed{seed} ...",
                      flush=True)
                if scheme == "SAC-B":
                    cmd = [sys.executable,
                           str(ROOT / "scripts" / "train_sac.py"),
                           "--scenario", scenario, "--variant", "blind",
                           "--trace", tr, "--seed", str(seed),
                           "--episodes", str(episodes),
                           "--window", str(window)]
                else:
                    cmd = [sys.executable,
                           str(ROOT / "scripts" / "train_acar.py"),
                           "--scenario", scenario,
                           "--intent", scheme.split("-")[1],
                           "--trace", tr, "--seed", str(seed),
                           "--episodes", str(episodes),
                           "--window", str(window)]
                subprocess.run(cmd, check=True)


# ------------------------------------------------------------------ eval --- #
def load_scheme(scenario, scheme, train_seed):
    """Returns (policy_or_weights, phi_or_None)."""
    if scheme in BASELINES:
        return BASELINES[scheme], None
    blind = scheme == "SAC-B"
    cols = BLIND_COLS if blind else FULL_COLS
    ck = train_dir(scenario, scheme, train_seed) / "model.pt"
    st = torch.load(ck, map_location="cpu")
    agent = SAC(state_dim(cols), len(cols), seed=train_seed)
    agent.actor.load_state_dict(st["actor"])
    phi = st.get("phi")
    hook = SACPolicyHook(agent, blind=blind, train=False,
                         alpha=phi["alpha"] if phi else None,
                         pi_cls=phi["pi_cls"] if phi else None,
                         seed=train_seed)
    if phi is None:
        from agents.sac import ALPHA_PHASE2
        hook.alpha = np.asarray(ALPHA_PHASE2, float)
    return hook, phi


def done_keys(csv_path):
    if not csv_path.exists():
        return set()
    with open(csv_path, newline="", encoding="utf-8") as f:
        return {(r["scenario"], r["scheme"], int(r["density"]),
                 int(r["eval_seed"])) for r in csv.DictReader(f)}


def stage_eval():
    out = ROOT / "data" / "campaign"
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / "results.csv"
    done = done_keys(csv_path)
    new_file = not csv_path.exists()
    f = open(csv_path, "a", newline="", encoding="utf-8")
    wcsv = csv.DictWriter(f, fieldnames=CSV_FIELDS)
    if new_file:
        wcsv.writeheader()

    for scenario in ["urban", "highway"]:
        cfg = cfg_of(scenario)
        for density in cfg["mobility"]["vehicle_counts"]:
            full = FCDTrace.from_file(trace_path(scenario, density),
                                      t_min=cfg["mobility"]["warmup_s"])
            n_total = len(full.snapshots)
            for scheme in ALL_SCHEMES:
                for k in range(EVAL_RUNS):
                    key = (scenario, scheme, density, k)
                    if key in done:
                        continue
                    t0 = time.time()
                    train_seed = TRAIN_SEEDS[k % len(TRAIN_SEEDS)] \
                        if scheme in LEARN_SCHEMES else -1
                    pol, phi = load_scheme(scenario, scheme, train_seed)
                    rng = np.random.default_rng(10_000 + k)
                    start = int(rng.integers(
                        0, max(n_total - EVAL_STEPS * 10, 1)))
                    sub = [s for s in
                           full.snapshots[start:start + EVAL_STEPS * 10]
                           if abs(s.time - round(s.time)) < 1e-6]
                    sim = PacketSim(cfg, seed=20_000 + k)
                    if phi is not None:
                        sim.apply_phi(phi)
                    m = sim.run(FCDTrace(sub), pol, sample_every_s=1.0)
                    row = {
                        "scenario": scenario, "scheme": scheme,
                        "density": density, "eval_seed": k,
                        "train_seed": train_seed,
                        "pdr_total": m["pdr_total"],
                        "pdr_safety": m["pdr_safety"],
                        "pdr_nonsafety": m["delivered"]["nonsafety"]
                        / max(m["generated"]["nonsafety"], 1),
                        "deadline_ratio_safety": m["deadline_ratio_safety"],
                        "mean_delay_ms": m["mean_delay_ms"],
                        "mean_hops": m["mean_hops"],
                        "drop_void": m["drops"]["void"],
                        "drop_retx": m["drops"]["retx"],
                        "drop_hop": m["drops"]["hop_budget"],
                        "e_data_j": m["energy_j"]["data"],
                        "e_retx_j": m["energy_j"]["retx"],
                        "e_ctrl_j": m["energy_j"]["control"],
                        "energy_per_dlv_mj": m["energy_per_delivered_mj"],
                        "generated": sum(m["generated"].values()),
                    }
                    wcsv.writerow(row); f.flush()
                    print(f"[eval] {scenario}/{scheme}/n{density}/"
                          f"run{k:02d}  pdr={m['pdr_total']:.3f}  "
                          f"({time.time()-t0:.0f}s)", flush=True)
    f.close()
    print(f"\n[eval] complete -> {csv_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["traces", "train", "eval", "all"],
                    default="all")
    ap.add_argument("--episodes", type=int, default=40)
    ap.add_argument("--window", type=int, default=30)
    args = ap.parse_args()
    t0 = time.time()
    if args.stage in ("traces", "all"):
        stage_traces()
    if args.stage in ("train", "all"):
        stage_train(args.episodes, args.window)
    if args.stage in ("eval", "all"):
        stage_eval()
    print(f"\nCAMPAIGN STAGE '{args.stage}' FINISHED "
          f"({(time.time()-t0)/3600:.2f} h)")


if __name__ == "__main__":
    main()
