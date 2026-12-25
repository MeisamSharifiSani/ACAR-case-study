r"""
Ablation of the cognitive module (paper Section VIII-D, Table VIII).

Question: what does the LLM-generated configuration Phi contribute beyond
the SAC forwarding policy, and beyond the reward weights alone?

Variants (all use the same channel-aware SAC, state, and training protocol
as ACAR in scripts/campaign.py; only Phi differs):
  ACAR-I{1,2}  full LLM configuration          -> existing campaign results
  RWD-I{1,2}   LLM reward terms only            alpha, pi_cls from the LLM;
               gamma_min, h_max from DEFAULT_PHI  (reward-only configuration)
  DEF          no LLM                           DEFAULT_PHI for every field

Protocol (identical to the main campaign, Table VI):
  Training : 5 seeds (42..46), 40 episodes, window 30 s, on the training
             trace of each scenario (urban n60, highway n40).
  Eval     : 20 runs at the reference densities (urban n90, highway n80),
             same eval seeds and trace windows as data/campaign/results.csv,
             learning schemes cycling over the 5 training seeds.
  Output   : data/ablation/results_ablation.csv (+ checkpoints under
             data/ablation/train/). Resumable: completed work is skipped.

Usage (Windows, from the repository root; the two scenarios can run in
parallel in two terminals):
    python scripts\ablation.py --scenario urban
    python scripts\ablation.py --scenario highway
    python scripts\ablation.py --summary
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
torch.set_num_threads(4)
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from agents.llm_config import DEFAULT_PHI                           # noqa
from agents.sac import (SAC, SACPolicyHook, Replay, state_dim,      # noqa
                        FULL_COLS)
from env.simulator import PacketSim                                 # noqa
from mobility.trace_loader import FCDTrace                          # noqa

TRAIN_SEEDS = [42, 43, 44, 45, 46]
EVAL_RUNS = 20
EVAL_STEPS = 120
TRAIN_DENSITY = {"urban": 60, "highway": 40}
EVAL_DENSITY = {"urban": 90, "highway": 80}
MOBILITY_SEED = 42
VARIANTS = ["RWD-I1", "RWD-I2", "DEF"]
OUT = ROOT / "data" / "ablation"
CSV_FIELDS = ["scenario", "scheme", "density", "eval_seed", "train_seed",
              "pdr_total", "pdr_safety", "deadline_ratio_safety",
              "mean_delay_ms", "mean_hops", "drop_void", "drop_retx",
              "drop_hop", "energy_per_dlv_mj", "generated",
              "gamma_min_db", "h_max"]


def cfg_of(scenario):
    return yaml.safe_load(open(ROOT / "configs" / f"{scenario}.yaml",
                               encoding="utf-8"))


def trace_path(scenario, n):
    return ROOT / "data" / "traces" / \
        f"{scenario}_n{n}_seed{MOBILITY_SEED}" / "trace.fcd.xml"


def llm_phi(scenario, intent):
    rec = json.loads((ROOT / "configs" / "phi_cache" /
                      f"{scenario}_{intent}.json").read_text(encoding="utf-8"))
    return rec["phi"]


def phi_of(scenario, variant):
    """Configuration Phi of an ablation variant."""
    if variant == "DEF":
        return json.loads(json.dumps(DEFAULT_PHI))
    intent = variant.split("-")[1]
    full = llm_phi(scenario, intent)
    return {"alpha": list(full["alpha"]),            # from the LLM
            "pi_cls": dict(full["pi_cls"]),          # from the LLM
            "gamma_min_db": DEFAULT_PHI["gamma_min_db"],   # default
            "h_max": DEFAULT_PHI["h_max"]}                  # default


def ckpt(scenario, variant, seed):
    return OUT / "train" / f"{scenario}_{variant}_seed{seed}" / "model.pt"


# ----------------------------------------------------------------- train --- #
def train_one(scenario, variant, seed, episodes, window):
    """Same loop as scripts/train_acar.py, with an explicit Phi."""
    cfg = cfg_of(scenario)
    phi = phi_of(scenario, variant)
    tr = FCDTrace.from_file(str(trace_path(scenario, TRAIN_DENSITY[scenario])),
                            t_min=cfg["mobility"]["warmup_s"])
    agent = SAC(state_dim(FULL_COLS), len(FULL_COLS), seed=seed)
    buf = Replay()
    rng = np.random.default_rng(seed)
    hist, t0 = [], time.time()
    n_total = len(tr.snapshots)
    for ep in range(episodes):
        start = int(rng.integers(0, max(n_total - window * 10, 1)))
        sub = [s for s in tr.snapshots[start:start + window * 10]
               if abs(s.time - round(s.time)) < 1e-6]
        if len(sub) < 5:
            continue
        sim = PacketSim(cfg, seed=seed * 1000 + ep)
        sim.apply_phi(phi)
        hook = SACPolicyHook(agent, blind=False, train=True,
                             alpha=phi["alpha"], pi_cls=phi["pi_cls"],
                             buffer=buf, update_every=4, seed=seed + ep)
        m = sim.run(type(tr)(sub), hook, sample_every_s=1.0)
        hist.append({"episode": ep, "pdr": m["pdr_total"],
                     "deadline_safety": m["deadline_ratio_safety"]})
        if ep % 10 == 0 or ep == episodes - 1:
            print(f"  [{scenario}/{variant}/s{seed}] ep {ep:2d} "
                  f"pdr {m['pdr_total']:.3f} ({time.time()-t0:.0f}s)",
                  flush=True)
    out = ckpt(scenario, variant, seed)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out.parent / "curve.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(hist[0]))
        w.writeheader(); w.writerows(hist)
    torch.save({"actor": agent.actor.state_dict(), "phi": phi,
                "variant": variant, "scenario": scenario, "seed": seed}, out)


def stage_train(scenario, episodes, window):
    for variant in VARIANTS:
        for seed in TRAIN_SEEDS:
            if ckpt(scenario, variant, seed).exists():
                print(f"[train] {scenario}/{variant}/s{seed}: done, skip")
                continue
            print(f"[train] {scenario}/{variant}/s{seed} ...", flush=True)
            train_one(scenario, variant, seed, episodes, window)


# ------------------------------------------------------------------ eval --- #
def done_keys(path):
    if not path.exists():
        return set()
    with open(path, newline="", encoding="utf-8") as f:
        return {(r["scenario"], r["scheme"], int(r["eval_seed"]))
                for r in csv.DictReader(f)}


def stage_eval(scenario):
    """Same eval seeds and trace windows as campaign.stage_eval."""
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "results_ablation.csv"
    done = done_keys(path)
    new = not path.exists()
    f = open(path, "a", newline="", encoding="utf-8")
    w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
    if new:
        w.writeheader()
    cfg = cfg_of(scenario)
    density = EVAL_DENSITY[scenario]
    full = FCDTrace.from_file(trace_path(scenario, density),
                              t_min=cfg["mobility"]["warmup_s"])
    n_total = len(full.snapshots)
    for variant in VARIANTS:
        for k in range(EVAL_RUNS):
            if (scenario, variant, k) in done:
                continue
            t0 = time.time()
            seed = TRAIN_SEEDS[k % len(TRAIN_SEEDS)]
            st = torch.load(ckpt(scenario, variant, seed), map_location="cpu")
            phi = st["phi"]
            agent = SAC(state_dim(FULL_COLS), len(FULL_COLS), seed=seed)
            agent.actor.load_state_dict(st["actor"])
            hook = SACPolicyHook(agent, blind=False, train=False,
                                 alpha=phi["alpha"], pi_cls=phi["pi_cls"],
                                 seed=seed)
            rng = np.random.default_rng(10_000 + k)
            start = int(rng.integers(0, max(n_total - EVAL_STEPS * 10, 1)))
            sub = [s for s in full.snapshots[start:start + EVAL_STEPS * 10]
                   if abs(s.time - round(s.time)) < 1e-6]
            sim = PacketSim(cfg, seed=20_000 + k)
            sim.apply_phi(phi)
            m = sim.run(FCDTrace(sub), hook, sample_every_s=1.0)
            w.writerow({
                "scenario": scenario, "scheme": variant, "density": density,
                "eval_seed": k, "train_seed": seed,
                "pdr_total": m["pdr_total"], "pdr_safety": m["pdr_safety"],
                "deadline_ratio_safety": m["deadline_ratio_safety"],
                "mean_delay_ms": m["mean_delay_ms"],
                "mean_hops": m["mean_hops"],
                "drop_void": m["drops"]["void"],
                "drop_retx": m["drops"]["retx"],
                "drop_hop": m["drops"]["hop_budget"],
                "energy_per_dlv_mj": m["energy_per_delivered_mj"],
                "generated": sum(m["generated"].values()),
                "gamma_min_db": phi["gamma_min_db"], "h_max": phi["h_max"]})
            f.flush()
            print(f"[eval] {scenario}/{variant}/run{k:02d} "
                  f"pdr={m['pdr_total']:.3f} ({time.time()-t0:.0f}s)",
                  flush=True)
    f.close()


# --------------------------------------------------------------- summary --- #
def summary():
    """Mean and 95% CI per scheme; full ACAR rows come from the campaign."""
    rows = []
    for p in [ROOT / "data" / "campaign" / "results.csv",
              OUT / "results_ablation.csv"]:
        if p.exists():
            with open(p, newline="", encoding="utf-8") as f:
                rows += list(csv.DictReader(f))
    keep = {"ACAR-I1", "ACAR-I2", "SAC-B"} | set(VARIANTS)
    metrics = ["pdr_safety", "deadline_ratio_safety", "mean_delay_ms",
               "energy_per_dlv_mj", "drop_hop"]
    print(f"{'scenario':8s} {'scheme':8s} " +
          " ".join(f"{m:>22s}" for m in metrics))
    for scenario in ["urban", "highway"]:
        d = EVAL_DENSITY[scenario]
        for scheme in ["ACAR-I1", "RWD-I1", "ACAR-I2", "RWD-I2", "DEF",
                       "SAC-B"]:
            sel = [r for r in rows if r["scenario"] == scenario and
                   r["scheme"] == scheme and int(r["density"]) == d]
            if not sel or scheme not in keep:
                continue
            cells = []
            for m in metrics:
                x = np.array([float(r[m]) for r in sel])
                ci = 1.96 * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0
                cells.append(f"{x.mean():10.3f} +/- {ci:8.3f}")
            print(f"{scenario:8s} {scheme:8s} " + " ".join(cells)
                  + f"  (n={len(sel)})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", choices=["urban", "highway"])
    ap.add_argument("--stage", choices=["train", "eval", "all"],
                    default="all")
    ap.add_argument("--episodes", type=int, default=40)
    ap.add_argument("--window", type=int, default=30)
    ap.add_argument("--summary", action="store_true")
    args = ap.parse_args()
    if args.summary:
        summary(); return
    if not args.scenario:
        ap.error("--scenario is required unless --summary is given")
    for v in VARIANTS:
        print(f"Phi[{args.scenario}/{v}] = {phi_of(args.scenario, v)}")
    t0 = time.time()
    if args.stage in ("train", "all"):
        stage_train(args.scenario, args.episodes, args.window)
    if args.stage in ("eval", "all"):
        stage_eval(args.scenario)
    print(f"\nABLATION '{args.scenario}' FINISHED "
          f"({(time.time()-t0)/3600:.2f} h)")


if __name__ == "__main__":
    main()
