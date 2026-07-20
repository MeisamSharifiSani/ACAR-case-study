r"""
Phase-3 training: full ACAR = channel-aware SAC under an LLM-emitted Phi.

Usage (after gen_phi has cached the configurations):
  python scripts\train_acar.py --scenario urban --intent I1 --trace data\traces\urban_n60_seed42\trace.fcd.xml --episodes 40 --window 30
  python scripts\train_acar.py --scenario urban --intent I2 --trace data\traces\urban_n60_seed42\trace.fcd.xml --episodes 40 --window 30

Outputs: data/train/<scenario>_acar_<intent>_seed<S>/curve.csv|png|model.pt
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
torch.set_num_threads(4)
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agents.llm_config import get_phi                              # noqa: E402
from agents.sac import SAC, SACPolicyHook, Replay, state_dim, FULL_COLS  # noqa: E402
from env.simulator import PacketSim                                # noqa: E402
from mobility.trace_loader import FCDTrace                         # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", choices=["urban", "highway"], required=True)
    ap.add_argument("--intent", choices=["I1", "I2"], required=True)
    ap.add_argument("--trace", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--episodes", type=int, default=40)
    ap.add_argument("--window", type=int, default=30)
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    cfg = yaml.safe_load(open(root / "configs" / f"{args.scenario}.yaml",
                              encoding="utf-8"))
    phi = get_phi(cfg, args.scenario, args.intent, root)   # cached only
    print(f"Phi({args.intent}) = {phi}")
    tr = FCDTrace.from_file(args.trace, t_min=cfg["mobility"]["warmup_s"])

    agent = SAC(state_dim(FULL_COLS), len(FULL_COLS), seed=args.seed)
    buf = Replay()
    rng = np.random.default_rng(args.seed)
    outdir = root / "data" / "train" / \
        f"{args.scenario}_acar_{args.intent}_seed{args.seed}"
    outdir.mkdir(parents=True, exist_ok=True)

    hist = []
    t0 = time.time()
    n_total = len(tr.snapshots)
    for ep in range(args.episodes):
        start = int(rng.integers(0, max(n_total - args.window * 10, 1)))
        sub = [s for s in tr.snapshots[start:start + args.window * 10]
               if abs(s.time - round(s.time)) < 1e-6]
        if len(sub) < 5:
            continue
        sim = PacketSim(cfg, seed=args.seed * 1000 + ep)
        sim.apply_phi(phi)
        hook = SACPolicyHook(agent, blind=False, train=True,
                             alpha=phi["alpha"], pi_cls=phi["pi_cls"],
                             buffer=buf, update_every=4,
                             seed=args.seed + ep)
        m = sim.run(type(tr)(sub), hook, sample_every_s=1.0)
        mean_r = float(np.mean(hook.ep_rewards)) if hook.ep_rewards else 0.0
        hist.append({"episode": ep, "mean_reward": mean_r,
                     "pdr": m["pdr_total"],
                     "deadline_safety": m["deadline_ratio_safety"],
                     "energy_per_dlv_mj": m["energy_per_delivered_mj"]})
        if ep % 5 == 0 or ep < 3 or ep == args.episodes - 1:
            print(f"ep {ep:3d} | r {mean_r:7.3f} | pdr {m['pdr_total']:.3f}"
                  f" | ddl {m['deadline_ratio_safety']:.3f}"
                  f" | e/dlv {m['energy_per_delivered_mj']:.2f} mJ"
                  f" | {time.time()-t0:5.0f}s", flush=True)

    with open(outdir / "curve.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(hist[0]))
        w.writeheader(); w.writerows(hist)
    ep_ = [h["episode"] for h in hist]; rw = [h["mean_reward"] for h in hist]
    k = max(len(rw) // 12, 1)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(ep_, rw, alpha=0.35)
    ax.plot(ep_[k - 1:], np.convolve(rw, np.ones(k) / k, "valid"), lw=2)
    ax.set_xlabel("episode"); ax.set_ylabel("mean reward per packet")
    ax.set_title(f"ACAR {args.scenario} {args.intent}")
    fig.tight_layout(); fig.savefig(outdir / "curve.png", dpi=140)
    torch.save({"actor": agent.actor.state_dict(), "phi": phi,
                "intent": args.intent, "scenario": args.scenario,
                "seed": args.seed}, outdir / "model.pt")
    print(f"\nsaved -> {outdir}  (total {time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
