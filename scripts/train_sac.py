"""
Phase-2 training: channel-aware SAC or channel-blind SAC-B (Algorithm 1).

Usage (from repo root):
  python scripts\\train_sac.py --scenario urban --variant aware --trace data\\traces\\urban_n60_seed42\\trace.fcd.xml --episodes 60
  python scripts\\train_sac.py --scenario urban --variant blind --trace data\\traces\\urban_n60_seed42\\trace.fcd.xml --episodes 60

One "episode" = one pass over `--window` sampled seconds of the trace
starting at a random offset (fresh packets, fresh fading; mobility from the
real SUMO trace). Outputs:
  data/train/<scenario>_<variant>_seed<S>/curve.csv + curve.png + model.pt
"""

import argparse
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
from agents.sac import (SAC, SACPolicyHook, Replay, state_dim,   # noqa: E402
                        FULL_COLS, BLIND_COLS)
from env.simulator import PacketSim                              # noqa: E402
from mobility.trace_loader import FCDTrace                       # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", choices=["urban", "highway"], required=True)
    ap.add_argument("--variant", choices=["aware", "blind"], required=True)
    ap.add_argument("--trace", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--episodes", type=int, default=60)
    ap.add_argument("--window", type=int, default=40,
                    help="sampled seconds per episode")
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    cfg = yaml.safe_load(open(root / "configs" / f"{args.scenario}.yaml",
                              encoding="utf-8"))
    tr = FCDTrace.from_file(args.trace, t_min=cfg["mobility"]["warmup_s"])

    blind = args.variant == "blind"
    cols = BLIND_COLS if blind else FULL_COLS
    agent = SAC(state_dim(cols), len(cols), seed=args.seed)
    buf = Replay()
    rng = np.random.default_rng(args.seed)

    outdir = root / "data" / "train" / \
        f"{args.scenario}_{args.variant}_seed{args.seed}"
    outdir.mkdir(parents=True, exist_ok=True)

    hist = []
    t0 = time.time()
    n_snap_total = len(tr.snapshots)
    for ep in range(args.episodes):
        # random contiguous window of the real trace
        start = int(rng.integers(0, max(n_snap_total - args.window * 10, 1)))
        sub = tr.snapshots[start:start + args.window * 10]
        sub = [s for s in sub if abs(s.time - round(s.time)) < 1e-6]
        if len(sub) < 5:
            continue
        window_tr = type(tr)(sub)

        hook = SACPolicyHook(agent, blind=blind, train=True, buffer=buf,
                             update_every=4, seed=args.seed + ep)
        m = PacketSim(cfg, seed=args.seed * 1000 + ep).run(
            window_tr, hook, sample_every_s=1.0)
        mean_r = float(np.mean(hook.ep_rewards)) if hook.ep_rewards else 0.0
        hist.append({"episode": ep, "mean_reward": mean_r,
                     "pdr": m["pdr_total"],
                     "buffer": len(buf),
                     "updates": len(hook.losses)})
        if ep % 5 == 0 or ep < 3 or ep == args.episodes - 1:
            print(f"ep {ep:3d} | reward/pkt {mean_r:7.3f} | "
                  f"pdr {m['pdr_total']:.3f} | buffer {len(buf):6d} | "
                  f"{time.time()-t0:6.0f}s", flush=True)

    # save curve + checkpoint
    import csv
    with open(outdir / "curve.csv", "w", newline="") as f:
        wcsv = csv.DictWriter(f, fieldnames=list(hist[0]))
        wcsv.writeheader(); wcsv.writerows(hist)
    ep_ = [h["episode"] for h in hist]
    rw = [h["mean_reward"] for h in hist]
    pd_ = [h["pdr"] for h in hist]
    k = max(len(rw) // 12, 1)
    smooth = np.convolve(rw, np.ones(k) / k, mode="valid")
    fig, ax1 = plt.subplots(figsize=(7, 4))
    ax1.plot(ep_, rw, alpha=0.35, label="reward/packet")
    ax1.plot(ep_[k - 1:], smooth, "b-", lw=2, label="reward (smoothed)")
    ax1.set_xlabel("episode"); ax1.set_ylabel("mean reward per packet")
    ax2 = ax1.twinx(); ax2.plot(ep_, pd_, "g.", alpha=0.4)
    ax2.set_ylabel("episode PDR", color="g")
    ax1.legend(); fig.tight_layout()
    fig.savefig(outdir / "curve.png", dpi=140)
    torch.save({"actor": agent.actor.state_dict(),
                "variant": args.variant, "scenario": args.scenario,
                "seed": args.seed}, outdir / "model.pt")
    print(f"\nsaved -> {outdir}\\curve.png , model.pt   "
          f"(total {time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
