"""
Phase-2 evaluation: frozen SAC policies alongside GEO / CA-H.

Usage (from repo root), after training both variants:
  python scripts\\run_eval.py --scenario urban --trace data\\traces\\urban_n60_seed42\\trace.fcd.xml --steps 150

Loads data/train/<scenario>_{aware,blind}_seed<S>/model.pt when present and
prints the four-scheme comparison table (evaluation mode: deterministic
actions, no updates).
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agents.baselines import BASELINES                            # noqa: E402
from agents.sac import (SAC, SACPolicyHook, state_dim,            # noqa: E402
                        FULL_COLS, BLIND_COLS)
from env.simulator import PacketSim                               # noqa: E402
from mobility.trace_loader import FCDTrace                        # noqa: E402


def load_policy(root, scenario, variant, seed):
    """variant in {aware, blind, acar_I1, acar_I2}; returns (hook, phi)."""
    ck = root / "data" / "train" / f"{scenario}_{variant}_seed{seed}" \
        / "model.pt"
    if not ck.exists():
        return None, None
    blind = variant == "blind"
    cols = BLIND_COLS if blind else FULL_COLS
    agent = SAC(state_dim(cols), len(cols), seed=seed)
    st = torch.load(ck, map_location="cpu")
    try:
        agent.actor.load_state_dict(st["actor"])
    except RuntimeError as e:
        print(f"[note] checkpoint {ck.parent.name} is from an older "
              f"state layout — skipped ({str(e).splitlines()[0][:60]}...)")
        return None, None
    phi = st.get("phi")
    hook = SACPolicyHook(agent, blind=blind, train=False,
                         alpha=phi["alpha"] if phi else None or
                         __import__("agents.sac", fromlist=["x"]).ALPHA_PHASE2,
                         pi_cls=phi["pi_cls"] if phi else None,
                         seed=seed)
    return hook, phi


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", choices=["urban", "highway"], required=True)
    ap.add_argument("--trace", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--steps", type=int, default=150)
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    cfg = yaml.safe_load(open(root / "configs" / f"{args.scenario}.yaml",
                              encoding="utf-8"))
    tr = FCDTrace.from_file(args.trace, t_min=cfg["mobility"]["warmup_s"])

    schemes = {n: (w, None) for n, w in BASELINES.items()}
    for variant, label in [("blind", "SAC-B"), ("aware", "SAC-aw"),
                           ("acar_I1", "ACAR-I1"), ("acar_I2", "ACAR-I2")]:
        pol, phi = load_policy(root, args.scenario, variant, args.seed)
        if pol is not None:
            schemes[label] = (pol, phi)
        else:
            print(f"[note] no checkpoint for {label} "
                  f"({args.scenario}, seed {args.seed}) — skipped")

    results = {}
    for name, (w, phi) in schemes.items():
        t0 = time.time()
        print(f"[{args.scenario}] evaluating {name} ...", flush=True)
        sim = PacketSim(cfg, seed=args.seed)
        if phi is not None:
            sim.apply_phi(phi)
        m = sim.run(tr, w, sample_every_s=1.0, max_steps=args.steps)
        m["runtime_s"] = round(time.time() - t0, 1)
        results[name] = m

    print("\n" + "=" * (28 + 14 * len(results)))
    print(f"PHASE-2 EVAL  ({args.scenario}, seed={args.seed}, "
          f"{args.steps} sampled s)")
    hdr = f"{'metric':28s}" + "".join(f"{n:>14s}" for n in results)
    print(hdr); print("-" * len(hdr))

    def row(label, fmt, getter):
        print(f"{label:28s}" + "".join(
            f"{fmt.format(getter(m)):>14s}" for m in results.values()))

    row("PDR total", "{:.3f}", lambda m: m["pdr_total"])
    row("PDR safety", "{:.3f}", lambda m: m["pdr_safety"])
    row("PDR nonsafety", "{:.3f}",
        lambda m: m["delivered"]["nonsafety"]
        / max(m["generated"]["nonsafety"], 1))
    row("safety in-deadline", "{:.3f}", lambda m: m["deadline_ratio_safety"])
    row("mean delay [ms]", "{:.2f}", lambda m: m["mean_delay_ms"])
    row("mean hops", "{:.2f}", lambda m: m["mean_hops"])
    row("drops void/retx/hop", "{}", lambda m: "{}/{}/{}".format(
        m["drops"]["void"], m["drops"]["retx"], m["drops"]["hop_budget"]))
    row("energy/delivered [mJ]", "{:.2f}",
        lambda m: m["energy_per_delivered_mj"])
    row("runtime [s]", "{:.1f}", lambda m: m["runtime_s"])
    print("=" * (28 + 14 * len(results)))

    outdir = root / "data" / "sanity"; outdir.mkdir(parents=True,
                                                    exist_ok=True)
    out = outdir / f"{args.scenario}_phase2_eval.yaml"
    with open(out, "w", encoding="utf-8") as f:
        yaml.safe_dump({k: {kk: vv for kk, vv in v.items()}
                        for k, v in results.items()}, f, sort_keys=False)
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
