"""
Phase-1 sanity checks #2/#3: baseline behavior on real traces.

Usage (from repo root):
  python scripts\\run_baselines.py --scenario urban   --trace data\\traces\\urban_n60_seed42\\trace.fcd.xml
  python scripts\\run_baselines.py --scenario highway --trace data\\traces\\highway_n40_seed42\\trace.fcd.xml

Runs GEO and CA-H with the shared forwarding architecture and prints a
comparison table; results are also saved to data/sanity/<scenario>_baselines.yaml
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agents.baselines import BASELINES               # noqa: E402
from env.simulator import PacketSim                  # noqa: E402
from mobility.trace_loader import FCDTrace           # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", choices=["urban", "highway"], required=True)
    ap.add_argument("--trace", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--steps", type=int, default=200,
                    help="sampled seconds of the trace to simulate")
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    cfg = yaml.safe_load(open(root / "configs" / f"{args.scenario}.yaml",
                              encoding="utf-8"))
    tr = FCDTrace.from_file(args.trace, t_min=cfg["mobility"]["warmup_s"])

    results = {}
    for name, w in BASELINES.items():
        t0 = time.time()
        print(f"[{args.scenario}] running {name} "
              f"({args.steps} sampled s) ...", flush=True)
        m = PacketSim(cfg, seed=args.seed).run(tr, w, sample_every_s=1.0,
                                               max_steps=args.steps)
        m["runtime_s"] = round(time.time() - t0, 1)
        results[name] = m

    print("\n" + "=" * 66)
    print(f"BASELINE SANITY  ({args.scenario}, seed={args.seed}, "
          f"{args.steps} sampled s)")
    hdr = f"{'metric':28s}" + "".join(f"{n:>14s}" for n in results)
    print(hdr); print("-" * len(hdr))

    def row(label, fmt, getter):
        print(f"{label:28s}" + "".join(
            f"{fmt.format(getter(m)):>14s}" for m in results.values()))

    row("generated (total)", "{:d}",
        lambda m: sum(m["generated"].values()))
    row("PDR total", "{:.3f}", lambda m: m["pdr_total"])
    row("PDR safety", "{:.3f}", lambda m: m["pdr_safety"])
    row("safety in-deadline", "{:.3f}",
        lambda m: m["deadline_ratio_safety"])
    row("mean delay [ms]", "{:.2f}", lambda m: m["mean_delay_ms"])
    row("p95 delay [ms]", "{:.2f}", lambda m: m["p95_delay_ms"])
    row("mean hops", "{:.2f}", lambda m: m["mean_hops"])
    row("drops void", "{:d}", lambda m: m["drops"]["void"])
    row("drops retx", "{:d}", lambda m: m["drops"]["retx"])
    row("drops hop-budget", "{:d}", lambda m: m["drops"]["hop_budget"])
    row("energy data [mJ]", "{:.1f}", lambda m: m["energy_j"]["data"] * 1e3)
    row("energy retx [mJ]", "{:.1f}", lambda m: m["energy_j"]["retx"] * 1e3)
    row("energy ctrl [mJ]", "{:.1f}",
        lambda m: m["energy_j"]["control"] * 1e3)
    row("energy/delivered [mJ]", "{:.2f}",
        lambda m: m["energy_per_delivered_mj"])
    row("runtime [s]", "{:.1f}", lambda m: m["runtime_s"])
    print("=" * 66)

    outdir = root / "data" / "sanity"
    outdir.mkdir(parents=True, exist_ok=True)
    out = outdir / f"{args.scenario}_baselines.yaml"
    with open(out, "w", encoding="utf-8") as f:
        yaml.safe_dump({k: {kk: (vv if not isinstance(vv, float)
                                 else float(vv))
                            for kk, vv in v.items()}
                        for k, v in results.items()}, f, sort_keys=False)
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
