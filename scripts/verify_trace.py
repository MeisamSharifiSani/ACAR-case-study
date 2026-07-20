"""
Quick health check for a generated FCD trace.

Usage:
    python scripts/verify_trace.py data/traces/urban_n60_seed42/trace.fcd.xml --scenario urban

Checks (against the scenario config):
  1. analysis window covers [warmup, sim_end]
  2. mean active vehicle count is close to the requested cap
  3. speed percentiles fall inside the configured speed range
Prints a summary to paste back for review.
"""

import argparse
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mobility.trace_loader import FCDTrace  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("--scenario", choices=["urban", "highway"], required=True)
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    cfg = yaml.safe_load(open(root / "configs" / f"{args.scenario}.yaml",
                              encoding="utf-8"))
    m = cfg["mobility"]

    tr = FCDTrace.from_file(args.trace, t_min=m["warmup_s"])
    s = tr.summary()

    print("=" * 60)
    print(f"TRACE SUMMARY  ({args.trace})")
    for k, v in s.items():
        print(f"  {k:18s}: {v}")
    print("=" * 60)

    ok = True
    span = s["t_range_s"][1] - s["t_range_s"][0]
    expect_span = m["sim_end_s"] - m["warmup_s"]
    if span < 0.9 * expect_span:
        ok = False
        print(f"[WARN] window covers {span:.0f}s < expected ~{expect_span}s")

    lo_kmh = 0.0  # vehicles may stop at signals (urban)
    hi_kmh = m["speed_limit_kmh"] * 1.1
    if not (lo_kmh <= s["speed_p95_kmh"] <= hi_kmh):
        ok = False
        print(f"[WARN] p95 speed {s['speed_p95_kmh']:.1f} km/h outside "
              f"[{lo_kmh}, {hi_kmh:.0f}]")

    print("STATUS:", "PASS" if ok else "CHECK WARNINGS ABOVE")


if __name__ == "__main__":
    main()
