r"""
Deadline-constrained reliability of safety messages (paper Section VIII-D,
Table VII).

For every scheme of the main campaign, this script re-runs the evaluation at
the reference densities with the SAME checkpoints, eval seeds, and trace
windows as scripts/campaign.py, and records the delay of every delivered
safety packet. It then reports, per run,

    R(D) = (# safety packets delivered within D ms) / (# safety packets generated)

for D in {3, 10, 20, 50, 100} ms. The 3 ms and 10 ms thresholds are the
deadlines of the most demanding advanced V2X services in 3GPP TS 22.186;
100 ms is the deadline used in the campaign.

Instrumentation only: the simulator code and the forwarding behavior are
unchanged. A Counters subclass records the class of each delivery so that
safety delays can be separated from non-safety delays.

Usage (Windows, repository root):
    python scripts\deadline_eval.py
    python scripts\deadline_eval.py --summary
Output: data/deadline/results_deadline.csv (resumable).
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch
torch.set_num_threads(4)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import env.simulator as simmod                                      # noqa
from env.simulator import PacketSim                                 # noqa
from mobility.trace_loader import FCDTrace                          # noqa
import campaign as C                                                # noqa

DEADLINES_MS = [3, 10, 20, 50, 100]
EVAL_DENSITY = {"urban": 90, "highway": 80}
OUT = ROOT / "data" / "deadline"
FIELDS = (["scenario", "scheme", "density", "eval_seed", "train_seed",
           "gen_safety", "dlv_safety", "p50_delay_safety_ms",
           "p95_delay_safety_ms"] + [f"R_{d}ms" for d in DEADLINES_MS])


# ------------------------------------------------------ instrumentation --- #
class _KeyDict(dict):
    """dict that remembers the last key incremented (delivery class)."""
    last = None

    def __setitem__(self, k, v):
        type(self).last = k
        super().__setitem__(k, v)


class _DelayList(list):
    """list that also stores (class, delay) for each delivered packet."""
    tagged: list = []

    def append(self, x):
        type(self).tagged.append((_KeyDict.last, x))
        super().append(x)


class InstrumentedCounters(simmod.Counters):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.delivered = _KeyDict(self.delivered)
        self.delays_ms = _DelayList(self.delays_ms)


simmod.Counters = InstrumentedCounters    # used by PacketSim.run()


# ------------------------------------------------------------------ eval --- #
def done_keys(path):
    if not path.exists():
        return set()
    with open(path, newline="", encoding="utf-8") as f:
        return {(r["scenario"], r["scheme"], int(r["eval_seed"]))
                for r in csv.DictReader(f)}


def run_all(scenarios):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "results_deadline.csv"
    done = done_keys(path)
    new = not path.exists()
    f = open(path, "a", newline="", encoding="utf-8")
    w = csv.DictWriter(f, fieldnames=FIELDS)
    if new:
        w.writeheader()
    for scenario in scenarios:
        cfg = C.cfg_of(scenario)
        density = EVAL_DENSITY[scenario]
        full = FCDTrace.from_file(C.trace_path(scenario, density),
                                  t_min=cfg["mobility"]["warmup_s"])
        n_total = len(full.snapshots)
        for scheme in C.ALL_SCHEMES:
            for k in range(C.EVAL_RUNS):
                if (scenario, scheme, k) in done:
                    continue
                t0 = time.time()
                train_seed = C.TRAIN_SEEDS[k % len(C.TRAIN_SEEDS)] \
                    if scheme in C.LEARN_SCHEMES else -1
                pol, phi = C.load_scheme(scenario, scheme, train_seed)
                rng = np.random.default_rng(10_000 + k)
                start = int(rng.integers(0, max(n_total - C.EVAL_STEPS * 10,
                                                1)))
                sub = [s for s in full.snapshots[start:start + C.EVAL_STEPS * 10]
                       if abs(s.time - round(s.time)) < 1e-6]
                sim = PacketSim(cfg, seed=20_000 + k)
                if phi is not None:
                    sim.apply_phi(phi)
                _DelayList.tagged = []
                m = sim.run(FCDTrace(sub), pol, sample_every_s=1.0)
                d = np.array([x for c, x in _DelayList.tagged
                              if c == "safety"], float)
                gen = m["generated"]["safety"]
                assert len(d) == m["delivered"]["safety"], "instrumentation"
                row = {"scenario": scenario, "scheme": scheme,
                       "density": density, "eval_seed": k,
                       "train_seed": train_seed, "gen_safety": gen,
                       "dlv_safety": len(d),
                       "p50_delay_safety_ms": float(np.median(d)) if len(d)
                       else float("nan"),
                       "p95_delay_safety_ms": float(np.percentile(d, 95))
                       if len(d) else float("nan")}
                for D in DEADLINES_MS:
                    row[f"R_{D}ms"] = float((d <= D).sum()) / max(gen, 1)
                w.writerow(row); f.flush()
                print(f"[deadline] {scenario}/{scheme}/run{k:02d} "
                      f"R10={row['R_10ms']:.3f} R100={row['R_100ms']:.3f} "
                      f"({time.time()-t0:.0f}s)", flush=True)
    f.close()


def summary():
    path = OUT / "results_deadline.csv"
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    cols = [f"R_{d}ms" for d in DEADLINES_MS] + ["p95_delay_safety_ms"]
    print(f"{'scenario':8s} {'scheme':8s} " + " ".join(f"{c:>20s}" for c in cols))
    for scenario in ["urban", "highway"]:
        for scheme in C.ALL_SCHEMES:
            sel = [r for r in rows if r["scenario"] == scenario
                   and r["scheme"] == scheme]
            if not sel:
                continue
            cells = []
            for c in cols:
                x = np.array([float(r[c]) for r in sel])
                x = x[~np.isnan(x)]
                ci = 1.96 * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0
                cells.append(f"{x.mean():9.3f} +/- {ci:7.3f}")
            print(f"{scenario:8s} {scheme:8s} " + " ".join(cells)
                  + f"  (n={len(sel)})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", choices=["urban", "highway"])
    ap.add_argument("--summary", action="store_true")
    args = ap.parse_args()
    if args.summary:
        summary(); return
    run_all([args.scenario] if args.scenario else ["urban", "highway"])


if __name__ == "__main__":
    main()
