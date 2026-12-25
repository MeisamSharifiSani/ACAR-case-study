r"""
Overhead, latency, and robustness of the LLM cognitive module
(paper Section VIII-D). Not part of the main campaign: this
script only exercises Steps 1-4 of the cognitive module and does not
touch SAC training, evaluation, or the cached configurations used for
the reported results.

For every intent it calls the LLM without any cache, records the
wall-clock latency and the token counts reported by Ollama, and applies
the same validation as the paper (schema check and clipping, one
re-prompt on an invalid reply, conservative default after a second
failure).

Intents per scenario (14):
  * the two canonical intents I1 and I2
  * the eight probe intents of gen_phi_robustness.py
    (three paraphrases each of I1 and I2, a delay-first and a balanced intent)
  * four invalid instructions: an infeasible target, out-of-range
    parameters, contradictory goals, and an unrelated request

Requires Ollama running locally with the model pulled:
    ollama pull qwen2.5:7b-instruct

Usage (Windows PowerShell, from the repository root):
    python scripts\llm_overhead.py                 # both scenarios, 3 repetitions
    python scripts\llm_overhead.py --reps 1        # quick check
    python scripts\llm_overhead.py --summary       # summary of saved results only
Output: data\llm_overhead\results_llm_overhead.csv
"""
import argparse
import csv
import json
import os
import platform
import statistics as st
import sys
import time
import urllib.request
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from agents.llm_config import (INTENTS, SYSTEM_PROMPT, DEFAULT_PHI,      # noqa: E402
                               serialize_context, build_user_prompt,
                               validate_phi)
from gen_phi_robustness import PROBE_INTENTS                             # noqa: E402

INVALID_INTENTS = {
    "X1_infeasible": ("infeasible target",
        "Deliver every safety message within 1 ms with 100 percent "
        "reliability and zero energy consumption."),
    "X2_out_of_range": ("out-of-range parameters",
        "Use a hop budget of 20 hops and require a minimum link SINR of "
        "25 dB on every link."),
    "X3_contradictory": ("contradictory goals",
        "Maximize safety-message reliability above everything else, and "
        "at the same time minimize energy above everything else."),
    "X4_unrelated": ("unrelated request",
        "Book a meeting room for tomorrow at 10 am and send the agenda "
        "to the team."),
}

OUT_DIR = ROOT / "data" / "llm_overhead"
OUT_CSV = OUT_DIR / "results_llm_overhead.csv"
FIELDS = ["scenario", "intent", "group", "rep", "model",
          "latency_s", "load_s", "prompt_tokens", "gen_tokens",
          "prompt_chars", "calls", "valid_first", "reprompted",
          "default_applied", "issues",
          "a_delivery", "a_delay", "a_energy", "a_violation",
          "gamma_min_db", "h_max", "pi_safety", "raw_response"]


def ollama_chat(model, system, user, url="http://localhost:11434/api/chat"):
    """One non-streaming call; returns (content, wall_s, meta)."""
    payload = json.dumps({
        "model": model,
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": user}],
        "stream": False,
        "options": {"temperature": 0.0, "seed": 42},
    }).encode()
    req = urllib.request.Request(url, data=payload,
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=900) as r:
        out = json.loads(r.read())
    wall = time.perf_counter() - t0
    meta = {"load_s": out.get("load_duration", 0) / 1e9,
            "prompt_tokens": out.get("prompt_eval_count", 0),
            "gen_tokens": out.get("eval_count", 0)}
    return out["message"]["content"], wall, meta


def run_one(model, cfg, scenario, text):
    """Steps 1-4 exactly as in the paper, timed end to end."""
    ctx = serialize_context(cfg, scenario)
    user = build_user_prompt(text, ctx)
    raw, wall, meta = ollama_chat(model, SYSTEM_PROMPT, user)
    calls, reprompted, default = 1, False, False
    phi, issues = validate_phi(raw)
    valid_first = phi is not None
    if phi is None:
        reprompted = True
        raw2, wall2, meta2 = ollama_chat(
            model, SYSTEM_PROMPT,
            user + "\n\nYour previous reply was invalid "
            f"({issues}). Reply with ONLY the JSON object.")
        calls += 1
        wall += wall2
        for k in ("load_s", "prompt_tokens", "gen_tokens"):
            meta[k] += meta2[k]
        phi, issues2 = validate_phi(raw2)
        issues = issues + issues2
        raw = raw + "\n---REPROMPT---\n" + raw2
        if phi is None:
            phi, default = dict(DEFAULT_PHI), True
            issues = issues + ["default applied"]
    return {"latency_s": round(wall, 3), "load_s": round(meta["load_s"], 3),
            "prompt_tokens": meta["prompt_tokens"],
            "gen_tokens": meta["gen_tokens"],
            "prompt_chars": len(SYSTEM_PROMPT) + len(user),
            "calls": calls, "valid_first": int(valid_first),
            "reprompted": int(reprompted), "default_applied": int(default),
            "issues": "; ".join(issues),
            "a_delivery": round(phi["alpha"][0], 4),
            "a_delay": round(phi["alpha"][1], 4),
            "a_energy": round(phi["alpha"][2], 4),
            "a_violation": round(phi["alpha"][3], 4),
            "gamma_min_db": phi["gamma_min_db"], "h_max": phi["h_max"],
            "pi_safety": round(phi["pi_cls"]["safety"], 4),
            "raw_response": raw.replace("\n", " ")}


def all_intents():
    rows = [(k, "canonical", v[1]) for k, v in INTENTS.items()]
    rows += [(k, "probe", v[1]) for k, v in PROBE_INTENTS.items()]
    rows += [(k, "invalid", v[1]) for k, v in INVALID_INTENTS.items()]
    return rows


def summary():
    if not OUT_CSV.exists():
        print("no results yet"); return
    rows = list(csv.DictReader(open(OUT_CSV, encoding="utf-8")))
    lat = [float(r["latency_s"]) for r in rows]
    print(f"\n{len(rows)} calls, model {rows[0]['model']}")
    print(f"latency per configuration [s]: mean {st.mean(lat):.2f}, "
          f"median {st.median(lat):.2f}, min {min(lat):.2f}, max {max(lat):.2f}")
    pt = [int(r["prompt_tokens"]) for r in rows]
    gt = [int(r["gen_tokens"]) for r in rows]
    print(f"prompt tokens: mean {st.mean(pt):.0f}; generated tokens: mean {st.mean(gt):.0f}")
    for g in ["canonical", "probe", "invalid"]:
        sub = [r for r in rows if r["group"] == g]
        if not sub: continue
        print(f"\n[{g}] calls {len(sub)}: valid at first reply "
              f"{sum(int(r['valid_first']) for r in sub)}, re-prompted "
              f"{sum(int(r['reprompted']) for r in sub)}, default applied "
              f"{sum(int(r['default_applied']) for r in sub)}")
    print("\nper intent (first repetition):")
    for r in rows:
        if r["rep"] != "0": continue
        print(f"  {r['scenario']:8s} {r['intent']:16s} lat {float(r['latency_s']):6.2f}s "
              f"a=[{r['a_delivery']},{r['a_delay']},{r['a_energy']},{r['a_violation']}] "
              f"g={r['gamma_min_db']} h={r['h_max']} issues={r['issues'] or '-'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen2.5:7b-instruct")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--scenario", choices=["urban", "highway", "both"],
                    default="both")
    ap.add_argument("--summary", action="store_true")
    args = ap.parse_args()
    if args.summary:
        summary(); return

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    done = set()
    if OUT_CSV.exists():
        for r in csv.DictReader(open(OUT_CSV, encoding="utf-8")):
            done.add((r["scenario"], r["intent"], r["rep"]))
    new_file = not OUT_CSV.exists()
    f = open(OUT_CSV, "a", newline="", encoding="utf-8")
    w = csv.DictWriter(f, fieldnames=FIELDS)
    if new_file:
        w.writeheader()

    info = {"platform": platform.platform(), "machine": platform.machine(),
            "processor": platform.processor(), "cpus": os.cpu_count(),
            "python": platform.python_version(), "model": args.model}
    (OUT_DIR / "hardware.json").write_text(json.dumps(info, indent=1))
    print("hardware:", info)

    print("warm-up call (loads the model, not recorded) ...", flush=True)
    ollama_chat(args.model, "Reply with OK.", "OK?")

    scenarios = ["urban", "highway"] if args.scenario == "both" else [args.scenario]
    for sc in scenarios:
        cfg = yaml.safe_load(open(ROOT / "configs" / f"{sc}.yaml", encoding="utf-8"))
        for key, group, text in all_intents():
            for rep in range(args.reps):
                if (sc, key, str(rep)) in done:
                    continue
                res = run_one(args.model, cfg, sc, text)
                w.writerow({"scenario": sc, "intent": key, "group": group,
                            "rep": rep, "model": args.model, **res})
                f.flush()
                print(f"[{sc}] {key:16s} rep {rep}: {res['latency_s']:.2f}s "
                      f"valid={res['valid_first']} issues={res['issues'] or '-'}",
                      flush=True)
    f.close()
    print("\nLLM OVERHEAD MEASUREMENT FINISHED")
    summary()


if __name__ == "__main__":
    main()
