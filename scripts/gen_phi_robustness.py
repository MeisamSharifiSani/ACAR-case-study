r"""
Cognitive-module robustness probe (paper Section VIII-D).

NOT part of the main campaign: this script does not feed into SAC
training/evaluation or data/campaign/results.csv. It only exercises
Steps 1-4 of the cognitive module (Sec. VIII-B) with additional operator
intents, to probe two properties:

  (a) Paraphrase robustness: does Phi track intent *semantics* rather
      than surface wording, for 3 independent paraphrases each of I1
      and I2?
  (b) Generalization beyond the canonical pair: does the LLM produce a
      sensible, non-canned Phi for intents that were never in the
      evaluated set (e.g. a delay-first intent that neither I1 nor I2
      targets, and a balanced intent that should sit between them)?

Requires Ollama running locally with the model pulled (same as
gen_phi.py). Run gen_phi.py first so the canonical I1/I2 Phi values are
already cached.

Usage:
    python scripts\gen_phi_robustness.py --scenario urban
    python scripts\gen_phi_robustness.py --scenario highway
    python scripts\gen_phi_robustness.py --scenario urban --refresh
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agents.llm_config import (OllamaClient, serialize_context,     # noqa: E402
                               build_user_prompt, SYSTEM_PROMPT,
                               validate_phi, FEASIBLE, DEFAULT_PHI,
                               get_phi)

# --------------------------------------------------------------------------- #
# Probe intents: 3 paraphrases each of I1/I2 (same semantics, different
# wording/register) + 2 intents outside the canonical pair, to test whether
# Phi tracks intent semantics rather than surface wording, and whether the
# LLM produces sensible, non-canned configurations for unseen objectives.
# --------------------------------------------------------------------------- #
PROBE_INTENTS = {
    # --- paraphrases of I1 (reliability-first) ---
    "I1_para_a": ("reliability-first (paraphrase A)",
        "Reliability is what matters most here -- get safety messages "
        "through before their 100 ms deadline, and don't worry too much "
        "about how much energy that costs."),
    "I1_para_b": ("reliability-first (paraphrase B)",
        "Prioritize dependable delivery of time-critical safety traffic. "
        "The 100 ms deadline must be respected; energy efficiency is not "
        "a primary objective."),
    "I1_para_c": ("reliability-first (paraphrase C)",
        "We need safety messages to arrive on time, within 100 "
        "milliseconds, even if it costs more battery. Reliability comes "
        "first."),
    # --- paraphrases of I2 (energy-first) ---
    "I2_para_a": ("energy-first (paraphrase A)",
        "Save as much energy as possible per delivered bit, but don't "
        "let safety-message delivery drop below 90 percent."),
    "I2_para_b": ("energy-first (paraphrase B)",
        "Energy efficiency is the top priority. Keep transmission and "
        "forwarding costs low, subject to maintaining at least a 90 "
        "percent delivery rate for safety messages."),
    "I2_para_c": ("energy-first (paraphrase C)",
        "Battery life matters most for this deployment -- minimize "
        "energy per delivered bit while still guaranteeing safety-"
        "message PDR stays above 90 percent."),
    # --- intents outside the canonical I1/I2 pair ---
    "N1_delay_first": ("delay-first (novel)",
        "Minimize end-to-end delay for safety messages as much as "
        "possible, even at the cost of higher energy use or occasional "
        "lower reliability."),
    "N2_balanced": ("balanced (novel)",
        "Balance reliability and energy efficiency equally; neither "
        "should be sacrificed heavily for the other, and keep safety-"
        "message delivery reasonably high."),
}


def phi_to_vector(phi: dict) -> list:
    """Flatten Phi into a comparable vector, each component in [0,1]."""
    a = phi["alpha"]                                            # already in [0,1]
    g = phi["gamma_min_db"] / FEASIBLE["gamma_min_db"][1]        # -> [0,1]
    h = (phi["h_max"] - FEASIBLE["h_max"][0]) / (
        FEASIBLE["h_max"][1] - FEASIBLE["h_max"][0])             # -> [0,1]
    p = phi["pi_cls"]["safety"]                                  # already in [0,1]
    return [*a, g, h, p]


def l1_distance(v1, v2) -> float:
    return sum(abs(x - y) for x, y in zip(v1, v2))


def get_probe_phi(cfg, scenario, probe_key, root, client, use_cache=True):
    """Steps 1-4 for a probe intent, cached separately from the canonical
    phi_cache/ used by the reported case-study results."""
    cache_dir = root / "configs" / "phi_cache_robustness"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache = cache_dir / f"{scenario}_{probe_key}.json"
    if use_cache and cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))["phi"]

    name, text = PROBE_INTENTS[probe_key]
    ctx = serialize_context(cfg, scenario)          # kpi=None, history=None
    user = build_user_prompt(text, ctx)
    raw = client.chat(SYSTEM_PROMPT, user)
    phi, issues = validate_phi(raw)
    if phi is None:                                  # one re-prompt
        raw2 = client.chat(SYSTEM_PROMPT,
                           user + "\n\nYour previous reply was invalid "
                           f"({issues}). Reply with ONLY the JSON object.")
        phi, issues2 = validate_phi(raw2)
        raw = raw + "\n---REPROMPT---\n" + raw2
        issues += issues2
        if phi is None:                               # conservative default
            phi, issues = dict(DEFAULT_PHI), issues + ["default applied"]

    rec = {"probe": {probe_key: [name, text]},
           "model": client.model, "temperature": 0.0,
           "prompt_sha256": hashlib.sha256(
               (SYSTEM_PROMPT + user).encode()).hexdigest(),
           "raw_response": raw, "issues": issues, "phi": phi}
    cache.write_text(json.dumps(rec, indent=1), encoding="utf-8")
    return phi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", choices=["urban", "highway"], required=True)
    ap.add_argument("--model", default="qwen2.5:7b-instruct")
    ap.add_argument("--refresh", action="store_true")
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    cfg = yaml.safe_load(open(root / "configs" / f"{args.scenario}.yaml",
                              encoding="utf-8"))
    client = OllamaClient(model=args.model)

    # canonical I1/I2 Phi for this scenario (must already be cached by
    # gen_phi.py; raises RuntimeError otherwise)
    canon = {k: get_phi(cfg, args.scenario, k, root, use_cache=True)
             for k in ["I1", "I2"]}

    print(f"\n=== {args.scenario}: canonical Phi ===")
    for k, phi in canon.items():
        print(f"  {k}: {json.dumps(phi)}")

    print(f"\n=== {args.scenario}: querying {len(PROBE_INTENTS)} probes ===")
    rows = []
    for key in PROBE_INTENTS:
        print(f"[{args.scenario}] querying LLM for probe {key} ...",
              flush=True)
        phi = get_probe_phi(cfg, args.scenario, key, root, client,
                            use_cache=not args.refresh)
        v = phi_to_vector(phi)
        d_i1 = l1_distance(v, phi_to_vector(canon["I1"]))
        d_i2 = l1_distance(v, phi_to_vector(canon["I2"]))
        rows.append((key, phi, d_i1, d_i2))

    print(f"\n=== {args.scenario}: summary table ===")
    header = (f"{'probe':16s} {'alpha':26s} {'g_min':>6s} {'h_max':>6s} "
              f"{'pi_saf':>7s} {'d(I1)':>7s} {'d(I2)':>7s}  verdict")
    print(header)
    print("-" * len(header))
    n_pass, n_checked = 0, 0
    for key, phi, d_i1, d_i2 in rows:
        a = "[" + ",".join(f"{x:.2f}" for x in phi["alpha"]) + "]"
        if key.startswith("I1_"):
            verdict = "closer to I1 (expected)" if d_i1 < d_i2 else \
                      "!! closer to I2 (unexpected)"
            n_checked += 1
            n_pass += int(d_i1 < d_i2)
        elif key.startswith("I2_"):
            verdict = "closer to I2 (expected)" if d_i2 < d_i1 else \
                      "!! closer to I1 (unexpected)"
            n_checked += 1
            n_pass += int(d_i2 < d_i1)
        else:
            verdict = "novel intent (no expectation)"
        print(f"{key:16s} {a:26s} {phi['gamma_min_db']:6.2f} "
              f"{phi['h_max']:6d} {phi['pi_cls']['safety']:7.2f} "
              f"{d_i1:7.3f} {d_i2:7.3f}  {verdict}")

    print(f"\nparaphrase consistency: {n_pass}/{n_checked} paraphrases "
          f"landed closer to their intended canonical intent than to the "
          f"opposite one.")
    print(f"cached under {root / 'configs' / 'phi_cache_robustness'}")


if __name__ == "__main__":
    main()