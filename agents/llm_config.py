"""Cognitive module (Steps 1-5 of Sec. VIII-B): intent -> validated Phi.

Phi = {alpha[4], gamma_min_db, h_max, pi_cls}  (Eq. (1) of the paper)

Pipeline:
  Step 1  serialize_context(): structured network context C
  Step 2-3  LLM (open-weight, temperature 0 via Ollama) emits JSON Phi
  Step 4  validate_phi(): schema check + clipping; one re-prompt on
          failure; conservative default if it fails twice
  Step 5  (epoch loop lives in the training driver: KPI report appended
          to C and the module re-invoked on target violation)

Reproducibility: every raw response + validated Phi + prompt hash is
cached under configs/phi_cache/ and committed to the repository, so all
downstream results regenerate without re-executing the LLM.
"""

from __future__ import annotations

import hashlib
import json
import re
import urllib.request
from pathlib import Path

# ---- feasible ranges (declared to the agent; final Table VI entry) ------- #
FEASIBLE = {
    "alpha": (0.0, 1.0),          # per-component; L1-normalized after clip
    "gamma_min_db": (0.0, 12.0),
    "h_max": (4, 10),
    "pi_cls": (0.0, 1.0),
}

DEFAULT_PHI = {                   # conservative fallback (Step 4)
    "alpha": [0.4, 0.2, 0.2, 0.2],
    "gamma_min_db": 2.0,
    "h_max": 8,
    "pi_cls": {"safety": 0.6, "nonsafety": 0.4},
}

INTENTS = {
    "I1": ("reliability-first",
           "Maximize the delivery of safety messages within their 100 ms "
           "deadline; energy consumption is a secondary concern."),
    "I2": ("energy-first",
           "Minimize energy per delivered bit while keeping safety-message "
           "delivery above 90 percent."),
}


# --------------------------------------------------------------------------- #
def serialize_context(cfg: dict, scenario: str, kpi: dict | None = None,
                      history: list | None = None) -> str:
    """Step 1: structured network context C (four domains + memory)."""
    ch, tr = cfg["channel"], cfg["traffic"]["classes"]
    ctx = {
        "scenario": {
            "name": scenario,
            "propagation": ch["path_loss"]["model"],
            "fading": ch["fading"]["model"],
            "nlos_probability": round(1.0 - ch["los"]["p_los"], 2),
            "density_range_vehicles": cfg["mobility"].get(
                "vehicle_counts", []),
        },
        "traffic_classes": {
            "safety": {"size_B": tr["safety"]["size_bytes"],
                       "rate_hz": tr["safety"]["rate_hz"],
                       "deadline_ms": tr["safety"]["deadline_ms"]},
            "nonsafety": {"size_B": tr["nonsafety"]["size_bytes"],
                          "arrival": "poisson", "deadline_ms": None},
        },
        "channel_state_summary": {
            "observables": ["SINR", "ETX", "link_lifetime"],
            "note": "urban NLoS links beyond ~200 m suffer high outage; "
                    "highway links are LoS-dominant",
        },
        "feasible_ranges": {
            "alpha": "4 non-negative weights in [0,1], will be "
                     "L1-normalized; order = [delivery, per-hop delay, "
                     "energy, constraint violation]",
            "gamma_min_db": list(FEASIBLE["gamma_min_db"]),
            "h_max": list(FEASIBLE["h_max"]),
            "pi_cls": "relative priorities in [0,1] for classes "
                      "{safety, nonsafety}",
        },
    }
    if kpi:
        ctx["latest_kpi_report"] = kpi
    if history:
        ctx["configuration_history"] = history
    return json.dumps(ctx, indent=1)


SYSTEM_PROMPT = (
    "You are the cognitive module of an agentic routing system for 6G "
    "vehicular networks. Translate the operator intent into a routing "
    "configuration. Respond with ONLY a JSON object, no prose, no code "
    "fences, with exactly these keys:\n"
    '{"alpha": [a1,a2,a3,a4], "gamma_min_db": x, "h_max": n, '
    '"pi_cls": {"safety": p1, "nonsafety": p2}}\n'
    "Semantics: alpha weights the forwarding reward terms "
    "[delivery, per-hop delay, energy, constraint violation]; "
    "gamma_min_db is the minimum admissible per-link SINR; h_max is the "
    "hop budget; pi_cls sets relative traffic-class priorities. "
    "All values must lie inside the feasible ranges declared in the "
    "network context."
)


def build_user_prompt(intent_text: str, context_json: str) -> str:
    return (f"NETWORK CONTEXT:\n{context_json}\n\n"
            f"OPERATOR INTENT:\n\"{intent_text}\"\n\n"
            "Emit the JSON configuration now.")


# --------------------------------------------------------------------------- #
def validate_phi(raw_text: str):
    """Step 4: schema check + clipping. Returns (phi, issues) or (None,..)."""
    issues = []
    m = re.search(r"\{.*\}", raw_text, re.S)
    if not m:
        return None, ["no JSON object found"]
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError as e:
        return None, [f"JSON parse error: {e}"]

    try:
        a = [float(x) for x in obj["alpha"]]
        assert len(a) == 4
    except Exception:
        return None, ["alpha missing or not a 4-vector"]
    lo, hi = FEASIBLE["alpha"]
    a = [min(max(x, lo), hi) for x in a]
    ssum = sum(a) or 1.0
    a = [x / ssum for x in a]                       # L1-normalize

    def clipf(name, cast):
        v = cast(obj.get(name, DEFAULT_PHI[name]))
        lo_, hi_ = FEASIBLE[name]
        cv = min(max(v, lo_), hi_)
        if cv != v:
            issues.append(f"{name} clipped {v} -> {cv}")
        return cv

    g = clipf("gamma_min_db", float)
    h = int(clipf("h_max", int))

    pc = obj.get("pi_cls", DEFAULT_PHI["pi_cls"])
    try:
        pc = {"safety": float(pc["safety"]),
              "nonsafety": float(pc["nonsafety"])}
    except Exception:
        issues.append("pi_cls malformed -> default")
        pc = dict(DEFAULT_PHI["pi_cls"])
    lo, hi = FEASIBLE["pi_cls"]
    pc = {k: min(max(v, lo), hi) for k, v in pc.items()}
    s = sum(pc.values()) or 1.0
    pc = {k: v / s for k, v in pc.items()}

    return {"alpha": a, "gamma_min_db": g, "h_max": h, "pi_cls": pc}, issues


# --------------------------------------------------------------------------- #
class OllamaClient:
    """Local open-weight LLM, greedy decoding (temperature 0)."""

    def __init__(self, model="qwen2.5:7b-instruct",
                 url="http://localhost:11434/api/chat"):
        self.model, self.url = model, url

    def chat(self, system: str, user: str) -> str:
        payload = json.dumps({
            "model": self.model,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
            "stream": False,
            "options": {"temperature": 0.0, "seed": 42},
        }).encode()
        req = urllib.request.Request(
            self.url, data=payload,
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as r:
            return json.loads(r.read())["message"]["content"]


def get_phi(cfg: dict, scenario: str, intent_key: str, root: Path,
            use_cache: bool = True, client=None, kpi: dict | None = None
            ) -> dict:
    """Full Steps 1-4 with caching. Raises if no cache and no client."""
    cache_dir = root / "configs" / "phi_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{scenario}_{intent_key}" + ("_kpi" if kpi else "")
    cache = cache_dir / f"{tag}.json"
    if use_cache and cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))["phi"]

    if client is None:
        raise RuntimeError(f"no cached Phi for {tag} and no LLM client")
    name, text = INTENTS[intent_key]
    ctx = serialize_context(cfg, scenario, kpi=kpi)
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
        if phi is None:                              # conservative default
            phi, issues = dict(DEFAULT_PHI), issues + ["default applied"]
    rec = {"intent": {intent_key: [name, text]},
           "model": client.model, "temperature": 0.0,
           "prompt_sha256": hashlib.sha256(
               (SYSTEM_PROMPT + user).encode()).hexdigest(),
           "raw_response": raw, "issues": issues, "phi": phi}
    cache.write_text(json.dumps(rec, indent=1), encoding="utf-8")
    return phi
