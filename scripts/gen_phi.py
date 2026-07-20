r"""
Phase-3: generate and cache the LLM configurations Phi (Steps 1-4).

Requires Ollama running locally with the model pulled. Usage:
    python scripts\gen_phi.py --scenario urban
    python scripts\gen_phi.py --scenario highway
Options:
    --model qwen2.5:7b-instruct   (default)
    --refresh                      re-query even if a cache exists
"""
import argparse
import json
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agents.llm_config import OllamaClient, get_phi, INTENTS  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", choices=["urban", "highway"], required=True)
    ap.add_argument("--model", default="qwen2.5:7b-instruct")
    ap.add_argument("--refresh", action="store_true")
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    cfg = yaml.safe_load(open(root / "configs" / f"{args.scenario}.yaml",
                              encoding="utf-8"))
    client = OllamaClient(model=args.model)
    for key, (name, text) in INTENTS.items():
        print(f"[{args.scenario}] querying LLM for {key} ({name}) ...",
              flush=True)
        phi = get_phi(cfg, args.scenario, key, root,
                      use_cache=not args.refresh, client=client)
        print(json.dumps(phi, indent=1))
    print(f"\ncached under {root / 'configs' / 'phi_cache'}")


if __name__ == "__main__":
    main()
