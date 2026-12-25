# ACAR Case Study: Simulation and Reproduction Package

Code, data, cached LLM outputs, and trained policies for the case study
"An Agentic AI Approach to Channel-Aware Routing in 6G Vehicular Networks"
(Section VIII of the survey "Channel-Aware Routing in 6G Vehicular Networks:
From Classical to Advanced Techniques", IEEE Communications Surveys & Tutorials).

ACAR (Agentic Channel-Aware Routing) has two components: an LLM cognitive
module that translates an operator intent into a validated configuration
Phi = {alpha, gamma_min, H_max, pi_cls}, and a channel-aware Soft Actor-Critic
(SAC) policy that selects the next hop of every packet.

Toolchain (recorded): Python 3.13, SUMO 1.27.1 (Krauss / LC2013),
PyTorch >= 2.2, Ollama with `qwen2.5:7b-instruct` (only needed to re-query the LLM).

## Repository layout
- `configs/`    all scenario and training parameters (paper Table VI)
  - `phi_cache/`             cached LLM configurations used for all reported results
  - `phi_cache_robustness/`  LLM replies to paraphrased and additional intents
- `mobility/`   SUMO scenario generation and FCD trace loader
- `channel/`    channel models of Section II (path loss, shadowing, fading, interference)
- `env/`        packet-level simulator (`PacketSim`)
- `agents/`     GEO, CA-H, SAC-B, ACAR, and the LLM cognitive module
- `scripts/`    campaign, evaluation, ablation, and figure scripts
- `tests/`      unit tests on synthetic data (no SUMO required)
- `data/`       traces, trained policies, and results (see below)

## Results reported in the paper
| Paper item | Script | Output |
|---|---|---|
| Figs. 8 to 12 (convergence, PDR, delay, energy, hop-budget drops) | `scripts/campaign.py`, `scripts/make_figures.py` | `data/campaign/results.csv`, `data/train/`, `data/campaign/figs/` |
| Table VII (deadline-constrained reliability) | `scripts/deadline_eval.py` | `data/deadline/results_deadline.csv` |
| Table VIII (ablation of the cognitive module) | `scripts/ablation.py` | `data/ablation/results_ablation.csv`, `data/ablation/train/` |
| LLM latency, tokens, and robustness (Section VIII-D) | `scripts/llm_overhead.py`, `scripts/gen_phi_robustness.py` | `data/llm_overhead/`, `configs/phi_cache_robustness/` |

All results can be regenerated from the cached LLM configurations without
querying the LLM again. Re-querying the LLM is not bit-for-bit reproducible,
as reported in Section VIII-D, so the cache in `configs/phi_cache/` is the
reference for every reported number.

## Quick start (Windows, from the repository root)
    pip install -r requirements.txt
    python tests\test_trace_loader.py
    python tests\test_env.py
    python tests\test_sac.py
    python tests\test_llm.py

## Reproducing the results
Main campaign (traces, training, and evaluation; resumable):

    python scripts\campaign.py --stage all
    python scripts\make_figures.py

Deadline-constrained reliability (same checkpoints and evaluation runs):

    python scripts\deadline_eval.py
    python scripts\deadline_eval.py --summary

Ablation of the cognitive module (the two scenarios can run in parallel):

    python scripts\ablation.py --scenario urban
    python scripts\ablation.py --scenario highway
    python scripts\ablation.py --summary

LLM configuration, overhead, and robustness (requires Ollama):

    ollama pull qwen2.5:7b-instruct
    python scripts\gen_phi.py --scenario urban
    python scripts\gen_phi.py --scenario highway
    python scripts\llm_overhead.py
    python scripts\gen_phi_robustness.py --scenario urban
    python scripts\gen_phi_robustness.py --scenario highway

`gen_phi.py` uses the cache unless `--refresh` is given.

## License
MIT, see `LICENSE`.
