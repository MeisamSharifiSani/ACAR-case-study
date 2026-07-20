# ACAR Case Study — Simulation Environment

Reproducible simulation for the case study "An Agentic AI Approach to
Channel-Aware Routing in 6G Vehicular Networks" (Section VII).

Toolchain (recorded): Python 3.13, SUMO 1.27.1 (Krauss / LC2013).

## Layout
- `configs/`   — single source of truth for all parameters (= paper Table VII)
- `mobility/`  — SUMO scenario generation + FCD trace loader
- `channel/`   — executable Section II channel models  (Phase 1, step 3)
- `env/`       — packet-level environment              (Phase 1, step 4)
- `agents/`    — GEO / CA-H / SAC-B / ACAR             (Phases 1–3)
- `scripts/`   — run + verification scripts
- `tests/`     — synthetic-data unit tests (no SUMO required)

## Phase 1 quickstart (Windows)
    pip install -r requirements.txt
    python tests\test_trace_loader.py
    python mobility\generate_scenarios.py --scenario urban   --n 60 --seed 42
    python mobility\generate_scenarios.py --scenario highway --n 40 --seed 42
    python scripts\verify_trace.py data\traces\urban_n60_seed42\trace.fcd.xml --scenario urban
    python scripts\verify_trace.py data\traces\highway_n40_seed42\trace.fcd.xml --scenario highway
