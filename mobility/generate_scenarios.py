"""
Generate SUMO scenarios and FCD mobility traces for the ACAR case study.

Runs on the user's machine (requires SUMO installed and SUMO_HOME set).

Usage (from repo root):
    python mobility/generate_scenarios.py --scenario urban   --n 60 --seed 42
    python mobility/generate_scenarios.py --scenario highway --n 40 --seed 42
    python mobility/generate_scenarios.py --scenario urban   --all-densities

Outputs (per run) under data/traces/<scenario>_n<N>_seed<S>/ :
    net.net.xml      SUMO network
    routes.rou.xml   demand (random trips)
    trace.fcd.xml    FCD output: id, x, y, speed, angle per 0.1 s step
    meta.yaml        provenance (exact commands, versions, parameters)
"""

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
TRACES_DIR = REPO_ROOT / "data" / "traces"


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def find_sumo_tool(name: str) -> str:
    """Locate a SUMO binary or tool, preferring SUMO_HOME."""
    sumo_home = os.environ.get("SUMO_HOME", "")
    candidates = []
    if sumo_home:
        candidates += [
            Path(sumo_home) / "bin" / f"{name}.exe",
            Path(sumo_home) / "bin" / name,
            Path(sumo_home) / "tools" / name,  # for .py tools
        ]
    found = shutil.which(name)
    if found:
        candidates.append(Path(found))
    for c in candidates:
        if Path(c).exists():
            return str(c)
    raise FileNotFoundError(
        f"Could not locate SUMO tool '{name}'. Is SUMO installed and "
        f"SUMO_HOME set? (SUMO_HOME='{sumo_home}')"
    )


def run(cmd: list[str], log: list[str]) -> None:
    print(">>", " ".join(str(c) for c in cmd))
    log.append(" ".join(str(c) for c in cmd))
    subprocess.run([str(c) for c in cmd], check=True)


def load_cfg(scenario: str) -> dict:
    with open(REPO_ROOT / "configs" / f"{scenario}.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


# --------------------------------------------------------------------------- #
# network builders
# --------------------------------------------------------------------------- #
def build_urban_net(cfg: dict, outdir: Path, log: list[str]) -> Path:
    m = cfg["mobility"]
    net = outdir / "net.net.xml"
    netgenerate = find_sumo_tool("netgenerate")
    speed_ms = m["speed_limit_kmh"] / 3.6
    run(
        [
            netgenerate,
            "--grid",
            "--grid.number", str(m["grid_intersections"]),
            "--grid.length", str(m["grid_spacing_m"]),
            "--default.lanenumber", str(m["lanes_per_edge"]),
            "--default.speed", f"{speed_ms:.2f}",
            "--tls.guess", "true",
            "--no-turnarounds", "true",
            "--output-file", str(net),
        ],
        log,
    )
    return net


def build_highway_net(cfg: dict, outdir: Path, log: list[str]) -> Path:
    m = cfg["mobility"]
    length = m["length_m"]
    lanes = m["lanes_per_direction"]
    speed_ms = m["speed_limit_kmh"] / 3.6

    nod = outdir / "hw.nod.xml"
    edg = outdir / "hw.edg.xml"
    net = outdir / "net.net.xml"

    nod.write_text(
        f"""<nodes>
    <node id="W" x="0" y="0"/>
    <node id="E" x="{length}" y="0"/>
</nodes>
""",
        encoding="utf-8",
    )
    edg.write_text(
        f"""<edges>
    <edge id="EB" from="W" to="E" numLanes="{lanes}" speed="{speed_ms:.2f}"/>
    <edge id="WB" from="E" to="W" numLanes="{lanes}" speed="{speed_ms:.2f}"/>
</edges>
""",
        encoding="utf-8",
    )
    netconvert = find_sumo_tool("netconvert")
    run(
        [
            netconvert,
            "--node-files", str(nod),
            "--edge-files", str(edg),
            "--no-turnarounds", "true",
            "--output-file", str(net),
        ],
        log,
    )
    return net


# --------------------------------------------------------------------------- #
# demand + simulation
# --------------------------------------------------------------------------- #
def build_routes(cfg: dict, scenario: str, net: Path, outdir: Path,
                 seed: int, log: list[str]) -> Path:
    """Demand generation.

    Urban:   random trips over the grid (randomTrips.py); insertion rate
             deliberately exceeds the density cap so that
             --max-num-vehicles pins the active count at N.
    Highway: explicit continuous inflows on each direction (a single-edge
             corridor has no distinct source/destination pairs, so
             randomTrips is not applicable); the cap again pins N.
    """
    m = cfg["mobility"]
    routes = outdir / "routes.rou.xml"
    vtypes = outdir / "vtypes.add.xml"

    vtypes.write_text(
        f"""<additional>
    <vType id="car" carFollowModel="Krauss" laneChangeModel="LC2013"
           speedFactor="{m['speed_factor']}" departSpeed="max"/>
</additional>
""",
        encoding="utf-8",
    )

    if scenario == "highway":
        end = m["sim_end_s"]
        routes.write_text(
            f"""<routes>
    <flow id="fEB" type="car" begin="0" end="{end}" period="0.7"
          departLane="free" departSpeed="max">
        <route edges="EB"/>
    </flow>
    <flow id="fWB" type="car" begin="0" end="{end}" period="0.7"
          departLane="free" departSpeed="max">
        <route edges="WB"/>
    </flow>
</routes>
""",
            encoding="utf-8",
        )
        log.append(f"[written directly] {routes} (two continuous inflows)")
        return routes

    random_trips = find_sumo_tool("randomTrips.py")
    cmd = [
        sys.executable, random_trips,
        "-n", str(net),
        "-r", str(routes),
        "-b", "0",
        "-e", str(m["sim_end_s"]),
        "-p", "0.7",                      # dense demand; cap enforces N
        "--seed", str(seed),
        "--validate",
        "--trip-attributes", 'type="car"',
    ]
    run(cmd, log)
    return routes


def run_sumo(cfg: dict, net: Path, routes: Path, outdir: Path,
             n_vehicles: int, seed: int, log: list[str]) -> Path:
    m = cfg["mobility"]
    trace = outdir / "trace.fcd.xml"
    sumo = find_sumo_tool("sumo")
    run(
        [
            sumo,
            "--net-file", str(net),
            "--route-files", str(routes),
            "--additional-files", str(outdir / "vtypes.add.xml"),
            "--begin", "0",
            "--end", str(m["sim_end_s"]),
            "--step-length", str(m["step_length_s"]),
            "--max-num-vehicles", str(n_vehicles),
            "--seed", str(seed),
            "--fcd-output", str(trace),
            "--fcd-output.attributes", "id,x,y,speed,angle",
            "--no-step-log", "true",
            "--no-warnings", "true",
        ],
        log,
    )
    return trace


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def generate(scenario: str, n_vehicles: int, seed: int) -> Path:
    cfg = load_cfg(scenario)
    outdir = TRACES_DIR / f"{scenario}_n{n_vehicles}_seed{seed}"
    outdir.mkdir(parents=True, exist_ok=True)
    log: list[str] = []

    if scenario == "urban":
        net = build_urban_net(cfg, outdir, log)
    else:
        net = build_highway_net(cfg, outdir, log)

    routes = build_routes(cfg, scenario, net, outdir, seed, log)
    trace = run_sumo(cfg, net, routes, outdir, n_vehicles, seed, log)

    meta = {
        "scenario": scenario,
        "n_vehicles": n_vehicles,
        "seed": seed,
        "sumo_version": cfg["mobility"]["tool"],
        "commands": log,
    }
    with open(outdir / "meta.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(meta, f, sort_keys=False)

    print(f"\n[OK] trace written: {trace}")
    return trace


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scenario", choices=["urban", "highway"], required=True)
    ap.add_argument("--n", type=int, help="active-vehicle cap")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--all-densities", action="store_true",
                    help="generate every density level in the config")
    args = ap.parse_args()

    cfg = load_cfg(args.scenario)
    if args.all_densities:
        for n in cfg["mobility"]["vehicle_counts"]:
            generate(args.scenario, n, args.seed)
    else:
        if args.n is None:
            ap.error("--n is required unless --all-densities is given")
        generate(args.scenario, args.n, args.seed)


if __name__ == "__main__":
    main()