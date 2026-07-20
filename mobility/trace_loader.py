"""
Loader for SUMO FCD traces.

Parses trace.fcd.xml (attributes: id, x, y, speed, angle) into per-timestep
snapshots of vehicle kinematics, used by the channel model (positions ->
path loss, LET) and the packet-level environment.

SUMO angle convention: degrees, 0 = north, clockwise. We convert to a
standard velocity vector in the x/y plane:
    vx = speed * sin(angle_rad)
    vy = speed * cos(angle_rad)
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class Snapshot:
    """Kinematic state of all active vehicles at one instant."""
    time: float
    ids: list[str]                # vehicle ids, index-aligned with arrays
    pos: np.ndarray               # shape (N, 2) — x, y [m]
    speed: np.ndarray             # shape (N,)   — [m/s]
    vel: np.ndarray               # shape (N, 2) — vx, vy [m/s]

    @property
    def n(self) -> int:
        return len(self.ids)


class FCDTrace:
    """Whole-trace container with time indexing."""

    def __init__(self, snapshots: list[Snapshot]):
        if not snapshots:
            raise ValueError("Empty FCD trace")
        self.snapshots = snapshots
        self.times = np.array([s.time for s in snapshots])

    @classmethod
    def from_file(cls, path: str | Path, t_min: float = 0.0,
                  t_max: float = math.inf, stride: int = 1) -> "FCDTrace":
        """Stream-parse an FCD file.

        t_min/t_max : restrict to the analysis window (e.g., skip warmup)
        stride      : keep every k-th timestep (downsampling)
        """
        snapshots: list[Snapshot] = []
        kept = 0
        context = ET.iterparse(str(path), events=("start", "end"))
        _, root = next(context)  # root element, cleared as we go

        cur_time = None
        ids: list[str] = []
        rows: list[tuple[float, float, float, float]] = []

        for event, elem in context:
            if event == "start" and elem.tag == "timestep":
                cur_time = float(elem.attrib["time"])
                ids, rows = [], []
            elif event == "end" and elem.tag == "vehicle" and cur_time is not None:
                a = elem.attrib
                ids.append(a["id"])
                rows.append((float(a["x"]), float(a["y"]),
                             float(a["speed"]), float(a["angle"])))
            elif event == "end" and elem.tag == "timestep":
                if t_min <= cur_time <= t_max and ids:
                    if kept % stride == 0:
                        arr = np.array(rows, dtype=float)
                        ang = np.deg2rad(arr[:, 3])
                        vel = np.stack(
                            [arr[:, 2] * np.sin(ang),
                             arr[:, 2] * np.cos(ang)], axis=1)
                        snapshots.append(Snapshot(
                            time=cur_time, ids=ids,
                            pos=arr[:, :2].copy(),
                            speed=arr[:, 2].copy(), vel=vel))
                    kept += 1
                root.clear()  # keep memory flat on large files
        return cls(snapshots)

    # ------------------------------------------------------------------ #
    def at(self, t: float) -> Snapshot:
        """Snapshot nearest to time t."""
        i = int(np.argmin(np.abs(self.times - t)))
        return self.snapshots[i]

    def __iter__(self):
        return iter(self.snapshots)

    def __len__(self) -> int:
        return len(self.snapshots)

    # ------------------------------------------------------------------ #
    def summary(self) -> dict:
        counts = [s.n for s in self.snapshots]
        speeds = np.concatenate([s.speed for s in self.snapshots])
        return {
            "timesteps": len(self.snapshots),
            "t_range_s": (float(self.times[0]), float(self.times[-1])),
            "vehicles_mean": float(np.mean(counts)),
            "vehicles_min": int(np.min(counts)),
            "vehicles_max": int(np.max(counts)),
            "speed_mean_kmh": float(np.mean(speeds) * 3.6),
            "speed_p5_kmh": float(np.percentile(speeds, 5) * 3.6),
            "speed_p95_kmh": float(np.percentile(speeds, 95) * 3.6),
        }
