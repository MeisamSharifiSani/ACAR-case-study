"""
Phase-1 sanity check #1: SINR vs distance on real SUMO traces.

Usage (from repo root):
    python scripts\\sanity_channel.py --scenario urban   --trace data\\traces\\urban_n60_seed42\\trace.fcd.xml
    python scripts\\sanity_channel.py --scenario highway --trace data\\traces\\highway_n40_seed42\\trace.fcd.xml

For sampled snapshots it computes, for every vehicle pair within max_range:
    Prx = Ptx - PL(d) - S(midpoint) + 10 log10(g_fading)
    SINR = Prx / (noise + aggregate interference from concurrent txs)
where a random subset of vehicles (activity factor 0.1, NR-V2X Mode 2
resource sharing at system level) transmits concurrently.

Outputs:
    data/sanity/<scenario>_sinr_vs_distance.png
    printed summary block (paste back for review)
"""

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from channel import models as M                     # noqa: E402
from channel.pathloss import make_pathloss          # noqa: E402
from channel.shadowing import ShadowingField        # noqa: E402
from mobility.trace_loader import FCDTrace          # noqa: E402

ACTIVITY = 0.10          # fraction of vehicles transmitting concurrently
N_SNAPSHOTS = 60         # snapshots sampled across the analysis window
LOS_BLOCK_S = 1.0        # LoS state re-drawn once per second per link


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", choices=["urban", "highway"], required=True)
    ap.add_argument("--trace", required=True)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    cfg = yaml.safe_load(open(root / "configs" / f"{args.scenario}.yaml",
                              encoding="utf-8"))
    ch, ac, mo = cfg["channel"], cfg["access"], cfg["mobility"]

    pl_fn = make_pathloss(ch)
    fade_fn = M.make_fading(ch)
    shadow = ShadowingField(ch["shadowing"]["sigma_db"],
                            ch["shadowing"]["decorrelation_distance_m"],
                            seed=args.seed)
    # NLoS excess loss applied when a link is NLoS under a LoS-referenced
    # model (two-ray highway); the urban dual-slope already embeds the
    # LoS->NLoS transition in its far slope, so no excess is added there.
    nlos_excess_db = 0.0 if ch["path_loss"]["model"] == "dual_slope" else 12.0

    rng = np.random.default_rng(args.seed)
    tr = FCDTrace.from_file(args.trace, t_min=mo["warmup_s"])
    times = np.linspace(tr.times[0], tr.times[-1], N_SNAPSHOTS)

    dist_all, sinr_all, los_all = [], [], []
    for t in times:
        s = tr.at(t)
        n = s.n
        if n < 2:
            continue
        tx_active = rng.random(n) < ACTIVITY
        n_sub = int(ac.get("n_subchannels", 1))
        subch = rng.integers(0, n_sub, n)   # Mode-2 resource selection
        block = int(t // LOS_BLOCK_S)
        # pairwise distances
        diff = s.pos[:, None, :] - s.pos[None, :, :]
        d = np.sqrt((diff ** 2).sum(-1))
        for i in range(n):
            for j in range(n):
                if i == j or d[i, j] > ac["max_range_m"]:
                    continue
                los = M.los_state(s.ids[i], s.ids[j], block,
                                  ch["los"]["p_los"], args.seed)
                pl = float(pl_fn(np.array([d[i, j]]))[0])
                if not los:
                    pl += nlos_excess_db
                sh = float(shadow.link_value(s.pos[i], s.pos[j]))
                g = float(fade_fn(1, rng)[0])
                prx = ac["tx_power_dbm"] - pl - sh + 10 * np.log10(g)
                # aggregate interference at receiver j from other actives
                i_mw = 0.0
                for k in range(n):
                    if (k in (i, j) or not tx_active[k]
                            or subch[k] != subch[i] or d[k, j] < 1.0):
                        continue   # only co-subchannel transmitters interfere
                    plk = float(pl_fn(np.array([d[k, j]]))[0])
                    gk = float(fade_fn(1, rng)[0])
                    i_mw += 10 ** ((ac["tx_power_dbm"] - plk
                                    + 10 * np.log10(gk)) / 10.0)
                i_dbm = 10 * np.log10(i_mw) if i_mw > 0 else None
                sv = float(M.sinr_db(np.array([prx]),
                                     None if i_dbm is None
                                     else np.array([i_dbm]),
                                     ac["bandwidth_hz"],
                                     ac["noise_figure_db"])[0])
                dist_all.append(d[i, j]); sinr_all.append(sv)
                los_all.append(los)

    dist = np.array(dist_all); sinr = np.array(sinr_all)
    los = np.array(los_all)
    thr = M.MCS_TABLE[0][0]

    # ---- plot -----------------------------------------------------------
    outdir = root / "data" / "sanity"
    outdir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axes[0]
    ax.scatter(dist[los], sinr[los], s=3, alpha=0.25, label="LoS")
    ax.scatter(dist[~los], sinr[~los], s=3, alpha=0.25, label="NLoS")
    bins = np.linspace(0, dist.max(), 18)
    mid = 0.5 * (bins[1:] + bins[:-1])
    med = [np.median(sinr[(dist >= a) & (dist < b)])
           if ((dist >= a) & (dist < b)).any() else np.nan
           for a, b in zip(bins[:-1], bins[1:])]
    ax.plot(mid, med, "k-", lw=2, label="median")
    ax.axhline(thr, color="r", ls="--", lw=1, label=f"MCS0 thr {thr} dB")
    ax.set_xlabel("distance [m]"); ax.set_ylabel("SINR [dB]")
    ax.set_title(f"{args.scenario}: SINR vs distance"); ax.legend()

    ax = axes[1]
    out = [np.mean(sinr[(dist >= a) & (dist < b)] < thr)
           if ((dist >= a) & (dist < b)).any() else np.nan
           for a, b in zip(bins[:-1], bins[1:])]
    ax.plot(mid, out, "o-")
    ax.set_xlabel("distance [m]"); ax.set_ylabel("outage probability")
    ax.set_ylim(-0.02, 1.02); ax.set_title("outage vs distance")
    fig.tight_layout()
    png = outdir / f"{args.scenario}_sinr_vs_distance.png"
    fig.savefig(png, dpi=140)

    # ---- summary --------------------------------------------------------
    print("=" * 62)
    print(f"CHANNEL SANITY  ({args.scenario})   links={len(dist)}")
    print(f"  LoS fraction          : {los.mean():.3f} "
          f"(target {ch['los']['p_los']:.2f})")
    for lo, hi in [(0, 100), (100, 200), (200, 350), (350, 500)]:
        m_ = (dist >= lo) & (dist < hi)
        if m_.any():
            print(f"  d {lo:3d}-{hi:3d} m: median SINR "
                  f"{np.median(sinr[m_]):7.2f} dB | outage "
                  f"{np.mean(sinr[m_] < thr):.3f} | n={m_.sum()}")
    print(f"  plot -> {png}")
    print("=" * 62)


if __name__ == "__main__":
    main()
