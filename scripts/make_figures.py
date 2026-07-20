r"""
Phase-4 IEEE-COMST-style figure generation from data/campaign/results.csv
and training curves under data/train/.

v4: trimmed to non-redundant panels only.
  - figC_a_ablation REMOVED (its PDR-by-scheme content duplicates figB).
  - figC_energy is now ONE 2-panel figure: (a) forwarding energy
    (data+retx, urban) (b) control/beaconing energy (urban).
  - figD_intent is now ONE 2-panel figure: (a) urban hop-budget drops
    (b) highway hop-budget drops, log scale, with an IDENTICAL major/minor
    tick formatter forced on both panels (previously inconsistent).
    Panels showing class-priority PDR gap and delay were removed: both
    were near-null findings already visible, at higher resolution (all 5
    schemes, not just 2), in figB.
  - All figures now also saved as editable vector .svg, alongside .pdf
    and .png.

Output files (data/campaign/figs/):
  figA_convergence            (a) urban (b) highway -- PDR vs episode
  figB_urban / figB_highway   PDR + E2E delay vs density
  figC_energy                 (a) forwarding energy (b) control energy
  figD_intent                 (a) urban (b) highway hop-budget drops
"""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CAMP = ROOT / "data" / "campaign"
FIGS = CAMP / "figs"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 8, "axes.labelsize": 9, "axes.titlesize": 9,
    "legend.fontsize": 7.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.edgecolor": "black", "axes.linewidth": 0.8,
    "figure.facecolor": "white", "axes.facecolor": "white",
    "savefig.facecolor": "white", "axes.grid": True,
    "grid.alpha": 0.25, "grid.linewidth": 0.5,
    "errorbar.capsize": 2.5, "lines.markersize": 4.5,
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
})

COL = {"GEO": "#000000", "CA-H": "#E69F00", "SAC-B": "#56B4E9",
       "ACAR-I1": "#009E73", "ACAR-I2": "#CC79A7"}
MARK = {"GEO": "s", "CA-H": "^", "SAC-B": "v", "ACAR-I1": "o",
        "ACAR-I2": "D"}
SCHEMES = ["GEO", "SAC-B", "CA-H", "ACAR-I1", "ACAR-I2"]
REF_DENSITY = {"urban": 90, "highway": 60}
CTRL_COLOR = "#4C72B0"


def panel_label(ax, text):
    ax.text(-0.16, 1.06, text, transform=ax.transAxes, fontsize=10,
            fontweight="bold", va="top", ha="left")


def savefig(fig, name):
    for ext in ("png", "pdf", "svg"):
        fig.savefig(FIGS / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def yrange(vals, pad=0.06, lo_round=0.05):
    lo = max(0.0, np.floor((min(vals) - pad) / lo_round) * lo_round)
    hi = min(1.0, np.ceil((max(vals) + pad) / lo_round) * lo_round)
    return lo, hi


def force_log_ticks(ax):
    """Identical major/minor tick style on every log-scale axis, so two
    panels with different data ranges still render with the same tick
    density and label format (e.g., always 10^n, never a mix of 10^n and
    k x 10^n across panels)."""
    ax.yaxis.set_major_locator(mticker.LogLocator(base=10.0))
    ax.yaxis.set_major_formatter(mticker.LogFormatterSciNotation(base=10.0))
    ax.yaxis.set_minor_locator(
        mticker.LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1))
    ax.yaxis.set_minor_formatter(mticker.NullFormatter())


# --------------------------------------------------------------------------- #
def load_rows():
    with open(CAMP / "results.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in r:
            if k not in ("scenario", "scheme"):
                r[k] = float(r[k])
    return rows


def agg(rows, scenario, scheme, density, field):
    v = np.array([r[field] for r in rows
                  if r["scenario"] == scenario and r["scheme"] == scheme
                  and int(r["density"]) == density])
    if len(v) == 0:
        return np.nan, np.nan, 0
    ci = 1.96 * v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0.0
    return float(v.mean()), float(ci), len(v)


# --------------------------------------------------------------------------- #
def fig_convergence():
    """Episode PDR (not raw reward -- see caption/analysis) vs. episode,
    for ACAR-I1, ACAR-I2, and channel-blind SAC-B."""
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.7))
    for ax, scenario, tag in [(axes[0], "urban", "(a)"),
                             (axes[1], "highway", "(b)")]:
        for scheme, tagpat, color in [
                ("ACAR-I1", f"{scenario}_acar_I1_seed*", COL["ACAR-I1"]),
                ("ACAR-I2", f"{scenario}_acar_I2_seed*", COL["ACAR-I2"]),
                ("SAC-B", f"{scenario}_blind_seed*", COL["SAC-B"])]:
            curves = []
            for d in sorted((ROOT / "data" / "train").glob(tagpat)):
                cf = d / "curve.csv"
                if cf.exists():
                    with open(cf, newline="") as f:
                        curves.append([float(r["pdr"])
                                       for r in csv.DictReader(f)])
            if not curves:
                continue
            L = min(map(len, curves))
            arr = np.array([c[:L] for c in curves])
            mu = arr.mean(0)
            ci = 1.96 * arr.std(0, ddof=1) / np.sqrt(arr.shape[0])
            ep = np.arange(L)
            ax.plot(ep, mu, color=color, lw=1.6, label=scheme)
            ax.fill_between(ep, mu - ci, mu + ci, color=color, alpha=0.2,
                            linewidth=0)
        ax.set_xlabel("Training episode")
        ax.set_ylabel("Episode packet delivery ratio")
        ax.set_ylim(0.0, 1.0)
        panel_label(ax, tag)
    axes[0].legend(frameon=False, loc="lower right")
    fig.tight_layout()
    savefig(fig, "figA_convergence")


def fig_pdr_scenario(rows, scenario):
    """(a) Safety-message PDR  (b) Mean end-to-end delay [ms]."""
    densities = sorted({int(r["density"]) for r in rows
                        if r["scenario"] == scenario})
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.9))

    ax = axes[0]
    pdr_vals = [agg(rows, scenario, s_, n, "pdr_safety")[0]
               for s_ in SCHEMES for n in densities]
    lo, hi = yrange([v for v in pdr_vals if not np.isnan(v)])
    for scheme in SCHEMES:
        mu = [agg(rows, scenario, scheme, n, "pdr_safety")[0] for n in densities]
        ci = [agg(rows, scenario, scheme, n, "pdr_safety")[1] for n in densities]
        ax.errorbar(densities, mu, yerr=ci, color=COL[scheme],
                    marker=MARK[scheme], lw=1.3, label=scheme)
    ax.set_xticks(densities); ax.set_xlim(densities[0] - 3, densities[-1] + 3)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("Number of vehicles")
    ax.set_ylabel("Safety-message PDR")
    panel_label(ax, "(a)")

    ax = axes[1]
    d_vals = [agg(rows, scenario, s_, n, "mean_delay_ms")[0]
             for s_ in SCHEMES for n in densities]
    d_vals = [v for v in d_vals if not np.isnan(v)]
    dlo, dhi = min(d_vals) - 1.0, max(d_vals) + 1.0
    for scheme in SCHEMES:
        mu = [agg(rows, scenario, scheme, n, "mean_delay_ms")[0] for n in densities]
        ci = [agg(rows, scenario, scheme, n, "mean_delay_ms")[1] for n in densities]
        ax.errorbar(densities, mu, yerr=ci, color=COL[scheme],
                    marker=MARK[scheme], lw=1.3, label=scheme)
    ax.set_xticks(densities); ax.set_xlim(densities[0] - 3, densities[-1] + 3)
    ax.set_ylim(dlo, dhi)
    ax.set_xlabel("Number of vehicles")
    ax.set_ylabel("Mean E2E delay [ms]")
    panel_label(ax, "(b)")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=False,
              bbox_to_anchor=(0.5, 1.08), fontsize=7.5)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    savefig(fig, f"figB_{scenario}")


def fig_energy(rows):
    """(a) forwarding energy (data+retx, scheme-dependent, urban)
       (b) control/beaconing energy (scenario-fixed, amortized, urban)"""
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.9))

    ax = axes[0]
    bot = np.zeros(len(SCHEMES))
    for comp, color, lab in [("e_data_j", "#0072B2", "initial transmission"),
                             ("e_retx_j", "#D55E00", "retransmission")]:
        vals = []
        for s_ in SCHEMES:
            e, _, _ = agg(rows, "urban", s_, REF_DENSITY["urban"], comp)
            pdr, _, _ = agg(rows, "urban", s_, REF_DENSITY["urban"],
                            "pdr_total")
            gen, _, _ = agg(rows, "urban", s_, REF_DENSITY["urban"],
                            "generated")
            vals.append(e * 1e3 / max(pdr * gen, 1.0))
        ax.bar(SCHEMES, vals, bottom=bot, color=color, edgecolor="black",
              linewidth=0.4, label=lab)
        bot += np.array(vals)
    ax.set_ylabel("Forwarding energy per\ndelivered packet [mJ]")
    ax.tick_params(axis="x", rotation=20, labelsize=7.5)
    ax.legend(frameon=False, fontsize=7)
    panel_label(ax, "(a)")

    ax = axes[1]
    vals = []
    for s_ in SCHEMES:
        ec, _, _ = agg(rows, "urban", s_, REF_DENSITY["urban"], "e_ctrl_j")
        pdr, _, _ = agg(rows, "urban", s_, REF_DENSITY["urban"],
                        "pdr_total")
        gen, _, _ = agg(rows, "urban", s_, REF_DENSITY["urban"],
                        "generated")
        vals.append(ec * 1e3 / max(pdr * gen, 1.0))
    ax.bar(SCHEMES, vals, color=CTRL_COLOR, edgecolor="black", linewidth=0.4)
    ax.set_ylabel("Beaconing (control) energy per\ndelivered packet [mJ]")
    ax.tick_params(axis="x", rotation=20, labelsize=7.5)
    panel_label(ax, "(b)")

    fig.tight_layout()
    savefig(fig, "figC_energy")


def fig_intent(rows):
    """(a) urban (b) highway hop-budget drops vs density, I1 vs I2,
    log scale, identical tick formatting forced on both panels."""
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.9))
    pair = ["ACAR-I1", "ACAR-I2"]
    for ax, scenario, tag in [(axes[0], "urban", "(a)"),
                             (axes[1], "highway", "(b)")]:
        densities = sorted({int(r["density"]) for r in rows
                            if r["scenario"] == scenario})
        for s_ in pair:
            vals = [agg(rows, scenario, s_, n, "drop_hop")[0]
                   for n in densities]
            hmax = "6" if s_ == "ACAR-I1" else "8"
            ax.plot(densities, np.maximum(vals, 0.5), color=COL[s_],
                   marker=MARK[s_], lw=1.5,
                   label=f"{s_} ($H_{{max}}$={hmax})")
        ax.set_yscale("log")
        force_log_ticks(ax)
        ax.set_ylim(1, 1000)
        ax.set_xlabel("Number of vehicles")
        ax.set_ylabel("Hop-budget drops per run")
        ax.set_xticks(densities)
        panel_label(ax, tag)
    axes[0].legend(frameon=False, fontsize=7, loc="upper left")
    fig.tight_layout()
    savefig(fig, "figD_intent")


def print_table(rows):
    print("\nAGGREGATE (mean over eval runs, +/- 95% CI):")
    for scenario in ["urban", "highway"]:
        densities = sorted({int(r["density"]) for r in rows
                            if r["scenario"] == scenario})
        for n in densities:
            print(f"-- {scenario}, n={n}")
            for s_ in SCHEMES:
                m, c_, cnt = agg(rows, scenario, s_, n, "pdr_safety")
                d, dc, _ = agg(rows, scenario, s_, n, "mean_delay_ms")
                e, ec, _ = agg(rows, scenario, s_, n, "energy_per_dlv_mj")
                if cnt:
                    print(f"   {s_:8s} pdr {m:.3f}+-{c_:.3f} | "
                          f"delay {d:5.1f}+-{dc:4.1f} ms | "
                          f"e/dlv {e:.2f}+-{ec:.2f} mJ | runs {cnt}")


def main():
    FIGS.mkdir(parents=True, exist_ok=True)
    rows = load_rows()
    fig_convergence()
    fig_pdr_scenario(rows, "urban")
    fig_pdr_scenario(rows, "highway")
    fig_energy(rows)
    fig_intent(rows)
    print_table(rows)
    print(f"\nfigures -> {FIGS}")


if __name__ == "__main__":
    main()
