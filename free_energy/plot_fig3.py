#!/usr/bin/env python
"""Generate Auto-MartiniM3 Figure 3 A & B style benchmark plots.

Reproduces the visual style of Figure 3A and 3B from Szczuka et al., JCTC 2026:
  - Panel A: SMartini CG SASA (nm²) vs. All-Atom SASA (nm²)
  - Panel B: SMartini Octanol–Water transfer free energy ΔG (kJ/mol) vs. Experimental ΔG (kJ/mol)
             using the Martini partitioning sign convention:
             ΔG_{O->W} = ΔG_solv(W) - ΔG_solv(O) = +RT ln(10) * logP_OW
             (positive for hydrophobic/lipophilic compounds, matching Figure 3B).

Reads ``sasa_summary.csv`` and ``fe_summary.csv`` from ``<work_dir>/results/``
and writes:
  - ``plots/fig3_sasa_fe.png``      (combined 2-panel A & B figure)
  - ``plots/fig3A_sasa.png``        (standalone Panel A)
  - ``plots/fig3B_fe_octanol.png``  (standalone Panel B)

Usage:
    mamba activate smartini
    python free_energy/plot_fig3.py [--estimator mbar|bar|ti] [--label-outliers 5]
"""

from __future__ import annotations

import argparse
import csv
import logging
import math
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from free_energy.fe_config import load_config

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s", force=True)
logger = logging.getLogger("metrics.fig3")

PURPLE = "#7b68be"       # Auto-MartiniM3 Octanol-Water / SASA purple
DARK_PURPLE = "#5a46a0"


def _load_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with open(path, "r", newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _style_square_axes(ax: Any, lo: float, hi: float) -> None:
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal", adjustable="box")
    ax.tick_params(direction="in", top=True, right=True, length=4, labelsize=9.5)
    for spine in ax.spines.values():
        spine.set_linewidth(0.9)


def draw_panel_a_sasa(
    ax: Any,
    sasa_rows: list[dict[str, str]],
    label_outliers: int = 5,
    show_fit: bool = False,
) -> None:
    if not sasa_rows:
        ax.text(0.5, 0.5, "No SASA data yet\n(run calc_sasa.py)", ha="center", va="center", transform=ax.transAxes)
        ax.set_xlabel("All Atom SASA (nm²)", fontsize=10.5, fontweight="bold")
        ax.set_ylabel("SMartini SASA (nm²)", fontsize=10.5, fontweight="bold")
        return

    aa = np.array([float(r["aa_sasa_mean"]) for r in sasa_rows], dtype=float)
    cg = np.array([float(r["cg_sasa_mean"]) for r in sasa_rows], dtype=float)
    ids = [r["mol_id"] for r in sasa_rows]

    lo = max(0.0, math.floor(min(float(aa.min()), float(cg.min())) - 0.5))
    hi = math.ceil(max(float(aa.max()), float(cg.max())) + 0.5)

    # Dashed y = x identity line
    ax.plot([lo, hi], [lo, hi], color="black", linestyle=(0, (2, 2)), linewidth=1.1, zorder=1)

    diff = cg - aa
    mae = float(np.mean(np.abs(diff)))
    if len(aa) >= 2 and np.std(aa) > 0 and np.std(cg) > 0:
        r_val = float(np.asarray(stats.pearsonr(aa, cg)[0]))
        r2 = r_val ** 2
        lbl = f"SMartini (R²={r2:.2f}, MAE={mae:.2f} nm²)"
    else:
        lbl = f"SMartini (n={len(aa)}, MAE={mae:.2f} nm²)"

    ax.scatter(
        aa, cg, s=26, color=PURPLE, alpha=0.88, edgecolors="white", linewidths=0.35,
        label=lbl, zorder=3,
    )

    if show_fit and len(aa) >= 2 and np.std(aa) > 0:
        slope, intercept = np.polyfit(aa, cg, 1)
        xs = np.linspace(float(aa.min()), float(aa.max()), 50)
        ax.plot(xs, slope * xs + intercept, color=DARK_PURPLE, linewidth=1.3, zorder=2)

    # Label top-K largest absolute SASA outliers (as in Auto-MartiniM3 Fig. 3A)
    if label_outliers > 0 and len(aa) > 1:
        order = np.argsort(np.abs(diff))[::-1][: min(label_outliers, len(aa))]
        for idx in order:
            if abs(diff[idx]) < 0.25:
                continue
            dx = 0.015 * (hi - lo)
            dy = -0.020 * (hi - lo) if diff[idx] < 0 else 0.015 * (hi - lo)
            ax.text(
                aa[idx] + dx, cg[idx] + dy, ids[idx],
                fontsize=7.2, color=DARK_PURPLE, alpha=0.95,
            )

    _style_square_axes(ax, lo, hi)
    ax.set_xlabel("All Atom SASA (nm²)", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("SMartini SASA (nm²)", fontsize=10.5, fontweight="bold")
    ax.legend(loc="upper left", frameon=False, fontsize=8.0, handletextpad=0.3)


def draw_panel_b_fe(
    ax: Any,
    fe_rows: list[dict[str, str]],
    estimator: str = "mbar",
    show_errbars: bool = False,
) -> None:
    if not fe_rows:
        ax.text(0.5, 0.5, "No FE data yet\n(run 4_analyze_fe.py)", ha="center", va="center", transform=ax.transAxes)
        ax.set_xlabel("Experimental ΔG (kJ/mol)", fontsize=10.5, fontweight="bold")
        ax.set_ylabel("SMartini ΔG (kJ/mol)", fontsize=10.5, fontweight="bold")
        return

    # Support both updated fe_summary.csv (exp_dg_ow / dg_ow_<est>) and older schema (exp_logp / dg_wo_<est>)
    rt_ln10 = 8.314462618e-3 * 300.0 * np.log(10.0)
    exp_dg_list: list[float] = []
    calc_dg_list: list[float] = []
    err_dg_list: list[float] = []
    for r in fe_rows:
        if "exp_dg_ow" in r and r["exp_dg_ow"] != "":
            exp_val = float(r["exp_dg_ow"])
        else:
            exp_val = float(r["exp_logp"]) * rt_ln10

        ow_col = f"dg_ow_{estimator}"
        wo_col = f"dg_wo_{estimator}"
        err_col = f"dg_ow_{estimator}_err" if f"dg_ow_{estimator}_err" in r else f"dg_wo_{estimator}_err"
        if ow_col in r and r[ow_col] != "":
            calc_val = float(r[ow_col])
        else:
            # dg_ow = -dg_wo
            calc_val = -float(r[wo_col])
        err_val = float(r[err_col]) if err_col in r and r[err_col] != "" else 0.0

        exp_dg_list.append(exp_val)
        calc_dg_list.append(calc_val)
        err_dg_list.append(err_val)

    exp_dg = np.asarray(exp_dg_list, dtype=float)
    calc_dg = np.asarray(calc_dg_list, dtype=float)
    err_dg = np.asarray(err_dg_list, dtype=float)

    lo = min(-25.0, float(min(exp_dg.min(), calc_dg.min())) - 5.0)
    hi = max(35.0, float(max(exp_dg.max(), calc_dg.max())) + 5.0)
    # Tighten nicely when plotting only a small range while keeping crisp bounds
    if len(exp_dg) >= 3:
        lo = math.floor((min(float(exp_dg.min()), float(calc_dg.min())) - 5.0) / 5.0) * 5.0
        hi = math.ceil((max(float(exp_dg.max()), float(calc_dg.max())) + 5.0) / 5.0) * 5.0

    # Dashed y = x identity line
    ax.plot([lo, hi], [lo, hi], color="black", linestyle=(0, (2, 2)), linewidth=1.1, zorder=1)

    mae = float(np.mean(np.abs(calc_dg - exp_dg)))
    if len(exp_dg) >= 2 and np.std(exp_dg) > 0 and np.std(calc_dg) > 0:
        r_val = float(np.asarray(stats.pearsonr(exp_dg, calc_dg)[0]))
        r2 = r_val ** 2
        lbl = f"Octanol-Water (R²={r2:.2f}, MAE={mae:.2f})"
    else:
        lbl = f"Octanol-Water (n={len(exp_dg)}, MAE={mae:.2f})"

    if show_errbars:
        ax.errorbar(
            exp_dg, calc_dg, yerr=err_dg, fmt="o", ms=5.0, capsize=2.0,
            color=PURPLE, ecolor=PURPLE, elinewidth=0.9, alpha=0.88,
            label=lbl, zorder=3,
        )
    else:
        ax.scatter(
            exp_dg, calc_dg, s=26, color=PURPLE, alpha=0.88,
            edgecolors="white", linewidths=0.35, label=lbl, zorder=3,
        )

    # Solid linear regression trend line (matches Fig. 3B)
    if len(exp_dg) >= 2 and np.std(exp_dg) > 0:
        slope, intercept = np.polyfit(exp_dg, calc_dg, 1)
        xs = np.linspace(float(exp_dg.min()), float(exp_dg.max()), 50)
        ax.plot(xs, slope * xs + intercept, color=DARK_PURPLE, linewidth=1.4, zorder=2)

    _style_square_axes(ax, lo, hi)
    ax.set_xlabel("Experimental ΔG (kJ/mol)", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("SMartini ΔG (kJ/mol)", fontsize=10.5, fontweight="bold")
    ax.legend(loc="upper left", frameon=False, fontsize=8.0, handletextpad=0.3)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Auto-MartiniM3 Figure 3 A (SASA) & B (Octanol-Water ΔG).")
    parser.add_argument("--config", type=str, default=None, help="Path to free_energy/config.yaml")
    parser.add_argument("--sasa-csv", type=str, default=None, help="Override sasa_summary.csv path")
    parser.add_argument("--fe-csv", type=str, default=None, help="Override fe_summary.csv path")
    parser.add_argument("--estimator", choices=["mbar", "bar", "ti"], default="mbar")
    parser.add_argument("--label-outliers", type=int, default=5, help="Number of largest SASA outliers to label (default: 5)")
    parser.add_argument("--errbars", action="store_true", help="Show uncertainty error bars on Panel B")
    parser.add_argument("--out-dir", type=str, default=None, help="Override output plots directory")
    args = parser.parse_args()

    cfg = load_config(args.config)
    sasa_csv = Path(args.sasa_csv) if args.sasa_csv else (cfg.results_dir / "sasa_summary.csv")
    fe_csv = Path(args.fe_csv) if args.fe_csv else (cfg.results_dir / "fe_summary.csv")
    plots_dir = Path(args.out_dir) if args.out_dir else (cfg.results_dir / "plots")
    plots_dir.mkdir(parents=True, exist_ok=True)

    sasa_rows = _load_csv_rows(sasa_csv)
    fe_rows = _load_csv_rows(fe_csv)

    # Combined 2-panel Figure 3 A & B
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(9.2, 4.3), dpi=200)
    draw_panel_a_sasa(ax_a, sasa_rows, label_outliers=args.label_outliers)
    draw_panel_b_fe(ax_b, fe_rows, estimator=args.estimator, show_errbars=args.errbars)

    ax_a.text(-0.14, 1.04, "A", transform=ax_a.transAxes, fontsize=18, fontweight="bold", va="bottom", ha="left")
    ax_b.text(-0.14, 1.04, "B", transform=ax_b.transAxes, fontsize=18, fontweight="bold", va="bottom", ha="left")

    fig.tight_layout(w_pad=2.5)
    out_combined = plots_dir / "fig3_sasa_fe.png"
    fig.savefig(out_combined, bbox_inches="tight")
    plt.close(fig)
    logger.info("Wrote combined Figure 3 A & B -> %s", out_combined)

    # Standalone Panel A
    fig_a, ax_sa = plt.subplots(figsize=(4.6, 4.4), dpi=200)
    draw_panel_a_sasa(ax_sa, sasa_rows, label_outliers=args.label_outliers)
    fig_a.tight_layout()
    fig_a.savefig(plots_dir / "fig3A_sasa.png", bbox_inches="tight")
    plt.close(fig_a)

    # Standalone Panel B
    fig_b, ax_sb = plt.subplots(figsize=(4.6, 4.4), dpi=200)
    draw_panel_b_fe(ax_sb, fe_rows, estimator=args.estimator, show_errbars=args.errbars)
    fig_b.tight_layout()
    fig_b.savefig(plots_dir / "fig3B_fe_octanol.png", bbox_inches="tight")
    plt.close(fig_b)
    logger.info("Wrote standalone panels -> %s, %s", plots_dir / "fig3A_sasa.png", plots_dir / "fig3B_fe_octanol.png")


if __name__ == "__main__":
    main()
