#!/usr/bin/env python
"""Generate publication-ready SMartini benchmark overview plots (Panels A, B, C).

Reproduces the Auto-MartiniM3 Figure 3A/3B visual style and adds Panel C for
bonded-parameter accuracy:
  - Panel A: SMartini CG SASA (nm²) vs. All-Atom SASA (nm²)
  - Panel B: SMartini Octanol–Water transfer free energy ΔG (kJ/mol) vs. Experimental ΔG (kJ/mol)
             (ΔG_{O->W} = ΔG_solv(W) - ΔG_solv(O) = +RT ln(10) * logP_OW)
  - Panel C: Bonded fitting Wasserstein distance (W₁) distributions for
             Bonds, Angles, and Dihedrals (violin + IQR/median + strip points).

Reads ``sasa_summary.csv``, ``fe_summary.csv``, and ``wasserstein_terms.csv``
(or ``wasserstein_summary.csv`` with ``--per-molecule``) from ``<work_dir>/``
and writes:
  - ``<work_dir>/metrics_overview.png``      (combined 3-panel A, B, C figure)
  - ``<work_dir>/plots/metrics_A_sasa.png``        (standalone Panel A)
  - ``<work_dir>/plots/metrics_B_fe_octanol.png``  (standalone Panel B)
  - ``<work_dir>/plots/metrics_C_wasserstein.png`` (standalone Panel C)

Usage:
    mamba activate smartini
    python metrics/plot_metrics.py [-w WORK_DIR | --all] [--estimator mbar|bar|ti] [--label-outliers 5] [--per-molecule]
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

from metrics.fe_config import FE_DIR, apply_work_dir_override, discover_work_dirs, load_config

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s", force=True)
logger = logging.getLogger("metrics.plot")

PURPLE = "#7b68be"       # Auto-MartiniM3 Octanol-Water / SASA purple
DARK_PURPLE = "#5a46a0"
VIOLIN_COLORS = ["#6b58b5", "#8a76cc", "#a594dc"]


def _load_csv_rows(path: Path, dataset: str = "") -> list[dict[str, str]]:
    if not path.exists():
        return []
    with open(path, "r", newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if dataset:
        for r in rows:
            r["_dataset"] = dataset
    return rows


def _resolve_metrics_csv(work_dir: Path, filename: str) -> Path:
    in_csv = work_dir / "csv" / filename
    if in_csv.exists():
        return in_csv
    return work_dir / filename


def _load_combined_csv_rows(work_dirs: list[Path], filename: str) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for wd in work_dirs:
        rows.extend(_load_csv_rows(_resolve_metrics_csv(wd, filename), dataset=wd.name))
    return rows


def _style_axes(ax: Any) -> None:
    ax.tick_params(direction="in", top=True, right=True, length=4, labelsize=9.5)
    for spine in ax.spines.values():
        spine.set_linewidth(0.9)


def _style_square_axes(ax: Any, lo: float, hi: float) -> None:
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal", adjustable="box")
    _style_axes(ax)


def draw_panel_a_sasa(
    ax: Any,
    sasa_rows: list[dict[str, str]],
    label_outliers: int = 0,
    show_fit: bool = False,
) -> None:
    if not sasa_rows:
        ax.text(0.5, 0.5, "No SASA data yet\n(run calc_sasa.py)", ha="center", va="center", transform=ax.transAxes)
        ax.set_xlabel("All Atom SASA (nm²)", fontsize=10.5, fontweight="bold")
        ax.set_ylabel("SMartini SASA (nm²)", fontsize=10.5, fontweight="bold")
        _style_axes(ax)
        return

    aa = np.array([float(r["aa_sasa_mean"]) for r in sasa_rows], dtype=float)
    cg = np.array([float(r["cg_sasa_mean"]) for r in sasa_rows], dtype=float)
    datasets = {r.get("_dataset", "") for r in sasa_rows if r.get("_dataset")}
    multi_ds = len(datasets) > 1
    ids = [
        f"{r['_dataset']}:{r['mol_id']}" if (multi_ds and r.get("_dataset")) else r["mol_id"]
        for r in sasa_rows
    ]

    lo = max(0.0, math.floor(min(float(aa.min()), float(cg.min())) - 0.5))
    hi = math.ceil(max(float(aa.max()), float(cg.max())) + 0.5)

    ax.plot([lo, hi], [lo, hi], color="black", linestyle=(0, (2, 2)), linewidth=1.1, zorder=1)

    diff = cg - aa
    mae = float(np.mean(np.abs(diff)))
    if len(aa) >= 2 and np.std(aa) > 0 and np.std(cg) > 0:
        r_val = float(np.asarray(stats.pearsonr(aa, cg)[0]))
        r2 = r_val ** 2
        lbl = f"SMartini (n={len(aa)}, R²={r2:.2f}, MAE={mae:.2f} nm²)"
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
        _style_axes(ax)
        return

    rt_ln10 = 8.314462618e-3 * 300.0 * np.log(10.0)
    exp_dg_list: list[float] = []
    calc_dg_list: list[float] = []
    err_dg_list: list[float] = []
    for r in fe_rows:
        if "exp_dg_ow" in r and r["exp_dg_ow"] != "":
            exp_val = float(r["exp_dg_ow"])
        elif r.get("exp_logp") not in (None, ""):
            exp_val = float(r["exp_logp"]) * rt_ln10
        else:
            continue

        ow_col = f"dg_ow_{estimator}"
        wo_col = f"dg_wo_{estimator}"
        if "dg_ow" in r and r["dg_ow"] != "":
            calc_val = float(r["dg_ow"])
            err_val = float(r["dg_ow_err"]) if r.get("dg_ow_err") else 0.0
        elif ow_col in r and r[ow_col] != "":
            calc_val = float(r[ow_col])
            err_col = f"dg_ow_{estimator}_err"
            err_val = float(r[err_col]) if err_col in r and r[err_col] != "" else 0.0
        else:
            calc_val = -float(r[wo_col])
            err_col = f"dg_wo_{estimator}_err"
            err_val = float(r[err_col]) if err_col in r and r[err_col] != "" else 0.0

        exp_dg_list.append(exp_val)
        calc_dg_list.append(calc_val)
        err_dg_list.append(err_val)

    exp_dg = np.asarray(exp_dg_list, dtype=float)
    calc_dg = np.asarray(calc_dg_list, dtype=float)
    err_dg = np.asarray(err_dg_list, dtype=float)

    lo = min(-25.0, float(min(exp_dg.min(), calc_dg.min())) - 5.0)
    hi = max(35.0, float(max(exp_dg.max(), calc_dg.max())) + 5.0)
    if len(exp_dg) >= 3:
        lo = math.floor((min(float(exp_dg.min()), float(calc_dg.min())) - 5.0) / 5.0) * 5.0
        hi = math.ceil((max(float(exp_dg.max()), float(calc_dg.max())) + 5.0) / 5.0) * 5.0

    ax.plot([lo, hi], [lo, hi], color="black", linestyle=(0, (2, 2)), linewidth=1.1, zorder=1)

    mae = float(np.mean(np.abs(calc_dg - exp_dg)))
    if len(exp_dg) >= 2 and np.std(exp_dg) > 0 and np.std(calc_dg) > 0:
        r_val = float(np.asarray(stats.pearsonr(exp_dg, calc_dg)[0]))
        r2 = r_val ** 2
        lbl = f"Octanol-Water (n={len(exp_dg)}, R²={r2:.2f}, MAE={mae:.2f})"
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

    if len(exp_dg) >= 2 and np.std(exp_dg) > 0:
        slope, intercept = np.polyfit(exp_dg, calc_dg, 1)
        xs = np.linspace(float(exp_dg.min()), float(exp_dg.max()), 50)
        ax.plot(xs, slope * xs + intercept, color=DARK_PURPLE, linewidth=1.4, zorder=2)

    _style_square_axes(ax, lo, hi)
    ax.set_xlabel("Experimental ΔG (kJ/mol)", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("SMartini ΔG (kJ/mol)", fontsize=10.5, fontweight="bold")
    ax.legend(loc="upper left", frameon=False, fontsize=8.0, handletextpad=0.3)


def draw_panel_c_wasserstein(
    ax: Any,
    wass_term_rows: list[dict[str, str]],
    wass_sum_rows: list[dict[str, str]],
    per_molecule: bool = False,
    cutoff: float | None = None,
) -> None:
    """Violin + IQR/median + strip plot of bonded Wasserstein distances (Bonds/Angles/Dihedrals)."""
    groups: dict[str, list[float]] = {"Bonds": [], "Angles": [], "Dihedrals": []}
    mol_ids_seen: set[tuple[str, str]] = set()

    if not per_molecule and wass_term_rows:
        for r in wass_term_rows:
            tt = r.get("term_type", "")
            val_str = r.get("wasserstein", "")
            if not val_str:
                continue
            val = float(val_str)
            if math.isnan(val):
                continue
            mol_key = (r.get("_dataset", ""), r.get("mol_id", ""))
            if tt == "bond":
                groups["Bonds"].append(val)
                if mol_key[1]:
                    mol_ids_seen.add(mol_key)
            elif tt == "angle":
                groups["Angles"].append(val)
                if mol_key[1]:
                    mol_ids_seen.add(mol_key)
            elif tt == "dihedral":
                groups["Dihedrals"].append(val)
                if mol_key[1]:
                    mol_ids_seen.add(mol_key)
    elif wass_sum_rows:
        col_map = [
            ("Bonds", "bond_wass_mean"),
            ("Angles", "angle_wass_mean"),
            ("Dihedrals", "dihedral_wass_mean"),
        ]
        for r in wass_sum_rows:
            mol_key = (r.get("_dataset", ""), r.get("mol_id", ""))
            for label, col in col_map:
                val_str = r.get(col, "")
                if val_str:
                    val = float(val_str)
                    if not math.isnan(val):
                        groups[label].append(val)
                        if mol_key[1]:
                            mol_ids_seen.add(mol_key)

    non_empty = [(k, np.asarray(v, dtype=float)) for k, v in groups.items() if len(v) > 0]
    if not non_empty:
        ax.text(
            0.5, 0.5,
            "No Wasserstein data yet\n(run calc_wasserstein.py)",
            ha="center", va="center", transform=ax.transAxes,
        )
        ax.set_ylabel("Wasserstein Distance (W₁)", fontsize=10.5, fontweight="bold")
        _style_axes(ax)
        return

    positions = list(range(1, len(non_empty) + 1))
    # Display cutoff separates violin/scatter rendering from top annotation headroom.
    # All summary statistics (med, q1, q3, n_above, x-tick n) use the full unfiltered arrays.
    if cutoff is not None and cutoff > 0:
        disp_cutoff = float(cutoff)
    else:
        p95_max = max(float(np.percentile(arr, 95)) for _, arr in non_empty)
        disp_cutoff = min(0.40, max(0.15, math.ceil(p95_max * 20.0) / 20.0))

    # Exclude outliers above disp_cutoff from violin KDE (instead of clipping onto ceiling)
    data_for_violin = []
    for _, arr in non_empty:
        filtered = arr[arr <= disp_cutoff]
        data_for_violin.append(filtered if len(filtered) >= 2 else arr)
    labels = [f"{k}\n(n={len(arr)})" for k, arr in non_empty]

    parts = ax.violinplot(
        data_for_violin,
        positions=positions,
        widths=0.68,
        showmeans=False,
        showmedians=False,
        showextrema=False,
    )
    for idx, body in enumerate(parts["bodies"]):
        color = VIOLIN_COLORS[idx % len(VIOLIN_COLORS)]
        body.set_facecolor(color)
        body.set_edgecolor(DARK_PURPLE)
        body.set_linewidth(1.0)
        body.set_alpha(0.55)

    rng = np.random.default_rng(42)
    for pos, (_, arr) in zip(positions, non_empty):
        vis = arr[arr <= disp_cutoff]
        pts = vis if len(vis) <= 250 else rng.choice(vis, size=250, replace=False)
        jitter = rng.uniform(-0.12, 0.12, size=len(pts))
        ax.scatter(
            pos + jitter, pts,
            s=8, color=DARK_PURPLE, alpha=0.22, edgecolors="none", zorder=2,
        )

        q1, med, q3 = np.percentile(arr, [25, 50, 75])
        lo_w = float(np.percentile(arr, 5))
        hi_w = min(disp_cutoff, float(np.percentile(arr, 95)))
        q3_plot = min(disp_cutoff, q3)

        # 5-95% whisker + 25-75% IQR bar + white median dot
        ax.plot([pos, pos], [lo_w, hi_w], color="#2d2250", linewidth=1.2, zorder=3)
        ax.plot([pos, pos], [q1, q3_plot], color="#2d2250", linewidth=4.5, solid_capstyle="round", zorder=4)
        ax.scatter([pos], [med], s=28, color="white", edgecolors="#2d2250", linewidths=1.2, zorder=5)

    y_lo = -0.03 * disp_cutoff
    y_top = disp_cutoff * 1.42
    ax.set_ylim(y_lo, y_top)
    ax.set_xlim(0.42, len(non_empty) + 0.58)

    # Clean header + per-group median & outlier count strictly in the headroom above disp_cutoff
    # (disp_cutoff sits at ~0.71 of axes height; labels occupy ~0.79..0.96, guaranteeing zero overlap)
    n_mols = len(mol_ids_seen) if mol_ids_seen else len(wass_sum_rows)
    ax.text(
        0.03, 0.965, f"SMartini (n={n_mols} molecules)",
        transform=ax.transAxes, ha="left", va="top",
        fontsize=8.0, color="black",
    )
    xaxis_transform = ax.get_xaxis_transform()
    for pos, (_, arr) in zip(positions, non_empty):
        med = float(np.median(arr))
        n_above = int(np.sum(arr > disp_cutoff))
        txt = f"med={med:.3f}" + (f"\n({n_above} > {disp_cutoff:.2f})" if n_above > 0 else "")
        ax.text(
            pos, 0.88, txt,
            transform=xaxis_transform,
            ha="center", va="top", fontsize=7.6, color=DARK_PURPLE, fontweight="bold",
        )

    ax.set_xticks(positions)
    ax.set_xticklabels(labels, fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Normalized Wasserstein Distance (W₁)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Bonded Term (Per-Molecule Mean)" if per_molecule else "Bonded Term", fontsize=10.5, fontweight="bold")
    ax.grid(axis="y", linestyle=(0, (2, 3)), alpha=0.35, color="#888888", zorder=0)
    _style_axes(ax)
    ax.set_box_aspect(1.0)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot SMartini metrics overview: Panel A (SASA), Panel B (Octanol-Water ΔG), Panel C (Wasserstein)."
    )
    parser.add_argument("--config", type=str, default=None, help="Path to metrics/config.yaml")
    parser.add_argument("-w", "--work-dir", type=str, default=None, help="Override work_dir (e.g. metrics/mad or mad; auto-matches datasets/<name>/<name>.csv)")
    parser.add_argument("--all", action="store_true", help="Combine all benchmark work dirs under metrics/ and write plots to metrics/plots/")
    parser.add_argument("--sasa-csv", type=str, default=None, help="Override sasa_summary.csv path")
    parser.add_argument("--fe-csv", type=str, default=None, help="Override fe_summary.csv path")
    parser.add_argument("--wass-terms-csv", type=str, default=None, help="Override wasserstein_terms.csv path")
    parser.add_argument("--wass-summary-csv", type=str, default=None, help="Override wasserstein_summary.csv path")
    parser.add_argument("--estimator", choices=["mbar", "bar", "ti"], default="mbar")
    parser.add_argument("--label-outliers", type=int, default=0, help="Number of largest SASA outliers to label (default: 0)")
    parser.add_argument("--errbars", action="store_true", help="Show uncertainty error bars on Panel B")
    parser.add_argument("--per-molecule", action="store_true", help="Plot per-molecule mean Wasserstein instead of per-term")
    parser.add_argument("--wass-cutoff", type=float, default=None, help="Upper W1 display cutoff for Panel C violins (outliers above are excluded from violin/scatter and counted in label; default: auto from 95th percentile)")
    parser.add_argument("--out-dir", type=str, default=None, help="Override output plots directory")
    args = parser.parse_args()

    if args.all and args.work_dir:
        parser.error("Cannot combine --all with -w/--work-dir")

    if args.all:
        work_dirs = discover_work_dirs()
        if not work_dirs:
            logger.error("No benchmark work directories found under %s", FE_DIR)
            sys.exit(1)
        logger.info("Combining %d work directories: %s", len(work_dirs), ", ".join(wd.name for wd in work_dirs))
        plots_dir = Path(args.out_dir).resolve() if args.out_dir else (FE_DIR / "plots")
        plots_dir.mkdir(parents=True, exist_ok=True)
        sasa_rows = _load_csv_rows(Path(args.sasa_csv)) if args.sasa_csv else _load_combined_csv_rows(work_dirs, "sasa_summary.csv")
        fe_rows = _load_csv_rows(Path(args.fe_csv)) if args.fe_csv else _load_combined_csv_rows(work_dirs, "fe_summary.csv")
        wass_term_rows = _load_csv_rows(Path(args.wass_terms_csv)) if args.wass_terms_csv else _load_combined_csv_rows(work_dirs, "wasserstein_terms.csv")
        wass_sum_rows = _load_csv_rows(Path(args.wass_summary_csv)) if args.wass_summary_csv else _load_combined_csv_rows(work_dirs, "wasserstein_summary.csv")
        out_combined = plots_dir / "metrics_overview.png"
    else:
        all_custom_paths = bool(
            args.out_dir
            and args.sasa_csv
            and args.fe_csv
            and (args.wass_terms_csv or args.wass_summary_csv)
        )
        try:
            cfg = apply_work_dir_override(
                load_config(args.config),
                args.work_dir,
                must_exist=bool(args.work_dir) or not all_custom_paths,
            )
        except FileNotFoundError as exc:
            logger.error("%s", exc)
            sys.exit(1)
        sasa_csv = Path(args.sasa_csv) if args.sasa_csv else _resolve_metrics_csv(cfg.results_dir, "sasa_summary.csv")
        fe_csv = Path(args.fe_csv) if args.fe_csv else _resolve_metrics_csv(cfg.results_dir, "fe_summary.csv")
        wass_terms_csv = Path(args.wass_terms_csv) if args.wass_terms_csv else _resolve_metrics_csv(cfg.results_dir, "wasserstein_terms.csv")
        wass_sum_csv = Path(args.wass_summary_csv) if args.wass_summary_csv else _resolve_metrics_csv(cfg.results_dir, "wasserstein_summary.csv")
        plots_dir = Path(args.out_dir) if args.out_dir else (cfg.results_dir / "plots")
        plots_dir.mkdir(parents=True, exist_ok=True)

        sasa_rows = _load_csv_rows(sasa_csv)
        fe_rows = _load_csv_rows(fe_csv)
        wass_term_rows = _load_csv_rows(wass_terms_csv)
        wass_sum_rows = _load_csv_rows(wass_sum_csv)
        out_combined = (
            plots_dir.parent / "metrics_overview.png"
            if plots_dir.name == "plots"
            else plots_dir / "metrics_overview.png"
        )

    # Combined 3-panel A, B, C figure
    fig, (ax_a, ax_b, ax_c) = plt.subplots(1, 3, figsize=(13.8, 4.4), dpi=200)
    draw_panel_a_sasa(ax_a, sasa_rows, label_outliers=args.label_outliers)
    draw_panel_b_fe(ax_b, fe_rows, estimator=args.estimator, show_errbars=args.errbars)
    draw_panel_c_wasserstein(ax_c, wass_term_rows, wass_sum_rows, per_molecule=args.per_molecule, cutoff=args.wass_cutoff)

    ax_a.text(-0.15, 1.04, "A", transform=ax_a.transAxes, fontsize=18, fontweight="bold", va="bottom", ha="left")
    ax_b.text(-0.15, 1.04, "B", transform=ax_b.transAxes, fontsize=18, fontweight="bold", va="bottom", ha="left")
    ax_c.text(-0.15, 1.04, "C", transform=ax_c.transAxes, fontsize=18, fontweight="bold", va="bottom", ha="left")

    fig.tight_layout(w_pad=2.4)
    fig.savefig(out_combined, bbox_inches="tight")
    plt.close(fig)
    logger.info("Wrote combined 3-panel metrics overview -> %s", out_combined)

    # Standalone panels
    fig_a, ax_sa = plt.subplots(figsize=(4.6, 4.4), dpi=200)
    draw_panel_a_sasa(ax_sa, sasa_rows, label_outliers=args.label_outliers)
    fig_a.tight_layout()
    fig_a.savefig(plots_dir / "metrics_A_sasa.png", bbox_inches="tight")
    plt.close(fig_a)

    fig_b, ax_sb = plt.subplots(figsize=(4.6, 4.4), dpi=200)
    draw_panel_b_fe(ax_sb, fe_rows, estimator=args.estimator, show_errbars=args.errbars)
    fig_b.tight_layout()
    fig_b.savefig(plots_dir / "metrics_B_fe_octanol.png", bbox_inches="tight")
    plt.close(fig_b)

    fig_c, ax_sc = plt.subplots(figsize=(4.6, 4.4), dpi=200)
    draw_panel_c_wasserstein(ax_sc, wass_term_rows, wass_sum_rows, per_molecule=args.per_molecule, cutoff=args.wass_cutoff)
    fig_c.tight_layout()
    fig_c.savefig(plots_dir / "metrics_C_wasserstein.png", bbox_inches="tight")
    plt.close(fig_c)

    logger.info(
        "Wrote standalone panels -> %s, %s, %s",
        plots_dir / "metrics_A_sasa.png",
        plots_dir / "metrics_B_fe_octanol.png",
        plots_dir / "metrics_C_wasserstein.png",
    )


if __name__ == "__main__":
    main()
