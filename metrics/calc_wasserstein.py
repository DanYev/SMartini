#!/usr/bin/env python
"""Compute AA vs. CG internal-coordinate Wasserstein distances after bonded fitting.

Matches the normalised 1D Earth Mover's (Wasserstein) distance in
``scripts/analysis.py`` (all values lie in ``[0, 1]``; lower = better match):
  - Bonds / constraints: ``W_1(AA, CG) / combined_range``
  - Angles:              ``W_1(AA, CG) / 180.0``
  - Dihedrals:           circularly centred on ``circular_mean(AA)``, wrapped to
                         ``[-180, 180]``, then ``W_1(AA, CG) / 180.0``

Reads from ``<work_dir>/molecules/<MOL_ID>/``:
  - ``internal_coords.pkl`` (AA internal coordinates saved by ``4_boltz_inv.py``)
  - ``<MOL_ID>.itp`` (fitted CG topology)
  - ``cg_md/mdrun/topology.pdb`` + ``cg_md/mdrun/samples.xtc``

Outputs:
  - Per-molecule cache: ``<mol_dir>/wasserstein.json``
  - Summary tables in ``<work_dir>/``:
      * ``wasserstein_summary.csv`` (per-molecule means, medians, term counts)
      * ``wasserstein_terms.csv``   (per-term distances for distribution/violin plots)
      * ``wasserstein_report.md``

Usage:
    mamba activate smartini
    python metrics/calc_wasserstein.py [-w WORK_DIR] [--mols SMI006 ...] [--merge]
"""

from __future__ import annotations

import argparse
import csv
import datetime
import json
import logging
import math
import os
import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import smartini
from smartini.lpmath import (
    calculate_internal_coordinates,
    circular_mean,
    read_cg_trajectory,
    wrap_to_180,
)

from metrics.fe_config import FEConfig, apply_work_dir_override, file_lock, load_config, load_test_set

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s", force=True)
logger = logging.getLogger("metrics.wasserstein")

WASS_CACHE_NAME = "wasserstein.json"
WASS_SUMMARY_FIELDS = [
    "mol_id",
    "subset",
    "name",
    "heavy_atoms",
    "size_bin",
    "n_bonds",
    "n_constraints",
    "n_angles",
    "n_dihedrals",
    "bond_wass_mean",
    "constraint_wass_mean",
    "angle_wass_mean",
    "dihedral_wass_mean",
    "overall_wass_mean",
]


def _wasserstein_1d(u_values: np.ndarray, v_values: np.ndarray) -> float:
    """1D Wasserstein distance: integral |F_U(x) - F_V(x)| dx."""
    u = np.sort(np.asarray(u_values, dtype=float))
    v = np.sort(np.asarray(v_values, dtype=float))
    if u.size == 0 or v.size == 0:
        return float("nan")
    all_vals = np.sort(np.concatenate([u, v]))
    u_cdf = np.searchsorted(u, all_vals, side="right").astype(float) / len(u)
    v_cdf = np.searchsorted(v, all_vals, side="right").astype(float) / len(v)
    dx = np.diff(all_vals)
    return float(np.sum(np.abs(u_cdf[:-1] - v_cdf[:-1]) * dx))


def _wasserstein_distance(
    aa_vals: np.ndarray,
    cg_vals: np.ndarray,
    value_type: str = "bond",
) -> float:
    """Normalised Wasserstein distance in [0, 1] matching ``scripts/analysis.py``."""
    aa = np.asarray(aa_vals, dtype=float)
    cg = np.asarray(cg_vals, dtype=float)
    if aa.size == 0 or cg.size == 0:
        return float("nan")

    if value_type == "dihedral":
        shift = float(circular_mean(aa))
        aa_w = wrap_to_180(aa - shift)
        cg_w = wrap_to_180(cg - shift)
        return _wasserstein_1d(aa_w, cg_w) / 180.0

    if value_type == "angle":
        return _wasserstein_1d(aa, cg) / 180.0

    w = _wasserstein_1d(aa, cg)
    data_range = float(max(float(aa.max()), float(cg.max())) - min(float(aa.min()), float(cg.min())))
    return (w / data_range) if data_range > 1e-9 else 0.0


def compute_internal_wasserstein(
    aa_internal: dict[Any, Any],
    cg_internal: dict[Any, Any],
    topo: Any,
) -> dict[str, Any]:
    """Compute per-term and aggregate AA/CG Wasserstein distances for a topology."""
    bond_dists: list[float] = []
    constraint_dists: list[float] = []
    angle_dists: list[float] = []
    dihedral_dists: list[float] = []

    seen_bonds: set[tuple[int, int]] = set()
    for bond in topo.bonds:
        i, j = int(bond[0]), int(bond[1])
        key = (i, j)
        if key in seen_bonds:
            continue
        seen_bonds.add(key)
        aa_vals = aa_internal.get((i, j, "constraint"))
        if aa_vals is None:
            aa_vals = aa_internal.get((i, j, "bond"))
        cg_vals = cg_internal.get((i, j, "bond"))
        if aa_vals is not None and cg_vals is not None:
            d = _wasserstein_distance(aa_vals, cg_vals, "bond")
            if not math.isnan(d):
                bond_dists.append(round(d, 6))

    seen_constraints: set[tuple[int, int]] = set()
    for constraint in topo.constraints:
        i, j = int(constraint[0]), int(constraint[1])
        key = (i, j)
        if key in seen_constraints:
            continue
        seen_constraints.add(key)
        aa_vals = aa_internal.get((i, j, "constraint"))
        cg_vals = cg_internal.get((i, j, "constraint"))
        if aa_vals is not None and cg_vals is not None:
            d = _wasserstein_distance(aa_vals, cg_vals, "constraint")
            if not math.isnan(d):
                constraint_dists.append(round(d, 6))

    seen_angles: set[tuple[int, int, int]] = set()
    for angle in topo.angles:
        i, j, k = int(angle[0]), int(angle[1]), int(angle[2])
        key = (i, j, k)
        if key in seen_angles:
            continue
        seen_angles.add(key)
        aa_vals = aa_internal.get((i, j, k, "angle"))
        cg_vals = cg_internal.get((i, j, k, "angle"))
        if aa_vals is not None and cg_vals is not None:
            d = _wasserstein_distance(aa_vals, cg_vals, "angle")
            if not math.isnan(d):
                angle_dists.append(round(d, 6))

    # Deduplicate multi-harmonic funct=9 dihedrals (same (i, j, k, l) quartet appears once per multiplicity)
    seen_dihedrals: set[tuple[int, int, int, int]] = set()
    for dihedral in topo.dihedrals:
        i, j, k, l_idx = int(dihedral[0]), int(dihedral[1]), int(dihedral[2]), int(dihedral[3])
        key = (i, j, k, l_idx)
        if key in seen_dihedrals:
            continue
        seen_dihedrals.add(key)
        aa_vals = aa_internal.get((i, j, k, l_idx, "dihedral"))
        cg_vals = cg_internal.get((i, j, k, l_idx, "dihedral"))
        if aa_vals is not None and cg_vals is not None:
            d = _wasserstein_distance(aa_vals, cg_vals, "dihedral")
            if not math.isnan(d):
                dihedral_dists.append(round(d, 6))

    def _mean_or_none(vals: list[float]) -> float | None:
        return round(float(np.mean(vals)), 5) if vals else None

    all_terms = bond_dists + constraint_dists + angle_dists + dihedral_dists
    return {
        "n_bonds": len(bond_dists),
        "n_constraints": len(constraint_dists),
        "n_angles": len(angle_dists),
        "n_dihedrals": len(dihedral_dists),
        "bond_wass_mean": _mean_or_none(bond_dists),
        "constraint_wass_mean": _mean_or_none(constraint_dists),
        "angle_wass_mean": _mean_or_none(angle_dists),
        "dihedral_wass_mean": _mean_or_none(dihedral_dists),
        "overall_wass_mean": _mean_or_none(all_terms),
        "bond_dists": bond_dists,
        "constraint_dists": constraint_dists,
        "angle_dists": angle_dists,
        "dihedral_dists": dihedral_dists,
    }


def compute_molecule_wasserstein(
    mol_dir: Path,
    mol_id: str,
    step: int = 1,
) -> dict[str, Any] | None:
    """Compute AA/CG Wasserstein distances for a single fitted molecule directory."""
    pkl_path = mol_dir / "internal_coords.pkl"
    itp_path = mol_dir / f"{mol_id}.itp"
    cg_top = mol_dir / "cg_md" / "mdrun" / "topology.pdb"
    cg_trj = mol_dir / "cg_md" / "mdrun" / "samples.xtc"

    if not (pkl_path.exists() and itp_path.exists() and cg_top.exists() and cg_trj.exists()):
        return None

    with open(pkl_path, "rb") as fh:
        aa_internal = pickle.load(fh)

    topo = smartini.topology.read_itp(str(itp_path))
    cg_traj = read_cg_trajectory(cg_top, cg_trj, start=0, stop=None, step=step)
    cg_internal = calculate_internal_coordinates(cg_traj, topo)
    return compute_internal_wasserstein(aa_internal, cg_internal, topo)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def save_molecule_wasserstein_cache(mol_dir: Path, payload: dict[str, Any]) -> Path:
    cache_path = mol_dir / WASS_CACHE_NAME
    _atomic_write_text(cache_path, json.dumps(payload, indent=2) + "\n")
    return cache_path


def _fmt_opt(val: Any) -> str:
    if val is None or val == "":
        return "—"
    try:
        fv = float(val)
        return "—" if math.isnan(fv) else f"{fv:.4f}"
    except (TypeError, ValueError):
        return "—"


def _render_md_table(headers: list[str], rows: list[list[str]], align_right: set[int]) -> str:
    widths = [len(h) for h in headers]
    for r in rows:
        for i, cell in enumerate(r):
            widths[i] = max(widths[i], len(cell))

    def _fmt(r: list[str]) -> str:
        return "| " + " | ".join(
            cell.rjust(widths[i]) if i in align_right else cell.ljust(widths[i])
            for i, cell in enumerate(r)
        ) + " |"

    sep = ["-" * max(2, w - 1) + ":" if i in align_right else "-" * max(3, w) for i, w in enumerate(widths)]
    return "\n".join([_fmt(headers), "| " + " | ".join(sep) + " |", *(_fmt(r) for r in rows)])


def build_wasserstein_report(
    summary_rows: list[dict[str, Any]],
    term_rows: list[dict[str, Any]],
) -> str:
    def _term_stats(ttype: str) -> str:
        vals = [float(r["wasserstein"]) for r in term_rows if r["term_type"] == ttype]
        if not vals:
            return "n=0"
        arr = np.asarray(vals, dtype=float)
        return f"n={len(arr)}, median={np.median(arr):.4f}, mean={np.mean(arr):.4f}, IQR=[{np.percentile(arr, 25):.4f}, {np.percentile(arr, 75):.4f}]"

    lines = [
        "# SMartini Bonded Fitting Wasserstein Distance Report",
        "",
        f"Compounds: **{len(summary_rows)}** | Normalised 1D Wasserstein distance in `[0, 1]` (lower is better)",
        "",
        f"- **Bonds**: {_term_stats('bond')}",
        f"- **Constraints**: {_term_stats('constraint')}",
        f"- **Angles**: {_term_stats('angle')}",
        f"- **Dihedrals**: {_term_stats('dihedral')}",
        "",
    ]

    headers = ["ID", "Name", "HA", "Bonds (n)", "Angles (n)", "Dihedrals (n)", "Bond W₁", "Angle W₁", "Dih W₁"]
    trows = [
        [
            str(r["mol_id"]),
            (str(r.get("name") or "—"))[:22],
            str(r.get("heavy_atoms", "")),
            str(r["n_bonds"]),
            str(r["n_angles"]),
            str(r["n_dihedrals"]),
            _fmt_opt(r.get("bond_wass_mean")),
            _fmt_opt(r.get("angle_wass_mean")),
            _fmt_opt(r.get("dihedral_wass_mean")),
        ]
        for r in summary_rows
    ]
    lines.append(_render_md_table(headers, trows, align_right={2, 3, 4, 5, 6, 7, 8}))
    lines.append("")
    return "\n".join(lines)


def write_wasserstein_outputs(
    summary_rows: list[dict[str, Any]],
    term_rows: list[dict[str, Any]],
    out_dir: Path,
) -> tuple[Path, Path, Path, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_dir = out_dir / "csv"
    csv_dir.mkdir(parents=True, exist_ok=True)

    sum_csv = csv_dir / "wasserstein_summary.csv"
    tmp_sum = sum_csv.with_name(f".{sum_csv.name}.{os.getpid()}.tmp")
    with open(tmp_sum, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=WASS_SUMMARY_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for r in summary_rows:
            writer.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in WASS_SUMMARY_FIELDS})
    os.replace(tmp_sum, sum_csv)

    terms_csv = csv_dir / "wasserstein_terms.csv"
    tmp_terms = terms_csv.with_name(f".{terms_csv.name}.{os.getpid()}.tmp")
    with open(tmp_terms, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["mol_id", "subset", "term_type", "wasserstein"])
        writer.writeheader()
        writer.writerows(term_rows)
    os.replace(tmp_terms, terms_csv)

    report_md = build_wasserstein_report(summary_rows, term_rows)
    report_path = out_dir / "wasserstein_report.md"
    _atomic_write_text(report_path, report_md)
    return sum_csv, terms_csv, report_path, report_md


def merge_cached_wasserstein(
    cfg: FEConfig,
    subset: str | None = None,
    mol_ids: list[str] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], Path | None, Path | None, Path | None, str]:
    with file_lock(cfg.results_dir / ".wasserstein_merge.lock"):
        manifest = load_test_set(cfg.set_csv, subset=subset, mol_ids=mol_ids)
        summary_rows: list[dict[str, Any]] = []
        term_rows: list[dict[str, Any]] = []

        for m in manifest:
            mol_id = m["mol_id"]
            cache_path = cfg.molecules_dir / mol_id / WASS_CACHE_NAME
            if not cache_path.exists():
                continue
            try:
                data = json.loads(cache_path.read_text(encoding="utf-8"))
            except Exception as exc:
                logger.warning("[%s] Ignoring unreadable %s: %s", mol_id, cache_path, exc)
                continue

            row = {
                "mol_id": mol_id,
                "subset": m.get("subset", ""),
                "name": m.get("name", ""),
                "heavy_atoms": int(m["heavy_atoms"]),
                "size_bin": m.get("size_bin", ""),
                **{k: data.get(k) for k in WASS_SUMMARY_FIELDS[5:]},
            }
            summary_rows.append(row)

            for ttype, key in [
                ("bond", "bond_dists"),
                ("constraint", "constraint_dists"),
                ("angle", "angle_dists"),
                ("dihedral", "dihedral_dists"),
            ]:
                for val in data.get(key, []):
                    term_rows.append({
                        "mol_id": mol_id,
                        "subset": m.get("subset", ""),
                        "term_type": ttype,
                        "wasserstein": val,
                    })

        if not summary_rows:
            return [], [], None, None, None, ""

        sum_csv, terms_csv, report_path, report_md = write_wasserstein_outputs(
            summary_rows, term_rows, cfg.results_dir,
        )
    return summary_rows, term_rows, sum_csv, terms_csv, report_path, report_md


def compute_and_cache_for_molecule(
    mol_id: str,
    cfg: FEConfig,
    meta: dict[str, Any] | None = None,
    step: int = 1,
    refresh_merged: bool = True,
) -> dict[str, Any] | None:
    """Helper called by ``submit_fit_batches.py`` immediately after fitting succeeds."""
    mol_dir = cfg.molecules_dir / mol_id
    res = compute_molecule_wasserstein(mol_dir, mol_id, step=step)
    if res is None:
        return None
    meta = meta or {}
    payload = {
        "mol_id": mol_id,
        "subset": meta.get("subset", ""),
        "name": meta.get("name", ""),
        "heavy_atoms": int(meta["heavy_atoms"]) if "heavy_atoms" in meta else "",
        "size_bin": meta.get("size_bin", ""),
        **res,
        "completed_at": datetime.datetime.now().isoformat(timespec="seconds"),
    }
    save_molecule_wasserstein_cache(mol_dir, payload)
    if refresh_merged:
        merge_cached_wasserstein(cfg)
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute AA vs. CG internal-coordinate Wasserstein distances.")
    parser.add_argument("--config", type=str, default=None, help="Path to metrics/config.yaml")
    parser.add_argument("-w", "--work-dir", type=str, default=None, help="Override work_dir (e.g. metrics/mad or mad; auto-matches datasets/<name>/<name>.csv)")
    parser.add_argument("--subset", type=str, default=None, choices=["smiles_sized", "sdf_random"])
    parser.add_argument("--mols", nargs="+", default=None, help="Specific mol_id list")
    parser.add_argument("--step", type=int, default=1, help="CG trajectory frame stride (default: 1)")
    parser.add_argument("--merge", action="store_true", help="Only merge existing per-molecule wasserstein.json files")
    args = parser.parse_args()

    try:
        cfg = apply_work_dir_override(load_config(args.config), args.work_dir)
    except FileNotFoundError as exc:
        logger.error("%s", exc)
        sys.exit(1)

    if args.merge:
        summary_rows, _, sum_csv, terms_csv, report_path, report_md = merge_cached_wasserstein(
            cfg, subset=args.subset, mol_ids=args.mols,
        )
        if not summary_rows:
            logger.warning("No cached %s files found under %s.", WASS_CACHE_NAME, cfg.molecules_dir)
            return
        logger.info("Merged %d molecules -> %s, %s, %s", len(summary_rows), sum_csv, terms_csv, report_path)
        print("\n" + report_md)
        return

    manifest = load_test_set(cfg.set_csv, subset=args.subset, mol_ids=args.mols)
    n_ok = 0
    for m in manifest:
        mol_id = m["mol_id"]
        try:
            res = compute_and_cache_for_molecule(mol_id, cfg, meta=m, step=args.step, refresh_merged=False)
        except Exception as exc:
            logger.error("[%s] Wasserstein failed: %s", mol_id, exc)
            continue
        if res is None:
            continue
        n_ok += 1
        logger.info(
            "[%s] W1 — bonds=%s (n=%d) | angles=%s (n=%d) | dihedrals=%s (n=%d)",
            mol_id,
            _fmt_opt(res["bond_wass_mean"]),
            res["n_bonds"],
            _fmt_opt(res["angle_wass_mean"]),
            res["n_angles"],
            _fmt_opt(res["dihedral_wass_mean"]),
            res["n_dihedrals"],
        )

    if n_ok == 0:
        logger.warning("No molecules with internal_coords.pkl, <MOL>.itp, and cg_md/mdrun/samples.xtc found.")
        return

    summary_rows, _, sum_csv, terms_csv, report_path, report_md = merge_cached_wasserstein(
        cfg, subset=args.subset, mol_ids=args.mols,
    )
    logger.info("Wrote Wasserstein summary (%d mols) -> %s, %s, %s", len(summary_rows), sum_csv, terms_csv, report_path)
    print("\n" + report_md)


if __name__ == "__main__":
    main()
