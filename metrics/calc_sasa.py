#!/usr/bin/env python
"""Compute All-Atom vs. SMartini CG Solvent-Accessible Surface Area (SASA).

Uses trajectories generated during the SMartini fitting pipeline:
  - AA: ``<mol_dir>/aa_md/topology.pdb`` + ``<mol_dir>/aa_md/samples.xtc``
  - CG: ``<mol_dir>/cg_md/mdrun/topology.pdb`` + ``<mol_dir>/cg_md/mdrun/samples.xtc``
  - CG bead types: ``<mol_dir>/<MOL_ID>.itp`` (falls back to ``<MOL_ID>_initial.itp``)

Method matches ``scripts/analysis.py``:
  - AA: Shrake-Rupley with Bondi element van der Waals radii (probe = 0.14 nm)
  - CG: Shrake-Rupley with Martini 3 bead radii
        (T* -> 0.17*2^(1/6), S* -> 0.205*2^(1/6), R* -> 0.235*2^(1/6) nm;
         default probe = 0.14 nm, configurable via ``--cg-probe``, e.g. 0.191 nm
         as in Auto-MartiniM3 Szczuka et al., JCTC 2026)

Outputs (in ``<work_dir>/``):
  - ``sasa_summary.csv``
  - ``sasa_report.md``

Usage:
    mamba activate smartini
    python metrics/calc_sasa.py [--mols SMI006 ...] [--max-frames 200] [--cg-probe 0.14]
    python metrics/calc_sasa.py --merge   # aggregate per-molecule sasa.json files
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import os
import sys
from pathlib import Path
from typing import Any

import MDAnalysis as mda
import numpy as np
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from metrics.fe_config import FEConfig, apply_work_dir_override, file_lock, load_config, load_test_set, parse_itp_info

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s", force=True)
logger = logging.getLogger("metrics.sasa")

# Bondi van der Waals radii in nm (matches mdtraj.shrake_rupley)
BONDI_RADII_NM: dict[str, float] = {
    "H": 0.120,
    "C": 0.170,
    "N": 0.155,
    "O": 0.152,
    "F": 0.147,
    "P": 0.180,
    "S": 0.180,
    "CL": 0.175,
    "BR": 0.185,
    "I": 0.198,
    "B": 0.192,
    "SI": 0.210,
    "FE": 0.200,
    "MG": 0.173,
}


def _fibonacci_sphere(n_points: int = 960) -> np.ndarray:
    phi = (1.0 + math.sqrt(5.0)) / 2.0
    idx = np.arange(n_points, dtype=np.float64)
    y = 1.0 - (idx / (n_points - 1)) * 2.0
    r = np.sqrt(np.maximum(0.0, 1.0 - y * y))
    theta = 2.0 * math.pi * idx / phi
    return np.stack([np.cos(theta) * r, y, np.sin(theta) * r], axis=1)


_SR_POINTS_CACHE: dict[int, np.ndarray] = {}


def _get_sphere_points(n_points: int) -> np.ndarray:
    pts = _SR_POINTS_CACHE.get(n_points)
    if pts is None:
        pts = _fibonacci_sphere(n_points)
        _SR_POINTS_CACHE[n_points] = pts
    return pts


def martini3_bead_radius_nm(bead_type: str) -> float:
    """Martini 3 bead radius (nm): T* -> 0.17, S* -> 0.205, R* -> 0.235, scaled by 2^(1/6)."""
    factor = 2.0 ** (1.0 / 6.0)
    bt = bead_type.strip()
    if bt.startswith("T"):
        return 0.17 * factor
    if bt.startswith("S"):
        return 0.205 * factor
    return 0.235 * factor


def _infer_element(atom: Any) -> str:
    elem = getattr(atom, "element", "") or ""
    elem = str(elem).strip().upper()
    if elem in BONDI_RADII_NM:
        return elem
    name = "".join(ch for ch in str(atom.name).upper() if ch.isalpha())
    if len(name) >= 2 and name[:2] in BONDI_RADII_NM:
        return name[:2]
    if name and name[0] in BONDI_RADII_NM:
        return name[0]
    return "C"


def shrake_rupley_sasa(
    xyz_nm: np.ndarray,
    radii_nm: np.ndarray,
    probe_nm: float = 0.14,
    n_points: int = 960,
) -> np.ndarray:
    """Neighbor-filtered vectorized Shrake-Rupley total SASA (nm^2) per frame."""
    pts = _get_sphere_points(n_points)
    eff = np.asarray(radii_nm, dtype=np.float64) + float(probe_nm)
    eff2 = eff ** 2
    pair_cutoff2 = (eff[:, None] + eff[None, :]) ** 2
    area_per_pt = 4.0 * math.pi * eff2 / float(n_points)

    n_frames, n_atoms = xyz_nm.shape[:2]
    totals = np.empty(n_frames, dtype=np.float64)

    for f in range(n_frames):
        pos = xyz_nm[f]  # (n_atoms, 3)
        diff_atoms = pos[:, None, :] - pos[None, :, :]
        dist2_atoms = np.sum(diff_atoms * diff_atoms, axis=-1)
        np.fill_diagonal(dist2_atoms, np.inf)

        total_area = 0.0
        for i in range(n_atoms):
            nbrs = np.flatnonzero(dist2_atoms[i] < pair_cutoff2[i])
            if nbrs.size == 0:
                total_area += n_points * area_per_pt[i]
                continue
            # ||(pos[i] + r_i u) - pos[j]||^2 < r_j^2
            #   <=> u . (pos[j] - pos[i]) > (d_ij^2 + r_i^2 - r_j^2) / (2 r_i)
            delta = pos[nbrs] - pos[i]  # (M, 3)
            thresh = (dist2_atoms[i, nbrs] + eff2[i] - eff2[nbrs]) / (2.0 * eff[i])
            proj = pts @ delta.T  # (N, M) via BLAS
            exposed = ~np.any(proj > thresh[None, :], axis=1)
            total_area += float(np.sum(exposed)) * area_per_pt[i]
        totals[f] = total_area

    return totals


def _load_trajectory_nm(pdb_path: Path, xtc_path: Path, max_frames: int) -> tuple[np.ndarray, mda.AtomGroup]:
    u = mda.Universe(str(pdb_path), str(xtc_path))
    assert u.atoms is not None
    ag = u.atoms
    n_total = len(u.trajectory)
    stride = max(1, n_total // max_frames) if (max_frames > 0 and n_total > max_frames) else 1
    frames = [ag.positions.astype(np.float64) / 10.0 for _ in u.trajectory[::stride]]
    return np.asarray(frames, dtype=np.float64), ag


def compute_molecule_sasa(
    mol_dir: Path,
    mol_id: str,
    aa_probe_nm: float = 0.14,
    cg_probe_nm: float = 0.14,
    n_points: int = 960,
    max_frames: int = 200,
) -> dict[str, Any] | None:
    aa_pdb = mol_dir / "aa_md" / "topology.pdb"
    aa_xtc = mol_dir / "aa_md" / "samples.xtc"
    cg_pdb = mol_dir / "cg_md" / "mdrun" / "topology.pdb"
    cg_xtc = mol_dir / "cg_md" / "mdrun" / "samples.xtc"
    itp_path = mol_dir / f"{mol_id}.itp"
    if not itp_path.exists():
        itp_path = mol_dir / f"{mol_id}_initial.itp"

    if not (aa_pdb.exists() and aa_xtc.exists() and cg_pdb.exists() and cg_xtc.exists() and itp_path.exists()):
        return None

    # AA SASA
    aa_xyz, aa_ag = _load_trajectory_nm(aa_pdb, aa_xtc, max_frames=max_frames)
    aa_radii = np.array([BONDI_RADII_NM.get(_infer_element(a), 0.170) for a in aa_ag], dtype=np.float64)
    aa_sasa = shrake_rupley_sasa(aa_xyz, aa_radii, probe_nm=aa_probe_nm, n_points=n_points)

    # CG SASA
    itp_info = parse_itp_info(itp_path)
    bead_types: list[str] = itp_info["bead_types"]
    cg_xyz, cg_ag = _load_trajectory_nm(cg_pdb, cg_xtc, max_frames=max_frames)
    if len(cg_ag) != len(bead_types):
        raise ValueError(
            f"[{mol_id}] CG PDB atom count ({len(cg_ag)}) != ITP bead count ({len(bead_types)})"
        )
    cg_radii = np.array([martini3_bead_radius_nm(bt) for bt in bead_types], dtype=np.float64)
    cg_sasa = shrake_rupley_sasa(cg_xyz, cg_radii, probe_nm=cg_probe_nm, n_points=n_points)

    aa_mean = float(np.mean(aa_sasa))
    aa_std = float(np.std(aa_sasa, ddof=1)) if len(aa_sasa) > 1 else 0.0
    cg_mean = float(np.mean(cg_sasa))
    cg_std = float(np.std(cg_sasa, ddof=1)) if len(cg_sasa) > 1 else 0.0
    diff = cg_mean - aa_mean
    rel_pct = 100.0 * diff / aa_mean if aa_mean > 0 else 0.0

    return {
        "aa_n_frames": len(aa_sasa),
        "aa_n_atoms": len(aa_ag),
        "aa_sasa_mean": round(aa_mean, 4),
        "aa_sasa_std": round(aa_std, 4),
        "cg_n_frames": len(cg_sasa),
        "cg_n_beads": len(cg_ag),
        "cg_sasa_mean": round(cg_mean, 4),
        "cg_sasa_std": round(cg_std, 4),
        "sasa_diff": round(diff, 4),
        "sasa_rel_err_pct": round(rel_pct, 2),
    }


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


def build_sasa_report(rows: list[dict[str, Any]]) -> str:
    aa = np.array([r["aa_sasa_mean"] for r in rows], dtype=float)
    cg = np.array([r["cg_sasa_mean"] for r in rows], dtype=float)
    diff = cg - aa
    mae = float(np.mean(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    bias = float(np.mean(diff))
    rel_mae = float(np.mean(np.abs([r["sasa_rel_err_pct"] for r in rows])))
    if len(aa) >= 2 and np.std(aa) > 0 and np.std(cg) > 0:
        r2 = float(np.asarray(stats.pearsonr(aa, cg)[0])) ** 2
        r2_str = f"{r2:.3f}"
    else:
        r2_str = "—"

    headers = ["ID", "Name", "Subset", "HA", "Beads", "AA SASA (nm²)", "CG SASA (nm²)", "CG − AA (nm²)", "Rel Err (%)"]
    trows = [
        [
            str(r["mol_id"]),
            (str(r.get("name") or "—"))[:22],
            str(r.get("subset") or "—"),
            str(r.get("heavy_atoms", "")),
            str(r["cg_n_beads"]),
            f"{r['aa_sasa_mean']:.3f} ± {r['aa_sasa_std']:.3f}",
            f"{r['cg_sasa_mean']:.3f} ± {r['cg_sasa_std']:.3f}",
            f"{r['sasa_diff']:+.3f}",
            f"{r['sasa_rel_err_pct']:+.1f}%",
        ]
        for r in rows
    ]

    lines = [
        "# SMartini vs. All-Atom SASA Report",
        "",
        f"Compounds: **{len(rows)}** | R² = **{r2_str}** | MAE = **{mae:.3f} nm²** | RMSE = **{rmse:.3f} nm²** | Bias = **{bias:+.3f} nm²** | Mean |Rel Err| = **{rel_mae:.1f}%**",
        "",
        _render_md_table(headers, trows, align_right={3, 4, 5, 6, 7, 8}),
        "",
    ]
    return "\n".join(lines)


SASA_CACHE_NAME = "sasa.json"
SASA_CSV_FIELDS = [
    "mol_id",
    "subset",
    "name",
    "heavy_atoms",
    "size_bin",
    "aa_n_frames",
    "aa_n_atoms",
    "aa_sasa_mean",
    "aa_sasa_std",
    "cg_n_frames",
    "cg_n_beads",
    "cg_sasa_mean",
    "cg_sasa_std",
    "sasa_diff",
    "sasa_rel_err_pct",
]


def has_sasa_trajectories(mol_dir: Path, mol_id: str) -> bool:
    itp_path = mol_dir / f"{mol_id}.itp"
    if not itp_path.exists():
        itp_path = mol_dir / f"{mol_id}_initial.itp"
    return (
        (mol_dir / "aa_md" / "topology.pdb").exists()
        and (mol_dir / "aa_md" / "samples.xtc").exists()
        and (mol_dir / "cg_md" / "mdrun" / "topology.pdb").exists()
        and (mol_dir / "cg_md" / "mdrun" / "samples.xtc").exists()
        and itp_path.exists()
    )


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def save_molecule_sasa_cache(mol_dir: Path, row: dict[str, Any]) -> Path:
    cache_path = mol_dir / SASA_CACHE_NAME
    _atomic_write_text(cache_path, json.dumps(row, indent=2) + "\n")
    return cache_path


def write_sasa_outputs(results: list[dict[str, Any]], out_csv: Path) -> tuple[Path, Path, str]:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [k for k in SASA_CSV_FIELDS if k in results[0]]
    for k in results[0]:
        if k not in fieldnames:
            fieldnames.append(k)

    tmp_csv = out_csv.with_name(f".{out_csv.name}.{os.getpid()}.tmp")
    with open(tmp_csv, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(results)
    os.replace(tmp_csv, out_csv)

    report_md = build_sasa_report(results)
    report_dir = out_csv.parent.parent if out_csv.parent.name == "csv" else out_csv.parent
    report_path = report_dir / "sasa_report.md"
    _atomic_write_text(report_path, report_md)
    return out_csv, report_path, report_md


def merge_cached_sasa(
    cfg: FEConfig,
    subset: str | None = None,
    mol_ids: list[str] | None = None,
    out_csv: Path | None = None,
) -> tuple[list[dict[str, Any]], Path | None, Path | None, str]:
    target_csv = out_csv or (cfg.csv_dir / "sasa_summary.csv")
    with file_lock(target_csv.with_name(".sasa_merge.lock")):
        manifest = load_test_set(cfg.set_csv, subset=subset, mol_ids=mol_ids)
        results: list[dict[str, Any]] = []
        for m in manifest:
            mol_id = m["mol_id"]
            cache_path = cfg.molecules_dir / mol_id / SASA_CACHE_NAME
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
                **{k: data[k] for k in SASA_CSV_FIELDS[5:] if k in data},
            }
            results.append(row)

        if not results:
            return [], None, None, ""

        csv_path, report_path, report_md = write_sasa_outputs(results, target_csv)
    return results, csv_path, report_path, report_md


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute AA vs. CG SASA from fitting pipeline trajectories.")
    parser.add_argument("--config", type=str, default=None, help="Path to metrics/config.yaml")
    parser.add_argument("-w", "--work-dir", type=str, default=None, help="Override work_dir (e.g. metrics/mad or mad; auto-matches datasets/<name>/<name>.csv)")
    parser.add_argument("--subset", type=str, default=None, choices=["smiles_sized", "sdf_random"])
    parser.add_argument("--mols", nargs="+", default=None, help="Specific mol_id list")
    parser.add_argument("--examples", action="store_true", help="Run on examples/ directory instead of work/molecules/")
    parser.add_argument("--aa-probe", type=float, default=0.14, help="Probe radius in nm for AA SASA (default: 0.14)")
    parser.add_argument("--cg-probe", type=float, default=0.14, help="Probe radius in nm for CG SASA (default: 0.14; AutoMartini uses 0.191)")
    parser.add_argument("--ndots", type=int, default=960, help="Shrake-Rupley sphere points per atom/bead (default: 960)")
    parser.add_argument("--max-frames", type=int, default=200, help="Max strided frames per trajectory (0 = all, default: 200)")
    parser.add_argument("--merge", action="store_true", help="Merge existing per-molecule sasa.json files into summary CSV/report")
    parser.add_argument("--out-csv", type=str, default=None, help="Optional custom output CSV path")
    args = parser.parse_args()

    try:
        cfg: FEConfig = apply_work_dir_override(
            load_config(args.config),
            args.work_dir,
            must_exist=bool(args.work_dir) or not args.examples,
        )
    except FileNotFoundError as exc:
        logger.error("%s", exc)
        sys.exit(1)
    out_csv = Path(args.out_csv) if args.out_csv else (cfg.csv_dir / "sasa_summary.csv")

    if args.merge:
        results, csv_path, report_path, report_md = merge_cached_sasa(
            cfg, subset=args.subset, mol_ids=args.mols, out_csv=out_csv,
        )
        if not results:
            logger.warning("No cached %s files found under %s.", SASA_CACHE_NAME, cfg.molecules_dir)
            return
        logger.info("Merged %d molecules -> %s and %s", len(results), csv_path, report_path)
        print("\n" + report_md)
        return

    results = []

    if args.examples:
        ex_dir = REPO_ROOT / "examples"
        mol_dirs = sorted(p for p in ex_dir.iterdir() if p.is_dir())
        if args.mols:
            mol_dirs = [p for p in mol_dirs if p.name in args.mols]
        for mdir in mol_dirs:
            mol_id = mdir.name
            try:
                res = compute_molecule_sasa(
                    mdir, mol_id,
                    aa_probe_nm=args.aa_probe, cg_probe_nm=args.cg_probe,
                    n_points=args.ndots, max_frames=args.max_frames,
                )
            except Exception as exc:
                logger.error("[%s] SASA failed: %s", mol_id, exc)
                continue
            if res is None:
                continue
            row: dict[str, Any] = {
                "mol_id": mol_id, "subset": "examples", "name": mol_id,
                "heavy_atoms": "", "size_bin": "", **res,
            }
            results.append(row)
            logger.info(
                "[%s] AA=%.3f±%.3f nm² | CG=%.3f±%.3f nm² | diff=%+.3f nm² (%+.1f%%)",
                mol_id, res["aa_sasa_mean"], res["aa_sasa_std"],
                res["cg_sasa_mean"], res["cg_sasa_std"],
                res["sasa_diff"], res["sasa_rel_err_pct"],
            )
    else:
        manifest = load_test_set(cfg.set_csv, subset=args.subset, mol_ids=args.mols)
        for m in manifest:
            mol_id = m["mol_id"]
            mdir = cfg.molecules_dir / mol_id
            try:
                res = compute_molecule_sasa(
                    mdir, mol_id,
                    aa_probe_nm=args.aa_probe, cg_probe_nm=args.cg_probe,
                    n_points=args.ndots, max_frames=args.max_frames,
                )
            except Exception as exc:
                logger.error("[%s] SASA failed: %s", mol_id, exc)
                continue
            if res is None:
                continue
            row = {
                "mol_id": mol_id,
                "subset": m.get("subset", ""),
                "name": m.get("name", ""),
                "heavy_atoms": int(m["heavy_atoms"]),
                "size_bin": m.get("size_bin", ""),
                **res,
            }
            save_molecule_sasa_cache(mdir, {
                **row,
                "aa_probe_nm": args.aa_probe,
                "cg_probe_nm": args.cg_probe,
                "ndots": args.ndots,
                "max_frames": args.max_frames,
            })
            results.append(row)
            logger.info(
                "[%s] AA=%.3f±%.3f nm² | CG=%.3f±%.3f nm² | diff=%+.3f nm² (%+.1f%%)",
                mol_id, res["aa_sasa_mean"], res["aa_sasa_std"],
                res["cg_sasa_mean"], res["cg_sasa_std"],
                res["sasa_diff"], res["sasa_rel_err_pct"],
            )

    if not results:
        logger.warning("No molecules with both AA (aa_md/) and CG (cg_md/mdrun/) trajectories found.")
        return

    csv_path, report_path, report_md = write_sasa_outputs(results, out_csv)
    logger.info("Wrote SASA summary -> %s", csv_path)
    logger.info("Wrote SASA report -> %s", report_path)
    print("\n" + report_md)


if __name__ == "__main__":
    main()
