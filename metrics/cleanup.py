#!/usr/bin/env python
"""Clean up FE, SASA, and/or Wasserstein metric outputs for a benchmark set.

Deletes per-molecule caches/directories and merged summaries/reports/plots for
the selected metric target(s) while preserving AA MD (``aa_md/``), CG fitting
(``cg_md/``, ``<MOL>.itp``, ``fit_done.json``), input SDFs, and shared solvents.

Usage:
    # Preview what would be deleted for all metrics in active config work_dir
    python metrics/cleanup.py all --dry-run

    # Delete only FE data (per-molecule fe/ dirs, fe_result.json, summaries, FE plots)
    python metrics/cleanup.py fe

    # Delete SASA and Wasserstein data for a specific benchmark directory
    python metrics/cleanup.py sasa wass --work-dir metrics/mad

    # Delete FE data only for specific molecules
    python metrics/cleanup.py fe --mols XBZ 4NIAN

    # Keep SLURM logs when cleaning (logs are removed by default)
    python metrics/cleanup.py all --keep-logs
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from metrics.fe_config import (
    FAILED_JSON_NAME,
    FEConfig,
    apply_work_dir_override,
    load_config,
    refresh_failed_csv,
)

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s", force=True)
logger = logging.getLogger("metrics.cleanup")

VALID_TARGETS = ("fe", "sasa", "wass", "all")


def _path_size(path: Path) -> int:
    if not path.exists():
        return 0
    if path.is_file() or path.is_symlink():
        try:
            return path.stat().st_size
        except OSError:
            return 0
    total = 0
    for child in path.rglob("*"):
        if child.is_file() and not child.is_symlink():
            try:
                total += child.stat().st_size
            except OSError:
                pass
    return total


def _fmt_bytes(num_bytes: int) -> str:
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024.0 or unit == "TB":
            return f"{size:.1f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1024.0
    return f"{num_bytes} B"


def _collect_targets(
    cfg: FEConfig,
    targets: set[str],
    mol_ids: list[str] | None = None,
    keep_logs: bool = False,
) -> tuple[list[Path], list[tuple[str, str]]]:
    """Return ``(paths_to_delete, failure_prefixes_to_clear)``."""
    work_dir = cfg.work_dir
    mol_root = cfg.molecules_dir
    plots_dir = work_dir / "plots"

    paths: list[Path] = []
    failure_clears: list[tuple[str, str]] = []

    # Resolve target molecule directories
    if mol_root.exists():
        if mol_ids:
            mol_dirs = [mol_root / m for m in mol_ids if (mol_root / m).is_dir()]
        else:
            mol_dirs = sorted(d for d in mol_root.iterdir() if d.is_dir())
    else:
        mol_dirs = []

    # Per-molecule artifacts
    for mdir in mol_dirs:
        mid = mdir.name
        if "fe" in targets:
            for p in (mdir / "fe", mdir / "fe_result.json", mdir / "cg_meta.json"):
                if p.exists():
                    paths.append(p)
            failure_clears.append((mid, "fe_"))
        if "sasa" in targets:
            p = mdir / "sasa.json"
            if p.exists():
                paths.append(p)
            failure_clears.append((mid, "sasa"))
        if "wass" in targets:
            p = mdir / "wasserstein.json"
            if p.exists():
                paths.append(p)
            failure_clears.append((mid, "wass"))

    csv_dir = work_dir / "csv"
    # Work-dir merged summaries, reports, and plots (only when not scoped to specific --mols)
    if not mol_ids:
        if "fe" in targets:
            fe_top = [
                csv_dir / "fe_summary.csv",
                csv_dir / "fe_legs.csv",
                csv_dir / "bead_attribution_summary.csv",
                work_dir / "fe_summary.csv",
                work_dir / "fe_legs.csv",
                work_dir / "fe_report.md",
                work_dir / "bead_attribution_summary.csv",
                work_dir / "bead_attribution_report.md",
                plots_dir / "fe_octanol_parity.png",
                plots_dir / "error_by_size.png",
                plots_dir / "estimator_comparison.png",
                plots_dir / "metrics_B_fe_octanol.png",
                plots_dir / "metrics_B_fe_octanol_updated.png",
                plots_dir / "bead_attribution.png",
                plots_dir / "dhdl_profiles",
            ]
            paths.extend(p for p in fe_top if p.exists())
        if "sasa" in targets:
            sasa_top = [
                csv_dir / "sasa_summary.csv",
                work_dir / "sasa_summary.csv",
                work_dir / "sasa_report.md",
                plots_dir / "metrics_A_sasa.png",
            ]
            paths.extend(p for p in sasa_top if p.exists())
        if "wass" in targets:
            wass_top = [
                csv_dir / "wasserstein_summary.csv",
                csv_dir / "wasserstein_terms.csv",
                work_dir / "wasserstein_summary.csv",
                work_dir / "wasserstein_terms.csv",
                work_dir / "wasserstein_report.md",
                plots_dir / "metrics_C_wasserstein.png",
            ]
            paths.extend(p for p in wass_top if p.exists())
        if targets == {"fe", "sasa", "wass"}:
            for p in (
                work_dir / "metrics_overview.png",
                plots_dir / "metrics_overview.png",
                plots_dir / "metrics_overview_updated.png",
            ):
                if p.exists():
                    paths.append(p)

        if not keep_logs:
            slurm_dir = work_dir / "slurm_logs"
            if slurm_dir.is_dir():
                if targets == {"fe", "sasa", "wass"}:
                    paths.extend(sorted(slurm_dir.iterdir()))
                else:
                    if "fe" in targets:
                        paths.extend(sorted(slurm_dir.glob("fe_*")))
                    if "sasa" in targets:
                        paths.extend(sorted(slurm_dir.glob("sasa_*")))

    # Deduplicate preserving order
    seen: set[Path] = set()
    unique_paths: list[Path] = []
    for p in paths:
        rp = p.resolve()
        if rp not in seen:
            seen.add(rp)
            unique_paths.append(p)

    return unique_paths, failure_clears


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Delete FE, SASA, and/or Wasserstein metric outputs (separately or all)."
    )
    parser.add_argument(
        "targets",
        nargs="+",
        choices=VALID_TARGETS,
        help="Metric data to delete: one or more of 'fe', 'sasa', 'wass', or 'all'.",
    )
    parser.add_argument("--config", type=str, default=None, help="Path to metrics/config.yaml")
    parser.add_argument(
        "-w",
        "--work-dir",
        type=str,
        default=None,
        help="Override benchmark work_dir (e.g. metrics/mad or mad, metrics/test_set_1)",
    )
    parser.add_argument(
        "--mols",
        nargs="+",
        default=None,
        help="Only clean per-molecule data for these mol_ids (preserves top-level summaries)",
    )
    parser.add_argument(
        "--keep-logs",
        action="store_true",
        help="Keep SLURM logs under slurm_logs/ (by default matching SLURM logs are deleted)",
    )
    parser.add_argument(
        "-n",
        "--dry-run",
        action="store_true",
        help="Preview files/directories that would be deleted without modifying disk",
    )
    parser.add_argument(
        "--sizes",
        action="store_true",
        help="Compute total disk size before deleting (slower on parallel filesystems)",
    )
    parser.add_argument(
        "-j",
        "--workers",
        type=int,
        default=16,
        help="Parallel deletion threads (default: 16)",
    )
    args = parser.parse_args()

    try:
        cfg = apply_work_dir_override(load_config(args.config), args.work_dir)
    except FileNotFoundError as exc:
        logger.error("%s", exc)
        sys.exit(1)

    target_set: set[str] = set()
    for t in args.targets:
        if t == "all":
            target_set.update(("fe", "sasa", "wass"))
        else:
            target_set.add(t)

    paths, failure_clears = _collect_targets(
        cfg,
        targets=target_set,
        mol_ids=args.mols,
        keep_logs=args.keep_logs,
    )

    n_dirs = sum(1 for p in paths if p.is_dir() and not p.is_symlink())
    n_files = len(paths) - n_dirs
    size_str = f" ({_fmt_bytes(sum(_path_size(p) for p in paths))})" if args.sizes else ""

    scope = f"mols={args.mols}" if args.mols else "all molecules + summaries/plots"
    logger.info(
        "Cleanup target=%s | work_dir=%s | scope=%s | matched=%d dirs, %d files%s",
        ",".join(sorted(target_set)),
        cfg.work_dir,
        scope,
        n_dirs,
        n_files,
        size_str,
    )

    if not paths:
        logger.info("Nothing to delete.")
        return

    if args.dry_run:
        for p in paths[:40]:
            kind = "DIR " if p.is_dir() and not p.is_symlink() else "FILE"
            rel = p.relative_to(cfg.work_dir) if p.is_relative_to(cfg.work_dir) else p
            logger.info("  [DRY-RUN] %s %s", kind, rel)
        if len(paths) > 40:
            logger.info("  [DRY-RUN] ... and %d more entries", len(paths) - 40)
        return

    def _delete_one(p: Path) -> int:
        if not p.exists() and not p.is_symlink():
            return 0
        if p.is_dir() and not p.is_symlink():
            shutil.rmtree(p, ignore_errors=False)
        else:
            p.unlink(missing_ok=True)
        return 1

    max_workers = max(1, min(args.workers, len(paths)))
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        removed = sum(pool.map(_delete_one, paths))

    # Clear matching failed.json entries in one pass, then refresh failed.csv once
    prefixes_by_mol: dict[str, list[str]] = {}
    for mid, prefix in failure_clears:
        prefixes_by_mol.setdefault(mid, []).append(prefix)

    cleared_any = False
    for mid, prefixes in prefixes_by_mol.items():
        fail_path = cfg.molecules_dir / mid / FAILED_JSON_NAME
        if not fail_path.exists():
            continue
        try:
            step = str(json.loads(fail_path.read_text(encoding="utf-8")).get("failed_step", ""))
        except Exception:
            step = ""
        if any(step.startswith(pref) for pref in prefixes):
            fail_path.unlink(missing_ok=True)
            cleared_any = True

    if cleared_any:
        refresh_failed_csv(cfg, audit_disk=False)

    logger.info(
        "Removed %d entries%s from %s.",
        removed,
        size_str,
        cfg.work_dir,
    )


if __name__ == "__main__":
    main()
