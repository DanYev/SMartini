#!/usr/bin/env python
"""Batch SLURM submission & execution for AA vs. CG SASA calculations.

Splits selected molecules into batches of ``n`` molecules (default ``n=20``)
and submits each batch via ``reforge.cli.dojob`` / ``sbatch`` (using
``metrics/run_fe_job.sh``).

Each batch worker computes AA and CG SASA for its molecules, saves an atomic
per-molecule cache ``<mol_dir>/sasa.json`` (so parallel SLURM jobs never race),
and atomically refreshes ``metrics/work/sasa_summary.csv`` and
``sasa_report.md``.

Usage:
    # Preview SASA batches of 20 without submitting
    python metrics/submit_sasa_batches.py --dry-run --require-traj --skip-completed

    # Submit SASA batches of 20 (default: 1 CPU, 2G RAM, 01:00:00 on htc)
    python metrics/submit_sasa_batches.py --require-traj --skip-completed

    # Run all frames (no striding) with Auto-MartiniM3 CG probe (0.191 nm)
    python metrics/submit_sasa_batches.py -n 20 --max-frames 0 --cg-probe 0.191 --force

    # Merge cached per-molecule sasa.json files into summary CSV/report only
    python metrics/submit_sasa_batches.py --merge
"""

from __future__ import annotations

import argparse
import datetime
import logging
import sys
import traceback
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from reforge.cli import dojob

from metrics.calc_sasa import (
    SASA_CACHE_NAME,
    compute_molecule_sasa,
    has_sasa_trajectories,
    merge_cached_sasa,
    save_molecule_sasa_cache,
)
from metrics.fe_config import (
    FE_DIR,
    FEConfig,
    apply_work_dir_override,
    clear_failure,
    load_config,
    load_test_set,
    record_failure,
    snapshot_config,
)

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s", force=True)
logger = logging.getLogger("metrics.sasa_batch")


def _chunked(items: list[Any], size: int) -> list[list[Any]]:
    return [items[i : i + size] for i in range(0, len(items), size)]


def _is_sasa_completed(mol_id: str, cfg: FEConfig) -> bool:
    return (cfg.molecules_dir / mol_id / SASA_CACHE_NAME).exists()


def run_sasa_batch_worker(
    mol_ids: list[str],
    cfg: FEConfig,
    aa_probe: float = 0.14,
    cg_probe: float = 0.14,
    ndots: int = 960,
    max_frames: int = 200,
    force: bool = False,
    merge: bool = True,
) -> None:
    manifest = {m["mol_id"]: m for m in load_test_set(cfg.set_csv)}
    succeeded: list[str] = []
    skipped: list[str] = []
    failed: list[tuple[str, str]] = []

    logger.info(
        "Starting SASA batch of %d molecules (%s) | aa_probe=%.3f nm | cg_probe=%.3f nm | ndots=%d | max_frames=%d",
        len(mol_ids),
        ", ".join(mol_ids),
        aa_probe,
        cg_probe,
        ndots,
        max_frames,
    )

    for mol_id in mol_ids:
        mol_dir = cfg.molecules_dir / mol_id
        if not force and _is_sasa_completed(mol_id, cfg):
            logger.info("[%s] SASA cache %s already exists, skipping.", mol_id, SASA_CACHE_NAME)
            succeeded.append(mol_id)
            continue

        if not has_sasa_trajectories(mol_dir, mol_id):
            logger.warning("[%s] Missing AA/CG trajectories or ITP, skipping.", mol_id)
            skipped.append(mol_id)
            continue

        try:
            res = compute_molecule_sasa(
                mol_dir,
                mol_id,
                aa_probe_nm=aa_probe,
                cg_probe_nm=cg_probe,
                n_points=ndots,
                max_frames=max_frames,
            )
            if res is None:
                skipped.append(mol_id)
                continue

            meta = manifest.get(mol_id, {})
            row = {
                "mol_id": mol_id,
                "subset": meta.get("subset", ""),
                "name": meta.get("name", ""),
                "heavy_atoms": int(meta["heavy_atoms"]) if "heavy_atoms" in meta else "",
                "size_bin": meta.get("size_bin", ""),
                **res,
                "aa_probe_nm": aa_probe,
                "cg_probe_nm": cg_probe,
                "ndots": ndots,
                "max_frames": max_frames,
                "completed_at": datetime.datetime.now().isoformat(timespec="seconds"),
            }
            save_molecule_sasa_cache(mol_dir, row)
            clear_failure(cfg, mol_id, step_prefix="sasa")
            succeeded.append(mol_id)
            logger.info(
                "[%s] AA=%.3f±%.3f nm² | CG=%.3f±%.3f nm² | diff=%+.3f nm² (%+.1f%%)",
                mol_id,
                res["aa_sasa_mean"],
                res["aa_sasa_std"],
                res["cg_sasa_mean"],
                res["cg_sasa_std"],
                res["sasa_diff"],
                res["sasa_rel_err_pct"],
            )
        except Exception as exc:
            logger.error("[%s] SASA failed: %s", mol_id, exc)
            logger.debug(traceback.format_exc())
            record_failure(cfg, mol_id, "sasa", str(exc))
            failed.append((mol_id, str(exc)))

    if merge:
        merged, csv_path, report_path, _ = merge_cached_sasa(cfg)
        if merged:
            logger.info("Refreshed merged SASA outputs (%d molecules) -> %s, %s", len(merged), csv_path, report_path)

    logger.info(
        "SASA batch finished: %d/%d succeeded; %d skipped; %d failed (%s)",
        len(succeeded),
        len(mol_ids),
        len(skipped),
        len(failed),
        ", ".join(f"{m}: {e}" for m, e in failed) if failed else "none",
    )
    if failed and not succeeded:
        sys.exit(1)


def submit_sasa_batches(args: argparse.Namespace, cfg: FEConfig) -> None:
    rows = load_test_set(
        cfg.set_csv,
        subset=args.subset,
        mol_ids=args.mols,
        limit=args.limit,
    )
    if not rows:
        logger.error("No compounds matched selection in %s", cfg.set_csv)
        sys.exit(1)

    mol_ids = [r["mol_id"] for r in rows]
    if args.require_traj:
        before = len(mol_ids)
        mol_ids = [m for m in mol_ids if has_sasa_trajectories(cfg.molecules_dir / m, m)]
        logger.info("Filtered to %d/%d molecules with both AA & CG trajectories.", len(mol_ids), before)
        if not mol_ids:
            logger.warning("No molecules have completed AA & CG trajectories yet.")
            return

    if args.skip_completed and not args.force:
        before = len(mol_ids)
        mol_ids = [m for m in mol_ids if not _is_sasa_completed(m, cfg)]
        logger.info("Skipping %d molecules with cached %s (%d remaining).", before - len(mol_ids), SASA_CACHE_NAME, len(mol_ids))
        if not mol_ids:
            logger.info("All selected molecules already have cached SASA results. Run with --merge or --force.")
            return

    batches = _chunked(mol_ids, args.batch_size)
    job_script = FE_DIR / "run_fe_job.sh"
    if not job_script.exists():
        raise FileNotFoundError(f"Missing SLURM wrapper script: {job_script}")

    slurm_log_dir = cfg.work_dir / "slurm_logs"
    slurm_log_dir.mkdir(parents=True, exist_ok=True)

    sasa_slurm = cfg.slurm.get("sasa", {}) if isinstance(cfg.slurm.get("sasa"), dict) else {}
    partition = args.partition or sasa_slurm.get("partition", cfg.slurm.get("partition", "htc"))
    qos = args.qos or sasa_slurm.get("qos", cfg.slurm.get("qos", "public"))
    wall_time = args.time or sasa_slurm.get("time", "01:00:00")
    cpus = str(args.cpus or sasa_slurm.get("cpus_per_task", 1))
    mem = args.mem or sasa_slurm.get("mem", "2G")
    gres = args.gres if args.gres is not None else sasa_slurm.get("gres", "")

    logger.info(
        "Prepared %d SASA batches (batch_size=%d) covering %d molecules | mode=%s",
        len(batches),
        args.batch_size,
        len(mol_ids),
        "dry-run" if args.dry_run else ("local" if args.local else "slurm"),
    )

    cfg_snapshot = (
        (cfg.work_dir / "submitted_config.yaml").resolve()
        if args.dry_run
        else snapshot_config(cfg, args.config)
    )

    for b_idx, batch in enumerate(batches, start=1):
        tag = f"sasa_b{b_idx:03d}_{batch[0]}-{batch[-1]}"
        py_args = [
            str(FE_DIR / "submit_sasa_batches.py"),
            "--run-batch",
            "--config", str(cfg_snapshot),
            "--mols", *batch,
            "--aa-probe", str(args.aa_probe),
            "--cg-probe", str(args.cg_probe),
            "--ndots", str(args.ndots),
            "--max-frames", str(args.max_frames),
        ]
        if args.force:
            py_args.append("--force")
        if args.no_merge:
            py_args.append("--no-merge")

        sb_kwargs: dict[str, str] = {
            "p": partition,
            "q": qos,
            "t": wall_time,
            "c": cpus,
            "mem": mem,
            "J": tag,
            "o": str(slurm_log_dir / f"{tag}.%A.out"),
            "e": str(slurm_log_dir / f"{tag}.%A.err"),
        }
        if gres:
            sb_kwargs["gres"] = gres

        if args.dry_run:
            gres_str = f" --gres={gres}" if gres else ""
            logger.info(
                "[DRY-RUN] Batch %02d/%02d (%d mols: %s..%s): sbatch -p %s -q %s -t %s -c %s --mem=%s%s -J %s %s %s",
                b_idx, len(batches), len(batch), batch[0], batch[-1],
                partition, qos, wall_time, cpus, mem, gres_str, tag,
                job_script.name, " ".join(py_args),
            )
        else:
            logger.info(
                "Submitting SASA batch %02d/%02d (%d mols: %s..%s)...",
                b_idx, len(batches), len(batch), batch[0], batch[-1],
            )
            dojob(not args.local, str(job_script), *py_args, **sb_kwargs)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Submit AA vs. CG SASA calculations in SLURM batches (default n=20)."
    )
    parser.add_argument("--config", type=str, default=None, help="Path to metrics/config.yaml")
    parser.add_argument("-w", "--work-dir", type=str, default=None, help="Override work_dir (e.g. metrics/mad or mad; auto-matches datasets/<name>/<name>.csv)")
    parser.add_argument("-n", "--batch-size", type=int, default=20, help="Molecules per SLURM job (default: 20)")
    parser.add_argument("--subset", type=str, default=None, choices=["smiles_sized", "sdf_random"])
    parser.add_argument("--mols", nargs="+", default=None, help="Specific mol_id list")
    parser.add_argument("--limit", type=int, default=None, help="Max molecules to include")
    parser.add_argument("--require-traj", action="store_true", help="Only include molecules with both AA & CG trajectories")
    parser.add_argument("--skip-completed", action="store_true", help="Skip molecules that already have sasa.json")
    parser.add_argument("--force", action="store_true", help="Recompute SASA even if sasa.json exists")
    # SASA options
    parser.add_argument("--aa-probe", type=float, default=0.14, help="Probe radius in nm for AA SASA (default: 0.14)")
    parser.add_argument("--cg-probe", type=float, default=0.14, help="Probe radius in nm for CG SASA (default: 0.14; AutoMartini uses 0.191)")
    parser.add_argument("--ndots", type=int, default=960, help="Shrake-Rupley sphere points per atom/bead (default: 960)")
    parser.add_argument("--max-frames", type=int, default=200, help="Max strided frames per trajectory (0 = all, default: 200)")
    # SLURM overrides
    parser.add_argument("--time", type=str, default=None, help="SLURM wall time (default: 01:00:00)")
    parser.add_argument("--cpus", type=int, default=None, help="SLURM cpus-per-task (default: 1)")
    parser.add_argument("--mem", type=str, default=None, help="SLURM memory (default: 2G)")
    parser.add_argument("--partition", type=str, default=None, help="SLURM partition (default: htc)")
    parser.add_argument("--qos", type=str, default=None, help="SLURM QoS (default: public)")
    parser.add_argument("--gres", type=str, default=None, help="SLURM gres (default: none / CPU)")
    # Modes
    parser.add_argument("--merge", action="store_true", help="Only merge cached sasa.json files into summary CSV/report")
    parser.add_argument("--no-merge", action="store_true", help="Skip auto-merging summary CSV/report at the end of each batch")
    parser.add_argument("--dry-run", action="store_true", help="Preview batch commands without submitting")
    parser.add_argument("--local", action="store_true", help="Run locally via bash instead of sbatch")
    parser.add_argument("--run-batch", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.batch_size < 1:
        parser.error("--batch-size must be >= 1")

    try:
        cfg = apply_work_dir_override(load_config(args.config), args.work_dir)
    except FileNotFoundError as exc:
        logger.error("%s", exc)
        sys.exit(1)
    if args.merge:
        merged, csv_path, report_path, report_md = merge_cached_sasa(
            cfg, subset=args.subset, mol_ids=args.mols,
        )
        if not merged:
            logger.warning("No cached %s files found under %s.", SASA_CACHE_NAME, cfg.molecules_dir)
            return
        logger.info("Merged %d molecules -> %s, %s", len(merged), csv_path, report_path)
        print("\n" + report_md)
        return

    if args.run_batch:
        if not args.mols:
            parser.error("--run-batch requires --mols")
        run_sasa_batch_worker(
            mol_ids=args.mols,
            cfg=cfg,
            aa_probe=args.aa_probe,
            cg_probe=args.cg_probe,
            ndots=args.ndots,
            max_frames=args.max_frames,
            force=args.force,
            merge=not args.no_merge,
        )
    else:
        submit_sasa_batches(args, cfg)


if __name__ == "__main__":
    main()
