#!/usr/bin/env python
"""Batch SLURM submission & execution for AA vs. CG metrics (SASA and Wasserstein).

Splits selected molecules into batches of ``n`` molecules (default ``n=20``)
and submits each batch via ``reforge.cli.dojob`` / ``sbatch`` (using
``metrics/run_fe_job.sh``).

By default, each batch worker computes **both** SASA and bonded Wasserstein
distances for its molecules (skips already-completed metrics unless ``--force``),
saves atomic per-molecule caches (``<mol_dir>/sasa.json`` and
``<mol_dir>/wasserstein.json`` so parallel SLURM jobs never race), and
atomically refreshes summary CSVs and markdown reports in ``<work_dir>/``.

Usage:
    # Preview batches of 20 without submitting (runs both sasa + wass; skips completed)
    python metrics/submit_metrics_batches.py --dry-run --require-traj

    # Submit batches of 20 (default: 1 CPU, 2G RAM, 01:00:00 on htc)
    python metrics/submit_metrics_batches.py --require-traj

    # Run only one metric (sasa or wass)
    python metrics/submit_metrics_batches.py --metrics wass -n 20
    python metrics/submit_metrics_batches.py --metrics sasa --max-frames 0 --cg-probe 0.191 --force

    # Merge cached per-molecule JSON files into summary CSVs/reports only
    python metrics/submit_metrics_batches.py --merge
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
from metrics.calc_wasserstein import (
    WASS_CACHE_NAME,
    compute_and_cache_for_molecule as compute_and_cache_wass,
    merge_cached_wasserstein,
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
logger = logging.getLogger("metrics.batch")

ALL_METRICS = ("sasa", "wass")


def _chunked(items: list[Any], size: int) -> list[list[Any]]:
    return [items[i : i + size] for i in range(0, len(items), size)]


def _is_sasa_completed(mol_id: str, cfg: FEConfig) -> bool:
    return (cfg.molecules_dir / mol_id / SASA_CACHE_NAME).exists()


def _is_wass_completed(mol_id: str, cfg: FEConfig) -> bool:
    return (cfg.molecules_dir / mol_id / WASS_CACHE_NAME).exists()


def _has_wass_inputs(mol_dir: Path, mol_id: str) -> bool:
    return (
        (mol_dir / "internal_coords.pkl").exists()
        and (mol_dir / f"{mol_id}.itp").exists()
        and (mol_dir / "cg_md" / "mdrun" / "topology.pdb").exists()
        and (mol_dir / "cg_md" / "mdrun" / "samples.xtc").exists()
    )


def _has_any_inputs(mol_id: str, metrics: list[str], cfg: FEConfig) -> bool:
    mol_dir = cfg.molecules_dir / mol_id
    if "sasa" in metrics and has_sasa_trajectories(mol_dir, mol_id):
        return True
    if "wass" in metrics and _has_wass_inputs(mol_dir, mol_id):
        return True
    return False


def _is_all_completed(mol_id: str, metrics: list[str], cfg: FEConfig) -> bool:
    if "sasa" in metrics and not _is_sasa_completed(mol_id, cfg):
        return False
    if "wass" in metrics and not _is_wass_completed(mol_id, cfg):
        return False
    return True


def run_metrics_batch_worker(
    mol_ids: list[str],
    cfg: FEConfig,
    metrics: list[str] | None = None,
    aa_probe: float = 0.14,
    cg_probe: float = 0.14,
    ndots: int = 960,
    max_frames: int = 200,
    wass_step: int = 1,
    force: bool = False,
    merge: bool = True,
) -> None:
    metrics = list(metrics or ALL_METRICS)
    run_sasa = "sasa" in metrics
    run_wass = "wass" in metrics

    manifest = {m["mol_id"]: m for m in load_test_set(cfg.set_csv)}
    succeeded: list[str] = []
    skipped: list[str] = []
    failed: list[tuple[str, str]] = []

    logger.info(
        "Starting metrics batch (%s) of %d molecules (%s) | aa_probe=%.3f nm | cg_probe=%.3f nm | ndots=%d | max_frames=%d | wass_step=%d",
        ",".join(metrics),
        len(mol_ids),
        ", ".join(mol_ids),
        aa_probe,
        cg_probe,
        ndots,
        max_frames,
        wass_step,
    )

    for mol_id in mol_ids:
        mol_dir = cfg.molecules_dir / mol_id
        meta = manifest.get(mol_id, {})
        mol_ok = False
        mol_failed = False
        mol_errors: list[str] = []

        if run_sasa:
            if not force and _is_sasa_completed(mol_id, cfg):
                logger.info("[%s] SASA cache %s already exists, skipping.", mol_id, SASA_CACHE_NAME)
                mol_ok = True
            elif not has_sasa_trajectories(mol_dir, mol_id):
                logger.warning("[%s] Missing AA/CG trajectories or ITP for SASA, skipping.", mol_id)
            else:
                try:
                    res = compute_molecule_sasa(
                        mol_dir,
                        mol_id,
                        aa_probe_nm=aa_probe,
                        cg_probe_nm=cg_probe,
                        n_points=ndots,
                        max_frames=max_frames,
                    )
                    if res is not None:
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
                        mol_ok = True
                        logger.info(
                            "[%s] SASA: AA=%.3f±%.3f nm² | CG=%.3f±%.3f nm² | diff=%+.3f nm² (%+.1f%%)",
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
                    mol_failed = True
                    mol_errors.append(f"sasa: {exc}")

        if run_wass:
            if not force and _is_wass_completed(mol_id, cfg):
                logger.info("[%s] Wasserstein cache %s already exists, skipping.", mol_id, WASS_CACHE_NAME)
                mol_ok = True
            elif not _has_wass_inputs(mol_dir, mol_id):
                logger.warning("[%s] Missing internal_coords.pkl / ITP / CG traj for Wasserstein, skipping.", mol_id)
            else:
                try:
                    wres = compute_and_cache_wass(
                        mol_id, cfg, meta=meta, step=wass_step, refresh_merged=False,
                    )
                    if wres is not None:
                        clear_failure(cfg, mol_id, step_prefix="wass")
                        mol_ok = True
                        logger.info(
                            "[%s] W1: bonds=%s (n=%d) | angles=%s (n=%d) | dihedrals=%s (n=%d)",
                            mol_id,
                            wres["bond_wass_mean"],
                            wres["n_bonds"],
                            wres["angle_wass_mean"],
                            wres["n_angles"],
                            wres["dihedral_wass_mean"],
                            wres["n_dihedrals"],
                        )
                except Exception as exc:
                    logger.error("[%s] Wasserstein failed: %s", mol_id, exc)
                    logger.debug(traceback.format_exc())
                    record_failure(cfg, mol_id, "wass", str(exc))
                    mol_failed = True
                    mol_errors.append(f"wass: {exc}")

        if mol_failed:
            failed.append((mol_id, "; ".join(mol_errors)))
        elif mol_ok:
            succeeded.append(mol_id)
        else:
            skipped.append(mol_id)

    if merge:
        if run_sasa:
            merged, csv_path, report_path, _ = merge_cached_sasa(cfg)
            if merged:
                logger.info("Refreshed merged SASA outputs (%d molecules) -> %s, %s", len(merged), csv_path, report_path)
        if run_wass:
            sum_rows, _, sum_csv, terms_csv, report_path, _ = merge_cached_wasserstein(cfg)
            if sum_rows:
                logger.info(
                    "Refreshed merged Wasserstein outputs (%d molecules) -> %s, %s, %s",
                    len(sum_rows), sum_csv, terms_csv, report_path,
                )

    logger.info(
        "Metrics batch finished: %d/%d succeeded; %d skipped; %d failed (%s)",
        len(succeeded),
        len(mol_ids),
        len(skipped),
        len(failed),
        ", ".join(f"{m}: {e}" for m, e in failed) if failed else "none",
    )
    if failed and not succeeded:
        sys.exit(1)


def submit_metrics_batches(args: argparse.Namespace, cfg: FEConfig) -> None:
    metrics = list(dict.fromkeys(args.metrics))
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
        mol_ids = [m for m in mol_ids if _has_any_inputs(m, metrics, cfg)]
        logger.info("Filtered to %d/%d molecules with required inputs for %s.", len(mol_ids), before, ",".join(metrics))
        if not mol_ids:
            logger.warning("No molecules have completed trajectories/inputs yet for %s.", ",".join(metrics))
            return

    if not args.force:
        before = len(mol_ids)
        mol_ids = [m for m in mol_ids if not _is_all_completed(m, metrics, cfg)]
        logger.info(
            "Skipping %d molecules with all requested metrics cached (%s) (%d remaining).",
            before - len(mol_ids),
            ",".join(metrics),
            len(mol_ids),
        )
        if not mol_ids:
            logger.info("All selected molecules already have cached results for %s. Run with --merge or --force.", ",".join(metrics))
            return

    batches = _chunked(mol_ids, args.batch_size)
    job_script = FE_DIR / "run_fe_job.sh"
    if not job_script.exists():
        raise FileNotFoundError(f"Missing SLURM wrapper script: {job_script}")

    slurm_log_dir = cfg.work_dir / "slurm_logs"
    slurm_log_dir.mkdir(parents=True, exist_ok=True)

    metrics_slurm = cfg.slurm.get("metrics") or cfg.slurm.get("sasa") or {}
    if not isinstance(metrics_slurm, dict):
        metrics_slurm = {}
    partition = args.partition or metrics_slurm.get("partition", cfg.slurm.get("partition", "htc"))
    qos = args.qos or metrics_slurm.get("qos", cfg.slurm.get("qos", "public"))
    wall_time = args.time or metrics_slurm.get("time", "01:00:00")
    cpus = str(args.cpus or metrics_slurm.get("cpus_per_task", 1))
    mem = args.mem or metrics_slurm.get("mem", "2G")
    gres = args.gres if args.gres is not None else metrics_slurm.get("gres", "")

    logger.info(
        "Prepared %d metrics batches (%s, batch_size=%d) covering %d molecules | mode=%s",
        len(batches),
        ",".join(metrics),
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
        tag = f"met_b{b_idx:03d}_{batch[0]}-{batch[-1]}"
        py_args = [
            str(FE_DIR / "submit_metrics_batches.py"),
            "--run-batch",
            "--config", str(cfg_snapshot),
            "--metrics", *metrics,
            "--mols", *batch,
            "--aa-probe", str(args.aa_probe),
            "--cg-probe", str(args.cg_probe),
            "--ndots", str(args.ndots),
            "--max-frames", str(args.max_frames),
            "--wass-step", str(args.wass_step),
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
                "Submitting metrics batch %02d/%02d (%d mols: %s..%s)...",
                b_idx, len(batches), len(batch), batch[0], batch[-1],
            )
            dojob(not args.local, str(job_script), *py_args, **sb_kwargs)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Submit AA vs. CG metrics (SASA and Wasserstein) in SLURM batches (default n=20)."
    )
    parser.add_argument("--config", type=str, default=None, help="Path to metrics/config.yaml")
    parser.add_argument("-w", "--work-dir", type=str, default=None, help="Override work_dir (e.g. metrics/mad or mad; auto-matches datasets/<name>/<name>.csv)")
    parser.add_argument("-n", "--batch-size", type=int, default=20, help="Molecules per SLURM job (default: 20)")
    parser.add_argument(
        "--metrics", nargs="+", default=list(ALL_METRICS), choices=list(ALL_METRICS),
        help="Metrics to compute per molecule (default: sasa wass)",
    )
    parser.add_argument("--subset", type=str, default=None, choices=["smiles_sized", "sdf_random"])
    parser.add_argument("--mols", nargs="+", default=None, help="Specific mol_id list")
    parser.add_argument("--limit", type=int, default=None, help="Max molecules to include")
    parser.add_argument("--require-traj", action="store_true", help="Only include molecules with inputs for at least one requested metric")
    parser.add_argument("--skip-completed", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--force", action="store_true", help="Recompute metrics even if cached JSON files exist")
    # SASA options
    parser.add_argument("--aa-probe", type=float, default=0.14, help="Probe radius in nm for AA SASA (default: 0.14)")
    parser.add_argument("--cg-probe", type=float, default=0.14, help="Probe radius in nm for CG SASA (default: 0.14; AutoMartini uses 0.191)")
    parser.add_argument("--ndots", type=int, default=960, help="Shrake-Rupley sphere points per atom/bead (default: 960)")
    parser.add_argument("--max-frames", type=int, default=200, help="Max strided frames per trajectory for SASA (0 = all, default: 200)")
    # Wasserstein options
    parser.add_argument("--wass-step", type=int, default=1, help="CG trajectory frame stride for Wasserstein (default: 1)")
    # SLURM overrides
    parser.add_argument("--time", type=str, default=None, help="SLURM wall time (default: 01:00:00)")
    parser.add_argument("--cpus", type=int, default=None, help="SLURM cpus-per-task (default: 1)")
    parser.add_argument("--mem", type=str, default=None, help="SLURM memory (default: 2G)")
    parser.add_argument("--partition", type=str, default=None, help="SLURM partition (default: htc)")
    parser.add_argument("--qos", type=str, default=None, help="SLURM QoS (default: public)")
    parser.add_argument("--gres", type=str, default=None, help="SLURM gres (default: none / CPU)")
    # Modes
    parser.add_argument("--merge", action="store_true", help="Only merge cached sasa.json / wasserstein.json files into summary CSVs/reports")
    parser.add_argument("--no-merge", action="store_true", help="Skip auto-merging summary CSVs/reports at the end of each batch")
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

    metrics = list(dict.fromkeys(args.metrics))
    if args.merge:
        if "sasa" in metrics:
            merged, csv_path, report_path, report_md = merge_cached_sasa(
                cfg, subset=args.subset, mol_ids=args.mols,
            )
            if not merged:
                logger.warning("No cached %s files found under %s.", SASA_CACHE_NAME, cfg.molecules_dir)
            else:
                logger.info("Merged SASA (%d molecules) -> %s, %s", len(merged), csv_path, report_path)
                print("\n" + report_md)
        if "wass" in metrics:
            sum_rows, _, sum_csv, terms_csv, report_path, report_md = merge_cached_wasserstein(
                cfg, subset=args.subset, mol_ids=args.mols,
            )
            if not sum_rows:
                logger.warning("No cached %s files found under %s.", WASS_CACHE_NAME, cfg.molecules_dir)
            else:
                logger.info("Merged Wasserstein (%d molecules) -> %s, %s, %s", len(sum_rows), sum_csv, terms_csv, report_path)
                print("\n" + report_md)
        return

    if args.run_batch:
        if not args.mols:
            parser.error("--run-batch requires --mols")
        run_metrics_batch_worker(
            mol_ids=args.mols,
            cfg=cfg,
            metrics=metrics,
            aa_probe=args.aa_probe,
            cg_probe=args.cg_probe,
            ndots=args.ndots,
            max_frames=args.max_frames,
            wass_step=args.wass_step,
            force=args.force,
            merge=not args.no_merge,
        )
    else:
        submit_metrics_batches(args, cfg)


if __name__ == "__main__":
    main()
