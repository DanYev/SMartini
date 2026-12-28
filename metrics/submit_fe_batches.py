#!/usr/bin/env python
"""Batch SLURM submission & execution for the Martini 3 free-energy workflow.

Splits selected compounds from ``datasets/test_set/test_set.csv`` into batches
of ``n`` molecules (default ``n=5``) and submits one SLURM job per batch via
``reforge.cli.sbatch`` (using ``metrics/run_fe_job.sh``).

Each batch job executes ``cg -> setup -> run`` sequentially for the molecules
in that batch (continuing past any individual molecule failure and skipping
already-completed lambda windows).

Usage:
    # Preview batches without submitting (skips completed by default)
    python metrics/submit_fe_batches.py --dry-run

    # Submit all fitted compounds in batches of 5 (20 SLURM jobs)
    python metrics/submit_fe_batches.py --require-fitted

    # Custom batch size, subset, or SLURM wall time (htc max is 04:00:00; use --partition public for >4h)
    python metrics/submit_fe_batches.py -n 5 --subset smiles_sized --time 04:00:00

    # Run locally instead of sbatch (for testing)
    python metrics/submit_fe_batches.py --local --mols SMI006 SDF001 -n 2
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import sys
import traceback
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from reforge.cli import dojob

from metrics.fe_config import (
    FE_DIR,
    FE_SCRIPTS_DIR,
    FEConfig,
    apply_work_dir_override,
    clear_failure,
    load_config,
    load_test_set,
    record_failure,
    snapshot_config,
)

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s", force=True)
logger = logging.getLogger("fe.batch")


def _load_step_module(filename: str, mod_name: str):
    script_path = FE_SCRIPTS_DIR / filename
    spec = importlib.util.spec_from_file_location(mod_name, script_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load {script_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _is_mol_completed(mol_id: str, solvents: list[str], cfg: FEConfig) -> bool:
    """Return True if all lambda prod_dhdl.xvg files exist for all requested solvents."""
    for solvent in solvents:
        leg_dir = cfg.molecules_dir / mol_id / "fe" / solvent
        meta_path = leg_dir / "fe_leg_meta.json"
        if not meta_path.exists():
            return False
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        n_states = int(meta["n_states"])
        for idx in range(n_states):
            lam_dir = leg_dir / f"lambda_{idx:02d}"
            if not (lam_dir / "prod_dhdl.xvg").exists() or not (lam_dir / "prod.gro").exists():
                return False
    return True


def _chunked(items: list[Any], size: int) -> list[list[Any]]:
    return [items[i : i + size] for i in range(0, len(items), size)]


def run_batch_worker(
    mol_ids: list[str],
    solvents: list[str],
    stages: list[str],
    cfg: FEConfig,
    eq_nsteps: int | None = None,
    prod_nsteps: int | None = None,
    ntomp: int | None = None,
    force: bool = False,
) -> None:
    """Execute requested pipeline stages for a batch of molecules inside a job."""
    rows_by_id = {r["mol_id"]: r for r in load_test_set(cfg.set_csv)}

    mod_cg = _load_step_module("1_cg_molecules.py", "fe_step1_cg") if "cg" in stages else None
    mod_setup = _load_step_module("2_setup_fe.py", "fe_step2_setup") if "setup" in stages else None
    mod_run = _load_step_module("3_run_fe.py", "fe_step3_run") if "run" in stages else None
    mod_analyze = _load_step_module("4_analyze_fe.py", "fe_step4_analyze") if "run" in stages else None

    succeeded: list[str] = []
    failed: list[tuple[str, str]] = []

    logger.info(
        "Starting batch of %d molecules (%s) | stages=%s | solvents=%s",
        len(mol_ids), ", ".join(mol_ids), stages, solvents,
    )

    for mol_id in mol_ids:
        row = rows_by_id.get(mol_id)
        if row is None:
            logger.error("[%s] Not found in %s", mol_id, cfg.set_csv)
            failed.append((mol_id, "not in manifest"))
            continue

        current_step = "fe_cg"
        try:
            if mod_cg is not None:
                current_step = "fe_cg"
                mod_cg.coarse_grain_one(row, cfg, force=force)

            if mod_setup is not None:
                for solvent in solvents:
                    current_step = f"fe_setup_{solvent}"
                    mod_setup.setup_leg(
                        mol_id, solvent, cfg, prod_nsteps=prod_nsteps, force=force
                    )

            if mod_run is not None:
                for solvent in solvents:
                    current_step = f"fe_run_{solvent}"
                    mod_run.run_leg_local(
                        mol_id,
                        solvent,
                        cfg,
                        eq_nsteps=eq_nsteps,
                        prod_nsteps=prod_nsteps,
                        ntomp=ntomp,
                        skip_existing=not force,
                    )

            clear_failure(cfg, mol_id, step_prefix="fe_")
            succeeded.append(mol_id)
            logger.info("[%s] Batch stages completed successfully.", mol_id)

            if mod_analyze is not None and "water" in solvents and "octanol" in solvents:
                try:
                    mod_analyze.analyze_and_cache_molecule(
                        row, cfg, use_gmx_bar=False, plots_dir=None, force=force,
                    )
                except Exception as a_exc:
                    logger.warning("[%s] Post-run FE analysis failed (non-fatal): %s", mol_id, a_exc)
        except (Exception, SystemExit) as exc:
            err_msg = f"SystemExit({exc.code})" if isinstance(exc, SystemExit) else str(exc)
            logger.error("[%s] Failed at %s: %s", mol_id, current_step, err_msg)
            logger.debug(traceback.format_exc())
            record_failure(cfg, mol_id, current_step, err_msg)
            failed.append((mol_id, err_msg))

    if mod_analyze is not None and succeeded:
        try:
            merged, _ = mod_analyze.merge_cached_fe(cfg, make_plots=False)
            if merged:
                logger.info("Refreshed merged FE summary (%d molecules).", len(merged))
        except Exception as m_exc:
            logger.warning("Failed to refresh merged FE summary (non-fatal): %s", m_exc)

    logger.info(
        "Batch finished: %d/%d succeeded (%s); %d failed (%s)",
        len(succeeded),
        len(mol_ids),
        ", ".join(succeeded) if succeeded else "none",
        len(failed),
        ", ".join(f"{m}: {e}" for m, e in failed) if failed else "none",
    )
    if failed and not succeeded:
        sys.exit(1)


def submit_batches(args: argparse.Namespace, cfg: FEConfig) -> None:
    if not args.dry_run and ("setup" in args.stages or "run" in args.stages):
        missing = [
            p for s, p in [("water", cfg.water_box_path), ("octanol", cfg.octanol_box_path)]
            if s in args.solvents and not p.exists()
        ]
        if missing:
            logger.error(
                "Missing equilibrated solvent box(es): %s. Run `python metrics/free_energy/0_prep_solvents.py` first.",
                ", ".join(str(p) for p in missing),
            )
            sys.exit(1)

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
    if args.require_fitted:
        before = len(mol_ids)
        mol_ids = [
            m
            for m in mol_ids
            if (cfg.molecules_dir / m / f"{m}.itp").exists()
            and (cfg.molecules_dir / m / "fit_done.json").exists()
        ]
        logger.info("Filtered to %d/%d molecules with completed bonded fit (fit_done.json + <MOL>.itp).", len(mol_ids), before)
        if not mol_ids:
            logger.warning("No completed fitted molecules found yet. Run submit_fit_batches.py first.")
            return
    if not args.force:
        before = len(mol_ids)
        mol_ids = [m for m in mol_ids if not _is_mol_completed(m, args.solvents, cfg)]
        logger.info("Skipping %d already-completed molecules (%d remaining).", before - len(mol_ids), len(mol_ids))
        if not mol_ids:
            logger.info("All selected molecules are already complete. Use --force to recompute.")
            return

    batches = _chunked(mol_ids, args.batch_size)
    job_script = FE_DIR / "run_fe_job.sh"
    if not job_script.exists():
        raise FileNotFoundError(f"Missing SLURM wrapper script: {job_script}")

    slurm_log_dir = cfg.work_dir / "slurm_logs"
    slurm_log_dir.mkdir(parents=True, exist_ok=True)

    slurm_cfg = cfg.slurm
    wall_time = args.time or slurm_cfg.get("batch_time", slurm_cfg.get("time", "04:00:00"))
    cpus = str(args.cpus or slurm_cfg.get("cpus_per_task", cfg.ntomp))
    mem = args.mem or slurm_cfg.get("mem", "2G")
    partition = args.partition or slurm_cfg.get("partition", "htc")
    qos = args.qos or slurm_cfg.get("qos", "public")
    gres = args.gres if args.gres is not None else slurm_cfg.get("gres", "")

    logger.info(
        "Prepared %d batches (batch_size=%d) covering %d molecules | mode=%s",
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
        tag = f"fe_b{b_idx:03d}_{batch[0]}-{batch[-1]}"
        py_args = [
            str(FE_DIR / "submit_fe_batches.py"),
            "--run-batch",
            "--config", str(cfg_snapshot),
            "--mols", *batch,
            "--stages", *args.stages,
            "--solvents", *args.solvents,
        ]
        if args.eq_nsteps is not None:
            py_args.extend(["--eq-nsteps", str(args.eq_nsteps)])
        if args.prod_nsteps is not None:
            py_args.extend(["--prod-nsteps", str(args.prod_nsteps)])
        effective_ntomp = args.ntomp if args.ntomp is not None else args.cpus
        if effective_ntomp is not None:
            py_args.extend(["--ntomp", str(effective_ntomp)])
        if args.force:
            py_args.append("--force")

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
            logger.info(
                "[DRY-RUN] Batch %02d/%02d (%s): sbatch -p %s -q %s -t %s -c %s --mem=%s -J %s %s %s",
                b_idx, len(batches), ", ".join(batch),
                partition, qos, wall_time, cpus, mem, tag,
                job_script.name, " ".join(py_args),
            )
        else:
            logger.info(
                "Submitting batch %02d/%02d (%d mols: %s)...",
                b_idx, len(batches), len(batch), ", ".join(batch),
            )
            dojob(not args.local, str(job_script), *py_args, **sb_kwargs)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Submit Martini 3 FE calculations to SLURM in batches (default n=3)."
    )
    parser.add_argument("--config", type=str, default=None, help="Path to metrics/config.yaml")
    parser.add_argument("-w", "--work-dir", type=str, default=None, help="Override work_dir (e.g. metrics/mad or mad; auto-matches datasets/<name>/<name>.csv)")
    parser.add_argument("-n", "--batch-size", type=int, default=2, help="Molecules per SLURM job (default: 2)")
    parser.add_argument("--subset", type=str, default=None, choices=["smiles_sized", "sdf_random"])
    parser.add_argument("--mols", nargs="+", default=None, help="Specific mol_id list")
    parser.add_argument("--limit", type=int, default=None, help="Max molecules to include")
    parser.add_argument(
        "--stages", nargs="+", default=["cg", "setup", "run"], choices=["cg", "setup", "run"],
        help="Pipeline stages to execute inside each batch (default: cg setup run)",
    )
    parser.add_argument(
        "--solvents", nargs="+", default=["water", "octanol"], choices=["water", "octanol"],
        help="Solvent legs to run (default: water octanol)",
    )
    parser.add_argument("--require-fitted", action="store_true", help="Only include molecules with an AA-fitted <MOL>.itp")
    parser.add_argument("--skip-completed", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--eq-nsteps", type=int, default=None, help="Override EQ nsteps")
    parser.add_argument("--prod-nsteps", type=int, default=None, help="Override PROD nsteps")
    parser.add_argument("--ntomp", type=int, default=None, help="Override OpenMP threads per mdrun")
    parser.add_argument("--force", action="store_true", help="Re-run even if outputs exist")
    # SLURM overrides
    parser.add_argument("--time", type=str, default=None, help="SLURM wall time (default from config: 04:00:00 for htc)")
    parser.add_argument("--cpus", type=int, default=None, help="SLURM cpus-per-task")
    parser.add_argument("--mem", type=str, default=None, help="SLURM memory (default from config: 2G)")
    parser.add_argument("--partition", type=str, default=None, help="SLURM partition")
    parser.add_argument("--qos", type=str, default=None, help="SLURM QoS")
    parser.add_argument("--gres", type=str, default=None, help="SLURM gres (e.g. gpu:1)")
    # Execution modes
    parser.add_argument("--dry-run", action="store_true", help="Print batch submission commands without running")
    parser.add_argument("--local", action="store_true", help="Run batches locally via bash instead of sbatch")
    parser.add_argument("--run-batch", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.batch_size < 1:
        parser.error("--batch-size must be >= 1")

    try:
        cfg = apply_work_dir_override(
            load_config(args.config),
            args.work_dir,
            must_exist=True,
            allow_dataset_manifest=("cg" in args.stages and not args.require_fitted),
        )
    except FileNotFoundError as exc:
        logger.error("%s", exc)
        sys.exit(1)

    if args.run_batch:
        if not args.mols:
            parser.error("--run-batch requires --mols")
        run_batch_worker(
            mol_ids=args.mols,
            solvents=args.solvents,
            stages=args.stages,
            cfg=cfg,
            eq_nsteps=args.eq_nsteps,
            prod_nsteps=args.prod_nsteps,
            ntomp=args.ntomp,
            force=args.force,
        )
    else:
        submit_batches(args, cfg)


if __name__ == "__main__":
    main()
