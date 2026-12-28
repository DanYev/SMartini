#!/usr/bin/env python
"""Batch SLURM submission & execution for SMartini AA MD (pipeline step 1).

Splits compounds from ``datasets/test_set/test_set.csv`` into batches of ``n``
molecules (default ``n=5``) and submits one GPU SLURM job per batch via
``reforge.cli.dojob`` / ``sbatch`` (using ``metrics/run_fe_job.sh``).

For each molecule in a batch, executes SMartini ``pipeline/1_aa_md.py``
(OpenFF/OpenMM solvation + 2 ns GPU AA MD + aligned ``aa_md/samples.xtc``).

Outputs live in ``<work_dir>/molecules/<MOL_ID>/`` so ``submit_fit_batches.py``
(steps 2 -> 3 -> 4 -> 5/6 loop) and ``submit_fe_batches.py`` consume them directly.

Usage:
    # Preview GPU AA-MD batches without submitting (skips completed by default)
    python metrics/submit_aamd_batches.py --dry-run

    # Submit all remaining compounds in batches of 5 (20 GPU jobs on htc)
    python metrics/submit_aamd_batches.py

    # Recompute even already-completed compounds
    python metrics/submit_aamd_batches.py --force

    # Customize batch size, AA duration, or GPU request
    python metrics/submit_aamd_batches.py -n 5 --aa-ns 2.0 --gres gpu:1 --time 04:00:00
"""

from __future__ import annotations

import argparse
import datetime
import json
import logging
import os
import shutil
import subprocess as sp
import sys
import traceback
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from reforge.cli import dojob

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
logger = logging.getLogger("pipeline.aamd_batch")

PIPELINE_DIR = REPO_ROOT / "pipeline"


def _chunked(items: list[Any], size: int) -> list[list[Any]]:
    return [items[i : i + size] for i in range(0, len(items), size)]


def _is_aamd_completed(mol_id: str, cfg: FEConfig) -> bool:
    mol_dir = cfg.molecules_dir / mol_id
    return (
        (mol_dir / "aa_md" / "samples.xtc").exists()
        and (mol_dir / "aa_md" / "topology.pdb").exists()
    )


def _write_pipeline_base_config(
    cfg: FEConfig,
    aa_ns: float,
    aa_timestep_fs: float,
    aa_trj_nout: int,
) -> Path:
    """Write a base config YAML extending root config.yaml for batch pipeline runs."""
    root_cfg_path = REPO_ROOT / "config.yaml"
    with open(root_cfg_path, "r", encoding="utf-8") as fh:
        base_data = yaml.safe_load(fh) or {}

    aa_total_steps = int(round(aa_ns * 1e6 / aa_timestep_fs))
    base_data["systems_dir"] = str(cfg.molecules_dir.resolve())
    base_data["temperature"] = float(cfg.temperature)
    base_data["use_vsites"] = bool(cfg.use_vsites)
    base_data["aa_timestep_fs"] = float(aa_timestep_fs)
    base_data["aa_total_steps"] = aa_total_steps
    base_data["aa_trj_nout"] = int(aa_trj_nout)
    base_data["aa_log_nout"] = max(int(aa_trj_nout), 10000)

    cfg.work_dir.mkdir(parents=True, exist_ok=True)
    out_cfg = cfg.work_dir / "pipeline_base_config.yaml"
    with open(out_cfg, "w", encoding="utf-8") as fh:
        yaml.safe_dump(base_data, fh, sort_keys=False)
    return out_cfg


def _prepare_mol_inputs(row: dict[str, str], cfg: FEConfig, force: bool = False) -> Path:
    """Ensure <work_dir>/molecules/<MOL_ID>/ has config.yml and (for SDFs) <MOL_ID>.sdf."""
    mol_id = row["mol_id"]
    mol_dir = cfg.molecules_dir / mol_id
    mol_dir.mkdir(parents=True, exist_ok=True)

    input_type = row.get("input_type", "smiles").strip().lower()
    mol_cfg: dict[str, Any] = {
        "molname": mol_id,
        "use_vsites": bool(cfg.use_vsites),
    }

    target_sdf = mol_dir / f"{mol_id}.sdf"
    if input_type == "sdf" and row.get("sdf_path"):
        src_sdf = Path(row["sdf_path"])
        if not src_sdf.is_absolute():
            src_sdf = (cfg.set_csv.parent / src_sdf).resolve()
        if not src_sdf.exists():
            raise FileNotFoundError(f"SDF not found for {mol_id}: {src_sdf}")
        if force or not target_sdf.exists():
            shutil.copy2(src_sdf, target_sdf)
    else:
        mol_cfg["smiles"] = row["smiles"].strip()
        if force and target_sdf.exists():
            target_sdf.unlink()

    cfg_path = mol_dir / "config.yml"
    with open(cfg_path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(mol_cfg, fh, sort_keys=False)
    return mol_dir


def _run_pipeline_step(script_name: str, mol_id: str, base_cfg_path: Path, extra_args: list[str] | None = None) -> None:
    script_path = PIPELINE_DIR / script_name
    if not script_path.exists():
        raise FileNotFoundError(f"Missing pipeline script: {script_path}")

    env = os.environ.copy()
    env["SM_MOLNAME"] = mol_id
    env["SM_BASE_CONFIG"] = str(base_cfg_path.resolve())
    env.pop("SM_CONFIG_YML", None)
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{REPO_ROOT}{os.pathsep}{existing_pp}" if existing_pp else str(REPO_ROOT)

    cmd = [sys.executable, str(script_path)] + (extra_args or [])
    logger.info("[%s] Running %s", mol_id, " ".join(cmd))
    sp.run(cmd, cwd=str(REPO_ROOT), env=env, check=True)


def run_aamd_batch_worker(
    mol_ids: list[str],
    cfg: FEConfig,
    aa_ns: float,
    aa_timestep_fs: float,
    aa_trj_nout: int,
    force: bool = False,
) -> None:
    rows_by_id = {r["mol_id"]: r for r in load_test_set(cfg.set_csv)}
    base_cfg_path = _write_pipeline_base_config(cfg, aa_ns, aa_timestep_fs, aa_trj_nout)

    succeeded: list[str] = []
    failed: list[tuple[str, str]] = []

    logger.info(
        "Starting AA-MD batch of %d molecules (%s) | aa_ns=%.2f | base_cfg=%s",
        len(mol_ids), ", ".join(mol_ids), aa_ns, base_cfg_path,
    )

    for mol_id in mol_ids:
        row = rows_by_id.get(mol_id)
        if row is None:
            logger.error("[%s] Not found in %s", mol_id, cfg.set_csv)
            failed.append((mol_id, "not in manifest"))
            continue

        if not force and _is_aamd_completed(mol_id, cfg):
            logger.info("[%s] AA MD already completed, skipping.", mol_id)
            succeeded.append(mol_id)
            continue

        current_step = "aamd_prep"
        try:
            mol_dir = _prepare_mol_inputs(row, cfg, force=force)
            current_step = "aamd_md"
            _run_pipeline_step("1_aa_md.py", mol_id, base_cfg_path)

            marker = {
                "mol_id": mol_id,
                "aa_ns": aa_ns,
                "aa_timestep_fs": aa_timestep_fs,
                "aa_trj_nout": aa_trj_nout,
                "completed_at": datetime.datetime.now().isoformat(timespec="seconds"),
            }
            (mol_dir / "aamd_done.json").write_text(json.dumps(marker, indent=2), encoding="utf-8")
            clear_failure(cfg, mol_id, step_prefix="aamd")
            succeeded.append(mol_id)
            logger.info("[%s] AA MD (%.2f ns) completed.", mol_id, aa_ns)
        except (Exception, SystemExit) as exc:
            err_msg = f"SystemExit({exc.code})" if isinstance(exc, SystemExit) else str(exc)
            logger.error("[%s] Failed at %s: %s", mol_id, current_step, err_msg)
            logger.debug(traceback.format_exc())
            record_failure(cfg, mol_id, current_step, err_msg)
            failed.append((mol_id, err_msg))

    logger.info(
        "AA-MD batch finished: %d/%d succeeded (%s); %d failed (%s)",
        len(succeeded),
        len(mol_ids),
        ", ".join(succeeded) if succeeded else "none",
        len(failed),
        ", ".join(f"{m}: {e}" for m, e in failed) if failed else "none",
    )
    if failed and not succeeded:
        sys.exit(1)


def submit_aamd_batches(args: argparse.Namespace, cfg: FEConfig) -> None:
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
    if not args.force:
        before = len(mol_ids)
        mol_ids = [m for m in mol_ids if not _is_aamd_completed(m, cfg)]
        logger.info("Skipping %d already-completed AA-MD molecules (%d remaining).", before - len(mol_ids), len(mol_ids))
        if not mol_ids:
            logger.info("All selected molecules already have AA-MD outputs. Use --force to recompute.")
            return

    batches = _chunked(mol_ids, args.batch_size)
    job_script = FE_DIR / "run_fe_job.sh"
    if not job_script.exists():
        raise FileNotFoundError(f"Missing SLURM wrapper script: {job_script}")

    slurm_log_dir = cfg.work_dir / "slurm_logs"
    slurm_log_dir.mkdir(parents=True, exist_ok=True)

    aamd_slurm = cfg.slurm.get("aamd", {}) if isinstance(cfg.slurm.get("aamd"), dict) else {}
    partition = args.partition or aamd_slurm.get("partition", cfg.slurm.get("partition", "htc"))
    qos = args.qos or aamd_slurm.get("qos", cfg.slurm.get("qos", "public"))
    wall_time = args.time or aamd_slurm.get("time", "04:00:00")
    cpus = str(args.cpus or aamd_slurm.get("cpus_per_task", 2))
    mem = args.mem or aamd_slurm.get("mem", "6G")
    gres = args.gres if args.gres is not None else aamd_slurm.get("gres", "gpu:1")

    logger.info(
        "Prepared %d AA-MD batches (batch_size=%d, aa_ns=%.2f, gres=%s) covering %d molecules | mode=%s",
        len(batches),
        args.batch_size,
        args.aa_ns,
        gres or "none",
        len(mol_ids),
        "dry-run" if args.dry_run else ("local" if args.local else "slurm"),
    )

    cfg_snapshot = (
        (cfg.work_dir / "submitted_config.yaml").resolve()
        if args.dry_run
        else snapshot_config(cfg, args.config)
    )

    for b_idx, batch in enumerate(batches, start=1):
        tag = f"aamd_b{b_idx:03d}_{batch[0]}-{batch[-1]}"
        py_args = [
            str(FE_DIR / "submit_aamd_batches.py"),
            "--run-batch",
            "--config", str(cfg_snapshot),
            "--mols", *batch,
            "--aa-ns", str(args.aa_ns),
            "--aa-timestep-fs", str(args.aa_timestep_fs),
            "--aa-trj-nout", str(args.aa_trj_nout),
        ]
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
            gres_str = f" --gres={gres}" if gres else ""
            logger.info(
                "[DRY-RUN] Batch %02d/%02d (%s): sbatch -p %s -q %s -t %s -c %s --mem=%s%s -J %s %s %s",
                b_idx, len(batches), ", ".join(batch),
                partition, qos, wall_time, cpus, mem, gres_str, tag,
                job_script.name, " ".join(py_args),
            )
        else:
            logger.info(
                "Submitting AA-MD batch %02d/%02d (%d mols: %s)...",
                b_idx, len(batches), len(batch), ", ".join(batch),
            )
            dojob(not args.local, str(job_script), *py_args, **sb_kwargs)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Submit SMartini AA-MD pipeline jobs (step 1: 1_aa_md.py, 2 ns on GPUs) in batches (default n=5)."
    )
    parser.add_argument("--config", type=str, default=None, help="Path to metrics/config.yaml")
    parser.add_argument("-w", "--work-dir", type=str, default=None, help="Override work_dir (e.g. metrics/mad or mad; auto-matches datasets/<name>/<name>.csv)")
    parser.add_argument("-n", "--batch-size", type=int, default=5, help="Molecules per SLURM job (default: 5)")
    parser.add_argument("--subset", type=str, default=None, choices=["smiles_sized", "sdf_random"])
    parser.add_argument("--mols", nargs="+", default=None, help="Specific mol_id list")
    parser.add_argument("--limit", type=int, default=None, help="Max molecules to include")
    parser.add_argument("--aa-ns", type=float, default=2.0, help="AA MD length in ns (default: 2.0 ns)")
    parser.add_argument("--aa-timestep-fs", type=float, default=2.0, help="AA MD timestep in fs (default: 2.0)")
    parser.add_argument("--aa-trj-nout", type=int, default=1000, help="AA XTC output stride in steps (default: 1000 = 2 ps -> 1000 frames/2 ns)")
    parser.add_argument("--skip-completed", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--force", action="store_true", help="Re-run even if outputs exist")
    # SLURM overrides
    parser.add_argument("--time", type=str, default=None, help="SLURM wall time (default: 04:00:00)")
    parser.add_argument("--cpus", type=int, default=None, help="SLURM cpus-per-task (default: 2)")
    parser.add_argument("--mem", type=str, default=None, help="SLURM memory (default: 6G)")
    parser.add_argument("--partition", type=str, default=None, help="SLURM partition (default: htc)")
    parser.add_argument("--qos", type=str, default=None, help="SLURM QoS (default: public)")
    parser.add_argument("--gres", type=str, default=None, help="SLURM gres (default: gpu:1)")
    # Modes
    parser.add_argument("--dry-run", action="store_true", help="Preview batch commands without submitting")
    parser.add_argument("--local", action="store_true", help="Run locally via bash instead of sbatch")
    parser.add_argument("--run-batch", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.batch_size < 1:
        parser.error("--batch-size must be >= 1")

    try:
        cfg = apply_work_dir_override(
            load_config(args.config),
            args.work_dir,
            must_exist=True,
            allow_dataset_manifest=True,
        )
    except FileNotFoundError as exc:
        logger.error("%s", exc)
        sys.exit(1)
    if args.run_batch:
        if not args.mols:
            parser.error("--run-batch requires --mols")
        run_aamd_batch_worker(
            mol_ids=args.mols,
            cfg=cfg,
            aa_ns=args.aa_ns,
            aa_timestep_fs=args.aa_timestep_fs,
            aa_trj_nout=args.aa_trj_nout,
            force=args.force,
        )
    else:
        submit_aamd_batches(args, cfg)


if __name__ == "__main__":
    main()
