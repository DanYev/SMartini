#!/usr/bin/env python
"""Batch SLURM submission & execution for SMartini CG generation & bonded fitting (pipeline steps 2 -> 3 -> 4 -> 5/6 loop).

Runs the remainder of the SMartini ``pipeline/`` (matching ``martinize_ligand.sh``)
for molecules whose AA MD (``submit_aamd_batches.py``) has finished, splitting
them into batches of ``n`` molecules (default ``n=3``) via ``reforge.cli.dojob`` / ``sbatch``.

For each molecule in a batch:
  2. ``pipeline/2_preprocess_ligand.py``            (SDF/SMILES prep & ``info.txt``)
  3. ``pipeline/3_gen_cg_topo.py``                  (initial CG mapping & ``<MOL>_initial.itp``)
  4. ``pipeline/4_boltz_inv.py [plot]``             (initial Boltzmann inversion -> ``<MOL>.itp``)
  5-6. Repeat ``nruns`` times (default 3):
       - ``pipeline/5_cg_md.py nsteps <cg_nsteps>`` (default 300000 steps CG MD)
       - ``pipeline/6_cgmd_upd.py [plot]``          (update bonded params from CG vs AA mismatch)

Single-bead molecules (0 bonds/angles/dihedrals) have no bonded terms to fit;
their ``<MOL>_initial.itp`` is copied directly to ``<MOL>.itp``.

Usage:
    # Preview fitting batches without submitting (skips completed by default)
    python metrics/submit_fit_batches.py --dry-run --require-aamd

    # Submit fitting batches of 5 (CPU-only on htc: 2 CPUs, 2G RAM, 04:00:00)
    python metrics/submit_fit_batches.py --require-aamd

    # Customize refinement cycles / CG MD length / plotting
    python metrics/submit_fit_batches.py -n 5 --nruns 3 --cg-nsteps 200000 --plot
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

from metrics.calc_wasserstein import compute_and_cache_for_molecule
from metrics.fe_config import (
    FE_DIR,
    FEConfig,
    apply_work_dir_override,
    clear_failure,
    load_config,
    load_test_set,
    parse_itp_info,
    record_failure,
    snapshot_config,
)

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s", force=True)
logger = logging.getLogger("pipeline.fit_batch")

PIPELINE_DIR = REPO_ROOT / "pipeline"


def _chunked(items: list[Any], size: int) -> list[list[Any]]:
    return [items[i : i + size] for i in range(0, len(items), size)]


def _has_aamd(mol_id: str, cfg: FEConfig) -> bool:
    mol_dir = cfg.molecules_dir / mol_id
    return (
        (mol_dir / "aa_md" / "samples.xtc").exists()
        and (mol_dir / "aa_md" / "topology.pdb").exists()
    )


def _is_fit_completed(mol_id: str, cfg: FEConfig) -> bool:
    mol_dir = cfg.molecules_dir / mol_id
    return (mol_dir / f"{mol_id}.itp").exists() and (mol_dir / "fit_done.json").exists()


def _ensure_pipeline_base_config(cfg: FEConfig) -> Path:
    out_cfg = cfg.work_dir / "pipeline_base_config.yaml"
    root_cfg_path = REPO_ROOT / "config.yaml"
    with open(root_cfg_path, "r", encoding="utf-8") as fh:
        base_data = yaml.safe_load(fh) or {}
    base_data["systems_dir"] = str(cfg.molecules_dir.resolve())
    base_data["temperature"] = float(cfg.temperature)
    base_data["use_vsites"] = bool(cfg.use_vsites)
    raw_gnn = None if cfg.bead_gnn_model is None else str(cfg.bead_gnn_model).strip()
    base_data["bead_gnn_model"] = None if (raw_gnn is None or raw_gnn.lower() in ("", "none", "off", "false", "null")) else raw_gnn
    base_data["bead_gnn_max_step"] = int(cfg.bead_gnn_max_step) if cfg.bead_gnn_max_step is not None else None
    cfg.work_dir.mkdir(parents=True, exist_ok=True)
    tmp_cfg = cfg.work_dir / f".pipeline_base_config.yaml.{os.getpid()}.tmp"
    with open(tmp_cfg, "w", encoding="utf-8") as fh:
        yaml.safe_dump(base_data, fh, sort_keys=False)
    os.replace(tmp_cfg, out_cfg)
    return out_cfg


def _run_pipeline_step(
    script_name: str,
    mol_id: str,
    base_cfg_path: Path,
    extra_args: list[str] | None = None,
    ntomp: int | None = None,
) -> None:
    script_path = PIPELINE_DIR / script_name
    if not script_path.exists():
        raise FileNotFoundError(f"Missing pipeline script: {script_path}")

    env = os.environ.copy()
    env["SM_MOLNAME"] = mol_id
    env["SM_BASE_CONFIG"] = str(base_cfg_path.resolve())
    env.pop("SM_CONFIG_YML", None)
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{REPO_ROOT}{os.pathsep}{existing_pp}" if existing_pp else str(REPO_ROOT)
    if ntomp is not None:
        env["OMP_NUM_THREADS"] = str(ntomp)

    cmd = [sys.executable, str(script_path)] + (extra_args or [])
    logger.info("[%s] Running %s", mol_id, " ".join(cmd))
    sp.run(cmd, cwd=str(REPO_ROOT), env=env, check=True)


def run_fit_batch_worker(
    mol_ids: list[str],
    cfg: FEConfig,
    nruns: int,
    cg_nsteps: int,
    first_dt: float = 0.005,
    make_plots: bool = False,
    ntomp: int | None = None,
    force: bool = False,
) -> None:
    base_cfg_path = _ensure_pipeline_base_config(cfg)
    manifest_by_id = {m["mol_id"]: m for m in load_test_set(cfg.set_csv)}

    succeeded: list[str] = []
    failed: list[tuple[str, str]] = []

    logger.info(
        "Starting bonded-fitting batch of %d molecules (%s) | nruns=%d | cg_nsteps=%d | plot=%s",
        len(mol_ids), ", ".join(mol_ids), nruns, cg_nsteps, make_plots,
    )

    for mol_id in mol_ids:
        mol_dir = cfg.molecules_dir / mol_id
        if not force and _is_fit_completed(mol_id, cfg):
            logger.info("[%s] Bonded fitting already completed, skipping.", mol_id)
            succeeded.append(mol_id)
            continue

        if not _has_aamd(mol_id, cfg):
            msg = "missing AA-MD outputs (run submit_aamd_batches.py first)"
            logger.error("[%s] %s", mol_id, msg)
            failed.append((mol_id, msg))
            continue

        current_step = "fit_preprocess"
        try:
            # Step 2: Ligand preprocessing & chemical/ring info
            _run_pipeline_step("2_preprocess_ligand.py", mol_id, base_cfg_path, ntomp=ntomp)

            # Step 3: Initial CG mapping & topology generation
            current_step = "fit_cg_topo"
            _run_pipeline_step("3_gen_cg_topo.py", mol_id, base_cfg_path, ntomp=ntomp)

            init_itp = mol_dir / f"{mol_id}_initial.itp"
            itp_info = parse_itp_info(init_itp)
            n_beads = int(itp_info["n_beads"])

            if n_beads <= 1:
                logger.info("[%s] Single-bead molecule (%d bead); copying initial ITP to %s.itp", mol_id, n_beads, mol_id)
                shutil.copy2(init_itp, mol_dir / f"{mol_id}.itp")
            else:
                # Clear stale cached internal_coords when forcing re-fit
                if force:
                    (mol_dir / "internal_coords.pkl").unlink(missing_ok=True)

                # Step 4: Initial Boltzmann inversion from AA trajectory
                current_step = "fit_boltz_inv"
                step4_args = ["plot"] if make_plots else []
                _run_pipeline_step("4_boltz_inv.py", mol_id, base_cfg_path, extra_args=step4_args, ntomp=ntomp)

                # Steps 5 & 6: Iterative CG MD refinement loop (matches martinize_ligand.sh)
                for cycle in range(1, nruns + 1):
                    logger.info("[%s] CG MD refinement cycle %d/%d", mol_id, cycle, nruns)
                    current_step = f"fit_cg_md_c{cycle}"
                    step5_args = ["nsteps", str(cg_nsteps)]
                    if cycle == 1 and first_dt > 0:
                        step5_args.extend(["dt", f"{first_dt:.4f}"])
                    if cycle > 1 and (mol_dir / "cg_md" / "system.gro").exists():
                        step5_args.append("md")
                    try:
                        _run_pipeline_step("5_cg_md.py", mol_id, base_cfg_path, extra_args=step5_args, ntomp=ntomp)
                    except sp.CalledProcessError:
                        if cycle > 1 and first_dt > 0:
                            logger.warning(
                                "[%s] Cycle %d CG MD failed at 10 fs; retrying at dt=%.4f ps.",
                                mol_id, cycle, first_dt,
                            )
                            retry_args = ["nsteps", str(cg_nsteps), "dt", f"{first_dt:.4f}"]
                            if (mol_dir / "cg_md" / "system.gro").exists():
                                retry_args.append("md")
                            _run_pipeline_step("5_cg_md.py", mol_id, base_cfg_path, extra_args=retry_args, ntomp=ntomp)
                        else:
                            raise
                    current_step = f"fit_cgmd_upd_c{cycle}"
                    step6_args = ["plot"] if make_plots else []
                    _run_pipeline_step("6_cgmd_upd.py", mol_id, base_cfg_path, extra_args=step6_args, ntomp=ntomp)

            wass_summary: dict[str, Any] | None = None
            if n_beads > 1:
                try:
                    wass = compute_and_cache_for_molecule(
                        mol_id, cfg, meta=manifest_by_id.get(mol_id), refresh_merged=True,
                    )
                    if wass is not None:
                        wass_summary = {
                            "bond_wass_mean": wass["bond_wass_mean"],
                            "angle_wass_mean": wass["angle_wass_mean"],
                            "dihedral_wass_mean": wass["dihedral_wass_mean"],
                        }
                        logger.info(
                            "[%s] Wasserstein — bonds=%s | angles=%s | dihedrals=%s",
                            mol_id,
                            wass["bond_wass_mean"],
                            wass["angle_wass_mean"],
                            wass["dihedral_wass_mean"],
                        )
                except Exception as w_exc:
                    logger.warning("[%s] Wasserstein calculation failed (non-fatal): %s", mol_id, w_exc)

            marker = {
                "mol_id": mol_id,
                "n_beads": n_beads,
                "nruns": nruns if n_beads > 1 else 0,
                "cg_nsteps": cg_nsteps if n_beads > 1 else 0,
                "fitted_itp": str(mol_dir / f"{mol_id}.itp"),
                "wasserstein": wass_summary,
                "completed_at": datetime.datetime.now().isoformat(timespec="seconds"),
            }
            (mol_dir / "fit_done.json").write_text(json.dumps(marker, indent=2), encoding="utf-8")
            clear_failure(cfg, mol_id, step_prefix="fit")
            succeeded.append(mol_id)
            logger.info("[%s] Bonded parameter fitting complete -> %s.itp", mol_id, mol_id)
        except (Exception, SystemExit) as exc:
            err_msg = f"SystemExit({exc.code})" if isinstance(exc, SystemExit) else str(exc)
            logger.error("[%s] Failed at %s: %s", mol_id, current_step, err_msg)
            logger.debug(traceback.format_exc())
            record_failure(cfg, mol_id, current_step, err_msg)
            failed.append((mol_id, err_msg))

    logger.info(
        "Fitting batch finished: %d/%d succeeded (%s); %d failed (%s)",
        len(succeeded),
        len(mol_ids),
        ", ".join(succeeded) if succeeded else "none",
        len(failed),
        ", ".join(f"{m}: {e}" for m, e in failed) if failed else "none",
    )
    if failed and not succeeded:
        sys.exit(1)


def submit_fit_batches(args: argparse.Namespace, cfg: FEConfig) -> None:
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
    if args.require_aamd:
        before = len(mol_ids)
        mol_ids = [m for m in mol_ids if _has_aamd(m, cfg)]
        logger.info("Filtered to %d/%d molecules with completed AA-MD outputs.", len(mol_ids), before)
        if not mol_ids:
            logger.warning("No molecules have completed AA-MD outputs yet. Run submit_aamd_batches.py first.")
            return

    if not args.force:
        before = len(mol_ids)
        mol_ids = [m for m in mol_ids if not _is_fit_completed(m, cfg)]
        logger.info("Skipping %d already-fitted molecules (%d remaining).", before - len(mol_ids), len(mol_ids))
        if not mol_ids:
            logger.info("All selected molecules are already fitted. Use --force to recompute.")
            return

    batches = _chunked(mol_ids, args.batch_size)
    job_script = FE_DIR / "run_fe_job.sh"
    if not job_script.exists():
        raise FileNotFoundError(f"Missing SLURM wrapper script: {job_script}")

    slurm_log_dir = cfg.work_dir / "slurm_logs"
    slurm_log_dir.mkdir(parents=True, exist_ok=True)

    fit_slurm = cfg.slurm.get("fit", {}) if isinstance(cfg.slurm.get("fit"), dict) else {}
    partition = args.partition or fit_slurm.get("partition", cfg.slurm.get("partition", "htc"))
    qos = args.qos or fit_slurm.get("qos", cfg.slurm.get("qos", "public"))
    wall_time = args.time or fit_slurm.get("time", "04:00:00")
    cpus = str(args.cpus or fit_slurm.get("cpus_per_task", cfg.slurm.get("cpus_per_task", 2)))
    mem = args.mem or fit_slurm.get("mem", cfg.slurm.get("mem", "2G"))
    gres = args.gres if args.gres is not None else fit_slurm.get("gres", "")

    logger.info(
        "Prepared %d fitting batches (batch_size=%d, nruns=%d, cg_nsteps=%d) covering %d molecules | mode=%s",
        len(batches),
        args.batch_size,
        args.nruns,
        args.cg_nsteps,
        len(mol_ids),
        "dry-run" if args.dry_run else ("local" if args.local else "slurm"),
    )

    cfg_snapshot = (
        (cfg.work_dir / "submitted_config.yaml").resolve()
        if args.dry_run
        else snapshot_config(cfg, args.config)
    )
    if not args.dry_run:
        _ensure_pipeline_base_config(cfg)

    for b_idx, batch in enumerate(batches, start=1):
        tag = f"fit_b{b_idx:03d}_{batch[0]}-{batch[-1]}"
        py_args = [
            str(FE_DIR / "submit_fit_batches.py"),
            "--run-batch",
            "--config", str(cfg_snapshot),
            "--mols", *batch,
            "--nruns", str(args.nruns),
            "--cg-nsteps", str(args.cg_nsteps),
            "--first-dt", str(args.first_dt),
            "--gnn", cfg.bead_gnn_model or "none",
        ]
        if cfg.bead_gnn_max_step is not None:
            py_args.extend(["--gnn-max-step", str(cfg.bead_gnn_max_step)])
        effective_ntomp = args.ntomp if args.ntomp is not None else args.cpus
        if effective_ntomp is not None:
            py_args.extend(["--ntomp", str(effective_ntomp)])
        if args.plot:
            py_args.append("--plot")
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
                "Submitting fitting batch %02d/%02d (%d mols: %s)...",
                b_idx, len(batches), len(batch), ", ".join(batch),
            )
            dojob(not args.local, str(job_script), *py_args, **sb_kwargs)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Submit SMartini CG generation & bonded-fitting pipeline jobs (steps 2 -> 3 -> 4 -> 5/6 loop) in batches (default n=3)."
    )
    parser.add_argument("--config", type=str, default=None, help="Path to metrics/config.yaml")
    parser.add_argument("-w", "--work-dir", type=str, default=None, help="Override work_dir (e.g. metrics/mad or mad; auto-matches datasets/<name>/<name>.csv)")
    parser.add_argument("-n", "--batch-size", type=int, default=3, help="Molecules per SLURM job (default: 3)")
    parser.add_argument("--subset", type=str, default=None, choices=["smiles_sized", "sdf_random"])
    parser.add_argument("--mols", nargs="+", default=None, help="Specific mol_id list")
    parser.add_argument("--limit", type=int, default=None, help="Max molecules to include")
    parser.add_argument("--nruns", type=int, default=3, help="Number of CG MD update cycles (default: 3, as in martinize_ligand.sh)")
    parser.add_argument("--cg-nsteps", type=int, default=300000, help="CG MD steps per refinement cycle (default: 300000 = 1.5 ns at 5 fs / 3 ns at 10 fs)")
    parser.add_argument("--first-dt", type=float, default=0.005, help="Timestep in ps for cycle 1 CG MD (default: 0.005 = 5 fs; cycles 2+ use 10 fs)")
    parser.add_argument("--plot", action="store_true", help="Generate AA/CG internal-coordinate diagnostic plots")
    parser.add_argument("--gnn", type=str, default=None, help="Optional GNN bead optimizer: none | <model_name> | <path/to/best_model.pt>")
    parser.add_argument("--gnn-max-step", type=int, default=None, help="Override polarity-ladder max_step for the GNN model")
    parser.add_argument("--require-aamd", action=argparse.BooleanOptionalAction, default=True, help="Only include molecules with completed AA-MD outputs (default: True; use --no-require-aamd to disable)")
    parser.add_argument("--skip-completed", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--ntomp", type=int, default=None, help="Override OpenMP threads for CG MD")
    parser.add_argument("--force", action="store_true", help="Re-run fitting even if fit_done.json exists")
    # SLURM overrides
    parser.add_argument("--time", type=str, default=None, help="SLURM wall time (default: 04:00:00)")
    parser.add_argument("--cpus", type=int, default=None, help="SLURM cpus-per-task (default: 2)")
    parser.add_argument("--mem", type=str, default=None, help="SLURM memory (default: 2G)")
    parser.add_argument("--partition", type=str, default=None, help="SLURM partition (default: htc)")
    parser.add_argument("--qos", type=str, default=None, help="SLURM QoS (default: public)")
    parser.add_argument("--gres", type=str, default=None, help="SLURM gres (default: none / CPU)")
    # Modes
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
    if args.gnn is not None:
        raw_gnn = args.gnn.strip()
        cfg.bead_gnn_model = None if raw_gnn.lower() in ("", "none", "off", "false", "null") else raw_gnn
    if args.gnn_max_step is not None:
        cfg.bead_gnn_max_step = args.gnn_max_step
    if args.run_batch:
        if not args.mols:
            parser.error("--run-batch requires --mols")
        run_fit_batch_worker(
            mol_ids=args.mols,
            cfg=cfg,
            nruns=args.nruns,
            cg_nsteps=args.cg_nsteps,
            first_dt=args.first_dt,
            make_plots=args.plot,
            ntomp=args.ntomp,
            force=args.force,
        )
    else:
        submit_fit_batches(args, cfg)


if __name__ == "__main__":
    main()
