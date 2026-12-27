#!/usr/bin/env python
"""Step 3: Execute or submit SLURM jobs for Martini 3 TI/BAR/MBAR lambda windows.

Runs EM -> NPT-EQ -> NPT-PROD for each lambda state in each selected molecule's
water and octanol legs using ``reforge.cli.gmx`` (local mode) or submits per-molecule
SLURM jobs using ``reforge.cli.sbatch`` (slurm mode).

Usage:
    # Local execution (after `module load gromacs/2023.4-gpu && conda activate smartini`):
    python metrics/free_energy/3_run_fe.py --mode local --mols SMI006 --solvents water octanol

    # Submit SLURM jobs (one job per molecule running both water & octanol legs):
    python metrics/free_energy/3_run_fe.py --mode slurm --subset smiles_sized
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from reforge.cli import change_directory, sbatch

from metrics.fe_config import FE_DIR, FEConfig, load_config, load_test_set, run_gmx

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s", force=True)
logger = logging.getLogger("fe.run")


def _parse_mdrun_extra(extra_str: str) -> dict[str, str]:
    kwargs: dict[str, str] = {}
    tokens = extra_str.split()
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok.startswith("-"):
            key = tok.lstrip("-")
            if i + 1 < len(tokens) and not tokens[i + 1].startswith("-"):
                kwargs[key] = tokens[i + 1]
                i += 2
            else:
                kwargs[key] = ""
                i += 1
        else:
            i += 1
    return kwargs


def run_leg_local(
    mol_id: str,
    solvent: str,
    cfg: FEConfig,
    eq_nsteps: int | None = None,
    prod_nsteps: int | None = None,
    ntomp: int | None = None,
    skip_existing: bool = True,
    states: list[int] | None = None,
) -> None:
    leg_dir = cfg.molecules_dir / mol_id / "fe" / solvent
    meta_path = leg_dir / "fe_leg_meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(
            f"Missing {meta_path}. Run 2_setup_fe.py for {mol_id}/{solvent} first."
        )
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    n_states = int(meta["n_states"])
    target_states = states if states is not None else list(range(n_states))

    threads = cfg.ntomp if ntomp is None else ntomp
    mdrun_extra = _parse_mdrun_extra(cfg.mdrun_extra_args)

    sys_gro = (leg_dir / "system.gro").resolve()
    sys_top = (leg_dir / "system.top").resolve()
    sys_ndx = (leg_dir / "system.ndx").resolve()

    for idx in target_states:
        lam_dir = leg_dir / f"lambda_{idx:02d}"
        dhdl_path = lam_dir / "prod_dhdl.xvg"
        prod_gro = lam_dir / "prod.gro"
        if skip_existing and dhdl_path.exists() and prod_gro.exists():
            logger.info("[%s/%s] lambda_%02d already finished, skipping.", mol_id, solvent, idx)
            continue

        logger.info("[%s/%s] Running lambda_%02d/%02d ...", mol_id, solvent, idx, n_states - 1)
        with change_directory(lam_dir):
            # 1. Energy minimization
            if not (lam_dir / "em.gro").exists() or not skip_existing:
                run_gmx(
                    "grompp",
                    f="em.mdp",
                    c=str(sys_gro),
                    p=str(sys_top),
                    n=str(sys_ndx),
                    o="em.tpr",
                    maxwarn="2",
                )
                run_gmx("mdrun", deffnm="em", ntomp=threads, **mdrun_extra)

            # 2. NPT Equilibration
            if not (lam_dir / "eq.gro").exists() or not skip_existing:
                run_gmx(
                    "grompp",
                    f="eq.mdp",
                    c="em.gro",
                    p=str(sys_top),
                    n=str(sys_ndx),
                    o="eq.tpr",
                    maxwarn="2",
                )
                eq_kwargs: dict[str, object] = dict(mdrun_extra)
                if eq_nsteps is not None:
                    eq_kwargs["nsteps"] = eq_nsteps
                run_gmx("mdrun", deffnm="eq", ntomp=threads, **eq_kwargs)

            # 3. NPT Production (writes prod_dhdl.xvg via -dhdl)
            run_gmx(
                "grompp",
                f="prod.mdp",
                c="eq.gro",
                t="eq.cpt",
                p=str(sys_top),
                n=str(sys_ndx),
                o="prod.tpr",
                maxwarn="2",
            )
            prod_kwargs: dict[str, object] = dict(mdrun_extra)
            if prod_nsteps is not None:
                prod_kwargs["nsteps"] = prod_nsteps
            run_gmx(
                "mdrun",
                deffnm="prod",
                dhdl="prod_dhdl.xvg",
                ntomp=threads,
                **prod_kwargs,
            )


def submit_mol_slurm(
    mol_id: str,
    solvents: list[str],
    cfg: FEConfig,
    config_path: str | None = None,
    eq_nsteps: int | None = None,
    prod_nsteps: int | None = None,
) -> None:
    job_script = FE_DIR / "run_fe_job.sh"
    if not job_script.exists():
        raise FileNotFoundError(f"Missing SLURM wrapper script: {job_script}")

    slurm_log_dir = cfg.work_dir / "slurm_logs"
    slurm_log_dir.mkdir(parents=True, exist_ok=True)

    slurm_cfg = cfg.slurm
    sb_kwargs = {
        "p": slurm_cfg.get("partition", "htc"),
        "q": slurm_cfg.get("qos", "public"),
        "t": slurm_cfg.get("time", "04:00:00"),
        "c": str(slurm_cfg.get("cpus_per_task", cfg.ntomp)),
        "mem": slurm_cfg.get("mem", "8G"),
        "J": f"fe_{mol_id}",
        "o": str(slurm_log_dir / f"fe_{mol_id}.%A.out"),
        "e": str(slurm_log_dir / f"fe_{mol_id}.%A.err"),
    }
    gres = slurm_cfg.get("gres", "")
    if gres:
        sb_kwargs["gres"] = gres

    py_args = [
        str(Path(__file__).resolve()),
        "--mode", "local",
        "--mols", mol_id,
        "--solvents", *solvents,
    ]
    if config_path:
        py_args.extend(["--config", str(Path(config_path).resolve())])
    if eq_nsteps is not None:
        py_args.extend(["--eq-nsteps", str(eq_nsteps)])
    if prod_nsteps is not None:
        py_args.extend(["--prod-nsteps", str(prod_nsteps)])

    logger.info("Submitting SLURM job for %s (%s)...", mol_id, ", ".join(solvents))
    sbatch(str(job_script), *py_args, **sb_kwargs)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Martini 3 TI/BAR/MBAR free energy simulations.")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--mode", choices=["local", "slurm"], default="local")
    parser.add_argument("--subset", type=str, default=None, choices=["smiles_sized", "sdf_random"])
    parser.add_argument("--mols", nargs="+", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--solvents", nargs="+", default=["water", "octanol"], choices=["water", "octanol"])
    parser.add_argument("--states", nargs="+", type=int, default=None, help="Run specific lambda indices only")
    parser.add_argument("--eq-nsteps", type=int, default=None, help="Override EQ nsteps at mdrun")
    parser.add_argument("--prod-nsteps", type=int, default=None, help="Override PROD nsteps at mdrun")
    parser.add_argument("--ntomp", type=int, default=None, help="Override OpenMP threads per mdrun")
    parser.add_argument("--no-skip", action="store_true", help="Re-run finished lambda windows")
    args = parser.parse_args()

    cfg = load_config(args.config)
    rows = load_test_set(cfg.test_set_csv, subset=args.subset, mol_ids=args.mols, limit=args.limit)
    if not rows:
        logger.error("No compounds matched selection in %s", cfg.test_set_csv)
        sys.exit(1)

    for row in rows:
        mol_id = row["mol_id"]
        if args.mode == "slurm":
            submit_mol_slurm(
                mol_id,
                args.solvents,
                cfg,
                config_path=args.config,
                eq_nsteps=args.eq_nsteps,
                prod_nsteps=args.prod_nsteps,
            )
        else:
            for solvent in args.solvents:
                run_leg_local(
                    mol_id,
                    solvent,
                    cfg,
                    eq_nsteps=args.eq_nsteps,
                    prod_nsteps=args.prod_nsteps,
                    ntomp=args.ntomp,
                    skip_existing=not args.no_skip,
                    states=args.states,
                )


if __name__ == "__main__":
    main()
