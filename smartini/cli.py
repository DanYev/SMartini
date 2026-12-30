"""Command-line interface for running the SMartini ligand pipeline.

Examples
--------
Run from a SMILES string using default name (``UNK``) and directory (``molecules/UNK``)::

    python -m smartini --smi "CCO"

Run from an SDF file with a custom molecule name and output directory::

    python -m smartini --sdf path/to/ligand.sdf -n LIG -o runs/LIG
"""

from __future__ import annotations

import argparse
import logging
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Mapping, Optional, Sequence

import yaml

import smartini
from smartini.config import REPO_ROOT
from smartini.io import generate_sdf_from_smiles
from smartini.topology import itp_has_bonded_terms
from smartini.utils import find_gmx, format_gmx_not_found_message

logger = logging.getLogger("smartini.cli")

TEST_AA_TOTAL_STEPS = 50_000  # 100 ps at 2 fs
TEST_AA_TRJ_NOUT = 500        # 1 ps/frame -> 100 frames
TEST_AA_LOG_NOUT = 5_000      # 10 ps/log
TEST_CG_NSTEPS = 100_000      # 1 ns at 10 fs
TEST_FIT_W1_TOL = 0.1         # Relaxed W1 convergence threshold


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser for ``python -m smartini``."""
    parser = argparse.ArgumentParser(
        prog="smartini",
        description="Run the SMartini AA->CG ligand parametrization pipeline.",
    )
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument(
        "--smi",
        "--smiles",
        dest="smiles",
        metavar="SMILES",
        help="Input SMILES string",
    )
    input_group.add_argument(
        "--sdf",
        dest="sdf",
        metavar="PATH",
        help="Path to input .sdf file",
    )
    parser.add_argument(
        "-n",
        "--name",
        default="UNK",
        metavar="MOLNAME",
        help="Molecule name used for topology/files and default output directory (default: UNK)",
    )
    parser.add_argument(
        "-o",
        "--out-dir",
        dest="out_dir",
        default=None,
        metavar="DIR",
        help="Output directory for this molecule (default: molecules/<name>)",
    )
    parser.add_argument(
        "-c",
        "--config",
        dest="config",
        default=None,
        metavar="YAML",
        help="Optional per-molecule YAML config override (sets SM_CONFIG_YML)",
    )
    parser.add_argument(
        "--md-base-dir",
        dest="md_base_dir",
        default=None,
        metavar="DIR",
        help="Optional base directory for heavy MD outputs (sets SM_MD_BASE_DIR)",
    )
    parser.add_argument(
        "--nsteps",
        type=int,
        default=None,
        metavar="N",
        help="CG MD steps per fitting step passed to 7_fit_bonded.py (default: from config.yaml)",
    )
    parser.add_argument(
        "--gnn",
        dest="gnn",
        default=None,
        metavar="MODEL",
        help="Optional GNN bead optimizer override (sets SM_BEAD_GNN_MODEL)",
    )
    parser.add_argument(
        "--gmx",
        dest="gmx",
        default=None,
        metavar="PATH_OR_NAME",
        help="GROMACS executable name or path (sets SM_GMX)",
    )
    parser.add_argument(
        "--test",
        action="store_true",
        help="Quick test mode: 100 ps AA MD (50,000 steps), 1 ns CG MD (100,000 steps), and W1 tol 0.1",
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Disable plotting in 4_boltz_inv.py and 7_fit_bonded.py",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print resolved configuration and pipeline commands without executing",
    )
    return parser


def _validate_molname(molname: str) -> str:
    cleaned = molname.strip()
    if not cleaned:
        raise ValueError("Molecule name (-n/--name) must not be empty.")
    if "/" in cleaned or "\\" in cleaned:
        raise ValueError(
            f"Molecule name (-n/--name) must not contain path separators: {molname!r}"
        )
    return cleaned


def prepare_inputs(
    molname: str,
    out_dir: Path,
    smiles: Optional[str],
    sdf: Optional[str],
    dry_run: bool = False,
) -> Path:
    """Prepare ``<out_dir>/<molname>.sdf`` (and ``config.yml`` for SMILES inputs)."""
    molname = _validate_molname(molname)
    out_dir = Path(out_dir)
    dst_sdf = out_dir / f"{molname}.sdf"

    if sdf is not None:
        src_sdf = Path(sdf).expanduser().resolve()
        if not src_sdf.is_file():
            raise FileNotFoundError(f"Input SDF file not found: {src_sdf}")
        if not dry_run:
            out_dir.mkdir(parents=True, exist_ok=True)
            if src_sdf != dst_sdf.resolve():
                shutil.copy2(src_sdf, dst_sdf)
                logger.info("Copied SDF %s -> %s", src_sdf, dst_sdf)
        return dst_sdf

    if smiles is not None:
        if not dry_run:
            out_dir.mkdir(parents=True, exist_ok=True)
            generate_sdf_from_smiles(smiles, dst_sdf, molname=molname)
            cfg_yml = out_dir / "config.yml"
            cfg_yaml = out_dir / "config.yaml"
            if not cfg_yml.exists() and not cfg_yaml.exists():
                payload = {"molname": molname, "smiles": smiles}
                cfg_yml.write_text(
                    yaml.safe_dump(payload, sort_keys=False), encoding="utf-8"
                )
                logger.info("Wrote molecule config: %s", cfg_yml)
        return dst_sdf

    raise ValueError("Either smiles or sdf must be provided.")


def build_pipeline_commands(
    pipeline_dir: Path,
    plot: bool = True,
    nsteps: Optional[int] = None,
    w1_tol: Optional[float] = None,
) -> list[list[str]]:
    """Return the ordered pipeline script commands matching ``martinize_ligand.sh``."""
    pipeline_dir = Path(pipeline_dir)
    if not pipeline_dir.is_dir():
        raise FileNotFoundError(f"Pipeline directory not found: {pipeline_dir}")

    py = sys.executable
    step4 = [py, str(pipeline_dir / "4_boltz_inv.py")]
    if plot:
        step4.append("plot")

    step7 = [py, str(pipeline_dir / "7_fit_bonded.py")]
    if nsteps is not None:
        step7.extend(["nsteps", str(int(nsteps))])
    if w1_tol is not None:
        step7.extend(["w1_tol", str(float(w1_tol))])
    if plot:
        step7.append("plot")

    return [
        [py, str(pipeline_dir / "2_preprocess_ligand.py")],
        [py, str(pipeline_dir / "3_gen_cg_topo.py")],
        [py, str(pipeline_dir / "1_aa_md.py")],
        step4,
        step7,
    ]


def build_pipeline_env(
    molname: str,
    out_dir: Path,
    smiles: Optional[str] = None,
    config: Optional[str] = None,
    md_base_dir: Optional[str] = None,
    gnn: Optional[str] = None,
    gmx: Optional[str] = None,
    test_mode: bool = False,
    base_env: Optional[Mapping[str, str]] = None,
) -> dict[str, str]:
    """Build subprocess environment variables for running pipeline scripts."""
    env = dict(os.environ if base_env is None else base_env)
    env["SM_MOLNAME"] = molname
    env["SM_WDIR"] = str(Path(out_dir).resolve())

    if smiles is not None:
        env["SM_SMILES"] = smiles
    else:
        env.pop("SM_SMILES", None)

    if config is not None:
        env["SM_CONFIG_YML"] = str(Path(config).expanduser().resolve())
    if md_base_dir is not None:
        env["SM_MD_BASE_DIR"] = str(md_base_dir)
    if gnn is not None:
        env["SM_BEAD_GNN_MODEL"] = gnn
    if gmx is not None:
        env["SM_GMX"] = gmx
    if test_mode:
        env["SM_AA_TOTAL_STEPS"] = str(TEST_AA_TOTAL_STEPS)
        env["SM_AA_TRJ_NOUT"] = str(TEST_AA_TRJ_NOUT)
        env["SM_AA_LOG_NOUT"] = str(TEST_AA_LOG_NOUT)

    return env


def run_pipeline(args: argparse.Namespace) -> int:
    """Resolve inputs/env and execute (or print for ``--dry-run``) the pipeline."""
    smartini.setup_logging(level=logging.INFO)

    molname = _validate_molname(args.name)
    out_dir = (
        Path(args.out_dir).expanduser()
        if args.out_dir is not None
        else Path("molecules") / molname
    ).resolve()

    sdf_path = prepare_inputs(
        molname=molname,
        out_dir=out_dir,
        smiles=args.smiles,
        sdf=args.sdf,
        dry_run=args.dry_run,
    )
    env = build_pipeline_env(
        molname=molname,
        out_dir=out_dir,
        smiles=args.smiles,
        config=args.config,
        md_base_dir=args.md_base_dir,
        gnn=args.gnn,
        gmx=args.gmx,
        test_mode=args.test,
    )
    effective_nsteps = (
        args.nsteps
        if args.nsteps is not None
        else (TEST_CG_NSTEPS if args.test else None)
    )
    commands = build_pipeline_commands(
        REPO_ROOT / "pipeline",
        plot=not args.no_plot,
        nsteps=effective_nsteps,
        w1_tol=TEST_FIT_W1_TOL if args.test else None,
    )

    if args.dry_run:
        resolved_gmx = find_gmx(args.gmx)
        print(f"Molecule : {molname}")
        print(f"Out dir  : {out_dir}")
        if args.test:
            print("Mode     : test (100 ps AA MD, 1 ns CG MD, W1 tol 0.1)")
        print(
            f"GROMACS  : {resolved_gmx or 'NOT FOUND (required if molecule has bonded terms)'}"
        )
        if args.smiles is not None:
            print(f"Input    : SMILES ({args.smiles})")
        else:
            print(f"Input    : SDF ({Path(args.sdf).expanduser().resolve()})")
        print(f"SDF path : {sdf_path}")
        print("Commands :")
        for cmd in commands:
            print(f"  {shlex.join(cmd)}")
        print("Note     : Steps 1, 4, and 7 are skipped automatically if no bonded terms are generated.")
        return 0

    for idx, cmd in enumerate(commands):
        script_name = Path(cmd[1]).name
        logger.info("Running %s ...", script_name)
        result = subprocess.run(cmd, env=env, check=False)
        if result.returncode != 0:
            logger.error(
                "Pipeline step %s failed with exit code %d.",
                script_name,
                result.returncode,
            )
            return int(result.returncode)
        if idx == 1:
            initial_itp = out_dir / f"{molname}_initial.itp"
            if initial_itp.is_file() and not itp_has_bonded_terms(initial_itp):
                final_itp = out_dir / f"{molname}.itp"
                shutil.copy2(initial_itp, final_itp)
                logger.info(
                    "Molecule '%s' has no bonded potentials; copied %s -> %s and "
                    "skipping 1_aa_md.py, 4_boltz_inv.py, and 7_fit_bonded.py.",
                    molname,
                    initial_itp,
                    final_itp,
                )
                return 0
            resolved_gmx = find_gmx(args.gmx)
            if resolved_gmx is None:
                logger.error("%s", format_gmx_not_found_message(args.gmx or "gmx"))
                return 1
            logger.info("Using GROMACS executable: %s", resolved_gmx)
            env["SM_GMX"] = resolved_gmx

    logger.info("Pipeline completed successfully for %s in %s", molname, out_dir)
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entry point for ``python -m smartini`` and the ``smartini`` script."""
    parser = build_parser()
    args = parser.parse_args(argv)
    return run_pipeline(args)


if __name__ == "__main__":
    raise SystemExit(main())
