#!/usr/bin/env python
"""Step 2: Set up water and octanol thermodynamic cycle legs for each CG molecule.

For each molecule and each solvent leg (``water``, ``octanol``):
1. Creates ``<work_dir>/molecules/<MOL_ID>/fe/<solvent>/``.
2. Copies Martini 3 force-field .itp files and the solute .itp (prefers refined
   ``<MOL_ID>.itp`` if present, otherwise uses ``<MOL_ID>_initial.itp``).
3. Centers solute in a cubic box (``gmx editconf``) with padding and min box size.
4. Solvates using the pre-equilibrated solvent box (``gmx solvate``).
5. Groups/counts solvent molecules cleanly (crucial for multi-component wet
   octanol ``OCO`` + ``W``) and writes ``system.top`` and ``system.ndx``.
6. Generates per-lambda directories ``lambda_00/`` .. ``lambda_NN/`` containing
   ``em.mdp``, ``eq.mdp``, and ``prod.mdp`` (with ``calc-lambda-neighbors = -1``
   for simultaneous TI, BAR, and MBAR evaluation).

Usage:
    module load gromacs/2023.4-gpu
    conda activate smartini
    python metrics/free_energy/2_setup_fe.py [--mols SMI001 SDF001] [--solvents water octanol]
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from reforge.cli import change_directory

from metrics.fe_config import (
    FEConfig,
    copy_martini_ff,
    group_solvated_gro,
    lambda_schedule,
    load_config,
    load_test_set,
    parse_itp_info,
    read_gro,
    run_gmx,
    write_simple_ndx,
)
from metrics.mdp_templates import fe_em_mdp, fe_eq_mdp, fe_prod_mdp

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s", force=True)
logger = logging.getLogger("fe.setup")


def _resolve_solute_files(mol_dir: Path, mol_id: str) -> tuple[Path, Path]:
    itp_refined = mol_dir / f"{mol_id}.itp"
    itp_initial = mol_dir / f"{mol_id}_initial.itp"
    itp_path = itp_refined if itp_refined.exists() else itp_initial
    pdb_path = mol_dir / f"{mol_id}.pdb"
    if not itp_path.exists() or not pdb_path.exists():
        raise FileNotFoundError(
            f"Missing CG topology/structure for {mol_id} in {mol_dir}. "
            "Run 1_cg_molecules.py first."
        )
    return itp_path, pdb_path


def _ensure_min_cubic_box(gro_path: Path, min_box_nm: float) -> float:
    """Return cubic box length and expand via editconf if below ``min_box_nm``."""
    _, _, box_line = read_gro(gro_path)
    vals = [float(x) for x in box_line.split()]
    cur_box = max(vals[:3])
    if cur_box < min_box_nm:
        run_gmx(
            "editconf",
            f=gro_path.name,
            o=gro_path.name,
            c="",
            box=f"{min_box_nm:.3f} {min_box_nm:.3f} {min_box_nm:.3f}",
        )
        return min_box_nm
    return cur_box


def setup_leg(
    mol_id: str,
    solvent: str,
    cfg: FEConfig,
    prod_nsteps: int | None = None,
    force: bool = False,
) -> Path:
    mol_dir = cfg.molecules_dir / mol_id
    itp_src, pdb_src = _resolve_solute_files(mol_dir, mol_id)
    itp_info = parse_itp_info(itp_src)
    moltype = itp_info["moltype"]
    n_solute = itp_info["n_beads"]

    if solvent == "water":
        solvent_box = cfg.water_box_path
        solvent_order = [("W", 1)]
        compressibility = 3.0e-4
    elif solvent == "octanol":
        solvent_box = cfg.octanol_box_path
        solvent_order = [("OCO", 3), ("W", 1)] if cfg.octanol_mode == "wet" else [("OCO", 3)]
        compressibility = 1.0e-4
    else:
        raise ValueError(f"Unknown solvent leg: {solvent}")

    if not solvent_box.exists():
        raise FileNotFoundError(
            f"Solvent box not found: {solvent_box}. Run 0_prep_solvents.py first."
        )

    leg_dir = mol_dir / "fe" / solvent
    meta_file = leg_dir / "fe_leg_meta.json"
    coul_lambdas, vdw_lambdas, couple_lambda0 = lambda_schedule(cfg, itp_info["has_charge"])
    if meta_file.exists() and not force:
        try:
            old_meta = json.loads(meta_file.read_text(encoding="utf-8"))
            old_n = int(old_meta.get("n_states", 0))
            old_done = old_n > 0 and all(
                (leg_dir / f"lambda_{i:02d}" / "prod_dhdl.xvg").exists()
                and (leg_dir / f"lambda_{i:02d}" / "prod.gro").exists()
                for i in range(old_n)
            )
            schedule_matches = (
                old_meta.get("vdw_lambdas") == vdw_lambdas
                and old_meta.get("coul_lambdas") == coul_lambdas
            )
            if old_done or schedule_matches:
                logger.info("[%s/%s] Already set up (%s)", mol_id, solvent, leg_dir)
                return leg_dir
            logger.info(
                "[%s/%s] Incomplete leg has old schedule (%d states != %d); rebuilding.",
                mol_id, solvent, old_n, len(vdw_lambdas),
            )
            shutil.rmtree(leg_dir)
        except Exception:
            logger.info("[%s/%s] Already set up (%s)", mol_id, solvent, leg_dir)
            return leg_dir

    leg_dir.mkdir(parents=True, exist_ok=True)
    topdir = leg_dir / "topol"
    ff_files = copy_martini_ff(topdir)

    solute_itp_dst = topdir / f"solute_{mol_id}.itp"
    shutil.copy2(itp_src, solute_itp_dst)
    shutil.copy2(pdb_src, leg_dir / "solute_in.pdb")
    shutil.copy2(solvent_box, leg_dir / solvent_box.name)

    with change_directory(leg_dir):
        # Center solute in cubic box with padding, enforcing min_box_nm
        run_gmx(
            "editconf",
            f="solute_in.pdb",
            o="solute_box.gro",
            c="",
            d=f"{cfg.solute_pad_nm:.2f}",
            bt="cubic",
        )
        box_l = _ensure_min_cubic_box(Path("solute_box.gro"), cfg.min_box_nm)

        # Solvate without -p, then group residues & write exact system.top
        run_gmx(
            "solvate",
            cp="solute_box.gro",
            cs=solvent_box.name,
            o="system.gro",
            radius=f"{cfg.solvate_radius_nm:.2f}",
        )

        counts = group_solvated_gro(Path("system.gro"), n_solute, solvent_order)
        total_atoms = n_solute + sum(counts[r] * apm for r, apm in solvent_order)

        # Write system.top
        with open("system.top", "w", encoding="utf-8") as fh:
            for ff in ff_files:
                fh.write(f'#include "topol/{ff.name}"\n')
            fh.write(f'\n#include "topol/{solute_itp_dst.name}"\n\n')
            fh.write(f"[ system ]\nMartini 3 FE: {mol_id} in {solvent}\n\n")
            fh.write("[ molecules ]\n")
            fh.write("; Compound        #mols\n")
            fh.write(f"{moltype:<16s}  1\n")
            for rname, _ in solvent_order:
                if counts.get(rname, 0) > 0:
                    fh.write(f"{rname:<16s}  {counts[rname]}\n")

        write_simple_ndx(Path("system.ndx"), total_atoms, n_solute)

        # Generate per-lambda directories and MDP files
        coul_lambdas, vdw_lambdas, couple_lambda0 = lambda_schedule(cfg, itp_info["has_charge"])
        n_states = len(vdw_lambdas)
        for state_idx in range(n_states):
            lam_dir = Path(f"lambda_{state_idx:02d}")
            lam_dir.mkdir(exist_ok=True)
            (lam_dir / "em.mdp").write_text(
                fe_em_mdp(cfg, moltype, state_idx, coul_lambdas, vdw_lambdas, couple_lambda0),
                encoding="utf-8",
            )
            (lam_dir / "eq.mdp").write_text(
                fe_eq_mdp(
                    cfg, moltype, state_idx, coul_lambdas, vdw_lambdas,
                    couple_lambda0, compressibility=compressibility,
                ),
                encoding="utf-8",
            )
            (lam_dir / "prod.mdp").write_text(
                fe_prod_mdp(
                    cfg, moltype, state_idx, coul_lambdas, vdw_lambdas,
                    couple_lambda0, compressibility=compressibility, nsteps=prod_nsteps,
                ),
                encoding="utf-8",
            )

        leg_meta = {
            "mol_id": mol_id,
            "moltype": moltype,
            "solvent": solvent,
            "octanol_mode": cfg.octanol_mode if solvent == "octanol" else "water",
            "n_solute_beads": n_solute,
            "solvent_counts": counts,
            "total_beads": total_atoms,
            "box_nm": round(box_l, 4),
            "temperature": cfg.temperature,
            "has_charge": itp_info["has_charge"],
            "couple_lambda0": couple_lambda0,
            "coul_lambdas": coul_lambdas,
            "vdw_lambdas": vdw_lambdas,
            "n_states": n_states,
        }
        meta_file.write_text(json.dumps(leg_meta, indent=2), encoding="utf-8")

    logger.info(
        "[%s/%s] Ready: %d solute beads, solvent=%s, box=%.2f nm, %d lambda states",
        mol_id, solvent, n_solute, counts, box_l, n_states,
    )
    return leg_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Set up Martini 3 water/octanol FE legs.")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--subset", type=str, default=None, choices=["smiles_sized", "sdf_random"])
    parser.add_argument("--mols", nargs="+", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--solvents", nargs="+", default=["water", "octanol"], choices=["water", "octanol"])
    parser.add_argument("--prod-nsteps", type=int, default=None, help="Override production steps in prod.mdp")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    rows = load_test_set(cfg.test_set_csv, subset=args.subset, mol_ids=args.mols, limit=args.limit)
    if not rows:
        logger.error("No compounds matched selection in %s", cfg.test_set_csv)
        sys.exit(1)

    n_ok = 0
    n_tot = 0
    for row in rows:
        mol_id = row["mol_id"]
        for solvent in args.solvents:
            n_tot += 1
            try:
                setup_leg(mol_id, solvent, cfg, prod_nsteps=args.prod_nsteps, force=args.force)
                n_ok += 1
            except Exception as exc:
                logger.error("[%s/%s] Setup failed: %s", mol_id, solvent, exc)

    logger.info("FE setup complete: %d/%d legs prepared.", n_ok, n_tot)


if __name__ == "__main__":
    main()
