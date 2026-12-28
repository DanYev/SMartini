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
import math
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


def _has_unsupported_fe_bonded(itp_path: Path) -> bool:
    """Return True if an ITP contains GROMACS FE-unsupported angle funct=10 or dihedral funct=11."""
    if not itp_path.exists():
        return False
    sec = ""
    for line in itp_path.read_text(encoding="utf-8").splitlines():
        code = line.split(";", 1)[0].strip()
        if not code or code.startswith("#"):
            continue
        if code.startswith("[") and code.endswith("]"):
            sec = code[1:-1].strip().lower()
            continue
        parts = code.split()
        if sec == "angles" and len(parts) >= 4 and parts[3] == "10":
            return True
        if sec == "dihedrals" and len(parts) >= 5 and parts[4] == "11":
            return True
    return False


def _fe_angle_reaches_linearity(
    fe_funct: int,
    theta0_deg: float,
    fe_k: float,
    temperature: float = 300.0,
    cutoff_deg: float = 165.0,
    wall_deg: float = 175.0,
    min_barrier_kj: float = 15.0,
) -> bool:
    """Return True if an FE-converted angle (funct=1 or 2) can thermally reach 0/180 deg."""
    if theta0_deg >= cutoff_deg or theta0_deg <= 180.0 - cutoff_deg:
        return True
    kT = 0.008314462618 * float(temperature)
    if fe_funct == 1:
        sigma_deg = math.degrees(math.sqrt(kT / max(float(fe_k), 1e-9)))
        return (theta0_deg + 3.0 * sigma_deg >= cutoff_deg) or (
            theta0_deg - 3.0 * sigma_deg <= 180.0 - cutoff_deg
        )
    if fe_funct == 2:
        c0 = math.cos(math.radians(theta0_deg))
        for w in (wall_deg, 180.0 - wall_deg):
            cw = math.cos(math.radians(w))
            if 0.5 * float(fe_k) * ((cw - c0) ** 2) < min_barrier_kj:
                return True
        return False
    return False


def _sanitize_itp_for_fe(src_itp: Path, dst_itp: Path) -> tuple[int, int, int]:
    """Copy solute ITP for GROMACS FE, converting unsupported funct=10/11 bonded types.

    GROMACS ``couple-moltype`` free-energy calculations abort on ``F_RESTRANGLES``
    (angle funct=10) and ``F_CBTDIHS`` (dihedral funct=11) even with
    ``couple-intramol = no``. This preserves the original fitted ITP on disk and
    writes a FE-compatible copy in ``fe/<solvent>/topol/``:

    - Angle funct=10 (ReB: 0.5*k*(cos(t)-cos(t0))^2/sin^2(t)) ->
      funct=2 (G96: 0.5*(k/sin^2(t0))*(cos(t)-cos(t0))^2) for t0 in [15, 165] deg,
      or funct=1 (harmonic: 0.5*k*(t-t0)^2) for near-linear angles.
    - Dihedral funct=11 (CBT: k*sin^3(t1)*sin^3(t2)*sum_{n=0}^4 a_n cos^n(phi)):
      dropped if either flanking FE angle can thermally reach 0/180 deg (since
      funct=3 RB lacks CBT's sin^3 damping and hits a 1/sin(theta) singularity);
      otherwise converted to funct=3 (Ryckaert-Bellemans).
    - Dihedral funct=9/1/3: dropped in the FE copy if either flanking FE angle
      can thermally reach 0/180 deg (prevents mu=inf / do_pairs SIGSEGV; safe
      for solvation FE because ``couple-intramol = no`` cancels intramolecular
      bonded energies identically between lambda=0 and lambda=1).
    """
    lines = src_itp.read_text(encoding="utf-8").splitlines()

    # Pass 1: collect FE-converted angle parameters keyed by unordered (i, j, k)
    angle_eq_deg: dict[tuple[int, int, int], float] = {}
    angle_fe_params: dict[tuple[int, int, int], tuple[int, float, float]] = {}
    sec = ""
    for line in lines:
        code = line.split(";", 1)[0].strip()
        if not code or code.startswith("#"):
            continue
        if code.startswith("[") and code.endswith("]"):
            sec = code[1:-1].strip().lower()
            continue
        if sec == "angles":
            parts = code.split()
            if len(parts) >= 6:
                try:
                    ai, aj, ak = int(parts[0]), int(parts[1]), int(parts[2])
                    afunct = int(parts[3])
                    theta0 = float(parts[4])
                    fc = float(parts[5])
                    angle_eq_deg[(ai, aj, ak)] = theta0
                    angle_eq_deg[(ak, aj, ai)] = theta0
                    if afunct == 10:
                        sin2 = math.sin(math.radians(theta0)) ** 2
                        if sin2 >= 0.067:
                            fe_pair = (2, theta0, fc / sin2)
                        else:
                            fe_pair = (1, theta0, fc)
                    else:
                        fe_pair = (afunct, theta0, fc)
                    angle_fe_params[(ai, aj, ak)] = fe_pair
                    angle_fe_params[(ak, aj, ai)] = fe_pair
                except ValueError:
                    pass

    def _flanking_is_linear(ai: int, aj: int, ak: int, al: int) -> bool:
        for triplet in ((ai, aj, ak), (aj, ak, al)):
            params = angle_fe_params.get(triplet)
            if params is not None and _fe_angle_reaches_linearity(*params):
                return True
        return False

    # Pass 2: rewrite funct=10 angles and funct=11/singular dihedrals
    out_lines: list[str] = []
    n_reb_conv = 0
    n_cbt_conv = 0
    n_dih_dropped = 0
    sec = ""
    for line in lines:
        if ";" in line:
            code_part, comment_part = line.split(";", 1)
            comment_suffix = f" ; {comment_part.strip()}"
        else:
            code_part = line
            comment_suffix = ""
        stripped = code_part.strip()
        if not stripped or stripped.startswith("#"):
            out_lines.append(line)
            continue
        if stripped.startswith("[") and stripped.endswith("]"):
            sec = stripped[1:-1].strip().lower()
            out_lines.append(line)
            continue

        parts = stripped.split()
        if sec == "angles" and len(parts) >= 6 and parts[3] == "10":
            ai, aj, ak = int(parts[0]), int(parts[1]), int(parts[2])
            theta0 = float(parts[4])
            k_reb = float(parts[5])
            sin2 = math.sin(math.radians(theta0)) ** 2
            if sin2 >= 0.067:  # theta0 in [15, 165] deg -> G96 cosine-harmonic
                k_g96 = k_reb / sin2
                out_lines.append(
                    f"  {ai:3d} {aj:3d} {ak:3d}       2  {theta0:6.2f}  {k_g96:10.3f} ; fe_conv_from_reb10{comment_suffix}"
                )
            else:  # near-linear -> standard harmonic angle
                out_lines.append(
                    f"  {ai:3d} {aj:3d} {ak:3d}       1  {theta0:6.2f}  {k_reb:10.3f} ; fe_conv_from_reb10_linear{comment_suffix}"
                )
            n_reb_conv += 1
            continue

        if sec == "dihedrals" and len(parts) >= 11 and parts[4] == "11":
            ai, aj, ak, al = int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3])
            if _flanking_is_linear(ai, aj, ak, al):
                out_lines.append(f"; fe_dropped_linear_cbt11: {line.strip()}")
                n_dih_dropped += 1
                continue
            k_phi = float(parts[5])
            a_coeffs = [float(parts[6 + n]) for n in range(5)]
            t1 = angle_eq_deg.get((ai, aj, ak), 109.5)
            t2 = angle_eq_deg.get((aj, ak, al), 109.5)
            sin3_prod = (math.sin(math.radians(t1)) ** 3) * (math.sin(math.radians(t2)) ** 3)
            c_rb = [((-1.0) ** n) * k_phi * sin3_prod * a_coeffs[n] for n in range(5)] + [0.0]
            c_str = " ".join(f"{c:10.4f}" for c in c_rb)
            out_lines.append(
                f"  {ai:3d} {aj:3d} {ak:3d} {al:3d}    3  {c_str} ; fe_conv_from_cbt11{comment_suffix}"
            )
            n_cbt_conv += 1
            continue

        if sec == "dihedrals" and len(parts) >= 7 and parts[4] in ("1", "3", "9"):
            ai, aj, ak, al = int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3])
            if _flanking_is_linear(ai, aj, ak, al):
                out_lines.append(f"; fe_dropped_linear_dih{parts[4]}: {line.strip()}")
                n_dih_dropped += 1
                continue

        out_lines.append(line)

    dst_itp.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    return n_reb_conv, n_cbt_conv, n_dih_dropped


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
            has_bad_bonded = _has_unsupported_fe_bonded(leg_dir / "topol" / f"solute_{mol_id}.itp")
            if old_done or (schedule_matches and not has_bad_bonded):
                logger.info("[%s/%s] Already set up (%s)", mol_id, solvent, leg_dir)
                return leg_dir
            reason = (
                "contains FE-unsupported funct=10/11 bonded terms"
                if has_bad_bonded
                else f"old schedule ({old_n} states != {len(vdw_lambdas)})"
            )
            logger.info("[%s/%s] Incomplete leg %s; rebuilding.", mol_id, solvent, reason)
            shutil.rmtree(leg_dir)
        except Exception:
            logger.info("[%s/%s] Already set up (%s)", mol_id, solvent, leg_dir)
            return leg_dir
    elif force and leg_dir.exists():
        shutil.rmtree(leg_dir)

    leg_dir.mkdir(parents=True, exist_ok=True)
    topdir = leg_dir / "topol"
    ff_files = copy_martini_ff(topdir)

    solute_itp_dst = topdir / f"solute_{mol_id}.itp"
    n_reb, n_cbt, n_drop = _sanitize_itp_for_fe(itp_src, solute_itp_dst)
    if n_reb or n_cbt or n_drop:
        logger.info(
            "[%s/%s] Sanitized FE solute copy: %d ReB(10->2/1), %d CBT(11->3), %d linear-prone dihedrals dropped",
            mol_id, solvent, n_reb, n_cbt, n_drop,
        )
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
    rows = load_test_set(cfg.set_csv, subset=args.subset, mol_ids=args.mols, limit=args.limit)
    if not rows:
        logger.error("No compounds matched selection in %s", cfg.set_csv)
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
