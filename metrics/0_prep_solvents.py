#!/usr/bin/env python
"""Step 0: Build and equilibrate reusable Martini 3 solvent boxes.

Creates equilibrated NPT boxes in ``<work_dir>/solvents/``:
- ``water_box.gro``        : Martini 3 water (W)
- ``wet_octanol_box.gro``  : Water-saturated 1-octanol (OCO + W, ~25.5 mol% H2O)
- ``dry_octanol_box.gro``  : Pure 1-octanol (OCO) [optional, if --all or octanol_mode=dry]

Usage:
    module load gromacs/2023.4-gpu
    conda activate smartini
    python free_energy/0_prep_solvents.py [--config free_energy/config.yaml] [--all] [--force]
"""

from __future__ import annotations

import argparse
import logging
import math
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from reforge.cli import change_directory

from free_energy.fe_config import (
    FEConfig,
    copy_martini_ff,
    get_martini_params_dir,
    load_config,
    run_gmx,
)
from free_energy.mdp_templates import solvent_em_mdp, solvent_npt_mdp

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s", force=True)
logger = logging.getLogger("fe.solvents")


def _write_single_oco_gro(path: Path) -> None:
    """Write a single Martini 3 1-octanol (OCO) molecule matching solvents_v1.itp.

    OCO topology:
      1 SC2 C1 --(0.390 nm)-- 2 SC2 C2 --(0.350 nm)-- 3 SP1 PC, angle 150 deg.
    """
    d12 = 0.390
    d23 = 0.350
    angle_rad = math.radians(150.0)
    # Place C2 at origin, C1 along -x, PC at 150 deg from C1
    x1, y1, z1 = -d12, 0.0, 0.0
    x2, y2, z2 = 0.0, 0.0, 0.0
    x3 = -d23 * math.cos(angle_rad)
    y3 = d23 * math.sin(angle_rad)
    z3 = 0.0
    # Shift into positive box coordinates
    cx, cy, cz = 1.0, 1.0, 1.0
    lines = [
        "Martini 3 single 1-octanol (OCO) molecule\n",
        "    3\n",
        f"{1:5d}{'OCO':<5s}{'C1':>5s}{1:5d}{cx + x1:8.3f}{cy + y1:8.3f}{cz + z1:8.3f}\n",
        f"{1:5d}{'OCO':<5s}{'C2':>5s}{2:5d}{cx + x2:8.3f}{cy + y2:8.3f}{cz + z2:8.3f}\n",
        f"{1:5d}{'OCO':<5s}{'PC':>5s}{3:5d}{cx + x3:8.3f}{cy + y3:8.3f}{cz + z3:8.3f}\n",
        "   2.00000   2.00000   2.00000\n",
    ]
    path.write_text("".join(lines), encoding="utf-8")


def _write_single_w_gro(path: Path) -> None:
    """Write a single Martini 3 water (W) bead."""
    lines = [
        "Martini 3 single water (W) bead\n",
        "    1\n",
        f"{1:5d}{'W':<5s}{'W':>5s}{1:5d}{0.500:8.3f}{0.500:8.3f}{0.500:8.3f}\n",
        "   1.00000   1.00000   1.00000\n",
    ]
    path.write_text("".join(lines), encoding="utf-8")


def _write_solvent_top(top_path: Path, ff_files: list[Path], title: str, molecules: list[tuple[str, int]]) -> None:
    with open(top_path, "w", encoding="utf-8") as fh:
        for ff in ff_files:
            fh.write(f'#include "topol/{ff.name}"\n')
        fh.write(f"\n[ system ]\n{title}\n\n[ molecules ]\n")
        for molname, count in molecules:
            if count > 0:
                fh.write(f"{molname:<10s} {count}\n")


def _count_gro_residues(gro_path: Path, resname: str, atoms_per_mol: int) -> int:
    with open(gro_path, "r", encoding="utf-8") as fh:
        lines = fh.readlines()
    n_atoms = int(lines[1].strip())
    cnt = sum(1 for l in lines[2 : 2 + n_atoms] if l[5:10].strip() == resname)
    if cnt % atoms_per_mol != 0:
        raise ValueError(f"Atom count {cnt} for {resname} not divisible by {atoms_per_mol}")
    return cnt // atoms_per_mol


def prepare_water_box(cfg: FEConfig, force: bool = False) -> Path:
    out_gro = cfg.water_box_path
    if out_gro.exists() and not force:
        logger.info("Water box already exists: %s", out_gro)
        return out_gro

    src_water = get_martini_params_dir() / "water.gro"
    if not src_water.exists():
        raise FileNotFoundError(f"Bundled Martini 3 water.gro not found at {src_water}")

    cfg.solvents_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_water, out_gro)
    logger.info("Prepared Martini 3 water box: %s", out_gro)
    return out_gro


def prepare_octanol_box(
    cfg: FEConfig,
    wet: bool = True,
    force: bool = False,
    eq_nsteps: int | None = None,
) -> Path:
    label = "wet_octanol" if wet else "dry_octanol"
    out_gro = cfg.solvents_dir / f"{label}_box.gro"
    if out_gro.exists() and not force:
        logger.info("%s box already exists: %s", label, out_gro)
        return out_gro

    build_dir = cfg.solvents_dir / f"build_{label}"
    build_dir.mkdir(parents=True, exist_ok=True)
    ff_files = copy_martini_ff(build_dir / "topol")

    oco_gro = build_dir / "single_oco.gro"
    w_gro = build_dir / "single_w.gro"
    _write_single_oco_gro(oco_gro)
    _write_single_w_gro(w_gro)

    n_oco_target = cfg.wet_octanol_n_oco if wet else cfg.dry_octanol_n_oco
    n_w_target = cfg.wet_octanol_n_w if wet else 0
    box_l = cfg.solvent_init_box_nm
    steps = cfg.solvent_eq_nsteps if eq_nsteps is None else eq_nsteps

    (build_dir / "em.mdp").write_text(solvent_em_mdp(nsteps=cfg.em_nsteps), encoding="utf-8")
    (build_dir / "npt.mdp").write_text(
        solvent_npt_mdp(cfg, nsteps=steps, compressibility=1.0e-4), encoding="utf-8"
    )

    mdrun_kwargs: dict[str, object] = {"ntomp": cfg.ntomp}
    extra_tokens = cfg.mdrun_extra_args.split()
    for i in range(0, len(extra_tokens), 2):
        key = extra_tokens[i].lstrip("-")
        val = extra_tokens[i + 1] if i + 1 < len(extra_tokens) else ""
        mdrun_kwargs[key] = val

    with change_directory(build_dir):
        # Pack OCO into cubic box
        run_gmx(
            "insert-molecules",
            ci=oco_gro.name,
            nmol=n_oco_target,
            box=f"{box_l} {box_l} {box_l}",
            radius="0.21",
            o="packed_oco.gro",
        )
        cur_gro = "packed_oco.gro"
        if wet and n_w_target > 0:
            run_gmx(
                "insert-molecules",
                f=cur_gro,
                ci=w_gro.name,
                nmol=n_w_target,
                radius="0.20",
                o="packed_wet.gro",
            )
            cur_gro = "packed_wet.gro"

        n_oco = _count_gro_residues(Path(cur_gro), "OCO", 3)
        n_w = _count_gro_residues(Path(cur_gro), "W", 1) if wet else 0
        if wet:
            mol_pct_h2o = 100.0 * (4 * n_w) / (n_oco + 4 * n_w)
            logger.info(
                "Packed %s: %d OCO + %d W beads (%.1f mol%% H2O)",
                label, n_oco, n_w, mol_pct_h2o,
            )
        else:
            logger.info("Packed %s: %d OCO molecules", label, n_oco)

        _write_solvent_top(
            Path("system.top"),
            ff_files,
            f"Martini 3 {label} box",
            [("OCO", n_oco), ("W", n_w)],
        )

        # Energy minimization
        run_gmx("grompp", f="em.mdp", c=cur_gro, p="system.top", o="em.tpr", maxwarn="1")
        run_gmx("mdrun", deffnm="em", **mdrun_kwargs)

        # NPT equilibration to equilibrium density
        run_gmx("grompp", f="npt.mdp", c="em.gro", p="system.top", o="npt.tpr", maxwarn="1")
        run_gmx("mdrun", deffnm="npt", **mdrun_kwargs)

        shutil.copy2("npt.gro", out_gro)

    logger.info("Equilibrated %s box written to %s", label, out_gro)
    return out_gro


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare reusable Martini 3 solvent boxes.")
    parser.add_argument("--config", type=str, default=None, help="Path to free_energy config.yaml")
    parser.add_argument("--all", action="store_true", help="Build both wet and dry octanol boxes")
    parser.add_argument("--force", action="store_true", help="Rebuild boxes even if they exist")
    parser.add_argument("--eq-nsteps", type=int, default=None, help="Override solvent NPT equilibration steps")
    args = parser.parse_args()

    cfg = load_config(args.config)
    prepare_water_box(cfg, force=args.force)

    if args.all:
        prepare_octanol_box(cfg, wet=True, force=args.force, eq_nsteps=args.eq_nsteps)
        prepare_octanol_box(cfg, wet=False, force=args.force, eq_nsteps=args.eq_nsteps)
    else:
        prepare_octanol_box(
            cfg,
            wet=(cfg.octanol_mode == "wet"),
            force=args.force,
            eq_nsteps=args.eq_nsteps,
        )


if __name__ == "__main__":
    main()
