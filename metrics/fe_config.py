"""Configuration, Martini 3 topology/GRO helpers, and GROMACS wrapper utilities."""

from __future__ import annotations

import csv
import os
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import yaml

# Import GROMACS / SLURM / directory helpers from reforge.cli as requested
from reforge.cli import change_directory, gmx as reforge_gmx, resolve_gmx_callable, sbatch

REPO_ROOT = Path(__file__).resolve().parent.parent
FE_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG_PATH = FE_DIR / "config.yaml"

MARTINI_FF_FILES = [
    "martini_v3.0.0.itp",
    "martini_v3.0.0_ions_v1.itp",
    "martini_v3.0.0_solvents_v1.itp",
    "martini_v3.0.0_phospholipids_v1.itp",
    "martini_v3.0.0_nucleobases_v1.itp",
    "martini_v3.0.0_sugars_v2.itp",
    "martini_v3.0.0_small_molecules_v2.itp",
]

# R in kJ / (mol * K)
GAS_CONSTANT_KJ = 8.314462618e-3


@dataclass
class FEConfig:
    test_set_csv: Path = Path("datasets/test_set/test_set.csv")
    work_dir: Path = Path("free_energy/work")
    temperature: float = 300.0
    pressure_bar: float = 1.0
    octanol_mode: str = "wet"
    wet_octanol_n_oco: int = 290
    wet_octanol_n_w: int = 26
    dry_octanol_n_oco: int = 300
    solvent_init_box_nm: float = 4.5
    solvent_eq_nsteps: int = 10000
    min_box_nm: float = 3.6
    solute_pad_nm: float = 1.5
    solvate_radius_nm: float = 0.21
    dt: float = 0.010
    em_nsteps: int = 1000
    eq_nsteps: int = 10000
    prod_nsteps: int = 100000
    nstdhdl: int = 100
    discard_ps: float = 50.0
    vdw_lambdas: list[float] = field(
        default_factory=lambda: [
            0.00, 0.10, 0.20, 0.30, 0.40, 0.50,
            0.60, 0.65, 0.70, 0.75, 0.80, 0.90, 1.00,
        ]
    )
    coul_lambdas_charged: list[float] = field(
        default_factory=lambda: [0.00, 0.25, 0.50, 0.75, 1.00]
    )
    sc_alpha: float = 0.5
    sc_power: int = 1
    sc_sigma: float = 0.30
    use_vsites: bool = False
    logp_file: str = "logP_smi_extended.dat"
    gmx_module: str = "gromacs-2023.3-openmpi-cuda-qx"
    conda_env: str = "smartini"
    ntomp: int = 2
    mdrun_extra_args: str = "-nb cpu"
    slurm: dict[str, Any] = field(
        default_factory=lambda: {
            "partition": "htc",
            "qos": "public",
            "time": "04:00:00",
            "batch_time": "04:00:00",
            "cpus_per_task": 2,
            "mem": "2G",
            "gres": "",
        }
    )

    @property
    def solvents_dir(self) -> Path:
        return self.work_dir / "solvents"

    @property
    def molecules_dir(self) -> Path:
        return self.work_dir / "molecules"

    @property
    def results_dir(self) -> Path:
        return self.work_dir / "results"

    @property
    def octanol_box_path(self) -> Path:
        name = "wet_octanol_box.gro" if self.octanol_mode == "wet" else "dry_octanol_box.gro"
        return self.solvents_dir / name

    @property
    def water_box_path(self) -> Path:
        return self.solvents_dir / "water_box.gro"


def _resolve_repo_path(p: str | Path) -> Path:
    path = Path(p)
    return path if path.is_absolute() else (REPO_ROOT / path).resolve()


def load_config(config_path: Optional[str | Path] = None) -> FEConfig:
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    cfg = FEConfig()
    if path.exists():
        with open(path, "r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
        for k, v in data.items():
            if not hasattr(cfg, k):
                raise ValueError(f"Unknown key in {path}: {k}")
            setattr(cfg, k, v)
    cfg.test_set_csv = _resolve_repo_path(cfg.test_set_csv)
    cfg.work_dir = _resolve_repo_path(cfg.work_dir)
    return cfg


def get_martini_params_dir() -> Path:
    import smartini

    return Path(smartini.__file__).resolve().parent / "cgmd_params"


def copy_martini_ff(topdir: Path) -> list[Path]:
    """Copy Martini 3 force-field .itp files into ``topdir`` in deterministic order."""
    src_dir = get_martini_params_dir()
    topdir.mkdir(parents=True, exist_ok=True)
    copied: list[Path] = []
    for name in MARTINI_FF_FILES:
        src = src_dir / name
        if src.exists():
            dst = topdir / name
            shutil.copy2(src, dst)
            copied.append(dst)
    if not copied:
        raise FileNotFoundError(f"No Martini 3 .itp files found in {src_dir}")
    return copied


from contextlib import contextmanager


@contextmanager
def _clean_mpi_env():
    """Temporarily unset SLURM/PMI env vars when invoking single-rank ``gmx_mpi``.

    OpenMPI builds without SLURM PMIx support abort with ``OPAL ERROR`` if
    ``gmx_mpi`` is invoked directly inside a SLURM allocation. Restores the
    original environment immediately after the call so ``sbatch`` is unaffected.
    """
    prefixes = ("SLURM_", "PMI_", "PMIX_", "OMPI_", "PRTE_", "I_MPI_", "HYDRA_")
    saved = {k: os.environ.pop(k) for k in list(os.environ.keys()) if k.startswith(prefixes)}
    try:
        yield
    finally:
        os.environ.update(saved)


def run_gmx(command: str, **kwargs: Any) -> None:
    """Thin wrapper around ``reforge.cli.gmx`` verifying GROMACS availability."""
    exe = resolve_gmx_callable()
    if shutil.which(exe) is None:
        raise RuntimeError(
            f"GROMACS executable '{exe}' not found on PATH. "
            "Load a GROMACS module first (e.g. `module load gromacs-2023.3-openmpi-cuda-qx`)."
        )
    if Path(exe).name == "gmx_mpi":
        with _clean_mpi_env():
            reforge_gmx(command, gmx_callable=exe, **kwargs)
    else:
        reforge_gmx(command, gmx_callable=exe, **kwargs)


def load_test_set(
    csv_path: Path,
    subset: Optional[str] = None,
    mol_ids: Optional[list[str]] = None,
    limit: Optional[int] = None,
) -> list[dict[str, str]]:
    """Read molecule manifest CSV and apply optional filters."""
    rows: list[dict[str, str]] = []
    with open(csv_path, "r", newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if subset and row.get("subset") != subset:
                continue
            if mol_ids and row.get("mol_id") not in mol_ids:
                continue
            rows.append(row)
    if limit is not None:
        rows = rows[:limit]
    return rows


def parse_itp_info(itp_path: Path) -> dict[str, Any]:
    """Extract moleculetype name, bead count, bead types, and charges from an .itp file."""
    section = None
    moltype = None
    beads: list[dict[str, Any]] = []
    with open(itp_path, "r", encoding="utf-8") as fh:
        for raw in fh:
            line = raw.split(";", 1)[0].strip()
            if not line:
                continue
            m = re.match(r"^\[\s*([^\]]+?)\s*\]$", line)
            if m:
                section = m.group(1).lower()
                continue
            if section == "moleculetype" and moltype is None:
                moltype = line.split()[0]
            elif section == "atoms":
                parts = line.split()
                if len(parts) >= 7:
                    beads.append(
                        {
                            "id": int(parts[0]),
                            "type": parts[1],
                            "resnr": int(parts[2]),
                            "resname": parts[3],
                            "atom": parts[4],
                            "cgnr": int(parts[5]),
                            "charge": float(parts[6]),
                        }
                    )
    if moltype is None:
        raise ValueError(f"Could not find [moleculetype] in {itp_path}")
    has_charge = any(abs(b["charge"]) > 1e-6 for b in beads)
    total_charge = sum(b["charge"] for b in beads)
    return {
        "moltype": moltype,
        "n_beads": len(beads),
        "bead_types": [b["type"] for b in beads],
        "has_charge": has_charge,
        "total_charge": total_charge,
    }


def read_gro(gro_path: Path) -> tuple[str, list[dict[str, Any]], str]:
    """Read a GROMACS .gro file preserving exact residue/atom records and box line."""
    with open(gro_path, "r", encoding="utf-8") as fh:
        lines = fh.readlines()
    title = lines[0].rstrip("\n")
    n_atoms = int(lines[1].strip())
    atoms: list[dict[str, Any]] = []
    for idx in range(2, 2 + n_atoms):
        line = lines[idx]
        resnr = int(line[0:5])
        resname = line[5:10].strip()
        atomname = line[10:15].strip()
        atomnr = int(line[15:20])
        rest = line[20:].rstrip("\n")
        atoms.append(
            {
                "resnr": resnr,
                "resname": resname,
                "atomname": atomname,
                "atomnr": atomnr,
                "rest": rest,
            }
        )
    box_line = lines[2 + n_atoms].rstrip("\n")
    return title, atoms, box_line


def write_gro(gro_path: Path, title: str, atoms: list[dict[str, Any]], box_line: str) -> None:
    """Write a GROMACS .gro file with cleanly renumbered residues and atoms."""
    with open(gro_path, "w", encoding="utf-8") as fh:
        fh.write(f"{title}\n")
        fh.write(f"{len(atoms):5d}\n")
        for i, atom in enumerate(atoms, start=1):
            fh.write(
                f"{atom['resnr'] % 100000:5d}"
                f"{atom['resname']:<5s}"
                f"{atom['atomname']:>5s}"
                f"{i % 100000:5d}"
                f"{atom['rest']}\n"
            )
        fh.write(f"{box_line}\n")


def group_solvated_gro(
    gro_path: Path,
    n_solute_atoms: int,
    solvent_order: list[tuple[str, int]],
) -> dict[str, int]:
    """Reorder solvent molecules in ``gro_path`` to match ``solvent_order``.

    ``gmx solvate`` with a multi-component box (e.g. wet octanol: ``OCO`` + ``W``)
    can leave solvent residues interleaved or fail to update ``system.top``
    accurately. This function keeps the first ``n_solute_atoms`` untouched, groups
    all remaining solvent residues contiguously by residue name in the order
    specified by ``solvent_order`` = ``[(resname, atoms_per_mol), ...]``, rewrites
    ``gro_path``, and returns exact molecule counts ``{resname: count}``.
    """
    title, atoms, box_line = read_gro(gro_path)
    solute_atoms = atoms[:n_solute_atoms]
    solvent_atoms = atoms[n_solute_atoms:]

    # Group solvent atoms into individual residues by (resnr, resname) transitions
    residues: list[tuple[str, list[dict[str, Any]]]] = []
    cur_key: tuple[int, str] | None = None
    cur_group: list[dict[str, Any]] = []
    for a in solvent_atoms:
        key = (int(a["resnr"]), str(a["resname"]))
        if key != cur_key:
            if cur_group and cur_key is not None:
                residues.append((cur_key[1], cur_group))
            cur_key = key
            cur_group = [a]
        else:
            cur_group.append(a)
    if cur_group and cur_key is not None:
        residues.append((cur_key[1], cur_group))

    by_resname: dict[str, list[list[dict[str, Any]]]] = {r: [] for r, _ in solvent_order}
    for rname, grp in residues:
        if rname not in by_resname:
            raise ValueError(f"Unexpected solvent residue '{rname}' in {gro_path}")
        by_resname[rname].append(grp)

    new_atoms: list[dict[str, Any]] = []
    # Renumber solute as residue 1
    for a in solute_atoms:
        a_copy = dict(a)
        a_copy["resnr"] = 1
        new_atoms.append(a_copy)

    counts: dict[str, int] = {}
    res_counter = 2
    for rname, atoms_per_mol in solvent_order:
        mol_list = by_resname[rname]
        for grp in mol_list:
            if len(grp) != atoms_per_mol:
                raise ValueError(
                    f"Residue {rname} has {len(grp)} atoms, expected {atoms_per_mol}"
                )
            for a in grp:
                a_copy = dict(a)
                a_copy["resnr"] = res_counter
                new_atoms.append(a_copy)
            res_counter += 1
        counts[rname] = len(mol_list)

    write_gro(gro_path, title, new_atoms, box_line)
    return counts


def lambda_schedule(cfg: FEConfig, has_charge: bool) -> tuple[list[float], list[float], str]:
    """Return ``(coul_lambdas, vdw_lambdas, couple_lambda0)`` for a solute."""
    if not has_charge:
        vdw = list(cfg.vdw_lambdas)
        coul = [0.0] * len(vdw)
        return coul, vdw, "vdw"

    # Staged decoupling for charged solutes: turn off electrostatics first, then vdW
    c_stage = list(cfg.coul_lambdas_charged)
    v_stage = list(cfg.vdw_lambdas)
    # Avoid duplicating the (coul=1.0, vdw=0.0) boundary state
    if v_stage and abs(v_stage[0]) < 1e-9:
        v_tail = v_stage[1:]
    else:
        v_tail = v_stage
    coul = c_stage + [1.0] * len(v_tail)
    vdw = [0.0] * len(c_stage) + v_tail
    return coul, vdw, "vdw-q"


def write_simple_ndx(ndx_path: Path, n_total: int, n_solute: int) -> None:
    """Write a minimal GROMACS index file with System, Solute, and Solvent groups."""

    def _write_grp(fh, name: str, indices: list[int]) -> None:
        fh.write(f"[ {name} ]\n")
        for i in range(0, len(indices), 15):
            fh.write(" ".join(str(x) for x in indices[i : i + 15]) + "\n")
        fh.write("\n")

    with open(ndx_path, "w", encoding="utf-8") as fh:
        _write_grp(fh, "System", list(range(1, n_total + 1)))
        _write_grp(fh, "Solute", list(range(1, n_solute + 1)))
        if n_total > n_solute:
            _write_grp(fh, "Solvent", list(range(n_solute + 1, n_total + 1)))
