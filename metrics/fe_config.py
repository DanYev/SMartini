"""Configuration, Martini 3 topology/GRO helpers, and GROMACS wrapper utilities."""

from __future__ import annotations

import csv
import datetime
import fcntl
import json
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
FE_SCRIPTS_DIR = FE_DIR / "free_energy"
DEFAULT_CONFIG_PATH = FE_DIR / "config.yaml"
FAILED_JSON_NAME = "failed.json"

MARTINI_FF_FILES = [
    "martini_v3.0.0.itp",
    "martini_v3.0.0_ions_v1.itp",
    "martini_v3.0.0_solvents_v1.itp",
    "martini_v3.0.0_phospholipids_v1.itp",
    "martini_v3.0.0_nucleobases_v1.itp",
    "martini_v3.0.0_sugars_v2.itp",
]

# R in kJ / (mol * K)
GAS_CONSTANT_KJ = 8.314462618e-3


@dataclass
class FEConfig:
    set_csv: Path = Path("metrics/test_set/test_set.csv")
    work_dir: Path = Path("metrics/work")
    solvents_dir: Path = Path("metrics/solvents")
    temperature: float = 300.0
    pressure_bar: float = 1.0
    octanol_mode: str = "wet"
    wet_octanol_n_oco: int = 290
    wet_octanol_n_w: int = 26
    dry_octanol_n_oco: int = 300
    solvent_init_box_nm: float = 4.5
    solvent_eq_nsteps: int = 10000
    min_box_nm: float = 3.0
    solute_pad_nm: float = 1.2
    solvate_radius_nm: float = 0.21
    dt: float = 0.010
    em_nsteps: int = 1000
    eq_nsteps: int = 5000
    prod_nsteps: int = 50000
    nstdhdl: int = 50
    discard_ps: float = 30.0
    vdw_lambdas: list[float] = field(
        default_factory=lambda: [
            0.00, 0.20, 0.40, 0.60, 0.75, 0.90, 1.00,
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
    bead_gnn_model: Optional[str] = "delta_s4"
    bead_gnn_max_step: Optional[int] = None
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
    def molecules_dir(self) -> Path:
        return self.work_dir / "molecules"

    @property
    def results_dir(self) -> Path:
        return self.work_dir

    @property
    def csv_dir(self) -> Path:
        return self.results_dir / "csv"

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
            if k == "test_set_csv":
                k = "set_csv"
            if not hasattr(cfg, k):
                raise ValueError(f"Unknown key in {path}: {k}")
            setattr(cfg, k, v)
    cfg.set_csv = _resolve_repo_path(cfg.set_csv)
    cfg.work_dir = _resolve_repo_path(cfg.work_dir)
    cfg.solvents_dir = _resolve_repo_path(cfg.solvents_dir)
    return cfg


_NON_WORK_DIRS = {"free_energy", "solvents", "plots", "__pycache__"}
_WORK_DIR_SENTINELS = (
    "molecules",
    "fe_summary.csv",
    "sasa_summary.csv",
    "wasserstein_summary.csv",
    "wasserstein_terms.csv",
)


def _available_work_dirs() -> list[str]:
    """List existing benchmark work directories under ``metrics/``."""
    if not FE_DIR.is_dir():
        return []
    return sorted(
        p.name
        for p in FE_DIR.iterdir()
        if p.is_dir() and not p.name.startswith(".") and p.name not in _NON_WORK_DIRS
    )


def discover_work_dirs() -> list[Path]:
    """Return sorted existing benchmark work directories under ``metrics/``."""
    if not FE_DIR.is_dir():
        return []
    found: list[Path] = []
    for p in sorted(FE_DIR.iterdir(), key=lambda x: x.name):
        if not p.is_dir() or p.name.startswith(".") or p.name in _NON_WORK_DIRS:
            continue
        if any((p / sentinel).exists() for sentinel in _WORK_DIR_SENTINELS):
            found.append(p.resolve())
    return found


def resolve_manifest_csv(work_dir: Path) -> Path | None:
    """Resolve ``<name>.csv`` for ``work_dir``, preferring ``<work_dir>/<name>.csv`` over ``datasets/<name>/<name>.csv``."""
    name = work_dir.name
    in_work = (work_dir / f"{name}.csv").resolve()
    if in_work.is_file():
        return in_work
    in_datasets = (REPO_ROOT / "datasets" / name / f"{name}.csv").resolve()
    if in_datasets.is_file():
        return in_datasets
    return None


def _available_datasets() -> list[str]:
    """List dataset names with a ``metrics/<name>/<name>.csv`` or ``datasets/<name>/<name>.csv`` manifest."""
    found: set[str] = set()
    for root in (FE_DIR, REPO_ROOT / "datasets"):
        if not root.is_dir():
            continue
        for p in root.iterdir():
            if p.is_dir() and not p.name.startswith(".") and p.name not in _NON_WORK_DIRS and (p / f"{p.name}.csv").is_file():
                found.add(p.name)
    return sorted(found)


def apply_work_dir_override(
    cfg: FEConfig,
    work_dir: Optional[str | Path],
    *,
    must_exist: bool = True,
    allow_dataset_manifest: bool = False,
) -> FEConfig:
    """Override ``cfg.work_dir`` (and auto-match ``cfg.set_csv`` when available).

    Accepts either a path (e.g. ``metrics/mad`` or an absolute path) or a bare
    benchmark name (e.g. ``mad``, ``test_set_2`` -> ``metrics/<name>``). If a
    matching manifest exists at ``<work_dir>/<name>.csv`` (or falls back to
    ``datasets/<name>/<name>.csv``), ``cfg.set_csv`` is updated automatically
    so ``-w`` works without editing ``metrics/config.yaml``.

    When ``must_exist=True`` (the default), verifies that ``cfg.work_dir`` is an
    existing directory and raises ``FileNotFoundError`` otherwise. Set
    ``allow_dataset_manifest=True`` for entry-point scripts that legitimately
    initialize a new work directory from an existing dataset manifest.
    """
    if work_dir:
        raw = str(work_dir).strip()
        wd = Path(raw)
        if not wd.is_absolute():
            if len(wd.parts) == 1 and not (REPO_ROOT / wd).exists() and (FE_DIR / wd).parent == FE_DIR:
                wd = (FE_DIR / wd).resolve()
            else:
                wd = (REPO_ROOT / wd).resolve()
        cfg.work_dir = wd

        candidate_csv = resolve_manifest_csv(wd)
        if candidate_csv is not None:
            cfg.set_csv = candidate_csv

    if must_exist and not cfg.work_dir.is_dir():
        candidate_csv = resolve_manifest_csv(cfg.work_dir)
        if not (allow_dataset_manifest and candidate_csv is not None):
            hint_parts: list[str] = []
            avail_wd = _available_work_dirs()
            if avail_wd:
                hint_parts.append(f"existing work dirs under metrics/: {', '.join(avail_wd)}")
            if allow_dataset_manifest:
                avail_ds = _available_datasets()
                if avail_ds:
                    hint_parts.append(f"available datasets: {', '.join(avail_ds)}")
            hint = f" ({'; '.join(hint_parts)})" if hint_parts else ""
            raise FileNotFoundError(f"Work directory does not exist: {cfg.work_dir}{hint}")

    return cfg


def snapshot_config(
    cfg: FEConfig,
    src_config: Optional[str | Path] = None,
    filename: str = "submitted_config.yaml",
) -> Path:
    """Write a frozen config snapshot under ``cfg.work_dir`` for SLURM workers.

    Freezing the config at submission time prevents a race condition when
    ``metrics/config.yaml`` is edited between back-to-back batch submissions
    for different benchmark sets.
    """
    src_path = Path(src_config) if src_config else DEFAULT_CONFIG_PATH
    data: dict[str, Any] = {}
    if src_path.exists():
        with open(src_path, "r", encoding="utf-8") as fh:
            loaded = yaml.safe_load(fh) or {}
            if isinstance(loaded, dict):
                data = loaded
    data["set_csv"] = str(cfg.set_csv)
    data["work_dir"] = str(cfg.work_dir)
    data["solvents_dir"] = str(cfg.solvents_dir)
    data["bead_gnn_model"] = cfg.bead_gnn_model
    data["bead_gnn_max_step"] = cfg.bead_gnn_max_step
    data.pop("test_set_csv", None)

    cfg.work_dir.mkdir(parents=True, exist_ok=True)
    out_path = cfg.work_dir / filename
    tmp_path = cfg.work_dir / f".{filename}.{os.getpid()}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(data, fh, sort_keys=False)
    os.replace(tmp_path, out_path)
    return out_path.resolve()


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


# =============================================================================
# Failure tracking (<mol_dir>/failed.json -> <work_dir>/failed.csv)
# =============================================================================

def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


@contextmanager
def file_lock(lock_path: Path):
    """Advisory exclusive file lock to serialize shared summary merges across SLURM jobs."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with open(lock_path, "a+", encoding="utf-8") as fh:
        locked = False
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            locked = True
        except OSError:
            pass
        try:
            yield
        finally:
            if locked:
                try:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
                except OSError:
                    pass


def record_failure(cfg: FEConfig, mol_id: str, failed_step: str, error: str) -> Path:
    """Record a per-molecule failure marker and atomically refresh ``work/failed.csv``."""
    mol_dir = cfg.molecules_dir / mol_id
    mol_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "mol_id": mol_id,
        "failed_step": failed_step,
        "error": " ".join(str(error).splitlines()).strip()[:300],
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
    }
    fail_path = mol_dir / FAILED_JSON_NAME
    _atomic_write_text(fail_path, json.dumps(payload, indent=2) + "\n")
    refresh_failed_csv(cfg, audit_disk=False)
    return fail_path


def clear_failure(cfg: FEConfig, mol_id: str, step_prefix: str | None = None) -> None:
    """Remove ``<mol_dir>/failed.json`` when a molecule succeeds at a step."""
    fail_path = cfg.molecules_dir / mol_id / FAILED_JSON_NAME
    if not fail_path.exists():
        return
    if step_prefix is not None:
        try:
            data = json.loads(fail_path.read_text(encoding="utf-8"))
            if not str(data.get("failed_step", "")).startswith(step_prefix):
                return
        except Exception:
            pass
    fail_path.unlink(missing_ok=True)
    refresh_failed_csv(cfg, audit_disk=False)


def _infer_disk_failure(mol_id: str, mol_dir: Path) -> dict[str, str] | None:
    """Infer an unrecorded failure (e.g. SLURM timeout/OOM) from on-disk outputs."""
    if not mol_dir.exists():
        return None

    has_aamd = (mol_dir / "aa_md" / "samples.xtc").exists()
    if not has_aamd:
        return {
            "mol_id": mol_id,
            "failed_step": "aamd",
            "error": "missing aa_md/samples.xtc",
            "timestamp": "",
        }

    has_itp = (mol_dir / f"{mol_id}.itp").exists()
    has_fit_done = (mol_dir / "fit_done.json").exists()
    if not (has_itp and has_fit_done):
        has_cg = (mol_dir / "cg_md" / "mdrun" / "samples.xtc").exists()
        detail = "missing fit_done.json (cg_md partial)" if has_cg else "missing fit_done.json / fitted .itp"
        return {
            "mol_id": mol_id,
            "failed_step": "fit",
            "error": detail,
            "timestamp": "",
        }

    # Check partially started FE legs (e.g., timed-out SLURM batch)
    fe_dir = mol_dir / "fe"
    if fe_dir.exists():
        incomplete_legs: list[str] = []
        for solv in ("water", "octanol"):
            leg_dir = fe_dir / solv
            meta_path = leg_dir / "fe_leg_meta.json"
            if not leg_dir.exists():
                continue
            if not meta_path.exists():
                incomplete_legs.append(f"{solv}:setup_incomplete")
                continue
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                n_states = int(meta.get("n_states", 0))
            except Exception:
                incomplete_legs.append(f"{solv}:bad_meta")
                continue
            done = sum(
                1
                for i in range(n_states)
                if (leg_dir / f"lambda_{i:02d}" / "prod_dhdl.xvg").exists()
                and (leg_dir / f"lambda_{i:02d}" / "prod.gro").exists()
            )
            if n_states == 0 or done < n_states:
                incomplete_legs.append(f"{solv}:{done}/{n_states}")
        if incomplete_legs:
            return {
                "mol_id": mol_id,
                "failed_step": "fe_run",
                "error": "incomplete FE leg(s): " + ", ".join(incomplete_legs),
                "timestamp": "",
            }

    return None


def refresh_failed_csv(cfg: FEConfig, audit_disk: bool = False) -> tuple[list[dict[str, str]], Path]:
    """Collect per-molecule failures into ``<work_dir>/failed.csv`` atomically."""
    out_csv = cfg.work_dir / "failed.csv"
    cfg.work_dir.mkdir(parents=True, exist_ok=True)
    with file_lock(cfg.work_dir / ".failed_csv.lock"):
        manifest = load_test_set(cfg.set_csv)
        rows: list[dict[str, str]] = []

        for m in manifest:
            mol_id = m["mol_id"]
            mol_dir = cfg.molecules_dir / mol_id
            fail_path = mol_dir / FAILED_JSON_NAME
            rec: dict[str, str] | None = None
            if fail_path.exists():
                try:
                    data = json.loads(fail_path.read_text(encoding="utf-8"))
                    rec = {
                        "mol_id": mol_id,
                        "failed_step": str(data.get("failed_step", "")),
                        "error": str(data.get("error", "")),
                        "timestamp": str(data.get("timestamp", "")),
                    }
                except Exception:
                    rec = {
                        "mol_id": mol_id,
                        "failed_step": "unknown",
                        "error": "unreadable failed.json",
                        "timestamp": "",
                    }
            elif audit_disk:
                rec = _infer_disk_failure(mol_id, mol_dir)

            if rec is not None:
                rows.append({
                    "mol_id": mol_id,
                    "subset": m.get("subset", ""),
                    "name": m.get("name", ""),
                    "failed_step": rec["failed_step"],
                    "error": rec["error"],
                    "timestamp": rec["timestamp"],
                })

        fieldnames = ["mol_id", "subset", "name", "failed_step", "error", "timestamp"]
        tmp = out_csv.with_name(f".{out_csv.name}.{os.getpid()}.tmp")
        with open(tmp, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        os.replace(tmp, out_csv)
    return rows, out_csv
