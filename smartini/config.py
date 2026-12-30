"""Runtime configuration for the ligand fitting pipeline.

Configuration is layered, lowest priority first:
1. Hard-coded dataclass defaults (:class:`SMConfig`).
2. Package defaults from ``<parent_folder>/config.yaml`` (next to the
   ``smartini`` folder) - override the location with ``SM_BASE_CONFIG``.
3. Optional per-molecule overrides from
   ``<systems_dir>/<MOLNAME>/config.yml`` (or ``config.yaml``) - override the
   location with ``SM_CONFIG_YML``.

Expected inputs by default:
- Required SDF: <systems_dir>/<MOLNAME>/<MOLNAME>.sdf

Set ``SM_MOLNAME`` to choose the molecule name, ``SM_WDIR`` to override the
molecule working directory directly, and ``SM_SMILES`` to supply a SMILES
string via the environment. Set ``md_base_dir`` (or ``SM_MD_BASE_DIR``) to
mirror heavy MD directories (``aa_md/``, ``cg_md/``) under an alternate base
path (e.g. ``/scratch/<user>/smartini``) while keeping lightweight inputs,
topologies, and caches inside ``systems_dir`` (or ``SM_WDIR``).
"""

from __future__ import annotations

import os
import yaml
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
_DISABLED_PATH_STRINGS = frozenset({"", "none", "null", "off", "false"})


def normalize_optional_path(value: Any) -> Optional[Path]:
    """Convert a YAML/env path value to an expanded ``Path``, or ``None`` if disabled."""
    if value is None:
        return None
    raw = str(value).strip()
    if raw.lower() in _DISABLED_PATH_STRINGS:
        return None
    return Path(raw).expanduser()


def resolve_md_dir(local_dir: str | Path, md_base_dir: Optional[str | Path]) -> Path:
    """Mirror ``local_dir`` under ``md_base_dir`` when configured.

    When ``md_base_dir`` is unset/disabled, returns ``Path(local_dir)`` unchanged.
    Paths inside ``REPO_ROOT`` keep their repo-relative layout under ``md_base_dir``
    (e.g. ``examples/ANP`` -> ``<md_base_dir>/examples/ANP``). Paths already inside
    ``md_base_dir`` are returned as-is to avoid double prefixing. External paths
    outside ``REPO_ROOT`` are mirrored under ``md_base_dir`` relative to ``$HOME``
    when possible, or with their leading root stripped otherwise.
    """
    local_path = Path(local_dir)
    base = normalize_optional_path(md_base_dir)
    if base is None:
        return local_path

    base_resolved = base.resolve()
    repo_resolved = REPO_ROOT.resolve()
    abs_local = (
        local_path.resolve()
        if local_path.is_absolute()
        else (repo_resolved / local_path).resolve()
    )

    if abs_local.is_relative_to(base_resolved):
        return abs_local
    if abs_local.is_relative_to(repo_resolved):
        return base / abs_local.relative_to(repo_resolved)

    home_resolved = Path.home().resolve()
    if abs_local.is_relative_to(home_resolved):
        return base / abs_local.relative_to(home_resolved)
    return base / Path(*abs_local.parts[1:])

@dataclass()
class SMConfig:
    # ============================================================================
    # Identity, coarse graining and partitioning settings
    # ============================================================================
    molname: str = "UNK"
    smiles: Optional[str] = None
    specify_beads: Optional[list[list[int]]] = None
    n_beads: Optional[int] = None 
    use_vsites: bool = False
    symmetrize_rings: Optional[list[int]] = None # list of which rings to symmetrize (from info.txt)
    keep_rings_together: bool = True
    max_combs_merged: int = 1000
    max_ring_len: int = 12  # Large rings are usually not aromatic and can be broken up
    max_mappings_to_keep: int = 500  # Keep top mappings to avoid combinatorial explosion
    max_bead_size: int = 5
    max_ring_bead_size: int = 3

    # ============================================================================
    # Working folders
    # ============================================================================
    systems_dir: Path = Path("examples")
    md_base_dir: Optional[Path] = None
    wdir: Path = systems_dir / molname
    mol_dir: Path = wdir
    md_wdir: Path = wdir
    aa_sysname: str = "aa_md"
    cg_sysname: str = "cg_md"
    cg_runname: str = "mdrun"
    gmx_callable: str = "gmx"
    aa_dir: Path = md_wdir / aa_sysname
    cg_dir: Path = md_wdir / cg_sysname

    # ============================================================================
    # AA MD settings (All-Atom Molecular Dynamics)
    # ============================================================================
    aa_selection: str = "resname UNK"
    aa_gamma: float = 1.0  # Friction coefficient (1/picosecond)
    aa_pressure_bar: float = 1.0  # Pressure in bar
    aa_timestep_fs: float = 2.0  # Timestep in femtoseconds
    aa_total_steps: int = int(1e7)  # Total MD steps (1e7 = 20 ns with 2 fs timestep)
    aa_trj_nout: int = 10000  # Trajectory output frequency (frames every N steps)
    aa_log_nout: int = 10000  # Log output frequency (every N steps)
    aa_chk_nout: int = 100000  # Checkpoint output frequency (every N steps)

    # ============================================================================
    # CG MD settings (Coarse-Grained Molecular Dynamics)
    # ============================================================================
    cg_dt: float = 0.010  # Timestep in picoseconds
    cg_total_time_ns: float = 1000.0  # Total simulation time in nanoseconds
    cg_traj_stop: int = 2000  # Trajectory sampling cutoff
    cg_selection: str = "all"

    # ============================================================================
    # Refinement settings (Fitting, filtering, and optimization)
    # ============================================================================
    # Fitting /filtering defaults 
    temperature: float = 300.0
    bond_k_lower: float = 2000.0
    bond_k_upper: float = 50000.0
    lincs_max_rho: float = 0.85  # Max LINCS coupling-matrix spectral radius; demote constraints to bonds above this
    angle_k_lower: float = 3.0
    angle_k_upper: float = 2000.0
    reb_k_lower: float = 25.0  # Minimum safe force constant (kJ/mol) for funct=10 restricted-bending angles
    reb_barrier_kj: float = 20.0  # Minimum ReB barrier (kJ/mol) at reb_wall_deg to prevent 1/sin^3 blow-up
    reb_wall_deg: float = 170.0  # Angular wall (deg) for ReB stability check
    dihedral_k_lower: float = 0.0
    dihedral_k_upper: float = 1000.0
    ill_defined_angle_cutoff: float = 160.0
    type9_max_n: int = 6
    use_type11_for_linear: bool = True  # Whether to use type 11 dihedrals for linear angles
    scale_by_sin3_for_type11: bool = False  # Keep False: dividing by sin^3 blows up k_phi on >150 deg angles at 10 fs
    scale_shared_dihedrals: bool = False  # Divide initial dihedral k and IBI alpha by number of torsions sharing central bond (j,k)
    nbins: int = 120
    min_prob: float = 1e-12
    fc_scale: float = 0.6  # Scaling factor for initial force constants to roughly account for coupling of the potentials
    # Optional logP lookup table (absolute path) used for bead-type assignment.
    # When None, the bundled smartini/logP_smi_extended.dat is used.
    logp_file: Optional[str] = None
    allow_web: bool = False
    # Optional trained GNN bead-type optimizer applied after initial assignment.
    # Accepts None/"none" (disabled), a model name in smartini/gnn_models/, or a checkpoint path.
    bead_gnn_model: Optional[str] = "delta_s4"
    bead_gnn_max_step: Optional[int] = None
    # Refinement guardrails
    alpha_max: float = 0.20
    alpha_min: float = 0.02
    # Adaptive cyclic bonded fitting
    fit_max_cycles: int = 10  # Max number of adaptive fitting cycles (n_max)
    fit_steps_per_cycle: int = 2  # CG MD + update fits per cycle
    fit_w1_tol: float = 0.05  # Early-stop threshold on max(av_bond, av_angle, av_dih) W1
    fit_lock_w1: float = 0.025  # Per-term W1 <= this locks the potential (gain = 0)
    fit_bad_w1: float = 0.20  # Per-term W1 >= this reaches fit_bad_boost_max
    fit_bad_boost_max: float = 2.5  # Max gain multiplier for bad potentials
    fit_min_improve: float = 0.002  # Minimum max_mean_w1 drop to count a cycle as improved
    fit_spike_tol: float = 0.05  # Abort cycle and revert if max_mean_w1 jumps above best + this
    fit_cg_nsteps: int = 200000  # Default CG MD steps per fit step
    fit_first_dt: float = 0.005  # Initial / crash-fallback CG MD timestep in ps


def _base_config_path() -> Path:
    """Return the package-level default config in the project's parent folder.

    This is ``<parent_folder>/config.yaml`` (the parent of the ``smartini``
    package). Override with the ``SM_BASE_CONFIG`` environment variable.
    """
    env_path = os.environ.get("SM_BASE_CONFIG")
    if env_path:
        return Path(env_path)
    return Path(__file__).resolve().parent.parent / "config.yaml"


def _default_config_path(base_cfg: SMConfig) -> Path:
    env_wdir = normalize_optional_path(os.environ.get("SM_WDIR"))
    if env_wdir is not None:
        return env_wdir / "config.yml"
    molname = os.environ.get("SM_MOLNAME", base_cfg.molname)
    return base_cfg.systems_dir / molname / "config.yml"


def _resolve_config_path(base_cfg: SMConfig) -> Path:
    env_path = os.environ.get("SM_CONFIG_YML")
    if env_path:
        return Path(env_path)

    default_yml = _default_config_path(base_cfg)
    if default_yml.exists():
        return default_yml

    default_yaml = default_yml.with_suffix(".yaml")
    return default_yaml


def _load_overrides(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as stream:
        data = yaml.safe_load(stream) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Config file must contain a top-level mapping: {path}")
    return data


def _apply_overrides(cfg: SMConfig, overrides: dict[str, Any]) -> SMConfig:
    path_fields = {"systems_dir", "md_base_dir", "wdir", "mol_dir", "md_wdir", "aa_dir", "cg_dir"}
    for key, value in overrides.items():
        if not hasattr(cfg, key):
            raise ValueError(f"Unknown config key in YAML: {key}")
        if key == "md_base_dir":
            value = normalize_optional_path(value)
        elif key in path_fields and value is not None:
            value = Path(value).expanduser()
        setattr(cfg, key, value)
    return cfg


def _refresh_paths(cfg: SMConfig, wdir_override: Optional[Path] = None) -> SMConfig:
    cfg.wdir = wdir_override if wdir_override is not None else (cfg.systems_dir / cfg.molname)
    cfg.mol_dir = cfg.wdir
    cfg.md_wdir = resolve_md_dir(cfg.wdir, cfg.md_base_dir)
    cfg.aa_dir = cfg.md_wdir / cfg.aa_sysname
    cfg.cg_dir = cfg.md_wdir / cfg.cg_sysname
    return cfg


def load_config() -> SMConfig:
    cfg = SMConfig()

    # 1. Package defaults from config.yaml in the parent folder (on top of the
    #    dataclass defaults).
    cfg = _apply_overrides(cfg, _load_overrides(_base_config_path()))

    # 2. Override molname from the environment variable if set (before resolving
    #    the molecule config path so the correct molecule directory is used).
    env_molname = os.environ.get("SM_MOLNAME")
    if env_molname:
        cfg.molname = env_molname

    # 3. Optional per-molecule overrides on top of the package defaults.
    cfg = _apply_overrides(cfg, _load_overrides(_resolve_config_path(cfg)))

    # 4. Re-apply SM_MOLNAME in case a config file changed molname (or the
    #    molecule YAML was missing) and SM_MOLNAME was provided.
    if env_molname:
        cfg.molname = env_molname

    # 5. Optional environment override for mirroring heavy MD directories.
    if "SM_MD_BASE_DIR" in os.environ:
        cfg.md_base_dir = normalize_optional_path(os.environ["SM_MD_BASE_DIR"])

    # 6. Optional environment overrides for selecting a trained GNN bead optimizer.
    if "SM_BEAD_GNN_MODEL" in os.environ:
        raw_gnn = os.environ["SM_BEAD_GNN_MODEL"].strip()
        cfg.bead_gnn_model = None if raw_gnn.lower() in ("", "none", "off", "false", "null") else raw_gnn
    if "SM_BEAD_GNN_MAX_STEP" in os.environ:
        raw_step = os.environ["SM_BEAD_GNN_MAX_STEP"].strip()
        cfg.bead_gnn_max_step = int(raw_step) if raw_step else None

    # 7. Optional environment override for molecule SMILES and working directory.
    if "SM_SMILES" in os.environ:
        raw_smi = os.environ["SM_SMILES"].strip()
        cfg.smiles = raw_smi or None

    # 8. Optional environment overrides for AA MD duration / output frequency.
    for env_key, attr in (
        ("SM_AA_TOTAL_STEPS", "aa_total_steps"),
        ("SM_AA_TRJ_NOUT", "aa_trj_nout"),
        ("SM_AA_LOG_NOUT", "aa_log_nout"),
    ):
        if env_key in os.environ:
            raw_val = os.environ[env_key].strip()
            if raw_val:
                setattr(cfg, attr, int(raw_val))

    # 9. Optional environment override for GROMACS executable.
    if "SM_GMX" in os.environ:
        raw_gmx = os.environ["SM_GMX"].strip()
        if raw_gmx:
            cfg.gmx_callable = raw_gmx

    env_wdir = normalize_optional_path(os.environ.get("SM_WDIR"))
    cfg = _refresh_paths(cfg, wdir_override=env_wdir)
    return cfg


CFG = load_config()
