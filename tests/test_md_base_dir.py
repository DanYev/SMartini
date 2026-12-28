"""Tests for configurable ``md_base_dir`` / ``SM_MD_BASE_DIR`` path mirroring."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from smartini.config import (
    load_config as load_sm_config,
    normalize_optional_path,
    resolve_md_dir,
)


def _clear_sm_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in (
        "SM_BASE_CONFIG",
        "SM_CONFIG_YML",
        "SM_MOLNAME",
        "SM_MD_BASE_DIR",
    ):
        monkeypatch.delenv(key, raising=False)


def test_normalize_optional_path() -> None:
    assert normalize_optional_path(None) is None
    assert normalize_optional_path("") is None
    assert normalize_optional_path("   ") is None
    assert normalize_optional_path("none") is None
    assert normalize_optional_path("NULL") is None
    assert normalize_optional_path("off") is None
    assert normalize_optional_path("false") is None
    assert normalize_optional_path("/tmp/foo") == Path("/tmp/foo")


def test_resolve_md_dir_cases(tmp_path: Path) -> None:
    base = tmp_path / "scratch_smartini"

    # Disabled passthrough
    assert resolve_md_dir(Path("examples/ANP"), None) == Path("examples/ANP")
    assert resolve_md_dir(Path("examples/ANP"), "") == Path("examples/ANP")
    assert resolve_md_dir(Path("examples/ANP"), "none") == Path("examples/ANP")

    # Relative repo path
    assert resolve_md_dir(Path("examples/ANP"), base) == base / "examples" / "ANP"

    # Absolute repo path
    abs_mol = REPO_ROOT / "metrics" / "test_set" / "molecules" / "SDF001"
    assert (
        resolve_md_dir(abs_mol, base)
        == base / "metrics" / "test_set" / "molecules" / "SDF001"
    )

    # Already inside base -> no double prefixing
    already = base / "examples" / "ANP"
    assert resolve_md_dir(already, base) == already.resolve()

    # External path outside REPO_ROOT -> collision-free mirror under base
    ext = Path("/nonexistent_ext_root/proj/molA")
    resolved_ext = resolve_md_dir(ext, base)
    assert resolved_ext.is_relative_to(base.resolve())
    assert resolved_ext.parts[-2:] == ("proj", "molA")


def test_smartini_config_md_base_dir_and_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_sm_env(monkeypatch)

    # Package default config has md_base_dir: null
    default_cfg = load_sm_config()
    assert default_cfg.md_base_dir is None
    assert default_cfg.aa_dir == default_cfg.wdir / default_cfg.aa_sysname
    assert default_cfg.cg_dir == default_cfg.wdir / default_cfg.cg_sysname

    # YAML md_base_dir redirects aa_dir/cg_dir while keeping wdir/mol_dir unchanged
    scratch_base = tmp_path / "scratch_base"
    base_yaml = tmp_path / "base.yaml"
    base_yaml.write_text(
        f"systems_dir: examples\nmd_base_dir: {scratch_base.as_posix()}\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("SM_BASE_CONFIG", str(base_yaml))
    monkeypatch.setenv("SM_MOLNAME", "ANP")

    cfg = load_sm_config()
    assert cfg.wdir == Path("examples/ANP")
    assert cfg.mol_dir == Path("examples/ANP")
    assert cfg.md_wdir == scratch_base / "examples" / "ANP"
    assert cfg.aa_dir == scratch_base / "examples" / "ANP" / "aa_md"
    assert cfg.cg_dir == scratch_base / "examples" / "ANP" / "cg_md"

    # Per-molecule config.yml overrides md_base_dir
    mol_base = tmp_path / "mol_scratch"
    mol_yaml = tmp_path / "mol_config.yml"
    mol_yaml.write_text(f"md_base_dir: {mol_base.as_posix()}\n", encoding="utf-8")
    monkeypatch.setenv("SM_CONFIG_YML", str(mol_yaml))
    cfg_mol = load_sm_config()
    assert cfg_mol.md_wdir == mol_base / "examples" / "ANP"
    assert cfg_mol.aa_dir == mol_base / "examples" / "ANP" / "aa_md"

    # SM_MD_BASE_DIR overrides both base and per-molecule YAML
    env_base = tmp_path / "env_scratch"
    monkeypatch.setenv("SM_MD_BASE_DIR", str(env_base))
    cfg_env = load_sm_config()
    assert cfg_env.md_wdir == env_base / "examples" / "ANP"
    assert cfg_env.cg_dir == env_base / "examples" / "ANP" / "cg_md"

    # Disabling via SM_MD_BASE_DIR=none or ""
    for disabled in ("none", ""):
        monkeypatch.setenv("SM_MD_BASE_DIR", disabled)
        cfg_off = load_sm_config()
        assert cfg_off.md_base_dir is None
        assert cfg_off.aa_dir == cfg_off.wdir / "aa_md"
        assert cfg_off.cg_dir == cfg_off.wdir / "cg_md"


def test_metrics_fe_config_defaults_and_overrides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("reforge")
    from metrics.fe_config import load_config as load_fe_config, snapshot_config

    _clear_sm_env(monkeypatch)

    default_fe = load_fe_config()
    assert default_fe.md_base_dir is None or isinstance(default_fe.md_base_dir, Path)

    # Override to tmp_path so tests never touch /scratch
    scratch_base = tmp_path / "fe_scratch"
    monkeypatch.setenv("SM_MD_BASE_DIR", str(scratch_base))
    cfg = load_fe_config()
    assert cfg.md_base_dir == scratch_base
    assert cfg.molecules_dir == (REPO_ROOT / "metrics" / "test_set" / "molecules").resolve()
    assert cfg.csv_dir == (REPO_ROOT / "metrics" / "test_set" / "csv").resolve()
    assert cfg.water_box_path == (REPO_ROOT / "metrics" / "solvents" / "water_box.gro").resolve()
    assert cfg.octanol_box_path == (REPO_ROOT / "metrics" / "solvents" / "wet_octanol_box.gro").resolve()

    assert cfg.md_molecules_dir == scratch_base / "metrics" / "test_set" / "molecules"
    assert cfg.aa_dir("SMI001") == scratch_base / "metrics" / "test_set" / "molecules" / "SMI001" / "aa_md"
    assert cfg.cg_dir("SMI001") == scratch_base / "metrics" / "test_set" / "molecules" / "SMI001" / "cg_md"
    assert cfg.fe_dir("SMI001") == scratch_base / "metrics" / "test_set" / "molecules" / "SMI001" / "fe"
    assert cfg.fe_leg_dir("SMI001", "water") == scratch_base / "metrics" / "test_set" / "molecules" / "SMI001" / "fe" / "water"
    assert cfg.solvents_build_root == scratch_base / "metrics" / "solvents"

    # snapshot_config round-trips md_base_dir (set and None)
    cfg.work_dir = tmp_path / "work"
    snap = snapshot_config(cfg)
    monkeypatch.delenv("SM_MD_BASE_DIR", raising=False)
    reloaded = load_fe_config(snap)
    assert reloaded.md_base_dir == scratch_base

    cfg.md_base_dir = None
    snap_none = snapshot_config(cfg, filename="submitted_none.yaml")
    reloaded_none = load_fe_config(snap_none)
    assert reloaded_none.md_base_dir is None
    assert reloaded_none.aa_dir("SMI001") == cfg.molecules_dir / "SMI001" / "aa_md"


def test_pipeline_base_config_consistency(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("reforge")
    from metrics.fe_config import FEConfig
    from metrics.submit_aamd_batches import _write_pipeline_base_config
    from metrics.submit_fit_batches import _ensure_pipeline_base_config

    _clear_sm_env(monkeypatch)
    scratch_base = tmp_path / "scratch"
    work_dir = tmp_path / "work"
    cfg = FEConfig(
        set_csv=tmp_path / "test.csv",
        work_dir=work_dir,
        solvents_dir=tmp_path / "solvents",
        md_base_dir=scratch_base,
    )

    aamd_yaml = _write_pipeline_base_config(cfg, aa_ns=2.0, aa_timestep_fs=2.0, aa_trj_nout=1000)
    monkeypatch.setenv("SM_BASE_CONFIG", str(aamd_yaml))
    monkeypatch.setenv("SM_MOLNAME", "MOL01")
    sm_aamd = load_sm_config()
    assert sm_aamd.aa_dir == cfg.aa_dir("MOL01")
    assert sm_aamd.cg_dir == cfg.cg_dir("MOL01")
    assert sm_aamd.wdir == cfg.molecules_dir / "MOL01"

    fit_yaml = _ensure_pipeline_base_config(cfg)
    monkeypatch.setenv("SM_BASE_CONFIG", str(fit_yaml))
    sm_fit = load_sm_config()
    assert sm_fit.aa_dir == cfg.aa_dir("MOL01")
    assert sm_fit.cg_dir == cfg.cg_dir("MOL01")
    assert sm_fit.wdir == cfg.molecules_dir / "MOL01"


def test_metrics_helpers_use_mirrored_md_dir(tmp_path: Path) -> None:
    pytest.importorskip("reforge")
    from metrics.cleanup import _collect_targets
    from metrics.fe_config import FEConfig, _infer_disk_failure
    from metrics.submit_aamd_batches import _is_aamd_completed
    from metrics.submit_fe_batches import _is_mol_completed
    from metrics.submit_fit_batches import _has_aamd
    from metrics.submit_metrics_batches import _has_wass_inputs
    from metrics.calc_sasa import has_sasa_trajectories

    scratch_base = tmp_path / "scratch"
    work_dir = tmp_path / "work"
    mol_id = "M001"
    cfg = FEConfig(
        set_csv=tmp_path / "set.csv",
        work_dir=work_dir,
        solvents_dir=tmp_path / "solvents",
        md_base_dir=scratch_base,
    )

    mol_dir = cfg.molecules_dir / mol_id
    md_dir = cfg.mol_md_dir(mol_id)
    assert mol_dir != md_dir

    # Initially missing everything
    assert not _is_aamd_completed(mol_id, cfg)
    assert not _has_aamd(mol_id, cfg)
    assert not _is_mol_completed(mol_id, ["water"], cfg)
    assert not has_sasa_trajectories(mol_dir, mol_id, md_dir=md_dir)
    assert not _has_wass_inputs(mol_dir, mol_id, md_dir=md_dir)

    # Create lightweight files in mol_dir
    mol_dir.mkdir(parents=True)
    (mol_dir / f"{mol_id}.itp").write_text("", encoding="utf-8")
    (mol_dir / "fit_done.json").write_text("{}", encoding="utf-8")
    (mol_dir / "internal_coords.pkl").write_bytes(b"")
    (mol_dir / "fe_result.json").write_text("{}", encoding="utf-8")

    # Still fails AA check because aa_md lives under md_dir
    fail_aamd = _infer_disk_failure(mol_id, mol_dir, md_dir=md_dir)
    assert fail_aamd is not None and fail_aamd["failed_step"] == "aamd"

    # Populate mirrored AA & CG directories under md_dir
    aa_dir = cfg.aa_dir(mol_id)
    aa_dir.mkdir(parents=True)
    (aa_dir / "topology.pdb").write_text("", encoding="utf-8")
    (aa_dir / "samples.xtc").write_bytes(b"")

    cg_run = cfg.cg_dir(mol_id) / "mdrun"
    cg_run.mkdir(parents=True)
    (cg_run / "topology.pdb").write_text("", encoding="utf-8")
    (cg_run / "samples.xtc").write_bytes(b"")

    assert _is_aamd_completed(mol_id, cfg)
    assert _has_aamd(mol_id, cfg)
    assert has_sasa_trajectories(mol_dir, mol_id, md_dir=md_dir)
    assert _has_wass_inputs(mol_dir, mol_id, md_dir=md_dir)
    assert _infer_disk_failure(mol_id, mol_dir, md_dir=md_dir) is None

    # Populate mirrored incomplete FE leg -> detected by _infer_disk_failure
    water_leg = cfg.fe_leg_dir(mol_id, "water")
    (water_leg / "lambda_00").mkdir(parents=True)
    (water_leg / "fe_leg_meta.json").write_text(json.dumps({"n_states": 1}), encoding="utf-8")
    assert not _is_mol_completed(mol_id, ["water"], cfg)
    fail_fe = _infer_disk_failure(mol_id, mol_dir, md_dir=md_dir)
    assert fail_fe is not None and fail_fe["failed_step"] == "fe_run"

    # Complete FE leg -> detected by _is_mol_completed and _infer_disk_failure returns None
    (water_leg / "lambda_00" / "prod_dhdl.xvg").write_text("", encoding="utf-8")
    (water_leg / "lambda_00" / "prod.gro").write_text("", encoding="utf-8")
    assert _is_mol_completed(mol_id, ["water"], cfg)
    assert _infer_disk_failure(mol_id, mol_dir, md_dir=md_dir) is None

    # cleanup._collect_targets finds mirrored fe/ dir AND lightweight fe_result.json
    paths, _ = _collect_targets(cfg, targets={"fe"})
    assert cfg.fe_dir(mol_id) in paths
    assert (mol_dir / "fe_result.json") in paths
