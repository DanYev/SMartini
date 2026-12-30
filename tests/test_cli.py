"""Tests for ``python -m smartini`` CLI and ``SM_WDIR``/``SM_SMILES`` config overrides."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from smartini import cli
from smartini.config import load_config as load_sm_config
from smartini.topology import Topology, has_bonded_terms, itp_has_bonded_terms
from smartini.utils import find_gmx, format_gmx_not_found_message


_ONE_BEAD_ITP = """\
[ moleculetype ]
; name  nrexcl
ETH     2

[ atoms ]
; id type resnr residue atom cgnr charge mass
  1  P1   1     ETH     B1   1    0.0    72.0
"""

_TWO_BEAD_ITP = """\
[ moleculetype ]
; name  nrexcl
BUT     2

[ atoms ]
; id type resnr residue atom cgnr charge mass
  1  C1   1     BUT     B1   1    0.0    72.0
  2  C1   1     BUT     B2   2    0.0    72.0

[ bonds ]
; i j funct length force.c.
  1 2 1     0.35   5000.0
"""


def _clear_sm_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in (
        "SM_BASE_CONFIG",
        "SM_CONFIG_YML",
        "SM_MOLNAME",
        "SM_WDIR",
        "SM_SMILES",
        "SM_MD_BASE_DIR",
        "SM_BEAD_GNN_MODEL",
        "SM_BEAD_GNN_MAX_STEP",
        "SM_AA_TOTAL_STEPS",
        "SM_AA_TRJ_NOUT",
        "SM_AA_LOG_NOUT",
        "SM_GMX",
        "GMXBIN",
        "GMXPREFIX",
        "GROMACS_HOME",
    ):
        monkeypatch.delenv(key, raising=False)


def test_config_sm_wdir_and_sm_smiles(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_sm_env(monkeypatch)

    mol_dir = tmp_path / "custom_runs" / "ETH"
    mol_dir.mkdir(parents=True)
    (mol_dir / "config.yml").write_text("n_beads: 2\n", encoding="utf-8")

    md_base = tmp_path / "scratch_md"
    monkeypatch.setenv("SM_MOLNAME", "ETH")
    monkeypatch.setenv("SM_WDIR", str(mol_dir))
    monkeypatch.setenv("SM_SMILES", "CCO")
    monkeypatch.setenv("SM_MD_BASE_DIR", str(md_base))

    cfg = load_sm_config()
    assert cfg.molname == "ETH"
    assert cfg.wdir == mol_dir
    assert cfg.mol_dir == mol_dir
    assert cfg.smiles == "CCO"
    assert cfg.n_beads == 2
    assert cfg.aa_dir == cfg.md_wdir / cfg.aa_sysname
    assert cfg.cg_dir == cfg.md_wdir / cfg.cg_sysname
    assert cfg.md_wdir.is_relative_to(md_base.resolve())


def test_parser_defaults_and_options() -> None:
    parser = cli.build_parser()

    args = parser.parse_args(["--smi", "CCO"])
    assert args.smiles == "CCO"
    assert args.sdf is None
    assert args.name == "UNK"
    assert args.out_dir is None
    assert args.no_plot is False
    assert args.dry_run is False

    args2 = parser.parse_args(
        ["--smiles", "c1ccccc1", "-n", "BNZ", "-o", "out/BNZ", "--no-plot", "--nsteps", "500"]
    )
    assert args2.smiles == "c1ccccc1"
    assert args2.name == "BNZ"
    assert args2.out_dir == "out/BNZ"
    assert args2.no_plot is True
    assert args2.nsteps == 500

    args3 = parser.parse_args(["--sdf", "ligand.sdf", "--name", "LIG", "--out-dir", "runs/LIG"])
    assert args3.sdf == "ligand.sdf"
    assert args3.smiles is None
    assert args3.name == "LIG"
    assert args3.out_dir == "runs/LIG"


def test_parser_mutually_exclusive_and_required() -> None:
    parser = cli.build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args([])
    with pytest.raises(SystemExit):
        parser.parse_args(["--smi", "CCO", "--sdf", "a.sdf"])


@pytest.mark.parametrize("bad_name", ["", "   ", "a/b", "a\\b"])
def test_validate_molname_rejects_invalid(bad_name: str, tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        cli.prepare_inputs(bad_name, tmp_path, smiles="CCO", sdf=None)


def test_prepare_inputs_smiles_creates_sdf_and_preserves_existing_config(tmp_path: Path) -> None:
    out_dir = tmp_path / "mol_eth"
    dst = cli.prepare_inputs("ETH", out_dir, smiles="CCO", sdf=None)
    assert dst == out_dir / "ETH.sdf"
    assert dst.is_file()
    assert dst.stat().st_size > 0

    cfg_path = out_dir / "config.yml"
    assert cfg_path.is_file()
    data = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    assert data == {"molname": "ETH", "smiles": "CCO"}

    # Existing config.yml must not be overwritten.
    cfg_path.write_text("molname: ETH\nsmiles: CCO\nn_beads: 1\n", encoding="utf-8")
    cli.prepare_inputs("ETH", out_dir, smiles="CCCO", sdf=None)
    data_after = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    assert data_after["n_beads"] == 1
    assert data_after["smiles"] == "CCO"


def test_prepare_inputs_sdf_copy_same_file_and_missing(tmp_path: Path) -> None:
    src = tmp_path / "input.sdf"
    src.write_text("DUMMY SDF\n", encoding="utf-8")

    out_dir = tmp_path / "mol_lig"
    dst = cli.prepare_inputs("LIG", out_dir, smiles=None, sdf=str(src))
    assert dst == out_dir / "LIG.sdf"
    assert dst.read_text(encoding="utf-8") == "DUMMY SDF\n"

    # Passing the destination file itself should be a safe no-op.
    dst_same = cli.prepare_inputs("LIG", out_dir, smiles=None, sdf=str(dst))
    assert dst_same == dst
    assert dst_same.read_text(encoding="utf-8") == "DUMMY SDF\n"

    with pytest.raises(FileNotFoundError):
        cli.prepare_inputs("LIG", out_dir, smiles=None, sdf=str(tmp_path / "missing.sdf"))


def test_dry_run_does_not_create_files_or_run_subprocesses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    with (
        patch("smartini.cli.find_gmx", return_value="/usr/bin/gmx"),
        patch("smartini.cli.subprocess.run") as mock_run,
    ):
        rc = cli.main(["--smi", "CCO", "--dry-run"])
    assert rc == 0
    mock_run.assert_not_called()
    assert not (tmp_path / "molecules").exists()

    out = capsys.readouterr().out
    assert "UNK" in out
    assert str((tmp_path / "molecules" / "UNK").resolve()) in out
    for script in (
        "1_aa_md.py",
        "2_preprocess_ligand.py",
        "3_gen_cg_topo.py",
        "4_boltz_inv.py",
        "7_fit_bonded.py",
    ):
        assert script in out


def test_main_runs_pipeline_with_expected_commands_and_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out_dir = tmp_path / "runs" / "LIG"
    cfg_file = tmp_path / "override.yml"
    cfg_file.write_text("n_beads: 2\n", encoding="utf-8")
    md_base = tmp_path / "md_scratch"
    sdf_src = tmp_path / "lig.sdf"
    sdf_src.write_text("DUMMY SDF\n", encoding="utf-8")

    monkeypatch.setenv("SM_SMILES", "SHOULD_BE_REMOVED_FOR_SDF")
    calls: list[tuple[list[str], dict[str, str]]] = []

    def fake_run(cmd: list[str], env: dict[str, str], check: bool = False):
        calls.append((cmd, env))
        return SimpleNamespace(returncode=0)

    with (
        patch("smartini.cli.find_gmx", return_value="/usr/bin/gmx"),
        patch("smartini.cli.subprocess.run", side_effect=fake_run),
    ):
        rc = cli.main(
            [
                "--sdf",
                str(sdf_src),
                "-n",
                "LIG",
                "-o",
                str(out_dir),
                "-c",
                str(cfg_file),
                "--md-base-dir",
                str(md_base),
                "--gnn",
                "none",
                "--nsteps",
                "1234",
                "--no-plot",
            ]
        )

    assert rc == 0
    assert len(calls) == 5
    scripts = [Path(c[0][1]).name for c in calls]
    assert scripts == [
        "2_preprocess_ligand.py",
        "3_gen_cg_topo.py",
        "1_aa_md.py",
        "4_boltz_inv.py",
        "7_fit_bonded.py",
    ]
    assert "plot" not in calls[3][0]
    assert "plot" not in calls[4][0]
    assert calls[4][0][-2:] == ["nsteps", "1234"]

    env = calls[0][1]
    assert env["SM_MOLNAME"] == "LIG"
    assert env["SM_WDIR"] == str(out_dir.resolve())
    assert "SM_SMILES" not in env
    assert env["SM_CONFIG_YML"] == str(cfg_file.resolve())
    assert env["SM_MD_BASE_DIR"] == str(md_base)
    assert env["SM_BEAD_GNN_MODEL"] == "none"


def test_main_propagates_step_failure(tmp_path: Path) -> None:
    src = tmp_path / "lig.sdf"
    src.write_text("DUMMY SDF\n", encoding="utf-8")
    out_dir = tmp_path / "out"
    seen = 0

    def fake_run(cmd: list[str], env: dict[str, str], check: bool = False):
        nonlocal seen
        seen += 1
        return SimpleNamespace(returncode=7 if seen == 2 else 0)

    with patch("smartini.cli.subprocess.run", side_effect=fake_run):
        rc = cli.main(["--sdf", str(src), "-n", "LIG", "-o", str(out_dir)])

    assert rc == 7
    assert seen == 2


def test_module_help_exits_zero() -> None:
    res = subprocess.run(
        [sys.executable, "-m", "smartini", "--help"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0
    assert "--smi" in res.stdout
    assert "--sdf" in res.stdout
    assert "--name" in res.stdout
    assert "--out-dir" in res.stdout


def test_has_bonded_terms_and_itp_helper(tmp_path: Path) -> None:
    assert has_bonded_terms(Topology()) is False
    assert has_bonded_terms(Topology(bonds=[[1, 2, 1, 0.35, 5000.0]])) is True
    assert has_bonded_terms(Topology(constraints=[[1, 2, 1, 0.35]])) is True
    assert has_bonded_terms(Topology(angles=[[1, 2, 3, 2, 120.0, 25.0]])) is True
    assert has_bonded_terms(Topology(dihedrals=[[1, 2, 3, 4, 1, 180.0, 10.0, 2]])) is True

    one_bead = tmp_path / "ETH_initial.itp"
    one_bead.write_text(_ONE_BEAD_ITP, encoding="utf-8")
    assert itp_has_bonded_terms(one_bead) is False

    two_bead = tmp_path / "BUT_initial.itp"
    two_bead.write_text(_TWO_BEAD_ITP, encoding="utf-8")
    assert itp_has_bonded_terms(two_bead) is True


def test_main_skips_aa_and_fit_when_no_bonded_terms(tmp_path: Path) -> None:
    sdf_src = tmp_path / "eth.sdf"
    sdf_src.write_text("DUMMY SDF\n", encoding="utf-8")
    out_dir = tmp_path / "runs" / "ETH"
    calls: list[str] = []

    def fake_run(cmd: list[str], env: dict[str, str], check: bool = False):
        name = Path(cmd[1]).name
        calls.append(name)
        if name == "3_gen_cg_topo.py":
            (out_dir / "ETH_initial.itp").write_text(_ONE_BEAD_ITP, encoding="utf-8")
        return SimpleNamespace(returncode=0)

    with patch("smartini.cli.subprocess.run", side_effect=fake_run):
        rc = cli.main(["--sdf", str(sdf_src), "-n", "ETH", "-o", str(out_dir)])

    assert rc == 0
    assert calls == ["2_preprocess_ligand.py", "3_gen_cg_topo.py"]
    final_itp = out_dir / "ETH.itp"
    assert final_itp.is_file()
    assert final_itp.read_text(encoding="utf-8") == _ONE_BEAD_ITP


def test_main_runs_all_steps_when_bonded_terms_exist(tmp_path: Path) -> None:
    sdf_src = tmp_path / "but.sdf"
    sdf_src.write_text("DUMMY SDF\n", encoding="utf-8")
    out_dir = tmp_path / "runs" / "BUT"
    calls: list[str] = []

    def fake_run(cmd: list[str], env: dict[str, str], check: bool = False):
        name = Path(cmd[1]).name
        calls.append(name)
        if name == "3_gen_cg_topo.py":
            (out_dir / "BUT_initial.itp").write_text(_TWO_BEAD_ITP, encoding="utf-8")
        return SimpleNamespace(returncode=0)

    with (
        patch("smartini.cli.find_gmx", return_value="/usr/bin/gmx"),
        patch("smartini.cli.subprocess.run", side_effect=fake_run),
    ):
        rc = cli.main(["--sdf", str(sdf_src), "-n", "BUT", "-o", str(out_dir)])

    assert rc == 0
    assert calls == [
        "2_preprocess_ligand.py",
        "3_gen_cg_topo.py",
        "1_aa_md.py",
        "4_boltz_inv.py",
        "7_fit_bonded.py",
    ]


def test_step7_converges_without_internal_coords_pkl_when_no_bonded_terms(tmp_path: Path) -> None:
    import importlib.util

    step7_path = REPO_ROOT / "pipeline" / "7_fit_bonded.py"
    spec = importlib.util.spec_from_file_location("test_step7_no_bonded", step7_path)
    assert spec is not None and spec.loader is not None
    mod7 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod7)

    itp_path = tmp_path / "ETH.itp"
    itp_path.write_text(_ONE_BEAD_ITP, encoding="utf-8")
    assert not (tmp_path / "internal_coords.pkl").exists()

    summary = mod7.run_smart_fitting(
        wdir=tmp_path,
        mol_dir=tmp_path,
        cg_dir=tmp_path / "cg_md",
        molname="ETH",
        cg_runname="mdrun",
    )
    assert summary["converged"] is True
    assert summary["cycles_run"] == 0
    assert (tmp_path / "fit_history.json").is_file()


def test_step7_skips_cg_md_when_constraints_only(tmp_path: Path) -> None:
    import importlib.util

    step7_path = REPO_ROOT / "pipeline" / "7_fit_bonded.py"
    spec = importlib.util.spec_from_file_location("test_step7_constraints_only", step7_path)
    assert spec is not None and spec.loader is not None
    mod7 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod7)

    constraint_only_itp = """\
[ moleculetype ]
; name  nrexcl
BUT     2

[ atoms ]
; id type resnr residue atom cgnr charge mass
  1  C1   1     BUT     B1   1    0.0    72.0
  2  C1   1     BUT     B2   2    0.0    72.0

[ constraints ]
; i j funct length
  1 2 1     0.30
"""
    itp_path = tmp_path / "BUT.itp"
    itp_path.write_text(constraint_only_itp, encoding="utf-8")

    def fail_md(steps: int, dt: float | None, reuse_setup: bool) -> None:
        raise AssertionError("CG MD should not run for constraint-only topology")

    summary = mod7.run_smart_fitting(
        wdir=tmp_path,
        mol_dir=tmp_path,
        cg_dir=tmp_path / "cg_md",
        molname="BUT",
        cg_runname="mdrun",
        run_md_fn=fail_md,
    )
    assert summary["converged"] is True
    assert summary["cycles_run"] == 0
    assert summary["best_max_w1"] == 0.0
    assert (tmp_path / "fit_history.json").is_file()


def test_config_aa_md_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_sm_env(monkeypatch)
    monkeypatch.setenv("SM_AA_TOTAL_STEPS", "50000")
    monkeypatch.setenv("SM_AA_TRJ_NOUT", "500")
    monkeypatch.setenv("SM_AA_LOG_NOUT", "5000")

    cfg = load_sm_config()
    assert cfg.aa_total_steps == 50000
    assert cfg.aa_trj_nout == 500
    assert cfg.aa_log_nout == 5000


def test_test_mode_sets_aa_env_and_cg_nsteps(tmp_path: Path) -> None:
    sdf_src = tmp_path / "but.sdf"
    sdf_src.write_text("DUMMY SDF\n", encoding="utf-8")
    out_dir = tmp_path / "runs" / "BUT"
    calls: list[tuple[list[str], dict[str, str]]] = []

    def fake_run(cmd: list[str], env: dict[str, str], check: bool = False):
        calls.append((cmd, env))
        if Path(cmd[1]).name == "3_gen_cg_topo.py":
            (out_dir / "BUT_initial.itp").write_text(_TWO_BEAD_ITP, encoding="utf-8")
        return SimpleNamespace(returncode=0)

    with (
        patch("smartini.cli.find_gmx", return_value="/usr/bin/gmx"),
        patch("smartini.cli.subprocess.run", side_effect=fake_run),
    ):
        rc = cli.main(["--sdf", str(sdf_src), "-n", "BUT", "-o", str(out_dir), "--test"])

    assert rc == 0
    assert len(calls) == 5
    env = calls[0][1]
    assert env["SM_AA_TOTAL_STEPS"] == "50000"
    assert env["SM_AA_TRJ_NOUT"] == "500"
    assert env["SM_AA_LOG_NOUT"] == "5000"
    assert "nsteps" in calls[4][0]
    assert calls[4][0][calls[4][0].index("nsteps") + 1] == "100000"
    assert "w1_tol" in calls[4][0]
    assert calls[4][0][calls[4][0].index("w1_tol") + 1] == "0.1"


def test_test_mode_respects_explicit_nsteps(tmp_path: Path) -> None:
    sdf_src = tmp_path / "but.sdf"
    sdf_src.write_text("DUMMY SDF\n", encoding="utf-8")
    out_dir = tmp_path / "runs" / "BUT"
    calls: list[tuple[list[str], dict[str, str]]] = []

    def fake_run(cmd: list[str], env: dict[str, str], check: bool = False):
        calls.append((cmd, env))
        if Path(cmd[1]).name == "3_gen_cg_topo.py":
            (out_dir / "BUT_initial.itp").write_text(_TWO_BEAD_ITP, encoding="utf-8")
        return SimpleNamespace(returncode=0)

    with (
        patch("smartini.cli.find_gmx", return_value="/usr/bin/gmx"),
        patch("smartini.cli.subprocess.run", side_effect=fake_run),
    ):
        rc = cli.main(
            ["--sdf", str(sdf_src), "-n", "BUT", "-o", str(out_dir), "--test", "--nsteps", "25000"]
        )

    assert rc == 0
    assert calls[4][0][calls[4][0].index("nsteps") + 1] == "25000"


def test_test_mode_dry_run_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    with (
        patch("smartini.cli.find_gmx", return_value="/usr/bin/gmx"),
        patch("smartini.cli.subprocess.run") as mock_run,
    ):
        rc = cli.main(["--smi", "CCO", "--test", "--dry-run"])
    assert rc == 0
    mock_run.assert_not_called()
    out = capsys.readouterr().out
    assert "test (100 ps AA MD, 1 ns CG MD, W1 tol 0.1)" in out
    assert "nsteps 100000" in out
    assert "w1_tol 0.1" in out


def test_config_sm_gmx_override(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_sm_env(monkeypatch)
    monkeypatch.setenv("SM_GMX", "/opt/gmx/bin/gmx_mpi")
    cfg = load_sm_config()
    assert cfg.gmx_callable == "/opt/gmx/bin/gmx_mpi"


def test_find_gmx_discovery(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_sm_env(monkeypatch)
    monkeypatch.setenv("PATH", "")

    def _make_exe(path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("#!/bin/sh\n", encoding="utf-8")
        path.chmod(0o755)
        return path

    # Nothing found when search dirs are empty
    assert find_gmx("gmx", search_dirs=[]) is None

    # Found in explicit search_dirs (gmx_mpi fallback)
    dir_mpi = tmp_path / "mpi_bin"
    exe_mpi = _make_exe(dir_mpi / "gmx_mpi")
    assert find_gmx("gmx", search_dirs=[dir_mpi]) == str(exe_mpi.resolve())

    # Explicit path wins
    custom = _make_exe(tmp_path / "custom" / "my_gmx")
    assert find_gmx(str(custom), search_dirs=[dir_mpi]) == str(custom.resolve())

    # GMXBIN env var discovery (takes precedence over system install dirs)
    gmxbin = tmp_path / "env_gmx_bin"
    exe_env = _make_exe(gmxbin / "gmx")
    monkeypatch.setenv("GMXBIN", str(gmxbin))
    assert find_gmx("gmx") == str(exe_env.resolve())

    msg = format_gmx_not_found_message("gmx")
    assert "module load gromacs" in msg
    assert "GMXRC" in msg
    assert "--gmx" in msg


def test_find_gmx_skips_unusable_binary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_sm_env(monkeypatch)
    monkeypatch.setenv("PATH", "")

    dir_bad = tmp_path / "bad_bin"
    dir_bad.mkdir(parents=True, exist_ok=True)
    exe_bad = dir_bad / "gmx"
    exe_bad.write_text("#!/bin/sh\nexit 132\n", encoding="utf-8")
    exe_bad.chmod(0o755)

    dir_good = tmp_path / "good_bin"
    dir_good.mkdir(parents=True, exist_ok=True)
    exe_good = dir_good / "gmx_mpi"
    exe_good.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    exe_good.chmod(0o755)

    assert find_gmx("gmx", search_dirs=[dir_bad, dir_good]) == str(exe_good.resolve())
    assert find_gmx("gmx", search_dirs=[dir_bad]) is None


def test_main_fails_fast_when_gmx_missing_for_bonded_molecule(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    sdf_src = tmp_path / "but.sdf"
    sdf_src.write_text("DUMMY SDF\n", encoding="utf-8")
    out_dir = tmp_path / "runs" / "BUT"
    calls: list[str] = []

    def fake_run(cmd: list[str], env: dict[str, str], check: bool = False):
        name = Path(cmd[1]).name
        calls.append(name)
        if name == "3_gen_cg_topo.py":
            (out_dir / "BUT_initial.itp").write_text(_TWO_BEAD_ITP, encoding="utf-8")
        return SimpleNamespace(returncode=0)

    with (
        patch("smartini.cli.find_gmx", return_value=None),
        patch("smartini.cli.subprocess.run", side_effect=fake_run),
    ):
        rc = cli.main(["--sdf", str(sdf_src), "-n", "BUT", "-o", str(out_dir)])

    assert rc == 1
    assert calls == ["2_preprocess_ligand.py", "3_gen_cg_topo.py"]
    assert "module load gromacs" in caplog.text


def test_main_succeeds_without_gmx_when_no_bonded_terms(tmp_path: Path) -> None:
    sdf_src = tmp_path / "eth.sdf"
    sdf_src.write_text("DUMMY SDF\n", encoding="utf-8")
    out_dir = tmp_path / "runs" / "ETH"
    calls: list[str] = []

    def fake_run(cmd: list[str], env: dict[str, str], check: bool = False):
        name = Path(cmd[1]).name
        calls.append(name)
        if name == "3_gen_cg_topo.py":
            (out_dir / "ETH_initial.itp").write_text(_ONE_BEAD_ITP, encoding="utf-8")
        return SimpleNamespace(returncode=0)

    with (
        patch("smartini.cli.find_gmx", return_value=None),
        patch("smartini.cli.subprocess.run", side_effect=fake_run),
    ):
        rc = cli.main(["--sdf", str(sdf_src), "-n", "ETH", "-o", str(out_dir)])

    assert rc == 0
    assert calls == ["2_preprocess_ligand.py", "3_gen_cg_topo.py"]


def test_main_passes_gmx_override_to_env(tmp_path: Path) -> None:
    sdf_src = tmp_path / "but.sdf"
    sdf_src.write_text("DUMMY SDF\n", encoding="utf-8")
    out_dir = tmp_path / "runs" / "BUT"
    seen_env: list[dict[str, str]] = []

    def fake_run(cmd: list[str], env: dict[str, str], check: bool = False):
        seen_env.append(dict(env))
        if Path(cmd[1]).name == "3_gen_cg_topo.py":
            (out_dir / "BUT_initial.itp").write_text(_TWO_BEAD_ITP, encoding="utf-8")
        return SimpleNamespace(returncode=0)

    with (
        patch("smartini.cli.find_gmx", return_value="/custom/bin/gmx_mpi"),
        patch("smartini.cli.subprocess.run", side_effect=fake_run),
    ):
        rc = cli.main(
            ["--sdf", str(sdf_src), "-n", "BUT", "-o", str(out_dir), "--gmx", "/custom/bin/gmx_mpi"]
        )

    assert rc == 0
    assert seen_env[0]["SM_GMX"] == "/custom/bin/gmx_mpi"


def test_setup_logging_silences_mdanalysis_noise() -> None:
    import logging
    import smartini

    smartini.setup_logging(level=logging.INFO)
    assert logging.getLogger("MDAnalysis").level == logging.WARNING
    assert logging.getLogger("MDAnalysis.topology.PDBParser").getEffectiveLevel() == logging.WARNING
