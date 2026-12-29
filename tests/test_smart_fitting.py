"""Unit tests for adaptive Wasserstein-guided bonded CG fitting."""

from __future__ import annotations

import copy
import importlib.util
import json
import pickle
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from smartini.lpmath import (
    compute_internal_wasserstein,
    reb_min_k,
    wasserstein_1d,
    wasserstein_distance,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_pipeline_module(filename: str, module_name: str):
    path = REPO_ROOT / "pipeline" / filename
    spec = importlib.util.spec_from_file_location(module_name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_wasserstein_helpers_and_json_safety():
    x = np.array([0.24, 0.25, 0.26, 0.27])
    assert wasserstein_1d(x, x) == pytest.approx(0.0)
    assert wasserstein_distance(x, x, "bond") == pytest.approx(0.0)
    assert wasserstein_distance(np.array([90.0, 95.0]), np.array([90.0, 95.0]), "angle") == pytest.approx(0.0)

    # Circular wrap across +/-180 deg should be near zero
    d_aa = np.array([179.0, -179.0, 178.5, -178.5])
    d_cg = np.array([179.5, -179.5, 179.0, -179.0])
    assert wasserstein_distance(d_aa, d_cg, "dihedral") < 0.01

    topo = SimpleNamespace(
        bonds=[[0, 1, 1, 0.25, 5000.0, ""]],
        constraints=[],
        angles=[[0, 1, 2, 1, 120.0, 50.0, ""]],
        dihedrals=[],
    )
    aa_ic = {
        (0, 1, "constraint"): np.array([0.24, 0.25, 0.26]),
        (0, 1, 2, "angle"): np.array([110.0, 120.0, 130.0]),
    }
    cg_ic = {
        (0, 1, "bond"): np.array([0.24, 0.25, 0.26]),
        (0, 1, 2, "angle"): np.array([128.0, 138.0, 148.0]),
    }
    res_plain = compute_internal_wasserstein(aa_ic, cg_ic, topo, include_per_term=False)
    assert "per_term_w1" not in res_plain
    json.dumps(res_plain)  # must be JSON serializable
    assert res_plain["dihedral_wass_mean"] is None
    assert res_plain["bond_wass_mean"] == pytest.approx(0.0)
    assert res_plain["angle_wass_mean"] == pytest.approx(18.0 / 180.0, abs=1e-4)
    assert res_plain["max_mean_w1"] == pytest.approx(res_plain["angle_wass_mean"])

    res_terms = compute_internal_wasserstein(aa_ic, cg_ic, topo, include_per_term=True)
    assert "per_term_w1" in res_terms
    assert (0, 1) in res_terms["per_term_w1"]["bond"]
    assert (0, 1, 2) in res_terms["per_term_w1"]["angle"]


def test_term_gain_locking_and_boosting():
    mod6 = _load_pipeline_module("6_cgmd_upd.py", "pipeline_step6_smart_test")
    params = mod6.FitParams(lock_w1=0.025, target_w1=0.05, bad_w1=0.20, bad_boost_max=2.5)
    assert mod6.term_gain(0.01, params) == 0.0
    assert mod6.term_gain(0.025, params) == 0.0
    mid = mod6.term_gain(0.0375, params)
    assert 0.0 < mid < 1.0
    assert mod6.term_gain(0.05, params) == pytest.approx(1.0)
    assert mod6.term_gain(0.20, params) == pytest.approx(2.5)
    assert mod6.term_gain(0.50, params) == pytest.approx(2.5)
    assert mod6.term_gain(None, params) == 1.0


def test_per_term_locking_aggressive_update_and_focus():
    mod6 = _load_pipeline_module("6_cgmd_upd.py", "pipeline_step6_lock_test")
    rng = np.random.default_rng(123)

    # Bonds: (0,1) locked, (1,2) moderate, (2,3) bad -> (2,3) moves more than (1,2)
    b_aa = rng.normal(0.30, 0.01, size=500)
    b_cg = rng.normal(0.25, 0.01, size=500)
    topo = SimpleNamespace(
        bonds=[
            [0, 1, 1, 0.25, 5000.0, ""],
            [1, 2, 1, 0.25, 5000.0, ""],
            [2, 3, 1, 0.25, 5000.0, ""],
        ],
        constraints=[[3, 4, 1, 0.26, ""]],
        angles=[
            [0, 1, 2, 10, 150.0, 100.0, ""],
            [1, 2, 3, 1, 120.0, 50.0, ""],
        ],
        dihedrals=[
            [0, 1, 2, 3, 9, 0.0, 10.0, 1, ""],
            [1, 2, 3, 4, 9, 0.0, 10.0, 1, ""],
            [2, 3, 4, 5, 11, 5.0, 0.1, 0.2, 0.3, 0.4, 0.5, ""],
        ],
    )
    aa_ic = {
        (0, 1, "constraint"): b_aa,
        (1, 2, "constraint"): b_aa,
        (2, 3, "constraint"): b_aa,
        (3, 4, "constraint"): b_aa,
        (0, 1, 2, "angle"): np.clip(rng.normal(150.0, 18.0, size=500), 80.0, 175.0),
        (1, 2, 3, "angle"): np.clip(rng.normal(120.0, 10.0, size=500), 60.0, 170.0),
        (0, 1, 2, 3, "dihedral"): rng.normal(30.0, 20.0, size=500),
        (1, 2, 3, 4, "dihedral"): rng.normal(30.0, 20.0, size=500),
        (2, 3, 4, 5, "dihedral"): rng.normal(10.0, 25.0, size=500),
    }
    cg_ic = {
        (0, 1, "bond"): b_cg,
        (1, 2, "bond"): b_cg,
        (2, 3, "bond"): b_cg,
        (3, 4, "constraint"): b_cg,
        (0, 1, 2, "angle"): np.clip(rng.normal(150.0, 4.0, size=500), 120.0, 170.0),
        (1, 2, 3, "angle"): np.clip(rng.normal(100.0, 10.0, size=500), 60.0, 170.0),
        (0, 1, 2, 3, "dihedral"): rng.normal(-30.0, 20.0, size=500),
        (1, 2, 3, 4, "dihedral"): rng.normal(-30.0, 20.0, size=500),
        (2, 3, 4, 5, "dihedral"): rng.normal(-20.0, 25.0, size=500),
    }
    per_term_w1 = {
        "bond": {(0, 1): 0.01, (1, 2): 0.05, (2, 3): 0.25},
        "constraint": {(3, 4): 0.01},
        "angle": {(0, 1, 2): 0.15, (1, 2, 3): 0.01},
        "dihedral": {(0, 1, 2, 3): 0.01, (1, 2, 3, 4): 0.20, (2, 3, 4, 5): 0.01},
    }
    params = mod6.FitParams(dihedral_smooth_sigma=1.5)
    orig_d0 = copy.deepcopy(topo.dihedrals[0])
    orig_d2 = copy.deepcopy(topo.dihedrals[2])

    mod6.update_bonds(topo, aa_ic, cg_ic, fit_params=params, per_term_w1=per_term_w1)
    assert topo.bonds[0][3] == pytest.approx(0.25)  # locked bond
    assert topo.constraints[0][3] == pytest.approx(0.26)  # locked constraint
    assert topo.bonds[2][3] > topo.bonds[1][3] > 0.25  # bad bond updated more aggressively

    mod6.update_angles(topo, aa_ic, cg_ic, fit_params=params, per_term_w1=per_term_w1)
    assert topo.angles[1][4] == pytest.approx(120.0)  # locked angle
    assert topo.angles[0][5] >= reb_min_k(topo.angles[0][4]) - 1e-6  # ReB floor preserved

    mod6.update_dihedrals(topo, aa_ic, cg_ic, fit_params=params, per_term_w1=per_term_w1)
    assert topo.dihedrals[0] == orig_d0  # locked type-9
    assert topo.dihedrals[2] == orig_d2  # locked type-11
    assert np.isfinite(topo.dihedrals[1][5]) and np.isfinite(topo.dihedrals[1][6])

    # focus_group restricts updates to that group only
    focus_params = mod6.FitParams(focus_group="angle")
    assert mod6.update_bonds(topo, aa_ic, cg_ic, fit_params=focus_params, per_term_w1=per_term_w1) == (0, 0)
    assert mod6.update_dihedrals(topo, aa_ic, cg_ic, fit_params=focus_params, per_term_w1=per_term_w1) == (0, 0)


def test_adaptive_controller_diagnosis_and_history():
    mod7 = _load_pipeline_module("7_fit_bonded.py", "pipeline_step7_ctrl_test")
    FitParams = mod7.FitParams
    ctrl = mod7.AdaptiveFitController(FitParams(), min_improve=0.002, alpha_min=0.02, initial_best=0.20)

    def _m(b, a, d):
        return {
            "bond_wass_mean": b,
            "angle_wass_mean": a,
            "dihedral_wass_mean": d,
            "max_mean_w1": max(b, a, d),
        }

    # Stagnation -> boost
    improved, diag, action = ctrl.evaluate_cycle(
        _m(0.03, 0.20, 0.04),
        [_m(0.03, 0.199, 0.04), _m(0.03, 0.199, 0.04)],
        [{}, {}],
    )
    assert not improved
    assert diag == "stagnation"
    assert action == "boost"
    boosted_alpha = ctrl.params.alpha_angle
    assert boosted_alpha > 0.20

    # Boost failed next cycle -> switches to damping instead of repeating boost
    improved, diag, action = ctrl.evaluate_cycle(
        _m(0.03, 0.20, 0.04),
        [_m(0.03, 0.199, 0.04), _m(0.03, 0.201, 0.04)],
        [{}, {}],
    )
    assert not improved
    assert action == "damp"
    assert ctrl.params.alpha_angle < boosted_alpha

    # Coupling -> focus_group
    ctrl2 = mod7.AdaptiveFitController(FitParams(), min_improve=0.002, alpha_min=0.02, initial_best=0.15)
    improved, diag, action = ctrl2.evaluate_cycle(
        _m(0.08, 0.15, 0.04),
        [_m(0.05, 0.155, 0.04), _m(0.05, 0.154, 0.04)],
        [{}, {}],
    )
    assert not improved
    assert action == "focus_angle"
    assert ctrl2.params.focus_group == "angle"

    # MD crash -> crash_damp
    ctrl3 = mod7.AdaptiveFitController(FitParams(), min_improve=0.002, alpha_min=0.02, initial_best=0.15)
    alpha0 = ctrl3.params.alpha_angle
    improved, diag, action = ctrl3.evaluate_cycle(_m(0.08, 0.15, 0.04), [], [], md_failed=True)
    assert not improved
    assert diag == "md_crash"
    assert action == "crash_damp"
    assert ctrl3.params.alpha_angle < alpha0


def test_run_smart_fitting_early_stop_and_revert(tmp_path: Path, monkeypatch):
    mod7 = _load_pipeline_module("7_fit_bonded.py", "pipeline_step7_e2e_test")
    rng = np.random.default_rng(9)

    wdir = tmp_path / "MOL"
    rundir = wdir / "cg_md" / "mdrun"
    rundir.mkdir(parents=True)
    (rundir / "samples.xtc").write_bytes(b"init")
    (rundir / "topology.pdb").write_text("init\n", encoding="utf-8")

    aa_b = rng.normal(0.25, 0.01, size=200)
    aa_a = rng.normal(120.0, 5.0, size=200)
    aa_ic = {(0, 1, "constraint"): aa_b, (0, 1, 2, "angle"): aa_a}
    with open(wdir / "internal_coords.pkl", "wb") as fh:
        pickle.dump(aa_ic, fh)

    class FakeTopo:
        def __init__(self):
            self.bonds = [[0, 1, 1, 0.25, 5000.0, ""]]
            self.constraints = []
            self.angles = [[0, 1, 2, 1, 100.0, 50.0, ""]]
            self.dihedrals = []

        def to_itp(self, out_file):
            Path(out_file).write_text(f"angle={self.angles[0][4]:.4f}\n", encoding="utf-8")

    saved_states = []
    monkeypatch.setattr(mod7.smartini.topology, "read_itp", lambda _p: FakeTopo())

    # Sequence: init bad (100 deg), c1s1 better (115 deg), c1s2 converged (120 deg)
    cg_angles = [
        rng.normal(95.0, 5.0, size=200),
        rng.normal(112.0, 5.0, size=200),
        rng.normal(120.0, 5.0, size=200),
    ]
    call_idx = {"n": 0}

    def fake_md(nsteps, dt, reuse_setup):
        (rundir / "samples.xtc").write_bytes(f"run{call_idx['n']}".encode())

    def fake_load_cg(_topo):
        idx = min(call_idx["n"], len(cg_angles) - 1)
        call_idx["n"] += 1
        return {(0, 1, "bond"): aa_b, (0, 1, 2, "angle"): cg_angles[idx]}

    def fake_save(topo_obj, out_path):
        saved_states.append(topo_obj.angles[0][4])
        topo_obj.to_itp(out_path)

    summary = mod7.run_smart_fitting(
        nsteps=1000,
        max_cycles=5,
        steps_per_cycle=2,
        w1_tol=0.05,
        first_dt=0.005,
        wdir=wdir,
        mol_dir=wdir,
        cg_dir=wdir / "cg_md",
        molname="MOL",
        cg_runname="mdrun",
        run_md_fn=fake_md,
        load_cg_fn=fake_load_cg,
        save_topo_fn=fake_save,
    )
    assert summary["converged"] is True
    assert summary["cycles_run"] == 1
    assert summary["best_max_w1"] < 0.05
    assert (wdir / "fit_history.json").exists()
    fit_log = wdir / "fitting.log"
    assert fit_log.exists()
    first_log_text = fit_log.read_text(encoding="utf-8")
    assert "Converged at cycle 1" in first_log_text
    assert not (rundir / ".best_cg").exists()

    # Now verify revert on MD crash keeps best CG file and topology
    (rundir / "samples.xtc").write_bytes(b"best_init")
    call_idx2 = {"n": 0}

    def crash_md(nsteps, dt, reuse_setup):
        if reuse_setup:
            (rundir / "samples.xtc").write_bytes(b"corrupted_run")
            raise RuntimeError("LINCS blew up")
        (rundir / "samples.xtc").write_bytes(b"best_init")

    def static_load_cg(_topo):
        call_idx2["n"] += 1
        return {(0, 1, "bond"): aa_b, (0, 1, 2, "angle"): rng.normal(90.0, 5.0, size=200)}

    summary2 = mod7.run_smart_fitting(
        nsteps=1000,
        max_cycles=2,
        steps_per_cycle=2,
        w1_tol=0.05,
        first_dt=0.005,
        wdir=wdir,
        mol_dir=wdir,
        cg_dir=wdir / "cg_md",
        molname="MOL",
        cg_runname="mdrun",
        run_md_fn=crash_md,
        load_cg_fn=static_load_cg,
        save_topo_fn=fake_save,
    )
    assert summary2["converged"] is False
    assert summary2["cycles_run"] == 2
    assert summary2["cycles"][0]["diagnosis"] == "md_crash"
    second_log_text = fit_log.read_text(encoding="utf-8")
    assert "LINCS blew up" in second_log_text
    assert "Converged at cycle 1" not in second_log_text  # overwritten on new run
    assert (rundir / "samples.xtc").read_bytes() == b"best_init"
    assert not (rundir / ".best_cg").exists()


def test_run_smart_fitting_aborts_and_reverts_on_w1_spike(tmp_path: Path, monkeypatch):
    mod7 = _load_pipeline_module("7_fit_bonded.py", "pipeline_step7_spike_test")
    rng = np.random.default_rng(17)

    wdir = tmp_path / "MOL"
    rundir = wdir / "cg_md" / "mdrun"
    rundir.mkdir(parents=True)
    (rundir / "samples.xtc").write_bytes(b"init")
    (rundir / "topology.pdb").write_text("init\n", encoding="utf-8")

    aa_b = rng.normal(0.25, 0.01, size=200)
    aa_a = rng.normal(120.0, 5.0, size=200)
    aa_ic = {(0, 1, "constraint"): aa_b, (0, 1, 2, "angle"): aa_a}
    with open(wdir / "internal_coords.pkl", "wb") as fh:
        pickle.dump(aa_ic, fh)

    class FakeTopo:
        def __init__(self):
            self.bonds = [[0, 1, 1, 0.25, 5000.0, ""]]
            self.constraints = []
            self.angles = [[0, 1, 2, 1, 100.0, 50.0, ""]]
            self.dihedrals = []

        def to_itp(self, out_file):
            Path(out_file).write_text(f"angle={self.angles[0][4]:.4f}\n", encoding="utf-8")

    monkeypatch.setattr(mod7.smartini.topology, "read_itp", lambda _p: FakeTopo())

    md_calls = {"n": 0}
    init_angle = rng.normal(100.0, 5.0, size=200)
    spiked_angle = rng.normal(40.0, 5.0, size=200)  # huge W1 jump

    def spike_md(nsteps, dt, reuse_setup):
        md_calls["n"] += 1
        if not reuse_setup:
            (rundir / "samples.xtc").write_bytes(b"best_init")
        else:
            (rundir / "samples.xtc").write_bytes(b"spiked_run")

    def spike_load_cg(_topo):
        if md_calls["n"] == 1:
            return {(0, 1, "bond"): aa_b, (0, 1, 2, "angle"): init_angle}
        return {(0, 1, "bond"): aa_b, (0, 1, 2, "angle"): spiked_angle}

    summary = mod7.run_smart_fitting(
        nsteps=1000,
        max_cycles=1,
        steps_per_cycle=2,
        w1_tol=0.05,
        first_dt=0.005,
        spike_tol=0.05,
        wdir=wdir,
        mol_dir=wdir,
        cg_dir=wdir / "cg_md",
        molname="MOL",
        cg_runname="mdrun",
        run_md_fn=spike_md,
        load_cg_fn=spike_load_cg,
    )
    # 1 initial MD + only 1 step in cycle 1 (step 2 skipped due to spike abort)
    assert md_calls["n"] == 2
    c1 = summary["cycles"][0]
    assert c1["spiked"] is True
    assert c1["diagnosis"] == "w1_spike"
    assert c1["action"] == "spike_damp_angle"
    assert c1["params_after"]["alpha_angle"] < c1["params_before"]["alpha_angle"]
    assert c1["params_after"]["bad_boost_max"] < c1["params_before"]["bad_boost_max"]
    assert (rundir / "samples.xtc").read_bytes() == b"best_init"
    assert (wdir / "MOL.itp").read_text(encoding="utf-8") == "angle=100.0000\n"
    assert not (rundir / ".best_cg").exists()


def test_per_term_scale_and_repeated_spike_escalation():
    mod6 = _load_pipeline_module("6_cgmd_upd.py", "pipeline_step6_scale_test")
    mod7 = _load_pipeline_module("7_fit_bonded.py", "pipeline_step7_esc_test")
    rng = np.random.default_rng(21)

    b_aa = rng.normal(0.30, 0.01, size=300)
    b_cg = rng.normal(0.25, 0.01, size=300)
    topo = SimpleNamespace(
        bonds=[[0, 1, 1, 0.25, 5000.0, ""], [1, 2, 1, 0.25, 5000.0, ""]],
        constraints=[],
        angles=[],
        dihedrals=[],
    )
    aa_ic = {(0, 1, "constraint"): b_aa, (1, 2, "constraint"): b_aa}
    cg_ic = {(0, 1, "bond"): b_cg, (1, 2, "bond"): b_cg}
    per_term_w1 = {"bond": {(0, 1): 0.15, (1, 2): 0.15}}
    per_term_scale = {"bond": {(0, 1): 0.25, (1, 2): 1.0}}

    mod6.update_bonds(topo, aa_ic, cg_ic, fit_params=mod6.FitParams(), per_term_w1=per_term_w1, per_term_scale=per_term_scale)
    # Throttled bond (0,1) moves less than sibling (1,2)
    assert 0.25 < topo.bonds[0][3] < topo.bonds[1][3]

    # Repeated spike on dihedrals with coupled angles should:
    # 1. Throttle the spiking dihedral term in controller.term_scales
    # 2. Cap dihedral_smooth_sigma <= 1.5
    # 3. Escalate to focus_group="angle" on the 2nd spike
    ctrl = mod7.AdaptiveFitController(mod7.FitParams(), min_improve=0.002, alpha_min=0.02, initial_best=0.074)
    start_m = {
        "bond_wass_mean": 0.03,
        "angle_wass_mean": 0.04,
        "dihedral_wass_mean": 0.074,
        "max_mean_w1": 0.074,
        "per_term_w1": {
            "bond": {(0, 1): 0.03},
            "constraint": {},
            "angle": {(0, 1, 2): 0.07},
            "dihedral": {(0, 1, 2, 3): 0.07, (1, 2, 3, 4): 0.03},
        },
    }
    spiked_m = {
        "bond_wass_mean": 0.03,
        "angle_wass_mean": 0.055,
        "dihedral_wass_mean": 0.14,
        "max_mean_w1": 0.14,
        "per_term_w1": {
            "bond": {(0, 1): 0.03},
            "constraint": {},
            "angle": {(0, 1, 2): 0.09},
            "dihedral": {(0, 1, 2, 3): 0.22, (1, 2, 3, 4): 0.03},
        },
    }

    improved1, diag1, act1 = ctrl.evaluate_cycle(start_m, [spiked_m], [{}], spiked=True)
    assert not improved1
    assert diag1 == "w1_spike"
    assert act1 == "spike_damp_dihedral"
    assert ctrl.term_scales["dihedral"][(0, 1, 2, 3)] == pytest.approx(0.5)
    assert (1, 2, 3, 4) not in ctrl.term_scales["dihedral"]
    assert ctrl.params.dihedral_smooth_sigma <= 1.5

    improved2, diag2, act2 = ctrl.evaluate_cycle(start_m, [spiked_m], [{}], spiked=True)
    assert not improved2
    assert diag2 == "w1_spike_coupling"
    assert act2 == "focus_angle"
    assert ctrl.params.focus_group == "angle"
    assert ctrl.term_scales["dihedral"][(0, 1, 2, 3)] == pytest.approx(0.25)
    assert ctrl.params.dihedral_smooth_sigma <= 1.5

    # Unimproved focused cycle must clear focus_group back to None
    worsened_m = {
        "bond_wass_mean": 0.04,
        "angle_wass_mean": 0.04,
        "dihedral_wass_mean": 0.14,
        "max_mean_w1": 0.14,
        "per_term_w1": {
            "bond": {(0, 1): 0.04},
            "angle": {(0, 1, 2): 0.04},
            "dihedral": {(0, 1, 2, 3): 0.14, (1, 2, 3, 4): 0.03},
        },
    }
    improved3, diag3, act3 = ctrl.evaluate_cycle(start_m, [worsened_m], [{}], spiked=False)
    assert not improved3
    assert diag3 == "oscillation"
    assert act3 == "damp"
    assert ctrl.params.focus_group is None


def test_dihedral_update_preserves_stiff_potential_and_fixes_weights():
    from smartini.lpmath import _eval_type9_potential, _eval_type11_potential, wrap_to_180

    mod6 = _load_pipeline_module("6_cgmd_upd.py", "pipeline_step6_bugfix_test")
    rng = np.random.default_rng(31)

    # 1. Stiff type-9 (k=150) with identical AA & CG samples must NOT be erased by exp/clip/log
    samples_0 = rng.normal(0.0, 15.0, size=2000)
    topo9 = SimpleNamespace(
        dihedrals=[[0, 1, 2, 3, 9, 180.0, 150.0, 1, ""]],
    )
    aa9 = {(0, 1, 2, 3, "dihedral"): samples_0}
    cg9 = {(0, 1, 2, 3, "dihedral"): samples_0}
    mod6.update_dihedrals(topo9, aa9, cg9)
    assert topo9.dihedrals[0][6] > 120.0
    # Half-bin fix: symmetric around 0 deg keeps phase close to +/-180 deg (no 1.5 deg drift)
    assert abs(wrap_to_180(topo9.dihedrals[0][5] - 180.0)) < 1.0

    # 2. Stiff type-11 (k_phi=250, large positive a0 offset) must NOT underflow to uniform
    phi_grid = np.linspace(-180.0, 180.0, 120, endpoint=False)
    orig11 = [0, 1, 2, 3, 11, 250.0, 0.8, -0.4, 0.0, 0.0, 0.0, ""]
    u11_orig = _eval_type11_potential(orig11, phi_grid)
    topo11 = SimpleNamespace(dihedrals=[list(orig11)])
    mod6.update_dihedrals(topo11, aa9, cg9)
    u11_new = _eval_type11_potential(topo11.dihedrals[0], phi_grid)
    assert np.ptp(u11_new) > 0.7 * np.ptp(u11_orig)

    # 3. Spurious CG peak at 180 deg (AA at 0 deg) must raise potential at 180 relative to 0
    cg_wrong = rng.normal(180.0, 15.0, size=2000)
    topo_spurious = SimpleNamespace(dihedrals=[[0, 1, 2, 3, 9, 0.0, 0.0, 1, ""]])
    mod6.update_dihedrals(
        topo_spurious,
        {(0, 1, 2, 3, "dihedral"): samples_0},
        {(0, 1, 2, 3, "dihedral"): cg_wrong},
    )
    u_sp = _eval_type9_potential(topo_spurious.dihedrals, np.array([0.0, 180.0]))
    assert u_sp[1] > u_sp[0] + 1.0

    # 4. Type-11 k_phi must be clipped to dihedral_k_upper even when scale_by_sin3_for_type11=False
    orig_huge = [0, 1, 2, 3, 11, 5000.0, 0.8, -0.4, 0.0, 0.0, 0.0, ""]
    topo_huge = SimpleNamespace(dihedrals=[list(orig_huge)])
    mod6.update_dihedrals(topo_huge, aa9, cg9)
    assert topo_huge.dihedrals[0][5] <= mod6.CFG.dihedral_k_upper


def test_shared_central_bond_dihedral_scaling(monkeypatch):
    from smartini.config import CFG
    from smartini.lpmath import _eval_type9_potential

    mod4 = _load_pipeline_module("4_boltz_inv.py", "pipeline_step4_shared_dih_test")
    mod6 = _load_pipeline_module("6_cgmd_upd.py", "pipeline_step6_shared_dih_test")
    rng = np.random.default_rng(7)
    samples_aa = rng.normal(0.0, 20.0, size=2000)
    samples_cg = rng.normal(180.0, 20.0, size=2000)

    # 4 dihedrals sharing central bond (1, 2) (one reversed as (2, 1))
    quartets = [
        (0, 1, 2, 3),
        (0, 1, 2, 4),
        (5, 1, 2, 3),
        (4, 2, 1, 5),
    ]
    base_topo = SimpleNamespace(
        bonds=[],
        constraints=[],
        angles=[
            [0, 1, 2, 10, 110.0, 100.0, ""],
            [5, 1, 2, 10, 110.0, 100.0, ""],
            [1, 2, 3, 10, 110.0, 100.0, ""],
            [1, 2, 4, 10, 110.0, 100.0, ""],
        ],
        dihedrals=[[i, j, k, l, 9, 0.0, 10.0, 1, ""] for i, j, k, l in quartets],
    )
    ic_aa = {(i, j, k, l, "dihedral"): samples_aa for i, j, k, l in quartets}
    ic_cg = {(i, j, k, l, "dihedral"): samples_cg for i, j, k, l in quartets}

    # 1. Boltzmann inversion scales k by 1/4 when scale_shared_dihedrals=True
    monkeypatch.setattr(CFG, "scale_shared_dihedrals", False)
    topo_unscaled, _ = mod4.boltzmann_invert_dihedrals(base_topo, ic_aa)
    monkeypatch.setattr(CFG, "scale_shared_dihedrals", True)
    topo_scaled, _ = mod4.boltzmann_invert_dihedrals(base_topo, ic_aa)

    assert len(topo_unscaled.dihedrals) == len(topo_scaled.dihedrals)
    for row_u, row_s in zip(topo_unscaled.dihedrals, topo_scaled.dihedrals):
        assert row_s[6] == pytest.approx(row_u[6] / 4.0, rel=1e-6)

    # 2. update_dihedrals scales PMF step alpha by 1/4 for shared central bonds
    topo_single = SimpleNamespace(dihedrals=[[0, 1, 2, 3, 9, 0.0, 0.0, 1, ""]])
    topo_shared = SimpleNamespace(dihedrals=[[i, j, k, l, 9, 0.0, 0.0, 1, ""] for i, j, k, l in quartets])

    monkeypatch.setattr(CFG, "scale_shared_dihedrals", True)
    mod6.update_dihedrals(topo_single, ic_aa, ic_cg)
    mod6.update_dihedrals(topo_shared, ic_aa, ic_cg)

    u_single = _eval_type9_potential(topo_single.dihedrals, np.array([0.0, 180.0]))
    shared_first = [t for t in topo_shared.dihedrals if (t[0], t[1], t[2], t[3]) == (0, 1, 2, 3)]
    u_shared = _eval_type9_potential(shared_first, np.array([0.0, 180.0]))
    delta_single = u_single[1] - u_single[0]
    delta_shared = u_shared[1] - u_shared[0]
    assert delta_single > 0.0
    assert delta_shared == pytest.approx(delta_single / 4.0, rel=1e-2)

    # 3. Type-11 CBT dihedrals are NOT divided by n_shared when scale_by_sin3_for_type11=False
    monkeypatch.setattr(CFG, "scale_by_sin3_for_type11", False)
    monkeypatch.setattr(CFG, "use_type11_for_linear", True)
    topo_cbt = SimpleNamespace(
        bonds=[],
        constraints=[],
        angles=[
            [0, 1, 2, 1, 170.0, 100.0, ""],
            [5, 1, 2, 1, 170.0, 100.0, ""],
            [1, 2, 3, 1, 110.0, 100.0, ""],
            [1, 2, 4, 1, 110.0, 100.0, ""],
        ],
        dihedrals=[[i, j, k, l, 11, 10.0, 0.0, 0.0, 0.0, 0.0, 0.0, ""] for i, j, k, l in quartets],
    )
    monkeypatch.setattr(CFG, "scale_shared_dihedrals", False)
    cbt_unscaled, _ = mod4.boltzmann_invert_dihedrals(topo_cbt, ic_aa)
    monkeypatch.setattr(CFG, "scale_shared_dihedrals", True)
    cbt_scaled, _ = mod4.boltzmann_invert_dihedrals(topo_cbt, ic_aa)
    for row_u, row_s in zip(cbt_unscaled.dihedrals, cbt_scaled.dihedrals):
        assert row_u[4] == 11 and row_s[4] == 11
        assert row_s[5] == pytest.approx(row_u[5], rel=1e-6)


def test_shared_ring_flip_dihedrals_and_nonlinear_cbt(monkeypatch):
    from smartini.config import CFG
    from smartini.lpmath import compute_shared_dihedral_counts

    mod4 = _load_pipeline_module("4_boltz_inv.py", "pipeline_step4_ring_shared_test")

    # FTA-like exo-ring flip quartet group around 3-bead ring [7, 9, 10] with anchor 7
    ring_quartets = [
        (6, 7, 9, 10),
        (6, 7, 10, 9),
        (8, 7, 9, 10),
        (8, 7, 10, 9),
    ]
    other_quartets = [
        (0, 1, 2, 3),  # unique central bond (1, 2), not an exo-ring flip
        (1, 4, 5, 6),  # unique central bond (4, 5), not an exo-ring flip
    ]
    counts = compute_shared_dihedral_counts(ring_quartets + other_quartets, ringbeads=[[7, 9, 10]])
    for q in ring_quartets:
        assert counts[q] == 4
    for q in other_quartets:
        assert counts[q] == 1

    # Non-linear CBT (theta=100, 70 deg -> sin3_prod >= 0.25) IS divided by n_shared
    # even when scale_by_sin3_for_type11=False.
    rng = np.random.default_rng(7)
    samples_aa = np.concatenate([rng.normal(0.0, 15.0, 600), rng.normal(180.0, 15.0, 600)])
    ic_aa = {(i, j, k, l, "dihedral"): samples_aa for i, j, k, l in ring_quartets}

    monkeypatch.setattr(CFG, "scale_by_sin3_for_type11", False)
    monkeypatch.setattr(CFG, "use_type11_for_linear", True)
    topo_nl_cbt = SimpleNamespace(
        bonds=[],
        constraints=[],
        ringbeads=[[7, 9, 10]],
        angles=[
            [6, 7, 9, 1, 100.0, 10.0, ""],
            [6, 7, 10, 1, 100.0, 10.0, ""],
            [8, 7, 9, 1, 100.0, 10.0, ""],
            [8, 7, 10, 1, 100.0, 10.0, ""],
            [7, 9, 10, 1, 70.0, 100.0, ""],
            [7, 10, 9, 1, 70.0, 100.0, ""],
        ],
        dihedrals=[[i, j, k, l, 11, 10.0, 0.0, 0.0, 0.0, 0.0, 0.0, ""] for i, j, k, l in ring_quartets],
    )
    monkeypatch.setattr(CFG, "scale_shared_dihedrals", False)
    nl_unscaled, _ = mod4.boltzmann_invert_dihedrals(topo_nl_cbt, ic_aa)
    monkeypatch.setattr(CFG, "scale_shared_dihedrals", True)
    nl_scaled, _ = mod4.boltzmann_invert_dihedrals(topo_nl_cbt, ic_aa)
    for row_u, row_s in zip(nl_unscaled.dihedrals, nl_scaled.dihedrals):
        assert row_u[4] == 11 and row_s[4] == 11
        assert row_s[5] == pytest.approx(row_u[5] / 4.0, rel=1e-6)


def test_type11_sin3_fixed_point_no_blowup(monkeypatch):
    from smartini.config import CFG

    mod6 = _load_pipeline_module("6_cgmd_upd.py", "pipeline_step6_cbt_fixedpoint_test")
    rng = np.random.default_rng(13)
    samples = np.concatenate([rng.normal(-60.0, 20.0, 600), rng.normal(60.0, 20.0, 600)])
    # Near-linear flanking angle (165 deg) so scale_cbt == type11_sin3_floor
    ic = {
        (0, 1, 2, 3, "dihedral"): samples,
        (0, 1, 2, "angle"): np.full(1200, 165.0),
        (1, 2, 3, "angle"): np.full(1200, 165.0),
    }

    monkeypatch.setattr(CFG, "scale_by_sin3_for_type11", True)
    monkeypatch.setattr(CFG, "type11_sin3_floor", 0.35, raising=False)
    monkeypatch.setattr(CFG, "scale_shared_dihedrals", False)

    k_start = 25.0
    topo = SimpleNamespace(
        dihedrals=[[0, 1, 2, 3, 11, k_start, 0.5, -0.2, 0.3, 0.1, -0.1, ""]],
        ringbeads=[],
    )
    mod6.update_dihedrals(topo, ic, ic)
    k_after_1 = topo.dihedrals[0][5]
    for _ in range(3):
        mod6.update_dihedrals(topo, ic, ic)
    k_after_4 = topo.dihedrals[0][5]
    assert k_after_1 < 2.0 * k_start
    assert k_after_4 == pytest.approx(k_after_1, rel=1e-2)


def test_unimodal_dihedral_alpha_floor_and_log_clamp(monkeypatch):
    from smartini.config import CFG
    from smartini.lpmath import _eval_type9_potential

    mod6 = _load_pipeline_module("6_cgmd_upd.py", "pipeline_step6_unimodal_clamp_test")
    rng = np.random.default_rng(21)
    # Tight unimodal AA distribution vs wide/misaligned CG distribution -> many empty bins
    samples_aa = rng.normal(0.0, 12.0, 600)
    samples_cg = rng.normal(180.0, 12.0, 600)
    ic_aa = {(0, 1, 2, 3, "dihedral"): samples_aa}
    ic_cg = {(0, 1, 2, 3, "dihedral"): samples_cg}

    monkeypatch.setattr(CFG, "scale_shared_dihedrals", False)
    monkeypatch.setattr(CFG, "min_prob", 1e-12)

    fp = mod6.FitParams(alpha_dihedral=0.02, alpha_cap_dihedral=0.35)
    per_term = {"dihedral": {(0, 1, 2, 3): 0.15}}

    topo_uni = SimpleNamespace(
        dihedrals=[[0, 1, 2, 3, 9, 0.0, 1.0, 1, ""]],
        ringbeads=[],
    )
    topo_multi = SimpleNamespace(
        dihedrals=[
            [0, 1, 2, 3, 9, 0.0, 1.0, 1, ""],
            [0, 1, 2, 3, 9, 0.0, 0.0, 2, ""],
        ],
        ringbeads=[],
    )

    mod6.update_dihedrals(topo_uni, ic_aa, ic_cg, fit_params=fp, per_term_w1=per_term)
    mod6.update_dihedrals(topo_multi, ic_aa, ic_cg, fit_params=fp, per_term_w1=per_term)

    k_uni = topo_uni.dihedrals[0][6]
    k_multi_n1 = [t[6] for t in topo_multi.dihedrals if t[7] == 1][0]

    # Single-term dihedral updates substantially faster than heavily damped 2-term dihedral
    assert k_uni > k_multi_n1 * 2.0

    # Empty bins with min_prob=1e-12 must not produce runaway k spikes due to log-ratio clamp
    u_uni = _eval_type9_potential(topo_uni.dihedrals, np.linspace(-180.0, 180.0, 360))
    assert (np.max(u_uni) - np.min(u_uni)) < 15.0
