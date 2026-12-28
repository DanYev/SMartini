"""Unit tests for LINCS spectral-radius and ReB/CBT stability guards.

Covers the two MD-stability root causes identified in the MAD / test_set
benchmarks:
1. 5-bead bowtie constraint networks (e.g. ``2T``, ``NAPY``) where the LINCS
   coupling matrix has spectral radius ``rho(A) >= 1.0``.
2. Weak or wide-angle restricted-bending (``funct=10``) angles paired with
   ``funct=9`` proper dihedrals (e.g. ``PBZOA``), which hit ``1/sin^3(theta)``
   and ``1/sin(theta)`` singularities near 180 deg at 10 fs timesteps.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from smartini.lpmath import (
    harmonic_angle_reaches_linearity,
    lincs_spectral_radius,
    reb_min_k,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_pipeline_module(filename: str, mod_name: str):
    path = REPO_ROOT / "pipeline" / filename
    spec = importlib.util.spec_from_file_location(mod_name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _bowtie_2t_coords_nm() -> np.ndarray:
    """5-bead bowtie geometry matching MAD 2T (2,2'-bithiophene) in nm."""
    return np.array(
        [
            [-0.0289, -0.1870, -0.0859],
            [-0.0175, -0.0171, -0.2663],
            [0.0469, 0.0440, 0.0384],
            [0.1228, 0.2750, 0.1626],
            [0.1114, 0.1052, 0.3431],
        ],
        dtype=float,
    )


def _triangle_coords_nm() -> np.ndarray:
    """Equilateral 3-bead benzene-like triangle in nm."""
    return np.array(
        [
            [0.0, 0.0, 0.0],
            [0.25, 0.0, 0.0],
            [0.125, 0.21650635, 0.0],
        ],
        dtype=float,
    )


def test_lincs_spectral_radius_triangle_and_bowtie():
    tri_constrs = [(0, 1), (1, 2), (0, 2)]
    rho_tri = lincs_spectral_radius(tri_constrs, _triangle_coords_nm())
    assert rho_tri == pytest.approx(0.5, abs=1e-3)

    bowtie_constrs = [(0, 1), (0, 2), (1, 2), (2, 3), (2, 4), (3, 4)]
    rho_bowtie = lincs_spectral_radius(bowtie_constrs, _bowtie_2t_coords_nm())
    assert rho_bowtie > 1.2

    assert lincs_spectral_radius([], _triangle_coords_nm()) == 0.0
    assert lincs_spectral_radius([(0, 1)], _triangle_coords_nm()) == 0.0


def test_update_bonds_demotes_bowtie_constraint_to_safe_rho():
    mod4 = _load_pipeline_module("4_boltz_inv.py", "pipeline_step4_test")
    coords = _bowtie_2t_coords_nm()
    topo = SimpleNamespace(
        atoms=[{"mass": 36.0} for _ in range(5)],
        ringbeads=[[0, 1, 2, 3, 4]],
        bonds=[
            [0, 1, 1, 0.250, 90000.0, ""],
            [0, 2, 1, 0.273, 85000.0, ""],
            [1, 2, 1, 0.320, 80000.0, ""],
            [2, 3, 1, 0.273, 85000.0, ""],
            [2, 4, 1, 0.320, 75000.0, ""],
            [3, 4, 1, 0.250, 90000.0, ""],
        ],
        constraints=[],
        coords=np.array([]),
    )

    out = mod4.update_bonds(topo, k_cutoff=50000.0, coords_nm=coords, max_lincs_rho=0.85)
    assert len(out.bonds) >= 1
    assert any(b[5] == "lincs_guard" and b[4] <= 50000.0 for b in out.bonds)
    rho_after = lincs_spectral_radius(out.constraints, coords)
    assert rho_after <= 0.85


def test_update_bonds_preserves_safe_triangle_constraints():
    mod4 = _load_pipeline_module("4_boltz_inv.py", "pipeline_step4_tri_test")
    coords = _triangle_coords_nm()
    topo = SimpleNamespace(
        atoms=[{"mass": 36.0} for _ in range(3)],
        ringbeads=[[0, 1, 2]],
        bonds=[
            [0, 1, 1, 0.250, 90000.0, ""],
            [1, 2, 1, 0.250, 90000.0, ""],
            [0, 2, 1, 0.250, 90000.0, ""],
        ],
        constraints=[],
        coords=np.array([]),
    )

    out = mod4.update_bonds(topo, k_cutoff=50000.0, coords_nm=coords, max_lincs_rho=0.85)
    assert len(out.bonds) == 0
    assert len(out.constraints) == 3


def test_update_bonds_topology_fallback_demotes_degree4_without_coords():
    mod4 = _load_pipeline_module("4_boltz_inv.py", "pipeline_step4_nocoords_test")
    topo = SimpleNamespace(
        atoms=[{"mass": 36.0} for _ in range(5)],
        ringbeads=[[0, 1, 2, 3, 4]],
        bonds=[
            [0, 1, 1, 0.250, 90000.0, ""],
            [0, 2, 1, 0.273, 85000.0, ""],
            [1, 2, 1, 0.320, 80000.0, ""],
            [2, 3, 1, 0.273, 85000.0, ""],
            [2, 4, 1, 0.320, 75000.0, ""],
            [3, 4, 1, 0.250, 90000.0, ""],
        ],
        constraints=[],
        coords=np.array([]),
    )

    out = mod4.update_bonds(topo, k_cutoff=50000.0, coords_nm=None, max_lincs_rho=0.85)
    assert len(out.bonds) == 1
    assert out.bonds[0][0] == 2 and out.bonds[0][1] == 4
    assert out.bonds[0][5] == "lincs_guard"


def test_reb_min_k_and_harmonic_linearity():
    assert reb_min_k(90.0) == pytest.approx(25.0)
    assert reb_min_k(150.0) > 80.0
    assert np.isinf(reb_min_k(170.0))
    assert np.isinf(reb_min_k(10.0))

    # Soft PBZOA-like harmonic angle reaches 180 deg thermally
    assert harmonic_angle_reaches_linearity(129.5, 3.0)
    assert harmonic_angle_reaches_linearity(150.4, 24.4)
    # Stiff well-bent harmonic angle does not
    assert not harmonic_angle_reaches_linearity(75.0, 300.0)


def test_boltz_inv_routes_weak_reb_to_harmonic_and_cbt():
    mod4 = _load_pipeline_module("4_boltz_inv.py", "pipeline_step4_reb_test")
    rng = np.random.default_rng(42)

    # Broad flexible angle centered at 145 deg (ReB unsafe) + stiff bent angle at 95 deg (ReB safe)
    broad_ang = np.clip(rng.normal(145.0, 14.0, size=2000), 60.0, 178.0)
    stiff_ang = np.clip(rng.normal(95.0, 4.0, size=2000), 60.0, 130.0)
    dih_samples = rng.normal(0.0, 25.0, size=2000)

    topo = SimpleNamespace(
        bonds=[[0, 1, 1, 0.25, 10000.0, ""], [1, 2, 1, 0.25, 10000.0, ""]],
        constraints=[[2, 3, 1, 0.26, ""], [2, 4, 1, 0.26, ""], [3, 4, 1, 0.26, ""]],
        ringbeads=[[2, 3, 4]],
        angles=[
            [0, 1, 2, 1, 145.0, 50.0, ""],
            [1, 2, 3, 1, 95.0, 50.0, ""],
        ],
        dihedrals=[
            [0, 1, 2, 3, 9, 0.0, 10.0, 1, ""],
            [1, 2, 3, 4, 9, 0.0, 10.0, 1, ""],
        ],
    )
    internal_coords = {
        (0, 1, 2, "angle"): broad_ang,
        (1, 2, 3, "angle"): stiff_ang,
        (0, 1, 2, 3, "dihedral"): dih_samples,
        (1, 2, 3, 4, "dihedral"): dih_samples,
    }

    topo_a, _ = mod4.boltzmann_invert_angles(topo, internal_coords)
    # Weak/broad 0-1-2 must be downgraded to harmonic funct=1
    assert topo_a.angles[0][3] == 1
    # Stiff bent 1-2-3 stays restricted-bending funct=10
    assert topo_a.angles[1][3] == 10
    assert topo_a.angles[1][5] >= reb_min_k(topo_a.angles[1][4])

    topo_d, _ = mod4.boltzmann_invert_dihedrals(topo_a, internal_coords)
    dih_functs = {(int(d[0]), int(d[1]), int(d[2]), int(d[3])): int(d[4]) for d in topo_d.dihedrals}
    # Torsion flanking weak harmonic 0-1-2 must become CBT (funct=11)
    assert dih_functs[(0, 1, 2, 3)] == 11
    # Torsion with stiff ReB 1-2-3 + rigid ring triangle 2-3-4 stays funct=9
    assert dih_functs[(1, 2, 3, 4)] == 9


def test_cgmd_upd_enforces_reb_floor_on_funct10():
    mod6 = _load_pipeline_module("6_cgmd_upd.py", "pipeline_step6_reb_test")
    rng = np.random.default_rng(7)
    # CG narrower than AA -> _k_rescale tries to drop k drastically
    aa_ang = np.clip(rng.normal(150.0, 18.0, size=1000), 80.0, 175.0)
    cg_ang = np.clip(rng.normal(150.0, 4.0, size=1000), 120.0, 170.0)

    topo = SimpleNamespace(
        angles=[
            [0, 1, 2, 10, 150.0, 100.0, ""],
            [1, 2, 3, 1, 150.0, 100.0, ""],
        ],
    )
    aa_ic = {(0, 1, 2, "angle"): aa_ang, (1, 2, 3, "angle"): aa_ang}
    cg_ic = {(0, 1, 2, "angle"): cg_ang, (1, 2, 3, "angle"): cg_ang}

    mod6.update_angles(topo, aa_ic, cg_ic)
    # funct=10 must stay >= reb_min_k(theta0_new)
    th10, k10 = topo.angles[0][4], topo.angles[0][5]
    assert k10 >= reb_min_k(th10) - 1e-6
    # funct=1 is allowed to drop down below ReB floor to match broad AA distribution
    assert topo.angles[1][5] < 25.0
