"""Unit tests for post-assignment GNN bead refinement and named model selection."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from rdkit import Chem
from rdkit.Chem import AllChem

from smartini.bead_gnn import (
    AA_EDGE_DIM,
    ATOM_FEAT_DIM,
    BEAD_STATIC_DIM,
    BEAD_TO_IDX,
    CG_EDGE_DIM,
    NEUTRAL_BEAD_VOCAB,
    BeadOptimizerGNN,
    audit_predictions_constraints,
    bead_family,
    is_gnn_enabled,
    resolve_model_path,
)
from smartini.solver import CG_molecule


def _make_dummy_checkpoint(path: Path, shift_bead: str, head_type: str = "discrete", max_step: int = 4) -> Path:
    """Save a deterministic GNN checkpoint that actively favors ``shift_bead`` when valid."""
    model = BeadOptimizerGNN(
        hidden_dim=16,
        aa_layers=1,
        cg_layers=1,
        dropout=0.0,
        head_type=head_type,
    )
    with torch.no_grad():
        if head_type == "discrete":
            model.head[-1].bias[BEAD_TO_IDX[shift_bead]] = 20.0
        else:
            model.head[-1].bias.fill_(-1.0)

    ckpt = {
        "state_dict": model.state_dict(),
        "args": {
            "head": head_type,
            "max_step": max_step,
            "allow_hal_to_cn": False,
            "hidden_dim": 16,
            "aa_layers": 1,
            "cg_layers": 1,
            "dropout": 0.0,
            "max_delta": 12.0,
            "tau_end": 0.15,
        },
        "feature_dims": {
            "atom_dim": ATOM_FEAT_DIM,
            "aa_edge_dim": AA_EDGE_DIM,
            "bead_static_dim": BEAD_STATIC_DIM,
            "cg_edge_dim": CG_EDGE_DIM,
        },
        "vocab": NEUTRAL_BEAD_VOCAB,
        "best_val_mae": 1.23,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, path)
    return path


def _build_mol(smiles: str) -> Chem.Mol:
    mol = Chem.MolFromSmiles(smiles)
    assert mol is not None
    mol = Chem.AddHs(mol)
    AllChem.EmbedMolecule(mol, randomSeed=1, useRandomCoords=True)  # type: ignore[attr-defined]
    return mol


def test_is_gnn_enabled_and_resolve_model_path(tmp_path: Path):
    for val in (None, "", "none", "None", "off", "false", "null"):
        assert not is_gnn_enabled(val)
    assert is_gnn_enabled("delta_s4")

    ckpt = _make_dummy_checkpoint(tmp_path / "my_model" / "best_model.pt", "TC6")
    assert resolve_model_path(ckpt) == ckpt.resolve()
    assert resolve_model_path(ckpt.parent) == ckpt.resolve()

    with pytest.raises(FileNotFoundError):
        resolve_model_path("nonexistent_model_xyz_999")


def test_cg_molecule_gnn_refinement_discrete_and_constraints(tmp_path: Path):
    # Pentane/hexane chain: pure hydrocarbon beads (TC3/SC3) -> shifted to TC6 (same T/0/C family)
    smiles = "CCCCCC"
    mol = _build_mol(smiles)

    cg_init = CG_molecule(mol, smiles, "HEX", use_vsites=False, allow_web=False, bead_gnn_model="none", raw_molecule=mol)
    cg_init.process()
    init_types = list(cg_init.topology.types[: cg_init.topology.nbeads])
    assert cg_init.bead_gnn_model is None
    assert "gnn(" not in cg_init.to_itp()

    ckpt = _make_dummy_checkpoint(tmp_path / "disc_tc6" / "best_model.pt", "TC6", head_type="discrete", max_step=4)
    cg_opt = CG_molecule(mol, smiles, "HEX", use_vsites=False, allow_web=False, bead_gnn_model=str(ckpt), raw_molecule=mol)
    cg_opt.process()
    opt_types = list(cg_opt.topology.types[: cg_opt.topology.nbeads])

    # Every changed bead keeps exact size (T/S/R), H-bond mode, and C class
    for old_bt, new_bt in zip(init_types, opt_types):
        assert bead_family(old_bt) == bead_family(new_bt)
    assert any(old != new for old, new in zip(init_types, opt_types))

    itp_text = cg_opt.to_itp()
    assert "gnn(" in itp_text

    # Write ITP / PDB / MAP and confirm consistency
    itp_path = tmp_path / "HEX_initial.itp"
    pdb_path = tmp_path / "HEX.pdb"
    map_path = tmp_path / "HEX.map"
    cg_opt.to_itp(itp_path)
    cg_opt.to_pdb(str(pdb_path))
    cg_opt.output_map(str(map_path))
    assert itp_path.is_file() and pdb_path.is_file() and map_path.is_file()
    map_txt = map_path.read_text(encoding="utf-8")
    for bname in cg_opt.bead_names:
        assert bname in map_txt


def test_charged_bead_skips_gnn_gracefully(tmp_path: Path):
    # Acetate anion contains a charged bead outside the neutral vocabulary
    smiles = "CC(=O)[O-]"
    mol = _build_mol(smiles)
    ckpt = _make_dummy_checkpoint(tmp_path / "disc_skip" / "best_model.pt", "TC6", head_type="discrete")

    cg_init = CG_molecule(mol, smiles, "ACE", use_vsites=False, allow_web=False, raw_molecule=mol)
    cg_init.process()
    cg_opt = CG_molecule(mol, smiles, "ACE", use_vsites=False, allow_web=False, bead_gnn_model=str(ckpt), raw_molecule=mol)
    cg_opt.process()

    assert cg_opt.topology.types[: cg_opt.topology.nbeads] == cg_init.topology.types[: cg_init.topology.nbeads]
    assert "gnn(" not in cg_opt.to_itp()
