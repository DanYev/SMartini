"""Unit tests for context-aware Martini 3 bead-type assignment.

Verifies that H-capped fragment SMILES collisions in ``logP_smi_extended.dat``
(ethers vs. alcohols, acyclic vs. cyclic ethers, phenols vs. aliphatic alcohols,
carboxylic acids vs. esters/lactones, and ``CC(C)O`` typo regression) are
disambiguated cleanly without requiring network access.
"""

from __future__ import annotations

import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from smartini.nonbonded import (
    resolve_context_delta_f,
    determine_bead_type,
    get_bead_types,
    smi2alogps,
)
from smartini.solver import CG_molecule


def _mol_with_features(smiles: str):
    raw = Chem.MolFromSmiles(smiles)
    assert raw is not None
    mol = Chem.AddHs(raw)
    AllChem.EmbedMolecule(mol, randomSeed=1)  # type: ignore[attr-defined]
    feats = CG_molecule._factory.GetFeaturesForMol(mol)
    hbonda: list[int] = []
    hbondd: list[int] = []
    for feat in feats:
        if feat.GetFamily() == "Acceptor":
            hbonda.extend(i for i in feat.GetAtomIds() if i not in hbonda)
        elif feat.GetFamily() == "Donor":
            hbondd.extend(i for i in feat.GetAtomIds() if i not in hbondd)
    return mol, hbonda, hbondd


@pytest.mark.parametrize(
    "lookup_key, ha, hd, in_ring, all_in_ring, expected_df, expected_type",
    [
        # Acyclic ethers (acceptor-only)
        ("CO", 1, 0, False, False, -1.4, "TN3a"),
        ("OC", 1, 0, False, False, -1.4, "TN3a"),
        ("cO", 1, 0, True, False, -1.4, "TN3a"),
        ("CCO", 1, 0, False, False, 0.2, "SN3a"),
        ("OCC", 1, 0, False, False, 0.2, "SN3a"),
        ("COC", 1, 0, False, False, 0.2, "SN3a"),
        # Cyclic ethers (all atoms in ring, acceptor-only)
        ("CO", 1, 0, True, True, -3.1, "TN5a"),
        ("CCO", 1, 0, True, True, -1.8, "SN6a"),
        ("COC", 1, 0, True, True, -1.8, "SN6a"),
        # Branched isopropyl ether vs. alcohol (regression for CC(C)O = 9.9 typo)
        ("CC(C)O", 1, 0, False, False, 3.8, "N3a"),
        ("CC(C)O", 1, 1, False, False, -2.0, "P2d"),
        # Carboxylic acid vs. acyclic ester vs. cyclic lactone
        ("O=CO", 2, 1, False, False, -5.4, "SP2d"),
        ("OC=O", 2, 1, False, False, -5.4, "SP2d"),
        ("O=CO", 2, 0, False, False, 1.1, "SN4a"),
        ("OC=O", 2, 0, True, False, -1.2, "SN5a"),
        # Phenolic -OH (cO donor)
        ("cO", 1, 1, True, False, -2.8, "TN5d"),
    ],
)
def test_context_delta_f_and_bead_type(
    lookup_key: str,
    ha: int,
    hd: int,
    in_ring: bool,
    all_in_ring: bool,
    expected_df: float,
    expected_type: str,
):
    df = resolve_context_delta_f(
        lookup_key,
        hbond_a=ha,
        hbond_d=hd,
        in_ring=in_ring,
        all_in_ring=all_in_ring,
    )
    assert df == pytest.approx(expected_df)
    smi_frag = "CO" if lookup_key == "cO" else lookup_key
    btype = determine_bead_type(df, 0, ha, hd, in_ring, smi_frag)
    assert btype == expected_type


def test_anisole_vs_phenol_vs_methanol_end_to_end():
    # Anisole: methoxy CO bead is acceptor-only -> TN3a (not TP2a)
    mol, ha, hd = _mol_with_features("COc1ccccc1")
    btypes, _, _, _ = get_bead_types([[0, 1], [2, 3], [4, 5], [6, 7]], mol, ha, hd)
    assert btypes[0] == "TN3a"

    # Phenol: aromatic cO bead is donor+acceptor -> TN5d (not TP2d)
    mol, ha, hd = _mol_with_features("Oc1ccccc1")
    btypes, _, _, _ = get_bead_types([[0, 1], [2, 3], [4, 5, 6]], mol, ha, hd)
    assert btypes[0] == "TN5d"

    # Ethanol: aliphatic CCO donor stays SP2d
    mol, ha, hd = _mol_with_features("CCO")
    btypes, _, _, _ = get_bead_types([[0, 1, 2]], mol, ha, hd)
    assert btypes[0] == "SP2d"

    # THF: cyclic ether CCO -> SN6a (not SP2a)
    mol, ha, hd = _mol_with_features("C1CCOC1")
    btypes, _, _, _ = get_bead_types([[0, 1], [2, 3, 4]], mol, ha, hd)
    assert btypes[1] == "SN6a"


def test_propionic_acid_vs_methyl_acetate_end_to_end():
    # Propionic acid: -COOH bead -> SP2d
    mol, ha, hd = _mol_with_features("CCC(=O)O")
    btypes, _, _, _ = get_bead_types([[0, 1], [2, 3, 4]], mol, ha, hd)
    assert btypes[1] == "SP2d"

    # Methyl acetate: ester -C(=O)O- bead (atoms 1,2,3) -> SN4a
    mol, ha, hd = _mol_with_features("CC(=O)OC")
    btypes, _, _, _ = get_bead_types([[0, 1, 2], [3, 4]], mol, ha, hd)
    assert btypes[1] == "TN3a"


def test_table_fallbacks_avoid_network(monkeypatch):
    def _fail_network(*args, **kwargs):
        raise AssertionError("Unexpected network call to vcclab.org")

    monkeypatch.setattr("smartini.nonbonded.requests.session", _fail_network)

    # Aromatic carbonyl c=O falls back to C=O in table
    df, origin = smi2alogps(True, "C=O", 0.0, 1, True, "c=O")
    assert df == pytest.approx(-2.8)
    assert origin == ""

    # H-capped nitro O=[NH+][O-] falls back to O=[N+][O-] in table
    df, origin = smi2alogps(True, "O=[NH+][O-]", 0.0, 1, False, None)
    assert df == pytest.approx(-1.8)
    assert origin == ""
