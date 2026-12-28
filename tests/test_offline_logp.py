"""Unit tests for offline-default logP lookup, added fragments, and canonical fallback."""

from __future__ import annotations

import math

import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from smartini.nonbonded import get_bead_types, smi2alogps


def _fail_network(*args, **kwargs):
    raise AssertionError("Unexpected network call to vcclab.org")


def test_offline_is_default_for_unseen_fragment(monkeypatch):
    monkeypatch.setattr("smartini.nonbonded.requests.session", _fail_network)

    # Unseen fragment falls back locally to Wildman-Crippen with no network call
    df, origin = smi2alogps(True, "CCCCCCC(=O)OCC", 2.0, 1, False, None)
    assert origin == "; Wildman-Crippen (offline)"
    assert df == pytest.approx(2.0 * 0.008314 * 300.0 / math.log10(math.e), rel=1e-6)

    # get_bead_types also defaults to offline mode
    raw = Chem.MolFromSmiles("CCCCCCC(=O)OCC")
    assert raw is not None
    mol = Chem.AddHs(raw)
    AllChem.EmbedMolecule(mol, randomSeed=1)  # type: ignore[attr-defined]
    btypes, _, _, _ = get_bead_types([list(range(10))], mol, [], [])
    assert len(btypes) == 1 and btypes[0] is not None


@pytest.mark.parametrize(
    "frag_smi, expected_df",
    [
        ("P=S", 3.6),
        ("OP=S", 1.7),
        ("C=S", 3.6),
        ("N=C=S", 3.8),
        ("OCO", -3.7),
        ("ClC(Cl)Cl", 8.7),
        ("ncCl", 4.3),
        ("CP(O)(O)=O", -5.1),
    ],
)
def test_added_dat_fragments_resolve_locally(monkeypatch, frag_smi: str, expected_df: float):
    monkeypatch.setattr("smartini.nonbonded.requests.session", _fail_network)
    is_arom = any(ch in frag_smi for ch in ("c", "n", "s"))
    df, origin = smi2alogps(True, frag_smi, 0.0, 1, is_arom, frag_smi if is_arom else None)
    assert df == pytest.approx(expected_df)
    assert origin == ""


@pytest.mark.parametrize(
    "frag_smi, expected_df",
    [
        ("C[P@](O)=O", -5.1),  # stereo-stripped -> C[P](=O)O
        ("O=C(O)C", -3.8),     # non-canonical permutation -> CC(=O)O
        ("C/C=C/C", 13.4),     # stereo-stripped -> CC=CC
    ],
)
def test_canonical_and_stereo_fallback(monkeypatch, frag_smi: str, expected_df: float):
    monkeypatch.setattr("smartini.nonbonded.requests.session", _fail_network)
    df, origin = smi2alogps(True, frag_smi, 0.0, 1, False, None)
    assert df == pytest.approx(expected_df)
    assert origin == ""
