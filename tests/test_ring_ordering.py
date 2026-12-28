"""Regression tests for RDKit-version-independent ring ordering and degree fallback."""

from __future__ import annotations

from types import SimpleNamespace

from rdkit import Chem

from itp_utils import REFS_DIR
from smartini import partitioning
from smartini.config import CFG


def _mock_mol_with_rings(rings):
    return SimpleNamespace(
        GetRingInfo=lambda: SimpleNamespace(AtomRings=lambda: rings)
    )


def test_get_canonical_atom_rings_is_invariant_to_rdkit_order():
    """Macrocycle must stay at index 0 even if RDKit returns 5-rings first."""
    macrocycle = (1, 16, 15, 19, 2, 24, 23, 27, 3, 32, 31, 35, 0, 5, 4, 8)
    cyclopentanone = (37, 34, 35, 0, 39)
    pyrrole_a = (4, 5, 6, 7, 8)
    pyrrole_b = (15, 16, 17, 18, 19)
    pyrrole_c = (23, 24, 25, 26, 27)
    pyrrole_d = (31, 32, 33, 34, 35)

    order_old_rdkit = (macrocycle, pyrrole_a, pyrrole_b, pyrrole_c, pyrrole_d, cyclopentanone)
    order_new_rdkit = (cyclopentanone, pyrrole_a, pyrrole_b, pyrrole_c, pyrrole_d, macrocycle)

    canon_old = partitioning.get_canonical_atom_rings(_mock_mol_with_rings(order_old_rdkit))
    canon_new = partitioning.get_canonical_atom_rings(_mock_mol_with_rings(order_new_rdkit))

    assert canon_old == canon_new
    assert canon_new[0][0] == min(macrocycle)
    assert set(canon_new[0]) == set(macrocycle)


def test_get_canonical_atom_rings_is_invariant_to_rotation_and_direction():
    """Cyclic rotations and reversals of a ring must yield the same tuple."""
    ring = (4, 5, 6, 7, 8)
    variants = [
        ring,
        (6, 7, 8, 4, 5),      # rotated forward
        tuple(reversed(ring)),  # reversed
        (5, 4, 8, 7, 6),      # rotated reverse
    ]
    results = [
        partitioning.get_canonical_atom_rings(_mock_mol_with_rings((v,)))[0]
        for v in variants
    ]
    assert all(res == (4, 5, 6, 7, 8) for res in results)


def test_map_fragment_degree_fallback_only_returns_complete_mappings(monkeypatch):
    """Degree fallback must never return truncated mappings missing fragment atoms."""
    mol = Chem.SDMolSupplier(str(REFS_DIR / "CLA" / "CLA.sdf"), removeHs=False)[0]
    assert mol is not None
    atoms, bonds = partitioning._get_ha_graph(mol)
    fragments, _, _, shared_atoms, initial_rings = partitioning.split_into_fragments(mol)
    bonds = partitioning._remove_shared_atoms_from_bonds(bonds, shared_atoms)

    # Force symmetrization on the 5-membered ring (37, 34, 35, 0, 39) so both
    # fragments 0 and 1 have 0 normal mappings and hit find_mappings_from_degree.
    ring_idx = next(i for i, r in enumerate(initial_rings) if set(r) == {0, 34, 35, 37, 39})
    monkeypatch.setattr(CFG, "symmetrize_rings", [ring_idx])

    for frag in fragments[:2]:
        mappings = partitioning.map_fragment(frag, atoms, bonds, initial_rings)
        assert mappings, f"Expected fallback mappings for fragment {frag}"
        frag_set = set(frag)
        for mapping in mappings:
            covered = partitioning.flat_set(mapping)
            assert covered == frag_set, (
                f"Fallback mapping {mapping} covers {covered}, expected {frag_set}"
            )
            assert all(len(bead) >= 2 for bead in mapping)
