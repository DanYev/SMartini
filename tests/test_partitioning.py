from pathlib import Path

from rdkit import Chem

from smartini import partitioning
from smartini.partitioning import _bead_is_connected, _get_ha_graph


def test_bead_is_connected_rejects_ring_plus_isolated_atom():
    # Triangle (0-1-2) has 3 bonds; adding isolated atom 3 gives 3 bonds == 4 - 1,
    # which the old edge-count heuristic falsely accepted as connected.
    adj = [
        {1, 2},
        {0, 2},
        {0, 1},
        set(),
        {5},
        {4},
    ]
    assert _bead_is_connected([0, 1, 2], adj) is True
    assert _bead_is_connected([4, 5], adj) is True
    assert _bead_is_connected([0, 1, 2, 3], adj) is False
    assert _bead_is_connected([0, 4], adj) is False


def test_generate_mappings_anp_all_beads_connected():
    sdf_path = Path("local/systems/ANP/ANP.sdf")
    mol = Chem.SDMolSupplier(str(sdf_path), removeHs=False)[0]
    assert mol is not None

    atoms, _ = _get_ha_graph(mol)
    ha_adj = [{n.GetIdx() for n in a.GetNeighbors() if n.GetAtomicNum() > 1} for a in atoms]

    mappings = partitioning.generate_mappings(mol)
    assert len(mappings) > 0
    for mapping in mappings:
        for bead in mapping:
            assert _bead_is_connected(bead, ha_adj), f"Disconnected bead {bead} in {mapping}"


def test_generate_mappings_tiny_acyclic_molecules():
    methanol = Chem.AddHs(Chem.MolFromSmiles("CO"))
    assert partitioning.generate_mappings(methanol) == [[[0, 1]]]

    methane = Chem.AddHs(Chem.MolFromSmiles("C"))
    assert partitioning.generate_mappings(methane) == [[[0]]]
