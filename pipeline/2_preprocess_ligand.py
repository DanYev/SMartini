"""Preprocess ligand SDF/SMILES and write chemical & ring summary (``info.txt``).

Pipeline (step 2):
- Ensures ``<wdir>/<MOLNAME>.sdf`` exists (generating 3D SDF from ``CFG.smiles`` if needed).
- Writes chemical descriptors and 1-based ring atom lists to ``<wdir>/info.txt``
  for optional ``symmetrize_rings`` configuration prior to CG topology generation.

Usage:
    python pipeline/2_preprocess_ligand.py [MOLNAME]
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

# Allow `python pipeline/2_preprocess_ligand.py <MOLNAME>` in addition to SM_MOLNAME.
if len(sys.argv) > 1 and not sys.argv[1].startswith("-"):
    os.environ.setdefault("SM_MOLNAME", sys.argv[1])

from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors

import smartini
from smartini.config import CFG
from smartini.io import ensure_ligand_sdf
from smartini.partitioning import get_canonical_atom_rings

logger = logging.getLogger(__name__)
smartini.setup_logging(level=logging.INFO)


def print_ligand_info(sdf_path: Path, ligand_name: str) -> None:
    """Print chemical information about the ligand to screen and ``info.txt``."""
    mol = Chem.SDMolSupplier(str(sdf_path), removeHs=False)[0]
    if mol is None:
        logger.error("RDKit could not read ligand from %s", sdf_path)
        return

    mol = Chem.AddHs(mol) if mol.GetNumAtoms() == mol.GetNumHeavyAtoms() else mol

    formula = rdMolDescriptors.CalcMolFormula(mol)
    mw = Descriptors.MolWt(mol)  # type: ignore[attr-defined]
    num_atoms = mol.GetNumAtoms()
    num_heavy = mol.GetNumHeavyAtoms()
    num_rot_bonds = rdMolDescriptors.CalcNumRotatableBonds(mol)
    num_hbd = rdMolDescriptors.CalcNumHBD(mol)
    num_hba = rdMolDescriptors.CalcNumHBA(mol)
    logp = Descriptors.MolLogP(mol)  # type: ignore[attr-defined]
    tpsa = rdMolDescriptors.CalcTPSA(mol)
    charge = Chem.GetFormalCharge(mol)

    rings = get_canonical_atom_rings(mol)
    ring_lines: list[str] = []
    for i, ring in enumerate(rings, start=1):
        atoms_str = ", ".join(str(idx + 1) for idx in ring)
        ring_lines.append(f"  Ring {i}: atoms {atoms_str}  (size={len(ring)})")

    lines = [
        "=" * 60,
        f"  Ligand Information: {ligand_name}",
        "=" * 60,
        f"  Source file      : {sdf_path}",
        f"  Molecular formula: {formula}",
        f"  Molecular weight : {mw:.3f} Da",
        f"  Formal charge    : {charge}",
        f"  Total atoms      : {num_atoms}",
        f"  Heavy atoms      : {num_heavy}",
        f"  Rotatable bonds  : {num_rot_bonds}",
        f"  H-bond donors    : {num_hbd}",
        f"  H-bond acceptors : {num_hba}",
        f"  logP             : {logp:.3f}",
        f"  TPSA             : {tpsa:.2f} Å²",
        f"  Number of rings  : {len(rings)}",
        "-" * 60,
    ]
    if ring_lines:
        lines.append("  Ring atom lists (1-based indices):")
        lines.extend(ring_lines)
    else:
        lines.append("  (no rings detected)")
    lines.append("=" * 60)

    output = "\n".join(lines)
    logger.info("Ligand info for %s:\n%s", ligand_name, output)

    info_path = sdf_path.parent / "info.txt"
    with open(info_path, "w", encoding="utf-8") as fh:
        fh.write(output)
        fh.write("\n")
    logger.info("Ligand info written to %s", info_path)


def preprocess_ligand() -> None:
    """Ensure ligand SDF exists and write chemical/ring summary to ``info.txt``."""
    ligand_name = CFG.molname
    wdir = CFG.wdir
    wdir.mkdir(parents=True, exist_ok=True)
    logger.info("Preprocessing ligand '%s' in %s", ligand_name, wdir)
    input_file = ensure_ligand_sdf(wdir, ligand_name, smiles=CFG.smiles)
    logger.info("Reading ligand file: %s", input_file)
    print_ligand_info(input_file, ligand_name)


if __name__ == "__main__":
    preprocess_ligand()
