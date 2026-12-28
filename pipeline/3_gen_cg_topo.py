import argparse
import os
import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)


def _parse_cli_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate initial Martini 3 CG topology with optional GNN bead refinement."
    )
    parser.add_argument("molname", nargs="?", default=None, help="Molecule name (or set SM_MOLNAME)")
    parser.add_argument(
        "--gnn",
        type=str,
        default=None,
        help="Optional GNN bead optimizer: none | <model_name> (in smartini/gnn_models/) | <path/to/best_model.pt>",
    )
    parser.add_argument(
        "--gnn-max-step",
        type=int,
        default=None,
        help="Override polarity-ladder max_step for the chosen GNN model",
    )
    parser.add_argument(
        "--list-gnns",
        action="store_true",
        help="List available trained GNN models and exit",
    )
    args, _ = parser.parse_known_args()
    return args


if __name__ == "__main__":
    _cli = _parse_cli_args()
    if _cli.list_gnns:
        from smartini.bead_gnn import list_available_models

        models = list_available_models()
        if not models:
            print("No trained bead-optimizer GNN checkpoints found in smartini/gnn_models/ or smartini/cgmd_params/.")
        else:
            print("Available bead-optimizer GNN models:")
            for m in models:
                mae_s = f"{m['best_val_mae']:.2f} kJ/mol" if isinstance(m["best_val_mae"], (int, float)) else "n/a"
                print(f"  - {m['name']:20s} | head={m['head']:8s} | max_step={m['max_step']} | val_MAE={mae_s} | {m['path']}")
        sys.exit(0)
    if _cli.molname:
        os.environ.setdefault("SM_MOLNAME", _cli.molname)
    if _cli.gnn is not None:
        os.environ["SM_BEAD_GNN_MODEL"] = _cli.gnn
    if _cli.gnn_max_step is not None:
        os.environ["SM_BEAD_GNN_MAX_STEP"] = str(_cli.gnn_max_step)
else:
    _cli = None
    # Allow importing after setting SM_MOLNAME externally
    if len(sys.argv) > 1 and not sys.argv[1].startswith("-"):
        os.environ.setdefault("SM_MOLNAME", sys.argv[1])

import logging
import smartini

from rdkit import Chem
from rdkit.Chem import AllChem
from smartini.config import CFG
from smartini.io import ensure_ligand_sdf

logger = logging.getLogger("smartini")
smartini.setup_logging(level=logging.INFO)


def gen_aa_molecule(molname, from_file=None, from_smiles=None, use_openff=True):
    mol = None
    raw_mol = None
    if from_file is not None:
        logger.info("Reading molecule from file: %s", from_file)
        if not use_openff:
            cand = Chem.SDMolSupplier(str(from_file), removeHs=False)[0]
            if cand is not None and cand.GetNumConformers() > 0:
                if cand.GetNumAtoms() == cand.GetNumHeavyAtoms():
                    cand = Chem.AddHs(cand, addCoords=True)
                molecule = Chem.Mol(cand)
                Chem.SanitizeMol(molecule)
                raw_mol = Chem.Mol(molecule)
                logger.info("Generated molecule with %d atoms (RDKit fast path)", molecule.GetNumAtoms())
                return molecule, raw_mol
        from openff.toolkit import Molecule

        loaded = Molecule.from_file(str(from_file), allow_undefined_stereo=True)
        mol = loaded[0] if isinstance(loaded, list) else loaded
    elif from_smiles is not None:
        logger.info("Generating molecule from SMILES: %s", from_smiles)
        from openff.toolkit import Molecule

        mol = Molecule.from_smiles(from_smiles, allow_undefined_stereo=True)
        mol.generate_conformers(n_conformers=1)
    else:
        raise ValueError("Must provide either from_file or from_smiles")
    molecule = mol.to_rdkit()
    raw_mol = mol.to_rdkit()
    Chem.SanitizeMol(molecule)
    if molecule.GetNumAtoms() == molecule.GetNumHeavyAtoms():
        molecule = Chem.AddHs(molecule, addCoords=molecule.GetNumConformers() > 0)
    if molecule.GetNumConformers() == 0:
        AllChem.EmbedMolecule(molecule, randomSeed=1, useRandomCoords=True)  # Set Seed for random coordinate generation = 1.
        AllChem.UFFOptimizeMolecule(molecule)
    logger.info("Generated molecule with %d atoms", mol.n_atoms)
    return molecule, raw_mol


if __name__ == "__main__":
    molname = CFG.molname
    n_beads = CFG.n_beads
    wdir = CFG.wdir
    mol_dir = CFG.mol_dir
    mol_dir.mkdir(parents=True, exist_ok=True)

    ligand_sdf = ensure_ligand_sdf(wdir, molname, smiles=CFG.smiles)
    mol, raw_mol = gen_aa_molecule(molname, from_file=ligand_sdf, use_openff=(not bool(CFG.smiles)))
    smiles = Chem.MolToSmiles(mol, isomericSmiles=False)
    Chem.MolToPDBFile(raw_mol, str(mol_dir / f"{molname}_aa.pdb"))
    
    # Generate the CG molecule
    cg_mol = smartini.solver.CG_molecule(mol, smiles, molname, 
        specify_beads=CFG.specify_beads,
        use_vsites=CFG.use_vsites,
        symmetrize_rings=CFG.symmetrize_rings,
        min_beads=n_beads, 
        max_beads=n_beads, 
        logp_file_name=CFG.logp_file or "logP_smi_extended.dat",
        allow_web=CFG.allow_web,
        bead_gnn_model=CFG.bead_gnn_model,
        bead_gnn_max_step=CFG.bead_gnn_max_step,
        raw_molecule=raw_mol)
    cg_mol.process()
    
    # Write .itp file
    itp_path = mol_dir / f"{molname}_initial.itp"
    cg_mol.to_itp(itp_path)  
    logging.info(f"Wrote: {itp_path}")

    # Save CG structure (.pdb)
    pdb_path = mol_dir / f"{molname}.pdb"
    cg_mol.to_pdb(str(pdb_path))
    logging.info(f"Wrote: {pdb_path}")

    # Make .map file
    map_path = mol_dir / f"{molname}.map"
    cg_mol.output_map(str(map_path))
    logging.info(f"Wrote: {map_path}")