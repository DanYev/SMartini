#!/usr/bin/env python
"""Step 1: Coarse-grain test-set compounds with SMartini.

Reads compounds from ``datasets/test_set/test_set.csv`` (supporting both
``smiles`` and ``sdf`` inputs), generates Martini 3 CG topologies and
structures in ``<work_dir>/molecules/<MOL_ID>/``, and writes a summary table
``<work_dir>/cg_summary.csv``.

Usage:
    conda activate smartini
    python free_energy/1_cg_molecules.py [--subset smiles_sized|sdf_random] [--mols SMI001 SDF001] [--limit N]
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import shutil
import sys
import traceback
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import smartini
from openff.toolkit import Molecule
from rdkit import Chem
from rdkit.Chem import AllChem
from smartini.io import ensure_ligand_sdf

from free_energy.fe_config import FEConfig, load_config, load_test_set, parse_itp_info

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s", force=True)
logger = logging.getLogger("fe.cg")


def _prepare_rdkit_mols(sdf_path: Path) -> tuple[Chem.Mol, Chem.Mol]:
    """Load an SDF via OpenFF + RDKit, matching pipeline/1_gen_cg_topo.py."""
    loaded = Molecule.from_file(str(sdf_path), allow_undefined_stereo=True)
    off_mol = loaded[0] if isinstance(loaded, list) else loaded
    raw_mol = off_mol.to_rdkit()
    molecule = Chem.Mol(raw_mol)
    Chem.SanitizeMol(molecule)
    if molecule.GetNumAtoms() == molecule.GetNumHeavyAtoms():
        molecule = Chem.AddHs(molecule)
    # Re-embed only if missing conformer; otherwise preserve existing 3D coordinates
    if molecule.GetNumConformers() == 0:
        AllChem.EmbedMolecule(molecule, randomSeed=1, useRandomCoords=True)
        AllChem.UFFOptimizeMolecule(molecule)
    return molecule, raw_mol


def coarse_grain_one(row: dict[str, str], cfg: FEConfig, force: bool = False) -> dict[str, Any]:
    mol_id = row["mol_id"]
    mol_dir = cfg.molecules_dir / mol_id
    mol_dir.mkdir(parents=True, exist_ok=True)

    itp_refined = mol_dir / f"{mol_id}.itp"
    itp_initial = mol_dir / f"{mol_id}_initial.itp"
    pdb_path = mol_dir / f"{mol_id}.pdb"
    meta_path = mol_dir / "cg_meta.json"

    if not force and (itp_refined.exists() or itp_initial.exists()) and pdb_path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        logger.info("[%s] Using existing CG topology (%d beads)", mol_id, meta.get("n_beads", -1))
        return meta

    # Resolve input SDF (copy provided SDF or build 3D SDF from SMILES)
    target_sdf = mol_dir / f"{mol_id}.sdf"
    input_type = row.get("input_type", "smiles").strip().lower()
    if input_type == "sdf" and row.get("sdf_path"):
        src_sdf = Path(row["sdf_path"])
        if not src_sdf.is_absolute():
            src_sdf = (cfg.test_set_csv.parent / src_sdf).resolve()
        if not src_sdf.exists():
            raise FileNotFoundError(f"SDF not found for {mol_id}: {src_sdf}")
        shutil.copy2(src_sdf, target_sdf)
        ligand_sdf = target_sdf
    else:
        smiles = row["smiles"].strip()
        if force and target_sdf.exists():
            target_sdf.unlink()
        ligand_sdf = ensure_ligand_sdf(mol_dir, mol_id, smiles=smiles, random_seed=1)

    mol, raw_mol = _prepare_rdkit_mols(ligand_sdf)
    smiles_no_iso = Chem.MolToSmiles(mol, isomericSmiles=False)
    Chem.MolToPDBFile(raw_mol, str(mol_dir / f"{mol_id}_aa.pdb"))

    cg_mol = smartini.solver.CG_molecule(
        mol,
        smiles_no_iso,
        mol_id,
        use_vsites=cfg.use_vsites,
        logp_file_name=cfg.logp_file,
        raw_molecule=raw_mol,
    )
    cg_mol.process()

    cg_mol.to_itp(itp_initial)
    cg_mol.to_pdb(str(pdb_path))
    cg_mol.output_map(str(mol_dir / f"{mol_id}.map"))

    info = parse_itp_info(itp_initial)
    meta = {
        "mol_id": mol_id,
        "subset": row.get("subset", ""),
        "input_type": input_type,
        "smiles": row.get("smiles", ""),
        "exp_logp": float(row["exp_logp"]),
        "heavy_atoms": int(row["heavy_atoms"]),
        "size_bin": row.get("size_bin", ""),
        "status": "ok",
        "itp_file": str(itp_initial),
        "pdb_file": str(pdb_path),
        "moltype": info["moltype"],
        "n_beads": info["n_beads"],
        "bead_types": " ".join(info["bead_types"]),
        "total_charge": info["total_charge"],
        "error": "",
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    logger.info(
        "[%s] CG ok: %d heavy atoms -> %d beads (%s)",
        mol_id, meta["heavy_atoms"], meta["n_beads"], meta["bead_types"],
    )
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Coarse-grain test-set compounds using SMartini.")
    parser.add_argument("--config", type=str, default=None, help="Path to free_energy config.yaml")
    parser.add_argument("--subset", type=str, default=None, choices=["smiles_sized", "sdf_random"])
    parser.add_argument("--mols", nargs="+", default=None, help="Specific mol_id list (e.g. SMI001 SDF001)")
    parser.add_argument("--limit", type=int, default=None, help="Max compounds to process")
    parser.add_argument("--force", action="store_true", help="Regenerate CG topologies even if present")
    args = parser.parse_args()

    cfg = load_config(args.config)
    rows = load_test_set(cfg.test_set_csv, subset=args.subset, mol_ids=args.mols, limit=args.limit)
    if not rows:
        logger.error("No compounds matched selection in %s", cfg.test_set_csv)
        sys.exit(1)

    results: list[dict[str, Any]] = []
    n_ok = 0
    for row in rows:
        mol_id = row["mol_id"]
        try:
            meta = coarse_grain_one(row, cfg, force=args.force)
            n_ok += 1
        except Exception as exc:
            logger.error("[%s] CG failed: %s", mol_id, exc)
            logger.debug(traceback.format_exc())
            meta = {
                "mol_id": mol_id,
                "subset": row.get("subset", ""),
                "input_type": row.get("input_type", ""),
                "smiles": row.get("smiles", ""),
                "exp_logp": row.get("exp_logp", ""),
                "heavy_atoms": row.get("heavy_atoms", ""),
                "size_bin": row.get("size_bin", ""),
                "status": "failed",
                "itp_file": "",
                "pdb_file": "",
                "moltype": "",
                "n_beads": 0,
                "bead_types": "",
                "total_charge": "",
                "error": str(exc),
            }
            fail_dir = cfg.molecules_dir / mol_id
            fail_dir.mkdir(parents=True, exist_ok=True)
            (fail_dir / "cg_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        results.append(meta)

    cfg.work_dir.mkdir(parents=True, exist_ok=True)
    summary_csv = cfg.work_dir / "cg_summary.csv"
    fieldnames = [
        "mol_id", "subset", "input_type", "smiles", "exp_logp", "heavy_atoms",
        "size_bin", "status", "moltype", "n_beads", "bead_types", "total_charge",
        "itp_file", "pdb_file", "error",
    ]
    with open(summary_csv, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            writer.writerow({k: r.get(k, "") for k in fieldnames})

    logger.info("Finished CG generation: %d/%d succeeded. Summary -> %s", n_ok, len(results), summary_csv)


if __name__ == "__main__":
    main()
