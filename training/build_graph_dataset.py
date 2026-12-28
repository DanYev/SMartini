#!/usr/bin/env python
"""Build the AA -> CG graph dataset (training/graph_dataset.pt) with Bemis-Murcko scaffold split.

Reads ``training/beads_dataset.jsonl`` (created by ``training/analyze_beads.py``),
parses each molecule's ``*_initial.itp`` (``; Mapping:``, ``; Ringbeads:``,
``[bonds]``, ``[constraints]``) and ``<MOL_ID>.sdf`` (3D coords for steric burial
features), featurizes both the all-atom and CG graphs using ``bead_gnn.py``, and
saves a single PyTorch bundle with a deterministic scaffold split.

Usage:
    python training/build_graph_dataset.py
    python training/build_graph_dataset.py --workers 8 --val-frac 0.15 --seed 42
"""

from __future__ import annotations

import argparse
import ast
import json
import logging
import multiprocessing as mp
import os
import random
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional

import torch
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
TRAINING_DIR = Path(__file__).resolve().parent
if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))

from bead_gnn import (
    AA_EDGE_DIM,
    ATOM_FEAT_DIM,
    BEAD_DELTA_F_NP,
    BEAD_STATIC_DIM,
    CG_EDGE_DIM,
    NEUTRAL_BEAD_VOCAB,
    featurize_molecule,
)

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s", force=True)
logger = logging.getLogger("training.build_graphs")


def _parse_itp_topology(itp_path: Path) -> tuple[list[list[int]], list[list[int]], list[tuple[int, int, float, int, int, int]]]:
    """Parse ``; Mapping:``, ``; Ringbeads:``, ``[bonds]``, and ``[constraints]`` from an ITP file."""
    aa_mapping: list[list[int]] = []
    ring_beads: list[list[int]] = []
    cg_edges: list[tuple[int, int, float, int, int, int]] = []
    section: Optional[str] = None

    with open(itp_path, "r", encoding="utf-8") as fh:
        for raw in fh:
            ls = raw.strip()
            if ls.startswith("; Mapping:"):
                aa_mapping = ast.literal_eval(ls.split(":", 1)[1].strip())
                continue
            if ls.startswith("; Ringbeads:"):
                ring_beads = ast.literal_eval(ls.split(":", 1)[1].strip())
                continue
            code = raw.split(";", 1)[0].strip()
            if not code or code.startswith("#"):
                continue
            m = re.match(r"^\[\s*([^\]]+?)\s*\]$", code)
            if m:
                section = m.group(1).strip().lower()
                continue
            if section in ("bonds", "constraints"):
                parts = code.split()
                if len(parts) < 4:
                    continue
                try:
                    u = int(parts[0]) - 1
                    v = int(parts[1]) - 1
                    length_nm = float(parts[3])
                except ValueError:
                    continue
                comment = raw.split(";", 1)[1].lower() if ";" in raw else ""
                is_diag = 1 if "ring_diagonal" in comment else 0
                is_bond = 1 if section == "bonds" else 0
                is_constr = 1 if section == "constraints" else 0
                cg_edges.append((u, v, length_nm, is_bond, is_constr, is_diag))
    return aa_mapping, ring_beads, cg_edges


def _compute_scaffold(smiles: str) -> str:
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return smiles
        scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
        if scaf:
            return scaf
        return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)
    except Exception:
        return smiles


def _worker_featurize(item: dict[str, Any]) -> tuple[Optional[dict[str, Any]], Optional[str]]:
    mol_id = str(item.get("mol_id") or "").strip()
    itp_file = item.get("itp_file")
    if not mol_id or not itp_file:
        return None, "missing_metadata"
    itp_path = Path(itp_file)
    if not itp_path.is_file():
        return None, "missing_itp"

    try:
        aa_mapping, ring_beads, cg_edges = _parse_itp_topology(itp_path)
        if not aa_mapping:
            return None, "empty_mapping"

        bead_types = [str(b["bead_type"]).strip() for b in item.get("beads", []) if b.get("bead_type")]
        if not bead_types or len(bead_types) != len(aa_mapping):
            return None, "bead_mapping_mismatch"

        sdf_path = itp_path.parent / f"{mol_id}.sdf"
        mol = None
        if sdf_path.is_file():
            suppl = Chem.SDMolSupplier(str(sdf_path), removeHs=False)
            if suppl and suppl[0] is not None:
                mol = suppl[0]
        smiles = str(item.get("smiles") or "").strip()
        if mol is None and smiles:
            mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None, "rdkit_load_failed"

        feats = featurize_molecule(mol, aa_mapping, bead_types, cg_edges, ring_beads=ring_beads)
        exp_dg = float(item["exp_dg_ow"])
        add_dg = float(item["add_dg"])
        if not (torch.isfinite(feats["atom_x"]).all() and torch.isfinite(feats["bead_static_x"]).all()):
            return None, "non_finite_features"

        # Convert tensors to plain NumPy arrays before returning across multiprocessing pipe
        # (avoids PyTorch file_descriptor shared-memory mmap exhaustion on 15k+ graphs).
        feats_np = {k: v.numpy() for k, v in feats.items()}
        scaffold = _compute_scaffold(smiles)
        graph: dict[str, Any] = {
            **feats_np,
            "mol_id": mol_id,
            "smiles": smiles,
            "scaffold": scaffold,
            "exp_logp": float(item.get("exp_logp") or 0.0),
            "exp_dg": exp_dg,
            "init_add_dg": add_dg,
            "heavy_atoms": int(item.get("heavy_atoms") or feats_np["atom_x"].shape[0]),
            "size_bin": str(item.get("size_bin") or "unknown"),
            "source": str(item.get("source") or "unknown"),
        }
        return graph, None
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"


def _scaffold_split(
    graphs: list[dict[str, Any]],
    val_frac: float,
    seed: int,
) -> tuple[list[int], list[int]]:
    groups: dict[str, list[int]] = defaultdict(list)
    for idx, g in enumerate(graphs):
        groups[g["scaffold"]].append(idx)

    scaf_keys = sorted(groups.keys())
    rng = random.Random(seed)
    rng.shuffle(scaf_keys)

    target_val = int(round(len(graphs) * val_frac))
    val_idx: list[int] = []
    train_idx: list[int] = []
    for k in scaf_keys:
        idxs = groups[k]
        if len(val_idx) < target_val and (len(val_idx) + len(idxs) <= target_val + 10 or len(val_idx) == 0):
            val_idx.extend(idxs)
        else:
            train_idx.extend(idxs)

    train_idx.sort()
    val_idx.sort()
    return train_idx, val_idx


def main() -> None:
    parser = argparse.ArgumentParser(description="Build AA->CG graph dataset (.pt) with Bemis-Murcko scaffold split.")
    parser.add_argument("-w", "--work-dir", type=str, default="training", help="Training dir containing beads_dataset.jsonl (default: training)")
    parser.add_argument("-o", "--out", type=str, default=None, help="Output .pt file path (default: <work-dir>/graph_dataset.pt)")
    parser.add_argument("--val-frac", type=float, default=0.15, help="Validation fraction for scaffold split (default: 0.15)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for scaffold split (default: 42)")
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1), help="Parallel worker processes (default: min(8, nproc))")
    parser.add_argument("--limit", type=int, default=None, help="Optional cap on molecules (for testing)")
    args = parser.parse_args()

    work_dir = Path(args.work_dir)
    if not work_dir.is_absolute():
        work_dir = (REPO_ROOT / work_dir).resolve()
    out_path = Path(args.out) if args.out else (work_dir / "graph_dataset.pt")
    if not out_path.is_absolute():
        out_path = (REPO_ROOT / out_path).resolve()

    jsonl_path = work_dir / "beads_dataset.jsonl"
    if not jsonl_path.is_file():
        logger.error("Missing %s. Run `python training/analyze_beads.py --refresh` first.", jsonl_path)
        sys.exit(1)

    t0 = time.perf_counter()
    items: list[dict[str, Any]] = []
    with open(jsonl_path, "r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            d = json.loads(s)
            if d.get("exp_dg_ow") is None or d.get("add_dg") is None or not d.get("beads"):
                continue
            items.append(d)
    if args.limit is not None and args.limit > 0:
        items = items[:args.limit]

    logger.info("Featurizing %d molecules with %d workers ...", len(items), max(1, args.workers))
    graphs: list[dict[str, Any]] = []
    skip_reasons: dict[str, int] = defaultdict(int)

    if args.workers <= 1:
        results = [_worker_featurize(it) for it in items]
        for g, err in results:
            if g is not None:
                graphs.append(g)
            else:
                skip_reasons[err or "unknown"] += 1
    else:
        with mp.Pool(processes=args.workers) as pool:
            for g, err in pool.imap_unordered(_worker_featurize, items, chunksize=64):
                if g is not None:
                    graphs.append(g)
                else:
                    skip_reasons[err or "unknown"] += 1

    tensor_keys = (
        "atom_x",
        "aa_edge_index",
        "aa_edge_attr",
        "atom_to_bead",
        "bead_ha_counts",
        "init_bead_idx",
        "bead_chem_flags",
        "bead_static_x",
        "cg_edge_index",
        "cg_edge_attr",
    )
    for g in graphs:
        for k in tensor_keys:
            g[k] = torch.from_numpy(g[k])

    graphs.sort(key=lambda g: g["mol_id"])
    train_idx, val_idx = _scaffold_split(graphs, val_frac=args.val_frac, seed=args.seed)

    # Verify zero scaffold leakage
    tr_scaf = {graphs[i]["scaffold"] for i in train_idx}
    va_scaf = {graphs[i]["scaffold"] for i in val_idx}
    assert not (tr_scaf & va_scaf), "Scaffold leakage detected!"

    n_total_beads = sum(int(g["init_bead_idx"].size(0)) for g in graphs)
    n_with_3d = sum(1 for g in graphs if float(g["bead_static_x"][:, -1].max().item()) > 0.0)
    bundle = {
        "graphs": graphs,
        "train_idx": train_idx,
        "val_idx": val_idx,
        "vocab": NEUTRAL_BEAD_VOCAB,
        "bead_delta_f": torch.tensor(BEAD_DELTA_F_NP, dtype=torch.float32),
        "feature_dims": {
            "atom_dim": ATOM_FEAT_DIM,
            "aa_edge_dim": AA_EDGE_DIM,
            "bead_static_dim": BEAD_STATIC_DIM,
            "cg_edge_dim": CG_EDGE_DIM,
        },
        "meta": {
            "n_graphs": len(graphs),
            "n_beads": n_total_beads,
            "n_with_3d_steric": n_with_3d,
            "n_train": len(train_idx),
            "n_val": len(val_idx),
            "n_train_scaffolds": len(tr_scaf),
            "n_val_scaffolds": len(va_scaf),
            "val_frac": args.val_frac,
            "seed": args.seed,
            "source_jsonl": str(jsonl_path),
        },
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.parent / f".{out_path.name}.{os.getpid()}.tmp"
    torch.save(bundle, tmp_path)
    os.replace(tmp_path, out_path)

    dt = time.perf_counter() - t0
    logger.info("Saved %d graphs (%d beads, %d with 3D steric) -> %s in %.1fs", len(graphs), n_total_beads, n_with_3d, out_path, dt)
    logger.info("Scaffold split: train=%d (%d scaffolds) | val=%d (%d scaffolds) | overlap=0", len(train_idx), len(tr_scaf), len(val_idx), len(va_scaf))
    if skip_reasons:
        logger.info("Skipped %d molecules: %s", sum(skip_reasons.values()), dict(sorted(skip_reasons.items(), key=lambda kv: -kv[1])[:10]))


if __name__ == "__main__":
    main()
