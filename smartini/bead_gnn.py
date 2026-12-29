"""Pure-PyTorch Hierarchical AA -> CG GNN for Martini 3 Bead-Type Optimization.

Implements:
  - Neutral Martini 3 bead vocabulary (138 types from ``smartini.nonbonded``)
  - Hard chemical & steric validity masks:
      1. Size lock (``T`` / ``S`` / ``R``) — preserves bead volume & SASA
      2. H-bond character lock (``0`` / ``a`` / ``d``)
      3. Elemental class constraints:
           - Pure hydrocarbon (``C``-only): strictly ``C`` class
           - Halogen-containing (``F/Cl/Br/I``): strictly ``X`` class (or
             optionally ``X + C/N`` when ``allow_hal_to_cn=True`` and mixed
             with ``N/O/S/P``)
           - Heteroatom-bearing (``N/O/S/P``): same ``(size, hbond_mode)``
             non-halogen types
      4. Ring-only ``TC5`` rule (matches ``smartini/nonbonded.py``)
      5. Polarity-ladder step limit (``max_step`` rungs along ΔG_M3 ordering)
  - RDKit heavy-atom + 3D steric burial/exposure + CG topology featurization
  - Variable-size graph collation (no ``torch_geometric`` dependency)
  - ``BeadOptimizerGNN`` with ``discrete`` (Straight-Through Softmax) and
    ``delta`` (bounded continuous shift + nearest-valid-bead snap) heads.
  - Cached inference helpers (``resolve_model_path``, ``load_bead_gnn``,
    ``refine_bead_types``) used by ``CG_molecule.process()`` when enabled.
"""

from __future__ import annotations

import logging
import math
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
try:
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors
except ImportError:
    Chem = rdMolDescriptors = None  # type: ignore[assignment]

from .nonbonded import read_delta_f_types

logger = logging.getLogger(__name__)

# =============================================================================
# 1. Martini 3 Neutral Bead Vocabulary & Chemical/Steric Validity Masks
# =============================================================================

_RAW_DELTA_F = read_delta_f_types()
NEUTRAL_BEAD_VOCAB: list[str] = sorted(
    k for k in _RAW_DELTA_F.keys()
    if "Q" not in k and k.strip() not in ("D", "SD", "TD")
)
BEAD_TO_IDX: dict[str, int] = {b: i for i, b in enumerate(NEUTRAL_BEAD_VOCAB)}
IDX_TO_BEAD: list[str] = list(NEUTRAL_BEAD_VOCAB)
NUM_BEAD_TYPES: int = len(NEUTRAL_BEAD_VOCAB)
BEAD_DELTA_F_NP: np.ndarray = np.asarray(
    [_RAW_DELTA_F[b] for b in NEUTRAL_BEAD_VOCAB], dtype=np.float32
)

ALLOWED_ELEMENTS = [6, 7, 8, 9, 15, 16, 17, 35, 53]  # C, N, O, F, P, S, Cl, Br, I
HALOGEN_NUMS = {9, 17, 35, 53}
HETERO_NUMS = {7, 8, 15, 16}

HYBRIDIZATIONS = (
    [
        Chem.rdchem.HybridizationType.SP,
        Chem.rdchem.HybridizationType.SP2,
        Chem.rdchem.HybridizationType.SP3,
        Chem.rdchem.HybridizationType.SP3D,
        Chem.rdchem.HybridizationType.SP3D2,
    ]
    if Chem is not None
    else []
)

ATOM_FEAT_DIM = 36
AA_EDGE_DIM = 7
BEAD_STATIC_DIM = 16
CG_EDGE_DIM = 4


def bead_family(btype: str) -> tuple[str, str, str]:
    """Return ``(size, cls, hbond_mode)`` for a neutral Martini 3 bead type.

    - ``size``: ``'T'``, ``'S'``, or ``'R'``
    - ``cls``: ``'C'``, ``'N'``, ``'P'``, or ``'X'``
    - ``hbond_mode``: ``'0'``, ``'a'``, or ``'d'``
    """
    s = btype.strip()
    if s.startswith("T") and len(s) >= 2:
        size, rest = "T", s[1:]
    elif s.startswith("S") and len(s) >= 2:
        size, rest = "S", s[1:]
    else:
        size, rest = "R", s
    cls = rest[0]
    if rest.endswith("a"):
        hb = "a"
    elif rest.endswith("d"):
        hb = "d"
    else:
        hb = "0"
    return size, cls, hb


@lru_cache(maxsize=4096)
def build_bead_valid_mask_tuple(
    init_idx: int,
    in_ring: bool,
    is_pure_hc: bool,
    has_hetero: bool,
    has_hal: bool,
    max_step: int = 4,
    allow_hal_to_cn: bool = False,
) -> tuple[bool, ...]:
    """Return length-138 boolean tuple of chemically/sterically valid target types."""
    init_bt = IDX_TO_BEAD[init_idx]
    init_sz, init_cls, init_hb = bead_family(init_bt)

    candidates: list[int] = []
    for j, bt in enumerate(NEUTRAL_BEAD_VOCAB):
        sz, cls, hb = bead_family(bt)
        # 1. Hard steric lock: bead size (T/S/R)
        if sz != init_sz:
            continue
        # 2. Hard H-bond character lock (0/a/d)
        if hb != init_hb:
            continue
        # 3. Ring-only TC5 rule (matches smartini/nonbonded.py)
        if bt == "TC5" and not in_ring and bt != init_bt:
            continue
        # 4. Elemental class constraints
        if is_pure_hc:
            if cls != "C":
                continue
        elif has_hal:
            if allow_hal_to_cn and has_hetero:
                if cls not in ("X", "C", "N"):
                    continue
            else:
                if cls != "X":
                    continue
        elif has_hetero:
            if cls == "X":
                continue
        else:
            # Fallback if flags are ambiguous: lock to init class
            if cls != init_cls:
                continue
        candidates.append(j)

    if init_idx not in candidates:
        candidates.append(init_idx)

    # 5. Polarity-ladder step constraint (ordered monotonically by ΔG_M3)
    if max_step > 0 and len(candidates) > 1:
        candidates.sort(key=lambda j: (float(BEAD_DELTA_F_NP[j]), j))
        pos = candidates.index(init_idx)
        lo = max(0, pos - max_step)
        hi = min(len(candidates), pos + max_step + 1)
        candidates = candidates[lo:hi]

    mask = [False] * NUM_BEAD_TYPES
    for j in candidates:
        mask[j] = True
    mask[init_idx] = True
    return tuple(mask)


def compute_batch_valid_masks(
    init_bead_idx: torch.Tensor,
    bead_chem_flags: torch.Tensor,
    max_step: int = 4,
    allow_hal_to_cn: bool = False,
) -> torch.Tensor:
    """Build boolean mask ``[N_b, NUM_BEAD_TYPES]`` on the same device as ``init_bead_idx``."""
    idx_np = init_bead_idx.detach().cpu().tolist()
    flags_np = bead_chem_flags.detach().cpu().tolist()
    rows = [
        build_bead_valid_mask_tuple(
            int(b_idx),
            bool(fl[0]),
            bool(fl[1]),
            bool(fl[2]),
            bool(fl[3]),
            max_step=max_step,
            allow_hal_to_cn=allow_hal_to_cn,
        )
        for b_idx, fl in zip(idx_np, flags_np)
    ]
    return torch.tensor(rows, dtype=torch.bool, device=init_bead_idx.device)


def audit_predictions_constraints(
    init_bead_idx: np.ndarray,
    pred_bead_idx: np.ndarray,
    bead_chem_flags: np.ndarray,
    max_step: int = 4,
    allow_hal_to_cn: bool = False,
) -> dict[str, int]:
    """Audit predicted bead types against all chemical & steric constraints."""
    n_total = len(init_bead_idx)
    n_mask_viol = 0
    n_size_viol = 0
    n_hb_viol = 0
    n_hc_viol = 0
    n_hal_viol = 0
    n_tc5_viol = 0
    n_changed = 0

    for i in range(n_total):
        ii = int(init_bead_idx[i])
        pi = int(pred_bead_idx[i])
        if ii != pi:
            n_changed += 1
        in_ring, is_pure_hc, has_hetero, has_hal = (bool(x) for x in bead_chem_flags[i])
        mask = build_bead_valid_mask_tuple(
            ii, in_ring, is_pure_hc, has_hetero, has_hal,
            max_step=max_step, allow_hal_to_cn=allow_hal_to_cn,
        )
        if not mask[pi]:
            n_mask_viol += 1
        isz, icls, ihb = bead_family(IDX_TO_BEAD[ii])
        psz, pcls, phb = bead_family(IDX_TO_BEAD[pi])
        if isz != psz:
            n_size_viol += 1
        if ihb != phb:
            n_hb_viol += 1
        if is_pure_hc and pcls != "C":
            n_hc_viol += 1
        if has_hal and not (allow_hal_to_cn and has_hetero) and pcls != "X":
            n_hal_viol += 1
        if IDX_TO_BEAD[pi] == "TC5" and not in_ring and ii != pi:
            n_tc5_viol += 1

    return {
        "n_beads": n_total,
        "n_changed": n_changed,
        "n_mask_violations": n_mask_viol,
        "n_size_violations": n_size_viol,
        "n_hbond_violations": n_hb_viol,
        "n_hc_violations": n_hc_viol,
        "n_hal_violations": n_hal_viol,
        "n_tc5_violations": n_tc5_viol,
    }


# =============================================================================
# 2. Molecule Featurization (RDKit Heavy-Atom Graph + 3D Steric + CG Graph)
# =============================================================================

def _one_hot(val: Any, choices: list[Any], include_other: bool = True) -> list[float]:
    vec = [0.0] * (len(choices) + (1 if include_other else 0))
    for i, c in enumerate(choices):
        if val == c:
            vec[i] = 1.0
            return vec
    if include_other:
        vec[-1] = 1.0
    return vec


def _get_hbond_atom_flags(mol_no_h: Chem.Mol) -> tuple[set[int], set[int]]:
    """Lightweight SMARTS-free H-bond donor/acceptor detection on heavy atoms."""
    hba: set[int] = set()
    hbd: set[int] = set()
    for a in mol_no_h.GetAtoms():
        z = a.GetAtomicNum()
        if z in (7, 8, 9):
            hba.add(a.GetIdx())
        if z in (7, 8, 16) and a.GetTotalNumHs() > 0:
            hbd.add(a.GetIdx())
    return hba, hbd


def featurize_molecule(
    mol_with_or_no_h: Chem.Mol,
    aa_mapping: list[list[int]],
    init_bead_types: list[str],
    cg_edges: list[tuple[int, int, float, int, int, int]],
    ring_beads: list[list[int]] | None = None,
) -> dict[str, torch.Tensor]:
    """Build AA + 3D steric + CG tensors for one molecule."""
    n_total_atoms = mol_with_or_no_h.GetNumAtoms()
    has_conf = mol_with_or_no_h.GetNumConformers() > 0
    conf = mol_with_or_no_h.GetConformer() if has_conf else None

    old_to_ha: dict[int, int] = {}
    ha_coords_list: list[list[float]] = []
    for idx in range(n_total_atoms):
        if mol_with_or_no_h.GetAtomWithIdx(idx).GetAtomicNum() > 1:
            old_to_ha[idx] = len(old_to_ha)
            if conf is not None:
                p = conf.GetAtomPosition(idx)
                ha_coords_list.append([float(p.x), float(p.y), float(p.z)])

    mol_no_h = Chem.RemoveHs(Chem.Mol(mol_with_or_no_h), sanitize=True)
    n_ha = mol_no_h.GetNumAtoms()
    if n_ha == 0 or len(old_to_ha) != n_ha:
        raise ValueError(f"Heavy-atom count mismatch after RemoveHs: {len(old_to_ha)} vs {n_ha}")

    n_beads = len(init_bead_types)
    if len(aa_mapping) != n_beads:
        raise ValueError(f"Mapping length {len(aa_mapping)} != n_beads {n_beads}")

    ha_mapping: list[list[int]] = []
    atom_to_bead = [-1] * n_ha
    for b_idx, raw_bead in enumerate(aa_mapping):
        hb_atoms: list[int] = []
        for a_idx in raw_bead:
            if a_idx in old_to_ha:
                ha_idx = old_to_ha[a_idx]
                hb_atoms.append(ha_idx)
                atom_to_bead[ha_idx] = b_idx
        if not hb_atoms:
            raise ValueError(f"Bead {b_idx} has no heavy atoms after filtering Hs")
        ha_mapping.append(hb_atoms)

    if any(x < 0 for x in atom_to_bead):
        raise ValueError("Some heavy atoms are not assigned to any CG bead")

    crippen = rdMolDescriptors._CalcCrippenContribs(mol_no_h)
    tpsa_contribs = rdMolDescriptors._CalcTPSAContribs(mol_no_h)
    hba_set, hbd_set = _get_hbond_atom_flags(mol_no_h)
    ring_info = mol_no_h.GetRingInfo()
    atom_rings = ring_info.AtomRings()
    ring_sizes_by_atom: list[set[int]] = [set() for _ in range(n_ha)]
    for ring in atom_rings:
        sz = len(ring)
        for a_idx in ring:
            ring_sizes_by_atom[a_idx].add(sz)

    atom_feats: list[list[float]] = []
    for i in range(n_ha):
        a = mol_no_h.GetAtomWithIdx(i)
        z = a.GetAtomicNum()
        rs = ring_sizes_by_atom[i]
        c_logp, c_mr = crippen[i]
        tpsa_i = tpsa_contribs[i]
        feat = (
            _one_hot(z, ALLOWED_ELEMENTS, include_other=True)               # 10
            + _one_hot(a.GetDegree(), [0, 1, 2, 3, 4], include_other=True)  # 6
            + _one_hot(a.GetTotalNumHs(), [0, 1, 2, 3], include_other=True) # 5
            + _one_hot(a.GetHybridization(), HYBRIDIZATIONS, include_other=False) # 5
            + [
                1.0 if a.GetIsAromatic() else 0.0,
                1.0 if a.IsInRing() else 0.0,
                1.0 if (3 in rs or 4 in rs) else 0.0,
                1.0 if 5 in rs else 0.0,
                1.0 if 6 in rs else 0.0,
                float(np.clip(c_logp, -5.0, 5.0)),
                float(np.clip(c_mr / 10.0, 0.0, 5.0)),
                float(np.clip(tpsa_i / 25.0, 0.0, 5.0)),
                1.0 if i in hba_set else 0.0,
                1.0 if i in hbd_set else 0.0,
            ]  # 10 -> total 36
        )
        atom_feats.append(feat)

    aa_src: list[int] = []
    aa_dst: list[int] = []
    aa_eattr: list[list[float]] = []
    for bond in mol_no_h.GetBonds():
        u = bond.GetBeginAtomIdx()
        v = bond.GetEndAtomIdx()
        bt = bond.GetBondType()
        same_bead = 1.0 if atom_to_bead[u] == atom_to_bead[v] else 0.0
        ef = [
            1.0 if bt == Chem.rdchem.BondType.SINGLE else 0.0,
            1.0 if bt == Chem.rdchem.BondType.DOUBLE else 0.0,
            1.0 if bt == Chem.rdchem.BondType.TRIPLE else 0.0,
            1.0 if bt == Chem.rdchem.BondType.AROMATIC else 0.0,
            1.0 if bond.GetIsConjugated() else 0.0,
            1.0 if bond.IsInRing() else 0.0,
            same_bead,
        ]
        aa_src.extend([u, v])
        aa_dst.extend([v, u])
        aa_eattr.extend([ef, ef])

    cg_src: list[int] = []
    cg_dst: list[int] = []
    cg_eattr: list[list[float]] = []
    cg_deg = [0] * n_beads
    for u, v, length_nm, is_bond, is_constr, is_diag in cg_edges:
        if 0 <= u < n_beads and 0 <= v < n_beads and u != v:
            ef = [float(length_nm), float(is_bond), float(is_constr), float(is_diag)]
            cg_src.extend([u, v])
            cg_dst.extend([v, u])
            cg_eattr.extend([ef, ef])
            if not is_diag:
                cg_deg[u] += 1
                cg_deg[v] += 1

    ext_5a = [0.0] * n_beads
    r_com_ratio = [0.0] * n_beads
    mol_rg_nm = 0.0
    if has_conf and len(ha_coords_list) == n_ha:
        coords = np.asarray(ha_coords_list, dtype=np.float32)  # Angstrom
        mol_cog = coords.mean(axis=0)
        sq_dists = np.sum((coords - mol_cog) ** 2, axis=1)
        rg_a = float(math.sqrt(float(np.mean(sq_dists))))
        mol_rg_nm = rg_a / 10.0
        denom = max(rg_a, 1.0)
        for b_idx, hb_atoms in enumerate(ha_mapping):
            bcog = coords[hb_atoms].mean(axis=0)
            r_com_ratio[b_idx] = float(np.linalg.norm(bcog - mol_cog) / denom)
            d2 = np.sum((coords - bcog) ** 2, axis=1)
            in_self = np.zeros(n_ha, dtype=bool)
            in_self[hb_atoms] = True
            ext_5a[b_idx] = float(np.sum((d2 <= 25.0) & (~in_self)))

    init_bead_idx: list[int] = []
    bead_static: list[list[float]] = []
    bead_chem_flags: list[list[bool]] = []
    bead_ha_counts: list[float] = []
    log_n_beads = math.log1p(n_beads) / 3.0

    for b_idx, bt in enumerate(init_bead_types):
        if bt not in BEAD_TO_IDX:
            raise ValueError(f"Unsupported non-neutral bead type: {bt!r}")
        bi = BEAD_TO_IDX[bt]
        init_bead_idx.append(bi)
        sz, cls, hb = bead_family(bt)
        init_dg = float(BEAD_DELTA_F_NP[bi])

        hb_atoms = ha_mapping[b_idx]
        zs = [mol_no_h.GetAtomWithIdx(a).GetAtomicNum() for a in hb_atoms]
        in_ring_flags = [mol_no_h.GetAtomWithIdx(a).IsInRing() for a in hb_atoms]
        in_ring = any(in_ring_flags)
        all_in_ring = all(in_ring_flags)
        has_hal = any(z in HALOGEN_NUMS for z in zs)
        has_hetero = any(z in HETERO_NUMS for z in zs)
        is_pure_hc = all(z == 6 for z in zs)

        bead_chem_flags.append([in_ring, is_pure_hc, has_hetero, has_hal])
        bead_ha_counts.append(float(len(hb_atoms)))
        bead_static.append([
            init_dg / 10.0,
            1.0 if sz == "T" else 0.0,
            1.0 if sz == "S" else 0.0,
            1.0 if sz == "R" else 0.0,
            1.0 if hb == "0" else 0.0,
            1.0 if hb == "a" else 0.0,
            1.0 if hb == "d" else 0.0,
            1.0 if cls == "X" else 0.0,
            1.0 if in_ring else 0.0,
            1.0 if all_in_ring else 0.0,
            len(hb_atoms) / 5.0,
            cg_deg[b_idx] / 4.0,
            log_n_beads,
            ext_5a[b_idx] / 20.0,
            r_com_ratio[b_idx],
            mol_rg_nm,
        ])

    return {
        "atom_x": torch.tensor(atom_feats, dtype=torch.float32),
        "aa_edge_index": (
            torch.tensor([aa_src, aa_dst], dtype=torch.long)
            if aa_src else torch.zeros((2, 0), dtype=torch.long)
        ),
        "aa_edge_attr": (
            torch.tensor(aa_eattr, dtype=torch.float32)
            if aa_eattr else torch.zeros((0, AA_EDGE_DIM), dtype=torch.float32)
        ),
        "atom_to_bead": torch.tensor(atom_to_bead, dtype=torch.long),
        "bead_ha_counts": torch.tensor(bead_ha_counts, dtype=torch.float32),
        "init_bead_idx": torch.tensor(init_bead_idx, dtype=torch.long),
        "bead_chem_flags": torch.tensor(bead_chem_flags, dtype=torch.bool),
        "bead_static_x": torch.tensor(bead_static, dtype=torch.float32),
        "cg_edge_index": (
            torch.tensor([cg_src, cg_dst], dtype=torch.long)
            if cg_src else torch.zeros((2, 0), dtype=torch.long)
        ),
        "cg_edge_attr": (
            torch.tensor(cg_eattr, dtype=torch.float32)
            if cg_eattr else torch.zeros((0, CG_EDGE_DIM), dtype=torch.float32)
        ),
    }


# =============================================================================
# 3. Pure-PyTorch Graph Batching
# =============================================================================

def collate_graphs(batch: list[dict[str, Any]]) -> dict[str, Any]:
    atom_xs: list[torch.Tensor] = []
    aa_eis: list[torch.Tensor] = []
    aa_eas: list[torch.Tensor] = []
    a2bs: list[torch.Tensor] = []
    b_ha_cnts: list[torch.Tensor] = []
    init_bidxs: list[torch.Tensor] = []
    b_flags: list[torch.Tensor] = []
    b_statics: list[torch.Tensor] = []
    cg_eis: list[torch.Tensor] = []
    cg_eas: list[torch.Tensor] = []
    b2ms: list[torch.Tensor] = []

    exp_dgs: list[float] = []
    init_add_dgs: list[float] = []
    n_beads_list: list[int] = []
    ha_list: list[int] = []
    mol_ids: list[str] = []
    size_bins: list[str] = []

    atom_off = 0
    bead_off = 0
    for m_idx, g in enumerate(batch):
        na = int(g["atom_x"].size(0))
        nb = int(g["init_bead_idx"].size(0))
        atom_xs.append(g["atom_x"])
        if g["aa_edge_index"].numel() > 0:
            aa_eis.append(g["aa_edge_index"] + atom_off)
            aa_eas.append(g["aa_edge_attr"])
        a2bs.append(g["atom_to_bead"] + bead_off)
        b_ha_cnts.append(g["bead_ha_counts"])
        init_bidxs.append(g["init_bead_idx"])
        b_flags.append(g["bead_chem_flags"])
        b_statics.append(g["bead_static_x"])
        if g["cg_edge_index"].numel() > 0:
            cg_eis.append(g["cg_edge_index"] + bead_off)
            cg_eas.append(g["cg_edge_attr"])
        b2ms.append(torch.full((nb,), m_idx, dtype=torch.long))

        exp_dgs.append(float(g.get("exp_dg", 0.0)))
        init_add_dgs.append(float(g.get("init_add_dg", 0.0)))
        n_beads_list.append(nb)
        ha_list.append(int(g.get("heavy_atoms", na)))
        mol_ids.append(str(g.get("mol_id", "")))
        size_bins.append(str(g.get("size_bin", "")))

        atom_off += na
        bead_off += nb

    return {
        "atom_x": torch.cat(atom_xs, dim=0),
        "aa_edge_index": torch.cat(aa_eis, dim=1) if aa_eis else torch.zeros((2, 0), dtype=torch.long),
        "aa_edge_attr": torch.cat(aa_eas, dim=0) if aa_eas else torch.zeros((0, AA_EDGE_DIM), dtype=torch.float32),
        "atom_to_bead": torch.cat(a2bs, dim=0),
        "bead_ha_counts": torch.cat(b_ha_cnts, dim=0),
        "init_bead_idx": torch.cat(init_bidxs, dim=0),
        "bead_chem_flags": torch.cat(b_flags, dim=0),
        "bead_static_x": torch.cat(b_statics, dim=0),
        "cg_edge_index": torch.cat(cg_eis, dim=1) if cg_eis else torch.zeros((2, 0), dtype=torch.long),
        "cg_edge_attr": torch.cat(cg_eas, dim=0) if cg_eas else torch.zeros((0, CG_EDGE_DIM), dtype=torch.float32),
        "bead_to_mol": torch.cat(b2ms, dim=0),
        "num_mols": len(batch),
        "exp_dg": torch.tensor(exp_dgs, dtype=torch.float32),
        "init_add_dg": torch.tensor(init_add_dgs, dtype=torch.float32),
        "n_beads": torch.tensor(n_beads_list, dtype=torch.long),
        "heavy_atoms": torch.tensor(ha_list, dtype=torch.long),
        "mol_ids": mol_ids,
        "size_bins": size_bins,
    }


# =============================================================================
# 4. Hierarchical AA -> CG Message-Passing Network
# =============================================================================

class MPNNLayer(nn.Module):
    """Edge-conditioned message-passing layer with residual LayerNorm update."""

    def __init__(self, hidden_dim: int, edge_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.msg_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2 + edge_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.upd_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        h: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
    ) -> torch.Tensor:
        if edge_index.numel() == 0:
            return h
        src, dst = edge_index[0], edge_index[1]
        m_in = torch.cat([h[src], h[dst], edge_attr], dim=-1)
        msgs = self.msg_mlp(m_in)
        agg = torch.zeros_like(h)
        agg.index_add_(0, dst, msgs)
        out = self.upd_mlp(torch.cat([h, agg], dim=-1))
        return self.norm(h + out)


class BeadOptimizerGNN(nn.Module):
    """Hierarchical AA -> CG GNN that optimizes discrete Martini 3 bead types."""

    def __init__(
        self,
        atom_dim: int = ATOM_FEAT_DIM,
        aa_edge_dim: int = AA_EDGE_DIM,
        bead_static_dim: int = BEAD_STATIC_DIM,
        cg_edge_dim: int = CG_EDGE_DIM,
        hidden_dim: int = 96,
        bead_emb_dim: int = 32,
        aa_layers: int = 3,
        cg_layers: int = 2,
        dropout: float = 0.1,
        head_type: str = "discrete",
        max_delta: float = 12.0,
        init_bias: float = 3.0,
        use_global_context: bool = False,
        delta_constrain: bool = False,
    ) -> None:
        super().__init__()
        if head_type not in ("discrete", "delta"):
            raise ValueError(f"head_type must be 'discrete' or 'delta', got {head_type!r}")
        self.head_type = head_type
        self.max_delta = float(max_delta)
        self.init_bias = float(init_bias)
        self.use_global_context = bool(use_global_context)
        self.delta_constrain = bool(delta_constrain)

        self.register_buffer("bead_delta_f", torch.tensor(BEAD_DELTA_F_NP, dtype=torch.float32))

        self.atom_enc = nn.Sequential(
            nn.Linear(atom_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.aa_mpnn = nn.ModuleList(
            [MPNNLayer(hidden_dim, aa_edge_dim, dropout=dropout) for _ in range(aa_layers)]
        )

        self.bead_emb = nn.Embedding(NUM_BEAD_TYPES, bead_emb_dim)
        pool_dim = hidden_dim * 2 + bead_emb_dim + bead_static_dim
        self.bead_proj = nn.Sequential(
            nn.Linear(pool_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.cg_mpnn = nn.ModuleList(
            [MPNNLayer(hidden_dim, cg_edge_dim, dropout=dropout) for _ in range(cg_layers)]
        )

        if self.use_global_context:
            self.global_fuse = nn.Sequential(
                nn.Linear(hidden_dim * 3, hidden_dim),
                nn.SiLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim),
            )
            self.global_norm = nn.LayerNorm(hidden_dim)
        else:
            self.global_fuse = None
            self.global_norm = None

        if head_type == "discrete":
            self.head = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.SiLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, NUM_BEAD_TYPES),
            )
            nn.init.zeros_(self.head[-1].weight)
            nn.init.zeros_(self.head[-1].bias)
        else:
            self.head = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.SiLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, 1),
            )
            nn.init.zeros_(self.head[-1].weight)
            nn.init.zeros_(self.head[-1].bias)

    def forward(
        self,
        batch: dict[str, Any],
        valid_mask: torch.Tensor,
        tau: float = 0.5,
    ) -> dict[str, torch.Tensor]:
        """Forward pass returning differentiable training ΔG and exact discrete predictions."""
        atom_x = batch["atom_x"]
        aa_ei = batch["aa_edge_index"]
        aa_ea = batch["aa_edge_attr"]
        a2b = batch["atom_to_bead"]
        b_ha_cnt = batch["bead_ha_counts"].clamp(min=1.0).unsqueeze(-1)
        init_idx = batch["init_bead_idx"]
        b_static = batch["bead_static_x"]
        cg_ei = batch["cg_edge_index"]
        cg_ea = batch["cg_edge_attr"]
        b2m = batch["bead_to_mol"]
        num_mols = int(batch["num_mols"])
        num_beads = int(init_idx.size(0))

        ha = self.atom_enc(atom_x)
        for layer in self.aa_mpnn:
            ha = layer(ha, aa_ei, aa_ea)

        bead_sum = torch.zeros((num_beads, ha.size(-1)), dtype=ha.dtype, device=ha.device)
        bead_sum.index_add_(0, a2b, ha)
        bead_mean = bead_sum / b_ha_cnt
        hb = self.bead_proj(torch.cat([bead_sum, bead_mean, self.bead_emb(init_idx), b_static], dim=-1))

        for layer in self.cg_mpnn:
            hb = layer(hb, cg_ei, cg_ea)

        if self.use_global_context and self.global_fuse is not None and self.global_norm is not None:
            mol_sum = torch.zeros((num_mols, hb.size(-1)), dtype=hb.dtype, device=hb.device)
            mol_sum.index_add_(0, b2m, hb)
            mol_cnt = torch.zeros((num_mols, 1), dtype=hb.dtype, device=hb.device)
            mol_cnt.index_add_(0, b2m, torch.ones((num_beads, 1), dtype=hb.dtype, device=hb.device))
            mol_cnt_safe = mol_cnt.clamp(min=1.0)
            mol_mean = mol_sum / mol_cnt_safe
            mol_sum_norm = mol_sum / torch.sqrt(mol_cnt_safe)
            g_in = torch.cat([hb, mol_mean[b2m], mol_sum_norm[b2m]], dim=-1)
            hb = self.global_norm(hb + self.global_fuse(g_in))

        init_dg_bead = self.bead_delta_f[init_idx]

        if self.head_type == "discrete":
            logits = self.head(hb)
            prior = F.one_hot(init_idx, num_classes=NUM_BEAD_TYPES).to(logits.dtype) * self.init_bias
            logits = logits + prior
            masked_logits = logits.masked_fill(~valid_mask, -1e9)

            p_soft = F.softmax(masked_logits / max(tau, 1e-3), dim=-1)
            pred_idx = masked_logits.argmax(dim=-1)
            p_hard = F.one_hot(pred_idx, num_classes=NUM_BEAD_TYPES).to(p_soft.dtype)
            p_st = p_hard - p_soft.detach() + p_soft

            train_dg_bead = (p_st * self.bead_delta_f.unsqueeze(0)).sum(dim=-1)
            pred_dg_bead = self.bead_delta_f[pred_idx]
            probs = p_soft
        else:
            delta = self.max_delta * torch.tanh(self.head(hb).squeeze(-1))
            raw_dg = init_dg_bead + delta
            if self.delta_constrain:
                bf = self.bead_delta_f.unsqueeze(0)
                min_valid = bf.masked_fill(~valid_mask, 1e9).min(dim=-1).values
                max_valid = bf.masked_fill(~valid_mask, -1e9).max(dim=-1).values
                clamped_dg = torch.max(torch.min(raw_dg, max_valid), min_valid)
                dists = torch.abs(bf - clamped_dg.unsqueeze(-1)).masked_fill(~valid_mask, 1e9)
                pred_idx = dists.argmin(dim=-1)
                pred_dg_bead = self.bead_delta_f[pred_idx]
                eff_tau = max(float(tau), 0.15)
                w = F.softmax(-dists / eff_tau, dim=-1)
                soft_dg = (w * bf).sum(dim=-1)
                # Straight-Through snapping: forward sees exact valid Martini bead energy
                train_dg_bead = pred_dg_bead + (soft_dg - soft_dg.detach())
                probs = w
            else:
                train_dg_bead = raw_dg
                dists = torch.abs(self.bead_delta_f.unsqueeze(0) - train_dg_bead.unsqueeze(-1))
                dists = dists.masked_fill(~valid_mask, 1e9)
                pred_idx = dists.argmin(dim=-1)
                pred_dg_bead = self.bead_delta_f[pred_idx]
                probs = None
            masked_logits = None

        train_dg_mol = torch.zeros(num_mols, dtype=train_dg_bead.dtype, device=train_dg_bead.device)
        train_dg_mol.index_add_(0, b2m, train_dg_bead)

        pred_dg_mol = torch.zeros(num_mols, dtype=pred_dg_bead.dtype, device=pred_dg_bead.device)
        pred_dg_mol.index_add_(0, b2m, pred_dg_bead)

        out: dict[str, torch.Tensor] = {
            "init_dg_bead": init_dg_bead,
            "train_dg_bead": train_dg_bead,
            "train_dg_mol": train_dg_mol,
            "pred_idx": pred_idx,
            "pred_dg_bead": pred_dg_bead,
            "pred_dg_mol": pred_dg_mol,
        }
        if probs is not None:
            out["probs"] = probs
        if masked_logits is not None:
            out["masked_logits"] = masked_logits
        return out


class BeadOptimizerEnsemble(nn.Module):
    """Inference wrapper averaging multiple ``BeadOptimizerGNN`` checkpoints."""

    def __init__(self, models: list[BeadOptimizerGNN]) -> None:
        super().__init__()
        if not models:
            raise ValueError("BeadOptimizerEnsemble requires at least one model.")
        self.models = nn.ModuleList(models)
        self.head_type = models[0].head_type
        self.register_buffer("bead_delta_f", models[0].bead_delta_f.clone())

    def forward(
        self,
        batch: dict[str, Any],
        valid_mask: torch.Tensor,
        tau: float = 0.5,
    ) -> dict[str, torch.Tensor]:
        init_idx = batch["init_bead_idx"]
        b2m = batch["bead_to_mol"]
        num_mols = int(batch["num_mols"])
        init_dg_bead = self.bead_delta_f[init_idx]

        outs = [m(batch, valid_mask, tau=tau) for m in self.models]
        if self.head_type == "discrete":
            avg_probs = torch.stack([o["probs"] for o in outs], dim=0).mean(dim=0)
            avg_probs = avg_probs.masked_fill(~valid_mask, -1.0)
            pred_idx = avg_probs.argmax(dim=-1)
            pred_dg_bead = self.bead_delta_f[pred_idx]
            train_dg_bead = pred_dg_bead
        else:
            avg_dg = torch.stack([o["train_dg_bead"] for o in outs], dim=0).mean(dim=0)
            dists = torch.abs(self.bead_delta_f.unsqueeze(0) - avg_dg.unsqueeze(-1))
            dists = dists.masked_fill(~valid_mask, 1e9)
            pred_idx = dists.argmin(dim=-1)
            pred_dg_bead = self.bead_delta_f[pred_idx]
            train_dg_bead = avg_dg

        train_dg_mol = torch.zeros(num_mols, dtype=train_dg_bead.dtype, device=train_dg_bead.device)
        train_dg_mol.index_add_(0, b2m, train_dg_bead)
        pred_dg_mol = torch.zeros(num_mols, dtype=pred_dg_bead.dtype, device=pred_dg_bead.device)
        pred_dg_mol.index_add_(0, b2m, pred_dg_bead)
        return {
            "init_dg_bead": init_dg_bead,
            "train_dg_bead": train_dg_bead,
            "train_dg_mol": train_dg_mol,
            "pred_idx": pred_idx,
            "pred_dg_bead": pred_dg_bead,
            "pred_dg_mol": pred_dg_mol,
        }


# =============================================================================
# 5. Cached Inference Helpers & Named Model Selection (used by CG_molecule)
# =============================================================================

DISABLED_MODEL_VALUES = {"", "none", "off", "false", "null"}


def is_gnn_enabled(model_spec: Optional[str | Path]) -> bool:
    """Return True if ``model_spec`` selects an active GNN checkpoint."""
    if model_spec is None:
        return False
    return str(model_spec).strip().lower() not in DISABLED_MODEL_VALUES


def list_available_models() -> list[dict[str, Any]]:
    """Discover trained bead-optimizer GNN checkpoints in ``smartini/gnn_models/``, ``training/gnn_models/``, and ``cgmd_params/``."""
    pkg_dir = Path(__file__).resolve().parent
    repo_root = pkg_dir.parent
    candidates: list[tuple[str, Path]] = []

    for models_dir in (pkg_dir / "gnn_models", repo_root / "training" / "gnn_models"):
        if models_dir.is_dir():
            for ckpt in sorted(models_dir.glob("*/best_model.pt")):
                candidates.append((ckpt.parent.name, ckpt.resolve()))

    params_dir = pkg_dir / "cgmd_params"
    if params_dir.is_dir():
        for ckpt in sorted(params_dir.glob("*.pt")):
            candidates.append((ckpt.stem, ckpt.resolve()))

    found: list[dict[str, Any]] = []
    seen_paths: set[Path] = set()
    for name, path in candidates:
        if path in seen_paths:
            continue
        seen_paths.add(path)
        meta: dict[str, Any] = {
            "name": name,
            "path": str(path),
            "head": "?",
            "max_step": None,
            "best_val_mae": None,
        }
        try:
            ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
            if isinstance(ckpt, dict):
                saved_args = ckpt.get("args") or {}
                meta["head"] = saved_args.get("head", "?")
                meta["max_step"] = saved_args.get("max_step")
                meta["best_val_mae"] = ckpt.get("best_val_mae")
        except Exception:
            pass
        found.append(meta)
    return found


def resolve_model_path(model_path: str | Path) -> Path:
    """Resolve a trained GNN checkpoint by path, directory, or short model name.

    Resolution order:
      1. Exact file path (absolute, repo-root-relative, or CWD-relative)
      2. Directory containing ``best_model.pt`` (e.g. ``smartini/gnn_models/delta_s4``)
      3. Named model ``smartini/gnn_models/<name>/best_model.pt``
      4. Named model ``training/gnn_models/<name>/best_model.pt``
      5. Bundled ``smartini/cgmd_params/<name>`` (or ``<name>.pt`` / ``<name>/best_model.pt``)
    """
    p = Path(model_path)
    repo_root = Path(__file__).resolve().parent.parent
    pkg_dir = Path(__file__).resolve().parent
    params_dir = pkg_dir / "cgmd_params"

    def _check_file_or_dir(cand: Path) -> Optional[Path]:
        if cand.is_file():
            return cand.resolve()
        if cand.is_dir() and (cand / "best_model.pt").is_file():
            return (cand / "best_model.pt").resolve()
        return None

    if p.is_absolute():
        hit = _check_file_or_dir(p)
        if hit is not None:
            return hit
        raise FileNotFoundError(f"Bead GNN checkpoint not found: {p}")

    for cand in (
        repo_root / p,
        p,
        pkg_dir / "gnn_models" / p,
        repo_root / "training" / "gnn_models" / p,
        params_dir / p,
        params_dir / f"{p}.pt",
    ):
        hit = _check_file_or_dir(cand)
        if hit is not None:
            return hit

    avail = [m["name"] for m in list_available_models()]
    hint = f" (available models: {', '.join(avail)})" if avail else " (no trained checkpoints found under smartini/gnn_models/)"
    raise FileNotFoundError(f"Bead GNN checkpoint not found: {model_path}{hint}")


@lru_cache(maxsize=4)
def load_bead_gnn(
    checkpoint_path: str,
    device: str = "cpu",
) -> tuple[nn.Module, dict[str, Any]]:
    """Load and cache a trained ``BeadOptimizerGNN`` (or ensemble) checkpoint."""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    saved_args: dict[str, Any] = dict(ckpt.get("args") or {})
    fdims: dict[str, int] = dict(ckpt.get("feature_dims") or {})

    def _build_one() -> BeadOptimizerGNN:
        return BeadOptimizerGNN(
            atom_dim=int(fdims.get("atom_dim", ATOM_FEAT_DIM)),
            aa_edge_dim=int(fdims.get("aa_edge_dim", AA_EDGE_DIM)),
            bead_static_dim=int(fdims.get("bead_static_dim", BEAD_STATIC_DIM)),
            cg_edge_dim=int(fdims.get("cg_edge_dim", CG_EDGE_DIM)),
            hidden_dim=int(saved_args.get("hidden_dim", 96)),
            aa_layers=int(saved_args.get("aa_layers", 3)),
            cg_layers=int(saved_args.get("cg_layers", 2)),
            dropout=float(saved_args.get("dropout", 0.1)),
            head_type=str(saved_args.get("head", "discrete")),
            max_delta=float(saved_args.get("max_delta", 12.0)),
            use_global_context=bool(saved_args.get("use_global_context", False)),
            delta_constrain=bool(saved_args.get("delta_constrain", False)),
        )

    if "ensemble_state_dicts" in ckpt:
        models = []
        for sd in ckpt["ensemble_state_dicts"]:
            m = _build_one()
            m.load_state_dict(sd)
            m.to(device)
            m.eval()
            models.append(m)
        ens = BeadOptimizerEnsemble(models).to(device)
        ens.eval()
        return ens, saved_args

    model = _build_one()
    model.load_state_dict(ckpt["state_dict"])
    model.to(device)
    model.eval()
    return model, saved_args


def refine_bead_types(
    mol_with_or_no_h: Chem.Mol,
    aa_mapping: list[list[int]],
    init_bead_types: list[str],
    cg_edges: list[tuple[int, int, float, int, int, int]],
    ring_beads: list[list[int]] | None = None,
    *,
    model_path: str | Path,
    device: str = "cpu",
    max_step: Optional[int] = None,
    allow_hal_to_cn: Optional[bool] = None,
) -> list[str]:
    """Refine initial Martini 3 bead types with a trained constrained GNN.

    Gracefully returns ``list(init_bead_types)`` unchanged if any bead type is
    outside the neutral vocabulary (e.g. charged ``Q*`` or ``D`` beads).
    """
    clean_init = [bt.strip() for bt in init_bead_types]
    if not clean_init:
        return []
    unsupported = [bt for bt in clean_init if bt not in BEAD_TO_IDX]
    if unsupported:
        logger.warning(
            "Skipping GNN bead refinement: unsupported bead types %s (charged/non-neutral).",
            unsupported,
        )
        return list(init_bead_types)

    resolved = resolve_model_path(model_path)
    model, saved_args = load_bead_gnn(str(resolved), device=device)

    eff_max_step = int(saved_args.get("max_step", 4)) if max_step is None else int(max_step)
    eff_allow_hal = (
        bool(saved_args.get("allow_hal_to_cn", False))
        if allow_hal_to_cn is None
        else bool(allow_hal_to_cn)
    )
    tau = float(saved_args.get("tau_end", 0.15))

    feats = featurize_molecule(
        mol_with_or_no_h, aa_mapping, clean_init, cg_edges, ring_beads=ring_beads,
    )
    batch = collate_graphs([feats])
    batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
    valid_mask = compute_batch_valid_masks(
        batch["init_bead_idx"],
        batch["bead_chem_flags"],
        max_step=eff_max_step,
        allow_hal_to_cn=eff_allow_hal,
    )

    with torch.no_grad():
        out = model(batch, valid_mask, tau=tau)

    pred_idx_np = out["pred_idx"].detach().cpu().numpy()
    init_idx_np = batch["init_bead_idx"].detach().cpu().numpy()
    flags_np = batch["bead_chem_flags"].detach().cpu().numpy()
    audit = audit_predictions_constraints(
        init_idx_np, pred_idx_np, flags_np,
        max_step=eff_max_step, allow_hal_to_cn=eff_allow_hal,
    )
    if audit["n_mask_violations"] != 0:
        raise RuntimeError(f"GNN produced invalid bead assignments: {audit}")

    return [IDX_TO_BEAD[int(i)] for i in pred_idx_np.tolist()]
