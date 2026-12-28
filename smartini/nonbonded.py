"""Martini 3 nonbonded bead-type assignment and curated fragment overrides.

Centralizes all per-bead nonbonded typing logic used by ``smartini.solver``:
  - Martini 3 single-bead octanol–water transfer free energies (``DELTA_F_TYPES``)
  - Cached lookup of ``logP_smi_extended.dat``
  - Curated context-aware overrides (``resolve_context_delta_f``) and direct
    fragment-to-bead overrides (``EXPLICIT_BEAD_OVERRIDES``) for rapid tuning
    without modifying ``solver.py`` or re-running MD/FE sweeps.
"""

from __future__ import annotations

import logging
import math
import os
import sys
from collections import defaultdict
from functools import lru_cache
from typing import Optional

import requests
from bs4 import BeautifulSoup
from rdkit import Chem, rdBase
from rdkit.Chem import rdMolDescriptors, rdchem

logger = logging.getLogger(__name__)

# =============================================================================
# 1. Martini 3 Tabulated Single-Bead Octanol-Water Transfer Free Energies
#    (kJ/mol, Souza et al. 2021 SI, https://doi.org/10.1038/s41592-021-01098-3)
# =============================================================================

DELTA_F_TYPES: dict[str, float] = {
    # Regular (4:1)
    "C1": 18.9, "C2": 14.8, "C3": 13.8, "C4": 13.4, "C5": 11.2, "C6": 10.1,
    "N1": 8.1, "N2": 5.6, "N3": 1.8, "N4": 2.2, "N5": 0.0, "N6": -1.1,
    "P1": -2.0, "P2": -3.8, "P3": -5.1, "P4": -7.4, "P5": -9.1, "P6": -9.2,
    "X1": 14.3, "X2": 12.7, "X3": 13.9, "X4": 8.7,
    "N1d": 10.7, "N1a": 10.7, "N2d": 7.8, "N2a": 7.8, "N3d": 3.8, "N3a": 3.8,
    "N4d": 4.3, "N4a": 4.3, "N5d": 2.2, "N5a": 2.2, "N6d": 1.0, "N6a": 1.0,
    "P1d": 0.2, "P1a": 0.2, "P2a": -1.9, "P2d": -1.9, "P3d": -3.5, "P3a": -3.5,
    "P4d": -5.1, "P4a": -5.1, "P5d": -7.0, "P5a": -7.0, "P6d": -7.4, "P6a": -7.4,
    "Q1": -10.9, "Q2": -15.1, "Q3": -17.4, "Q4": -18.8, "Q5": -23.0, " D": -26.8,
    # Small (3:1)
    "SC1": 14.2, "SC2": 9.9, "SC3": 9.2, "SC4": 8.4, "SC5": 6.3, "SC6": 5.3,
    "SN1": 3.6, "SN2": 2.1, "SN3": -1.8, "SN4": -0.9, "SN5": -3.6, "SN6": -4.2,
    "SP1": -5.2, "SP2": -6.9, "SP3": -7.7, "SP4": -9.8, "SP5": -11.8, "SP6": -12.0,
    "SX1": 9.4, "SX2": 7.2, "SX3": 8.0, "SX4": 4.3,
    "SN1d": 6.0, "SN1a": 6.0, "SN2d": 3.8, "SN2a": 3.8, "SN3d": 0.2, "SN3a": 0.2,
    "SN4d": 1.1, "SN4a": 1.1, "SN5d": -1.0, "SN5a": -1.0, "SN6d": -2.5, "SN6a": -2.5,
    "SP1d": -3.7, "SP1a": -3.7, "SP2d": -5.4, "SP2a": -5.4, "SP3d": -6.1, "SP3a": -6.1,
    "SP4d": -7.8, "SP4a": -7.8, "SP5d": -9.5, "SP5a": -9.5, "SP6d": -9.6, "SP6a": -9.6,
    "SQ1": -10.6, "SQ2": -14.3, "SQ3": -18.0, "SQ4": -18.2, "SQ5": -18.2, "SD": -36.4,
    # Tiny (2:1)
    "TC1": 12.0, "TC2": 7.8, "TC3": 6.7, "TC4": 6.4, "TC5": 4.5, "TC6": 3.6,
    "TN1": 2.3, "TN2": 0.3, "TN3": -3.1, "TN4": -2.9, "TN5": -4.9, "TN6": -6.1,
    "TP1": -7.2, "TP2": -8.8, "TP3": -9.8, "TP4": -12.1, "TP5": -15.2, "TP6": -14.8,
    "TX1": 7.6, "TX2": 5.2, "TX3": 5.4, "TX4": 2.7,
    "TN1d": 3.9, "TN1a": 3.9, "TN2d": 2.3, "TN2a": 2.3, "TN3d": -1.4, "TN3a": -1.4,
    "TN4d": -1.2, "TN4a": -1.2, "TN5d": -2.8, "TN5a": -2.8, "TN6d": -4.1, "TN6a": -4.1,
    "TP1d": -5.0, "TP1a": -5.0, "TP2d": -6.8, "TP2a": -6.8, "TP3d": -7.8, "TP3a": -7.8,
    "TP4d": -9.5, "TP4a": -9.5, "TP5d": -13.2, "TP5a": -13.2, "TP6d": -12.7, "TP6a": -12.7,
    "TQ1": -14.2, "TQ2": -14.5, "TQ3": -18.7, "TQ4": -16.3, "TQ5": -17.0, "TD": -36.8,
}


def read_delta_f_types() -> dict[str, float]:
    """Return a copy of the Martini 3 single-bead transfer free energy table."""
    return dict(DELTA_F_TYPES)


# =============================================================================
# 2. Curated Hardcoded Nonbonded Overrides
#    Edit here to tune bead assignments without touching solver.py.
# =============================================================================

# Optional direct fragment-lookup -> Martini 3 bead-type overrides (checked
# before delta_f matching when neutral). Keys match ``lookup_smi`` (the raw
# fragment SMILES before cyclic_smi_conversion, e.g. ``"cc(c)O"`` or ``"CNC"``).
EXPLICIT_BEAD_OVERRIDES: dict[str, str] = {}


def resolve_explicit_bead_override(
    lookup_key: str,
    smi_frag: str,
    *,
    charge: int = 0,
    hbond_a: int = 0,
    hbond_d: int = 0,
    in_ring: bool = False,
    all_in_ring: bool = False,
) -> Optional[str]:
    """Return a directly hardcoded bead type if configured for this fragment."""
    if charge != 0:
        return None
    if lookup_key in EXPLICIT_BEAD_OVERRIDES:
        return EXPLICIT_BEAD_OVERRIDES[lookup_key]
    if smi_frag in EXPLICIT_BEAD_OVERRIDES:
        return EXPLICIT_BEAD_OVERRIDES[smi_frag]
    return None


def resolve_context_delta_f(
    lookup_key: str,
    hbond_a: Optional[int],
    hbond_d: Optional[int],
    in_ring: bool,
    all_in_ring: bool,
) -> Optional[float]:
    """Return curated context-aware octanol-water delta_f (kJ/mol) overrides.

    Fixes two classes of systematic errors in ``logP_smi_extended.dat``:
      1. H-capped SMILES collisions where distinct functional groups share one
         key (ethers vs. alcohols, acids vs. esters/lactones).
      2. Unsuffixed vs. H-bond-suffixed bead mismatches and size-mismatched
         table entries identified via 256-molecule bead attribution
         (``metrics/analyze_beads.py --all``):
         - ``CNC`` (donor): table ``3.6`` (unsuffixed ``SN1``) snapped to
           ``SN2d`` (+3.8); Martini 3 secondary amine is ``SN6d`` (-2.5).
         - ``cc(c)O`` / ``cccO`` (4-atom phenol): table ``-4.2`` (3-atom
           ``SN6``) snapped to regular ``P3d`` (-3.5); 4-atom phenol is
           ``N6d`` (+1.0).
         - ``ccO`` / ``C=CO`` (3-atom phenol/enol): table ``-4.2`` (unsuffixed
           ``SN6``) snapped to ``SP1d`` (-3.7); donor form is ``SN6d`` (-2.5).
         - ``cO`` (2-atom phenolic -OH): ``TN5d`` (-2.8) corrects systematic
           hydrophilic bias of ``TN6d`` (-4.1).
         - ``CO`` (2-atom aliphatic alcohol): table ``-7.2`` (unsuffixed
           ``TP1``) snapped to ``TP2d`` (-6.8); donor form is ``TP1d`` (-5.0).
         - ``NN`` (substituted hydrazine/hydrazone): table ``-7.8`` (free
           hydrazine ``TP3d``) is overly hydrophilic; ``TN5d`` (-2.8).
         - ``NS(=O)=O`` / ``N[SH](=O)=O`` (primary sulfonamide): matches the
           Martini 3 sulfonamide entries (``P3d``, -3.5) instead of falling
           back to ``P5d`` (-7.0).
         - ``CC(C)C`` (compact tert-butyl / branched 4-C substituent): ``C5``
           (11.2) instead of free isobutane ``C2`` (14.8).
         - ``C=C`` fully inside a ring (quinones/enones/cyclic alkenes): ``TC5``
           (4.5, matching Martini 3 expert ``BZQU``) instead of ``TC4`` (6.4).
    """
    if hbond_a is None or hbond_d is None:
        return None

    # 1. Acceptor-only ether / ester / acetal oxygen fragments
    if hbond_a > 0 and hbond_d == 0:
        if lookup_key in ("CO", "OC", "cO"):
            return -3.1 if all_in_ring else -1.4
        if lookup_key in ("CCO", "OCC", "COC"):
            return -1.8 if all_in_ring else 0.2
        if lookup_key in ("CC(C)O", "CC(O)C"):
            return 3.8

    # 2. Alcohols and phenols (hbond_d > 0)
    if hbond_d > 0:
        # 2-atom phenolic -OH -> TN5d (-2.8)
        if lookup_key == "cO":
            return -2.8
        # 2-atom aliphatic alcohol -> TP1d (-5.0) instead of unsuffixed TP1 (-7.2 -> TP2d)
        if lookup_key in ("CO", "OC"):
            return -5.0
        # 3-atom phenolic/enol -> SN6d (-2.5) instead of unsuffixed SN6 (-4.2 -> SP1d)
        if lookup_key in ("ccO", "C=CO"):
            return -2.5
        # 4-atom phenolic fragment -> N6d (+1.0) instead of 3-atom SN6 (-4.2 -> P3d)
        if lookup_key in ("cc(c)O", "cccO"):
            return 1.0
        # Secondary alcohol CC(C)O / CC(O)C
        if lookup_key in ("CC(C)O", "CC(O)C"):
            return -2.0

    # 3. Carboxylic acid vs. acyclic ester / cyclic lactone
    if lookup_key in ("O=CO", "OC=O", "C(=O)O"):
        if hbond_d > 0:
            return -5.4
        if hbond_a > 0:
            return -1.2 if in_ring else 1.1

    # 4. Secondary dialkylamine CNC -> SN6d (-2.5) instead of unsuffixed SN1 (3.6 -> SN2d)
    if lookup_key == "CNC" and hbond_d > 0:
        return -2.5

    # 5. Substituted hydrazine / hydrazone NN -> TN5d (-2.8) instead of free hydrazine TP3d (-7.8)
    if lookup_key == "NN" and hbond_d > 0:
        return -2.8

    # 6. Primary sulfonamide NS(=O)=O / N[SH](=O)=O -> P3d (-3.5)
    if lookup_key in ("NS(=O)=O", "N[SH](=O)=O", "O=S(=O)N", "O=[SH](=O)N") and hbond_d > 0:
        return -3.5

    # 7. Compact branched 4-C substituent (tert-butyl / isobutyl) -> C5 (11.2) instead of C2 (14.8)
    if lookup_key == "CC(C)C" and hbond_a == 0 and hbond_d == 0:
        return 11.2

    # 8. Ring-embedded alkene C=C (quinones, enones, cyclic alkenes) -> TC5 (4.5) instead of TC4 (6.4)
    if lookup_key == "C=C" and all_in_ring and hbond_a == 0 and hbond_d == 0:
        return 4.5

    return None


# =============================================================================
# 3. Fragment Extraction, logP Lookup & Bead-Type Selection
# =============================================================================

@lru_cache(maxsize=8)
def load_logp_table(logp_file: str) -> dict[str, float]:
    """Read and cache ``logP_smi_extended.dat`` (last-entry-wins, matching legacy loader)."""
    logp_data: dict[str, float] = {}
    try:
        with open(logp_file, "r", encoding="utf-8") as fh:
            for line in fh:
                stripped = line.strip()
                if not stripped:
                    continue
                parts = stripped.split()
                if len(parts) >= 2:
                    logp_data[parts[0]] = float(parts[1])
    except Exception as exc:
        logger.error("An error occurred while reading the logP file %s: %s", logp_file, exc)
    return logp_data


def _canonicalize_smiles_no_stereo(smi: str) -> Optional[str]:
    """Return stereo-stripped canonical SMILES, or None if not standalone-parseable."""
    try:
        with rdBase.BlockLogs():
            mol = Chem.MolFromSmiles(smi)
        if mol is None:
            return None
        return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)
    except Exception:
        return None


@lru_cache(maxsize=8)
def load_canonical_logp_table(logp_file: str) -> dict[str, float]:
    """Build a stereo-stripped canonical SMILES lookup cache from ``load_logp_table``."""
    raw_table = load_logp_table(logp_file)
    canon_data: dict[str, float] = {}
    for key, val in raw_table.items():
        canon = _canonicalize_smiles_no_stereo(key)
        if canon:
            canon_data[canon] = val
    return canon_data


def cyclic_smi_conversion(smi: str) -> str:
    """Convert lowercase aromatic fragment SMILES into Kekule-safe uppercase SMILES."""
    smi = smi.replace("ccc", "CC=C")
    smi = smi.replace("cc", "C=C")
    smi = smi.replace("c", "C")
    smi = smi.replace("n", "N")
    smi = smi.replace("s", "S")
    smi = smi.replace("o", "O")
    return smi


def substruct2smi(bead, molecule, at_counts={}):
    """Substructure to SMILES conversion; also returns Wildman-Crippen logP and formal charge."""
    logger.debug("Entering substruct2smi() for bead %s", bead)
    frag = rdchem.EditableMol(molecule)

    num_atoms = molecule.GetNumAtoms()
    # First delete all hydrogens
    for i in range(num_atoms):
        if molecule.GetAtomWithIdx(i).GetSymbol() == "H":
            submol = frag.GetMol()
            for j in range(submol.GetNumAtoms()):
                if (
                    molecule.GetConformer().GetAtomPosition(i)[0]
                    == submol.GetConformer().GetAtomPosition(j)[0]
                ):
                    frag.RemoveAtom(j)
    n_heavy = frag.GetMol().GetNumAtoms()

    # Then delete heavy atoms that aren't part of the CG bead
    for atom_idx in range(n_heavy):
        if atom_idx not in bead:
            submol = frag.GetMol()
            for j in range(submol.GetNumAtoms()):
                if (
                    molecule.GetConformer().GetAtomPosition(atom_idx)[0]
                    == submol.GetConformer().GetAtomPosition(j)[0]
                ):
                    frag.RemoveAtom(j)

    wc_log_p = rdMolDescriptors.CalcCrippenDescriptors(frag.GetMol())[0]
    chg = 0
    for i in bead:
        chg += molecule.GetAtomWithIdx(i).GetFormalCharge()

    smi = Chem.MolToSmiles(Chem.rdmolops.AddHs(frag.GetMol(), addCoords=True))
    converted_smi = False
    real_smi = None
    if "c" in smi or "n" in smi or "s" in smi:
        converted_smi = True
        real_smi = smi
        smi = cyclic_smi_conversion(smi)
    return smi, wc_log_p, chg, converted_smi, real_smi


def convert_log_k(log_k: float) -> float:
    """Convert log_{10}K to free energy (in kJ/mol)."""
    val = 0.008314 * 300.0 * log_k / math.log10(math.exp(1))
    logger.debug("free energy %7.4f kJ/mol", val)
    return val


def mad(bead_type: str, delta_f: float, in_ring: bool = False) -> float:
    """Absolute difference between tabulated bead delta_f and target delta_f."""
    return math.fabs(DELTA_F_TYPES[bead_type] - delta_f)


def count_letters(s: str) -> int:
    """Count heavy atoms in a fragment SMILES string (skips explicit ``H`` tokens)."""
    count = 0
    i = 0
    while i < len(s):
        if s[i : i + 2] in ("Cl", "Br", "Si", "Be", "Li", "Mg", "Ca", "Na"):
            count += 1
            i += 2
        elif s[i] == "H":
            i += 1
        elif s[i].isalpha():
            count += 1
            i += 1
        else:
            i += 1
    return count


def find_closest_logPvalue(value: float, keyslist: list[str], in_ring: bool) -> Optional[str]:
    """Return the bead type from ``keyslist`` whose tabulated delta_f is closest to ``value``."""
    closest_key = None
    closest_diff = float("inf")
    for key in keyslist:
        if key in DELTA_F_TYPES:
            diff = mad(key, value, in_ring)
            if diff < closest_diff:
                closest_key = key
                closest_diff = diff
    return closest_key


def determine_bead_type(
    delta_f: float,
    charge: int,
    hbonda: int,
    hbondd: int,
    in_ring: bool,
    smi_frag: str,
) -> Optional[str]:
    """Determine Martini 3 CG bead type from delta_f, charge, H-bond counts, ring status, and SMILES."""
    bead_type: Optional[str] = None
    if charge < -2 or charge > +2:
        logger.error("Charge is too large: %s", charge)
        sys.exit(1)

    n_heavy = count_letters(str(smi_frag))
    if charge != 0:
        if charge == -2:
            if n_heavy == 2:
                bead_type = "TD"
            elif n_heavy == 3:
                bead_type = "SD"
            elif n_heavy > 3:
                bead_type = " D"
        else:
            othertypes_q: list[str] = []
            if n_heavy == 2:
                othertypes_q = ["TQ1", "TQ2", "TQ3", "TQ4", "TQ5"]
            elif n_heavy == 3:
                othertypes_q = ["SQ1", "SQ2", "SQ3", "SQ4", "SQ5"]
            elif n_heavy > 3:
                othertypes_q = ["Q1", "Q2", "Q3", "Q4", "Q5"]
            bead_type = find_closest_logPvalue(delta_f, othertypes_q, in_ring)
    else:
        if hbonda > 0 or hbondd > 0:
            other_types_npa: list[str] = []
            other_types_npd: list[str] = []
            if n_heavy == 2:
                other_types_npa = [
                    "TN1a", "TN2a", "TN3a", "TN4a", "TN5a", "TN6a",
                    "TP1a", "TP2a", "TP3a", "TP4a", "TP5a", "TP6a",
                ]
                other_types_npd = [
                    "TN1d", "TN2d", "TN3d", "TN4d", "TN5d", "TN6d",
                    "TP1d", "TP2d", "TP3d", "TP4d", "TP5d", "TP6d",
                ]
            elif n_heavy == 3:
                other_types_npa = [
                    "SN1a", "SN2a", "SN3a", "SN4a", "SN5a", "SN6a",
                    "SP1a", "SP2a", "SP3a", "SP4a", "SP5a", "SP6a",
                ]
                other_types_npd = [
                    "SN1d", "SN2d", "SN3d", "SN4d", "SN5d", "SN6d",
                    "SP1d", "SP2d", "SP3d", "SP4d", "SP5d", "SP6d",
                ]
            elif n_heavy > 3:
                other_types_npa = [
                    "N1a", "N2a", "N3a", "N4a", "N5a", "N6a",
                    "P1a", "P2a", "P3a", "P4a", "P5a", "P6a",
                ]
                other_types_npd = [
                    "N1d", "N2d", "N3d", "N4d", "N5d", "N6d",
                    "P1d", "P2d", "P3d", "P4d", "P5d", "P6d",
                ]

            if hbonda > 0 and hbondd == 0:
                bead_type = find_closest_logPvalue(delta_f, other_types_npa, in_ring)
            if hbonda >= 0 and hbondd > 0:
                bead_type = find_closest_logPvalue(delta_f, other_types_npd, in_ring)
        else:
            other_types: list[str] = []
            if n_heavy == 2:
                other_types = [
                    "TP6", "TP5", "TP4", "TP3", "TP2", "TP1",
                    "TC6", "TC5", "TC4", "TC3", "TC2", "TC1",
                    "TN6", "TN5", "TN4", "TN3", "TN2", "TN1",
                ]
                if not in_ring:
                    other_types.remove("TC5")
            elif n_heavy == 3:
                other_types = [
                    "SP6", "SP5", "SP4", "SP3", "SP2", "SP1",
                    "SC6", "SC5", "SC4", "SC3", "SC2", "SC1",
                    "SN6", "SN5", "SN4", "SN3", "SN2", "SN1",
                ]
            elif n_heavy > 3:
                other_types = [
                    "P6", "P5", "P4", "P3", "P2", "P1",
                    "C6", "C5", "C4", "C3", "C2", "C1",
                    "N6", "N5", "N4", "N3", "N2", "N1",
                ]
            bead_type = find_closest_logPvalue(delta_f, other_types, in_ring)

    for hal in ("Cl", "Br", "F", "I"):
        if hal in str(smi_frag):
            hal_types: list[str] = []
            if n_heavy == 2:
                hal_types = ["TX4", "TX3", "TX2", "TX1"]
            elif n_heavy == 3:
                hal_types = ["SX4", "SX3", "SX2", "SX1"]
            elif n_heavy > 3:
                hal_types = ["X4", "X3", "X2", "X1"]
            bead_type = find_closest_logPvalue(delta_f, hal_types, in_ring)

    return bead_type


def smi2alogps(
    forcepred,
    smi,
    wc_log_p,
    bead,
    converted_smi,
    real_smi,
    logp_file=None,
    trial=False,
    hbond_a: Optional[int] = None,
    hbond_d: Optional[int] = None,
    in_ring: bool = False,
    all_in_ring: bool = False,
    allow_web: bool = False,
) -> tuple[float, str]:
    """Return water/octanol partitioning free energy (kJ/mol) for a fragment SMILES."""
    logger.debug("Entering smi2alogps()")

    if not logp_file:
        logp_file = os.path.join(os.path.dirname(__file__), "logP_smi_extended.dat")
    if bead != "MOL":
        lookup_smi = real_smi if converted_smi else smi

        ctx_delta_f = resolve_context_delta_f(
            lookup_smi,
            hbond_a=hbond_a,
            hbond_d=hbond_d,
            in_ring=in_ring,
            all_in_ring=all_in_ring,
        )
        if ctx_delta_f is not None:
            return (ctx_delta_f, "")

        logp_data: dict[str, float] = {}
        if isinstance(logp_file, str) and logp_file:
            logp_data = load_logp_table(logp_file)
        else:
            logger.error("Invalid file name: %s", logp_file)

        if lookup_smi in logp_data:
            return (float(logp_data[lookup_smi]), "")
        if converted_smi and smi in logp_data:
            return (float(logp_data[smi]), "")
        if lookup_smi == "O=[NH+][O-]" and "O=[N+][O-]" in logp_data:
            return (float(logp_data["O=[N+][O-]"]), "")
        if not converted_smi and isinstance(logp_file, str) and logp_file:
            canon = _canonicalize_smiles_no_stereo(lookup_smi)
            if canon:
                canon_data = load_canonical_logp_table(logp_file)
                if canon in canon_data:
                    return (float(canon_data[canon]), "")
        smi = lookup_smi

    if converted_smi and real_smi is not None:
        smi = real_smi

    if not allow_web:
        log_p = wc_log_p if forcepred else 0.0
        return (convert_log_k(log_p), "; Wildman-Crippen (offline)")

    try:
        session = requests.session()
        url = "http://vcclab.org/web/alogps/calc?SMILES=" + str(smi.replace("#", "%23"))
        logger.info("[bead %s] Sending to server: SMILES=%s", str(bead), str(smi))
        req = session.get(url, timeout=15)
        logger.info(
            "[bead %s] Server responded (status=%s, content_length=%s)",
            str(bead),
            req.status_code,
            len(req.content) if req.content else 0,
        )
    except requests.exceptions.Timeout:
        logger.error("[bead %s] Server request TIMED OUT after 15s for SMILES=%s", str(bead), str(smi))
        if forcepred:
            return (convert_log_k(wc_log_p), "; Wildman-Crippen (server timeout)")
        return (convert_log_k(0.0), "; ALOGPS undefined (server timeout)")
    except requests.exceptions.ConnectionError:
        logger.error("[bead %s] Connection error to vcclab.org for SMILES=%s", str(bead), str(smi))
        if forcepred:
            return (convert_log_k(wc_log_p), "; Wildman-Crippen (connection error)")
        return (convert_log_k(0.0), "; ALOGPS undefined (connection error)")
    except Exception:
        logger.error("[bead %s] Unexpected error for SMILES=%s", str(bead), str(smi))
        sys.exit(1)

    doc = BeautifulSoup(req.content, "lxml")
    soup = doc.prettify()
    found_mol_1 = False
    log_p = None
    for line in soup.split("\n"):
        parts = line.split()
        if "mol_1" in parts:
            log_p = float(parts[parts.index("mol_1") + 1])
            found_mol_1 = True
            break

    if not found_mol_1 or log_p is None:
        if forcepred:
            if trial:
                sys.stderr.write(
                    f"; Warning: bead ID {bead} predicted from Wildman-Crippen. Fragment {smi}\n"
                )
            log_p = wc_log_p
        else:
            log_p = 0.0
    return (convert_log_k(log_p), "; ALOGPS defined bead")


def get_bead_types(
    mapping,
    molecule,
    hbonda,
    hbondd,
    logp_file=None,
    forcepred: bool = True,
    allow_web: bool = False,
):
    """Determine Martini 3 bead types from atomistic bead fragment SMILES and context."""
    logger.info("Determining bead types")
    bead_types = []
    bead_smiles = []
    bead_atomnames = []
    charges = []

    element_counts = defaultdict(int)
    atomnames = []
    for atom in molecule.GetAtoms():
        symbol = atom.GetSymbol()
        element_counts[symbol] += 1
        atomnames.append(f"{symbol}{element_counts[symbol]}")

    ring_atoms = molecule.GetRingInfo().AtomRings()
    ring_atoms_flat = {at for ring in ring_atoms for at in ring}

    for idx, bead in enumerate(mapping):
        smi_frag, wc_log_p, charge, converted_smi, real_smi = substruct2smi(bead, molecule)
        logger.info("Bead %d/%d: atoms=%s, SMILES=%s, charge=%s", idx + 1, len(mapping), bead, smi_frag, charge)
        if "." in smi_frag:
            logger.info(
                "Fragment SMILES contains a dot ('.'), your atoms in bead %s: %s are disconnected. Skipping.",
                bead,
                smi_frag,
            )
            raise ValueError

        hbond_a_flag = sum(1 for at in hbonda if at in bead)
        hbond_d_flag = sum(1 for at in hbondd if at in bead)
        in_ring = any(at in ring_atoms_flat for at in bead)
        all_in_ring = bool(bead) and all(at in ring_atoms_flat for at in bead)
        lookup_smi = real_smi if converted_smi else smi_frag

        explicit_bt = resolve_explicit_bead_override(
            lookup_smi,
            smi_frag,
            charge=charge,
            hbond_a=hbond_a_flag,
            hbond_d=hbond_d_flag,
            in_ring=in_ring,
            all_in_ring=all_in_ring,
        )
        if explicit_bt is not None:
            bead_type = explicit_bt
        else:
            if charge == 0:
                alogps, _ = smi2alogps(
                    forcepred,
                    smi_frag,
                    wc_log_p,
                    idx + 1,
                    converted_smi,
                    real_smi,
                    logp_file,
                    hbond_a=hbond_a_flag,
                    hbond_d=hbond_d_flag,
                    in_ring=in_ring,
                    all_in_ring=all_in_ring,
                    allow_web=allow_web,
                )
            else:
                alogps = 0.0
            bead_type = determine_bead_type(alogps, charge, hbond_a_flag, hbond_d_flag, in_ring, smi_frag)

        atomsnames_str = ", ".join(atomnames[i] for i in bead)
        bead_types.append(bead_type)
        bead_smiles.append(smi_frag)
        bead_atomnames.append(atomsnames_str)
        charges.append(charge)

    return bead_types, bead_smiles, bead_atomnames, charges
