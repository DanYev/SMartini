import logging
import math
import os
import random
import sys
import numpy as np
import requests
from collections import defaultdict
from copy import deepcopy
from itertools import chain
from typing import Any, Optional
from bs4 import BeautifulSoup
from rdkit import Chem, RDConfig
from rdkit.Chem import AllChem, ChemicalFeatures, rdMolDescriptors, rdchem

from .config import CFG
from . import nonbonded, output, partitioning
from .nonbonded import (
    DELTA_F_TYPES,
    EXPLICIT_BEAD_OVERRIDES,
    convert_log_k,
    count_letters,
    cyclic_smi_conversion,
    determine_bead_type,
    find_closest_logPvalue,
    get_bead_types,
    mad,
    read_delta_f_types,
    resolve_context_delta_f,
    smi2alogps,
    substruct2smi,
)
from .sanifix4 import AdjustAromaticNs
from .topology import Topology, run_bartender

logger = logging.getLogger(__name__)


class CG_molecule:
    """Coarse-grain a single small molecule to a Martini 3 bead representation.

    Workflow
    --------
    1. Embed the AA molecule and optimize its geometry (MMFF).
    2. Build heavy-atom and all-atom graph representations.
    3. Enumerate candidate bead mappings via fragment-based partitioning.
    4. For each candidate mapping (best first):
       a. Optionally symmetrize ring mappings.
       b. Assign Martini 3 bead types from per-bead SMILES and logP.
       c. Compute bead coordinates as atom-group centres of geometry.
       d. Build the full topology (bonds, angles, dihedrals, virtual sites).
       e. Accept the first mapping that passes all validation checks.
    5. Expose topology and coordinates for ITP/GRO/PDB output.

    The mapping search is halted at the first valid solution; all remaining
    candidates are discarded.  The quality of the result therefore depends
    heavily on the sorting/filtering in `partitioning.generate_mappings`.
    """

    # Initialize feature factory for feature extraction
    _fdefName = os.path.join(RDConfig.RDDataDir, "BaseFeatures.fdef")
    _factory = ChemicalFeatures.BuildFeatureFactory(_fdefName)  # type: ignore[attr-defined]

    # NOTE: These helpers are static because they don't depend on instance state.
    # Keeping them on the class groups mapping logic in one place.

    def __init__(self, molecule, mol_smi, molname,
        specify_beads=None, min_beads=None, max_beads=None,
        use_vsites=True, symmetrize_rings: bool | list[int] | None = False, forcepred=True, raw_molecule=None,
        bartenderfname=None, bartender=None, logp_file_name="logP_smi_extended.dat",
        allow_web: bool = False,
        bead_gnn_model: Optional[str] = None,
        bead_gnn_max_step: Optional[int] = None):
        """Initialise and immediately run the full coarse-graining workflow.

        Parameters
        ----------
        molecule : rdkit.Chem.Mol
            Pre-built RDKit molecule (with or without hydrogens).
        mol_smi : str
            SMILES string of the molecule; used for logP prediction.
        molname : str
            Short identifier written into all output files.
        specify_beads : list[list[int]], optional
            Constrain the search so that each inner list of atom indices must
            end up in the same bead.
        min_beads, max_beads : int, optional
            Hard bounds on the number of CG beads; ``None`` means unconstrained.
        use_vsites : bool, optional
            Build virtual-site entries for ring centres when applicable.
        symmetrize_rings : bool, optional
            Generate rotationally shifted variants of ring mappings to avoid
            arbitrary symmetry-breaking in the bead assignment.
        forcepred : bool, optional
            Use ML-based logP prediction; if False falls back to Wildman-Crippen.
        raw_molecule : rdkit.Chem.Mol, optional
            Original molecule before any modifications (used for coordinate
            extraction).  Defaults to ``molecule`` when not supplied.
        bartenderfname : str, optional
            Path for Bartender topology output; Bartender output is skipped if None.
        bartender : bool, optional
            Enable Bartender output generation.
        logp_file_name : str, optional
            Filename of the logP reference table bundled with the package.
        """
        # NOTE _ha refers to heavy atoms, _aa refers to all atoms (including hydrogens),

        # Store all arguments as instance attributes
        # AutoM3 new arguments : mol_smi, simple_model, bartenderfname, bartender, logp_file
        self.molecule = molecule
        self.smiles = mol_smi
        self.molname = molname
        self.specify_beads = specify_beads
        self.min_beads = min_beads
        self.max_beads = max_beads
        self.raw_molecule = raw_molecule
        self.use_vsites = use_vsites
        self.symmetrize_rings = symmetrize_rings
        self.forcepred = forcepred
        self.allow_web = allow_web
        if bead_gnn_model is not None and str(bead_gnn_model).strip().lower() not in ("", "none", "off", "false", "null"):
            self.bead_gnn_model: Optional[str] = str(bead_gnn_model).strip()
        else:
            self.bead_gnn_model = None
        self.bead_gnn_max_step = bead_gnn_max_step
        self.logp_file = os.path.join(os.path.dirname(__file__), logp_file_name)
        
        # Initialize state attributes
        self.ha_list: Any = None
        self.ha_bonds: Any = None
        self.aa_coords: Any = None
        self.ring_atoms: list[list[int]] = []
        self.ring_atoms_flat: list[int] = []
        self.is_arom: bool = False
        self.num_arom: int = 0
        self.hbond_a: Any = None
        self.hbond_d: Any = None
        self.list_bonds: Any = None
        self.neighbors: Any = None
        self.mapping: Any = None
        self.aa_mapping: list[Any] = []
        self.max_attempts: int = 0
        self.partitioning: dict[Any, Any] = {}
        self.bead_names: list[Any] = []
        self.bead_coords: list[Any] = []
        self.ga_graph: Any = None
        self.aa_graph: dict[str, Any] = {}
        # Initialize topology early so it can be updated throughout
        self.topology = Topology(molname=self.molname, mol_smi=self.smiles, nrexcl=2)
        self.force_map = False

        logger.info("Initiating coarse-graining for '%s' (forcepred=%s)", self.molname, self.forcepred)
        # INITIALIZE THE AA MOLECULE
        self.molecule = Chem.Mol(self.molecule)
        if self.molecule.GetNumConformers() == 0:
            logger.info("Embedding the AA molecule + MMFF optimization")
            AllChem.EmbedMolecule(self.molecule, randomSeed=1)  # type: ignore[attr-defined]
            AllChem.MMFFOptimizeMolecule(self.molecule, maxIters=1000, mmffVariant='MMFF94s')  # type: ignore[attr-defined]
        if not self.raw_molecule:
            self.raw_molecule = self.molecule  
        self.conformer = self.raw_molecule.GetConformer()

        # TODO: HA and AA / RAW and MOLECULE are messy now
        self.ha_list, self.ha_bonds = self.build_ha_graph()  # Heavy atom graph for partitioning
        self.ha_neighbors = [[n.GetIdx() for n in a.GetNeighbors() if n.GetAtomicNum() > 1] for a in self.ha_list]

        # Extract features and build all-atom graph structure
        self.feats = self.extract_features()
        self.aa_graph = self.build_aa_graph()
        
        # Populate attributes from aa_graph
        self.list_aa = self.aa_graph["list_aa"]
        self.list_aa_names = self.aa_graph["list_aa_names"]
        self.conf = self.aa_graph["conf"]
        self.aa_coords = self.aa_graph["aa_coords"]
        self.ring_atoms = self.aa_graph["ring_atoms"]
        self.ring_atoms_flat = self.aa_graph["ring_atoms_flat"]
        self.is_arom = self.aa_graph["is_aromatic"]
        self.num_arom = self.aa_graph["num_aromatic"]
        self.hbond_a = self.aa_graph["hbond_a"]
        self.hbond_d = self.aa_graph["hbond_d"]
        self.list_bonds = self.aa_graph["bonds"]
        
        # self.output_aa(f"{self.molname}_aa.gro") 
        logger.info("Detected %d heavy atoms", len(self.ha_list))
        logger.info("Ring atoms: %d (aromatic=%s, aromatic_count=%d)", 
                    len(self.ring_atoms_flat), 
                    self.is_arom, 
                    self.num_arom)


    def process(self):
        """Run the mapping search and populate topology on the first valid result.

        The search iterates over candidate mappings produced by
        `partitioning.generate_mappings` (sorted best-first) and halts as soon
        as one passes all downstream checks:
        - bead-type assignment succeeds (SMILES extraction + logP lookup),
        - topology build produces a consistent bonded term list.

        Side-effects
        ------------
        On success sets ``self.mapping``, ``self.topology``, ``self.bead_coords``,
        ``self.bead_names``, and ``self.aa_mapping``.
        """
        # Find coarse-grained bead positions
        mappings = partitioning.generate_mappings(
                self.molecule, 
                min_beads=self.min_beads,
                max_beads=self.max_beads,
            )

        attempt = -1
        self.max_attempts = len(mappings) 

        logger.info("Going through the candidate mappings")
        for mapping in mappings:

            attempt += 1
            if attempt % 100 == 0:  # Log every 100 attempts
                logger.info("Attempt %d/%d", attempt, self.max_attempts)
                logger.info(mapping)

            # NOT NEEDED ANYMORE BUT USEFUL FOR DEBUGGING 
            mapping_dict = {}
            try:
                mapping_dict = {idx: bead for idx, bead in enumerate(mapping)}
                self.partitioning = partitioning.invert_mapping_dictionary(mapping_dict)
            except Exception:
                logger.warning("Failed to create partitioning dictionary for attempt %d: %s", attempt, mapping)
                # continue
            logger.debug("Attempt %d/%d: trying %d CG beads", attempt + 1, self.max_attempts, len(mapping))

            # Symmetrize and filter
            self.mapping = mapping
            if self.symmetrize_rings:
                sym_mapping = self.symmetrize_rings_in_mapping(mapping)
            else:
                sym_mapping = mapping
            if self.specify_beads:
                bead_present = [any(set(bead) == set(ag) for bead in sym_mapping) for ag in self.specify_beads]
                if not all(bead_present):
                    logger.info("Skipping mapping because it does not contain all specified atoms in the same bead")
                    continue

            # IF ATOM OF A BEAD IS IN A RING, ADD ALL ATOMS OF THIS BEAD TO THE RING ATOMS
            # for connectivity purposes
            extended_ring_atoms = deepcopy(self.ring_atoms) or []
            for ring in extended_ring_atoms:
                for atom_idx in ring:
                    for bead_idx, atom_indices in mapping_dict.items():
                        if atom_idx in atom_indices:
                            # Add all atoms in this bead to self.ring_atoms_flat
                            for at in atom_indices:
                                if at not in ring:
                                    ring.append(at)
            ringbeads = []
            for ring in extended_ring_atoms:
                new_ring = []
                for atom_idx in ring:
                    for bead_idx, atom_indices in mapping_dict.items():
                        if atom_idx in atom_indices and bead_idx not in new_ring:
                            new_ring.append(bead_idx)
                            new_ring.sort()
                ringbeads.append(new_ring)

            # Get bead types based on mapping and features of the atoms in each bead
            try:
                logger.info("Attempt %d: calling get_bead_types with mapping: %s", attempt, mapping)
                bead_types, bead_smiles, bead_atomnames, charges = get_bead_types(
                    mapping=mapping,
                    molecule=self.molecule,
                    hbonda=self.hbond_a,
                    hbondd=self.hbond_d,
                    logp_file=self.logp_file,
                    allow_web=self.allow_web,
                )
            except Exception as e:
                continue  # If get_bead_types fails for any reason, skip to the next mapping
            logger.info("Assigned bead types: %s", bead_types)

            # Extract position of coarse-grained beads
            logger.info("Extracting coordinates for CG beads")
            self.aa_mapping = self.get_aa_mapping(sym_mapping)  # Update mapping to include hydrogens in the same bead as their heavy atom neighbors
            self.bead_coords = self.get_bead_coords(mapping=self.aa_mapping)  # Get bead coordinates based on AA mapping
            logger.info("Partitioned atoms into %d beads", len(self.bead_coords))

            # Build the topology instance for this mapping
            logger.info("Building Atoms...")
            topo = Topology(molname=self.molname, mol_smi=self.smiles)
            topo.bead_atomnames = bead_atomnames
            topo.bead_smiles = bead_smiles
            topo.charges = charges
            topo.ringbeads = ringbeads
            topo.build_atoms(
                mapping=mapping,
                bead_types=bead_types,
                bead_coords=self.bead_coords,
                molecule=self.molecule, 
                molname=self.molname,
            )
            self.bead_names = topo.names

            # Check additivity between fragments and entire molecule
            # if not self.check_additivity(bead_types):
            #     continue
            
            logger.info("Success mapping found on attempt %d", attempt)
            self.topology = topo
            self.build_topology(mapping)
            if self.bead_gnn_model:
                bead_types = self.refine_bead_types_with_gnn()
            self.update_topology(mapping, bead_types, attempt)
            break

    def refine_bead_types_with_gnn(self) -> list[str]:
        """Refine initial bead types using the configured constrained GNN checkpoint."""
        from .bead_gnn import refine_bead_types

        assert self.bead_gnn_model is not None
        init_types = list(self.topology.types[: self.topology.nbeads])
        cg_edges: list[tuple[int, int, float, int, int, int]] = []
        for entry in self.topology.bonds:
            is_diag = 1 if any(isinstance(x, str) and "ring_diagonal" in x for x in entry) else 0
            cg_edges.append((int(entry[0]), int(entry[1]), float(entry[3]), 1, 0, is_diag))
        for entry in self.topology.constraints:
            is_diag = 1 if any(isinstance(x, str) and "ring_diagonal" in x for x in entry) else 0
            cg_edges.append((int(entry[0]), int(entry[1]), float(entry[3]), 0, 1, is_diag))

        new_types = refine_bead_types(
            self.raw_molecule,
            self.aa_mapping,
            init_types,
            cg_edges,
            ring_beads=self.topology.ringbeads,
            model_path=self.bead_gnn_model,
            max_step=self.bead_gnn_max_step,
        )
        changes = self.topology.apply_bead_types(new_types, origin_prefix="gnn")
        self.bead_names = list(self.topology.names)

        if changes:
            df_map = read_delta_f_types()
            if all(bt in df_map for bt in init_types) and all(bt in df_map for bt in new_types):
                dg_before = sum(df_map[bt] for bt in init_types)
                dg_after = sum(df_map[bt] for bt in new_types)
                logger.info(
                    "GNN (%s) refined %d/%d beads: %s | additive ΔG: %.2f -> %.2f kJ/mol",
                    self.bead_gnn_model,
                    len(changes),
                    len(init_types),
                    ", ".join(f"{idx+1}:{old}->{new}" for idx, old, new in changes),
                    dg_before,
                    dg_after,
                )
            else:
                logger.info(
                    "GNN (%s) refined %d/%d beads: %s",
                    self.bead_gnn_model,
                    len(changes),
                    len(init_types),
                    ", ".join(f"{idx+1}:{old}->{new}" for idx, old, new in changes),
                )
        else:
            logger.info("GNN (%s) kept all %d initial bead types unchanged.", self.bead_gnn_model, len(init_types))
        return new_types


    def extract_features(self):
        """Extract RDKit chemical features (H-bond donors/acceptors) for bead-type assignment."""
        logger.debug("Entering extract_features()")
        features = CG_molecule._factory.GetFeaturesForMol(self.molecule)
        return features


    def build_aa_graph(self):
        """Build the all-atom graph used throughout the solver.

        Collects atom names, 3D coordinates, fused ring systems, aromaticity
        flags, H-bond donor/acceptor lists, and heavy-atom bond list into one
        dict so the rest of the class has a single source of truth.
        """
        logger.debug("Entering build_aa_graph()")
        
        # Get list of heavy atoms and their names
        conformer = self.conformer
        num_atoms = conformer.GetNumAtoms()
        list_aa = []
        list_aa_names = []
        for i in range(num_atoms):
            atom_name = self.molecule.GetAtomWithIdx(i).GetSymbol()
            list_aa.append(i)
            list_aa_names.append(f"{atom_name}{i+1}")
        
        # Get coordinates - heavy atoms and all atoms
        aa_coords = []
        for i in range(num_atoms):
            coord = np.array([conformer.GetAtomPosition(i)[j] for j in range(3)])
            aa_coords.append(coord)
        
        # Get ring atoms (systems of joined rings)
        rings = partitioning.get_canonical_atom_rings(self.molecule)
        ring_systems = []
        for ring in rings:
            ring_atoms = set(ring)
            new_systems = []
            for system in ring_systems:
                shared = len(ring_atoms.intersection(system))
                if shared:
                    ring_atoms = ring_atoms.union(system)
                else:
                    new_systems.append(system)
            new_systems.append(ring_atoms)
            ring_systems = new_systems
        ring_atoms = sorted(sorted(ring) for ring in ring_systems)
        ring_atoms_flat = list(chain.from_iterable(ring_atoms))
        
        # Check if molecule is aromatic
        aromatic_atoms = [atom.GetIsAromatic() for atom in self.molecule.GetAtoms()]
        num_aromatic = sum(aromatic_atoms)
        is_aromatic = num_aromatic > 0
        
        # Get H-bond acceptors
        hbond_a = []
        for feat in self.feats:
            if feat.GetFamily() == "Acceptor":
                for i in feat.GetAtomIds():
                    if i not in hbond_a:
                        hbond_a.append(i)
        
        # Get H-bond donors
        hbond_d = []
        for feat in self.feats:
            if feat.GetFamily() == "Donor":
                for i in feat.GetAtomIds():
                    if i not in hbond_d:
                        hbond_d.append(i)
        
        # Get bonds between heavy atoms
        bonds = []
        for i in range(len(list_aa)):
            for j in range(i + 1, len(list_aa)):
                if self.molecule.GetBondBetweenAtoms(int(list_aa[i]), int(list_aa[j])) is not None:
                    bonds.append([list_aa[i], list_aa[j]])
        
        return {
            "list_aa": list_aa,
            "list_aa_names": list_aa_names,
            "conf": conformer,
            "aa_coords": aa_coords,
            "ring_atoms": ring_atoms,
            "ring_atoms_flat": ring_atoms_flat,
            "is_aromatic": is_aromatic,
            "num_aromatic": num_aromatic,
            "hbond_a": hbond_a,
            "hbond_d": hbond_d,
            "bonds": bonds,
        }


    def build_ha_graph(self):
        """Build the heavy-atom-only graph used by the partitioning module.

        Returns (ha_list, bonds) where bonds are undirected [i, j] pairs over
        heavy atoms only.  Hydrogens are excluded because CG mapping operates
        on heavy atoms; hydrogens are re-attached later in `get_aa_mapping`.
        """
        molecule = self.molecule
        atoms = molecule.GetAtoms()
        ha_list = [a for a in atoms if a.GetAtomicNum() > 1]
        bonds = []
        for ai in ha_list:
            for aj in ha_list:
                i = ai.GetIdx()
                j = aj.GetIdx()
                if i < j and molecule.GetBondBetweenAtoms(int(i), int(j)) is not None:
                    bonds.append([i, j])
        return ha_list, bonds


    def symmetrize_rings_in_mapping(self, mapping):
        """Generate ring-symmetrized variants of a mapping and return the first.

        Why this is needed
        ------------------
        When all atoms of a ring fall into sequential beads, the choice of
        which atom "starts" a bead is arbitrary and can break physical symmetry.
        This method produces even/odd-shifted alternatives for each qualifying
        ring (size > 5, fully contained in beads) and returns the first variant.
        If ``specify_beads`` is active, only variants that satisfy the atom-group
        constraints are considered.
        """
        def symmetrize_ring(mapping, ring, ring_bead_indices):
            mapping_dict = {idx: bead.copy() for idx, bead in enumerate(mapping)}

            shifted_even = []
            for i in range(0, len(ring), 2):
                bead = [ring[i], ring[(i + 1) % len(ring)], ring[(i + 1) % len(ring)], ring[(i + 2) % len(ring)]]
                shifted_even.append(bead)

            shifted_odd = []
            for i in range(1, len(ring) + 1, 2):
                bead = [ring[i], ring[(i + 1) % len(ring)], ring[(i + 1) % len(ring)], ring[(i + 2) % len(ring)]]
                shifted_odd.append(bead)

            def apply_shift(mapping_dict, replacement_beads):
                updated = {idx: bead.copy() for idx, bead in mapping_dict.items()}
                for bead_idx in ring_bead_indices:
                    new_bead = [x for x in replacement_beads if all(atom in x for atom in mapping_dict[bead_idx])][0]
                    updated[bead_idx] = new_bead 
                return [updated[idx] for idx in range(len(updated))]

            mapping_1 = apply_shift(mapping_dict, shifted_even)
            mapping_2 = apply_shift(mapping_dict, shifted_odd)
            return [mapping_1, mapping_2]

        molecule = self.molecule
        rings = partitioning.get_canonical_atom_rings(molecule)
        rings_to_symmetrize = [rings[i] for i in CFG.symmetrize_rings] if CFG.symmetrize_rings else []
        # go thru each ring
        sym_mappings = [mapping]
        for ring in rings_to_symmetrize:
            new_mappings = []
            for mapping in sym_mappings:
                ring_bead_indices = [
                    bead_idx for bead_idx, bead in enumerate(mapping) if all(atom in ring for atom in bead)
                ]
                ring_beads = [mapping[bead_idx] for bead_idx in ring_bead_indices]
                if flat_set(ring_beads) == set(ring) and len(ring) > 5:
                    symmetrized = symmetrize_ring(mapping, ring, ring_bead_indices)
                    new_mappings.extend(symmetrized)
            sym_mappings = new_mappings if new_mappings else sym_mappings
        # If specify_beads is set, filter sym_mappings to only those that contain all specified atoms in the same bead
        if self.specify_beads:
            mappings_with_ag = sym_mappings
            for ag in self.specify_beads:
                mappings_with_ag = [m for m in mappings_with_ag if any(all(atom in bead for atom in ag) for bead in m)]
            if mappings_with_ag:
                return mappings_with_ag[0] 
            else:
                raise ValueError(f"None of the symmetrized mappings contain all specified atoms {self.specify_beads}")
        return sym_mappings[0]


    def get_aa_mapping(self, mapping):
        """Extend a heavy-atom mapping to include hydrogens.

        Each hydrogen is assigned to the bead containing its bonded heavy atom.
        This all-atom mapping is used for computing bead centres of geometry
        from the full-resolution conformer.
        """
        aa_mapping = []
        for bead in mapping:
            bead = bead.copy()
            for atom_idx in bead:
                atom = self.molecule.GetAtomWithIdx(int(atom_idx))
                if atom.GetSymbol() != "H":
                    for neighbor in atom.GetNeighbors():
                        if neighbor.GetAtomicNum() == 1:  # If neighbor is hydrogen
                            neighbor_idx = neighbor.GetIdx()
                            if neighbor_idx not in bead:
                                bead.append(neighbor_idx) 
            aa_mapping.append(bead)
        return aa_mapping


    def get_bead_coords(self, mapping):
        """Compute bead coordinates as the centre of geometry of each atom group.

        Parameters
        ----------
        mapping : list[list[int]]
            All-atom mapping (including hydrogens) produced by `get_aa_mapping`.

        Returns
        -------
        list[numpy.ndarray]
            One (3,) position vector per bead, in Ångström.
        """
        # Extract atom coordinates
        aa_coords = []
        mol = self.raw_molecule if self.raw_molecule is not None else self.molecule
        conformer = self.conformer
        for i in range(mol.GetNumAtoms()):
            coord = np.array([conformer.GetAtomPosition(i)[j] for j in range(3)])
            aa_coords.append(coord)
        # Map
        bead_coords = []
        for bead in mapping:
            bead_cog = np.zeros(3)
            for atom_idx in bead:
                bead_cog += aa_coords[atom_idx]
            bead_cog /= len(bead)
            bead_coords.append(bead_cog)
        return bead_coords


    def check_additivity(self, beadtypes):
        """Validate the logP additivity assumption for the current mapping.

        A valid CG mapping should have the sum of per-bead transfer free
        energies (delta_f) approximately equal to the whole-molecule value.
        Returns ``True`` when the relative error is within threshold or when
        rings are present (ring additivity is less strictly enforced).
        """
        logger.info("Checking LogP additivity...")
        # If there's only one bead, don't check.
        sum_frag = 0.0
        rings = False
        logger.info("; Bead types: %s" % beadtypes)
        for bead in beadtypes:
            if bead[0] == "S" or bead[0] == "T": # AutoM3 change : added bead "T"
                rings = True
            delta_f_types = read_delta_f_types()
            sum_frag += delta_f_types[bead] #sum of free energies of beads in ring(s)
        # Wildman-Crippen log_p
        wc_log_p = rdMolDescriptors.CalcCrippenDescriptors(self.molecule)[0]
        # Get SMILES string of entire molecule

        whole_mol_dg,_ = smi2alogps(self.forcepred, self.smiles, wc_log_p, "MOL", None, None, True, allow_web=self.allow_web) # AutoM3 change : None,None=converted_smi, real_smi not needed here
        if whole_mol_dg != 0:
            m_ad = math.fabs((whole_mol_dg - sum_frag) / whole_mol_dg)
            logger.info(
                "; Mapping additivity assumption ratio: %7.4f (whole vs sum: %7.4f vs. %7.4f)"
                % (m_ad, whole_mol_dg / (-4.184), sum_frag / (-4.184))
            )
            if len(beadtypes) == 1:
                return True
            if (not rings and m_ad < 0.5) or rings:
                return True
            else:
                return False
        else:
            return False


    def build_topology(self, beads):
        """Populate the topology with bonded terms for the accepted mapping.

        Called once a valid mapping is found.  The build order matters:
        exclusions must precede virtual sites (so VS atoms inherit default
        exclusion rules), and virtual sites must precede angles/dihedrals
        (so VS beads are not included in bonded terms).
        """
        # Build bonds and constraints
        self.topology.build_bonds(ha_neighbors=self.ha_neighbors)
        # Build exclusions 
        # BEFORE virtual sites so that we can duplicate default nrexcl exclusions for virtual sites
        self.topology.build_exclusions()
        # Build virtual sites.
        # BEFORE angles and dihedrals so that they do not end up in any angles or dihedrals.
        if self.use_vsites:
            self.topology.build_virtual_sites()
        # Build angles
        self.topology.build_angles()
        # Build dihedrals
        self.topology.build_dihedrals()


    def update_topology(self, beads, bead_types, attempt):
        """Finalise topology after a successful mapping attempt.

        Stores convenience references on the topology, runs a lightweight
        sanity check on the bond/angle count.
        """
        # Store convenience references
        self.topology.aa_mapping = self.aa_mapping
        self.bead_names = self.topology.names
        
        logger.info("Final CG model: %d beads", len(self.bead_names))

        # Validation checks
        bond_list = self.topology.bonds
        const_list = self.topology.constraints
        angle_list = self.topology.angles
        
        errval = 0
        if len(bond_list) > 1 and len(angle_list) == 0:
            errval = 2
        if bond_list and angle_list:
            if (len(bond_list) + len(const_list)) < 2 and len(angle_list) > 0:
                errval = 6
            if (
                not self.ring_atoms
                and (len(bond_list) + len(const_list)) - len(angle_list) != 1
            ):
                errval = 7

        # Generate formatted outputs using topology methods
        header_write = self.topology.format_header()
        atoms_write = self.topology.format_atoms()
        bonds_write = self.topology.format_bonds()
        angles_write = self.topology.format_angles()
        dihedrals_write = self.topology.format_dihedrals()
        virtual_sites_write = self.topology.format_virtual_sites()


    def to_itp(self, itp_output=None):
        """Serialise the CG topology to GROMACS ITP format.

        Parameters
        ----------
        itp_output : str, optional
            Output file path.  Returns the ITP string when not provided.
        """
        topout = self.topology.to_itp()
        
        if itp_output:
            with open(itp_output, "w") as fp:
                fp.write(topout)
            logger.info("Wrote topology: %s", itp_output)
        else:
            return topout


    def to_aa_gro(self, aa_output=None):
        """Write the all-atom structure to a GROMACS GRO file (or return the string)."""
        # Optional all-atom output to GRO file
        aa_out = output.output_gro(self.aa_coords, self.list_aa_names, self.molname)
        if aa_output:
            with open(aa_output, "w") as fp:
                fp.write(aa_out)
        else:
            return aa_out


    def to_gro(self, cg_output=None):
        """Write the CG bead structure to a GROMACS GRO file (or return the string)."""
        # Optional coarse-grained output to GRO file
        cg_out = output.output_gro(self.bead_coords, self.bead_names, self.molname)
        if cg_output:
            with open(cg_output, "w") as fp:
                fp.write(cg_out)
        else:
            return cg_out


    def to_pdb(self, cg_output=None):
        """Output CG structure to PDB file with CONECT records from topology
        
        Parameters
        ----------
        cg_output : str, optional
            Path to output PDB file. If None, returns PDB string.
            
        Returns
        -------
        str or None
            PDB format string if cg_output is None, otherwise None
        """
        # Get bonds and constraints from topology
        bonds = self.topology.bonds if hasattr(self, 'topology') else None
        constraints = self.topology.constraints if hasattr(self, 'topology') else None
        # Generate PDB output with connectivity information
        cg_out = output.output_pdb(
            self.bead_coords, 
            self.bead_names, 
            self.molname,
            bonds=bonds,
            constraints=constraints
        )
        if cg_output:
            with open(cg_output, "w") as fp:
                fp.write(cg_out)
        else:
            return cg_out


    def output_map(self,
        map_file: Optional[str] = None,
        to_ff: str = "martini3001"
        ):
        """Write the atom-to-bead mapping file for use with external tools.

        Parameters
        ----------
        map_file : str, optional
            Output path; prints to stdout when None.
        to_ff : str, optional
            Target force-field format identifier passed to the output module.
        """
        output.output_map(self.topology, map_file, to_ff=to_ff)


def letter_occurrences(string):
    """Count letter occurences"""
    frequencies = defaultdict(lambda: 0)
    for character in string:
        if character.isalnum():
            frequencies[character.upper()] += 1
    return frequencies


def find_closest_key(dictionary, target_value): # AutoM3 function
    lst=list(dictionary.keys())
    closest_key = lst[min(range(len(lst)), key = lambda i: abs(lst[i]-target_value))]
    return closest_key


def rearrange_until_match(input_string): # AutoM3 function
    letters = [char for char in input_string if char.isalpha()]
    random.shuffle(letters)
    result_string = '-'.join(letters)
    return result_string


def gen_molecule_smi(smi):
    """Generate mol object from smiles string"""
    logger.debug("Input SMILES: %s", smi)
    errval = 0
    if "." in smi:
        logger.warning("Error. Only one molecule may be provided.")
        logger.warning(smi)
        errval = 4
        exit(1)
    # If necessary, adjust smiles for Aromatic Ns
    # Redirect current stderr in log file
    stderr_fd = None
    stderr_save = None
    # try:
    #     stderr_fileno = sys.stderr.fileno()
    #     stderr_save = os.dup(stderr_fileno)
    #     stderr_fd = open("sanitize.log", "w")
    #     os.dup2(stderr_fd.fileno(), stderr_fileno)
    # except Exception:
    #     stderr_fileno = None
    # Get smiles without sanitization
    logger.debug("Creating RDKit Mol from SMILES (sanitize=False)")
    molecule = Chem.MolFromSmiles(smi, False)
    try:
        logger.debug("Sanitizing RDKit Mol")
        cp = Chem.Mol(molecule)
        Chem.SanitizeMol(cp)

        # # Close log file and restore old sys err
        # if stderr_fileno is not None:
        #     stderr_fd.close()
        #     os.dup2(stderr_save, stderr_fileno)
        molecule = cp
    except ValueError:
        logger.warning("Bad smiles format %s found" % smi)
        logger.debug("Attempting to adjust aromatic nitrogens")
        nm = AdjustAromaticNs(molecule)

        if nm is not None:
            Chem.SanitizeMol(nm)
            molecule = nm
            smi = Chem.MolToSmiles(nm)
            logger.warning("Fixed smiles format to %s" % smi)
        else:
            logger.warning("Smiles cannot be adjusted %s" % smi)
            errval = 1
    # Continue
    logger.debug("Adding hydrogens + embedding + UFF optimization")
    if molecule is None:
        raise ValueError(f"Could not parse SMILES: {smi}")
    molecule = Chem.AddHs(molecule)
    AllChem.EmbedMolecule(molecule, randomSeed=1, useRandomCoords=True)  # type: ignore[attr-defined]  # Set Seed for random coordinate generation = 1.
    try:
        AllChem.UFFOptimizeMolecule(molecule)  # type: ignore[attr-defined]
    except ValueError as e:
        logger.warning("%s" % e)
        exit(1)
    logger.debug("Successfully generated molecule from SMILES")
    return molecule, errval


def gen_molecule_sdf(sdf):
    """Generate mol object from SD file"""
    logger.debug("Entering gen_molecule_sdf()")
    logger.info("Input SDF: %s", sdf)
    suppl = Chem.SDMolSupplier(sdf)
    logger.debug("SDF supplier length: %d", len(suppl))
    molecule = suppl[0]
    if molecule is None:
        raise ValueError(f"Could not read molecule from SDF: {sdf}")
    logger.debug("Sanitizing RDKit Mol from SDF")
    Chem.SanitizeMol(molecule)
    logger.debug("Adding hydrogens + embedding + UFF optimization")
    molecule = Chem.AddHs(molecule)
    AllChem.EmbedMolecule(molecule, randomSeed=1, useRandomCoords=True)  # type: ignore[attr-defined]  # Set Seed for random coordinate generation = 1.
    try:
        AllChem.UFFOptimizeMolecule(molecule)  # type: ignore[attr-defined]
    except ValueError as e:
        exit(1)
    logger.info("Successfully generated molecule from SDF")
    raw_molecule = suppl[0]
    return molecule, raw_molecule


def get_charge(molecule):
    """Get net charge of molecule"""
    return Chem.rdmolops.GetFormalCharge(molecule)


def get_mass(smi): # AutoM3
    """Gets real mass of atoms in smile code"""
    smi_mass=0
    atom_mass={"C":12,"O":16,"N":14,"S":32,"Cl":35,"I":127,"F":19,"Br":80,"P":31,"Si":28,"B":11,"Be":9,"Li":1,"Mg":24,"Ca":40,"K":39}
    i = 0
    while i < len(smi):
        if i < len(smi)-1 and smi[i:i+2] in atom_mass:  # Check if the current two characters form a known atom
            smi_mass += atom_mass[smi[i:i+2]]
            i += 2
        elif smi[i] in atom_mass:  # Check if the current character forms a known atom
            smi_mass += atom_mass[smi[i]]
            i += 1
        else:  # Skip unknown characters
            i += 1
    return smi_mass


def sort_nested(lst):
    """Sort a nested list of lists."""
    return sorted([sorted(sublist) for sublist in lst])


def flat_set(lst):
    """Flatten a list of lists into a set of unique elements."""
    if not lst:
        return set()
    aset = set(item for sublist in lst for item in sublist) 
    # alist = sorted(aset)
    return aset
