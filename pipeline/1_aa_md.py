"""Atomistic MD setup and production workflow for a single ligand system.

Pipeline (step 1):
1. Build solvated OpenMM system from ligand SDF/SMILES (``aa_md/system.pdb``,
   ``aa_md/system.xml``, ``aa_md/md.pdb``).
2. Run minimization, heating, equilibration, and production NPT.
3. Export aligned ligand trajectory/topology (``aa_md/topology.pdb``,
   ``aa_md/samples.xtc``) for downstream CG fitting.

Usage:
    python pipeline/1_aa_md.py [MOLNAME] [--setup-only | --md-only]
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

# Allow `python pipeline/1_aa_md.py <MOLNAME>` in addition to SM_MOLNAME.
for _arg in sys.argv[1:]:
    if not _arg.startswith("-"):
        os.environ.setdefault("SM_MOLNAME", _arg)
        break

import MDAnalysis as mda
import openmm as mm
from openff.interchange import Interchange
from openff.toolkit import ForceField, Molecule
from openmm import XmlSerializer, app, unit
from openmmforcefields.generators import SMIRNOFFTemplateGenerator

import smartini
from smartini.config import CFG
from smartini.io import assign_ligand_partial_charges, ensure_ligand_sdf
from smartini.topology import itp_has_bonded_terms

logger = logging.getLogger(__name__)
smartini.setup_logging(level=logging.INFO)

# Use configuration from config.py
ligand_name = CFG.molname
sysdir = CFG.systems_dir
wdir = CFG.wdir
aa_dir = CFG.aa_dir
system_pdb = aa_dir / "system.pdb"
system_xml = aa_dir / "system.xml"


def _save_system_to_xml(system, filename: Path) -> None:
    """Serialize an OpenMM ``System`` to XML."""
    with open(str(filename), "w", encoding="utf-8") as file:
        file.write(XmlSerializer.serialize(system))
    logger.info("Saved system to %s", filename)


def _load_system_from_xml(filename: Path):
    """Load an OpenMM ``System`` from XML."""
    with open(str(filename), "r", encoding="utf-8") as file:
        system = mm.XmlSerializer.deserialize(file.read())
    logger.info("Loaded system from %s", filename)
    return system


def process_to_ff() -> None:
    """Build and solvate the ligand AA system, then write OpenMM topology artifacts.

    Writes:
    - ``aa_md/system.pdb`` and ``aa_md/system.xml`` for simulation,
    - ``aa_md/md.pdb`` with ``CFG.aa_selection`` for trajectory output reference.
    """
    logger.info("Setting up AA system")
    logger.info("Working directory: %s", wdir)
    logger.info("AA MD directory: %s", aa_dir)
    logger.info("Processing ligand: %s", ligand_name)
    aa_dir.mkdir(parents=True, exist_ok=True)
    input_file = ensure_ligand_sdf(wdir, ligand_name, smiles=CFG.smiles)
    logger.info("Reading ligand file: %s", input_file)

    loaded = Molecule.from_file(str(input_file), allow_undefined_stereo=True)
    ligand = loaded[0] if isinstance(loaded, list) else loaded
    assign_ligand_partial_charges(ligand)
    openff_version = "openff-2.2.1"
    smirnoff = SMIRNOFFTemplateGenerator(molecules=[ligand], forcefield=openff_version)
    forcefield = app.ForceField("amber14-all.xml", "amber14/tip3pfb.xml")
    forcefield.registerTemplateGenerator(smirnoff.generator)
    ff = ForceField(f"{openff_version}.offxml")
    interchange = Interchange.from_smirnoff(ff, ligand.to_topology(), charge_from_molecules=[ligand])
    ligand_topology = interchange.to_openmm_topology()
    assert interchange.positions is not None, "Interchange missing ligand positions"
    ligand_positions = interchange.positions.to_openmm()  # type: ignore[attr-defined]
    model = app.Modeller(ligand_topology, ligand_positions)
    logger.info("Adding solvent and ions")
    model.addSolvent(
        forcefield,
        model="tip3p",
        boxShape="dodecahedron",
        padding=1.5 * unit.nanometer,
        ionicStrength=0.0 * unit.molar,
        positiveIon="Na+",
        negativeIon="Cl-",
    )
    with open(system_pdb, "w", encoding="utf-8") as file:
        app.PDBFile.writeFile(model.topology, model.positions, file, keepIds=True)
    logger.info("Generating OpenMM system topology...")
    system = forcefield.createSystem(
        model.topology,
        nonbondedMethod=app.PME,
        nonbondedCutoff=1.0 * unit.nanometer,
        constraints=app.HBonds,
        removeCMMotion=True,
        ewaldErrorTolerance=1e-5,
        rigidWater=True,
    )
    _save_system_to_xml(system, system_xml)
    logger.info("Saving reference PDB with selection: %s", CFG.aa_selection)
    mda.Universe(str(system_pdb)).select_atoms(CFG.aa_selection).write(str(aa_dir / "md.pdb"))


def _get_reporters(append: bool = False, prefix: str = "md"):
    """Get reporters for MD simulation using OpenMM reporters."""
    log_reporter = app.StateDataReporter(
        str(aa_dir / f"{prefix}.log"),
        CFG.aa_log_nout,
        step=True,
        time=True,
        potentialEnergy=True,
        kineticEnergy=True,
        temperature=True,
        speed=True,
        append=append,
    )
    err_reporter = app.StateDataReporter(
        sys.stderr,
        CFG.aa_log_nout,
        time=True,
        step=True,
        potentialEnergy=True,
        kineticEnergy=True,
        temperature=True,
        speed=True,
        append=append,
    )

    if CFG.aa_selection == "all":
        atom_subset = None
        logger.info("Setting up XTC reporter for all atoms")
    else:
        universe = mda.Universe(str(system_pdb))
        atom_subset = universe.select_atoms(CFG.aa_selection).indices.tolist()
        logger.info(
            "Setting up XTC reporter with selection '%s' (%d atoms)",
            CFG.aa_selection,
            len(atom_subset),
        )
    traj_reporter = app.XTCReporter(
        str(aa_dir / f"{prefix}.xtc"),
        CFG.aa_trj_nout,
        append=append,
        atomSubset=atom_subset,
    )
    return log_reporter, err_reporter, traj_reporter


def md_npt() -> None:
    """Run AA MD in OpenMM: minimize, heat, equilibrate, then produce trajectory."""
    logger.info("Loading the PDB file...")
    pdb = app.PDBFile(str(system_pdb))
    logger.info("Loading the XML file...")
    system = _load_system_from_xml(system_xml)
    integrator = mm.LangevinMiddleIntegrator(0, CFG.aa_gamma / unit.picosecond, 1 * unit.femtosecond)
    simulation = app.Simulation(pdb.topology, system, integrator)
    plat_name = simulation.context.getPlatform().getName()
    logger.info("Active OpenMM platform: %s", plat_name)
    if os.environ.get("SM_REQUIRE_GPU") == "1" and plat_name not in {"CUDA", "OpenCL"}:
        raise RuntimeError(
            f"SM_REQUIRE_GPU=1 is set, but OpenMM fell back to '{plat_name}' platform. "
            "Refusing to run on CPU."
        )
    simulation.context.setPositions(pdb.positions)
    reporters = _get_reporters(append=False, prefix="md")

    logger.info("Minimizing energy...")
    simulation.minimizeEnergy(maxIterations=1000)

    logger.info("Heating up...")
    n_cycles = 10
    steps_per_cycle = 1000
    for i in range(n_cycles):
        current_temp = (i + 1) * CFG.temperature * unit.kelvin / n_cycles
        simulation.integrator.setTemperature(current_temp)
        simulation.step(steps_per_cycle)

    logger.info("Equilibrating...")
    barostat = mm.MonteCarloBarostat(CFG.aa_pressure_bar * unit.bar, CFG.temperature * unit.kelvin)
    system.addForce(barostat)
    simulation.integrator.setTemperature(CFG.temperature * unit.kelvin)
    simulation.context.reinitialize(preserveState=True)
    simulation.step(10000)

    logger.info("Production...")
    simulation.integrator.setStepSize(CFG.aa_timestep_fs * unit.femtoseconds)
    simulation.context.reinitialize(preserveState=True)
    simulation.reporters = list(reporters)
    simulation.step(int(CFG.aa_total_steps))
    logger.info("Done!")


def trjconv(start: int = 0, stop: int | None = None, step: int = 1, fit: bool = True) -> None:
    """Post-process AA trajectory and write aligned sampled outputs."""
    top = aa_dir / "md.pdb"
    traj = aa_dir / "md.xtc"
    out_top = aa_dir / "topology.pdb"
    out_traj = aa_dir / "samples.xtc"
    universe = mda.Universe(str(top), str(traj))
    atom_group = universe.select_atoms(CFG.aa_selection)

    if fit:
        ref_universe = mda.Universe(str(top))
        ref_atoms = ref_universe.select_atoms(CFG.aa_selection)
        from MDAnalysis.transformations import fit_rot_trans

        universe.trajectory.add_transformations(fit_rot_trans(atom_group, ref_atoms))

    atom_group.write(str(out_top))
    with mda.Writer(str(out_traj), n_atoms=atom_group.n_atoms) as writer:
        for _ in universe.trajectory[start:stop:step]:
            writer.write(atom_group)
    logger.info("Done!")


def should_skip_aa_md(mol_dir: Path, molname: str) -> bool:
    """Return True if ``<molname>_initial.itp`` exists and defines no bonded terms."""
    initial_itp = Path(mol_dir) / f"{molname}_initial.itp"
    return initial_itp.is_file() and not itp_has_bonded_terms(initial_itp)


if __name__ == "__main__":
    setup_only = "--setup-only" in sys.argv[1:]
    md_only = "--md-only" in sys.argv[1:]
    force = "--force" in sys.argv[1:]
    if not force and should_skip_aa_md(CFG.mol_dir, CFG.molname):
        logger.info(
            "Molecule '%s' has no bonded potentials in %s; skipping AA MD. "
            "(Pass --force to run anyway.)",
            CFG.molname,
            CFG.mol_dir / f"{CFG.molname}_initial.itp",
        )
        sys.exit(0)
    if not md_only:
        process_to_ff()
    if not setup_only:
        md_npt()
        trjconv()
