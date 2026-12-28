import logging
import re
import shutil
import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import smartini
import MDAnalysis as mda
from smartini.utils import cd, clean_dir, get_ntomp, gmx

from smartini.config import CFG

logger = logging.getLogger(__name__)
smartini.setup_logging(level=logging.INFO)

"""Coarse-grained (Martini) MD setup, run, and trajectory extraction workflow.

Pipeline:
1. Prepare solvated CG system and runtime files.
2. Run EM + production MD with GROMACS.
3. Export fitted trajectory/topology for analysis.
"""

# Use configuration from config.py
ligand = CFG.molname
sysdir = CFG.md_wdir
outdir = CFG.mol_dir.resolve()
sysname = CFG.cg_sysname
runname = CFG.cg_runname
data_dir = Path(smartini.__file__).resolve().parent / "cgmd_params"

# Compute NSTEPS from config
NSTEPS = int(CFG.cg_total_time_ns * 1e3 / CFG.cg_dt)


def setup(sysdir, sysname):
    """Prepare CG system directory, topology, solvent box, and index groups."""
    root = Path(sysdir).resolve() / sysname
    topdir = root / "topol"
    mdpdir = root / "mdp"
    solupdb = root / "solute.pdb"
    inpdb = root / "inpdb.pdb"
    syspdb = root / "system.pdb"
    sysgro = root / "system.gro"
    systop = root / "system.top"
    sysndx = root / "system.ndx"

    root.mkdir(parents=True, exist_ok=True)
    topdir.mkdir(parents=True, exist_ok=True)
    mdpdir.mkdir(parents=True, exist_ok=True)
    logger.info("CG MD directory: %s", root)

    if not data_dir.exists():
        raise FileNotFoundError(f"Missing cgmd_data directory: {data_dir}")

    # Remove stale Martini includes from previous setups
    for stale_ff in topdir.glob("martini*.itp"):
        stale_ff.unlink()

    # Copy force-field data in deterministic order
    preferred_ff_order = [
        "martini_v3.0.0.itp",
        "martini_v3.0.0_ions_v1.itp",
        "martini_v3.0.0_solvents_v1.itp",
        "martini_v3.0.0_phospholipids_v1.itp",
        "martini_v3.0.0_nucleobases_v1.itp",
        "martini_v3.0.0_sugars_v2.itp",
    ]
    copied_ff_files = []
    for ff_name in preferred_ff_order:
        ff_src = data_dir / ff_name
        if ff_src.exists():
            ff_dst = topdir / ff_name
            shutil.copy(ff_src, ff_dst)
            copied_ff_files.append(ff_dst)

    solvent_src = data_dir / "water.gro"
    if solvent_src.exists():
        shutil.copy(solvent_src, root / "water.gro")

    # Keep ions.mdp if already present in runtime folder; otherwise optional from data dir
    ions_src = data_dir / "ions.mdp"
    if ions_src.exists():
        shutil.copy(ions_src, mdpdir / "ions.mdp")

    pdb_file = outdir / f"{ligand}.pdb"
    itp_file = outdir / f"{ligand}.itp"
    ligand_itp = topdir / f"ligand_{ligand}.itp"
    shutil.copy(itp_file, ligand_itp)
    shutil.copy(pdb_file, solupdb)
    shutil.copy(pdb_file, inpdb)

    if not copied_ff_files:
        raise FileNotFoundError(
            f"No Martini force-field .itp files found in {data_dir}."
        )

    with open(systop, "w", encoding="utf-8") as f:
        for ff in copied_ff_files:
            f.write(f'#include "topol/{ff.name}"\n')
        f.write(f'\n#include "topol/{ligand_itp.name}"\n\n')
        f.write("[ system ]\n")
        f.write(f"Martini system for {sysname} in water\n\n")
        f.write("[ molecules ]\n")
        f.write("; name\t\tnumber\n")
        f.write(f"{ligand}\t\t1\n")

    solvent = root / "water.gro"
    if not solvent.exists():
        raise FileNotFoundError(f"Missing solvent structure file: {solvent}")

    with cd(root):
        gmx("editconf", f=solupdb, o=solupdb, d="1.5", bt="cubic")
        gmx("solvate", cp=solupdb, cs=solvent, p=systop, o=syspdb, radius="0.17")
        if (mdpdir / "ions.mdp").exists():
            gmx("grompp", f=mdpdir / "ions.mdp", c=syspdb, p=systop, o="ions.tpr")
            gmx("genion", clinput="W\n", s="ions.tpr", p=systop, o=syspdb, conc=0.0, pname="NA", nname="CL")
        gmx("editconf", f=syspdb, o=sysgro)

    u_system = mda.Universe(str(syspdb))
    u_solute = mda.Universe(str(solupdb))
    assert u_system.atoms is not None and u_solute.atoms is not None
    n_system = len(u_system.atoms)
    n_solute = len(u_solute.atoms)
    system_idx = list(range(1, n_system + 1))
    solute_idx = list(range(1, n_solute + 1))
    backbone_idx = solute_idx.copy()
    solvent_idx = list(range(n_solute + 1, n_system + 1))

    def _write_group(handle, name, indices, wrap=15):
        handle.write(f"[ {name} ]\n")
        for i in range(0, len(indices), wrap):
            handle.write(" ".join(str(x) for x in indices[i:i + wrap]) + "\n")
        handle.write("\n")

    with open(sysndx, "w", encoding="utf-8") as ndx:
        _write_group(ndx, "System", system_idx)
        _write_group(ndx, "Solute", solute_idx)
        _write_group(ndx, "Backbone", backbone_idx)
        if solvent_idx:
            _write_group(ndx, "Solvent", solvent_idx)

    
def md_npt(sysdir, sysname, runname, nsteps=NSTEPS, dt=None):
    """Run CG energy minimization and production MD in GROMACS."""
    root = Path(sysdir).resolve() / sysname
    rundir = root / runname
    mdpdir = root / "mdp"    
    sysgro = root / "system.gro"
    systop = root / "system.top"
    sysndx = root / "system.ndx"
    # Copy ligand .itp to top directory for GROMACS to find during mdp processing
    itp_file = outdir / f"{ligand}.itp"
    ligand_itp = root / "topol" / f"ligand_{ligand}.itp"
    shutil.copy(itp_file, ligand_itp)
    # Copy mdp templates from cgmd_data naming to runtime naming
    mdp_files = ["mdp_em.mdp", "mdp_md.mdp"]
    for mdp_file in mdp_files:
        src_name = mdp_file
        src = data_dir / src_name
        if src.exists():
            shutil.copy(src, mdpdir / src_name)
    if dt is not None:
        md_mdp = mdpdir / "mdp_md.mdp"
        if md_mdp.exists():
            txt = md_mdp.read_text(encoding="utf-8")
            txt = re.sub(
                r"(?m)^(\s*dt\s*=\s*)[^\s;]+",
                rf"\g<1>{float(dt):.4f}",
                txt,
            )
            md_mdp.write_text(txt, encoding="utf-8")
            logger.info("Overrode CG MD timestep dt = %.4f ps", float(dt))
    ntomp = get_ntomp()
    rundir.mkdir(parents=True, exist_ok=True)
    with cd(rundir):
        gmx("grompp", f=mdpdir / "mdp_em.mdp", c=sysgro, r=sysgro, p=systop, n=sysndx, o="em.tpr")
        gmx("mdrun", deffnm="em", ntomp=ntomp)
        gmx("grompp", f=mdpdir / "mdp_md.mdp", c="em.gro", r="em.gro", p=systop, n=sysndx, o="md.tpr", maxwarn="1")
        gmx("mdrun", deffnm="md", ntomp=ntomp, nsteps=nsteps) 
    
    
def trjconv(sysdir, sysname, runname):
    """Extract aligned CG samples/topology from MD outputs and clean run directory."""
    root = Path(sysdir).resolve() / sysname
    rundir = root / runname
    sysndx = root / "system.ndx"
    with cd(rundir):
        gmx("convert-tpr", clinput=f"1\n", s="md.tpr", n=sysndx, o="topology.tpr")
        gmx("trjconv", clinput="1\n 1\n", s="md.tpr", f="md.xtc", o="samples.xtc", n=sysndx, fit="rot+trans")
        gmx("trjconv", clinput="1\n 1\n", s="md.tpr", f="md.xtc", o="topology.pdb", n=sysndx, fit="rot+trans", e=0)
    clean_dir(rundir)


if __name__ == "__main__":
    nsteps = -2
    dt_override = None
    if "nsteps" in sys.argv:
        nsteps = int(sys.argv[sys.argv.index("nsteps") + 1])
    if "dt" in sys.argv:
        dt_override = float(sys.argv[sys.argv.index("dt") + 1])
    if "md" not in sys.argv:
        setup(sysdir, sysname)
    md_npt(sysdir, sysname, runname, nsteps=nsteps, dt=dt_override)
    trjconv(sysdir, sysname, runname)


    