SMartini
========

## Preprint

 - https://www.biorxiv.org/content/10.64898/2026.09.29.755481v1


## What is SMartini?

A pipeline for generating and iteratively refining Martini 3 small-molecule topologies from atomistic structure or SMILES string.

SMartini runs an AA→CG fitting pipeline: initial mapping, atomistic sampling, Boltzmann inversion of bonded terms from AA simulations, CG simulation, and parameter updates based on CG-vs-AA distribution mismatch.

The determination of non-bonded terms (bead types) is based on AutoMartini M3. However, CG topology generation is now much faster: initial topologies are generated in seconds, even for larger molecules such as chlorophyll (~64 heavy atoms). Bonded terms are determined from atomistic reference MD simulations.


## Installation
```bash
git clone https://github.com/DanYev/SMartini
cd SMartini
conda env create --file environment.yml
conda activate smartini
pip install -e .
```
GROMACS is needed for CGMD refinement loop.

## How it works

A directory `<systems_dir>/<MOLNAME>` (see `config.yaml`) is expected, containing either:
- an `.sdf` file (if starting from a structure), or
- a `config.yml` file with `smiles: <SMILES>`.

The default configuration file is `config.yaml`, and parameters can optionally be overridden with additional .yaml files. Examples are available in `examples`.

Run:

```bash
bash martinize_ligand.sh <MOLNAME>
```

This runs the following scripts:

- `1_aa_md.py` — Atomistic reference simulation (OpenMM solvation + NPT MD)
- `2_preprocess_ligand.py` — Ligand SDF/SMILES preprocessing and ring info summary
- `3_gen_cg_topo.py` — Initial CG topology generation
- `4_boltz_inv.py` — Initial bonded-parameter fit from AA data

Then, the bonded parameters are updated in iterative cycles (3 by default):

- `5_cg_md.py` — CG simulation with the current topology
- `6_cgmd_upd.py` — Bonded parameter update based on CG MD

## Other Martini 3 related work

RNA/DNA Force Fields:
 - https://github.com/DanYev/Martini-3-DNA-RNA


## License and upstream attribution

This project uses and adapts parts of AutoMartini M3:
- https://github.com/Martini-Force-Field-Initiative/Automartini_M3/

The project is distributed under **GNU GPL v2.0 (or later)** terms, consistent with upstream usage of GPL-licensed code.

## Developers
* DY