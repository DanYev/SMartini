SMartini
========

## Preprint

 - https://www.biorxiv.org/content/10.64898/2026.09.29.755481v1

 The current pre-publication version is here `doc/preprint.pdf`. Supporting information with some peer-review info: `doc/suppinfo.pdf`.


## What is SMartini?

A pipeline for generating and iteratively refining Martini 3 small-molecule topologies from atomistic structure or SMILES string.

SMartini runs an AA→CG fitting pipeline: initial mapping, atomistic sampling, Boltzmann inversion of bonded terms from AA simulations, CG simulation, and parameter updates based on CG-vs-AA distribution mismatch.

Initial non-bonded term (bead type) assignment is based on AutoMartini M3 and then refined by a hierarchical all-atom → coarse-grained neural network (GNN) to improve bead selection and experimental octanol–water $\Delta G$ agreement. CG topology generation is also much faster: initial topologies are generated in seconds, even for larger molecules such as chlorophyll (~64 heavy atoms). Bonded terms are determined from atomistic reference MD simulations.


## Benchmark Results

![SMartini benchmark metrics](doc/fig_metrics_overview.png)

Across our neutral small-molecule benchmark sets (`mad`, `test_set`, `mapper_2d`, and `mapper_bereau`), SMartini substantially outperforms both Mapper and AutoMartini (see direct comparison below):

- **A — SASA:** Tight agreement between all-atom and SMartini solvent-accessible surface area (`n = 1,275`, `R² = 0.97`, `MAE = 0.23 nm²`).
- **B — Octanol–Water Transfer Free Energy (ΔG):** Strong correlation with experimental ΔG (`n = 1,404`, `R² = 0.89`, `MAE = 2.66 kJ/mol`).
- **C — Bonded Distributions (Normalized Wasserstein Distance, W₁):** Low AA-vs-CG mismatch across `n = 1,097` molecules — bonds median `0.025` (`n = 2,794`, `7 > 0.20`), angles median `0.005` (`n = 4,835`, `17 > 0.20`), and dihedrals median `0.018` (`n = 6,208`, `628 > 0.20`). Violins are capped at `0.20` for readability; medians and counts reflect all terms.

![Direct benchmark comparison](doc/fig_benchmark_comparison.png)

On the three shared literature benchmarks, SMartini achieves lower MAE and higher R² than published automated baselines: **MAD** (`MAE = 1.95 kJ/mol`, `R² = 0.89`, `n = 83`) vs. Auto-MartiniM3 (`2.33 kJ/mol`), Martini Mapper (`3.20 kJ/mol`, `R² = 0.71`), and Martini 3 Experts (`1.80 kJ/mol`); **Bereau** (`2.30 kJ/mol`, `R² = 0.90`, `n = 462`) vs. Martini Mapper (`4.22 kJ/mol`, `R² = 0.68`); and **2D** (`2.39 kJ/mol`, `R² = 0.80`, `n = 283`) vs. Martini Mapper (`3.63 kJ/mol`, `R² = 0.52`).

There are definitely still outliers—particularly in flexible dihedrals and a handful of transfer free energies—and we are actively working on improving them. We will also be adding more metric evaluations as the benchmark grows.

### Bead-Type Refinement (GNN) & Datasets

To improve bead assignment and experimental octanol–water $\Delta G$ agreement, SMartini refines initial bead types with a hierarchical all-atom → coarse-grained Graph Neural Network (`smartini/bead_gnn.py`) trained on **16,283** unique neutral organic molecules (disjoint by InChIKey from the 600-compound benchmark test set) compiled from:

- **OPERA** (`LogP_QR` and `LogP_2.9`): Mansouri et al., *J. Cheminform.* 10, 10 (2018) — https://github.com/kmansouri/OPERA (doi:[10.1186/s13321-018-0263-1](https://doi.org/10.1186/s13321-018-0263-1))
- **QsarDB** (`Q13-16-0059` TerraQSAR, `Q17-16-0016`, `Q13-16-0061` Pesticides): Ruusmann, Sild & Maran, *J. Cheminform.* 7, 32 (2015) — https://qsardb.org/ (doi:[10.1186/s13321-015-0082-6](https://doi.org/10.1186/s13321-015-0082-6))


## Installation
```bash
git clone https://github.com/DanYev/SMartini
cd SMartini
conda env create --file environment.yml
conda activate smartini
pip install --no-build-isolation --no-deps .
```
For an editable (development) install, use `pip install --no-build-isolation --no-deps -e .` instead.

GROMACS is needed for the CGMD refinement loop.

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