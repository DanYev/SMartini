SMartini
========

## Preprint

 - https://www.biorxiv.org/content/10.64898/2026.09.29.755481v1

 The current pre-publication version is here `doc/preprint.pdf`. Supporting information with some peer-review info: `doc/suppinfo.pdf`.


## What is SMartini?

An automated CLI pipeline for generating and iteratively refining Martini 3 small-molecule topologies from an atomistic structure (`.sdf`) or SMILES string.

- **Bonded parameters:** AA→CG fitting via atomistic reference MD, Boltzmann inversion, CG MD, and iterative updates based on AA-vs-CG distribution mismatch.
- **Non-bonded parameters (bead types):** Initial assignment based on AutoMartini M3, refined by a hierarchical AA→CG graph neural network (GNN) to improve experimental octanol–water ΔG agreement.
- **Speed:** Initial CG topologies are generated in seconds, even for larger molecules such as chlorophyll (~64 heavy atoms).

## Benchmark Results

![SMartini benchmark metrics](doc/fig_metrics_overview.png)

Across our neutral small-molecule benchmark sets (`mad`, `test_set`, `mapper_2d`, and `mapper_bereau`):

- **A — SASA:** `n = 1,275`, `R² = 0.97`, `MAE = 0.23 nm²` (AA vs. SMartini).
- **B — Octanol–Water Transfer Free Energy (ΔG):** `n = 1,404`, `R² = 0.89`, `MAE = 2.66 kJ/mol` (vs. experiment).
- **C — Bonded Distributions (Normalized W₁):** Across `n = 1,153` molecules:
  - Bonds: median `0.027` (`n = 2,900`, `1 > 0.20`)
  - Angles: median `0.005` (`n = 4,935`, `11 > 0.20`)
  - Dihedrals: median `0.019` (`n = 6,306`, `338 > 0.20`)

  Violins are capped at `0.20` for readability; medians and counts reflect all terms.

![Direct benchmark comparison](doc/fig_benchmark_comparison.png)

On the three shared literature benchmarks, SMartini achieves lower MAE and higher R² than published automated baselines:

| Benchmark | SMartini | Auto-MartiniM3 | Martini Mapper | Martini 3 Experts |
| --- | --- | --- | --- | --- |
| **MAD** | `1.95 kJ/mol` (`R² = 0.89`, `n = 83`) | `2.33 kJ/mol` (`n = 78`) | `3.20 kJ/mol` (`R² = 0.71`, `n = 90`) | `1.80 kJ/mol` |
| **Bereau** | `2.30 kJ/mol` (`R² = 0.90`, `n = 462`) | — | `4.22 kJ/mol` (`R² = 0.68`, `n = 427`) | — |
| **2D** | `2.39 kJ/mol` (`R² = 0.80`, `n = 283`) | — | `3.63 kJ/mol` (`R² = 0.52`, `n = 267`) | — |

There are still outliers—mainly in flexible dihedrals and a handful of transfer free energies—and we are actively working on improving them. More metrics will be added as the benchmark grows.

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

## Usage (CLI)

SMartini provides a `smartini` command-line interface (also runnable as `python -m smartini`):

```bash
# From a SMILES string (outputs to molecules/<name>)
smartini --smi "CCCC" -n BUT

# From an SDF file with a custom output directory
smartini --sdf path/to/ligand.sdf -n LIG -o runs/LIG

# Quick test mode (100 ps AA MD, 1 ns CG MD, W₁ tolerance 0.1)
smartini --smi "CCCC" -n BUT --test
```

Run `smartini -h` to see all options (`--gmx`, `--config`, `--nsteps`, `--md-base-dir`, `--dry-run`, etc.).

## How it works

Alternatively, create a directory `<systems_dir>/<MOLNAME>` (see `config.yaml`) containing either an `.sdf` file or a `config.yml` with `smiles: <SMILES>`, and run:

```bash
bash martinize_ligand.sh <MOLNAME>
```

The default configuration lives in `config.yaml` and can be overridden with per-molecule `.yml`/`.yaml` files. Examples are available in `examples`.

The pipeline executes:

- `2_preprocess_ligand.py` — Ligand SDF/SMILES preprocessing and ring info summary
- `3_gen_cg_topo.py` — Initial CG topology generation
- `1_aa_md.py` — Atomistic reference simulation (OpenMM solvation + NPT MD)
- `4_boltz_inv.py` — Initial bonded-parameter fit from AA data
- `7_fit_bonded.py` — Adaptive CG MD refinement loop driving `5_cg_md.py` and `6_cgmd_upd.py`

## Other Martini 3 related work

RNA/DNA Force Fields:
 - https://github.com/DanYev/Martini-3-DNA-RNA


## License and upstream attribution

This project uses and adapts parts of AutoMartini M3:
- https://github.com/Martini-Force-Field-Initiative/Automartini_M3/

The project is distributed under **GNU GPL v2.0 (or later)** terms, consistent with upstream usage of GPL-licensed code.

## Developers
* DY
