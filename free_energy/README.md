# Martini 3 Water vs. Octanol Solvation Free Energy Workflow

Computes octanol–water partition coefficients ($\log P_{OW}$) for SMartini coarse-grained small molecules via GROMACS alchemical decoupling (TI, BAR, and MBAR) in Martini 3 water (`W`) and water-saturated 1-octanol (`OCO` + `W`, ~25.5 mol% $\text{H}_2\text{O}$).

## Environment Setup

```bash
module load gromacs-2023.3-openmpi-cuda-qx   # AVX2-compatible across nodes (or gromacs/2023.4-gpu on AVX-512 nodes)
mamba activate smartini                       # or: conda activate smartini
```

## Pipeline Steps

All settings (lambda schedule, simulation lengths, wet vs. dry octanol, SLURM options) live in `free_energy/config.yaml`.

### 0. Prepare reusable Martini 3 solvent boxes (one-time)
```bash
python free_energy/0_prep_solvents.py
```
Creates `free_energy/work/solvents/water_box.gro` and equilibrated `wet_octanol_box.gro`.

### 1. Coarse-grain test-set compounds with SMartini
```bash
# All 100 compounds (50 size-stratified SMILES + 50 random SDFs)
python free_energy/1_cg_molecules.py

# Or a subset / specific IDs
python free_energy/1_cg_molecules.py --mols SMI006 SDF001
```
Generates `<MOL_ID>_initial.itp`, `<MOL_ID>.pdb`, `<MOL_ID>.map` in `free_energy/work/molecules/<MOL_ID>/`. If an AA-refined `<MOL_ID>.itp` exists in that directory, Step 2 uses it automatically.

### 2. Set up water & octanol TI/BAR/MBAR legs
```bash
python free_energy/2_setup_fe.py --mols SMI006 SDF001
```
Builds solvated boxes, `system.top`, `system.ndx`, and per-lambda `em.mdp`, `eq.mdp`, `prod.mdp` (with `calc-lambda-neighbors = -1`).

### 3. Run free energy simulations (batched SLURM or local)
```bash
# Preview SLURM batches of n=5 molecules (20 jobs for all 100 compounds)
python free_energy/submit_batches.py --dry-run

# Submit all compounds in batches of 5 (runs cg -> setup -> run per batch via reforge.cli.sbatch)
python free_energy/submit_batches.py

# Or customize batch size / subset / resources (default: 2 CPUs, 2G RAM, 04:00:00 on htc;
# for max CPU efficiency use --cpus 1 --ntomp 1 -n 3)
python free_energy/submit_batches.py -n 5 --subset smiles_sized --skip-completed --cpus 2 --mem 2G --time 04:00:00

# Single-molecule local run (after steps 1 & 2)
python free_energy/3_run_fe.py --mode local --mols SMI006
```

### 4. Analyze TI / BAR / MBAR & generate comparison plots
```bash
python free_energy/4_analyze_fe.py --gmx-bar
```
Writes `fe_legs.csv`, `fe_summary.csv`, and plots (`logp_parity.png`, `estimator_comparison.png`, `error_by_size.png`, and per-molecule `dhdl_profiles/<MOL_ID>_dhdl.png`) to `free_energy/work/results/`.

## Thermodynamic Cycle Sign Convention
- $\lambda = 0$: solute fully coupled to solvent; $\lambda = 1$: solute decoupled (ideal gas, `couple-intramol = no`).
- $\Delta G_{\text{solv}}(\text{solvent}) = -\Delta G_{\text{decouple}}(\text{solvent})$
- $\Delta G_{W \to O} = \Delta G_{\text{solv}}(\text{O}) - \Delta G_{\text{solv}}(\text{W}) = \Delta G_{\text{decouple}}(\text{W}) - \Delta G_{\text{decouple}}(\text{O})$
- $\log P_{OW} = -\Delta G_{W \to O} / (R T \ln 10)$
