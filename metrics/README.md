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

### 1. Run AA MD + initial CG in GPU batches (`pipeline/` steps 0 → 1 → 2, 2 ns AA MD)
```bash
# Preview GPU batches of n=5 molecules
python free_energy/submit_aamd_batches.py --dry-run

# Submit all 100 compounds (2 ns OpenMM AA MD on GPUs, 20 jobs on htc)
python free_energy/submit_aamd_batches.py --skip-completed
```

### 2. Run bonded parameter fitting in CPU batches (`pipeline/` steps 3 → 4/5 loop)
```bash
# Preview fitting batches for molecules with completed AA MD
python free_energy/submit_fit_batches.py --dry-run --require-aamd --skip-completed

# Submit fitting batches (Boltzmann inversion + 3 CG-MD refinement cycles, matching martinize_ligand.sh)
python free_energy/submit_fit_batches.py --require-aamd --skip-completed
```
Produces AA-fitted `<MOL_ID>.itp` inside `free_energy/work/molecules/<MOL_ID>/`.

*(Alternatively, for quick initial-CG-only runs without AA fitting, `python free_energy/1_cg_molecules.py` and `python free_energy/2_setup_fe.py` still work standalone.)*

### 3. Run water vs. octanol free energy calculations in CPU batches
```bash
# Preview FE batches of n=5 molecules (uses AA-fitted <MOL_ID>.itp automatically)
python free_energy/submit_fe_batches.py --dry-run --require-fitted --skip-completed

# Submit all fitted compounds (default: 2 CPUs, 2G RAM, 04:00:00 on htc)
python free_energy/submit_fe_batches.py --require-fitted --skip-completed

# Or customize batch size / resources (e.g. max CPU efficiency: --cpus 1 -n 3)
python free_energy/submit_fe_batches.py -n 5 --subset smiles_sized --skip-completed --cpus 2 --mem 2G --time 04:00:00

# Single-molecule local run
python free_energy/3_run_fe.py --mode local --mols SMI006
```

### 4. Analyze Octanol–Water Free Energies ($\Delta G_{O \to W}$) & TI / BAR / MBAR
```bash
python free_energy/4_analyze_fe.py --gmx-bar
```
Writes `fe_legs.csv`, `fe_summary.csv`, `fe_report.md`, and plots (`fe_octanol_parity.png`, `estimator_comparison.png`, `error_by_size.png`, and per-molecule `dhdl_profiles/<MOL_ID>_dhdl.png`) to `free_energy/work/results/`.

### 5. Compute All-Atom vs. CG SASA (from fitting trajectories)
```bash
# Default probe (0.14 nm, matching scripts/analysis.py); or pass --cg-probe 0.191 (Auto-MartiniM3)
python free_energy/calc_sasa.py --max-frames 200
```
Reads `aa_md/{topology.pdb,samples.xtc}`, `cg_md/mdrun/{topology.pdb,samples.xtc}`, and `<MOL_ID>.itp` under `free_energy/work/molecules/`, and writes `sasa_summary.csv` and `sasa_report.md` to `free_energy/work/results/`.

### 6. Generate Auto-MartiniM3 Figure 3 A & B plots (SASA + Octanol–Water $\Delta G$)
```bash
python free_energy/plot_fig3.py
```
Writes `fig3_sasa_fe.png` (combined 2-panel Figure 3 A & B), `fig3A_sasa.png`, and `fig3B_fe_octanol.png` to `free_energy/work/results/plots/`.

## Thermodynamic Cycle Sign Convention
- $\lambda = 0$: solute fully coupled to solvent; $\lambda = 1$: solute decoupled (ideal gas, `couple-intramol = no`).
- $\Delta G_{\text{solv}}(\text{solvent}) = -\Delta G_{\text{decouple}}(\text{solvent})$
- $\Delta G_{O \to W} = \Delta G_{\text{solv}}(\text{W}) - \Delta G_{\text{solv}}(\text{O}) = \Delta G_{\text{decouple}}(\text{O}) - \Delta G_{\text{decouple}}(\text{W}) = +R T \ln(10)\,\log P_{OW}$ (positive for lipophilic molecules, matching Auto-MartiniM3 Fig. 3B)
- $\Delta G_{W \to O} = -\Delta G_{O \to W}$
