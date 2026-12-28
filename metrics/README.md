# Martini 3 Water vs. Octanol Solvation Free Energy Workflow

Computes octanol–water partition coefficients ($\log P_{OW}$) for SMartini coarse-grained small molecules via GROMACS alchemical decoupling (TI, BAR, and MBAR) in Martini 3 water (`W`) and water-saturated 1-octanol (`OCO` + `W`, ~25.5 mol% $\text{H}_2\text{O}$).

## Environment Setup

```bash
module load gromacs-2023.3-openmpi-cuda-qx   # AVX2-compatible across nodes (or gromacs/2023.4-gpu on AVX-512 nodes)
mamba activate smartini                       # or: conda activate smartini
```

## Pipeline Steps

All settings (lambda schedule, simulation lengths, wet vs. dry octanol, SLURM options) live in `metrics/config.yaml`.

### 0. Prepare reusable Martini 3 solvent boxes (one-time)
```bash
python metrics/free_energy/0_prep_solvents.py
```
Creates shared `metrics/solvents/water_box.gro` and equilibrated `wet_octanol_box.gro` (reused across all benchmark sets).

### 1. Run AA MD in GPU batches (`pipeline/1_aa_md.py`, 2 ns AA MD)
```bash
# Preview GPU batches of n=5 molecules
python metrics/submit_aamd_batches.py --dry-run

# Submit all 100 compounds (2 ns OpenMM AA MD on GPUs, 20 jobs on htc)
python metrics/submit_aamd_batches.py --skip-completed
```

### 2. Run CG generation & bonded parameter fitting in CPU batches (`pipeline/` steps 2 → 3 → 4 → 5/6 loop)
```bash
# Preview fitting batches for molecules with completed AA MD
python metrics/submit_fit_batches.py --dry-run --require-aamd --skip-completed

# Submit fitting batches (Boltzmann inversion + 3 CG-MD refinement cycles, matching martinize_ligand.sh)
python metrics/submit_fit_batches.py --require-aamd --skip-completed
```
Produces AA-fitted `<MOL_ID>.itp` inside `metrics/work/molecules/<MOL_ID>/`, caches per-molecule bonded Wasserstein distances (`<MOL_ID>/wasserstein.json`), and refreshes `metrics/work/csv/wasserstein_{summary,terms}.csv` and `metrics/work/wasserstein_report.md` (can also be computed standalone via `python metrics/calc_wasserstein.py`).

*(Alternatively, for quick initial-CG-only runs without AA fitting, `python metrics/free_energy/1_cg_molecules.py` and `python metrics/free_energy/2_setup_fe.py` still work standalone.)*

### 3. Run water vs. octanol free energy calculations in CPU batches (max-throughput defaults)
```bash
# Preview FE batches of n=5 molecules (7 lambdas, 500 ps prod, 10 fs dt, 3.0 nm box -> ~1.5 min/mol, ~0.7 kJ/mol MAE)
python metrics/submit_fe_batches.py --dry-run --require-fitted --skip-completed

# Submit all fitted compounds (default: n=5, 2 CPUs, 2G RAM, 04:00:00 on htc)
python metrics/submit_fe_batches.py --require-fitted --skip-completed

# Single-molecule local run
python metrics/free_energy/3_run_fe.py --mode local --mols SMI006
```

### 4. Analyze Octanol–Water Free Energies ($\Delta G_{O \to W}$) & TI / BAR / MBAR
```bash
python metrics/free_energy/4_analyze_fe.py --gmx-bar
```
Writes `csv/fe_legs.csv`, `csv/fe_summary.csv`, `fe_report.md`, and plots (`plots/fe_octanol_parity.png`, `plots/estimator_comparison.png`, `plots/error_by_size.png`, and per-molecule `plots/dhdl_profiles/<MOL_ID>_dhdl.png`) to `metrics/work/`.

### 5. Compute All-Atom vs. CG SASA & Bonded Wasserstein (in batches of 20 or locally)
```bash
# Preview SLURM batches of n=20 (runs both sasa + wass; skips completed by default)
python metrics/submit_metrics_batches.py --dry-run --require-traj

# Submit batches of 20 (default: 1 CPU, 2G RAM, 01:00:00 on htc)
python metrics/submit_metrics_batches.py --require-traj

# Run only one metric (sasa or wass)
python metrics/submit_metrics_batches.py --metrics wass -n 20
python metrics/submit_metrics_batches.py --metrics sasa --max-frames 0 --cg-probe 0.191 --force

# Or merge cached per-molecule JSON files manually
python metrics/submit_metrics_batches.py --merge

# Or run standalone without SLURM
python metrics/calc_sasa.py --max-frames 200
python metrics/calc_wasserstein.py
```
Reads `aa_md/{topology.pdb,samples.xtc}`, `cg_md/mdrun/{topology.pdb,samples.xtc}`, `internal_coords.pkl`, and `<MOL_ID>.itp` under `metrics/work/molecules/`, and writes `csv/sasa_summary.csv`, `sasa_report.md`, `csv/wasserstein_{summary,terms}.csv`, and `wasserstein_report.md` to `metrics/work/`.

### 6. Generate combined metrics plots (SASA, Octanol–Water $\Delta G$, & Bonded Wasserstein)
```bash
python metrics/plot_metrics.py
```
Writes `metrics_overview.png` (combined 3-panel A/B/C figure) to `<work_dir>/`, and standalone panels (`metrics_A_sasa.png`, `metrics_B_fe_octanol.png`, `metrics_C_wasserstein.png`) to `<work_dir>/plots/`.

### 7. Track failed molecules (`metrics/work/failed.csv`)
All batch runners automatically record failures to `<MOL_ID>/failed.json` and refresh `metrics/work/failed.csv`. To also audit silent SLURM timeouts/OOMs across all molecules on disk:
```bash
python metrics/update_failed.py
```

### 8. Clean up FE, SASA, and/or Wasserstein outputs
Deletes selected metric caches, directories, summaries, and plots while preserving `aa_md/`, `cg_md/`, `<MOL>.itp`, and shared solvents:
```bash
python metrics/cleanup.py all --dry-run
python metrics/cleanup.py fe --work-dir metrics/mad
python metrics/cleanup.py sasa wass --work-dir metrics/test_set
python metrics/cleanup.py all -w metrics/test_set_1
```

## Thermodynamic Cycle Sign Convention
- $\lambda = 0$: solute fully coupled to solvent; $\lambda = 1$: solute decoupled (ideal gas, `couple-intramol = no`).
- $\Delta G_{\text{solv}}(\text{solvent}) = -\Delta G_{\text{decouple}}(\text{solvent})$
- $\Delta G_{O \to W} = \Delta G_{\text{solv}}(\text{W}) - \Delta G_{\text{solv}}(\text{O}) = \Delta G_{\text{decouple}}(\text{O}) - \Delta G_{\text{decouple}}(\text{W}) = +R T \ln(10)\,\log P_{OW}$ (positive for lipophilic molecules, matching Auto-MartiniM3 Fig. 3B)
- $\Delta G_{W \to O} = -\Delta G_{O \to W}$
