# SMartini Bead-Assignment Optimizer (Training Pipeline)

Trains a pure-PyTorch hierarchical **All-Atom → Coarse-Grained GNN** to refine discrete Martini 3 bead types assigned by `pipeline/3_gen_cg_topo.py` so the additive transfer free energy ($\Delta G_{\text{add}} = \sum_b \Delta G_{\text{M3}}(t_b)$) matches experimental $\log P_{OW}$ as closely as possible — while enforcing **hard chemical and steric constraints**.

---

## Directory Overview

| File | Purpose |
|---|---|
| `training_set.csv` | 16,283 neutral organic compounds disjoint by InChIKey from `datasets/test_set/test_set.csv` |
| `submit_cg_batches.py` | Runs pipeline steps `2_` → `3_` in SLURM CPU batches (`n=200`, forked child isolation, offline default) |
| `run_cg_job.sh` | CPU SLURM wrapper for `submit_cg_batches.py` |
| `analyze_beads.py` | Sparse weighted Ridge attribution + diagnostic plots on `add_dg` vs. `exp_dg_ow` |
| `bead_gnn.py` | Pure-PyTorch Martini 3 vocabulary, hard chemical/steric masks, AA+3D+CG featurizer, `BeadOptimizerGNN` |
| `build_graph_dataset.py` | Builds `graph_dataset.pt` in parallel with a deterministic **Bemis–Murcko scaffold split** |
| `train_bead_gnn.py` | Trains and evaluates the GNN (`discrete` Straight-Through Softmax default or `delta` baseline) |
| `run_train_job.sh` | GPU SLURM wrapper for `train_bead_gnn.py` |

*(Generated outputs `molecules/`, `slurm_logs/`, `beads_dataset.jsonl`, `graph_dataset.pt`, `models/`, `plots/`, and summary CSVs are gitignored.)*

---

## Workflow

### 1. Generate Initial CG Topologies & Bead Assignments (Steps 2 → 3)
```bash
python training/submit_cg_batches.py --dry-run   # preview 82 batches of n=200
python training/submit_cg_batches.py             # submit SLURM CPU batches (offline by default)
python training/submit_cg_batches.py --merge     # merge into cg_summary.csv & failed.csv
```
- Uses `fork`-isolated child processes per molecule (1 import per batch, ~1.2 s/mol, OOM/timeout safe).
- Writes `<MOL_ID>/cg_done.json`, `<MOL_ID>_initial.itp`, `<MOL_ID>.pdb`, `<MOL_ID>.map`, and `<MOL_ID>.sdf`.

### 2. Analyze Baseline Additive Bead Errors
```bash
python training/analyze_beads.py --refresh       # rebuild beads_dataset.jsonl cache + reports/plots
python training/analyze_beads.py                 # instant reload from cached beads_dataset.jsonl
```
Current baseline across **15,283** completed molecules (`113,110` beads):
- `R² = 0.588` | `ρ = 0.781` | **MAE = `7.46` kJ/mol** | **RMSE = `10.44` kJ/mol** | **Bias = `+3.06` kJ/mol** | ≤4 kJ/mol: `38.4%`

Outputs: `beads_dataset.jsonl`, `bead_attribution_report.md`, `bead_attribution_summary.csv`, `fragment_pair_attribution.csv`, and `plots/{bead_attribution,bead_additive_parity,bead_error_distribution}.png`.

### 3. Build the AA → CG Graph Dataset
```bash
python training/build_graph_dataset.py --workers 8 --val-frac 0.15 --seed 42
```
Extracts and saves `training/graph_dataset.pt` with:
- **Heavy-atom graph (`atom_x` [36], `aa_edge_attr` [7]):** element, degree, H count, hybridization, aromaticity, ring membership & size (3–4/5/6), Crippen atomic logP/MR, TPSA, HBA/HBD; bond order, conjugation, in-ring, `same_bead`.
- **Per-bead static + 3D steric features (`bead_static_x` [16]):** initial $\Delta G_{\text{M3}}$, size (`T/S/R`), H-bond mode (`0/a/d`), halogen flag, `in_ring`, `all_in_ring`, heavy-atom count, CG degree, `log1p(n_beads)`, external heavy atoms within `5 Å` (steric burial), `r_com / R_g` (core vs. surface), and molecular `R_g` (nm).
- **CG topology edges (`cg_edge_attr` [4]):** bond/constraint length (nm), `is_bond`, `is_constraint`, `is_ring_diagonal` (parsed from `*_initial.itp`).
- **Deterministic Bemis–Murcko scaffold split:** zero scaffold overlap between train and validation sets.

### 4. Train the Constrained Discrete GNN
```bash
# Local (CPU or auto GPU) — default discrete Straight-Through Softmax head
python training/train_bead_gnn.py --epochs 60 --max-step 4

# Stricter polarity-ladder step limit (±2 rungs) with optional heavy-atom cap
python training/train_bead_gnn.py --epochs 60 --max-step 2 --max-ha 45 \
    --out-dir smartini/gnn_models/disc_s2_ha45

# Baseline continuous delta head + nearest-valid-bead snapping
python training/train_bead_gnn.py --head delta --epochs 60 --max-step 4 \
    --out-dir smartini/gnn_models/delta_s4

# Submit on GPU via SLURM
sbatch training/run_train_job.sh --epochs 80 --max-step 4
```

---

## Architecture & Hard Chemical/Steric Constraints

```
RDKit Heavy-Atom Graph       Mapping Pool (*_initial.itp)         CG Bead Graph (bonds/constraints)
 [atom_x(36), edge(7)]  ──►  3× MPNNLayer  ──►  sum+mean pool  ──►  2× MPNNLayer  ──►  Masked Head
                                                      +
                                          [init bead emb(32),
                                           bead_static_x(16) incl. 3D steric burial]
```

Every predicted bead type is strictly restricted to a hard boolean validity mask $\mathcal{V}_b$:
1. **Steric size lock:** Preserves `T` (2:1), `S` (3:1), or `R` (4:1) so bead volume, $\sigma$, and molecular SASA stay intact.
2. **H-bond character lock:** Preserves donor (`d`), acceptor (`a`), or non-H-bonding (`0`) suffix.
3. **Elemental class constraints:**
   - Pure hydrocarbon (`C`-only): strictly `C` class (`C1–C6` / `SC1–SC6` / `TC1–TC6`).
   - Halogen-containing (`F/Cl/Br/I`): strictly `X` class (`X1–X4` / `SX1–SX4` / `TX1–TX4`); pass `--allow-hal-to-cn` to let mixed heteroatom+halogen beads (e.g. `NCCl`, `OCF`) also move to same-size `C/N`.
   - Heteroatom-bearing (`N/O/S/P`): same `(size, hbond_mode)` non-halogen types.
4. **Ring-only `TC5` rule:** Matches `smartini/nonbonded.py`.
5. **Polarity-ladder step limit (`--max-step`, default `4`):** Orders valid candidates monotonically by $\Delta G_{\text{M3}}$ and forbids moving more than `max_step` rungs from SMartini's initial assignment (`0` = unlimited within class).

### Output Heads & Loss
- **`discrete` (default):** Zero-initialized residual logits over 138 neutral Martini 3 types + `+3.0` prior bias on the initial bead (epoch 0 reproduces SMartini exactly). Trained with a **Straight-Through Softmax** estimator (temperature annealed `--tau-start 1.0 → --tau-end 0.15`) so the forward pass is exact discrete bead selection.
- **`delta` (baseline):** Bounded continuous shift `max_delta * tanh(...)` added to initial $\Delta G_{\text{M3}}$, snapped to the nearest valid bead in $\mathcal{V}_b$ at evaluation.
- **Loss:**
  $$\mathcal{L} = \text{Huber}_\delta\!\left(\widehat{\Delta G}_{\text{mol}} - \Delta G_{\text{exp}}\right) + \lambda_{\text{prior}}\,\frac{1}{B}\sum_{b=1}^{B}\left(\widehat{\Delta G}_b - \Delta G_{\text{M3}}(t_b^{(0)})\right)^2 + \lambda_{\text{ent}}\,H(p_b)$$
  The per-bead prior term prevents compensating swaps between co-occurring beads.

### Outputs (per run in `smartini/gnn_models/<name>/`)
- `best_model.pt` — checkpoint with lowest exact discrete validation MAE
- `history.csv` & `val_predictions.csv`
- `eval_summary.md` — before/after metrics (overall & by `size_bin`), hard constraint violation audit (must be **0**), and top 20 bead transitions
- `plots/training_curves.png`, `plots/val_parity_before_after.png`, `plots/val_residual_and_transitions.png`

---

## Using a Trained Model in Topology Generation

`smartini/bead_gnn.py` is wired directly into `CG_molecule.process()` (right after `build_topology`), with **`delta_s4`** set as the default in `config.yaml` and `metrics/config.yaml` (and zero PyTorch import overhead when disabled with `null` / `"none"`).

You can choose any trained model by **short name** (any folder under `smartini/gnn_models/<name>/best_model.pt`), **directory**, **checkpoint path**, or `"none"`:

```bash
# List all discovered trained checkpoints and their validation MAE
python pipeline/3_gen_cg_topo.py --list-gnns

# Single molecule via CLI flag
python pipeline/3_gen_cg_topo.py MYMOL --gnn delta_s4
python pipeline/3_gen_cg_topo.py MYMOL --gnn disc_s2_p03 --gnn-max-step 2
python pipeline/3_gen_cg_topo.py MYMOL --gnn none

# Via environment variable (works with martinize_ligand.sh too)
SM_BEAD_GNN_MODEL=delta_s4 python pipeline/3_gen_cg_topo.py MYMOL

# In metrics/ benchmark runs
python metrics/submit_fit_batches.py --gnn delta_s4 --require-aamd
python metrics/free_energy/1_cg_molecules.py --gnn disc_s4
```

Or set globally in root `config.yaml` (or per-molecule `config.yml` / `metrics/config.yaml`):
```yaml
bead_gnn_model: delta_s4   # null/"none", model name in smartini/gnn_models/, or path to .pt
bead_gnn_max_step: null    # optional override of checkpoint's max_step
```

Refined beads are annotated directly in the ITP `[atoms]` comment column as `; gnn(<OLD>-><NEW>)`.

---

## Physics & Downstream Validation Note
Large molecules (`XL_28-45`: bias `+11.6`, `XXL_46+`: bias `+35.8` kJ/mol) exhibit growing **3D non-additivity** (steric shielding / self-solvation) in addition to true bead-type bias. After sweeping `--lambda-prior`, `--max-step`, and optional `--max-ha 45` on the held-out scaffold val set, always validate the chosen checkpoint against the **600 held-out GROMACS MD benchmarks** in `metrics/test_set*` and the expert topologies in `metrics/mad` before integrating it as a post-`3_gen_cg_topo` refinement step.
