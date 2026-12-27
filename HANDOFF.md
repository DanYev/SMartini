# Session Handoff — SMartini Bead-Assignment Diagnostics & Improvement

**Date:** 2026-12-27 00:26 (branch `dev`, HEAD `b4a8477`)  
**Workspace:** `/home/dyangali/smartini`  
**Environment:** `/home/dyangali/.conda/envs/smartini/bin/python` (`mamba activate smartini`), GROMACS module `gromacs-2023.3-openmpi-cuda-qx` (AVX2-safe; do NOT use `gromacs/2023.4-gpu`).

---

## 1. What Was Just Completed

### A. Bead-Assignment Error Attribution Dashboard (`metrics/analyze_beads.py`)
Created executable, pyright-clean (`0 errors`) script `metrics/analyze_beads.py` that diagnoses Martini 3 bead-type assignment errors from completed FE runs:
- **Ridge linear attribution (`err_m ≈ Σ n_{m,b} δ_b`)** with molecule-level bootstrap 95% CIs (`+` = too lipophilic, `-` = too hydrophilic) at both **bead-type** and **`(fragment_smiles -> bead_type)`** levels.
- **Whole-molecule additivity decomposition:** compares `ΔG_add = Σ ΔG_M3(b)` vs. simulated `ΔG_FE` vs. `ΔG_exp`.
- **SMartini vs. Martini 3 Expert (MAD) topology comparison** automatically matched against `smartini/cgmd_params/martini_v3.0.0_small_molecules_v2.itp`.
- **Outputs generated and visually verified:**
  - `metrics/mad/{bead_attribution_summary.csv, bead_attribution_report.md, plots/bead_attribution.png}` (`n=82`)
  - `metrics/work/{bead_attribution_summary.csv, bead_attribution_report.md, plots/bead_attribution.png}` (`n=90`)

### B. Key Quantitative Findings (Root Cause Identified!)
1. **Additivity proxy is remarkably accurate:**
   - `metrics/mad` (`n=82`): `ΔG_add` vs `ΔG_FE` has **`R² = 0.967, MAE = 1.44 kJ/mol`**!
   - `metrics/work` (`n=90`): `ΔG_add` vs `ΔG_FE` has **`R² = 0.946, MAE = 3.92 kJ/mol`**!
   - This means we can **rapidly evaluate bead-assignment changes offline** via `Σ ΔG_M3(b)` before spending HPC time on MD.
2. **Double Root-Cause Bug in `smartini/solver.py` + `smartini/logP_smi_extended.dat`:**
   - **Bug 1 (H-capping destroys bond context):** `substruct2smi()` (lines ~758–806 of `smartini/solver.py`) deletes non-bead heavy atoms and caps open valences with `-H`. Ethers/esters (`R-O-R'`) become alcohols (`CO` = methanol, `CCO` = ethanol); tertiary/aromatic nitrogens become primary amines (`CN`); linear vs. cyclic alkanes all become `CC`/`CCC`/`CCCC`.
   - **Bug 2 (`logP_smi_extended.dat` duplicate-key collision):** `smartini/logP_smi_extended.dat` literally contains MULTIPLE rows for the same SMILES representing different chemical classes, e.g.:
     - Ethers (lines 327–333): `CO = -1.4` (`TN3a`), `CCO = 0.2` (`SN3a`), `COC = 0.2`
     - Cyclic ethers/esters (lines 341–344): `CO = -3.1`, `CCO = -1.8`, `COC = -1.8`
     - Alcohols (lines 374–378): `CO = -7.2` (`TP2`), `CCO = -5.2` (`SP2`)
     - Alkanes (lines 1–13): linear `CC = 12.0, CCC = 14.2, CCCC = 18.9` vs. cyclic `CC = 6.7, CCC = 9.2, CCCC = 13.8`
     - Because `smi2alogps()` loads this into a plain Python `dict` (`logP_data[key] = float(val)`), the **last entry silently overwrites all earlier ones**! So every ether (`hbond_a > 0, hbond_d == 0`) gets methanol/ethanol's `-7.2 / -5.2` $\to$ assigned **`TP2a` / `SP2a`** instead of **`TN3a` / `SN3a`**!
   - Other notable quirks found in `logP_smi_extended.dat`:
     - `CC(C)O = 9.9` (line 350) vs `CC(O)C = -2` (line 379) — RDKit canonicalizes isopropanol to `CC(C)O` (so it gets `9.9`!).
     - `N(C)C)` (line 306) has a syntax typo (unmatched `)`).
3. **Offline Benchmark of JUST the Acceptor-Only Ether Fix (`CO -> TP2a` $\to$ `TN3a`, `CCO -> SP2a` $\to$ `SN3a`):**
   - **`metrics/mad` (`n=82`, 12 beads / 11 mols changed):**
     - Add vs Exp: `R² = 0.832 → 0.865`, `MAE = 3.12 → 2.73 kJ/mol` (matches Martini 3 Experts `2.71 kJ/mol`!)
     - Est. FE vs Exp: **`R² = 0.806 → 0.845`**, **`MAE = 2.91 → 2.51 kJ/mol`**!
     - MAD class counts: `P: 21 → 9`, `N: 46 → 58` (Expert: `P = 3, N = 61`).
   - **`metrics/work` (`n=90`, 34 beads / 20 mols changed):**
     - Add vs Exp: `R² = 0.462 → 0.601`, `MAE = 8.56 → 6.86 kJ/mol`!
     - Est. FE vs Exp: **`R² = 0.494 → 0.612`**, **`MAE = 6.24 → 5.06 kJ/mol`** (`+0.12 R²`, `-1.18 kJ/mol MAE` from one bug fix!).

---

## 2. Live / Uncommitted Workspace State

### Uncommitted changes currently in working tree (do NOT lose these):
- `pipeline/4_cg_md.py`: `editconf d="1.5"` (fixes 22 small-ring MAD `fit_cg_md_c1` box-too-small crashes).
- `metrics/free_energy/1_cg_molecules.py`, `metrics/free_energy/4_analyze_fe.py`, `metrics/plot_metrics.py`: clean handling of blank `exp_logp` (`NBAPH`, `TDMBI`).
- `metrics/analyze_beads.py` + generated `bead_attribution_*` outputs in `metrics/mad/` and `metrics/work/`.
- `metrics/mad/` refreshed summaries & plots (note: `metrics/submit_fe_batches.py` was modified earlier — check `git diff metrics/submit_fe_batches.py` before committing).

### SLURM Jobs Status (at 00:25):
- All 9 MAD fitting jobs (`23409132–23409140`) and 2 of 3 MAD FE jobs (`23409141`, `23409142`) **already completed!**
- Still running/pending at 00:25:
  - `23409143` (`fe_b003_`, running ~11 min — almost done)
  - `23409188`, `23409189` (`sasa_b00`, pending — user submitted SASA batches for the newly finished MAD trajectories!)

---

## 3. Exact Next Steps for the Next Agent

1. **Refresh MAD benchmark results once SLURM jobs finish:**
   ```bash
   squeue -u dyangali
   python metrics/calc_wasserstein.py --merge
   python metrics/calc_sasa.py --merge
   python metrics/free_energy/4_analyze_fe.py
   python metrics/plot_metrics.py
   python metrics/analyze_beads.py --work-dirs metrics/mad --out-dir metrics/mad
   python metrics/update_failed.py
   ```
   Confirm MAD now reaches ~89–90/90 SASA, Wasserstein, and ~83/83 FE (all molecules with `exp_logp`).

2. **Implement the Context-Aware Bead Assignment Fix in `smartini/solver.py`:**
   - **Step 2a — Fix ether/alcohol & H-bond/ring context in `get_bead_types()` / `substruct2smi()` / `smi2alogps()`:**
     - Instead of silently overwriting duplicates in `logP_smi_extended.dat` or capping cut bonds to `O`/`N` with `-H`:
       - Distinguish **acceptor-only** (`hbond_a_flag > 0 and hbond_d_flag == 0`) vs. **donor** (`hbond_d_flag > 0`) oxygen/nitrogen fragments!
       - Specifically: when a bead contains an oxygen (`CO`/`OC`, `CCO`/`OCC`) with `hbond_d_flag == 0` (ether/ester/acetal oxygen whose bond was cut), look up the ether `ΔG` (`CO` $\to$ `-1.4` / `TN3a`, `CCO` $\to$ `0.2` / `SN3a`, or methyl-capped `COC`/`CCOC` while keeping the bead's true heavy-atom count `count_letters(smi_frag)` for `T`/`S`/`R` sizing).
       - Also inspect the next highest-impact systematic errors from `bead_attribution_report.md`:
         1. `CO -> TP2d` on phenols (`BZDOL`, `IOPHE`, `PCRE`: δ = `-2.64 kJ/mol` on MAD; experts use `SN6` / `TN6` or `TP1d` for aryl-OH vs aliphatic-OH).
         2. `CC -> TC3 / TC4` (`δ = +1.3 to +3.7 kJ/mol` — duplicated `CC`/`CCC`/`CCCC` rows in `logP_smi_extended.dat` + ring vs. chain alkane mismatch).
         3. `CN -> TN6a / TN5d` (`δ = -3.9 / +1.4 kJ/mol` — heteroaromatic N vs. amide vs. tertiary/primary amine).
         4. `FC(F)F -> X4` (`δ = -3.96 kJ/mol`), `C=CCl -> SX3` (`δ = -3.22 kJ/mol`), `OC=O -> SN6d` (`δ = +2.92 kJ/mol`), `P=S -> TC6` (`δ = -3.98 kJ/mol`).
   - **Step 2b — Handle Unit Tests (`tests/test_gen_cg_topo.py`):**
     - **IMPORTANT:** `tests/refs/ANP/ANP_initial.itp` (beads 9 `SP2a` and 12 `TP2a`) and `tests/refs/CLA/CLA_initial.itp` (beads 9 `SP2a` and 20 `TP2a`) currently expect the old buggy `TP2a`/`SP2a` assignments!
     - Ask the user whether to:
       1. Update `tests/refs/{ANP,CLA}/*_initial.itp` to the fixed bead types, OR
       2. Gate the improved assigner behind a config option in `smartini/config.py` / `config.yaml` until validated by full FE simulations.
   - **Step 2c — Offline + Live Validation:**
     - Run an offline script comparing `ΔG_add = Σ ΔG_M3(b)` vs `ΔG_exp` and MAD expert match across all 82 MAD + 90 `test_set` molecules for each rule refinement.
     - Validate the top changed ether/anisole compounds (`XBZ`, `4NIAN`, `XNAPH`, `BRA`, `PBZOA`, `MBZOA`, `OMA`) with fast 7-window CG FE (~1.5 min/mol) to confirm actual MD `ΔG_FE` improves as predicted!
     - Run `python -m pytest -q` and `basedpyright --pythonpath /home/dyangali/.conda/envs/smartini/bin/python --level error smartini pipeline metrics`.

3. **Medium-Term ML / GNN Bead Assigner Roadmap (after rule-based fixes):**
   - Once the low-hanging capping/table bugs are fixed, `metrics/analyze_beads.py` gives the clean residual signal for training a lightweight **bead-level ΔG / type predictor** (e.g., Morgan/RDKit local environment fingerprints of the bead atoms + 1–2-hop neighborhood in the full molecule, or a small GNN/MPNN over the AA graph pooled by bead membership) trained against:
     1. Whole-molecule experimental `ΔG_OW` (via weakly-supervised additive sum loss `Σ_b f_θ(bead_b, mol) ≈ ΔG_exp`, leveraging `R² = 0.967` additivity! There are thousands of experimental LogP molecules in `datasets/`!), plus
     2. Expert Martini 3 bead labels on MAD (`90` molecules) as auxiliary supervision.
   - Then snap predicted per-bead `ΔG_b` + H-bond/ring/halogen/charge class to the nearest Martini 3 bead type, and iteratively validate via active learning with the fast 7-window FE pipeline!

4. **Commit when ready:**
   - Remember `.gitignore` tracks ONLY `*_summary.csv`, `*_report.md`, and `plots/*.png` under `metrics/work/` and `metrics/mad/`. Delete `HANDOFF.md` once no longer needed (or keep untracked).
