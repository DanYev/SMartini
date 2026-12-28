# Bead-Optimizer GNN Evaluation Summary (Scaffold Val Set)

- **Generated:** 2026-12-27 21:11
- **Head:** `discrete` | **max_step:** `4` | **allow_hal_to_cn:** `False`
- **Model:** `hidden_dim=96`, `aa_layers=3`, `cg_layers=2`, `dropout=0.1`
- **Loss:** `Huber(δ=4.0)` + `λ_prior=0.15` + `λ_ent=0.0`
- **Split:** train=`12,984` | val=`2,291` | best_epoch=`55`

## 1. Overall Scaffold Validation Metrics

| Model | n | R² | Spearman ρ | MAE (kJ/mol) | RMSE (kJ/mol) | Bias (kJ/mol) | Within ±4 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Initial SMartini | 2,291 | 0.612 | 0.818 | 7.50 | 10.79 | +3.30 | 36.4% |
| **GNN-Optimized (discrete)** | 2,291 | **0.769** | **0.907** | **3.58** | **5.59** | **+0.52** | **69.3%** |

## 2. Hard Chemical & Steric Constraint Audit

| Check | Count |
|---|---:|
| Total validation beads | 16,844 |
| Beads changed | 10,299 (61.1%) |
| Validity mask violations | **0** |
| Bead size (`T/S/R`) violations | **0** |
| H-bond mode (`0/a/d`) violations | **0** |
| Pure hydrocarbon → non-`C` violations | **0** |
| Halogen constraint violations | **0** |
| Non-ring `TC5` violations | **0** |

## 3. Validation MAE & Bias by Size Bin

| Size Bin | n | Init MAE | Opt MAE | Init Bias | Opt Bias |
|---|---:|---:|---:|---:|---:|
| `XXS_1-4` | 10 | 1.98 | **1.91** | +0.49 | -0.41 |
| `XS_5-8` | 272 | 3.80 | **2.54** | +1.81 | +1.02 |
| `S_9-13` | 573 | 5.31 | **2.95** | +1.85 | +0.36 |
| `M_14-19` | 733 | 6.91 | **3.46** | +1.47 | -0.54 |
| `L_20-27` | 533 | 9.83 | **3.75** | +5.54 | +0.71 |
| `XL_28-45` | 161 | 14.55 | **5.98** | +9.47 | +2.70 |
| `XXL_46+` | 9 | 49.65 | **33.31** | +49.65 | +33.18 |

## 4. Top 20 Bead Transitions (`old -> new`)

| Transition | Count |
|---|---:|
| `TC5 -> TC6` | 2,589 |
| `TC3 -> TC6` | 1,076 |
| `TN5a -> TN4a` | 395 |
| `TN3a -> TN4a` | 349 |
| `TN5a -> TN6a` | 287 |
| `TC4 -> TC6` | 276 |
| `TN5d -> TN6d` | 243 |
| `TN6a -> TN4a` | 239 |
| `SC5 -> SC6` | 226 |
| `TN5d -> TP2d` | 214 |
| `SC3 -> SC6` | 195 |
| `TX3 -> TX2` | 188 |
| `TN5d -> TN3d` | 186 |
| `TN5d -> TN4d` | 149 |
| `TN5a -> TP1a` | 129 |
| `SP3d -> SP1d` | 118 |
| `SP2d -> SP1d` | 116 |
| `TP1d -> TN3d` | 106 |
| `TN3a -> TN6a` | 103 |
| `SN5a -> SN6a` | 96 |
