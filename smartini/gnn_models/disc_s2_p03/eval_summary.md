# Bead-Optimizer GNN Evaluation Summary (Scaffold Val Set)

- **Generated:** 2026-12-27 21:11
- **Head:** `discrete` | **max_step:** `2` | **allow_hal_to_cn:** `False`
- **Model:** `hidden_dim=96`, `aa_layers=3`, `cg_layers=2`, `dropout=0.1`
- **Loss:** `Huber(δ=4.0)` + `λ_prior=0.3` + `λ_ent=0.0`
- **Split:** train=`12,984` | val=`2,291` | best_epoch=`56`

## 1. Overall Scaffold Validation Metrics

| Model | n | R² | Spearman ρ | MAE (kJ/mol) | RMSE (kJ/mol) | Bias (kJ/mol) | Within ±4 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Initial SMartini | 2,291 | 0.612 | 0.818 | 7.50 | 10.79 | +3.30 | 36.4% |
| **GNN-Optimized (discrete)** | 2,291 | **0.799** | **0.923** | **3.25** | **5.22** | **+0.09** | **74.2%** |

## 2. Hard Chemical & Steric Constraint Audit

| Check | Count |
|---|---:|
| Total validation beads | 16,844 |
| Beads changed | 10,689 (63.5%) |
| Validity mask violations | **0** |
| Bead size (`T/S/R`) violations | **0** |
| H-bond mode (`0/a/d`) violations | **0** |
| Pure hydrocarbon → non-`C` violations | **0** |
| Halogen constraint violations | **0** |
| Non-ring `TC5` violations | **0** |

## 3. Validation MAE & Bias by Size Bin

| Size Bin | n | Init MAE | Opt MAE | Init Bias | Opt Bias |
|---|---:|---:|---:|---:|---:|
| `XXS_1-4` | 10 | 1.98 | **1.86** | +0.49 | +0.45 |
| `XS_5-8` | 272 | 3.80 | **2.16** | +1.81 | +0.77 |
| `S_9-13` | 573 | 5.31 | **2.69** | +1.85 | -0.06 |
| `M_14-19` | 733 | 6.91 | **3.17** | +1.47 | -1.06 |
| `L_20-27` | 533 | 9.83 | **3.49** | +5.54 | +0.45 |
| `XL_28-45` | 161 | 14.55 | **5.18** | +9.47 | +1.77 |
| `XXL_46+` | 9 | 49.65 | **32.71** | +49.65 | +30.78 |

## 4. Top 20 Bead Transitions (`old -> new`)

| Transition | Count |
|---|---:|
| `TC5 -> TC6` | 2,498 |
| `TC3 -> TC5` | 948 |
| `TC3 -> TC6` | 374 |
| `TN5d -> TP1d` | 329 |
| `TN5a -> TN4a` | 326 |
| `TN3a -> TN4a` | 320 |
| `TN5a -> TN6a` | 281 |
| `TN5d -> TN3d` | 267 |
| `TN6a -> TN5a` | 247 |
| `SC3 -> SC4` | 219 |
| `SC3 -> SC5` | 216 |
| `TN5a -> TP1a` | 209 |
| `TC4 -> TC5` | 205 |
| `TC5 -> TC4` | 174 |
| `TN6a -> TP1a` | 170 |
| `SC5 -> SC6` | 170 |
| `TP1d -> TN5d` | 166 |
| `TN6a -> TN3a` | 155 |
| `TX3 -> TX2` | 134 |
| `TN5d -> TN6d` | 133 |
