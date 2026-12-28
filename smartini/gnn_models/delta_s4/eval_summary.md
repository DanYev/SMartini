# Bead-Optimizer GNN Evaluation Summary (Scaffold Val Set)

- **Generated:** 2026-12-27 21:10
- **Head:** `delta` | **max_step:** `4` | **allow_hal_to_cn:** `False`
- **Model:** `hidden_dim=96`, `aa_layers=3`, `cg_layers=2`, `dropout=0.1`
- **Loss:** `Huber(δ=4.0)` + `λ_prior=0.15` + `λ_ent=0.0`
- **Split:** train=`12,984` | val=`2,291` | best_epoch=`49`

## 1. Overall Scaffold Validation Metrics

| Model | n | R² | Spearman ρ | MAE (kJ/mol) | RMSE (kJ/mol) | Bias (kJ/mol) | Within ±4 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Initial SMartini | 2,291 | 0.612 | 0.818 | 7.50 | 10.79 | +3.30 | 36.4% |
| **GNN-Optimized (discrete)** | 2,291 | **0.817** | **0.932** | **2.97** | **5.00** | **+0.63** | **78.1%** |

## 2. Hard Chemical & Steric Constraint Audit

| Check | Count |
|---|---:|
| Total validation beads | 16,844 |
| Beads changed | 12,281 (72.9%) |
| Validity mask violations | **0** |
| Bead size (`T/S/R`) violations | **0** |
| H-bond mode (`0/a/d`) violations | **0** |
| Pure hydrocarbon → non-`C` violations | **0** |
| Halogen constraint violations | **0** |
| Non-ring `TC5` violations | **0** |

## 3. Validation MAE & Bias by Size Bin

| Size Bin | n | Init MAE | Opt MAE | Init Bias | Opt Bias |
|---|---:|---:|---:|---:|---:|
| `XXS_1-4` | 10 | 1.98 | **1.62** | +0.49 | +0.53 |
| `XS_5-8` | 272 | 3.80 | **2.18** | +1.81 | +0.81 |
| `S_9-13` | 573 | 5.31 | **2.49** | +1.85 | +0.10 |
| `M_14-19` | 733 | 6.91 | **2.56** | +1.47 | -0.38 |
| `L_20-27` | 533 | 9.83 | **3.26** | +5.54 | +1.42 |
| `XL_28-45` | 161 | 14.55 | **5.35** | +9.47 | +2.34 |
| `XXL_46+` | 9 | 49.65 | **32.99** | +49.65 | +32.91 |

## 4. Top 20 Bead Transitions (`old -> new`)

| Transition | Count |
|---|---:|
| `TC5 -> TC6` | 2,904 |
| `TC3 -> TC4` | 926 |
| `TC3 -> TC5` | 703 |
| `TC3 -> TC6` | 527 |
| `TN3a -> TN4a` | 344 |
| `TN5a -> TN6a` | 239 |
| `TN5a -> TN3a` | 228 |
| `SC5 -> SC6` | 215 |
| `SC3 -> SC4` | 214 |
| `TN5d -> TN6d` | 205 |
| `TC5 -> TC4` | 186 |
| `TC4 -> TC5` | 165 |
| `TN6a -> TN5a` | 164 |
| `SC3 -> SC5` | 145 |
| `TN5d -> TN3d` | 142 |
| `TN5d -> TN4d` | 139 |
| `TN5a -> TN4a` | 135 |
| `TX3 -> TX2` | 133 |
| `TN5d -> TP1d` | 131 |
| `TN6a -> TP1a` | 128 |
