# Martini 3 Octanol–Water Free Energy Comparison Report

Completed compounds: **1** | Experimental logP range: `2.73` to `2.73`

## Overall Accuracy (Calculated vs. Experimental logP)

| Group | Estimator | n | RMSE |  MAE |  Bias | R² | r | ρ | ≤0.5 (%) | ≤1.0 (%) |
| ----- | --------- | --: | ---: | ---: | ----: | --: | --: | --: | -------: | -------: |
| All   | MBAR      | 1 | 0.40 | 0.40 | +0.40 |  — | — | — |   100.0% |   100.0% |
| All   | BAR       | 1 | 0.27 | 0.27 | +0.27 |  — | — | — |   100.0% |   100.0% |
| All   | TI        | 1 | 0.34 | 0.34 | +0.34 |  — | — | — |   100.0% |   100.0% |

## Error Breakdown by Molecular Size (MBAR)

| Size Bin | n | Avg HA | Avg Beads | RMSE (MBAR) | MAE (MBAR) | Bias (MBAR) |
| -------- | --: | -----: | --------: | ----------: | ---------: | ----------: |
| XS_5-8   | 1 |    7.0 |       3.0 |        0.40 |       0.40 |       +0.40 |

## Per-Molecule Results

| ID     | Name    | Subset       | HA | Beads | Exp logP |    MBAR logP |     BAR logP |      TI logP | Err (MBAR-Exp) | dG_solv(W) | dG_solv(O) | dG_W->O (kJ/mol) |
| ------ | ------- | ------------ | --: | ----: | -------: | -----------: | -----------: | -----------: | -------------: | ---------: | ---------: | ---------------: |
| SMI006 | Toluene | smiles_sized |  7 |     3 |    +2.73 | +3.13 ± 0.11 | +3.00 ± 0.07 | +3.07 ± 0.14 |          +0.40 |      +8.29 |      -9.67 |    -17.96 ± 0.65 |

## Plots

- `plots/logp_parity.png` — Predicted (MBAR) vs. Experimental logP parity plot
- `plots/estimator_comparison.png` — TI vs. BAR vs. MBAR consistency check
- `plots/error_by_size.png` — Signed logP error vs. heavy atoms and CG beads
- `plots/dhdl_profiles/<MOL_ID>_dhdl.png` — Per-molecule decoupling curves
