# Martini 3 Octanol–Water Transfer Free Energy Report

Completed compounds: **25** | Consensus estimate: mean of TI, BAR & MBAR | Experimental ΔG_O→W range: `-7.87` to `37.33` kJ/mol

## Overall Accuracy (Octanol–Water ΔG_O→W in kJ/mol)

| Group        |  n | RMSE (kJ/mol) | MAE (kJ/mol) | Bias (kJ/mol) |    R² |     r |     ρ | ≤2 kJ/mol | ≤4 kJ/mol |
| ------------ | --: | ------------: | -----------: | ------------: | ----: | ----: | ----: | --------: | --------: |
| All          | 25 |          6.72 |         4.64 |         +0.60 | 0.647 | 0.804 | 0.781 |     24.0% |     68.0% |
| sdf_random   | 13 |          8.24 |         5.44 |         +0.48 | 0.593 | 0.770 | 0.797 |     30.8% |     69.2% |
| smiles_sized | 12 |          4.52 |         3.77 |         +0.74 | 0.687 | 0.829 | 0.734 |     16.7% |     66.7% |

## Error Breakdown by Molecular Size (kJ/mol)

| Size Bin | n | Avg HA | Avg Beads | RMSE (kJ/mol) | MAE (kJ/mol) | Bias (kJ/mol) |
| -------- | --: | -----: | --------: | ------------: | -----------: | ------------: |
| XS_5-8   | 8 |    6.4 |       2.8 |          8.24 |         5.64 |         +2.33 |
| S_9-13   | 9 |   11.0 |       5.0 |          4.89 |         3.45 |         +0.59 |
| M_14-19  | 6 |   16.3 |       7.5 |          7.07 |         5.00 |         -3.11 |
| L_20-27  | 2 |   23.5 |       9.0 |          5.90 |         4.87 |         +4.87 |

## Per-Molecule Results (kJ/mol)

| ID     | Name                   | Subset       | HA | Beads | Exp ΔG (kJ/mol) | Calc ΔG (kJ/mol) | Err (Calc-Exp) | dG_solv(W) | dG_solv(O) | Exp logP | Calc logP |
| ------ | ---------------------- | ------------ | --: | ----: | --------------: | ---------------: | -------------: | ---------: | ---------: | -------: | --------: |
| SDF001 | 1555                   | sdf_random   | 18 |     8 |          +37.33 |    +40.22 ± 1.51 |          +2.89 |      +2.38 |     -37.85 |    +6.50 |     +7.00 |
| SDF002 | 1649                   | sdf_random   |  8 |     4 |          +22.57 |    +24.76 ± 0.69 |          +2.19 |     +13.57 |     -11.18 |    +3.93 |     +4.31 |
| SDF005 | 1822                   | sdf_random   |  5 |     2 |           +1.67 |     +5.60 ± 0.52 |          +3.93 |      -3.68 |      -9.28 |    +0.29 |     +0.97 |
| SDF008 | 21                     | sdf_random   |  6 |     3 |           -7.87 |    +12.06 ± 0.49 |         +19.93 |      +5.52 |      -6.54 |    -1.37 |     +2.10 |
| SDF014 | 2892                   | sdf_random   | 14 |     6 |          +33.08 |    +30.09 ± 1.09 |          -2.99 |      +0.25 |     -29.84 |    +5.76 |     +5.24 |
| SDF017 | 2850                   | sdf_random   | 11 |     5 |          +20.91 |    +20.32 ± 0.74 |          -0.59 |      -0.36 |     -20.68 |    +3.64 |     +3.54 |
| SDF020 | 2859                   | sdf_random   | 13 |     6 |          +29.41 |    +27.20 ± 1.00 |          -2.20 |      +5.04 |     -22.16 |    +5.12 |     +4.74 |
| SDF026 | 3006                   | sdf_random   | 15 |     7 |          +22.97 |     +6.79 ± 1.03 |         -16.18 |     -20.63 |     -27.43 |    +4.00 |     +1.18 |
| SDF032 | 2883                   | sdf_random   | 10 |     5 |           +9.59 |    +19.12 ± 0.79 |          +9.52 |      +9.04 |     -10.07 |    +1.67 |     +3.33 |
| SDF035 | 2734                   | sdf_random   |  5 |     2 |          +14.53 |    +14.32 ± 0.47 |          -0.21 |      +6.25 |      -8.07 |    +2.53 |     +2.49 |
| SDF038 | 2208                   | sdf_random   | 11 |     5 |           +4.94 |     +4.89 ± 0.70 |          -0.05 |     -11.77 |     -16.66 |    +0.86 |     +0.85 |
| SDF041 | 363                    | sdf_random   | 11 |     4 |           +7.06 |     -2.41 ± 1.13 |          -9.48 |     -28.32 |     -25.91 |    +1.23 |     -0.42 |
| SDF044 | 1042                   | sdf_random   | 11 |     5 |          +19.64 |    +19.09 ± 0.69 |          -0.55 |      -2.60 |     -21.69 |    +3.42 |     +3.32 |
| SMI001 | 2-Butanol              | smiles_sized |  5 |     2 |           +3.50 |     +1.86 ± 0.60 |          -1.65 |      -8.00 |      -9.86 |    +0.61 |     +0.32 |
| SMI004 | 1,3-Cyclohexadiene     | smiles_sized |  6 |     3 |          +14.19 |    +20.02 ± 0.68 |          +5.83 |     +12.04 |      -7.98 |    +2.47 |     +3.49 |
| SMI007 | 1H-Imidazole, 1-acetyl | smiles_sized |  8 |     3 |           -1.95 |     -4.16 ± 1.03 |          -2.21 |     -26.01 |     -21.85 |    -0.34 |     -0.72 |
| SMI010 | 3-Iodophenol           | smiles_sized |  8 |     3 |          +16.83 |     +7.68 ± 0.84 |          -9.15 |      -7.62 |     -15.30 |    +2.93 |     +1.34 |
| SMI013 | Methanamine, N-(phenyl | smiles_sized |  9 |     4 |           +9.42 |    +13.91 ± 0.67 |          +4.49 |      +1.69 |     -12.23 |    +1.64 |     +2.42 |
| SMI016 | m-(Chloromethyl)anisol | smiles_sized | 10 |     5 |          +15.39 |    +17.57 ± 1.38 |          +2.18 |      +4.13 |     -13.44 |    +2.68 |     +3.06 |
| SMI019 | 1,2,3,4-H4-Isoquinolin | smiles_sized | 13 |     6 |           +7.75 |     +9.77 ± 1.00 |          +2.02 |     -16.09 |     -25.86 |    +1.35 |     +1.70 |
| SMI022 | 6-Quinolinecarboxylic  | smiles_sized | 15 |     7 |          +15.16 |    +17.96 ± 0.87 |          +2.80 |     -10.49 |     -28.45 |    +2.64 |     +3.13 |
| SMI025 | Sulfaperin             | smiles_sized | 18 |     8 |           +1.95 |     -0.70 ± 1.36 |          -2.65 |     -36.36 |     -35.66 |    +0.34 |     -0.12 |
| SMI028 | 11-Demethylellipticine | smiles_sized | 18 |     9 |          +23.32 |    +20.81 ± 1.25 |          -2.51 |      -9.13 |     -29.94 |    +4.06 |     +3.62 |
| SMI033 | CHEMBL151417           | smiles_sized | 21 |     9 |          +10.63 |    +12.18 ± 1.49 |          +1.55 |     -27.53 |     -39.71 |    +1.85 |     +2.12 |
| SMI040 | BR-N(2,6-IPRPH)CARBAMO | smiles_sized | 26 |     9 |           +1.15 |     +9.35 ± 1.82 |          +8.20 |     -46.63 |     -55.98 |    +0.20 |     +1.63 |

## Plots

- `metrics_overview.png` — SASA (A), Octanol–Water ΔG (B), and Bonded Wasserstein (C) via `plot_metrics.py`
- `plots/fe_octanol_parity.png` — Predicted vs. Experimental Octanol–Water ΔG (kJ/mol)
- `plots/error_by_size.png` — Signed ΔG error vs. heavy atoms and CG beads
