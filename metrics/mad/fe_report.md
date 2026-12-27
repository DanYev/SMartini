# Martini 3 Octanol–Water Transfer Free Energy Report

Completed compounds: **82** | Consensus estimate: mean of TI, BAR & MBAR | Experimental ΔG_O→W range: `-4.14` to `33.48` kJ/mol

## Overall Accuracy (Octanol–Water ΔG_O→W in kJ/mol)

| Group |  n | RMSE (kJ/mol) | MAE (kJ/mol) | Bias (kJ/mol) |    R² |     r |     ρ | ≤2 kJ/mol | ≤4 kJ/mol |
| ----- | --: | ------------: | -----------: | ------------: | ----: | ----: | ----: | --------: | --------: |
| All   | 82 |          3.72 |         2.91 |         +0.03 | 0.806 | 0.898 | 0.881 |     41.5% |     74.4% |

## Error Breakdown by Molecular Size (kJ/mol)

| Size Bin |  n | Avg HA | Avg Beads | RMSE (kJ/mol) | MAE (kJ/mol) | Bias (kJ/mol) |
| -------- | --: | -----: | --------: | ------------: | -----------: | ------------: |
| XS_5-8   | 48 |    6.5 |       3.0 |          3.47 |         2.78 |         +0.48 |
| S_9-13   | 30 |    9.8 |       4.4 |          4.06 |         3.04 |         -0.43 |
| M_14-19  |  4 |   15.0 |       7.0 |          4.10 |         3.53 |         -1.96 |

## Per-Molecule Results (kJ/mol)

| ID    | Name                   | Subset         | HA | Beads | Exp ΔG (kJ/mol) | Calc ΔG (kJ/mol) | Err (Calc-Exp) | dG_solv(W) | dG_solv(O) | Exp logP | Calc logP |
| ----- | ---------------------- | -------------- | --: | ----: | --------------: | ---------------: | -------------: | ---------: | ---------: | -------: | --------: |
| 1MIMI | 1-Methylimidazole      | mad_alessandri |  6 |     3 |           -0.34 |     +3.38 ± 0.71 |          +3.72 |      -5.63 |      -9.01 |    -0.06 |     +0.59 |
| 2MPYR | 2-Methylpyridine       | mad_alessandri |  7 |     3 |           +6.38 |     +8.69 ± 0.82 |          +2.31 |      -1.04 |      -9.72 |    +1.11 |     +1.51 |
| 2NIMX | 2-Nitro-m-xylene       | mad_alessandri | 11 |     4 |          +16.94 |    +16.73 ± 0.98 |          -0.22 |      -3.08 |     -19.81 |    +2.95 |     +2.91 |
| 2NITL | 2-Nitrotoluene         | mad_alessandri | 10 |     4 |          +13.21 |    +14.80 ± 0.74 |          +1.59 |      -2.11 |     -16.90 |    +2.30 |     +2.58 |
| 4MIMI | 4-Methylimidazole      | mad_alessandri |  6 |     3 |           +1.32 |     -0.63 ± 0.55 |          -1.95 |     -10.72 |     -10.09 |    +0.23 |     -0.11 |
| 4NIAN | 4-Nitroanisole         | mad_alessandri | 11 |     5 |          +11.66 |     +2.64 ± 0.88 |          -9.02 |     -16.15 |     -18.78 |    +2.03 |     +0.46 |
| ACPH  | Acetophenone           | mad_alessandri |  9 |     4 |           +9.07 |    +12.11 ± 0.74 |          +3.04 |      -2.35 |     -14.46 |    +1.58 |     +2.11 |
| ANIL  | Aniline                | mad_alessandri |  7 |     3 |           +5.17 |     +8.25 ± 0.59 |          +3.08 |      -1.47 |      -9.71 |    +0.90 |     +1.44 |
| ANTH  | Anthracene             | mad_alessandri | 14 |     7 |          +25.56 |    +28.15 ± 0.92 |          +2.59 |      +8.12 |     -20.02 |    +4.45 |     +4.90 |
| BEAL  | Benzaldehyde           | mad_alessandri |  8 |     4 |           +8.47 |    +12.02 ± 0.68 |          +3.55 |      -0.15 |     -12.17 |    +1.48 |     +2.09 |
| BENZ  | Benzene                | mad_alessandri |  6 |     3 |          +12.23 |    +12.79 ± 0.65 |          +0.56 |      +7.11 |      -5.68 |    +2.13 |     +2.23 |
| BRA   | 4-Bromoanisole         | mad_alessandri |  9 |     4 |          +17.52 |    +10.45 ± 0.74 |          -7.06 |      -3.43 |     -13.89 |    +3.05 |     +1.82 |
| BRBZ  | Bromobenzene           | mad_alessandri |  7 |     3 |          +17.17 |    +15.03 ± 0.67 |          -2.15 |      +5.13 |      -9.89 |    +2.99 |     +2.62 |
| BZDOL | 1,3-Benzenediol (Resor | mad_alessandri |  8 |     3 |           +4.59 |     -1.91 ± 2.00 |          -6.50 |     -17.58 |     -15.67 |    +0.80 |     -0.33 |
| BZIM  | Benzimidazole          | mad_alessandri |  9 |     4 |           +7.58 |     +8.27 ± 0.71 |          +0.69 |      -9.00 |     -17.28 |    +1.32 |     +1.44 |
| BZNI  | Benzonitrile           | mad_alessandri |  8 |     4 |           +8.96 |    +13.60 ± 0.67 |          +4.64 |      +3.66 |      -9.94 |    +1.56 |     +2.37 |
| BZQU  | 1,4-Benzoquinone       | mad_alessandri |  8 |     4 |           +1.15 |     +7.95 ± 0.56 |          +6.80 |      -5.32 |     -13.27 |    +0.20 |     +1.38 |
| BZTA  | Benzothiazole          | mad_alessandri |  9 |     4 |          +11.54 |    +10.26 ± 0.65 |          -1.28 |      -6.09 |     -16.35 |    +2.01 |     +1.79 |
| BZTF  | Benzotrifluoride       | mad_alessandri | 10 |     4 |          +17.29 |    +19.68 ± 1.02 |          +2.39 |      +2.27 |     -17.41 |    +3.01 |     +3.43 |
| BZTH  | Benzothiophene         | mad_alessandri |  9 |     4 |          +17.92 |    +16.58 ± 0.69 |          -1.34 |      +1.75 |     -14.83 |    +3.12 |     +2.89 |
| CAFF  | Caffeine               | mad_alessandri | 14 |     7 |           -0.40 |     -5.85 ± 1.02 |          -5.45 |     -33.85 |     -27.99 |    -0.07 |     -1.02 |
| CHEX  | Cyclohexane            | mad_alessandri |  6 |     3 |          +19.76 |    +20.19 ± 0.50 |          +0.43 |     +10.42 |      -9.76 |    +3.44 |     +3.52 |
| CHEXE | Cyclohexene            | mad_alessandri |  6 |     3 |          +16.43 |    +19.64 ± 0.56 |          +3.21 |     +10.71 |      -8.93 |    +2.86 |     +3.42 |
| CLBZ  | Chlorobenzene          | mad_alessandri |  7 |     3 |          +16.45 |    +17.10 ± 0.97 |          +0.65 |      +5.90 |     -11.20 |    +2.87 |     +2.98 |
| CLPR  | Chlorpropham           | mad_alessandri | 14 |     5 |          +20.16 |    +14.65 ± 0.97 |          -5.51 |     -22.34 |     -36.98 |    +3.51 |     +2.55 |
| CLTL  | 2-Chlorotoluene        | mad_alessandri |  8 |     4 |          +19.64 |    +18.89 ± 0.66 |          -0.75 |      +9.22 |      -9.67 |    +3.42 |     +3.29 |
| CNAP  | 1-Chloronaphthalene    | mad_alessandri | 11 |     5 |          +23.26 |    +26.73 ± 1.03 |          +3.47 |      +9.26 |     -17.46 |    +4.05 |     +4.65 |
| CPR   | Cyclopropane           | mad_alessandri |  3 |     1 |           +9.88 |    +12.31 ± 1.14 |          +2.44 |      +8.43 |      -3.88 |    +1.72 |     +2.14 |
| CUME  | Cumene                 | mad_alessandri |  9 |     4 |          +21.02 |    +20.86 ± 0.73 |          -0.16 |      +7.03 |     -13.83 |    +3.66 |     +3.63 |
| CYPE  | Cyclopentane           | mad_alessandri |  5 |     2 |          +17.23 |    +16.44 ± 0.49 |          -0.79 |      +5.55 |     -10.90 |    +3.00 |     +2.86 |
| CYPO  | Cyclopentanone         | mad_alessandri |  6 |     3 |           +2.18 |    +10.83 ± 0.53 |          +8.65 |      +0.72 |     -10.12 |    +0.38 |     +1.89 |
| CYPOL | Cyclopentanol          | mad_alessandri |  6 |     3 |           +4.08 |     +5.62 ± 0.49 |          +1.54 |      -4.07 |      -9.69 |    +0.71 |     +0.98 |
| DBRBZ | 1,2-Dibromobenzene     | mad_alessandri |  8 |     4 |          +20.91 |    +17.82 ± 0.61 |          -3.09 |      +6.50 |     -11.32 |    +3.64 |     +3.10 |
| DCLBZ | 1,2-Dichlorobenzene    | mad_alessandri |  8 |     4 |          +19.70 |    +18.30 ± 0.87 |          -1.40 |      +6.89 |     -11.41 |    +3.43 |     +3.19 |
| DIOX  | 1,4-Dioxane            | mad_alessandri |  6 |     3 |           -1.55 |     -4.69 ± 0.54 |          -3.14 |     -16.05 |     -11.36 |    -0.27 |     -0.82 |
| DMAN  | N,N-Dimethylaniline    | mad_alessandri |  9 |     4 |          +13.27 |    +21.68 ± 1.21 |          +8.42 |      +8.31 |     -13.38 |    +2.31 |     +3.78 |
| DMBZQ | 2,5-Dimethyl-1,4-benzo | mad_alessandri | 10 |     4 |           +7.35 |    +11.95 ± 0.88 |          +4.59 |      -7.69 |     -19.64 |    +1.28 |     +2.08 |
| DXLA  | 1,3-Dioxolane          | mad_alessandri |  5 |     2 |           -2.13 |     -8.14 ± 0.49 |          -6.01 |     -23.85 |     -15.72 |    -0.37 |     -1.42 |
| EBEN  | Ethylbenzene           | mad_alessandri |  8 |     4 |          +18.09 |    +21.26 ± 1.17 |          +3.17 |     +11.63 |      -9.62 |    +3.15 |     +3.70 |
| ENAPH | 1-Ethylnaphthalene     | mad_alessandri | 12 |     6 |          +25.24 |    +27.62 ± 0.95 |          +2.38 |     +11.63 |     -15.99 |    +4.39 |     +4.81 |
| FURA  | Furan                  | mad_alessandri |  5 |     2 |           +7.70 |     +8.17 ± 0.50 |          +0.47 |      -0.66 |      -8.82 |    +1.34 |     +1.42 |
| IMID  | Imidazole              | mad_alessandri |  5 |     2 |           -0.46 |     -4.61 ± 0.59 |          -4.15 |     -18.03 |     -13.42 |    -0.08 |     -0.80 |
| INDA  | Indazole               | mad_alessandri |  9 |     4 |          +10.17 |     +7.98 ± 0.63 |          -2.19 |      -9.90 |     -17.88 |    +1.77 |     +1.39 |
| INDO  | Indole                 | mad_alessandri |  9 |     4 |          +12.29 |    +16.07 ± 2.07 |          +3.78 |      -1.22 |     -17.29 |    +2.14 |     +2.80 |
| IOBZ  | Iodobenzene            | mad_alessandri |  7 |     3 |          +18.67 |    +15.63 ± 0.65 |          -3.03 |      +6.82 |      -8.81 |    +3.25 |     +2.72 |
| IOPHE | 2-Iodophenol           | mad_alessandri |  8 |     4 |          +15.22 |     +9.54 ± 0.66 |          -5.68 |      -1.55 |     -11.09 |    +2.65 |     +1.66 |
| MBZOA | Methyl benzoate        | mad_alessandri | 10 |     5 |          +12.18 |     +5.81 ± 0.68 |          -6.37 |     -10.19 |     -16.00 |    +2.12 |     +1.01 |
| MCYPE | Methylcyclopentane     | mad_alessandri |  6 |     3 |          +19.36 |    +20.33 ± 0.46 |          +0.97 |     +10.87 |      -9.45 |    +3.37 |     +3.54 |
| MESI  | Mesitylene             | mad_alessandri |  9 |     3 |          +20.10 |    +21.48 ± 0.94 |          +1.38 |      +9.92 |     -11.56 |    +3.50 |     +3.74 |
| MIND  | 3-Methylindole (Skatol | mad_alessandri | 10 |     5 |          +14.93 |    +16.51 ± 0.62 |          +1.57 |      +1.11 |     -15.40 |    +2.60 |     +2.87 |
| MNAP  | 1-Methylnaphthalene    | mad_alessandri | 11 |     5 |          +22.23 |    +22.49 ± 0.81 |          +0.26 |      +9.26 |     -13.23 |    +3.87 |     +3.92 |
| MXYLE | m-Xylene               | mad_alessandri |  8 |     3 |          +18.38 |    +21.69 ± 1.81 |          +3.31 |     +11.12 |     -10.57 |    +3.20 |     +3.78 |
| NAPH  | Naphthalene            | mad_alessandri | 10 |     5 |          +18.95 |    +22.13 ± 0.65 |          +3.18 |      +8.18 |     -13.95 |    +3.30 |     +3.85 |
| NIBZ  | Nitrobenzene           | mad_alessandri |  9 |     4 |          +10.63 |    +10.49 ± 0.70 |          -0.14 |      -3.90 |     -14.39 |    +1.85 |     +1.83 |
| OMA   | 2-Methylanisole        | mad_alessandri |  9 |     4 |          +15.74 |     +9.99 ± 0.71 |          -5.75 |      -2.98 |     -12.97 |    +2.74 |     +1.74 |
| OXYLE | o-Xylene               | mad_alessandri |  8 |     4 |          +17.92 |    +22.38 ± 1.05 |          +4.46 |     +14.80 |      -7.57 |    +3.12 |     +3.90 |
| PBEN  | Propylbenzene          | mad_alessandri |  9 |     4 |          +21.28 |    +20.98 ± 0.71 |          -0.30 |      +9.75 |     -11.23 |    +3.71 |     +3.65 |
| PBZOA | Propyl benzoate        | mad_alessandri | 12 |     6 |          +17.29 |     +9.88 ± 0.78 |          -7.41 |      -7.90 |     -17.78 |    +3.01 |     +1.72 |
| PCRE  | p-Cresol               | mad_alessandri |  8 |     4 |          +11.14 |     +7.99 ± 0.65 |          -3.15 |      -0.21 |      -8.20 |    +1.94 |     +1.39 |
| PCYM  | p-Cymene               | mad_alessandri | 10 |     4 |          +23.55 |    +25.71 ± 0.92 |          +2.17 |      +9.71 |     -16.01 |    +4.10 |     +4.48 |
| PHEN  | Phenol                 | mad_alessandri |  7 |     3 |           +8.39 |     +5.46 ± 0.61 |          -2.93 |      -5.76 |     -11.21 |    +1.46 |     +0.95 |
| PIPER | Piperidine             | mad_alessandri |  6 |     3 |           +4.82 |    +10.73 ± 0.62 |          +5.90 |      +1.57 |      -9.16 |    +0.84 |     +1.87 |
| PXYLE | p-Xylene               | mad_alessandri |  8 |     4 |          +18.09 |    +19.46 ± 0.73 |          +1.36 |     +13.81 |      -5.65 |    +3.15 |     +3.39 |
| PYAZ  | Pyridazine             | mad_alessandri |  6 |     3 |           -4.14 |     +2.39 ± 0.47 |          +6.53 |      -7.17 |      -9.56 |    -0.72 |     +0.42 |
| PYLI  | Pyrrolidine            | mad_alessandri |  5 |     2 |           +2.64 |     +2.64 ± 0.48 |          +0.00 |      -9.15 |     -11.79 |    +0.46 |     +0.46 |
| PYMI  | Pyrimidine             | mad_alessandri |  6 |     3 |           -2.30 |     -2.98 ± 0.55 |          -0.68 |     -14.36 |     -11.38 |    -0.40 |     -0.52 |
| PYRI  | Pyridine               | mad_alessandri |  6 |     3 |           +3.73 |     +4.36 ± 0.53 |          +0.62 |      -4.11 |      -8.47 |    +0.65 |     +0.76 |
| PYRR  | Pyrrole                | mad_alessandri |  5 |     2 |           +4.31 |     +3.48 ± 0.53 |          -0.83 |      -7.09 |     -10.56 |    +0.75 |     +0.61 |
| QUIN  | Quinoline              | mad_alessandri | 10 |     5 |          +11.66 |    +11.94 ± 0.66 |          +0.28 |      -3.44 |     -15.38 |    +2.03 |     +2.08 |
| STYR  | Styrene                | mad_alessandri |  8 |     4 |          +16.94 |    +18.67 ± 1.82 |          +1.72 |     +10.07 |      -8.60 |    +2.95 |     +3.25 |
| TCLBZ | 1,2,4-Trichlorobenzene | mad_alessandri |  9 |     4 |          +22.95 |    +19.71 ± 0.80 |          -3.24 |      +3.58 |     -16.13 |    +4.00 |     +3.43 |
| TECE  | Tetracene              | mad_alessandri | 18 |     9 |          +33.48 |    +34.04 ± 1.23 |          +0.55 |      +7.79 |     -26.25 |    +5.83 |     +5.93 |
| THAZ  | Thiazole               | mad_alessandri |  5 |     2 |           +2.53 |     +2.43 ± 0.47 |          -0.09 |     -10.51 |     -12.95 |    +0.44 |     +0.42 |
| THF   | Tetrahydrofuran        | mad_alessandri |  5 |     2 |           +2.67 |     -0.16 ± 0.55 |          -2.83 |     -10.26 |     -10.10 |    +0.47 |     -0.03 |
| THIO  | Thiophene              | mad_alessandri |  5 |     2 |          +10.63 |    +13.01 ± 1.34 |          +2.38 |      +5.39 |      -7.62 |    +1.85 |     +2.26 |
| THP   | Tetrahydropyran        | mad_alessandri |  6 |     3 |           +5.46 |     +6.25 ± 0.52 |          +0.79 |      -2.81 |      -9.06 |    +0.95 |     +1.09 |
| THPH  | Thiophenol             | mad_alessandri |  7 |     3 |          +14.47 |    +14.04 ± 0.69 |          -0.44 |      +4.49 |      -9.55 |    +2.52 |     +2.44 |
| THPY  | Thieno[2,3-c]pyridine  | mad_alessandri |  9 |     4 |           +9.99 |     +9.65 ± 0.97 |          -0.34 |      -6.14 |     -15.79 |    +1.74 |     +1.68 |
| THT   | Tetrahydrothiophene    | mad_alessandri |  5 |     2 |           +9.25 |    +12.72 ± 0.47 |          +3.47 |      +3.26 |      -9.46 |    +1.61 |     +2.21 |
| TOLU  | Toluene                | mad_alessandri |  7 |     3 |          +15.68 |    +17.30 ± 0.65 |          +1.62 |      +8.53 |      -8.77 |    +2.73 |     +3.01 |
| XBZ   | Anisole                | mad_alessandri |  8 |     4 |          +12.12 |     +6.50 ± 0.63 |          -5.62 |      -3.46 |      -9.96 |    +2.11 |     +1.13 |
| XNAPH | 1-Methoxynaphthalene   | mad_alessandri | 12 |     6 |          +19.81 |    +12.49 ± 0.78 |          -7.32 |      -4.26 |     -16.75 |    +3.45 |     +2.18 |

## Plots

- `plots/metrics_overview.png` — SASA (A), Octanol–Water ΔG (B), and Bonded Wasserstein (C) via `plot_metrics.py`
- `plots/fe_octanol_parity.png` — Predicted vs. Experimental Octanol–Water ΔG (kJ/mol)
- `plots/error_by_size.png` — Signed ΔG error vs. heavy atoms and CG beads
