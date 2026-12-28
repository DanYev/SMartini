# Martini 3 Octanol–Water Transfer Free Energy Report

Completed compounds: **83** | Consensus estimate: mean of TI, BAR & MBAR | Experimental ΔG_O→W range: `-4.14` to `33.48` kJ/mol

## Overall Accuracy (Octanol–Water ΔG_O→W in kJ/mol)

| Group |  n | RMSE (kJ/mol) | MAE (kJ/mol) | Bias (kJ/mol) |    R² |     r |     ρ | ≤2 kJ/mol | ≤4 kJ/mol |
| ----- | --: | ------------: | -----------: | ------------: | ----: | ----: | ----: | --------: | --------: |
| All   | 83 |          2.82 |         2.25 |         +0.62 | 0.878 | 0.937 | 0.937 |     54.2% |     86.7% |

## Error Breakdown by Molecular Size (kJ/mol)

| Size Bin |  n | Avg HA | Avg Beads | RMSE (kJ/mol) | MAE (kJ/mol) | Bias (kJ/mol) |
| -------- | --: | -----: | --------: | ------------: | -----------: | ------------: |
| XS_5-8   | 48 |    6.5 |       3.0 |          3.13 |         2.55 |         +1.19 |
| S_9-13   | 31 |    9.8 |       4.4 |          2.30 |         1.76 |         -0.08 |
| M_14-19  |  4 |   15.0 |       7.0 |          2.64 |         2.48 |         -0.86 |

## Per-Molecule Results (kJ/mol)

| ID    | Name                   | Subset         | HA | Beads | Exp ΔG (kJ/mol) | Calc ΔG (kJ/mol) | Err (Calc-Exp) | dG_solv(W) | dG_solv(O) | Exp logP | Calc logP |
| ----- | ---------------------- | -------------- | --: | ----: | --------------: | ---------------: | -------------: | ---------: | ---------: | -------: | --------: |
| 1MIMI | 1-Methylimidazole      | mad_alessandri |  6 |     3 |           -0.34 |     +2.42 ± 0.46 |          +2.77 |      -6.08 |      -8.50 |    -0.06 |     +0.42 |
| 2MPYR | 2-Methylpyridine       | mad_alessandri |  7 |     3 |           +6.38 |    +10.12 ± 0.66 |          +3.74 |      -1.04 |     -11.16 |    +1.11 |     +1.76 |
| 2NIMX | 2-Nitro-m-xylene       | mad_alessandri | 11 |     4 |          +16.94 |    +17.52 ± 1.26 |          +0.58 |      -3.23 |     -20.75 |    +2.95 |     +3.05 |
| 2NITL | 2-Nitrotoluene         | mad_alessandri | 10 |     4 |          +13.21 |    +13.34 ± 0.85 |          +0.13 |      -3.54 |     -16.88 |    +2.30 |     +2.32 |
| 2T    | 2,2'-Bithiophene       | mad_alessandri | 10 |     5 |          +21.54 |    +19.53 ± 0.80 |          -2.01 |      +5.90 |     -13.63 |    +3.75 |     +3.40 |
| 4MIMI | 4-Methylimidazole      | mad_alessandri |  6 |     3 |           +1.32 |     -1.57 ± 0.52 |          -2.89 |     -10.25 |      -8.67 |    +0.23 |     -0.27 |
| 4NIAN | 4-Nitroanisole         | mad_alessandri | 11 |     5 |          +11.66 |     +8.62 ± 0.84 |          -3.04 |      -9.59 |     -18.21 |    +2.03 |     +1.50 |
| ACPH  | Acetophenone           | mad_alessandri |  9 |     4 |           +9.07 |    +12.31 ± 0.79 |          +3.23 |      -2.28 |     -14.59 |    +1.58 |     +2.14 |
| ANIL  | Aniline                | mad_alessandri |  7 |     3 |           +5.17 |     +7.34 ± 0.64 |          +2.17 |      -1.49 |      -8.84 |    +0.90 |     +1.28 |
| ANTH  | Anthracene             | mad_alessandri | 14 |     7 |          +25.56 |    +27.06 ± 0.81 |          +1.50 |      +6.53 |     -20.53 |    +4.45 |     +4.71 |
| BEAL  | Benzaldehyde           | mad_alessandri |  8 |     4 |           +8.47 |    +11.91 ± 0.92 |          +3.43 |      +0.68 |     -11.23 |    +1.48 |     +2.07 |
| BENZ  | Benzene                | mad_alessandri |  6 |     3 |          +12.23 |    +12.95 ± 0.52 |          +0.72 |      +7.21 |      -5.73 |    +2.13 |     +2.25 |
| BRA   | 4-Bromoanisole         | mad_alessandri |  9 |     4 |          +17.52 |    +13.35 ± 0.64 |          -4.16 |      -0.76 |     -14.12 |    +3.05 |     +2.33 |
| BRBZ  | Bromobenzene           | mad_alessandri |  7 |     3 |          +17.17 |    +16.41 ± 1.03 |          -0.76 |      +5.89 |     -10.52 |    +2.99 |     +2.86 |
| BZDOL | 1,3-Benzenediol (Resor | mad_alessandri |  8 |     3 |           +4.59 |     +1.50 ± 0.89 |          -3.09 |     -16.75 |     -18.25 |    +0.80 |     +0.26 |
| BZIM  | Benzimidazole          | mad_alessandri |  9 |     4 |           +7.58 |     +7.52 ± 0.63 |          -0.06 |      -9.58 |     -17.10 |    +1.32 |     +1.31 |
| BZNI  | Benzonitrile           | mad_alessandri |  8 |     4 |           +8.96 |    +12.67 ± 0.70 |          +3.71 |      +3.04 |      -9.64 |    +1.56 |     +2.21 |
| BZQU  | 1,4-Benzoquinone       | mad_alessandri |  8 |     4 |           +1.15 |     +3.40 ± 0.74 |          +2.25 |      -9.53 |     -12.92 |    +0.20 |     +0.59 |
| BZTA  | Benzothiazole          | mad_alessandri |  9 |     4 |          +11.54 |    +10.38 ± 0.71 |          -1.17 |      -6.51 |     -16.88 |    +2.01 |     +1.81 |
| BZTF  | Benzotrifluoride       | mad_alessandri | 10 |     4 |          +17.29 |    +20.10 ± 1.02 |          +2.81 |      +1.50 |     -18.60 |    +3.01 |     +3.50 |
| BZTH  | Benzothiophene         | mad_alessandri |  9 |     4 |          +17.92 |    +16.27 ± 0.76 |          -1.65 |      +1.68 |     -14.59 |    +3.12 |     +2.83 |
| CAFF  | Caffeine               | mad_alessandri | 14 |     7 |           -0.40 |     -3.28 ± 1.56 |          -2.88 |     -33.38 |     -30.09 |    -0.07 |     -0.57 |
| CHEX  | Cyclohexane            | mad_alessandri |  6 |     3 |          +19.76 |    +19.62 ± 0.61 |          -0.13 |     +10.08 |      -9.54 |    +3.44 |     +3.42 |
| CHEXE | Cyclohexene            | mad_alessandri |  6 |     3 |          +16.43 |    +21.83 ± 0.70 |          +5.41 |     +12.67 |      -9.17 |    +2.86 |     +3.80 |
| CLBZ  | Chlorobenzene          | mad_alessandri |  7 |     3 |          +16.45 |    +14.82 ± 0.59 |          -1.63 |      +4.62 |     -10.20 |    +2.87 |     +2.58 |
| CLPR  | Chlorpropham           | mad_alessandri | 14 |     5 |          +20.16 |    +16.38 ± 0.94 |          -3.78 |     -18.01 |     -34.39 |    +3.51 |     +2.85 |
| CLTL  | 2-Chlorotoluene        | mad_alessandri |  8 |     4 |          +19.64 |    +18.68 ± 0.65 |          -0.96 |      +9.02 |      -9.67 |    +3.42 |     +3.25 |
| CNAP  | 1-Chloronaphthalene    | mad_alessandri | 11 |     5 |          +23.26 |    +24.55 ± 0.87 |          +1.29 |      +7.33 |     -17.21 |    +4.05 |     +4.27 |
| CPR   | Cyclopropane           | mad_alessandri |  3 |     1 |           +9.88 |     +8.76 ± 0.45 |          -1.12 |      +5.09 |      -3.67 |    +1.72 |     +1.53 |
| CUME  | Cumene                 | mad_alessandri |  9 |     4 |          +21.02 |    +21.95 ± 0.72 |          +0.93 |      +8.32 |     -13.63 |    +3.66 |     +3.82 |
| CYPE  | Cyclopentane           | mad_alessandri |  5 |     2 |          +17.23 |    +15.29 ± 0.56 |          -1.94 |      +4.95 |     -10.34 |    +3.00 |     +2.66 |
| CYPO  | Cyclopentanone         | mad_alessandri |  6 |     3 |           +2.18 |    +10.12 ± 0.52 |          +7.94 |      +0.72 |      -9.40 |    +0.38 |     +1.76 |
| CYPOL | Cyclopentanol          | mad_alessandri |  6 |     3 |           +4.08 |     +9.22 ± 0.47 |          +5.14 |      -1.00 |     -10.22 |    +0.71 |     +1.61 |
| DBRBZ | 1,2-Dibromobenzene     | mad_alessandri |  8 |     4 |          +20.91 |    +19.40 ± 1.17 |          -1.51 |      +8.40 |     -11.00 |    +3.64 |     +3.38 |
| DCLBZ | 1,2-Dichlorobenzene    | mad_alessandri |  8 |     4 |          +19.70 |    +18.15 ± 0.65 |          -1.55 |      +5.61 |     -12.53 |    +3.43 |     +3.16 |
| DIOX  | 1,4-Dioxane            | mad_alessandri |  6 |     3 |           -1.55 |     +2.08 ± 0.49 |          +3.63 |      -8.80 |     -10.88 |    -0.27 |     +0.36 |
| DMAN  | N,N-Dimethylaniline    | mad_alessandri |  9 |     4 |          +13.27 |    +18.09 ± 0.74 |          +4.82 |      +4.52 |     -13.57 |    +2.31 |     +3.15 |
| DMBZQ | 2,5-Dimethyl-1,4-benzo | mad_alessandri | 10 |     4 |           +7.35 |    +11.35 ± 0.96 |          +4.00 |      -7.34 |     -18.69 |    +1.28 |     +1.98 |
| DXLA  | 1,3-Dioxolane          | mad_alessandri |  5 |     2 |           -2.13 |     -5.34 ± 0.51 |          -3.22 |     -20.27 |     -14.92 |    -0.37 |     -0.93 |
| EBEN  | Ethylbenzene           | mad_alessandri |  8 |     4 |          +18.09 |    +18.77 ± 0.62 |          +0.68 |      +9.08 |      -9.69 |    +3.15 |     +3.27 |
| ENAPH | 1-Ethylnaphthalene     | mad_alessandri | 12 |     6 |          +25.24 |    +24.74 ± 0.75 |          -0.50 |      +9.19 |     -15.55 |    +4.39 |     +4.31 |
| FURA  | Furan                  | mad_alessandri |  5 |     2 |           +7.70 |     +8.39 ± 0.55 |          +0.69 |      -0.05 |      -8.43 |    +1.34 |     +1.46 |
| IMID  | Imidazole              | mad_alessandri |  5 |     2 |           -0.46 |     -5.37 ± 0.57 |          -4.91 |     -18.47 |     -13.10 |    -0.08 |     -0.93 |
| INDA  | Indazole               | mad_alessandri |  9 |     4 |          +10.17 |     +8.39 ± 0.69 |          -1.77 |      -9.42 |     -17.81 |    +1.77 |     +1.46 |
| INDO  | Indole                 | mad_alessandri |  9 |     4 |          +12.29 |    +10.82 ± 0.72 |          -1.48 |      -5.90 |     -16.72 |    +2.14 |     +1.88 |
| IOBZ  | Iodobenzene            | mad_alessandri |  7 |     3 |          +18.67 |    +17.55 ± 0.64 |          -1.12 |      +7.98 |      -9.57 |    +3.25 |     +3.06 |
| IOPHE | 2-Iodophenol           | mad_alessandri |  8 |     4 |          +15.22 |    +13.11 ± 0.67 |          -2.11 |      +3.17 |      -9.94 |    +2.65 |     +2.28 |
| MBZOA | Methyl benzoate        | mad_alessandri | 10 |     5 |          +12.18 |     +6.72 ± 0.70 |          -5.45 |      -6.96 |     -13.69 |    +2.12 |     +1.17 |
| MCYPE | Methylcyclopentane     | mad_alessandri |  6 |     3 |          +19.36 |    +21.11 ± 0.76 |          +1.76 |     +11.62 |      -9.50 |    +3.37 |     +3.68 |
| MESI  | Mesitylene             | mad_alessandri |  9 |     3 |          +20.10 |    +21.20 ± 1.06 |          +1.10 |      +8.66 |     -12.54 |    +3.50 |     +3.69 |
| MIND  | 3-Methylindole (Skatol | mad_alessandri | 10 |     5 |          +14.93 |    +13.30 ± 0.72 |          -1.63 |      -1.36 |     -14.66 |    +2.60 |     +2.32 |
| MNAP  | 1-Methylnaphthalene    | mad_alessandri | 11 |     5 |          +22.23 |    +24.66 ± 0.90 |          +2.43 |     +11.19 |     -13.47 |    +3.87 |     +4.29 |
| MXYLE | m-Xylene               | mad_alessandri |  8 |     3 |          +18.38 |    +21.52 ± 0.84 |          +3.14 |      +9.52 |     -12.00 |    +3.20 |     +3.75 |
| NAPH  | Naphthalene            | mad_alessandri | 10 |     5 |          +18.95 |    +19.72 ± 0.72 |          +0.77 |      +7.53 |     -12.19 |    +3.30 |     +3.43 |
| NIBZ  | Nitrobenzene           | mad_alessandri |  9 |     4 |          +10.63 |    +10.50 ± 0.84 |          -0.13 |      -4.22 |     -14.71 |    +1.85 |     +1.83 |
| OMA   | 2-Methylanisole        | mad_alessandri |  9 |     4 |          +15.74 |    +14.91 ± 0.65 |          -0.83 |      +2.68 |     -12.23 |    +2.74 |     +2.60 |
| OXYLE | o-Xylene               | mad_alessandri |  8 |     4 |          +17.92 |    +21.20 ± 0.59 |          +3.28 |     +12.93 |      -8.27 |    +3.12 |     +3.69 |
| PBEN  | Propylbenzene          | mad_alessandri |  9 |     4 |          +21.28 |    +21.23 ± 0.61 |          -0.05 |      +9.12 |     -12.11 |    +3.71 |     +3.70 |
| PBZOA | Propyl benzoate        | mad_alessandri | 12 |     6 |          +17.29 |    +14.26 ± 0.85 |          -3.03 |      -3.64 |     -17.91 |    +3.01 |     +2.48 |
| PCRE  | p-Cresol               | mad_alessandri |  8 |     4 |          +11.14 |    +11.79 ± 0.64 |          +0.65 |      +3.30 |      -8.49 |    +1.94 |     +2.05 |
| PCYM  | p-Cymene               | mad_alessandri | 10 |     4 |          +23.55 |    +23.97 ± 0.93 |          +0.42 |      +9.81 |     -14.15 |    +4.10 |     +4.17 |
| PHEN  | Phenol                 | mad_alessandri |  7 |     3 |           +8.39 |    +10.20 ± 1.01 |          +1.81 |      -0.22 |     -10.42 |    +1.46 |     +1.78 |
| PIPER | Piperidine             | mad_alessandri |  6 |     3 |           +4.82 |    +11.30 ± 0.77 |          +6.48 |      +2.25 |      -9.05 |    +0.84 |     +1.97 |
| PXYLE | p-Xylene               | mad_alessandri |  8 |     4 |          +18.09 |    +20.01 ± 0.62 |          +1.92 |     +13.84 |      -6.17 |    +3.15 |     +3.48 |
| PYAZ  | Pyridazine             | mad_alessandri |  6 |     3 |           -4.14 |     +3.35 ± 0.58 |          +7.48 |      -5.95 |      -9.30 |    -0.72 |     +0.58 |
| PYLI  | Pyrrolidine            | mad_alessandri |  5 |     2 |           +2.64 |     +6.74 ± 1.00 |          +4.10 |      -5.27 |     -12.00 |    +0.46 |     +1.17 |
| PYMI  | Pyrimidine             | mad_alessandri |  6 |     3 |           -2.30 |     +1.64 ± 1.92 |          +3.94 |     -10.01 |     -11.65 |    -0.40 |     +0.29 |
| PYRI  | Pyridine               | mad_alessandri |  6 |     3 |           +3.73 |     +5.57 ± 0.47 |          +1.84 |      -3.13 |      -8.71 |    +0.65 |     +0.97 |
| PYRR  | Pyrrole                | mad_alessandri |  5 |     2 |           +4.31 |     +3.18 ± 0.64 |          -1.13 |      -7.13 |     -10.31 |    +0.75 |     +0.55 |
| QUIN  | Quinoline              | mad_alessandri | 10 |     5 |          +11.66 |    +15.15 ± 0.70 |          +3.49 |      -0.97 |     -16.12 |    +2.03 |     +2.64 |
| STYR  | Styrene                | mad_alessandri |  8 |     4 |          +16.94 |    +19.27 ± 0.56 |          +2.33 |     +10.76 |      -8.51 |    +2.95 |     +3.36 |
| TCLBZ | 1,2,4-Trichlorobenzene | mad_alessandri |  9 |     4 |          +22.95 |    +22.62 ± 0.86 |          -0.32 |      +5.84 |     -16.79 |    +4.00 |     +3.94 |
| TECE  | Tetracene              | mad_alessandri | 18 |     9 |          +33.48 |    +35.23 ± 1.02 |          +1.74 |      +7.90 |     -27.32 |    +5.83 |     +6.13 |
| THAZ  | Thiazole               | mad_alessandri |  5 |     2 |           +2.53 |     +0.33 ± 0.52 |          -2.20 |     -11.79 |     -12.12 |    +0.44 |     +0.06 |
| THF   | Tetrahydrofuran        | mad_alessandri |  5 |     2 |           +2.67 |     +4.28 ± 0.55 |          +1.61 |      -8.44 |     -12.72 |    +0.47 |     +0.74 |
| THIO  | Thiophene              | mad_alessandri |  5 |     2 |          +10.63 |     +8.87 ± 0.81 |          -1.76 |      +1.55 |      -7.32 |    +1.85 |     +1.54 |
| THP   | Tetrahydropyran        | mad_alessandri |  6 |     3 |           +5.46 |     +9.90 ± 0.52 |          +4.45 |      +0.42 |      -9.48 |    +0.95 |     +1.72 |
| THPH  | Thiophenol             | mad_alessandri |  7 |     3 |          +14.47 |    +14.75 ± 0.75 |          +0.28 |      +5.50 |      -9.25 |    +2.52 |     +2.57 |
| THPY  | Thieno[2,3-c]pyridine  | mad_alessandri |  9 |     4 |           +9.99 |     +9.27 ± 0.66 |          -0.72 |      -7.13 |     -16.40 |    +1.74 |     +1.61 |
| THT   | Tetrahydrothiophene    | mad_alessandri |  5 |     2 |           +9.25 |    +11.28 ± 0.44 |          +2.04 |      +2.31 |      -8.97 |    +1.61 |     +1.96 |
| TOLU  | Toluene                | mad_alessandri |  7 |     3 |          +15.68 |    +16.12 ± 0.68 |          +0.44 |      +7.69 |      -8.43 |    +2.73 |     +2.81 |
| XBZ   | Anisole                | mad_alessandri |  8 |     4 |          +12.12 |    +11.50 ± 0.61 |          -0.62 |      +2.33 |      -9.16 |    +2.11 |     +2.00 |
| XNAPH | 1-Methoxynaphthalene   | mad_alessandri | 12 |     6 |          +19.81 |    +19.28 ± 0.90 |          -0.54 |      +2.23 |     -17.05 |    +3.45 |     +3.36 |

## Plots

- `metrics_overview.png` — SASA (A), Octanol–Water ΔG (B), and Bonded Wasserstein (C) via `plot_metrics.py`
- `plots/fe_octanol_parity.png` — Predicted vs. Experimental Octanol–Water ΔG (kJ/mol)
- `plots/error_by_size.png` — Signed ΔG error vs. heavy atoms and CG beads
