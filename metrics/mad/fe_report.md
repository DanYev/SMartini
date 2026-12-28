# Martini 3 Octanol–Water Transfer Free Energy Report

Completed compounds: **83** | Consensus estimate: mean of TI, BAR & MBAR | Experimental ΔG_O→W range: `-4.14` to `33.48` kJ/mol

## Overall Accuracy (Octanol–Water ΔG_O→W in kJ/mol)

| Group |  n | RMSE (kJ/mol) | MAE (kJ/mol) | Bias (kJ/mol) |    R² |     r |     ρ | ≤2 kJ/mol | ≤4 kJ/mol |
| ----- | --: | ------------: | -----------: | ------------: | ----: | ----: | ----: | --------: | --------: |
| All   | 83 |          2.58 |         1.95 |         -0.31 | 0.892 | 0.944 | 0.941 |     65.1% |     90.4% |

## Error Breakdown by Molecular Size (kJ/mol)

| Size Bin |  n | Avg HA | Avg Beads | RMSE (kJ/mol) | MAE (kJ/mol) | Bias (kJ/mol) |
| -------- | --: | -----: | --------: | ------------: | -----------: | ------------: |
| XS_5-8   | 48 |    6.5 |       3.0 |          1.93 |         1.54 |         +0.34 |
| S_9-13   | 31 |    9.8 |       4.4 |          3.15 |         2.33 |         -1.37 |
| M_14-19  |  4 |   15.0 |       7.0 |          4.13 |         3.83 |         +0.03 |

## Per-Molecule Results (kJ/mol)

| ID    | Name                   | Subset         | HA | Beads | Exp ΔG (kJ/mol) | Calc ΔG (kJ/mol) | Err (Calc-Exp) | dG_solv(W) | dG_solv(O) | Exp logP | Calc logP |
| ----- | ---------------------- | -------------- | --: | ----: | --------------: | ---------------: | -------------: | ---------: | ---------: | -------: | --------: |
| 1MIMI | 1-Methylimidazole      | mad_alessandri |  6 |     3 |           -0.34 |     +1.42 ± 0.50 |          +1.76 |      -7.77 |      -9.18 |    -0.06 |     +0.25 |
| 2MPYR | 2-Methylpyridine       | mad_alessandri |  7 |     3 |           +6.38 |     +6.70 ± 0.93 |          +0.33 |      -4.70 |     -11.40 |    +1.11 |     +1.17 |
| 2NIMX | 2-Nitro-m-xylene       | mad_alessandri | 11 |     4 |          +16.94 |     +8.02 ± 1.09 |          -8.92 |     -13.72 |     -21.74 |    +2.95 |     +1.40 |
| 2NITL | 2-Nitrotoluene         | mad_alessandri | 10 |     4 |          +13.21 |     +8.78 ± 0.83 |          -4.43 |      -9.05 |     -17.84 |    +2.30 |     +1.53 |
| 2T    | 2,2'-Bithiophene       | mad_alessandri | 10 |     5 |          +21.54 |    +19.53 ± 0.80 |          -2.01 |      +5.90 |     -13.63 |    +3.75 |     +3.40 |
| 4MIMI | 4-Methylimidazole      | mad_alessandri |  6 |     3 |           +1.32 |     +3.96 ± 0.54 |          +2.63 |      -5.32 |      -9.27 |    +0.23 |     +0.69 |
| 4NIAN | 4-Nitroanisole         | mad_alessandri | 11 |     5 |          +11.66 |     +4.11 ± 0.80 |          -7.55 |     -16.08 |     -20.20 |    +2.03 |     +0.72 |
| ACPH  | Acetophenone           | mad_alessandri |  9 |     4 |           +9.07 |     +9.43 ± 0.63 |          +0.36 |      -5.99 |     -15.42 |    +1.58 |     +1.64 |
| ANIL  | Aniline                | mad_alessandri |  7 |     3 |           +5.17 |     +7.34 ± 0.64 |          +2.17 |      -1.49 |      -8.84 |    +0.90 |     +1.28 |
| ANTH  | Anthracene             | mad_alessandri | 14 |     7 |          +25.56 |    +21.25 ± 1.03 |          -4.31 |      +0.04 |     -21.21 |    +4.45 |     +3.70 |
| BEAL  | Benzaldehyde           | mad_alessandri |  8 |     4 |           +8.47 |    +11.37 ± 0.80 |          +2.90 |      -0.33 |     -11.70 |    +1.48 |     +1.98 |
| BENZ  | Benzene                | mad_alessandri |  6 |     3 |          +12.23 |    +12.95 ± 0.52 |          +0.72 |      +7.21 |      -5.73 |    +2.13 |     +2.25 |
| BRA   | 4-Bromoanisole         | mad_alessandri |  9 |     4 |          +17.52 |    +14.39 ± 0.76 |          -3.13 |      -0.50 |     -14.88 |    +3.05 |     +2.51 |
| BRBZ  | Bromobenzene           | mad_alessandri |  7 |     3 |          +17.17 |    +16.41 ± 1.03 |          -0.76 |      +5.89 |     -10.52 |    +2.99 |     +2.86 |
| BZDOL | 1,3-Benzenediol (Resor | mad_alessandri |  8 |     3 |           +4.59 |     +3.73 ± 0.83 |          -0.87 |     -13.63 |     -17.35 |    +0.80 |     +0.65 |
| BZIM  | Benzimidazole          | mad_alessandri |  9 |     4 |           +7.58 |     +7.52 ± 0.63 |          -0.06 |      -9.58 |     -17.10 |    +1.32 |     +1.31 |
| BZNI  | Benzonitrile           | mad_alessandri |  8 |     4 |           +8.96 |    +12.67 ± 0.70 |          +3.71 |      +3.04 |      -9.64 |    +1.56 |     +2.21 |
| BZQU  | 1,4-Benzoquinone       | mad_alessandri |  8 |     4 |           +1.15 |     -1.07 ± 1.04 |          -2.22 |     -15.82 |     -14.75 |    +0.20 |     -0.19 |
| BZTA  | Benzothiazole          | mad_alessandri |  9 |     4 |          +11.54 |    +10.78 ± 0.87 |          -0.76 |      -5.42 |     -16.20 |    +2.01 |     +1.88 |
| BZTF  | Benzotrifluoride       | mad_alessandri | 10 |     4 |          +17.29 |    +20.10 ± 1.02 |          +2.81 |      +1.50 |     -18.60 |    +3.01 |     +3.50 |
| BZTH  | Benzothiophene         | mad_alessandri |  9 |     4 |          +17.92 |    +16.27 ± 0.76 |          -1.65 |      +1.68 |     -14.59 |    +3.12 |     +2.83 |
| CAFF  | Caffeine               | mad_alessandri | 14 |     7 |           -0.40 |     +5.57 ± 1.18 |          +5.98 |     -21.65 |     -27.22 |    -0.07 |     +0.97 |
| CHEX  | Cyclohexane            | mad_alessandri |  6 |     3 |          +19.76 |    +20.21 ± 1.49 |          +0.45 |     +12.92 |      -7.28 |    +3.44 |     +3.52 |
| CHEXE | Cyclohexene            | mad_alessandri |  6 |     3 |          +16.43 |    +21.83 ± 0.70 |          +5.41 |     +12.67 |      -9.17 |    +2.86 |     +3.80 |
| CLBZ  | Chlorobenzene          | mad_alessandri |  7 |     3 |          +16.45 |    +17.56 ± 0.82 |          +1.11 |      +6.58 |     -10.98 |    +2.87 |     +3.06 |
| CLPR  | Chlorpropham           | mad_alessandri | 14 |     5 |          +20.16 |    +16.86 ± 1.00 |          -3.30 |     -15.90 |     -32.75 |    +3.51 |     +2.94 |
| CLTL  | 2-Chlorotoluene        | mad_alessandri |  8 |     4 |          +19.64 |    +18.05 ± 0.65 |          -1.59 |      +7.65 |     -10.41 |    +3.42 |     +3.14 |
| CNAP  | 1-Chloronaphthalene    | mad_alessandri | 11 |     5 |          +23.26 |    +24.55 ± 0.87 |          +1.29 |      +7.33 |     -17.21 |    +4.05 |     +4.27 |
| CPR   | Cyclopropane           | mad_alessandri |  3 |     1 |           +9.88 |     +8.90 ± 0.38 |          -0.98 |      +5.63 |      -3.27 |    +1.72 |     +1.55 |
| CUME  | Cumene                 | mad_alessandri |  9 |     4 |          +21.02 |    +19.94 ± 0.69 |          -1.08 |      +5.33 |     -14.61 |    +3.66 |     +3.47 |
| CYPE  | Cyclopentane           | mad_alessandri |  5 |     2 |          +17.23 |    +14.31 ± 0.59 |          -2.92 |      +5.37 |      -8.94 |    +3.00 |     +2.49 |
| CYPO  | Cyclopentanone         | mad_alessandri |  6 |     3 |           +2.18 |     +3.76 ± 0.68 |          +1.57 |      -5.69 |      -9.44 |    +0.38 |     +0.65 |
| CYPOL | Cyclopentanol          | mad_alessandri |  6 |     3 |           +4.08 |     +2.01 ± 0.58 |          -2.07 |      -6.85 |      -8.86 |    +0.71 |     +0.35 |
| DBRBZ | 1,2-Dibromobenzene     | mad_alessandri |  8 |     4 |          +20.91 |    +17.60 ± 0.63 |          -3.31 |      +6.97 |     -10.63 |    +3.64 |     +3.06 |
| DCLBZ | 1,2-Dichlorobenzene    | mad_alessandri |  8 |     4 |          +19.70 |    +17.80 ± 0.60 |          -1.90 |      +6.49 |     -11.32 |    +3.43 |     +3.10 |
| DIOX  | 1,4-Dioxane            | mad_alessandri |  6 |     3 |           -1.55 |     +1.88 ± 0.52 |          +3.43 |      -9.43 |     -11.31 |    -0.27 |     +0.33 |
| DMAN  | N,N-Dimethylaniline    | mad_alessandri |  9 |     4 |          +13.27 |    +14.60 ± 1.20 |          +1.33 |      +1.57 |     -13.02 |    +2.31 |     +2.54 |
| DMBZQ | 2,5-Dimethyl-1,4-benzo | mad_alessandri | 10 |     4 |           +7.35 |     +8.49 ± 1.20 |          +1.14 |     -12.25 |     -20.74 |    +1.28 |     +1.48 |
| DXLA  | 1,3-Dioxolane          | mad_alessandri |  5 |     2 |           -2.13 |     -1.17 ± 0.52 |          +0.96 |     -13.53 |     -12.37 |    -0.37 |     -0.20 |
| EBEN  | Ethylbenzene           | mad_alessandri |  8 |     4 |          +18.09 |    +16.66 ± 0.65 |          -1.43 |      +6.45 |     -10.21 |    +3.15 |     +2.90 |
| ENAPH | 1-Ethylnaphthalene     | mad_alessandri | 12 |     6 |          +25.24 |    +21.95 ± 0.81 |          -3.29 |      +4.60 |     -17.35 |    +4.39 |     +3.82 |
| FURA  | Furan                  | mad_alessandri |  5 |     2 |           +7.70 |     +6.05 ± 0.50 |          -1.65 |      -2.45 |      -8.50 |    +1.34 |     +1.05 |
| IMID  | Imidazole              | mad_alessandri |  5 |     2 |           -0.46 |     -0.92 ± 0.47 |          -0.46 |     -12.27 |     -11.35 |    -0.08 |     -0.16 |
| INDA  | Indazole               | mad_alessandri |  9 |     4 |          +10.17 |     +7.65 ± 0.64 |          -2.52 |     -11.04 |     -18.69 |    +1.77 |     +1.33 |
| INDO  | Indole                 | mad_alessandri |  9 |     4 |          +12.29 |    +10.62 ± 0.67 |          -1.67 |      -6.23 |     -16.85 |    +2.14 |     +1.85 |
| IOBZ  | Iodobenzene            | mad_alessandri |  7 |     3 |          +18.67 |    +18.82 ± 1.61 |          +0.15 |      +9.67 |      -9.15 |    +3.25 |     +3.28 |
| IOPHE | 2-Iodophenol           | mad_alessandri |  8 |     4 |          +15.22 |    +14.35 ± 0.64 |          -0.87 |      +3.34 |     -11.01 |    +2.65 |     +2.50 |
| MBZOA | Methyl benzoate        | mad_alessandri | 10 |     5 |          +12.18 |    +13.37 ± 0.87 |          +1.19 |      -2.05 |     -15.42 |    +2.12 |     +2.33 |
| MCYPE | Methylcyclopentane     | mad_alessandri |  6 |     3 |          +19.36 |    +18.56 ± 0.89 |          -0.80 |     +11.18 |      -7.38 |    +3.37 |     +3.23 |
| MESI  | Mesitylene             | mad_alessandri |  9 |     3 |          +20.10 |    +17.86 ± 1.30 |          -2.24 |      +5.22 |     -12.64 |    +3.50 |     +3.11 |
| MIND  | 3-Methylindole (Skatol | mad_alessandri | 10 |     5 |          +14.93 |    +13.30 ± 0.72 |          -1.63 |      -1.36 |     -14.66 |    +2.60 |     +2.32 |
| MNAP  | 1-Methylnaphthalene    | mad_alessandri | 11 |     5 |          +22.23 |    +24.66 ± 0.90 |          +2.43 |     +11.19 |     -13.47 |    +3.87 |     +4.29 |
| MXYLE | m-Xylene               | mad_alessandri |  8 |     3 |          +18.38 |    +17.76 ± 0.91 |          -0.62 |      +4.17 |     -13.59 |    +3.20 |     +3.09 |
| NAPH  | Naphthalene            | mad_alessandri | 10 |     5 |          +18.95 |    +18.19 ± 0.61 |          -0.76 |      +3.31 |     -14.88 |    +3.30 |     +3.17 |
| NIBZ  | Nitrobenzene           | mad_alessandri |  9 |     4 |          +10.63 |     +4.04 ± 0.93 |          -6.58 |     -11.59 |     -15.63 |    +1.85 |     +0.70 |
| OMA   | 2-Methylanisole        | mad_alessandri |  9 |     4 |          +15.74 |    +14.91 ± 0.65 |          -0.83 |      +2.68 |     -12.23 |    +2.74 |     +2.60 |
| OXYLE | o-Xylene               | mad_alessandri |  8 |     4 |          +17.92 |    +18.37 ± 0.69 |          +0.45 |      +9.61 |      -8.75 |    +3.12 |     +3.20 |
| PBEN  | Propylbenzene          | mad_alessandri |  9 |     4 |          +21.28 |    +21.23 ± 0.61 |          -0.05 |      +9.12 |     -12.11 |    +3.71 |     +3.70 |
| PBZOA | Propyl benzoate        | mad_alessandri | 12 |     6 |          +17.29 |    +12.40 ± 0.71 |          -4.89 |      -6.14 |     -18.53 |    +3.01 |     +2.16 |
| PCRE  | p-Cresol               | mad_alessandri |  8 |     4 |          +11.14 |    +13.61 ± 0.86 |          +2.47 |      +5.17 |      -8.44 |    +1.94 |     +2.37 |
| PCYM  | p-Cymene               | mad_alessandri | 10 |     4 |          +23.55 |    +22.10 ± 0.77 |          -1.45 |      +7.08 |     -15.02 |    +4.10 |     +3.85 |
| PHEN  | Phenol                 | mad_alessandri |  7 |     3 |           +8.39 |     +8.68 ± 0.81 |          +0.29 |      -1.81 |     -10.49 |    +1.46 |     +1.51 |
| PIPER | Piperidine             | mad_alessandri |  6 |     3 |           +4.82 |     +3.59 ± 0.48 |          -1.23 |      -3.97 |      -7.56 |    +0.84 |     +0.63 |
| PXYLE | p-Xylene               | mad_alessandri |  8 |     4 |          +18.09 |    +20.01 ± 0.62 |          +1.92 |     +13.84 |      -6.17 |    +3.15 |     +3.48 |
| PYAZ  | Pyridazine             | mad_alessandri |  6 |     3 |           -4.14 |     -0.21 ± 0.52 |          +3.93 |      -9.50 |      -9.29 |    -0.72 |     -0.04 |
| PYLI  | Pyrrolidine            | mad_alessandri |  5 |     2 |           +2.64 |     +2.72 ± 1.37 |          +0.08 |      -7.85 |     -10.57 |    +0.46 |     +0.47 |
| PYMI  | Pyrimidine             | mad_alessandri |  6 |     3 |           -2.30 |     -0.31 ± 0.58 |          +1.99 |      -9.84 |      -9.54 |    -0.40 |     -0.05 |
| PYRI  | Pyridine               | mad_alessandri |  6 |     3 |           +3.73 |     +5.26 ± 0.49 |          +1.53 |      -3.46 |      -8.73 |    +0.65 |     +0.92 |
| PYRR  | Pyrrole                | mad_alessandri |  5 |     2 |           +4.31 |     +4.48 ± 0.49 |          +0.17 |      -4.98 |      -9.46 |    +0.75 |     +0.78 |
| QUIN  | Quinoline              | mad_alessandri | 10 |     5 |          +11.66 |    +15.15 ± 0.70 |          +3.49 |      -0.97 |     -16.12 |    +2.03 |     +2.64 |
| STYR  | Styrene                | mad_alessandri |  8 |     4 |          +16.94 |    +17.13 ± 0.59 |          +0.19 |      +7.60 |      -9.53 |    +2.95 |     +2.98 |
| TCLBZ | 1,2,4-Trichlorobenzene | mad_alessandri |  9 |     4 |          +22.95 |    +21.62 ± 0.73 |          -1.33 |      +5.72 |     -15.89 |    +4.00 |     +3.76 |
| TECE  | Tetracene              | mad_alessandri | 18 |     9 |          +33.48 |    +35.23 ± 1.02 |          +1.74 |      +7.90 |     -27.32 |    +5.83 |     +6.13 |
| THAZ  | Thiazole               | mad_alessandri |  5 |     2 |           +2.53 |     +3.10 ± 0.67 |          +0.57 |     -10.09 |     -13.19 |    +0.44 |     +0.54 |
| THF   | Tetrahydrofuran        | mad_alessandri |  5 |     2 |           +2.67 |     +3.59 ± 0.71 |          +0.92 |      -8.01 |     -11.60 |    +0.47 |     +0.63 |
| THIO  | Thiophene              | mad_alessandri |  5 |     2 |          +10.63 |     +9.45 ± 0.68 |          -1.17 |      +2.07 |      -7.38 |    +1.85 |     +1.65 |
| THP   | Tetrahydropyran        | mad_alessandri |  6 |     3 |           +5.46 |     +8.43 ± 0.51 |          +2.98 |      -0.65 |      -9.08 |    +0.95 |     +1.47 |
| THPH  | Thiophenol             | mad_alessandri |  7 |     3 |          +14.47 |    +12.97 ± 0.60 |          -1.50 |      +2.13 |     -10.84 |    +2.52 |     +2.26 |
| THPY  | Thieno[2,3-c]pyridine  | mad_alessandri |  9 |     4 |           +9.99 |    +10.80 ± 0.81 |          +0.81 |      -5.06 |     -15.87 |    +1.74 |     +1.88 |
| THT   | Tetrahydrothiophene    | mad_alessandri |  5 |     2 |           +9.25 |     +7.36 ± 0.43 |          -1.89 |      -0.52 |      -7.87 |    +1.61 |     +1.28 |
| TOLU  | Toluene                | mad_alessandri |  7 |     3 |          +15.68 |    +15.19 ± 0.66 |          -0.49 |      +5.11 |     -10.07 |    +2.73 |     +2.64 |
| XBZ   | Anisole                | mad_alessandri |  8 |     4 |          +12.12 |    +12.57 ± 0.70 |          +0.45 |      +1.39 |     -11.18 |    +2.11 |     +2.19 |
| XNAPH | 1-Methoxynaphthalene   | mad_alessandri | 12 |     6 |          +19.81 |    +19.28 ± 0.90 |          -0.54 |      +2.23 |     -17.05 |    +3.45 |     +3.36 |

## Plots

- `metrics_overview.png` — SASA (A), Octanol–Water ΔG (B), and Bonded Wasserstein (C) via `plot_metrics.py`
- `plots/fe_octanol_parity.png` — Predicted vs. Experimental Octanol–Water ΔG (kJ/mol)
- `plots/error_by_size.png` — Signed ΔG error vs. heavy atoms and CG beads
