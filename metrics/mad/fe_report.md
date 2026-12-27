# Martini 3 Octanol–Water Transfer Free Energy Report

Completed compounds: **81** | Consensus estimate: mean of TI, BAR & MBAR | Experimental ΔG_O→W range: `-4.14` to `33.48` kJ/mol

## Overall Accuracy (Octanol–Water ΔG_O→W in kJ/mol)

| Group |  n | RMSE (kJ/mol) | MAE (kJ/mol) | Bias (kJ/mol) |    R² |     r |     ρ | ≤2 kJ/mol | ≤4 kJ/mol |
| ----- | --: | ------------: | -----------: | ------------: | ----: | ----: | ----: | --------: | --------: |
| All   | 81 |          2.76 |         2.09 |         +0.62 | 0.887 | 0.942 | 0.946 |     55.6% |     86.4% |

## Error Breakdown by Molecular Size (kJ/mol)

| Size Bin |  n | Avg HA | Avg Beads | RMSE (kJ/mol) | MAE (kJ/mol) | Bias (kJ/mol) |
| -------- | --: | -----: | --------: | ------------: | -----------: | ------------: |
| XS_5-8   | 48 |    6.5 |       3.0 |          3.06 |         2.33 |         +1.00 |
| S_9-13   | 29 |    9.8 |       4.3 |          2.29 |         1.77 |         +0.27 |
| M_14-19  |  4 |   15.0 |       7.0 |          1.95 |         1.49 |         -1.30 |

## Per-Molecule Results (kJ/mol)

| ID    | Name                   | Subset         | HA | Beads | Exp ΔG (kJ/mol) | Calc ΔG (kJ/mol) | Err (Calc-Exp) | dG_solv(W) | dG_solv(O) | Exp logP | Calc logP |
| ----- | ---------------------- | -------------- | --: | ----: | --------------: | ---------------: | -------------: | ---------: | ---------: | -------: | --------: |
| 1MIMI | 1-Methylimidazole      | mad_alessandri |  6 |     3 |           -0.34 |     +4.21 ± 0.60 |          +4.55 |      -5.14 |      -9.34 |    -0.06 |     +0.73 |
| 2MPYR | 2-Methylpyridine       | mad_alessandri |  7 |     3 |           +6.38 |     +9.94 ± 0.56 |          +3.57 |      -0.74 |     -10.68 |    +1.11 |     +1.73 |
| 2NIMX | 2-Nitro-m-xylene       | mad_alessandri | 11 |     4 |          +16.94 |    +17.74 ± 0.96 |          +0.79 |      -3.47 |     -21.21 |    +2.95 |     +3.09 |
| 2NITL | 2-Nitrotoluene         | mad_alessandri | 10 |     4 |          +13.21 |    +15.12 ± 0.77 |          +1.91 |      -1.61 |     -16.74 |    +2.30 |     +2.63 |
| 4MIMI | 4-Methylimidazole      | mad_alessandri |  6 |     3 |           +1.32 |     +0.16 ± 0.72 |          -1.16 |     -10.21 |     -10.37 |    +0.23 |     +0.03 |
| 4NIAN | 4-Nitroanisole         | mad_alessandri | 11 |     5 |          +11.66 |     +8.56 ± 0.77 |          -3.09 |     -10.46 |     -19.03 |    +2.03 |     +1.49 |
| ACPH  | Acetophenone           | mad_alessandri |  9 |     4 |           +9.07 |    +11.74 ± 0.79 |          +2.67 |      -2.94 |     -14.68 |    +1.58 |     +2.04 |
| ANIL  | Aniline                | mad_alessandri |  7 |     3 |           +5.17 |     +8.32 ± 0.66 |          +3.15 |      -1.43 |      -9.76 |    +0.90 |     +1.45 |
| ANTH  | Anthracene             | mad_alessandri | 14 |     7 |          +25.56 |    +25.37 ± 0.97 |          -0.18 |      +5.64 |     -19.73 |    +4.45 |     +4.42 |
| BEAL  | Benzaldehyde           | mad_alessandri |  8 |     4 |           +8.47 |    +10.48 ± 0.56 |          +2.01 |      -0.37 |     -10.85 |    +1.48 |     +1.83 |
| BENZ  | Benzene                | mad_alessandri |  6 |     3 |          +12.23 |    +15.15 ± 1.33 |          +2.91 |      +8.87 |      -6.27 |    +2.13 |     +2.64 |
| BRA   | 4-Bromoanisole         | mad_alessandri |  9 |     4 |          +17.52 |    +14.66 ± 0.69 |          -2.85 |      +0.87 |     -13.79 |    +3.05 |     +2.55 |
| BRBZ  | Bromobenzene           | mad_alessandri |  7 |     3 |          +17.17 |    +16.28 ± 0.89 |          -0.89 |      +6.25 |     -10.04 |    +2.99 |     +2.84 |
| BZDOL | 1,3-Benzenediol (Resor | mad_alessandri |  8 |     3 |           +4.59 |     -3.01 ± 1.17 |          -7.61 |     -19.34 |     -16.32 |    +0.80 |     -0.52 |
| BZIM  | Benzimidazole          | mad_alessandri |  9 |     4 |           +7.58 |     +8.22 ± 0.73 |          +0.64 |      -8.99 |     -17.21 |    +1.32 |     +1.43 |
| BZNI  | Benzonitrile           | mad_alessandri |  8 |     4 |           +8.96 |    +13.03 ± 0.70 |          +4.07 |      +3.08 |      -9.95 |    +1.56 |     +2.27 |
| BZQU  | 1,4-Benzoquinone       | mad_alessandri |  8 |     4 |           +1.15 |     +6.79 ± 0.67 |          +5.64 |      -6.41 |     -13.20 |    +0.20 |     +1.18 |
| BZTA  | Benzothiazole          | mad_alessandri |  9 |     4 |          +11.54 |     +9.61 ± 0.68 |          -1.94 |      -6.49 |     -16.10 |    +2.01 |     +1.67 |
| BZTF  | Benzotrifluoride       | mad_alessandri | 10 |     4 |          +17.29 |    +18.18 ± 0.87 |          +0.89 |      +0.40 |     -17.78 |    +3.01 |     +3.17 |
| BZTH  | Benzothiophene         | mad_alessandri |  9 |     4 |          +17.92 |    +15.75 ± 0.74 |          -2.17 |      +1.44 |     -14.31 |    +3.12 |     +2.74 |
| CAFF  | Caffeine               | mad_alessandri | 14 |     7 |           -0.40 |     -3.58 ± 1.18 |          -3.18 |     -31.71 |     -28.13 |    -0.07 |     -0.62 |
| CHEX  | Cyclohexane            | mad_alessandri |  6 |     3 |          +19.76 |    +21.61 ± 0.78 |          +1.85 |     +11.56 |     -10.05 |    +3.44 |     +3.76 |
| CHEXE | Cyclohexene            | mad_alessandri |  6 |     3 |          +16.43 |    +19.96 ± 0.45 |          +3.53 |     +11.27 |      -8.69 |    +2.86 |     +3.47 |
| CLBZ  | Chlorobenzene          | mad_alessandri |  7 |     3 |          +16.45 |    +15.76 ± 0.68 |          -0.69 |      +5.29 |     -10.47 |    +2.87 |     +2.74 |
| CLPR  | Chlorpropham           | mad_alessandri | 14 |     5 |          +20.16 |    +17.95 ± 0.90 |          -2.21 |     -17.17 |     -35.11 |    +3.51 |     +3.12 |
| CLTL  | 2-Chlorotoluene        | mad_alessandri |  8 |     4 |          +19.64 |    +20.17 ± 0.63 |          +0.53 |     +10.16 |     -10.02 |    +3.42 |     +3.51 |
| CNAP  | 1-Chloronaphthalene    | mad_alessandri | 11 |     5 |          +23.26 |    +22.42 ± 1.10 |          -0.84 |      +6.43 |     -15.99 |    +4.05 |     +3.90 |
| CPR   | Cyclopropane           | mad_alessandri |  3 |     1 |           +9.88 |     +9.42 ± 0.47 |          -0.45 |      +5.62 |      -3.81 |    +1.72 |     +1.64 |
| CUME  | Cumene                 | mad_alessandri |  9 |     4 |          +21.02 |    +19.97 ± 0.69 |          -1.05 |      +7.85 |     -12.12 |    +3.66 |     +3.48 |
| CYPE  | Cyclopentane           | mad_alessandri |  5 |     2 |          +17.23 |    +15.00 ± 0.45 |          -2.23 |      +5.12 |      -9.88 |    +3.00 |     +2.61 |
| CYPO  | Cyclopentanone         | mad_alessandri |  6 |     3 |           +2.18 |     +9.75 ± 0.46 |          +7.57 |      -0.25 |     -10.00 |    +0.38 |     +1.70 |
| CYPOL | Cyclopentanol          | mad_alessandri |  6 |     3 |           +4.08 |     +6.46 ± 0.47 |          +2.38 |      -3.42 |      -9.88 |    +0.71 |     +1.12 |
| DBRBZ | 1,2-Dibromobenzene     | mad_alessandri |  8 |     4 |          +20.91 |    +17.77 ± 0.61 |          -3.14 |      +6.82 |     -10.95 |    +3.64 |     +3.09 |
| DCLBZ | 1,2-Dichlorobenzene    | mad_alessandri |  8 |     4 |          +19.70 |    +20.00 ± 0.88 |          +0.30 |      +8.31 |     -11.70 |    +3.43 |     +3.48 |
| DIOX  | 1,4-Dioxane            | mad_alessandri |  6 |     3 |           -1.55 |     +1.66 ± 0.54 |          +3.21 |      -9.54 |     -11.19 |    -0.27 |     +0.29 |
| DMAN  | N,N-Dimethylaniline    | mad_alessandri |  9 |     4 |          +13.27 |    +17.39 ± 1.14 |          +4.12 |      +4.92 |     -12.47 |    +2.31 |     +3.03 |
| DMBZQ | 2,5-Dimethyl-1,4-benzo | mad_alessandri | 10 |     4 |           +7.35 |    +11.11 ± 0.86 |          +3.76 |      -7.03 |     -18.13 |    +1.28 |     +1.93 |
| DXLA  | 1,3-Dioxolane          | mad_alessandri |  5 |     2 |           -2.13 |     -4.80 ± 0.55 |          -2.67 |     -19.77 |     -14.97 |    -0.37 |     -0.84 |
| EBEN  | Ethylbenzene           | mad_alessandri |  8 |     4 |          +18.09 |    +19.32 ± 1.06 |          +1.23 |      +9.62 |      -9.70 |    +3.15 |     +3.36 |
| ENAPH | 1-Ethylnaphthalene     | mad_alessandri | 12 |     6 |          +25.24 |    +29.30 ± 1.86 |          +4.06 |     +12.69 |     -16.61 |    +4.39 |     +5.10 |
| FURA  | Furan                  | mad_alessandri |  5 |     2 |           +7.70 |     +8.84 ± 0.50 |          +1.14 |      -0.22 |      -9.06 |    +1.34 |     +1.54 |
| IMID  | Imidazole              | mad_alessandri |  5 |     2 |           -0.46 |     -2.61 ± 0.75 |          -2.15 |     -16.46 |     -13.86 |    -0.08 |     -0.45 |
| INDA  | Indazole               | mad_alessandri |  9 |     4 |          +10.17 |     +8.40 ± 0.70 |          -1.77 |      -9.59 |     -17.99 |    +1.77 |     +1.46 |
| INDO  | Indole                 | mad_alessandri |  9 |     4 |          +12.29 |    +10.01 ± 0.61 |          -2.28 |      -6.54 |     -16.54 |    +2.14 |     +1.74 |
| IOBZ  | Iodobenzene            | mad_alessandri |  7 |     3 |          +18.67 |    +18.69 ± 1.04 |          +0.02 |      +8.96 |      -9.73 |    +3.25 |     +3.25 |
| IOPHE | 2-Iodophenol           | mad_alessandri |  8 |     4 |          +15.22 |    +12.17 ± 0.69 |          -3.05 |      +1.07 |     -11.10 |    +2.65 |     +2.12 |
| MBZOA | Methyl benzoate        | mad_alessandri | 10 |     5 |          +12.18 |     +9.53 ± 0.80 |          -2.65 |      -5.03 |     -14.56 |    +2.12 |     +1.66 |
| MCYPE | Methylcyclopentane     | mad_alessandri |  6 |     3 |          +19.36 |    +19.64 ± 0.57 |          +0.28 |     +11.01 |      -8.63 |    +3.37 |     +3.42 |
| MESI  | Mesitylene             | mad_alessandri |  9 |     3 |          +20.10 |    +22.19 ± 1.02 |          +2.09 |      +8.56 |     -13.63 |    +3.50 |     +3.86 |
| MIND  | 3-Methylindole (Skatol | mad_alessandri | 10 |     5 |          +14.93 |    +14.57 ± 1.54 |          -0.36 |      +0.58 |     -14.00 |    +2.60 |     +2.54 |
| MNAP  | 1-Methylnaphthalene    | mad_alessandri | 11 |     5 |          +22.23 |    +28.38 ± 1.65 |          +6.15 |     +13.33 |     -15.05 |    +3.87 |     +4.94 |
| MXYLE | m-Xylene               | mad_alessandri |  8 |     3 |          +18.38 |    +18.79 ± 0.80 |          +0.41 |      +7.99 |     -10.80 |    +3.20 |     +3.27 |
| NAPH  | Naphthalene            | mad_alessandri | 10 |     5 |          +18.95 |    +19.93 ± 1.00 |          +0.97 |      +7.71 |     -12.22 |    +3.30 |     +3.47 |
| NIBZ  | Nitrobenzene           | mad_alessandri |  9 |     4 |          +10.63 |    +10.89 ± 0.87 |          +0.27 |      -4.04 |     -14.93 |    +1.85 |     +1.90 |
| OMA   | 2-Methylanisole        | mad_alessandri |  9 |     4 |          +15.74 |    +15.68 ± 0.75 |          -0.05 |      +3.48 |     -12.20 |    +2.74 |     +2.73 |
| OXYLE | o-Xylene               | mad_alessandri |  8 |     4 |          +17.92 |    +21.00 ± 0.79 |          +3.08 |     +12.92 |      -8.07 |    +3.12 |     +3.66 |
| PBEN  | Propylbenzene          | mad_alessandri |  9 |     4 |          +21.28 |    +21.16 ± 0.74 |          -0.12 |      +9.11 |     -12.05 |    +3.71 |     +3.68 |
| PCRE  | p-Cresol               | mad_alessandri |  8 |     4 |          +11.14 |    +11.77 ± 0.73 |          +0.63 |      +2.08 |      -9.69 |    +1.94 |     +2.05 |
| PCYM  | p-Cymene               | mad_alessandri | 10 |     4 |          +23.55 |    +24.67 ± 0.77 |          +1.12 |     +10.54 |     -14.12 |    +4.10 |     +4.30 |
| PHEN  | Phenol                 | mad_alessandri |  7 |     3 |           +8.39 |     +6.67 ± 0.53 |          -1.72 |      -3.55 |     -10.22 |    +1.46 |     +1.16 |
| PIPER | Piperidine             | mad_alessandri |  6 |     3 |           +4.82 |    +11.28 ± 0.52 |          +6.45 |      +1.51 |      -9.77 |    +0.84 |     +1.96 |
| PXYLE | p-Xylene               | mad_alessandri |  8 |     4 |          +18.09 |    +20.60 ± 0.59 |          +2.50 |     +14.08 |      -6.51 |    +3.15 |     +3.59 |
| PYAZ  | Pyridazine             | mad_alessandri |  6 |     3 |           -4.14 |     +2.93 ± 0.63 |          +7.07 |      -6.81 |      -9.74 |    -0.72 |     +0.51 |
| PYLI  | Pyrrolidine            | mad_alessandri |  5 |     2 |           +2.64 |     +3.42 ± 0.58 |          +0.78 |      -8.12 |     -11.54 |    +0.46 |     +0.60 |
| PYMI  | Pyrimidine             | mad_alessandri |  6 |     3 |           -2.30 |     -3.78 ± 0.59 |          -1.48 |     -14.43 |     -10.65 |    -0.40 |     -0.66 |
| PYRI  | Pyridine               | mad_alessandri |  6 |     3 |           +3.73 |     +4.54 ± 0.49 |          +0.80 |      -3.56 |      -8.10 |    +0.65 |     +0.79 |
| PYRR  | Pyrrole                | mad_alessandri |  5 |     2 |           +4.31 |     +2.54 ± 0.47 |          -1.77 |      -7.52 |     -10.06 |    +0.75 |     +0.44 |
| QUIN  | Quinoline              | mad_alessandri | 10 |     5 |          +11.66 |    +11.78 ± 1.12 |          +0.13 |      -3.32 |     -15.11 |    +2.03 |     +2.05 |
| STYR  | Styrene                | mad_alessandri |  8 |     4 |          +16.94 |    +17.96 ± 0.63 |          +1.02 |     +10.17 |      -7.79 |    +2.95 |     +3.13 |
| TCLBZ | 1,2,4-Trichlorobenzene | mad_alessandri |  9 |     4 |          +22.95 |    +21.08 ± 0.79 |          -1.87 |      +5.19 |     -15.89 |    +4.00 |     +3.67 |
| TECE  | Tetracene              | mad_alessandri | 18 |     9 |          +33.48 |    +33.86 ± 1.06 |          +0.37 |      +7.63 |     -26.23 |    +5.83 |     +5.90 |
| THAZ  | Thiazole               | mad_alessandri |  5 |     2 |           +2.53 |     +1.66 ± 0.46 |          -0.86 |     -10.97 |     -12.63 |    +0.44 |     +0.29 |
| THF   | Tetrahydrofuran        | mad_alessandri |  5 |     2 |           +2.67 |     +2.93 ± 0.61 |          +0.26 |      -8.34 |     -11.27 |    +0.47 |     +0.51 |
| THIO  | Thiophene              | mad_alessandri |  5 |     2 |          +10.63 |    +10.05 ± 0.47 |          -0.58 |      +1.98 |      -8.07 |    +1.85 |     +1.75 |
| THP   | Tetrahydropyran        | mad_alessandri |  6 |     3 |           +5.46 |    +10.66 ± 0.57 |          +5.20 |      +0.88 |      -9.78 |    +0.95 |     +1.86 |
| THPH  | Thiophenol             | mad_alessandri |  7 |     3 |          +14.47 |    +15.00 ± 0.60 |          +0.53 |      +4.62 |     -10.39 |    +2.52 |     +2.61 |
| THPY  | Thieno[2,3-c]pyridine  | mad_alessandri |  9 |     4 |           +9.99 |    +10.00 ± 0.62 |          +0.01 |      -6.16 |     -16.16 |    +1.74 |     +1.74 |
| THT   | Tetrahydrothiophene    | mad_alessandri |  5 |     2 |           +9.25 |    +11.62 ± 0.57 |          +2.37 |      +2.64 |      -8.98 |    +1.61 |     +2.02 |
| TOLU  | Toluene                | mad_alessandri |  7 |     3 |          +15.68 |    +16.52 ± 0.62 |          +0.84 |      +8.79 |      -7.73 |    +2.73 |     +2.88 |
| XBZ   | Anisole                | mad_alessandri |  8 |     4 |          +12.12 |    +10.70 ± 0.73 |          -1.42 |      +1.83 |      -8.87 |    +2.11 |     +1.86 |
| XNAPH | 1-Methoxynaphthalene   | mad_alessandri | 12 |     6 |          +19.81 |    +18.99 ± 0.77 |          -0.83 |      +1.15 |     -17.84 |    +3.45 |     +3.31 |

## Plots

- `metrics_overview.png` — SASA (A), Octanol–Water ΔG (B), and Bonded Wasserstein (C) via `plot_metrics.py`
- `plots/fe_octanol_parity.png` — Predicted vs. Experimental Octanol–Water ΔG (kJ/mol)
- `plots/error_by_size.png` — Signed ΔG error vs. heavy atoms and CG beads
