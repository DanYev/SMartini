# SMartini Bonded Fitting Wasserstein Distance Report

Compounds: **88** | Normalised 1D Wasserstein distance in `[0, 1]` (lower is better)

- **Bonds**: n=90, median=0.0284, mean=0.0338, IQR=[0.0209, 0.0460]
- **Constraints**: n=289, median=0.1103, mean=0.1098, IQR=[0.1034, 0.1155]
- **Angles**: n=196, median=0.0018, mean=0.0081, IQR=[0.0009, 0.0076]
- **Dihedrals**: n=261, median=0.0078, mean=0.0240, IQR=[0.0036, 0.0308]

| ID    | Name                   | HA | Bonds (n) | Angles (n) | Dihedrals (n) | Bond W₁ | Angle W₁ | Dih W₁ |
| ----- | ---------------------- | --: | --------: | ---------: | ------------: | ------: | -------: | -----: |
| 1MIMI | 1-Methylimidazole      |  6 |         1 |          0 |             0 |  0.0127 |        — |      — |
| 2MPYR | 2-Methylpyridine       |  7 |         0 |          0 |             0 |       — |        — |      — |
| 2NIMX | 2-Nitro-m-xylene       | 11 |         1 |          2 |             2 |  0.0053 |   0.0006 | 0.0038 |
| 2NITL | 2-Nitrotoluene         | 10 |         1 |          2 |             2 |  0.0329 |   0.0009 | 0.0064 |
| 3HT   | 3-Hexylthiophene       | 11 |         4 |          3 |             4 |  0.0262 |   0.0550 | 0.0946 |
| 3PT   | 3-Propylthiophene      |  8 |         3 |          2 |             2 |  0.0212 |   0.0259 | 0.0819 |
| 4MIMI | 4-Methylimidazole      |  6 |         0 |          0 |             0 |       — |        — |      — |
| 4NIAN | 4-Nitroanisole         | 11 |         1 |          4 |             5 |  0.0610 |   0.0211 | 0.0251 |
| ACPH  | Acetophenone           |  9 |         1 |          2 |             2 |  0.0153 |   0.0031 | 0.0106 |
| ANIL  | Aniline                |  7 |         0 |          0 |             0 |       — |        — |      — |
| BEAL  | Benzaldehyde           |  8 |         0 |          2 |             2 |       — |   0.0011 | 0.0053 |
| BENZ  | Benzene                |  6 |         0 |          0 |             0 |       — |        — |      — |
| BRA   | 4-Bromoanisole         |  9 |         1 |          2 |             2 |  0.0608 |   0.0434 | 0.0384 |
| BRBZ  | Bromobenzene           |  7 |         0 |          0 |             0 |       — |        — |      — |
| BZDOL | 1,3-Benzenediol (Resor |  8 |         2 |          0 |             0 |  0.0347 |        — |      — |
| BZNI  | Benzonitrile           |  8 |         1 |          2 |             2 |  0.0244 |   0.0012 | 0.0054 |
| BZQU  | 1,4-Benzoquinone       |  8 |         0 |          2 |             2 |       — |   0.0044 | 0.0046 |
| BZTF  | Benzotrifluoride       | 10 |         1 |          2 |             2 |  0.0207 |   0.0012 | 0.0048 |
| CHEX  | Cyclohexane            |  6 |         0 |          0 |             0 |       — |        — |      — |
| CHEXE | Cyclohexene            |  6 |         0 |          0 |             0 |       — |        — |      — |
| CLBZ  | Chlorobenzene          |  7 |         0 |          0 |             0 |       — |        — |      — |
| CLPR  | Chlorpropham           | 14 |         3 |          3 |             4 |  0.0565 |   0.0292 | 0.1143 |
| CLTL  | 2-Chlorotoluene        |  8 |         1 |          2 |             2 |  0.0341 |   0.0032 | 0.0038 |
| CUME  | Cumene                 |  9 |         1 |          2 |             2 |  0.0443 |   0.0185 | 0.0097 |
| CYPE  | Cyclopentane           |  5 |         0 |          0 |             0 |       — |        — |      — |
| CYPO  | Cyclopentanone         |  6 |         0 |          0 |             0 |       — |        — |      — |
| CYPOL | Cyclopentanol          |  6 |         2 |          0 |             0 |  0.0145 |        — |      — |
| DBRBZ | 1,2-Dibromobenzene     |  8 |         1 |          2 |             2 |  0.0232 |   0.0031 | 0.0030 |
| DCLBZ | 1,2-Dichlorobenzene    |  8 |         1 |          2 |             2 |  0.0242 |   0.0032 | 0.0034 |
| DIOX  | 1,4-Dioxane            |  6 |         0 |          0 |             0 |       — |        — |      — |
| DMAN  | N,N-Dimethylaniline    |  9 |         1 |          2 |             2 |  0.0235 |   0.0009 | 0.0059 |
| DMBZQ | 2,5-Dimethyl-1,4-benzo | 10 |         0 |          2 |             2 |       — |   0.0057 | 0.0030 |
| DXLA  | 1,3-Dioxolane          |  5 |         0 |          0 |             0 |       — |        — |      — |
| EBEN  | Ethylbenzene           |  8 |         1 |          2 |             2 |  0.0126 |   0.0065 | 0.0233 |
| FURA  | Furan                  |  5 |         0 |          0 |             0 |       — |        — |      — |
| IMID  | Imidazole              |  5 |         0 |          0 |             0 |       — |        — |      — |
| IOBZ  | Iodobenzene            |  7 |         2 |          0 |             0 |  0.0449 |        — |      — |
| IOPHE | 2-Iodophenol           |  8 |         4 |          2 |             2 |  0.0396 |   0.0061 | 0.0024 |
| MBZOA | Methyl benzoate        | 10 |         0 |          3 |             4 |       — |   0.0009 | 0.0043 |
| MCYPE | Methylcyclopentane     |  6 |         2 |          0 |             0 |  0.0239 |        — |      — |
| MESI  | Mesitylene             |  9 |         2 |          0 |             0 |  0.0337 |        — |      — |
| MXYLE | m-Xylene               |  8 |         1 |          0 |             0 |  0.0469 |        — |      — |
| NBAPH | N-Boc-2-aminophenol    | 15 |         4 |          5 |             6 |  0.0352 |   0.0053 | 0.0333 |
| NIBZ  | Nitrobenzene           |  9 |         0 |          2 |             2 |       — |   0.0013 | 0.0072 |
| OMA   | 2-Methylanisole        |  9 |         1 |          2 |             2 |  0.0284 |   0.0154 | 0.0177 |
| OXYLE | o-Xylene               |  8 |         1 |          2 |             2 |  0.0146 |   0.0030 | 0.0019 |
| PBEN  | Propylbenzene          |  9 |         1 |          2 |             2 |  0.0225 |   0.0062 | 0.0354 |
| PBZOA | Propyl benzoate        | 12 |         3 |          4 |             5 |  0.0432 |   0.0347 | 0.0627 |
| PCRE  | p-Cresol               |  8 |         3 |          2 |             2 |  0.0381 |   0.0085 | 0.0022 |
| PCYM  | p-Cymene               | 10 |         2 |          2 |             2 |  0.0538 |   0.0140 | 0.0050 |
| PHEN  | Phenol                 |  7 |         2 |          0 |             0 |  0.0372 |        — |      — |
| PIPER | Piperidine             |  6 |         0 |          0 |             0 |       — |        — |      — |
| PXYLE | p-Xylene               |  8 |         1 |          2 |             2 |  0.0251 |   0.0026 | 0.0028 |
| PYAZ  | Pyridazine             |  6 |         0 |          0 |             0 |       — |        — |      — |
| PYLI  | Pyrrolidine            |  5 |         0 |          0 |             0 |       — |        — |      — |
| PYMI  | Pyrimidine             |  6 |         0 |          0 |             0 |       — |        — |      — |
| PYRI  | Pyridine               |  6 |         0 |          0 |             0 |       — |        — |      — |
| PYRR  | Pyrrole                |  5 |         0 |          0 |             0 |       — |        — |      — |
| STYR  | Styrene                |  8 |         1 |          2 |             2 |  0.0301 |   0.0009 | 0.0051 |
| TCLBZ | 1,2,4-Trichlorobenzene |  9 |         0 |          2 |             2 |       — |   0.0055 | 0.0014 |
| THAZ  | Thiazole               |  5 |         0 |          0 |             0 |       — |        — |      — |
| THF   | Tetrahydrofuran        |  5 |         0 |          0 |             0 |       — |        — |      — |
| THIO  | Thiophene              |  5 |         0 |          0 |             0 |       — |        — |      — |
| THP   | Tetrahydropyran        |  6 |         0 |          0 |             0 |       — |        — |      — |
| THPH  | Thiophenol             |  7 |         2 |          0 |             0 |  0.0344 |        — |      — |
| THT   | Tetrahydrothiophene    |  5 |         0 |          0 |             0 |       — |        — |      — |
| TOLU  | Toluene                |  7 |         0 |          0 |             0 |       — |        — |      — |
| 2T    | 2,2'-Bithiophene       | 10 |         1 |          4 |             8 |  0.0465 |   0.0014 | 0.0171 |
| ANTH  | Anthracene             | 14 |         0 |         12 |            14 |       — |   0.0014 | 0.0164 |
| BZIM  | Benzimidazole          |  9 |         1 |          1 |             1 |  0.0099 |   0.0025 | 0.0096 |
| BZTA  | Benzothiazole          |  9 |         1 |          1 |             1 |  0.0221 |   0.0013 | 0.0065 |
| BZTH  | Benzothiophene         |  9 |         1 |          1 |             1 |  0.0324 |   0.0016 | 0.0068 |
| CAFF  | Caffeine               | 14 |         1 |          9 |            13 |  0.0181 |   0.0011 | 0.0054 |
| CNAP  | 1-Chloronaphthalene    | 11 |         0 |          6 |             6 |       — |   0.0016 | 0.0021 |
| ENAPH | 1-Ethylnaphthalene     | 12 |         2 |          6 |            12 |  0.0413 |   0.0016 | 0.0165 |
| INDA  | Indazole               |  9 |         1 |          1 |             1 |  0.0222 |   0.0030 | 0.0126 |
| INDO  | Indole                 |  9 |         1 |          1 |             1 |  0.0215 |   0.0016 | 0.0107 |
| MIND  | 3-Methylindole (Skatol | 10 |         1 |          4 |             8 |  0.0554 |   0.0009 | 0.0074 |
| MINDA | 1-Methylindazole       | 10 |         1 |          4 |             8 |  0.0555 |   0.0013 | 0.0129 |
| MNAP  | 1-Methylnaphthalene    | 11 |         1 |          6 |             6 |  0.0087 |   0.0007 | 0.0022 |
| NAPH  | Naphthalene            | 10 |         1 |          4 |             8 |  0.0908 |   0.0217 | 0.0481 |
| NAPY  | 1,5-Naphthyridine      | 10 |         1 |          4 |             8 |  0.0864 |   0.0388 | 0.0705 |
| NDMBI | N-DMBI                 | 20 |         5 |         12 |            18 |  0.0175 |   0.0030 | 0.0108 |
| QUIN  | Quinoline              | 10 |         1 |          4 |             8 |  0.0678 |   0.0014 | 0.0276 |
| TDMBI | TEG-DMBI               | 28 |         8 |         16 |            23 |  0.0298 |   0.0165 | 0.0464 |
| TECE  | Tetracene              | 18 |         0 |         18 |            22 |       — |   0.0013 | 0.0261 |
| THPY  | Thieno[2,3-c]pyridine  |  9 |         0 |          2 |             2 |       — |   0.0054 | 0.0034 |
| XNAPH | 1-Methoxynaphthalene   | 12 |         2 |          6 |            12 |  0.0515 |   0.0096 | 0.0260 |
