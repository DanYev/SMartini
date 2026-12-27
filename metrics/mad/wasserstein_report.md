# SMartini Bonded Fitting Wasserstein Distance Report

Compounds: **88** | Normalised 1D Wasserstein distance in `[0, 1]` (lower is better)

- **Bonds**: n=78, median=0.0274, mean=0.0312, IQR=[0.0176, 0.0432]
- **Constraints**: n=299, median=0.1100, mean=0.1080, IQR=[0.1028, 0.1155]
- **Angles**: n=194, median=0.0018, mean=0.0130, IQR=[0.0009, 0.0088]
- **Dihedrals**: n=255, median=0.0071, mean=0.0351, IQR=[0.0035, 0.0331]

| ID    | Name                   | HA | Bonds (n) | Angles (n) | Dihedrals (n) | Bond W₁ | Angle W₁ | Dih W₁ |
| ----- | ---------------------- | --: | --------: | ---------: | ------------: | ------: | -------: | -----: |
| 1MIMI | 1-Methylimidazole      |  6 |         1 |          0 |             0 |  0.0122 |        — |      — |
| 2MPYR | 2-Methylpyridine       |  7 |         0 |          0 |             0 |       — |        — |      — |
| 2NIMX | 2-Nitro-m-xylene       | 11 |         1 |          2 |             2 |  0.0064 |   0.0006 | 0.0043 |
| 2NITL | 2-Nitrotoluene         | 10 |         1 |          2 |             2 |  0.0314 |   0.0009 | 0.0059 |
| 3HT   | 3-Hexylthiophene       | 11 |         4 |          3 |             4 |  0.0220 |   0.0973 | 0.1189 |
| 3PT   | 3-Propylthiophene      |  8 |         3 |          2 |             2 |  0.0238 |   0.0281 | 0.1151 |
| 4MIMI | 4-Methylimidazole      |  6 |         0 |          0 |             0 |       — |        — |      — |
| 4NIAN | 4-Nitroanisole         | 11 |         1 |          4 |             5 |  0.0617 |   0.0228 | 0.0310 |
| ACPH  | Acetophenone           |  9 |         1 |          2 |             2 |  0.0155 |   0.0029 | 0.0112 |
| ANIL  | Aniline                |  7 |         0 |          0 |             0 |       — |        — |      — |
| BEAL  | Benzaldehyde           |  8 |         0 |          2 |             2 |       — |   0.0011 | 0.0064 |
| BENZ  | Benzene                |  6 |         0 |          0 |             0 |       — |        — |      — |
| BRA   | 4-Bromoanisole         |  9 |         1 |          2 |             2 |  0.0651 |   0.0441 | 0.0323 |
| BRBZ  | Bromobenzene           |  7 |         0 |          0 |             0 |       — |        — |      — |
| BZDOL | 1,3-Benzenediol (Resor |  8 |         2 |          0 |             0 |  0.0314 |        — |      — |
| BZNI  | Benzonitrile           |  8 |         1 |          2 |             2 |  0.0177 |   0.0012 | 0.0054 |
| BZQU  | 1,4-Benzoquinone       |  8 |         0 |          2 |             2 |       — |   0.0045 | 0.0042 |
| BZTF  | Benzotrifluoride       | 10 |         1 |          2 |             2 |  0.0268 |   0.0010 | 0.0049 |
| CHEX  | Cyclohexane            |  6 |         0 |          0 |             0 |       — |        — |      — |
| CHEXE | Cyclohexene            |  6 |         0 |          0 |             0 |       — |        — |      — |
| CLBZ  | Chlorobenzene          |  7 |         0 |          0 |             0 |       — |        — |      — |
| CLPR  | Chlorpropham           | 14 |         3 |          3 |             4 |  0.0518 |   0.0473 | 0.1336 |
| CLTL  | 2-Chlorotoluene        |  8 |         1 |          2 |             2 |  0.0342 |   0.0031 | 0.0031 |
| CUME  | Cumene                 |  9 |         1 |          2 |             2 |  0.0403 |   0.0196 | 0.0086 |
| CYPE  | Cyclopentane           |  5 |         0 |          0 |             0 |       — |        — |      — |
| CYPO  | Cyclopentanone         |  6 |         0 |          0 |             0 |       — |        — |      — |
| CYPOL | Cyclopentanol          |  6 |         2 |          0 |             0 |  0.0202 |        — |      — |
| DBRBZ | 1,2-Dibromobenzene     |  8 |         1 |          2 |             2 |  0.0341 |   0.0034 | 0.0017 |
| DCLBZ | 1,2-Dichlorobenzene    |  8 |         1 |          2 |             2 |  0.0165 |   0.0032 | 0.0034 |
| DIOX  | 1,4-Dioxane            |  6 |         0 |          0 |             0 |       — |        — |      — |
| DMAN  | N,N-Dimethylaniline    |  9 |         1 |          2 |             2 |  0.0240 |   0.0010 | 0.0057 |
| DMBZQ | 2,5-Dimethyl-1,4-benzo | 10 |         0 |          2 |             2 |       — |   0.0056 | 0.0037 |
| DXLA  | 1,3-Dioxolane          |  5 |         0 |          0 |             0 |       — |        — |      — |
| EBEN  | Ethylbenzene           |  8 |         1 |          2 |             2 |  0.0137 |   0.0061 | 0.0229 |
| FURA  | Furan                  |  5 |         0 |          0 |             0 |       — |        — |      — |
| IMID  | Imidazole              |  5 |         0 |          0 |             0 |       — |        — |      — |
| IOBZ  | Iodobenzene            |  7 |         2 |          0 |             0 |  0.0437 |        — |      — |
| IOPHE | 2-Iodophenol           |  8 |         4 |          2 |             2 |  0.0401 |   0.0060 | 0.0047 |
| MBZOA | Methyl benzoate        | 10 |         0 |          3 |             4 |       — |   0.0008 | 0.0033 |
| MCYPE | Methylcyclopentane     |  6 |         2 |          0 |             0 |  0.0180 |        — |      — |
| MESI  | Mesitylene             |  9 |         2 |          0 |             0 |  0.0346 |        — |      — |
| MXYLE | m-Xylene               |  8 |         1 |          0 |             0 |  0.0472 |        — |      — |
| NBAPH | N-Boc-2-aminophenol    | 15 |         4 |          5 |             6 |  0.0344 |   0.0066 | 0.0442 |
| NIBZ  | Nitrobenzene           |  9 |         0 |          2 |             2 |       — |   0.0010 | 0.0059 |
| OMA   | 2-Methylanisole        |  9 |         1 |          2 |             2 |  0.0273 |   0.0145 | 0.0138 |
| OXYLE | o-Xylene               |  8 |         1 |          2 |             2 |  0.0133 |   0.0031 | 0.0029 |
| PBEN  | Propylbenzene          |  9 |         1 |          2 |             2 |  0.0238 |   0.0060 | 0.0274 |
| PBZOA | Propyl benzoate        | 12 |         3 |          4 |             5 |  0.0421 |   0.0338 | 0.1587 |
| PCRE  | p-Cresol               |  8 |         3 |          2 |             2 |  0.0454 |   0.0085 | 0.0021 |
| PCYM  | p-Cymene               | 10 |         2 |          2 |             2 |  0.0510 |   0.0145 | 0.0042 |
| PHEN  | Phenol                 |  7 |         2 |          0 |             0 |  0.0392 |        — |      — |
| PIPER | Piperidine             |  6 |         0 |          0 |             0 |       — |        — |      — |
| PXYLE | p-Xylene               |  8 |         1 |          2 |             2 |  0.0276 |   0.0025 | 0.0027 |
| PYAZ  | Pyridazine             |  6 |         0 |          0 |             0 |       — |        — |      — |
| PYLI  | Pyrrolidine            |  5 |         0 |          0 |             0 |       — |        — |      — |
| PYMI  | Pyrimidine             |  6 |         0 |          0 |             0 |       — |        — |      — |
| PYRI  | Pyridine               |  6 |         0 |          0 |             0 |       — |        — |      — |
| PYRR  | Pyrrole                |  5 |         0 |          0 |             0 |       — |        — |      — |
| STYR  | Styrene                |  8 |         1 |          2 |             2 |  0.0398 |   0.0010 | 0.0048 |
| TCLBZ | 1,2,4-Trichlorobenzene |  9 |         0 |          2 |             2 |       — |   0.0055 | 0.0008 |
| THAZ  | Thiazole               |  5 |         0 |          0 |             0 |       — |        — |      — |
| THF   | Tetrahydrofuran        |  5 |         0 |          0 |             0 |       — |        — |      — |
| THIO  | Thiophene              |  5 |         0 |          0 |             0 |       — |        — |      — |
| THP   | Tetrahydropyran        |  6 |         0 |          0 |             0 |       — |        — |      — |
| THPH  | Thiophenol             |  7 |         2 |          0 |             0 |  0.0359 |        — |      — |
| THT   | Tetrahydrothiophene    |  5 |         0 |          0 |             0 |       — |        — |      — |
| TOLU  | Toluene                |  7 |         0 |          0 |             0 |       — |        — |      — |
| XBZ   | Anisole                |  8 |         1 |          2 |             2 |  0.0391 |   0.1899 | 0.5087 |
| ANTH  | Anthracene             | 14 |         0 |         12 |            14 |       — |   0.0014 | 0.0174 |
| BZIM  | Benzimidazole          |  9 |         0 |          1 |             1 |       — |   0.0053 | 0.0068 |
| BZTA  | Benzothiazole          |  9 |         0 |          1 |             1 |       — |   0.0057 | 0.0040 |
| BZTH  | Benzothiophene         |  9 |         0 |          1 |             1 |       — |   0.0046 | 0.0067 |
| CAFF  | Caffeine               | 14 |         1 |          9 |            13 |  0.0174 |   0.0011 | 0.0044 |
| CNAP  | 1-Chloronaphthalene    | 11 |         0 |          6 |             6 |       — |   0.0010 | 0.0024 |
| ENAPH | 1-Ethylnaphthalene     | 12 |         1 |          6 |            12 |  0.0148 |   0.0020 | 0.0146 |
| INDA  | Indazole               |  9 |         0 |          1 |             1 |       — |   0.0065 | 0.0066 |
| INDO  | Indole                 |  9 |         0 |          1 |             1 |       — |   0.0059 | 0.0083 |
| MIND  | 3-Methylindole (Skatol | 10 |         0 |          4 |             8 |       — |   0.0009 | 0.0079 |
| MINDA | 1-Methylindazole       | 10 |         0 |          4 |             8 |       — |   0.0011 | 0.0136 |
| MNAP  | 1-Methylnaphthalene    | 11 |         1 |          6 |             6 |  0.0059 |   0.0007 | 0.0026 |
| NAPH  | Naphthalene            | 10 |         0 |          4 |             8 |       — |   0.0249 | 0.0693 |
| NAPY  | 1,5-Naphthyridine      | 10 |         0 |          4 |             8 |       — |   0.0834 | 0.1142 |
| NDMBI | N-DMBI                 | 20 |         5 |         12 |            18 |  0.0176 |   0.0032 | 0.0097 |
| QUIN  | Quinoline              | 10 |         0 |          4 |             8 |       — |   0.0013 | 0.0193 |
| TDMBI | TEG-DMBI               | 28 |         8 |         16 |            23 |  0.0269 |   0.0159 | 0.0391 |
| TECE  | Tetracene              | 18 |         0 |         18 |            22 |       — |   0.0014 | 0.0265 |
| THPY  | Thieno[2,3-c]pyridine  |  9 |         0 |          2 |             2 |       — |   0.0054 | 0.0031 |
| XNAPH | 1-Methoxynaphthalene   | 12 |         1 |          6 |            12 |  0.0543 |   0.0354 | 0.0907 |
