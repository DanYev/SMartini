# SMartini Bonded Fitting Wasserstein Distance Report

Compounds: **88** | Normalised 1D Wasserstein distance in `[0, 1]` (lower is better)

- **Bonds**: n=78, median=0.0276, mean=0.0311, IQR=[0.0195, 0.0428]
- **Constraints**: n=299, median=0.1102, mean=0.1094, IQR=[0.1030, 0.1155]
- **Angles**: n=194, median=0.0028, mean=0.0126, IQR=[0.0010, 0.0144]
- **Dihedrals**: n=255, median=0.0087, mean=0.0346, IQR=[0.0035, 0.0431]

| ID    | Name                   | HA | Bonds (n) | Angles (n) | Dihedrals (n) | Bond W₁ | Angle W₁ | Dih W₁ |
| ----- | ---------------------- | --: | --------: | ---------: | ------------: | ------: | -------: | -----: |
| 1MIMI | 1-Methylimidazole      |  6 |         1 |          0 |             0 |  0.0152 |        — |      — |
| 2MPYR | 2-Methylpyridine       |  7 |         0 |          0 |             0 |       — |        — |      — |
| 2NIMX | 2-Nitro-m-xylene       | 11 |         1 |          2 |             2 |  0.0045 |   0.0005 | 0.0038 |
| 2NITL | 2-Nitrotoluene         | 10 |         1 |          2 |             2 |  0.0338 |   0.0011 | 0.0046 |
| 3HT   | 3-Hexylthiophene       | 11 |         4 |          3 |             4 |  0.0245 |   0.0883 | 0.1082 |
| 3PT   | 3-Propylthiophene      |  8 |         3 |          2 |             2 |  0.0209 |   0.0359 | 0.1479 |
| 4MIMI | 4-Methylimidazole      |  6 |         0 |          0 |             0 |       — |        — |      — |
| 4NIAN | 4-Nitroanisole         | 11 |         1 |          4 |             5 |  0.0714 |   0.0230 | 0.0343 |
| ACPH  | Acetophenone           |  9 |         1 |          2 |             2 |  0.0210 |   0.0030 | 0.0131 |
| ANIL  | Aniline                |  7 |         0 |          0 |             0 |       — |        — |      — |
| BEAL  | Benzaldehyde           |  8 |         0 |          2 |             2 |       — |   0.0012 | 0.0051 |
| BENZ  | Benzene                |  6 |         0 |          0 |             0 |       — |        — |      — |
| BRA   | 4-Bromoanisole         |  9 |         1 |          2 |             2 |  0.0529 |   0.0469 | 0.0317 |
| BRBZ  | Bromobenzene           |  7 |         0 |          0 |             0 |       — |        — |      — |
| BZDOL | 1,3-Benzenediol (Resor |  8 |         2 |          0 |             0 |  0.0291 |        — |      — |
| BZNI  | Benzonitrile           |  8 |         1 |          2 |             2 |  0.0200 |   0.0009 | 0.0055 |
| BZQU  | 1,4-Benzoquinone       |  8 |         0 |          2 |             2 |       — |   0.0044 | 0.0051 |
| BZTF  | Benzotrifluoride       | 10 |         1 |          2 |             2 |  0.0223 |   0.0009 | 0.0036 |
| CHEX  | Cyclohexane            |  6 |         0 |          0 |             0 |       — |        — |      — |
| CHEXE | Cyclohexene            |  6 |         0 |          0 |             0 |       — |        — |      — |
| CLBZ  | Chlorobenzene          |  7 |         0 |          0 |             0 |       — |        — |      — |
| CLPR  | Chlorpropham           | 14 |         3 |          3 |             4 |  0.0534 |   0.0426 | 0.1268 |
| CLTL  | 2-Chlorotoluene        |  8 |         1 |          2 |             2 |  0.0383 |   0.0032 | 0.0034 |
| CUME  | Cumene                 |  9 |         1 |          2 |             2 |  0.0439 |   0.0208 | 0.0085 |
| CYPE  | Cyclopentane           |  5 |         0 |          0 |             0 |       — |        — |      — |
| CYPO  | Cyclopentanone         |  6 |         0 |          0 |             0 |       — |        — |      — |
| CYPOL | Cyclopentanol          |  6 |         2 |          0 |             0 |  0.0140 |        — |      — |
| DBRBZ | 1,2-Dibromobenzene     |  8 |         1 |          2 |             2 |  0.0178 |   0.0029 | 0.0013 |
| DCLBZ | 1,2-Dichlorobenzene    |  8 |         1 |          2 |             2 |  0.0272 |   0.0033 | 0.0019 |
| DIOX  | 1,4-Dioxane            |  6 |         0 |          0 |             0 |       — |        — |      — |
| DMAN  | N,N-Dimethylaniline    |  9 |         1 |          2 |             2 |  0.0294 |   0.0010 | 0.0053 |
| DMBZQ | 2,5-Dimethyl-1,4-benzo | 10 |         0 |          2 |             2 |       — |   0.0057 | 0.0032 |
| DXLA  | 1,3-Dioxolane          |  5 |         0 |          0 |             0 |       — |        — |      — |
| EBEN  | Ethylbenzene           |  8 |         1 |          2 |             2 |  0.0117 |   0.0060 | 0.0191 |
| FURA  | Furan                  |  5 |         0 |          0 |             0 |       — |        — |      — |
| IMID  | Imidazole              |  5 |         0 |          0 |             0 |       — |        — |      — |
| IOBZ  | Iodobenzene            |  7 |         2 |          0 |             0 |  0.0449 |        — |      — |
| IOPHE | 2-Iodophenol           |  8 |         4 |          2 |             2 |  0.0416 |   0.0061 | 0.0031 |
| MBZOA | Methyl benzoate        | 10 |         0 |          3 |             4 |       — |   0.0008 | 0.0049 |
| MCYPE | Methylcyclopentane     |  6 |         2 |          0 |             0 |  0.0211 |        — |      — |
| MESI  | Mesitylene             |  9 |         2 |          0 |             0 |  0.0321 |        — |      — |
| MXYLE | m-Xylene               |  8 |         1 |          0 |             0 |  0.0531 |        — |      — |
| NBAPH | N-Boc-2-aminophenol    | 15 |         4 |          5 |             6 |  0.0357 |   0.0068 | 0.0297 |
| NIBZ  | Nitrobenzene           |  9 |         0 |          2 |             2 |       — |   0.0010 | 0.0056 |
| OMA   | 2-Methylanisole        |  9 |         1 |          2 |             2 |  0.0266 |   0.0157 | 0.0140 |
| OXYLE | o-Xylene               |  8 |         1 |          2 |             2 |  0.0174 |   0.0031 | 0.0024 |
| PBEN  | Propylbenzene          |  9 |         1 |          2 |             2 |  0.0208 |   0.0062 | 0.0374 |
| PBZOA | Propyl benzoate        | 12 |         3 |          4 |             5 |  0.0372 |   0.0340 | 0.1378 |
| PCRE  | p-Cresol               |  8 |         3 |          2 |             2 |  0.0364 |   0.0084 | 0.0011 |
| PCYM  | p-Cymene               | 10 |         2 |          2 |             2 |  0.0446 |   0.0142 | 0.0050 |
| PHEN  | Phenol                 |  7 |         2 |          0 |             0 |  0.0391 |        — |      — |
| PIPER | Piperidine             |  6 |         0 |          0 |             0 |       — |        — |      — |
| PXYLE | p-Xylene               |  8 |         1 |          2 |             2 |  0.0373 |   0.0023 | 0.0023 |
| PYAZ  | Pyridazine             |  6 |         0 |          0 |             0 |       — |        — |      — |
| PYLI  | Pyrrolidine            |  5 |         0 |          0 |             0 |       — |        — |      — |
| PYMI  | Pyrimidine             |  6 |         0 |          0 |             0 |       — |        — |      — |
| PYRI  | Pyridine               |  6 |         0 |          0 |             0 |       — |        — |      — |
| PYRR  | Pyrrole                |  5 |         0 |          0 |             0 |       — |        — |      — |
| STYR  | Styrene                |  8 |         1 |          2 |             2 |  0.0277 |   0.0011 | 0.0062 |
| TCLBZ | 1,2,4-Trichlorobenzene |  9 |         0 |          2 |             2 |       — |   0.0055 | 0.0014 |
| THAZ  | Thiazole               |  5 |         0 |          0 |             0 |       — |        — |      — |
| THF   | Tetrahydrofuran        |  5 |         0 |          0 |             0 |       — |        — |      — |
| THIO  | Thiophene              |  5 |         0 |          0 |             0 |       — |        — |      — |
| THP   | Tetrahydropyran        |  6 |         0 |          0 |             0 |       — |        — |      — |
| THPH  | Thiophenol             |  7 |         2 |          0 |             0 |  0.0375 |        — |      — |
| THT   | Tetrahydrothiophene    |  5 |         0 |          0 |             0 |       — |        — |      — |
| TOLU  | Toluene                |  7 |         0 |          0 |             0 |       — |        — |      — |
| XBZ   | Anisole                |  8 |         1 |          2 |             2 |  0.0393 |   0.0502 | 0.0607 |
| ANTH  | Anthracene             | 14 |         0 |         12 |            14 |       — |   0.0015 | 0.0155 |
| BZIM  | Benzimidazole          |  9 |         0 |          1 |             1 |       — |   0.0063 | 0.0080 |
| BZTA  | Benzothiazole          |  9 |         0 |          1 |             1 |       — |   0.0057 | 0.0050 |
| BZTH  | Benzothiophene         |  9 |         0 |          1 |             1 |       — |   0.0051 | 0.0060 |
| CAFF  | Caffeine               | 14 |         1 |          9 |            13 |  0.0191 |   0.0012 | 0.0049 |
| CNAP  | 1-Chloronaphthalene    | 11 |         0 |          6 |             6 |       — |   0.0010 | 0.0020 |
| ENAPH | 1-Ethylnaphthalene     | 12 |         1 |          6 |            12 |  0.0198 |   0.0111 | 0.0451 |
| INDA  | Indazole               |  9 |         0 |          1 |             1 |       — |   0.0064 | 0.0044 |
| INDO  | Indole                 |  9 |         0 |          1 |             1 |       — |   0.0060 | 0.0074 |
| MIND  | 3-Methylindole (Skatol | 10 |         0 |          4 |             8 |       — |   0.0012 | 0.0086 |
| MINDA | 1-Methylindazole       | 10 |         0 |          4 |             8 |       — |   0.0024 | 0.0191 |
| MNAP  | 1-Methylnaphthalene    | 11 |         1 |          6 |             6 |  0.0069 |   0.0008 | 0.0021 |
| NAPH  | Naphthalene            | 10 |         0 |          4 |             8 |       — |   0.0173 | 0.0591 |
| NAPY  | 1,5-Naphthyridine      | 10 |         0 |          4 |             8 |       — |   0.0711 | 0.1001 |
| NDMBI | N-DMBI                 | 20 |         5 |         12 |            18 |  0.0157 |   0.0033 | 0.0097 |
| QUIN  | Quinoline              | 10 |         0 |          4 |             8 |       — |   0.0596 | 0.1194 |
| TDMBI | TEG-DMBI               | 28 |         8 |         16 |            23 |  0.0286 |   0.0169 | 0.0447 |
| TECE  | Tetracene              | 18 |         0 |         18 |            22 |       — |   0.0012 | 0.0234 |
| THPY  | Thieno[2,3-c]pyridine  |  9 |         0 |          2 |             2 |       — |   0.0054 | 0.0028 |
| XNAPH | 1-Methoxynaphthalene   | 12 |         1 |          6 |            12 |  0.0628 |   0.0336 | 0.0813 |
