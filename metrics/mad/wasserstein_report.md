# SMartini Bonded Fitting Wasserstein Distance Report

Compounds: **89** | Normalised 1D Wasserstein distance in `[0, 1]` (lower is better)

- **Bonds**: n=91, median=0.0284, mean=0.0342, IQR=[0.0202, 0.0451]
- **Constraints**: n=292, median=0.1104, mean=0.1099, IQR=[0.1035, 0.1155]
- **Angles**: n=198, median=0.0017, mean=0.0106, IQR=[0.0008, 0.0087]
- **Dihedrals**: n=263, median=0.0075, mean=0.0295, IQR=[0.0032, 0.0304]

| ID    | Name                   | HA | Bonds (n) | Angles (n) | Dihedrals (n) | Bond W₁ | Angle W₁ | Dih W₁ |
| ----- | ---------------------- | --: | --------: | ---------: | ------------: | ------: | -------: | -----: |
| 1MIMI | 1-Methylimidazole      |  6 |         1 |          0 |             0 |  0.0166 |        — |      — |
| 2MPYR | 2-Methylpyridine       |  7 |         0 |          0 |             0 |       — |        — |      — |
| 2NIMX | 2-Nitro-m-xylene       | 11 |         1 |          2 |             2 |  0.0076 |   0.0007 | 0.0037 |
| 2NITL | 2-Nitrotoluene         | 10 |         1 |          2 |             2 |  0.0291 |   0.0008 | 0.0058 |
| 3HT   | 3-Hexylthiophene       | 11 |         4 |          3 |             4 |  0.0279 |   0.0480 | 0.1051 |
| 3PT   | 3-Propylthiophene      |  8 |         3 |          2 |             2 |  0.0273 |   0.0276 | 0.0573 |
| 4MIMI | 4-Methylimidazole      |  6 |         0 |          0 |             0 |       — |        — |      — |
| 4NIAN | 4-Nitroanisole         | 11 |         1 |          4 |             5 |  0.0629 |   0.0208 | 0.0248 |
| ACPH  | Acetophenone           |  9 |         1 |          2 |             2 |  0.0212 |   0.0029 | 0.0132 |
| ANIL  | Aniline                |  7 |         0 |          0 |             0 |       — |        — |      — |
| BEAL  | Benzaldehyde           |  8 |         0 |          2 |             2 |       — |   0.0011 | 0.0062 |
| BENZ  | Benzene                |  6 |         0 |          0 |             0 |       — |        — |      — |
| BRA   | 4-Bromoanisole         |  9 |         1 |          2 |             2 |  0.0633 |   0.0442 | 0.0386 |
| BRBZ  | Bromobenzene           |  7 |         0 |          0 |             0 |       — |        — |      — |
| BZDOL | 1,3-Benzenediol (Resor |  8 |         2 |          0 |             0 |  0.0331 |        — |      — |
| BZNI  | Benzonitrile           |  8 |         1 |          2 |             2 |  0.0254 |   0.0010 | 0.0061 |
| BZQU  | 1,4-Benzoquinone       |  8 |         0 |          2 |             2 |       — |   0.0044 | 0.0043 |
| BZTF  | Benzotrifluoride       | 10 |         1 |          2 |             2 |  0.0289 |   0.0013 | 0.0043 |
| CHEX  | Cyclohexane            |  6 |         0 |          0 |             0 |       — |        — |      — |
| CHEXE | Cyclohexene            |  6 |         0 |          0 |             0 |       — |        — |      — |
| CLBZ  | Chlorobenzene          |  7 |         0 |          0 |             0 |       — |        — |      — |
| CLPR  | Chlorpropham           | 14 |         3 |          3 |             4 |  0.0556 |   0.0452 | 0.1335 |
| CLTL  | 2-Chlorotoluene        |  8 |         1 |          2 |             2 |  0.0230 |   0.0032 | 0.0034 |
| CUME  | Cumene                 |  9 |         1 |          2 |             2 |  0.0375 |   0.0186 | 0.0087 |
| CYPE  | Cyclopentane           |  5 |         0 |          0 |             0 |       — |        — |      — |
| CYPO  | Cyclopentanone         |  6 |         0 |          0 |             0 |       — |        — |      — |
| CYPOL | Cyclopentanol          |  6 |         2 |          0 |             0 |  0.0180 |        — |      — |
| DBRBZ | 1,2-Dibromobenzene     |  8 |         1 |          2 |             2 |  0.0163 |   0.0029 | 0.0026 |
| DCLBZ | 1,2-Dichlorobenzene    |  8 |         1 |          2 |             2 |  0.0218 |   0.0033 | 0.0025 |
| DIOX  | 1,4-Dioxane            |  6 |         0 |          0 |             0 |       — |        — |      — |
| DMAN  | N,N-Dimethylaniline    |  9 |         1 |          2 |             2 |  0.0244 |   0.0008 | 0.0057 |
| DMBZQ | 2,5-Dimethyl-1,4-benzo | 10 |         0 |          2 |             2 |       — |   0.0058 | 0.0021 |
| DXLA  | 1,3-Dioxolane          |  5 |         0 |          0 |             0 |       — |        — |      — |
| EBEN  | Ethylbenzene           |  8 |         1 |          2 |             2 |  0.0098 |   0.0064 | 0.0231 |
| FURA  | Furan                  |  5 |         0 |          0 |             0 |       — |        — |      — |
| IMID  | Imidazole              |  5 |         0 |          0 |             0 |       — |        — |      — |
| IOBZ  | Iodobenzene            |  7 |         2 |          0 |             0 |  0.0337 |        — |      — |
| IOPHE | 2-Iodophenol           |  8 |         4 |          2 |             2 |  0.0355 |   0.0062 | 0.0019 |
| MBZOA | Methyl benzoate        | 10 |         0 |          3 |             4 |       — |   0.0007 | 0.0040 |
| MCYPE | Methylcyclopentane     |  6 |         2 |          0 |             0 |  0.0219 |        — |      — |
| MESI  | Mesitylene             |  9 |         2 |          0 |             0 |  0.0379 |        — |      — |
| MXYLE | m-Xylene               |  8 |         1 |          0 |             0 |  0.0337 |        — |      — |
| NBAPH | N-Boc-2-aminophenol    | 15 |         4 |          5 |             6 |  0.0367 |   0.0061 | 0.0324 |
| NIBZ  | Nitrobenzene           |  9 |         0 |          2 |             2 |       — |   0.0006 | 0.0051 |
| OMA   | 2-Methylanisole        |  9 |         1 |          2 |             2 |  0.0283 |   0.0164 | 0.0180 |
| OXYLE | o-Xylene               |  8 |         1 |          2 |             2 |  0.0284 |   0.0034 | 0.0015 |
| PBEN  | Propylbenzene          |  9 |         1 |          2 |             2 |  0.0250 |   0.0064 | 0.0327 |
| PBZOA | Propyl benzoate        | 12 |         3 |          4 |             5 |  0.0408 |   0.0354 | 0.0714 |
| PCRE  | p-Cresol               |  8 |         3 |          2 |             2 |  0.0437 |   0.0084 | 0.0010 |
| PCYM  | p-Cymene               | 10 |         2 |          2 |             2 |  0.0409 |   0.0135 | 0.0038 |
| PHEN  | Phenol                 |  7 |         2 |          0 |             0 |  0.0382 |        — |      — |
| PIPER | Piperidine             |  6 |         0 |          0 |             0 |       — |        — |      — |
| PXYLE | p-Xylene               |  8 |         1 |          2 |             2 |  0.0451 |   0.0020 | 0.0016 |
| PYAZ  | Pyridazine             |  6 |         0 |          0 |             0 |       — |        — |      — |
| PYLI  | Pyrrolidine            |  5 |         0 |          0 |             0 |       — |        — |      — |
| PYMI  | Pyrimidine             |  6 |         0 |          0 |             0 |       — |        — |      — |
| PYRI  | Pyridine               |  6 |         0 |          0 |             0 |       — |        — |      — |
| PYRR  | Pyrrole                |  5 |         0 |          0 |             0 |       — |        — |      — |
| STYR  | Styrene                |  8 |         1 |          2 |             2 |  0.0402 |   0.0012 | 0.0043 |
| TCLBZ | 1,2,4-Trichlorobenzene |  9 |         0 |          2 |             2 |       — |   0.0054 | 0.0018 |
| THAZ  | Thiazole               |  5 |         0 |          0 |             0 |       — |        — |      — |
| THF   | Tetrahydrofuran        |  5 |         0 |          0 |             0 |       — |        — |      — |
| THIO  | Thiophene              |  5 |         0 |          0 |             0 |       — |        — |      — |
| THP   | Tetrahydropyran        |  6 |         0 |          0 |             0 |       — |        — |      — |
| THPH  | Thiophenol             |  7 |         2 |          0 |             0 |  0.0339 |        — |      — |
| THT   | Tetrahydrothiophene    |  5 |         0 |          0 |             0 |       — |        — |      — |
| TOLU  | Toluene                |  7 |         0 |          0 |             0 |       — |        — |      — |
| XBZ   | Anisole                |  8 |         1 |          2 |             2 |  0.0710 |   0.2207 | 0.5751 |
| 2T    | 2,2'-Bithiophene       | 10 |         1 |          4 |             8 |  0.0472 |   0.0013 | 0.0102 |
| ANTH  | Anthracene             | 14 |         0 |         12 |            14 |       — |   0.0014 | 0.0180 |
| BZIM  | Benzimidazole          |  9 |         1 |          1 |             1 |  0.0165 |   0.0034 | 0.0097 |
| BZTA  | Benzothiazole          |  9 |         1 |          1 |             1 |  0.0192 |   0.0023 | 0.0092 |
| BZTH  | Benzothiophene         |  9 |         1 |          1 |             1 |  0.0333 |   0.0018 | 0.0068 |
| CAFF  | Caffeine               | 14 |         1 |          9 |            13 |  0.0151 |   0.0011 | 0.0047 |
| CNAP  | 1-Chloronaphthalene    | 11 |         0 |          6 |             6 |       — |   0.0013 | 0.0030 |
| ENAPH | 1-Ethylnaphthalene     | 12 |         2 |          6 |            12 |  0.0399 |   0.0015 | 0.0207 |
| INDA  | Indazole               |  9 |         1 |          1 |             1 |  0.0230 |   0.0036 | 0.0152 |
| INDO  | Indole                 |  9 |         1 |          1 |             1 |  0.0162 |   0.0026 | 0.0117 |
| MIND  | 3-Methylindole (Skatol | 10 |         1 |          4 |             8 |  0.0620 |   0.0010 | 0.0089 |
| MINDA | 1-Methylindazole       | 10 |         1 |          4 |             8 |  0.0627 |   0.0010 | 0.0122 |
| MNAP  | 1-Methylnaphthalene    | 11 |         1 |          6 |             6 |  0.0225 |   0.0011 | 0.0017 |
| NAPH  | Naphthalene            | 10 |         1 |          4 |             8 |  0.0957 |   0.0100 | 0.0379 |
| NAPY  | 1,5-Naphthyridine      | 10 |         1 |          4 |             8 |  0.0842 |   0.0384 | 0.0706 |
| NDMBI | N-DMBI                 | 20 |         5 |         12 |            18 |  0.0162 |   0.0034 | 0.0096 |
| QUIN  | Quinoline              | 10 |         1 |          4 |             8 |  0.0678 |   0.0014 | 0.0276 |
| TDMBI | TEG-DMBI               | 28 |         8 |         16 |            23 |  0.0298 |   0.0165 | 0.0464 |
| TECE  | Tetracene              | 18 |         0 |         18 |            22 |       — |   0.0013 | 0.0261 |
| THPY  | Thieno[2,3-c]pyridine  |  9 |         0 |          2 |             2 |       — |   0.0054 | 0.0030 |
| XNAPH | 1-Methoxynaphthalene   | 12 |         2 |          6 |            12 |  0.0367 |   0.0203 | 0.0541 |
