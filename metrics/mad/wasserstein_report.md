# SMartini Bonded Fitting Wasserstein Distance Report

Compounds: **62** | Normalised 1D Wasserstein distance in `[0, 1]` (lower is better)

- **Bonds**: n=60, median=0.0340, mean=0.0348, IQR=[0.0254, 0.0456]
- **Constraints**: n=237, median=0.1103, mean=0.1106, IQR=[0.1031, 0.1165]
- **Angles**: n=163, median=0.0020, mean=0.0114, IQR=[0.0009, 0.0089]
- **Dihedrals**: n=209, median=0.0067, mean=0.0308, IQR=[0.0031, 0.0377]

| ID    | Name                   | HA | Bonds (n) | Angles (n) | Dihedrals (n) | Bond W₁ | Angle W₁ | Dih W₁ |
| ----- | ---------------------- | --: | --------: | ---------: | ------------: | ------: | -------: | -----: |
| 1MIMI | 1-Methylimidazole      |  6 |         1 |          0 |             0 |  0.0317 |        — |      — |
| 2MPYR | 2-Methylpyridine       |  7 |         0 |          0 |             0 |       — |        — |      — |
| 2NIMX | 2-Nitro-m-xylene       | 11 |         1 |          2 |             2 |  0.0060 |   0.0007 | 0.0037 |
| 2NITL | 2-Nitrotoluene         | 10 |         1 |          2 |             2 |  0.0338 |   0.0009 | 0.0055 |
| 3HT   | 3-Hexylthiophene       | 11 |         4 |          3 |             4 |  0.0242 |   0.0856 | 0.1047 |
| 3PT   | 3-Propylthiophene      |  8 |         3 |          2 |             2 |  0.0277 |   0.0345 | 0.0897 |
| 4MIMI | 4-Methylimidazole      |  6 |         0 |          0 |             0 |       — |        — |      — |
| ACPH  | Acetophenone           |  9 |         1 |          2 |             2 |  0.0217 |   0.0028 | 0.0142 |
| ANIL  | Aniline                |  7 |         0 |          0 |             0 |       — |        — |      — |
| BEAL  | Benzaldehyde           |  8 |         0 |          2 |             2 |       — |   0.0012 | 0.0068 |
| BRA   | 4-Bromoanisole         |  9 |         1 |          2 |             2 |  0.0544 |   0.0432 | 0.0311 |
| BRBZ  | Bromobenzene           |  7 |         0 |          0 |             0 |       — |        — |      — |
| BZDOL | 1,3-Benzenediol (Resor |  8 |         2 |          0 |             0 |  0.0317 |        — |      — |
| BZNI  | Benzonitrile           |  8 |         1 |          2 |             2 |  0.0259 |   0.0011 | 0.0049 |
| BZQU  | 1,4-Benzoquinone       |  8 |         0 |          2 |             2 |       — |   0.0044 | 0.0047 |
| BZTF  | Benzotrifluoride       | 10 |         1 |          2 |             2 |  0.0350 |   0.0011 | 0.0057 |
| CLBZ  | Chlorobenzene          |  7 |         0 |          0 |             0 |       — |        — |      — |
| CLPR  | Chlorpropham           | 14 |         3 |          3 |             4 |  0.0552 |   0.0416 | 0.1196 |
| CLTL  | 2-Chlorotoluene        |  8 |         1 |          2 |             2 |  0.0421 |   0.0033 | 0.0023 |
| CUME  | Cumene                 |  9 |         1 |          2 |             2 |  0.0392 |   0.0208 | 0.0085 |
| DBRBZ | 1,2-Dibromobenzene     |  8 |         1 |          2 |             2 |  0.0340 |   0.0034 | 0.0026 |
| DCLBZ | 1,2-Dichlorobenzene    |  8 |         1 |          2 |             2 |  0.0408 |   0.0039 | 0.0028 |
| DMAN  | N,N-Dimethylaniline    |  9 |         1 |          2 |             2 |  0.0325 |   0.0012 | 0.0073 |
| DMBZQ | 2,5-Dimethyl-1,4-benzo | 10 |         0 |          2 |             2 |       — |   0.0058 | 0.0024 |
| EBEN  | Ethylbenzene           |  8 |         1 |          2 |             2 |  0.0153 |   0.0059 | 0.0208 |
| IOBZ  | Iodobenzene            |  7 |         2 |          0 |             0 |  0.0449 |        — |      — |
| IOPHE | 2-Iodophenol           |  8 |         4 |          2 |             2 |  0.0433 |   0.0060 | 0.0031 |
| MBZOA | Methyl benzoate        | 10 |         0 |          3 |             4 |       — |   0.0007 | 0.0045 |
| MESI  | Mesitylene             |  9 |         2 |          0 |             0 |  0.0440 |        — |      — |
| MXYLE | m-Xylene               |  8 |         1 |          0 |             0 |  0.0456 |        — |      — |
| NIBZ  | Nitrobenzene           |  9 |         0 |          2 |             2 |       — |   0.0043 | 0.0053 |
| OMA   | 2-Methylanisole        |  9 |         1 |          2 |             2 |  0.0279 |   0.0147 | 0.0145 |
| OXYLE | o-Xylene               |  8 |         1 |          2 |             2 |  0.0233 |   0.0033 | 0.0032 |
| PBEN  | Propylbenzene          |  9 |         1 |          2 |             2 |  0.0256 |   0.0057 | 0.0519 |
| PBZOA | Propyl benzoate        | 12 |         3 |          4 |             5 |  0.0404 |   0.0340 | 0.1430 |
| PCRE  | p-Cresol               |  8 |         3 |          2 |             2 |  0.0465 |   0.0086 | 0.0017 |
| PCYM  | p-Cymene               | 10 |         2 |          2 |             2 |  0.0420 |   0.0141 | 0.0039 |
| PHEN  | Phenol                 |  7 |         2 |          0 |             0 |  0.0394 |        — |      — |
| PXYLE | p-Xylene               |  8 |         1 |          2 |             2 |  0.0458 |   0.0021 | 0.0022 |
| STYR  | Styrene                |  8 |         1 |          2 |             2 |  0.0480 |   0.0011 | 0.0039 |
| TCLBZ | 1,2,4-Trichlorobenzene |  9 |         0 |          2 |             2 |       — |   0.0054 | 0.0026 |
| THPH  | Thiophenol             |  7 |         2 |          0 |             0 |  0.0326 |        — |      — |
| TOLU  | Toluene                |  7 |         0 |          0 |             0 |       — |        — |      — |
| XBZ   | Anisole                |  8 |         1 |          2 |             2 |  0.0382 |   0.0515 | 0.0627 |
| ANTH  | Anthracene             | 14 |         0 |         12 |            14 |       — |   0.0011 | 0.0147 |
| BZIM  | Benzimidazole          |  9 |         0 |          1 |             1 |       — |   0.0050 | 0.0123 |
| BZTA  | Benzothiazole          |  9 |         0 |          1 |             1 |       — |   0.0057 | 0.0064 |
| BZTH  | Benzothiophene         |  9 |         0 |          1 |             1 |       — |   0.0046 | 0.0058 |
| CAFF  | Caffeine               | 14 |         1 |          9 |            13 |  0.0255 |   0.0014 | 0.0049 |
| CNAP  | 1-Chloronaphthalene    | 11 |         0 |          6 |             6 |       — |   0.0011 | 0.0018 |
| INDA  | Indazole               |  9 |         0 |          1 |             1 |       — |   0.0063 | 0.0054 |
| INDO  | Indole                 |  9 |         0 |          1 |             1 |       — |   0.0061 | 0.0072 |
| MIND  | 3-Methylindole (Skatol | 10 |         0 |          4 |             8 |       — |   0.0010 | 0.0093 |
| MINDA | 1-Methylindazole       | 10 |         0 |          4 |             8 |       — |   0.0014 | 0.0137 |
| MNAP  | 1-Methylnaphthalene    | 11 |         1 |          6 |             6 |  0.0060 |   0.0007 | 0.0019 |
| NAPH  | Naphthalene            | 10 |         0 |          4 |             8 |       — |   0.0224 | 0.0540 |
| NAPY  | 1,5-Naphthyridine      | 10 |         0 |          4 |             8 |       — |   0.0418 | 0.0485 |
| NDMBI | N-DMBI                 | 20 |         5 |         12 |            18 |  0.0145 |   0.0029 | 0.0103 |
| QUIN  | Quinoline              | 10 |         0 |          4 |             8 |       — |   0.0585 | 0.1162 |
| TECE  | Tetracene              | 18 |         0 |         18 |            22 |       — |   0.0013 | 0.0272 |
| THPY  | Thieno[2,3-c]pyridine  |  9 |         0 |          2 |             2 |       — |   0.0054 | 0.0029 |
| XNAPH | 1-Methoxynaphthalene   | 12 |         1 |          6 |            12 |  0.0691 |   0.0321 | 0.0846 |
