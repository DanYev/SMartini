# SMartini Bead-Assignment Error Attribution Report

- **Generated:** 2026-12-27 18:42
- **Sources:** `mad` (n=82), `test_set` (n=99), `test_set_1` (n=85), `test_set_2` (n=96), `test_set_3` (n=92), `test_set_4` (n=94), `test_set_5` (n=92) — total **640** molecules, **4033** assigned beads
- **Sign convention:** `err = ΔG_calc - ΔG_exp` (`+` = too lipophilic, `-` = too hydrophilic)
- **Attribution model:** Ridge regression (`α = 2.0`) with molecule-level bootstrap 95% CIs

## 1. Whole-Molecule Additivity Decomposition

Comparing simulated CG transfer free energy (`ΔG_FE`) against the additive sum of tabulated Martini 3 single-bead values (`ΔG_add = Σ ΔG_M3(b)`) separates **bead-type assignment error** from **3D / non-additive Martini 3 effects** (ring packing, steric shielding, bonded constraints).

| Comparison | n | R² | MAE (kJ/mol) | RMSE (kJ/mol) | Bias (kJ/mol) |
|---|---:|---:|---:|---:|---:|
| `ΔG_FE` vs. `ΔG_exp` (full MD) | 640 | 0.655 | 4.58 | 6.43 | +0.10 |
| `ΔG_add` vs. `ΔG_exp` (bead-sum proxy) | 640 | 0.630 | 5.85 | 8.34 | +1.81 |
| `ΔG_add` vs. `ΔG_FE` (non-additivity) | 640 | 0.958 | 2.95 | 4.19 | +1.71 |

## 2. Top Biased Martini 3 Bead Types (n_occ ≥ 3)

| Bead Type | Occ | Mols | Ridge δ (kJ/mol/bead) | 95% Bootstrap CI | Mean Mol Err | Mean |Err| | Top Fragments |
|---|---:|---:|---:|---|---:|---:|---|
| `SP1` | 4 | 4 | -6.56 | [-8.85, -1.93] | -12.03 | 12.03 | `C-C=C(4)` |
| `SP4d` | 6 | 6 | -5.91 | [-9.22, -1.47] | -9.55 | 9.55 | `NC=N(6)` |
| `P2d` | 4 | 4 | -3.99 | [-5.26, -1.33] | -4.01 | 4.01 | `CC(C)O(3), CP(O)(O)=S(1)` |
| `TN5` | 21 | 20 | -3.89 | [-6.13, -1.55] | -3.26 | 5.66 | `CN(11), C=N(10)` |
| `TP1` | 15 | 14 | -3.77 | [-6.33, -1.57] | -4.62 | 6.35 | `N=O(15)` |
| `TP2d` | 4 | 4 | -3.47 | [-6.85, +0.55] | -6.70 | 7.88 | `NN(4)` |
| `SX1` | 3 | 2 | +3.28 | [+0.00, +5.87] | +6.38 | 6.38 | `C=CI(2), NCF(1)` |
| `SN3a` | 40 | 28 | -2.99 | [-4.34, -1.30] | -2.93 | 6.56 | `CCO(34), COC(6)` |
| `SX4` | 4 | 4 | -2.96 | [-6.88, +1.15] | -4.27 | 9.49 | `NCCl(2), OCF(1), CCF(1)` |
| `TC4` | 113 | 100 | +2.69 | [+1.72, +4.02] | +2.00 | 4.78 | `CC(94), C=C(16), C=S(3)` |
| `SP3a` | 7 | 7 | -2.50 | [-6.18, +1.71] | -1.00 | 6.64 | `NC=O(6), C=C=O(1)` |
| `SC3` | 111 | 97 | +2.42 | [+1.08, +3.70] | +2.40 | 6.02 | `CCC(108), C1CC1(3)` |
| `N6d` | 5 | 5 | -2.30 | [-3.71, -0.16] | -0.78 | 1.68 | `C=C(C)O(3), CC(C)N(1), CC(N)=O(1)` |
| `TN6a` | 113 | 79 | -2.29 | [-3.21, -1.32] | -2.93 | 5.72 | `CN(113)` |
| `TX1` | 28 | 26 | +2.21 | [+0.52, +4.18] | +3.69 | 5.48 | `CF(20), CI(8)` |
| `SN3` | 26 | 24 | -2.18 | [-4.39, +0.79] | -0.83 | 6.32 | `CCN(13), C=CN(5), O=[N+][O-](4)` |
| `TN6d` | 36 | 26 | -2.16 | [-3.55, -0.74] | -2.37 | 5.87 | `CN(30), C=N(6)` |
| `SP1d` | 36 | 29 | +2.13 | [-0.68, +4.17] | +1.96 | 7.23 | `N=CO(30), CCN(3), NCN(2)` |
| `SN4` | 5 | 5 | -1.86 | [-6.39, +2.52] | -2.88 | 6.95 | `CC#N(3), CC=N(1), CCO(1)` |
| `SN2` | 8 | 7 | -1.66 | [-3.92, +2.57] | -0.00 | 4.61 | `N=C=S(4), CN=C(3), N#CS(1)` |

## 3. Top Biased `(Fragment SMILES -> Bead Type)` Pairs (n_occ ≥ 3)

| Fragment → Bead | Occ | Mols | Ridge δ (kJ/mol) | 95% CI | Mean Mol Err ± SD | Worst Molecules |
|---|---:|---:|---:|---|---:|---|
| `C-C=C -> SP1` | 4 | 4 | -6.63 | [-9.05, -1.45] | -12.03 ± 2.44 | SDF026(-14.4), SMI020(-12.7), SDF018(-12.5) |
| `C=N -> TN5` | 10 | 9 | -4.93 | [-8.86, -1.21] | -7.60 ± 6.39 | SDF026(-17.8), SMI033(-15.4), SMI030(-11.9) |
| `NN -> TP2d` | 4 | 4 | -4.89 | [-8.83, +0.00] | -6.70 ± 8.30 | SMI023(-13.8), SMI034(-13.6), SMI005(+2.4) |
| `C=CO -> SP1a` | 7 | 6 | -4.16 | [-5.09, -2.45] | -9.05 ± 5.34 | SDF046(-16.2), SMI029(-15.0), SDF041(-8.5) |
| `CC(C)O -> P2d` | 3 | 3 | -4.07 | [-5.39, +0.00] | -4.19 ± 1.33 | SMI005(-5.1), SMI008(-4.8), SDF049(-2.7) |
| `CF -> TX1` | 20 | 19 | +4.01 | [+1.82, +6.25] | +5.59 ± 7.01 | SMI046(+23.0), SMI047(+19.5), SMI042(+12.5) |
| `N=C=S -> SN2` | 4 | 4 | -3.95 | [-4.94, -1.29] | -4.04 ± 1.97 | SDF024(-6.0), SDF012(-4.6), SDF016(-4.3) |
| `C=C -> TC4` | 16 | 15 | +3.92 | [+1.19, +5.72] | +6.32 ± 6.17 | SDF008(+18.5), SMI036(+16.3), SMI029(+14.5) |
| `C=N -> TN6d` | 6 | 6 | -3.73 | [-6.36, +0.25] | -6.27 ± 3.88 | SMI030(-11.9), SMI028(-8.8), SMI037(-7.5) |
| `C=CN -> SN6d` | 12 | 12 | -3.71 | [-5.74, -1.87] | -5.32 ± 4.60 | SMI023(-13.5), SMI035(-10.7), SDF037(-9.3) |
| `NC=N -> SP4d` | 6 | 6 | -3.68 | [-7.59, +1.22] | -9.55 ± 7.05 | SMI033(-19.6), SMI023(-13.5), SMI030(-11.9) |
| `CCCl -> SX3` | 4 | 3 | +3.64 | [-0.57, +5.15] | +3.77 ± 7.79 | SDF045(+12.6), SMI043(-2.0), SDF037(+0.7) |
| `N=O -> TP1` | 15 | 14 | -3.44 | [-6.04, -1.40] | -4.62 ± 7.07 | SMI040(-17.4), SDF044(-16.1), SDF005(-9.5) |
| `CCN -> SN3` | 13 | 11 | -3.42 | [-6.67, +0.92] | -2.54 ± 11.10 | SDF025(-20.1), SMI045(+19.5), SDF001(-13.6) |
| `C=CO -> SN6d` | 11 | 11 | -3.18 | [-6.10, -0.49] | -1.96 ± 6.79 | SMI042(+12.5), SMI014(-11.6), SDF041(-8.5) |
| `CCO -> SN3a` | 34 | 23 | -3.03 | [-4.58, -1.65] | -4.37 ± 6.40 | SDF018(-17.5), SDF046(-16.2), SMI029(-15.0) |
| `CCS -> SC6` | 3 | 3 | -2.98 | [-6.19, +0.34] | -3.14 ± 5.45 | SDF014(-8.8), SDF036(-2.6), THT(+2.0) |
| `C#C -> TC6` | 4 | 3 | +2.73 | [+0.00, +3.58] | +5.37 ± 0.48 | SDF004(+5.9), SMI003(+5.2), SMI031(+5.0) |
| `N=CO -> SP1d` | 30 | 23 | +2.69 | [-0.75, +4.57] | +3.31 ± 11.23 | SMI046(+30.0), SMI041(+28.0), SMI047(+19.5) |
| `CO -> TN5a` | 49 | 43 | -2.64 | [-4.05, -1.30] | -3.06 ± 7.12 | SMI040(-17.4), SDF044(-16.1), SMI038(-15.4) |
| `NCN -> SP2d` | 3 | 3 | -2.49 | [-6.44, +2.02] | -6.41 ± 10.93 | SDF012(-14.2), SMI042(-11.1), SMI015(+6.1) |
| `CN -> TN6a` | 113 | 79 | -2.42 | [-3.17, -1.64] | -2.93 ± 7.01 | SDF020(-22.2), SDF025(-20.1), SMI038(-15.4) |
| `C=S -> TC4` | 3 | 3 | -2.26 | [-5.12, +1.99] | -2.29 ± 8.90 | SMI004(+8.0), SDF028(-8.0), SMI040(-6.9) |
| `C=CN -> SN5d` | 4 | 4 | -2.16 | [-3.58, -0.45] | -2.40 ± 2.53 | SMI024(-6.2), INDO(-1.5), PYRR(-1.1) |
| `CCC -> SC3` | 108 | 94 | +2.16 | [+0.86, +3.35] | +2.38 ± 8.60 | SDF004(+30.1), SMI046(+30.0), SMI041(+28.0) |

## 4. SMartini vs. Martini 3 Expert Topologies (MAD Reference)

- **Matched MAD molecules:** 82
- **Same bead count:** 53/82 (64.6%)
- **Exact bead-type multiset match:** 11/82 (13.4%)
- **Additive bead-sum MAE vs. exp:** SMartini `2.25` kJ/mol vs. Expert `2.70` kJ/mol

| Category | SMartini | Martini 3 Expert |
|---|---:|---:|
| Class `P` | 4 | 3 |
| Class `N` | 62 | 60 |
| Class `C` | 224 | 222 |
| Class `X` | 16 | 16 |
| Size Tiny (`T`) | 253 | 226 |
| Size Small (`S`) | 48 | 71 |
| Size Regular (`R`) | 5 | 6 |

### Largest FE-Error Molecules with SMartini ≠ Expert Beads

| Mol ID | Name | FE Err (kJ/mol) | SMartini Beads | Expert Beads |
|---|---|---:|---|---|
| `CYPO` | Cyclopentanone | +7.94 | `TN5a TC3 TC3` | `SC3 TN6a` |
| `PYAZ` | Pyridazine | +7.48 | `TC5 TC5 TP2a` | `TN1a TC5 TC5` |
| `PIPER` | Piperidine | +6.48 | `TC3 TC3 TN5d` | `SN6d SC3` |
| `MBZOA` | Methyl benzoate | -5.45 | `TN3a TN5a TC5 TC5 TC5` | `N4a TC5 TC5 TC5` |
| `CHEXE` | Cyclohexene | +5.41 | `TC3 TC3 TC3` | `SC4 SC3` |
| `CYPOL` | Cyclopentanol | +5.14 | `TP1d TC3 TC3` | `SN6 SC3` |
| `IMID` | Imidazole | -4.91 | `TN6d SN5d` | `TN5a TN6d TC5` |
| `THP` | Tetrahydropyran | +4.45 | `TC3 TC3 TN5a` | `SN4a SC3` |
| `BRA` | 4-Bromoanisole | -4.16 | `TN3a TC5 SX2 TC5` | `SN2a TC5 TC5 TX2` |
| `PYLI` | Pyrrolidine | +4.10 | `TC3 SN6d` | `TN6d SC3` |
| `DMBZQ` | 2,5-Dimethyl-1,4-benzoquinone | +4.00 | `TC3 SN5a TC3 SN5a` | `TN6a SC4 SC4 TN6a` |
| `PYMI` | Pyrimidine | +3.94 | `TC5 TN6a TN6a` | `TN5a TN5a TC5` |
| `CLPR` | Chlorpropham | -3.78 | `SC3 SN4a SN6d TC5 SX3` | `SX3 TC5 TC5 SP2 SC2` |
| `2MPYR` | 2-Methylpyridine | +3.74 | `TC4 TC5 SN5a` | `SC4 TN6a TC5` |
| `BZNI` | Benzonitrile | +3.71 | `TN2 TC5 TC5 TC5` | `TN4a TC5 TC5 TC5` |
