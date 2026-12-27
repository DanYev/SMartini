# SMartini Bead-Assignment Error Attribution Report

- **Generated:** 2026-12-27 16:47
- **Sources:** `mad` (n=81), `test_set` (n=91), `test_set_1` (n=84) — total **256** molecules, **1407** assigned beads
- **Sign convention:** `err = ΔG_calc - ΔG_exp` (`+` = too lipophilic, `-` = too hydrophilic)
- **Attribution model:** Ridge regression (`α = 2.0`) with molecule-level bootstrap 95% CIs

## 1. Whole-Molecule Additivity Decomposition

Comparing simulated CG transfer free energy (`ΔG_FE`) against the additive sum of tabulated Martini 3 single-bead values (`ΔG_add = Σ ΔG_M3(b)`) separates **bead-type assignment error** from **3D / non-additive Martini 3 effects** (ring packing, steric shielding, bonded constraints).

| Comparison | n | R² | MAE (kJ/mol) | RMSE (kJ/mol) | Bias (kJ/mol) |
|---|---:|---:|---:|---:|---:|
| `ΔG_FE` vs. `ΔG_exp` (full MD) | 256 | 0.725 | 3.93 | 5.64 | +0.63 |
| `ΔG_add` vs. `ΔG_exp` (bead-sum proxy) | 256 | 0.714 | 5.05 | 7.08 | +2.33 |
| `ΔG_add` vs. `ΔG_FE` (non-additivity) | 256 | 0.940 | 2.80 | 4.00 | +1.71 |

## 2. Top Biased Martini 3 Bead Types (n_occ ≥ 3)

| Bead Type | Occ | Mols | Ridge δ (kJ/mol/bead) | 95% Bootstrap CI | Mean Mol Err | Mean |Err| | Top Fragments |
|---|---:|---:|---:|---|---:|---:|---|
| `TN5` | 7 | 7 | -3.05 | [-6.38, +0.39] | -3.63 | 4.47 | `CN(5), C=N(2)` |
| `TC4` | 47 | 40 | +3.00 | [+1.48, +4.61] | +3.43 | 4.20 | `CC(41), C=C(6)` |
| `N6d` | 3 | 3 | -2.73 | [-4.75, +0.00] | -2.25 | 2.25 | `C=C(C)O(3)` |
| `SP3d` | 18 | 15 | -2.61 | [-4.94, +0.69] | -2.53 | 7.18 | `NC=O(15), N=CN(2), NCN(1)` |
| `TN6d` | 9 | 8 | -2.57 | [-4.12, -1.08] | -2.43 | 2.56 | `CN(9)` |
| `X4` | 10 | 10 | -2.53 | [-4.68, -0.22] | -3.37 | 4.79 | `FC(F)F(8), C=C(C)I(1), OC(F)(F)F(1)` |
| `SC4` | 14 | 14 | +2.25 | [+0.42, +3.82] | +3.38 | 3.56 | `C=CC(14)` |
| `SN4` | 3 | 3 | -2.15 | [-7.16, +4.05] | -5.62 | 11.79 | `CC#N(2), CN=N(1)` |
| `SN6a` | 3 | 3 | -2.06 | [-3.38, +0.00] | -3.38 | 3.56 | `COC(1), CCO(1), NCS(1)` |
| `TN3a` | 44 | 34 | -1.86 | [-3.37, -0.37] | -2.25 | 4.85 | `CO(43), O=S(1)` |
| `TC3` | 134 | 77 | +1.66 | [+0.88, +2.42] | +2.66 | 4.76 | `CC(134)` |
| `TN4` | 9 | 6 | -1.59 | [-3.18, +2.48] | +0.05 | 4.77 | `CN(9)` |
| `C5` | 8 | 7 | +1.54 | [-1.51, +4.61] | +1.83 | 6.81 | `CC(C)C(8)` |
| `SP1d` | 12 | 12 | -1.43 | [-4.23, +1.67] | -1.15 | 4.81 | `N=CO(5), NCN(2), CCN(2)` |
| `SN1` | 4 | 4 | +1.17 | [-1.36, +2.94] | +0.97 | 4.65 | `CNC(1), C=CO(1), CCN(1)` |
| `TN6a` | 42 | 29 | -1.12 | [-3.04, +0.84] | -0.79 | 4.24 | `CN(42)` |
| `TX1` | 11 | 9 | +1.11 | [-1.88, +2.64] | +0.53 | 3.83 | `CF(7), CI(4)` |
| `TX2` | 15 | 8 | -1.09 | [-2.10, -0.25] | -3.07 | 3.07 | `CBr(15)` |
| `SN5a` | 30 | 26 | -1.03 | [-2.44, +0.30] | -0.73 | 5.84 | `CC=O(23), C=CN(5), NCS(1)` |
| `SC5` | 37 | 33 | -1.01 | [-1.94, +0.08] | -1.06 | 2.65 | `CC=C(35), SCS(1), C=C-C(1)` |

## 3. Top Biased `(Fragment SMILES -> Bead Type)` Pairs (n_occ ≥ 3)

| Fragment → Bead | Occ | Mols | Ridge δ (kJ/mol) | 95% CI | Mean Mol Err ± SD | Worst Molecules |
|---|---:|---:|---:|---|---:|---|
| `C=C -> TC4` | 6 | 5 | +4.41 | [-0.51, +7.01] | +8.45 ± 9.93 | SDF008(+19.9), SMI036(+18.7), SDF002(+2.2) |
| `COC -> SN3a` | 3 | 3 | +4.15 | [+0.00, +5.98] | +10.11 ± 7.55 | SMI036(+18.7), SDF045(+7.3), SDF012(+4.4) |
| `CCN -> SN6d` | 6 | 6 | +3.11 | [-0.58, +5.85] | +3.52 ± 8.00 | SDF033(+16.1), SDF034(+10.2), SMI046(-4.4) |
| `CO -> TN5a` | 14 | 12 | -3.00 | [-5.70, -0.01] | -2.78 ± 7.29 | SMI038(-15.5), SDF049(-12.5), SDF045(-9.4) |
| `CN -> TN6d` | 9 | 8 | -2.63 | [-3.82, -1.42] | -2.43 ± 3.03 | SDF045(-9.4), SMI028(-2.5), SMI014(-2.5) |
| `P=S -> TC6` | 3 | 2 | -2.36 | [-5.55, +1.80] | -9.11 ± 9.21 | SDF018(-15.6), SMI032(-2.6) |
| `FC(F)F -> X4` | 8 | 8 | -2.23 | [-4.21, +0.20] | -3.35 ± 5.53 | SMI026(-10.4), SMI034(-10.0), SDF031(-7.1) |
| `CC -> TC4` | 41 | 35 | +2.20 | [+1.26, +3.15] | +2.71 ± 3.74 | SMI021(+10.0), SDF032(+9.5), SMI028(+9.3) |
| `C=C(C)O -> N6d` | 3 | 3 | -2.11 | [-3.57, +0.00] | -2.25 ± 0.39 | SDF005(-2.6), SDF014(-2.4), BZDOL(-1.8) |
| `CO -> TN3a` | 43 | 33 | -2.09 | [-3.22, -1.04] | -2.93 ± 5.53 | SMI033(-16.6), SDF023(-15.8), SMI041(+12.5) |
| `C=CC -> SC4` | 14 | 14 | +1.99 | [+0.24, +3.35] | +3.38 ± 3.08 | SMI028(+9.3), SDF013(+7.7), MESI(+6.4) |
| `CN -> TN4` | 9 | 6 | -1.87 | [-3.53, +1.80] | +0.05 ± 6.19 | SMI034(-10.0), SDF045(+7.3), SDF006(+4.8) |
| `O=CO -> SP2d` | 16 | 14 | +1.86 | [-0.65, +5.01] | +3.28 ± 7.62 | SDF007(+20.6), SDF033(+16.1), SDF034(+10.2) |
| `NN -> TN5d` | 3 | 3 | -1.85 | [-5.67, +2.09] | -6.41 ± 9.63 | SDF047(-15.7), SDF031(-7.1), SDF024(+3.5) |
| `C=CCl -> SX3` | 12 | 12 | -1.79 | [-3.46, +0.32] | -3.12 ± 4.52 | SDF047(-15.7), SDF048(-7.2), SDF015(-3.8) |
| `NO -> TP1d` | 4 | 2 | +1.66 | [-0.45, +3.37] | +14.58 ± 8.18 | SMI050(+20.4), SDF039(+8.8) |
| `C=CN -> SN6d` | 4 | 4 | -1.61 | [-3.21, +0.10] | -4.63 ± 3.10 | SMI035(-9.0), SMI015(-4.7), SMI025(-2.6) |
| `CCN -> SN3` | 4 | 2 | -1.47 | [-3.22, +1.02] | -1.11 ± 3.86 | SMI041(-3.8), SMI043(+1.6) |
| `CN -> TN5` | 5 | 5 | -1.45 | [-3.21, +0.42] | -2.26 ± 3.62 | SMI040(-8.4), SMI007(-2.2), SMI031(-1.4) |
| `CF -> TX1` | 7 | 5 | +1.44 | [-1.11, +2.49] | +2.02 ± 6.73 | SMI040(-8.4), SDF026(+7.2), SMI038(+7.0) |
| `CN -> TN1` | 10 | 8 | +1.43 | [-1.43, +2.66] | +1.56 ± 7.22 | SMI038(-15.5), SMI023(+7.1), CAFF(+7.1) |
| `C=CO -> SN6d` | 4 | 4 | -1.42 | [-3.25, +0.91] | -0.66 ± 5.44 | SDF041(-8.3), SDF040(+4.6), SDF027(+0.9) |
| `CO -> TN1` | 5 | 5 | -1.39 | [-2.90, +0.02] | -3.86 ± 2.05 | SDF048(-7.2), SDF015(-3.8), SDF021(-3.5) |
| `CN -> TN6a` | 42 | 29 | -1.35 | [-3.12, +0.52] | -0.79 ± 6.05 | SMI038(-15.5), SMI037(+13.3), SDF032(+11.5) |
| `CC -> TC3` | 134 | 77 | +1.30 | [+0.63, +2.08] | +2.66 ± 6.09 | SDF007(+20.6), SMI050(+20.4), SMI036(+18.7) |

## 4. SMartini vs. Martini 3 Expert Topologies (MAD Reference)

- **Matched MAD molecules:** 81
- **Same bead count:** 54/81 (66.7%)
- **Exact bead-type multiset match:** 11/81 (13.6%)
- **Additive bead-sum MAE vs. exp:** SMartini `2.26` kJ/mol vs. Expert `2.65` kJ/mol

| Category | SMartini | Martini 3 Expert |
|---|---:|---:|
| Class `P` | 4 | 3 |
| Class `N` | 61 | 60 |
| Class `C` | 218 | 215 |
| Class `X` | 16 | 16 |
| Size Tiny (`T`) | 246 | 221 |
| Size Small (`S`) | 48 | 69 |
| Size Regular (`R`) | 5 | 4 |

### Largest FE-Error Molecules with SMartini ≠ Expert Beads

| Mol ID | Name | FE Err (kJ/mol) | SMartini Beads | Expert Beads |
|---|---|---:|---|---|
| `CYPO` | Cyclopentanone | +7.57 | `TN5a TC3 TC3` | `SC3 TN6a` |
| `CAFF` | Caffeine | +7.12 | `TN1 TN5a TC5 TN6a TN1 TN1 TN5a` | `TN1 TP1a TN1 TP1a TC5 TN5a TN1` |
| `PYAZ` | Pyridazine | +7.07 | `TC5 TC5 TP2a` | `TN1a TC5 TC5` |
| `PIPER` | Piperidine | +6.45 | `TC3 TC3 TN5d` | `SN6d SC3` |
| `MESI` | Mesitylene | +6.39 | `TC4 SC4 C4` | `SC4 SC4 SC4` |
| `MNAP` | 1-Methylnaphthalene | +6.15 | `TC4 TC5 TC5 TC5 SC5` | `SC4 TC5 TC5 TC5 TC5` |
| `THP` | Tetrahydropyran | +5.20 | `TC3 TC3 TN5a` | `SN4a SC3` |
| `CYPOL` | Cyclopentanol | +4.18 | `TP1d TC3 TC3` | `SN6 SC3` |
| `BZNI` | Benzonitrile | +4.07 | `TN2 TC5 TC5 TC5` | `TN4a TC5 TC5 TC5` |
| `ENAPH` | 1-Ethylnaphthalene | +4.06 | `TC3 TC5 TC5 TC5 TC5 TC5` | `TC3 TC5e TC5 TC5e TC5 TC5` |
| `DMBZQ` | 2,5-Dimethyl-1,4-benzoquinone | +3.76 | `TC3 SN5a TC3 SN5a` | `TN6a SC4 SC4 TN6a` |
| `2MPYR` | 2-Methylpyridine | +3.57 | `TC4 TC5 SN5a` | `SC4 TN6a TC5` |
| `CHEXE` | Cyclohexene | +3.53 | `TC3 TC3 TC3` | `SC4 SC3` |
| `DIOX` | 1,4-Dioxane | +3.21 | `TN5a TN5a TC3` | `SN3a SN3a` |
| `ANIL` | Aniline | +3.15 | `TN5d TC5 SC5` | `SN6d TC5 TC5` |
