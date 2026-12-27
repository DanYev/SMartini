# SMartini Bead-Assignment Error Attribution Report

- **Generated:** 2026-12-27 16:18
- **Sources:** `mad` (n=81), `test_set` (n=91), `test_set_1` (n=84) — total **256** molecules, **1407** assigned beads
- **Sign convention:** `err = ΔG_calc - ΔG_exp` (`+` = too lipophilic, `-` = too hydrophilic)
- **Attribution model:** Ridge regression (`α = 2.0`) with molecule-level bootstrap 95% CIs

## 1. Whole-Molecule Additivity Decomposition

Comparing simulated CG transfer free energy (`ΔG_FE`) against the additive sum of tabulated Martini 3 single-bead values (`ΔG_add = Σ ΔG_M3(b)`) separates **bead-type assignment error** from **3D / non-additive Martini 3 effects** (ring packing, steric shielding, bonded constraints).

| Comparison | n | R² | MAE (kJ/mol) | RMSE (kJ/mol) | Bias (kJ/mol) |
|---|---:|---:|---:|---:|---:|
| `ΔG_FE` vs. `ΔG_exp` (full MD) | 256 | 0.688 | 4.28 | 6.12 | +0.32 |
| `ΔG_add` vs. `ΔG_exp` (bead-sum proxy) | 256 | 0.681 | 5.34 | 7.58 | +2.03 |
| `ΔG_add` vs. `ΔG_FE` (non-additivity) | 256 | 0.945 | 2.80 | 4.00 | +1.71 |

## 2. Top Biased Martini 3 Bead Types (n_occ ≥ 3)

| Bead Type | Occ | Mols | Ridge δ (kJ/mol/bead) | 95% Bootstrap CI | Mean Mol Err | Mean |Err| | Top Fragments |
|---|---:|---:|---:|---|---:|---:|---|
| `TP3d` | 4 | 4 | -5.06 | [-8.54, +0.30] | -11.09 | 11.09 | `NN(4)` |
| `SN2d` | 11 | 10 | +4.87 | [+2.36, +7.44] | +9.41 | 9.41 | `CNC(10), OP=O(1)` |
| `C2` | 8 | 7 | +4.45 | [+0.98, +7.45] | +6.52 | 8.36 | `CC(C)C(8)` |
| `P3d` | 4 | 4 | -4.02 | [-6.75, +0.00] | -6.48 | 6.48 | `C=C(C)O(3), CS(N)(=O)=O(1)` |
| `TC4` | 59 | 48 | +3.05 | [+1.72, +4.55] | +3.62 | 4.83 | `CC(40), C=C(17), C=S(2)` |
| `TN5` | 7 | 7 | -2.91 | [-6.02, +0.37] | -2.48 | 5.75 | `CN(4), C=N(3)` |
| `TN6d` | 20 | 19 | -2.83 | [-4.28, -1.57] | -3.08 | 3.20 | `CO(12), CN(8)` |
| `SN1` | 4 | 4 | -2.29 | [-6.19, +1.31] | -2.16 | 7.00 | `CNC(1), C=CO(1), CCN(1)` |
| `TP2d` | 31 | 18 | -2.10 | [-3.56, +0.00] | -0.56 | 7.28 | `CO(31)` |
| `SC4` | 3 | 3 | +1.93 | [+0.00, +3.59] | +0.59 | 1.34 | `CC=C(3)` |
| `P5d` | 6 | 6 | -1.90 | [-4.47, +0.86] | -3.92 | 5.22 | `NS(=O)=O(6)` |
| `TN3a` | 44 | 34 | -1.83 | [-3.55, -0.31] | -2.15 | 4.91 | `CO(43), O=S(1)` |
| `SP3d` | 15 | 14 | -1.70 | [-4.21, +1.39] | -1.57 | 6.20 | `NC=O(15)` |
| `SP1d` | 15 | 15 | -1.60 | [-3.98, +0.90] | -2.10 | 5.23 | `N=CO(6), C=CO(4), NCN(2)` |
| `X4` | 12 | 12 | -1.59 | [-3.54, +0.18] | -4.03 | 5.21 | `FC(F)F(8), ClC(Cl)Cl(2), C=C(C)I(1)` |
| `SP1a` | 11 | 10 | -1.59 | [-3.76, +0.86] | -1.62 | 4.24 | `O=S=O(6), C=CO(2), NNS(1)` |
| `TX1` | 11 | 9 | +1.58 | [-1.19, +2.90] | +0.66 | 3.70 | `CF(7), CI(4)` |
| `TC3` | 135 | 77 | +1.46 | [+0.72, +2.18] | +2.36 | 5.19 | `CC(135)` |
| `TN4` | 10 | 7 | -1.39 | [-2.89, +2.09] | -0.16 | 4.28 | `CN(10)` |
| `TN2` | 13 | 12 | -1.34 | [-3.55, +1.95] | -1.54 | 6.96 | `C#N(13)` |

## 3. Top Biased `(Fragment SMILES -> Bead Type)` Pairs (n_occ ≥ 3)

| Fragment → Bead | Occ | Mols | Ridge δ (kJ/mol) | 95% CI | Mean Mol Err ± SD | Worst Molecules |
|---|---:|---:|---:|---|---:|---|
| `C=C -> TC4` | 17 | 13 | +4.72 | [+2.01, +6.37] | +7.48 ± 6.37 | SDF008(+19.9), SMI036(+16.9), SMI041(+12.7) |
| `C=C(C)O -> P3d` | 3 | 3 | -4.64 | [-6.48, +0.00] | -7.62 ± 0.73 | SDF005(-8.4), BZDOL(-7.6), SDF014(-6.9) |
| `NN -> TP3d` | 4 | 4 | -4.49 | [-8.11, +0.01] | -11.09 ± 7.47 | SDF047(-20.7), SDF031(-12.1), SMI021(-8.8) |
| `CNC -> SN2d` | 10 | 9 | +4.44 | [+2.09, +7.02] | +9.34 ± 5.69 | SDF033(+22.4), SMI028(+13.5), SMI045(+9.4) |
| `CC(C)C -> C2` | 8 | 7 | +4.13 | [+0.47, +6.78] | +6.52 ± 7.41 | SDF032(+15.1), SDF027(+14.0), SDF037(+10.3) |
| `COC -> SN3a` | 3 | 3 | +4.10 | [+0.00, +5.75] | +9.51 ± 6.53 | SMI036(+16.9), SDF045(+7.3), SDF012(+4.4) |
| `C=N -> TN5` | 3 | 3 | -4.01 | [-8.08, +0.87] | -7.64 ± 9.19 | SDF026(-16.2), SMI021(-8.8), SMI029(+2.1) |
| `CCN -> SN6d` | 6 | 6 | +3.41 | [-0.34, +6.27] | +4.57 ± 10.11 | SDF033(+22.4), SDF034(+10.2), SMI046(-4.4) |
| `CO -> TN5a` | 14 | 12 | -3.03 | [-5.82, -0.11] | -3.42 ± 8.54 | SMI038(-20.9), SDF049(-12.5), SDF045(-11.7) |
| `P=S -> TC6` | 3 | 2 | -3.03 | [-6.30, +1.71] | -10.46 ± 11.12 | SDF018(-18.3), SMI032(-2.6) |
| `FC(F)F -> X4` | 8 | 8 | -2.56 | [-4.42, +0.02] | -4.03 ± 6.31 | SMI026(-13.1), SDF031(-12.1), SMI034(-6.4) |
| `NS(=O)=O -> P5d` | 6 | 6 | -2.40 | [-4.10, +0.21] | -3.92 ± 5.15 | SDF048(-10.7), SDF042(-7.0), SMI042(-6.7) |
| `CO -> TN6d` | 12 | 12 | -2.31 | [-4.16, -0.91] | -4.04 ± 3.33 | SMI010(-9.1), SDF005(-8.4), BZDOL(-7.6) |
| `CN -> TN6d` | 8 | 7 | -2.20 | [-3.22, -1.12] | -1.43 ± 1.16 | SMI028(-2.5), SMI014(-2.5), IMID(-2.1) |
| `C=CO -> SP1d` | 4 | 4 | -2.12 | [-3.94, +0.64] | -2.18 ± 5.35 | SDF041(-9.5), SDF040(+3.4), SDF027(-1.6) |
| `CC -> TC4` | 40 | 35 | +2.11 | [+1.07, +3.11] | +2.68 ± 4.51 | SMI028(+13.5), SMI021(+10.0), SDF032(+9.5) |
| `C=CCl -> SX3` | 12 | 12 | -2.10 | [-4.03, +0.35] | -3.98 ± 6.03 | SDF047(-20.7), SDF048(-10.7), SDF015(-3.8) |
| `CO -> TP2d` | 31 | 18 | -2.00 | [-3.23, -0.33] | -0.56 ± 9.30 | SMI038(-20.9), SMI036(+16.9), SMI041(+12.7) |
| `CO -> TN3a` | 43 | 33 | -1.97 | [-3.23, -0.80] | -2.82 ± 5.65 | SMI033(-19.9), SMI041(+12.7), SDF031(-12.1) |
| `OC=O -> SP2d` | 16 | 14 | +1.81 | [-0.52, +5.15] | +3.37 ± 9.37 | SDF033(+22.4), SDF007(+20.6), SDF048(-10.7) |
| `CCN -> SN3` | 4 | 2 | -1.74 | [-3.43, +0.89] | -6.51 ± 1.31 | SMI041(-7.4), SMI043(-5.6) |
| `CF -> TX1` | 7 | 5 | +1.57 | [-0.98, +2.71] | +2.78 ± 5.33 | SDF026(+7.2), SMI038(+7.0), SDF001(+5.4) |
| `CC=C -> SC4` | 3 | 3 | +1.56 | [+0.00, +2.79] | +0.59 ± 2.02 | SDF001(+2.9), SMI027(-0.9), SDF035(-0.2) |
| `N=CO -> SP1d` | 6 | 6 | +1.54 | [-2.05, +3.78] | +0.48 ± 8.77 | SMI036(+16.9), SMI041(-7.4), SMI024(-4.6) |
| `CN -> TN5` | 4 | 4 | -1.54 | [-2.92, +0.47] | +1.40 ± 5.38 | SMI045(+9.4), SMI007(-2.2), SMI031(-1.4) |

## 4. SMartini vs. Martini 3 Expert Topologies (MAD Reference)

- **Matched MAD molecules:** 81
- **Same bead count:** 54/81 (66.7%)
- **Exact bead-type multiset match:** 11/81 (13.6%)
- **Additive bead-sum MAE vs. exp:** SMartini `2.35` kJ/mol vs. Expert `2.65` kJ/mol

| Category | SMartini | Martini 3 Expert |
|---|---:|---:|
| Class `P` | 5 | 3 |
| Class `N` | 60 | 60 |
| Class `C` | 218 | 215 |
| Class `X` | 16 | 16 |
| Size Tiny (`T`) | 246 | 221 |
| Size Small (`S`) | 48 | 69 |
| Size Regular (`R`) | 5 | 4 |

### Largest FE-Error Molecules with SMartini ≠ Expert Beads

| Mol ID | Name | FE Err (kJ/mol) | SMartini Beads | Expert Beads |
|---|---|---:|---|---|
| `BZDOL` | 1,3-Benzenediol (Resorcinol) | -7.61 | `TN6d TC5 P3d` | `SN6 SN6 TC5` |
| `CYPO` | Cyclopentanone | +7.57 | `TN5a TC3 TC3` | `SC3 TN6a` |
| `PYAZ` | Pyridazine | +7.07 | `TC5 TC5 TP2a` | `TN1a TC5 TC5` |
| `PIPER` | Piperidine | +6.45 | `TC3 TC3 TN5d` | `SN6d SC3` |
| `MNAP` | 1-Methylnaphthalene | +6.15 | `TC4 TC5 TC5 TC5 SC5` | `SC4 TC5 TC5 TC5 TC5` |
| `BZQU` | 1,4-Benzoquinone | +5.64 | `TN5a TC4 TN5a TC4` | `TN6a TC5 TC5 TN6a` |
| `THP` | Tetrahydropyran | +5.20 | `TC3 TC3 TN5a` | `SN4a SC3` |
| `BZNI` | Benzonitrile | +4.07 | `TN2 TC5 TC5 TC5` | `TN4a TC5 TC5 TC5` |
| `ENAPH` | 1-Ethylnaphthalene | +4.06 | `TC3 TC5 TC5 TC5 TC5 TC5` | `TC3 TC5e TC5 TC5e TC5 TC5` |
| `DMBZQ` | 2,5-Dimethyl-1,4-benzoquinone | +3.76 | `TC3 SN5a TC3 SN5a` | `TN6a SC4 SC4 TN6a` |
| `2MPYR` | 2-Methylpyridine | +3.57 | `TC4 TC5 SN5a` | `SC4 TN6a TC5` |
| `CHEXE` | Cyclohexene | +3.53 | `TC3 TC3 TC3` | `SC4 SC3` |
| `DIOX` | 1,4-Dioxane | +3.21 | `TN5a TN5a TC3` | `SN3a SN3a` |
| `CAFF` | Caffeine | -3.18 | `TN5d TN5a TC5 TN6a TN1 TN4 TN5a` | `TN1 TP1a TN1 TP1a TC5 TN5a TN1` |
| `ANIL` | Aniline | +3.15 | `TN5d TC5 SC5` | `SN6d TC5 TC5` |
