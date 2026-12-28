# SMartini Bead-Assignment Error Attribution Report

- **Generated:** 2026-12-27 18:19
- **Sources:** `mad` (n=83), `test_set` (n=99), `test_set_1` (n=85), `test_set_2` (n=12), `test_set_3` (n=1), `test_set_4` (n=1), `test_set_5` (n=22) — total **303** molecules, **1716** assigned beads
- **Sign convention:** `err = ΔG_calc - ΔG_exp` (`+` = too lipophilic, `-` = too hydrophilic)
- **Attribution model:** Ridge regression (`α = 2.0`) with molecule-level bootstrap 95% CIs

## 1. Whole-Molecule Additivity Decomposition

Comparing simulated CG transfer free energy (`ΔG_FE`) against the additive sum of tabulated Martini 3 single-bead values (`ΔG_add = Σ ΔG_M3(b)`) separates **bead-type assignment error** from **3D / non-additive Martini 3 effects** (ring packing, steric shielding, bonded constraints).

| Comparison | n | R² | MAE (kJ/mol) | RMSE (kJ/mol) | Bias (kJ/mol) |
|---|---:|---:|---:|---:|---:|
| `ΔG_FE` vs. `ΔG_exp` (full MD) | 303 | 0.689 | 4.09 | 5.91 | +0.46 |
| `ΔG_add` vs. `ΔG_exp` (bead-sum proxy) | 303 | 0.667 | 5.24 | 7.52 | +2.04 |
| `ΔG_add` vs. `ΔG_FE` (non-additivity) | 303 | 0.955 | 2.72 | 3.93 | +1.58 |

## 2. Top Biased Martini 3 Bead Types (n_occ ≥ 3)

| Bead Type | Occ | Mols | Ridge δ (kJ/mol/bead) | 95% Bootstrap CI | Mean Mol Err | Mean |Err| | Top Fragments |
|---|---:|---:|---:|---|---:|---:|---|
| `TN5` | 9 | 9 | -3.78 | [-6.65, -0.72] | -3.56 | 4.52 | `CN(6), C=N(3)` |
| `TN6d` | 10 | 9 | -3.38 | [-4.89, -2.04] | -3.23 | 3.23 | `CN(8), C=N(2)` |
| `TC4` | 55 | 49 | +2.97 | [+1.66, +4.30] | +2.99 | 4.23 | `CC(46), C=C(8), C=S(1)` |
| `N6d` | 4 | 4 | -2.68 | [-4.24, +0.00] | -1.07 | 2.01 | `C=C(C)O(3), CC(N)=O(1)` |
| `SX3` | 16 | 16 | -2.20 | [-4.70, +0.62] | -3.38 | 4.49 | `C=CCl(13), C=CF(2), CCCl(1)` |
| `SP1a` | 11 | 10 | -2.12 | [-4.02, +0.65] | -1.60 | 4.92 | `O=S=O(6), C=CO(3), NNS(1)` |
| `TN1` | 13 | 13 | -2.09 | [-4.75, +0.49] | -2.92 | 4.66 | `CN(7), CO(6)` |
| `X4` | 16 | 16 | -2.02 | [-4.49, +0.25] | -1.53 | 4.58 | `FC(F)F(11), ClC(Cl)Cl(3), C=C(C)I(1)` |
| `SC4` | 6 | 6 | +2.01 | [-0.39, +4.31] | +2.40 | 3.05 | `CC=C(6)` |
| `SN3a` | 19 | 13 | -2.01 | [-3.67, +1.29] | -0.75 | 6.94 | `CCO(16), COC(3)` |
| `TC3` | 170 | 96 | +1.92 | [+1.21, +2.50] | +2.36 | 5.06 | `CC(170)` |
| `SP1d` | 18 | 15 | +1.92 | [-2.49, +3.94] | +0.13 | 6.26 | `N=CO(12), CCN(3), NCN(2)` |
| `C5` | 12 | 11 | -1.79 | [-3.54, +0.06] | -2.27 | 5.08 | `CC(C)C(12)` |
| `SP3a` | 3 | 3 | -1.65 | [-4.46, +1.52] | -1.41 | 3.08 | `NC=O(2), C=C=O(1)` |
| `TN3a` | 67 | 48 | -1.59 | [-2.65, -0.41] | -1.72 | 4.68 | `CO(66), O=S(1)` |
| `SC3` | 46 | 39 | +1.58 | [-0.34, +3.42] | +1.96 | 6.87 | `CCC(44), C1CC1(2)` |
| `TN6a` | 51 | 37 | -1.38 | [-2.84, +0.48] | -1.05 | 4.62 | `CN(51)` |
| `TP1` | 3 | 3 | -1.34 | [-3.01, +1.17] | -1.04 | 2.88 | `N=O(3)` |
| `SC5` | 53 | 49 | -1.32 | [-2.39, -0.21] | -0.22 | 2.84 | `CC=C(53)` |
| `TX2` | 16 | 9 | -1.22 | [-2.21, -0.52] | -2.81 | 2.86 | `CBr(16)` |

## 3. Top Biased `(Fragment SMILES -> Bead Type)` Pairs (n_occ ≥ 3)

| Fragment → Bead | Occ | Mols | Ridge δ (kJ/mol) | 95% CI | Mean Mol Err ± SD | Worst Molecules |
|---|---:|---:|---:|---|---:|---|
| `C=N -> TN5` | 3 | 3 | -5.79 | [-10.19, +0.00] | -7.58 ± 9.23 | SDF026(-17.8), SMI021(-5.3), SMI029(+0.3) |
| `C=C -> TC4` | 8 | 7 | +4.05 | [+0.78, +5.85] | +7.36 ± 7.25 | SDF008(+18.5), SMI036(+16.3), SMI013(+7.4) |
| `C=CO -> SN6d` | 6 | 6 | -3.77 | [-5.89, -0.20] | -2.95 ± 4.67 | SDF041(-8.5), SMI022(-6.1), SDF040(+4.3) |
| `CN -> TN6d` | 8 | 7 | -3.17 | [-4.65, -1.98] | -2.61 ± 1.25 | IMID(-4.9), SMI039(-3.1), 4MIMI(-2.9) |
| `CCN -> SN6d` | 10 | 10 | +3.06 | [+1.00, +4.79] | +2.98 ± 7.37 | SDF033(+20.1), SDF034(+9.8), SMI048(-4.6) |
| `C=CO -> SP1a` | 3 | 3 | -2.68 | [-3.88, +0.00] | -5.68 ± 2.54 | SDF041(-8.5), SDF032(-4.9), SDF040(-3.6) |
| `C=CCl -> SX3` | 13 | 13 | -2.66 | [-4.36, -0.10] | -4.47 ± 4.57 | SDF047(-16.1), SDF048(-8.7), SDF016(-8.2) |
| `CCN -> SN3` | 5 | 3 | -2.61 | [-4.79, +4.81] | +3.36 ± 14.27 | SMI045(+19.5), SMI041(-7.5), SMI043(-2.0) |
| `P=S -> TC6` | 3 | 2 | -2.54 | [-4.24, +0.08] | -11.24 ± 8.79 | SDF018(-17.5), SMI032(-5.0) |
| `N=CO -> SP1d` | 12 | 9 | +2.48 | [-3.02, +4.29] | +2.37 ± 12.57 | SMI046(+30.0), SMI036(+16.3), SMI037(-8.5) |
| `CO -> TN5a` | 19 | 17 | -2.45 | [-5.06, -0.78] | -2.61 ± 4.88 | SMI038(-15.4), SMI028(-8.8), SDF045(-7.6) |
| `OC=O -> SP2d` | 20 | 18 | +2.43 | [-0.13, +6.30] | +5.23 ± 10.73 | SMI046(+30.0), SDF007(+21.3), SDF033(+20.1) |
| `C=CBr -> SX2` | 4 | 4 | -2.40 | [-3.40, -0.37] | -4.04 ± 5.99 | SMI035(-10.7), SDF016(-5.2), BRA(-4.2) |
| `COC -> SN3a` | 3 | 3 | +2.27 | [+0.00, +4.52] | +8.79 ± 6.93 | SMI036(+16.3), SDF045(+7.5), SDF012(+2.6) |
| `CO -> TN1` | 6 | 6 | -2.22 | [-3.87, +0.20] | -5.16 ± 2.13 | SDF048(-8.7), SMI031(-6.7), SMI042(-4.4) |
| `CCO -> SN3a` | 16 | 11 | -2.19 | [-3.92, +0.42] | -3.05 ± 7.40 | SDF018(-17.5), SMI021(+10.9), SDF032(-8.3) |
| `CC -> TC4` | 46 | 41 | +2.19 | [+1.24, +3.16] | +2.12 ± 4.82 | SMI045(+19.5), SMI021(+10.9), SDF032(+10.3) |
| `C=C(C)O -> N6d` | 3 | 3 | -2.15 | [-3.32, +0.00] | -2.05 ± 1.18 | BZDOL(-3.1), SDF014(-2.3), SDF005(-0.8) |
| `NN -> TN5d` | 4 | 4 | -1.95 | [-5.97, +1.91] | -6.28 ± 7.78 | SDF047(-16.1), SDF031(-6.7), SMI021(-5.3) |
| `CN -> TN5` | 6 | 6 | -1.93 | [-3.02, +0.11] | -1.54 ± 3.74 | SDF016(-8.2), SMI045(+2.3), SMI029(-2.0) |
| `ClC(Cl)Cl -> X4` | 3 | 3 | -1.91 | [-4.85, +0.81] | -3.20 ± 3.54 | SMI032(-7.1), SDF019(-2.3), SDF019(-0.2) |
| `CC(C)C -> C5` | 12 | 11 | -1.79 | [-3.15, -0.05] | -2.27 ± 6.34 | SMI049(-13.6), SMI034(-8.9), SMI037(-8.5) |
| `CC -> TC3` | 170 | 96 | +1.74 | [+0.95, +2.28] | +2.36 ± 6.77 | SMI046(+30.0), SDF007(+21.3), SDF033(+20.1) |
| `CN -> TN5d` | 58 | 51 | +1.73 | [+0.59, +3.06] | +2.77 ± 8.35 | SMI046(+30.0), SDF007(+21.3), SMI045(+19.5) |
| `C=CN -> SN6d` | 5 | 5 | -1.70 | [-3.29, -0.20] | -4.66 ± 4.93 | SMI035(-10.7), SMI028(-8.8), CLPR(-3.8) |

## 4. SMartini vs. Martini 3 Expert Topologies (MAD Reference)

- **Matched MAD molecules:** 83
- **Same bead count:** 54/83 (65.1%)
- **Exact bead-type multiset match:** 11/83 (13.3%)
- **Additive bead-sum MAE vs. exp:** SMartini `2.22` kJ/mol vs. Expert `2.71` kJ/mol

| Category | SMartini | Martini 3 Expert |
|---|---:|---:|
| Class `P` | 4 | 3 |
| Class `N` | 63 | 61 |
| Class `C` | 227 | 225 |
| Class `X` | 16 | 16 |
| Size Tiny (`T`) | 257 | 230 |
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
