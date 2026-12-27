# SMartini Bead-Assignment Error Attribution Report

- **Generated:** 2026-12-27 00:25
- **Sources:** `mad` (n=82) — total **82** molecules, **305** assigned beads
- **Sign convention:** `err = ΔG_calc - ΔG_exp` (`+` = too lipophilic, `-` = too hydrophilic)
- **Attribution model:** Ridge regression (`α = 2.0`) with molecule-level bootstrap 95% CIs

## 1. Whole-Molecule Additivity Decomposition

Comparing simulated CG transfer free energy (`ΔG_FE`) against the additive sum of tabulated Martini 3 single-bead values (`ΔG_add = Σ ΔG_M3(b)`) separates **bead-type assignment error** from **3D / non-additive Martini 3 effects** (ring packing, steric shielding, bonded constraints).

| Comparison | n | R² | MAE (kJ/mol) | RMSE (kJ/mol) | Bias (kJ/mol) |
|---|---:|---:|---:|---:|---:|
| `ΔG_FE` vs. `ΔG_exp` (full MD) | 82 | 0.806 | 2.91 | 3.72 | +0.03 |
| `ΔG_add` vs. `ΔG_exp` (bead-sum proxy) | 82 | 0.832 | 3.12 | 3.91 | +0.42 |
| `ΔG_add` vs. `ΔG_FE` (non-additivity) | 82 | 0.967 | 1.44 | 1.89 | +0.39 |

## 2. Top Biased Martini 3 Bead Types (n_occ ≥ 3)

| Bead Type | Occ | Mols | Ridge δ (kJ/mol/bead) | 95% Bootstrap CI | Mean Mol Err | Mean |Err| | Top Fragments |
|---|---:|---:|---:|---|---:|---:|---|
| `TP2a` | 12 | 11 | -3.80 | [-5.85, -1.65] | -4.58 | 5.91 | `CO(11), NN(1)` |
| `TP2d` | 5 | 5 | -2.65 | [-3.47, -0.69] | -3.34 | 3.96 | `CO(5)` |
| `SN3` | 4 | 4 | -1.35 | [-2.89, +0.22] | -1.95 | 2.74 | `O=[N+][O-](4)` |
| `TN6d` | 4 | 3 | -1.34 | [-2.11, +0.09] | -1.51 | 2.56 | `CN(4)` |
| `TC4` | 20 | 17 | +1.32 | [+0.23, +2.13] | +0.99 | 2.38 | `CC(17), C=C(3)` |
| `TX2` | 3 | 2 | -1.30 | [-1.66, +0.00] | -2.62 | 2.62 | `CBr(3)` |
| `TC3` | 27 | 16 | +1.27 | [+0.47, +2.19] | +1.31 | 3.08 | `CC(27)` |
| `SN5a` | 5 | 4 | +0.65 | [-0.59, +1.48] | +2.17 | 2.81 | `CC=O(3), C=CN(1), NCS(1)` |
| `TN5d` | 3 | 3 | +0.55 | [-1.82, +2.28] | +1.18 | 4.81 | `CN(3)` |
| `TX3` | 7 | 5 | -0.49 | [-1.08, +1.08] | -0.25 | 1.90 | `CCl(7)` |
| `SC6` | 5 | 5 | +0.37 | [-0.68, +1.29] | +0.82 | 1.52 | `C=CS(3), CSC(1), CCS(1)` |
| `TN6a` | 8 | 7 | -0.31 | [-0.97, +0.66] | -0.28 | 1.60 | `CN(8)` |
| `C5` | 3 | 3 | +0.30 | [-0.52, +1.13] | +1.49 | 1.63 | `CC(C)C(3)` |
| `SC3` | 6 | 6 | -0.28 | [-1.32, +0.83] | -0.36 | 1.89 | `CCC(5), C1CC1(1)` |
| `TC5` | 148 | 62 | +0.14 | [-0.11, +0.37] | -0.30 | 2.90 | `C=C(148)` |
| `TN5a` | 8 | 6 | +0.12 | [-2.88, +2.52] | -0.04 | 6.37 | `C=O(8)` |
| `SN5d` | 3 | 3 | -0.08 | [-1.52, +1.64] | -0.40 | 2.92 | `C=CN(2), CNC(1)` |
| `SC5` | 13 | 13 | +0.08 | [-1.02, +0.99] | -0.01 | 2.19 | `CC=C(13)` |

## 3. Top Biased `(Fragment SMILES -> Bead Type)` Pairs (n_occ ≥ 3)

| Fragment → Bead | Occ | Mols | Ridge δ (kJ/mol) | 95% CI | Mean Mol Err ± SD | Worst Molecules |
|---|---:|---:|---:|---|---:|---|
| `CO -> TP2a` | 11 | 10 | -4.56 | [-6.55, -2.81] | -5.69 ± 2.74 | 4NIAN(-9.0), PBZOA(-7.4), XNAPH(-7.3) |
| `CO -> TP2d` | 5 | 5 | -2.64 | [-3.42, -0.78] | -3.34 ± 3.14 | BZDOL(-6.5), IOPHE(-5.7), PCRE(-3.2) |
| `C=C -> TC4` | 3 | 2 | +2.15 | [+0.00, +3.28] | +4.26 ± 3.59 | BZQU(+6.8), STYR(+1.7) |
| `CBr -> TX2` | 3 | 2 | -1.35 | [-1.72, +0.00] | -2.62 ± 0.66 | DBRBZ(-3.1), BRBZ(-2.1) |
| `CC -> TC3` | 27 | 16 | +1.32 | [+0.53, +2.36] | +1.31 ± 3.82 | CYPO(+8.6), PBZOA(-7.4), PIPER(+5.9) |
| `O=[N+][O-] -> SN3` | 4 | 4 | -1.18 | [-2.53, +0.22] | -1.95 ± 4.79 | 4NIAN(-9.0), 2NITL(+1.6), 2NIMX(-0.2) |
| `CN -> TN6d` | 4 | 3 | -1.07 | [-1.56, +0.15] | -1.51 ± 2.89 | IMID(-4.1), 4MIMI(-1.9), MIND(+1.6) |
| `CC=O -> SN5a` | 3 | 2 | +0.92 | [+0.00, +1.54] | +3.82 ± 1.10 | DMBZQ(+4.6), ACPH(+3.0) |
| `CC -> TC4` | 17 | 15 | +0.88 | [+0.08, +1.62] | +0.55 ± 2.61 | OMA(-5.7), OXYLE(+4.5), MXYLE(+3.3) |
| `CCC -> SC3` | 5 | 5 | -0.75 | [-1.50, +0.30] | -0.92 ± 2.81 | CLPR(-5.5), PCYM(+2.2), CYPE(-0.8) |
| `CN -> TN5d` | 3 | 3 | +0.51 | [-1.67, +2.21] | +1.18 ± 5.91 | PIPER(+5.9), CAFF(-5.5), ANIL(+3.1) |
| `CCl -> TX3` | 7 | 5 | -0.51 | [-1.06, +1.00] | -0.25 ± 2.51 | CNAP(+3.5), TCLBZ(-3.2), DCLBZ(-1.4) |
| `CC(C)C -> C5` | 3 | 3 | +0.47 | [-0.34, +1.25] | +1.49 ± 1.76 | MXYLE(+3.3), MESI(+1.4), 2NIMX(-0.2) |
| `CC=C -> SC5` | 13 | 13 | +0.30 | [-0.68, +1.05] | -0.01 ± 2.73 | OMA(-5.7), CNAP(+3.5), ANIL(+3.1) |
| `CN -> TN6a` | 8 | 7 | -0.26 | [-0.85, +0.63] | -0.28 ± 2.71 | CAFF(-5.5), 1MIMI(+3.7), PYMI(-0.7) |
| `C=C -> TC5` | 148 | 62 | +0.16 | [-0.06, +0.37] | -0.30 ± 3.72 | 4NIAN(-9.0), DMAN(+8.4), PBZOA(-7.4) |
| `C=O -> TN5a` | 8 | 6 | -0.06 | [-2.47, +2.55] | -0.04 ± 7.20 | CYPO(+8.6), PBZOA(-7.4), BZQU(+6.8) |
| `C=CS -> SC6` | 3 | 3 | -0.00 | [-1.01, +1.10] | +0.23 ± 1.93 | THIO(+2.4), BZTH(-1.3), THPY(-0.3) |

## 4. SMartini vs. Martini 3 Expert Topologies (MAD Reference)

- **Matched MAD molecules:** 82
- **Same bead count:** 54/82 (65.9%)
- **Exact bead-type multiset match:** 11/82 (13.4%)
- **Additive bead-sum MAE vs. exp:** SMartini `2.98` kJ/mol vs. Expert `2.71` kJ/mol

| Category | SMartini | Martini 3 Expert |
|---|---:|---:|
| Class `P` | 21 | 3 |
| Class `N` | 46 | 61 |
| Class `C` | 222 | 219 |
| Class `X` | 16 | 16 |
| Size Tiny (`T`) | 252 | 224 |
| Size Small (`S`) | 48 | 71 |
| Size Regular (`R`) | 5 | 4 |

### Largest FE-Error Molecules with SMartini ≠ Expert Beads

| Mol ID | Name | FE Err (kJ/mol) | SMartini Beads | Expert Beads |
|---|---|---:|---|---|
| `4NIAN` | 4-Nitroanisole | -9.02 | `TP2a TC5 TC5 TC5 SN3` | `SN3a TC5 TC5 SN2a` |
| `CYPO` | Cyclopentanone | +8.65 | `TN5a TC3 TC3` | `SC3 TN6a` |
| `PBZOA` | Propyl benzoate | -7.41 | `TC3 TP2a TN5a TC5 TC5 TC5` | `TC5 TC5 TC5 SN4a SC2` |
| `XNAPH` | 1-Methoxynaphthalene | -7.32 | `TP2a TC5 TC5 TC5 TC5 TC5` | `TN2a TC5e TC5 TC5e TC5 TC5` |
| `BRA` | 4-Bromoanisole | -7.06 | `TP2a TC5 SX2 TC5` | `SN2a TC5 TC5 TX2` |
| `BZQU` | 1,4-Benzoquinone | +6.80 | `TN5a TC4 TN5a TC4` | `TN6a TC5 TC5 TN6a` |
| `PYAZ` | Pyridazine | +6.53 | `TC5 TC5 TP2a` | `TN1a TC5 TC5` |
| `BZDOL` | 1,3-Benzenediol (Resorcinol) | -6.50 | `TP2d TC5 P3d` | `SN6 SN6 TC5` |
| `MBZOA` | Methyl benzoate | -6.37 | `TP2a TN5a TC5 TC5 TC5` | `N4a TC5 TC5 TC5` |
| `DXLA` | 1,3-Dioxolane | -6.01 | `TP2a SN6a` | `TC3 SN5a` |
| `PIPER` | Piperidine | +5.90 | `TC3 TC3 TN5d` | `SN6d SC3` |
| `OMA` | 2-Methylanisole | -5.75 | `TP2a TC5 SC5 TC4` | `SN2a TC4 TC5 TC5` |
| `IOPHE` | 2-Iodophenol | -5.68 | `TP2d TC5 TC5 TX1` | `X1 SN6 TC5` |
| `XBZ` | Anisole | -5.62 | `TP2a TC5 TC5 TC5` | `TN2a TC5 TC5 TC5` |
| `CLPR` | Chlorpropham | -5.51 | `SC3 SN6a SN6d TC5 SX3` | `SX3 TC5 TC5 SP2 SC2` |
