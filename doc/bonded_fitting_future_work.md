# Bonded CG Fitting — Future Work & Known Issues

Notes from debugging cyclic bonded fitting on `LIB` (`local/systems/LIB/fitting.log`) and auditing `smartini/lpmath.py`, `pipeline/6_cgmd_upd.py`, and `pipeline/4_boltz_inv.py`.

## Future Work Improvements

1. **Staged fitting (bonds/angles first, then dihedrals)**
   - Run Cycle 1 with `focus_group="bond+angle"` (or lock bonds/angles once their mean W₁ is `< 0.035`), then turn on dihedrals once the scaffold geometry is settled.
   - Prevents early dihedral updates from fighting moving bond lengths and bending angles.

2. **Coordinate-descent / worst-subset dihedral updates**
   - Instead of refitting all ~34 dihedrals simultaneously, update only the top-K worst (or mutually non-overlapping) dihedrals per step — specifically avoiding updating two torsions that share the same central bond `(j, k)` in the same step.
   - Eliminates direct torsion-torsion fighting (e.g. in `LIB`, `d(3, 5, 11, 15)` shares central bond `(5, 11)` with `d(9, 15, 5, 11)` and `d(10, 15, 5, 11)`).

3. **Adaptive / fewer bins for short CG runs**
   - With 2,001 frames (2 ns at 1 ps output), `nbins=120` dihedral bins is sparse (~17 samples/bin on average, noisy in tails).
   - Use `nbins=36` or `48` (7.5°–10° bins) during fitting to reduce sampling noise without requiring longer CG MD.

4. **Damp the potential change directly (not just `alpha`)**
   - In `_update_type9_terms` and `_update_type11_terms`, blend `U_new = (1 - beta) * U_old + beta * U_fit` or cap `max(|U_new - U_old|)` per step so sparse histogram bins cannot flip a torsion barrier in one shot.

5. **Slightly longer final evaluation / better initial guess**
   - Keep 2 ns for fast fitting cycles, and use a longer run (e.g. 20 ns `cg_md/prod/`) for final validation.
   - Check near-linear flanking angles (e.g. `LIB`'s `6-14-15` at `162.1°`) where CBT type-11 vs type-9 classification is unstable. Inspect the 3 worst torsions (`(9, 15, 5, 11)`, `(10, 15, 5, 11)`, `(3, 5, 11, 15)`) in `LIB.itp` to confirm whether they are bimodal or noisy-tail type-11 fits.

6. **Prune redundant overlapping dihedrals/angles on shared ring–ring bonds (`pipeline/3_gen_cg_topo.py`)**
   - In `FTA` and `DMBI`, 1D per-term W₁ is low (`0.022–0.033`), so each local coordinate looks well fitted, while the sum of redundant overlapping dihedrals/angles sharing the same ring–ring central bond stiffens the global hinge mode by `~0.6 Å` (e.g., `FTA` `dist(2–10)` has `std=0.022 nm` in CG vs `0.084 nm` in AA).
   - Pruning redundant dihedrals on shared central bonds in `3_gen_cg_topo.py` (or scaling down multi-dihedral groups sharing a central bond) would reduce global over-stiffening.

## Known Bugs / Numerical Issues (from Audit)

1. **`pot_density = np.exp(-U_expected / kT)` clipped at `min_prob = 1e-12` erases stiff dihedral potentials**
   - Locations: `pipeline/6_cgmd_upd.py` (`_update_type9_terms` and `_update_type11_terms`).
   - Both branches convert `U_expected` to `exp(-U / kT)` without subtracting `U.min()`, clip to `1e-12`, and take `-kT * log(pot_density)`.
   - Any barrier above `kT * ln(1e12) ≈ 68.9 kJ/mol` is clipped flat, and any type-11 potential with `U_min > 68.9 kJ/mol` underflows completely to a uniform density (wiping out `U_expected`).
   - Fix: use `pmf_pot = U_expected - np.min(U_expected)` directly.

2. **Half-bin angular shift (`1.5°` at `nbins=120`) on every update**
   - Locations: `pipeline/6_cgmd_upd.py` (`_update_type9_terms`, `_update_type11_terms`) and `smartini/lpmath.py` (`fit_type9_dihedral`).
   - Histograms use `bins = np.linspace(-180, 180, nbins + 1)` (bin centers `-178.5, -175.5, ...`), while `phi_centers` / `phi_grid` uses `np.linspace(-180, 180, nbins, endpoint=False)` (left edges `-180.0, -177.0, ...`).
   - Fix: use `0.5 * (bins[:-1] + bins[1:])` consistently (matching `fit_type11_dihedral`).

3. **Broken least-squares weights in dihedral updates**
   - Locations: `pipeline/6_cgmd_upd.py` (`_update_type9_terms`, `_update_type11_terms`).
   - Multi-term type-9 uses `density_power = 0.0` (uniform weight including empty/tail bins).
   - Single-term type-9 (`aa_density ** 1.0`) and type-11 (`aa_density ** 0.20`) ignore spurious CG-only peaks where `aa_density ≈ 0`.
   - Fix: weight by `np.maximum(aa_density, cg_density) ** 0.25`.

4. **Type-11 `k_phi` unclipped & `sin³θ₁ sin³θ₂` mismatch**
   - Locations: `pipeline/6_cgmd_upd.py` (`_update_type11_terms`) and `pipeline/4_boltz_inv.py`.
   - In `6_cgmd_upd.py`, `np.clip(k_phi_new, dihedral_k_lower, dihedral_k_upper)` is inside `if CFG.scale_by_sin3_for_type11:`, so it is skipped when that flag is `False`.
   - In `4_boltz_inv.py`, `kphi /= max(sin³θ₁ sin³θ₂, 0.1)` is applied unconditionally, ignoring `CFG.scale_by_sin3_for_type11`.

5. **Type-11 (CBT) symmetry**
   - Location: `smartini/lpmath.py` (`_eval_type11_potential`).
   - Because CBT is a polynomial in `cos(phi)`, `U(-phi) == U(+phi)` and it cannot represent asymmetric/chiral torsions without introducing a mirror well.

6. **Minor cleanup / dead code**
   - `pipeline/6_cgmd_upd.py`: `_save_pmf_plot(...)` writes PNGs to `tmp/png/` on every step even without `plot`, followed by unreachable dead code.
   - `smartini/lpmath.py`: `fit_type9_dihedral` accepts `fc_scale` but does not apply it.
   - `pipeline/6_cgmd_upd.py`: `_angle_stats_jacobian` computes Jacobian-corrected intermediates and then overwrites `mu, sigma` with raw `np.average(values), np.std(values)`.
