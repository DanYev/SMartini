#!/usr/bin/env python
"""Step 4: Analyze water & octanol TI/BAR/MBAR free energies, compute logP, and plot.

Reads ``prod_dhdl.xvg`` across all lambda windows for each completed leg and
computes decoupling free energies (kJ/mol) with three estimators:
1. **TI**   : Trapezoidal thermodynamic integration of <dH/dlambda> with block-error propagation.
2. **BAR**  : Exact Bennett Acceptance Ratio across adjacent windows (plus optional ``gmx bar`` check).
3. **MBAR** : Exact Multistate Bennett Acceptance Ratio (Shirts & Chodera 2008) from the full
              reduced potential energy matrix u_kn (uses pymbar if installed, otherwise built-in
              exact SciPy/NumPy L-BFGS-B + asymptotic covariance solver).

Thermodynamic cycle (lambda=0 coupled -> lambda=1 ideal gas):
    dG_solv(solvent) = -dG_decouple(solvent)
    dG_W->O          = dG_solv(octanol) - dG_solv(water)
                     = dG_decouple(water) - dG_decouple(octanol)
    logP_calc        = -dG_W->O / (R * T * ln(10))

Outputs (in ``<work_dir>/``):
- ``fe_legs.csv``      : Per-molecule, per-solvent decoupling/solvation free energies (TI/BAR/MBAR)
- ``fe_summary.csv``   : Per-molecule dG_W->O, logP_calc (TI/BAR/MBAR), exp_logp, errors, metadata
- ``plots/logp_parity.png``          : Predicted vs. experimental logP parity plot with metrics
- ``plots/estimator_comparison.png`` : TI vs. BAR vs. MBAR consistency plot
- ``plots/error_by_size.png``        : logP error vs. heavy-atom / CG-bead count
- ``plots/dhdl_profiles/<MOL_ID>_dhdl.png`` : Per-molecule <dH/dlambda> curves (water & octanol)

Usage:
    conda activate smartini
    python metrics/free_energy/4_analyze_fe.py [--mols SMI006 ...] [--gmx-bar]
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import os
import re
import shutil
import subprocess as sp
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import optimize, stats
from scipy.special import logsumexp

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from reforge.cli import resolve_gmx_callable

from metrics.fe_config import (
    FEConfig,
    GAS_CONSTANT_KJ,
    _clean_mpi_env,
    load_config,
    load_test_set,
)

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s", force=True)
logger = logging.getLogger("fe.analyze")


# =============================================================================
# Parsing GROMACS dhdl.xvg
# =============================================================================

def parse_dhdl_xvg(xvg_path: Path, discard_ps: float = 0.0) -> dict[str, Any]:
    """Parse a GROMACS dhdl.xvg file into time, dH/dlambda columns, and deltaH columns."""
    legends: dict[int, str] = {}
    data_rows: list[list[float]] = []

    with open(xvg_path, "r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            if s.startswith("@"):
                m = re.match(r'@\s+s(\d+)\s+legend\s+"(.*)"', s)
                if m:
                    legends[int(m.group(1))] = m.group(2)
                continue
            parts = s.split()
            if legends and len(parts) != len(legends) + 1:
                continue
            try:
                vals = [float(x) for x in parts]
            except ValueError:
                continue
            if vals[0] >= discard_ps:
                data_rows.append(vals)

    if not data_rows:
        raise ValueError(f"No data samples >= {discard_ps} ps in {xvg_path}")

    arr = np.asarray(data_rows, dtype=np.float64)
    times = arr[:, 0]

    # Classify columns (s_idx corresponds to arr[:, s_idx + 1])
    dhdl_cols: dict[str, np.ndarray] = {}
    delta_h_cols: list[tuple[str, np.ndarray]] = []
    for s_idx in sorted(legends.keys()):
        leg = legends[s_idx]
        col = arr[:, s_idx + 1]
        leg_low = leg.lower()
        if "total energy" in leg_low or leg_low.startswith("pv"):
            continue
        if "dh/d" in leg_low:
            if "coul" in leg_low:
                dhdl_cols["coul"] = col
            elif "vdw" in leg_low:
                dhdl_cols["vdw"] = col
            else:
                dhdl_cols[leg] = col
        elif "to (" in leg_low or "to " in leg_low and ("h " in leg_low or "dh" in leg_low or "\\xd" in leg_low):
            delta_h_cols.append((leg, col))

    return {
        "times": times,
        "dhdl": dhdl_cols,
        "delta_h": delta_h_cols,
        "legends": legends,
    }


def _block_mean_se(x: np.ndarray, n_blocks: int = 5) -> tuple[float, float]:
    """Return (mean, block-averaged standard error) to account for autocorrelation."""
    x = np.asarray(x, dtype=np.float64)
    mean = float(np.mean(x))
    n = len(x)
    if n < 2:
        return mean, 0.0
    nb = min(n_blocks, n // 2) if n >= 4 else 1
    if nb < 2:
        return mean, float(np.std(x, ddof=1) / math.sqrt(n))
    trimmed = x[: (n // nb) * nb].reshape(nb, -1)
    block_means = trimmed.mean(axis=1)
    se = float(np.std(block_means, ddof=1) / math.sqrt(nb))
    return mean, se


def _stat_inefficiency(x: np.ndarray) -> float:
    """Estimate statistical inefficiency g >= 1 via initial positive autocorrelation."""
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    if n < 20:
        return 1.0
    dx = x - np.mean(x)
    var = float(np.dot(dx, dx) / n)
    if var < 1e-16:
        return 1.0
    max_lag = min(n // 4, 200)
    g = 1.0
    for lag in range(1, max_lag):
        c = float(np.dot(dx[:-lag], dx[lag:]) / ((n - lag) * var))
        if c <= 0.0:
            break
        g += 2.0 * (1.0 - lag / n) * c
    return max(1.0, g)


# =============================================================================
# Free Energy Estimators: TI, BAR, MBAR, and gmx bar
# =============================================================================

def compute_ti(
    parsed_states: list[dict[str, Any]],
    coul_lambdas: list[float],
    vdw_lambdas: list[float],
) -> dict[str, Any]:
    """Trapezoidal thermodynamic integration over active lambda coordinates."""
    k = len(parsed_states)
    total_dg = 0.0
    total_var = 0.0
    profiles: dict[str, dict[str, list[float]]] = {}

    for comp, lam_vec in [("coul", coul_lambdas), ("vdw", vdw_lambdas)]:
        lam = np.asarray(lam_vec, dtype=np.float64)
        if np.allclose(np.diff(lam), 0.0):
            continue
        means = np.zeros(k)
        ses = np.zeros(k)
        for i in range(k):
            if comp not in parsed_states[i]["dhdl"]:
                raise KeyError(
                    f"Component '{comp}' missing in dhdl.xvg for state {i}: "
                    f"available={list(parsed_states[i]['dhdl'].keys())}"
                )
            means[i], ses[i] = _block_mean_se(parsed_states[i]["dhdl"][comp])

        # Exact trapezoidal weights: w_0 = 0.5*dl_0, w_i = 0.5*(dl_{i-1}+dl_i), w_{k-1} = 0.5*dl_{k-2}
        dl = np.diff(lam)
        weights = np.zeros(k)
        weights[:-1] += 0.5 * dl
        weights[1:] += 0.5 * dl

        dg_comp = float(np.dot(weights, means))
        var_comp = float(np.dot(weights ** 2, ses ** 2))
        total_dg += dg_comp
        total_var += var_comp
        profiles[comp] = {
            "lambda": lam.tolist(),
            "mean": means.tolist(),
            "se": ses.tolist(),
        }

    return {
        "dg_kj": total_dg,
        "err_kj": math.sqrt(max(0.0, total_var)),
        "profiles": profiles,
    }


def _bar_pair(du_f: np.ndarray, du_r: np.ndarray) -> tuple[float, float]:
    """Solve exact Bennett Acceptance Ratio for reduced work arrays (in kBT).

    Returns (df_kbt, se_kbt) for state j relative to state i (f_j - f_i).
    """
    n_f = len(du_f)
    n_r = len(du_r)
    ln_ratio = math.log(n_f / n_r)

    def _residual(df: float) -> float:
        # sum_f 1/(1 + exp(du_f - df + ln(n_f/n_r))) = sum_r 1/(1 + exp(du_r + df - ln(n_f/n_r)))
        x_f = du_f - df + ln_ratio
        x_r = du_r + df - ln_ratio
        # Stable Fermi function via logaddexp
        lh = np.sum(np.exp(-np.logaddexp(0.0, x_f)))
        rh = np.sum(np.exp(-np.logaddexp(0.0, x_r)))
        return float(lh - rh)

    # Initial bracket from forward/reverse EXP averages
    f_fwd = float(-np.asarray(logsumexp(-du_f)) + math.log(n_f))
    f_rev = float(np.asarray(logsumexp(-du_r)) - math.log(n_r))
    lo = min(f_fwd, f_rev) - 20.0
    hi = max(f_fwd, f_rev) + 20.0
    while _residual(lo) > 0:
        lo -= 50.0
    while _residual(hi) < 0:
        hi += 50.0
    root_res: Any = optimize.brentq(_residual, lo, hi, xtol=1e-10, maxiter=200)
    df = float(root_res)

    # Exact Bennett (1976) variance, adjusted for autocorrelation inefficiency
    g_f = _stat_inefficiency(du_f)
    g_r = _stat_inefficiency(du_r)
    n_f_eff = max(1.0, n_f / g_f)
    n_r_eff = max(1.0, n_r / g_r)

    x_f = du_f - df + ln_ratio
    x_r = du_r + df - ln_ratio
    fermi_f = np.exp(-np.logaddexp(0.0, x_f))
    fermi_r = np.exp(-np.logaddexp(0.0, x_r))
    # Overlap denominator: <f_F(1-f_F)>_F + <f_R(1-f_R)>_R -> exact Bennett form:
    # var(df) = (1 / <f_F * (1-f_F)>? Actually Bennett Eq. 10:)
    # var = (1/N_eff_tot) * (1 / <f_F^2/...>) -> use exact Shirts & Chodera K=2 formula:
    denom = float(
        np.mean(fermi_f * (1.0 - fermi_f)) * (n_f_eff / (n_f_eff + n_r_eff))
        + np.mean(fermi_r * (1.0 - fermi_r)) * (n_r_eff / (n_f_eff + n_r_eff))
    )
    if denom > 1e-12:
        var = (1.0 / ((n_f_eff + n_r_eff) * denom)) - (1.0 / n_f_eff) - (1.0 / n_r_eff)
        # Note: above is exact when N_f_eff == N_r_eff; general formula via 2-state MBAR H:
        # Use exact general formula:
        s_ff = float(np.mean(fermi_f * (1.0 - fermi_f))) * n_f_eff
        s_rr = float(np.mean(fermi_r * (1.0 - fermi_r))) * n_r_eff
        h_val = s_ff + s_rr
        var = max(0.0, (1.0 / h_val) - (1.0 / n_f_eff) - (1.0 / n_r_eff)) if h_val > 1e-12 else 0.0
    else:
        var = 0.0
    return df, math.sqrt(var)


def compute_bar(parsed_states: list[dict[str, Any]], temperature: float) -> dict[str, Any]:
    """Compute BAR free energy across all adjacent lambda pairs from delta_H columns."""
    k = len(parsed_states)
    beta = 1.0 / (GAS_CONSTANT_KJ * temperature)
    total_df = 0.0
    total_var = 0.0
    pair_dfs: list[float] = []

    for i in range(k - 1):
        dh_i = parsed_states[i]["delta_h"]
        dh_j = parsed_states[i + 1]["delta_h"]
        if len(dh_i) != k or len(dh_j) != k:
            raise ValueError(
                f"Expected {k} delta_H columns (calc-lambda-neighbors=-1), "
                f"got {len(dh_i)} and {len(dh_j)}"
            )
        du_f = beta * dh_i[i + 1][1]
        du_r = beta * dh_j[i][1]
        df_ij, se_ij = _bar_pair(du_f, du_r)
        pair_dfs.append(df_ij / beta)
        total_df += df_ij
        total_var += se_ij ** 2

    return {
        "dg_kj": total_df / beta,
        "err_kj": math.sqrt(total_var) / beta,
        "pair_dg_kj": pair_dfs,
    }


def compute_mbar(parsed_states: list[dict[str, Any]], temperature: float) -> dict[str, Any]:
    """Compute MBAR free energy and asymptotic uncertainty from full u_kn matrix."""
    k = len(parsed_states)
    beta = 1.0 / (GAS_CONSTANT_KJ * temperature)

    # Subsample each state by its statistical inefficiency for accurate covariance
    u_blocks: list[np.ndarray] = []
    n_k_list: list[int] = []
    for i in range(k):
        dh_cols = parsed_states[i]["delta_h"]
        if len(dh_cols) != k:
            raise ValueError(
                f"MBAR requires all {k} target states in dhdl.xvg (calc-lambda-neighbors=-1), "
                f"found {len(dh_cols)} in state {i}."
            )
        # Matrix of shape (K, N_i): row j is beta * (U_j - U_i)
        u_i = np.vstack([beta * dh_cols[j][1] for j in range(k)])
        # Estimate statistical inefficiency from dH/dlambda or neighbor deltaH
        probe = dh_cols[min(i + 1, k - 1)][1] if i < k - 1 else dh_cols[i - 1][1]
        g = _stat_inefficiency(probe)
        stride = max(1, int(round(g)))
        if u_i.shape[1] // stride >= 20:
            u_i = u_i[:, ::stride]
        u_blocks.append(u_i)
        n_k_list.append(u_i.shape[1])

    u_kn = np.hstack(u_blocks)  # (K, N_total)
    n_k = np.asarray(n_k_list, dtype=np.float64)

    # Use pymbar if installed; otherwise use built-in exact MBAR solver
    try:
        import pymbar  # type: ignore[import-not-found]

        mbar = pymbar.MBAR(u_kn, n_k)
        res = mbar.compute_free_energy_differences()
        dg_mat = res["Delta_f"] if isinstance(res, dict) else res[0]
        err_mat = res["dDelta_f"] if isinstance(res, dict) else res[1]
        return {
            "dg_kj": float(dg_mat[0, k - 1] / beta),
            "err_kj": float(err_mat[0, k - 1] / beta),
            "f_k_kj": (dg_mat[0, :] / beta).tolist(),
            "backend": "pymbar",
        }
    except ImportError:
        pass

    # Built-in exact convex MBAR objective minimization (Shirts & Chodera 2008)
    # Minimize L(f) = sum_n log(sum_k N_k exp(f_k - u_kn)) - sum_k N_k f_k, with f_0 = 0
    log_nk = np.log(n_k)

    def _obj_and_grad(f_free: np.ndarray) -> tuple[float, np.ndarray]:
        f = np.concatenate(([0.0], f_free))
        log_terms = (log_nk + f)[:, None] - u_kn  # (K, N)
        log_denom = np.asarray(logsumexp(log_terms, axis=0), dtype=np.float64)  # (N,)
        val = float(np.sum(log_denom) - np.dot(n_k, f))
        # Gradient wrt f_k: sum_n N_k * exp(f_k - u_kn - log_denom_n) - N_k
        log_p = log_terms - log_denom[None, :]
        grad_full = np.exp(np.asarray(logsumexp(log_p, axis=1), dtype=np.float64)) - n_k
        return val, grad_full[1:]

    # Initialize from BAR pairwise sum
    bar_res = compute_bar(parsed_states, temperature)
    f_init = np.cumsum(np.asarray(bar_res["pair_dg_kj"], dtype=np.float64) * beta)

    opt = optimize.minimize(
        _obj_and_grad,
        f_init,
        jac=True,
        method="L-BFGS-B",
        options={"ftol": 1e-15, "gtol": 1e-10, "maxiter": 1000},
    )
    f_hat = np.concatenate(([0.0], opt.x))

    # Exact asymptotic covariance matrix: Cov(f) = pinv(H) - diag(1/N_k)
    # where H = diag(N_k) - diag(N_k) (W^T W) diag(N_k) and W_{nk} = exp(f_k - u_kn) / sum_j N_j exp(f_j - u_jn)
    log_terms = (log_nk + f_hat)[:, None] - u_kn
    log_denom = np.asarray(logsumexp(log_terms, axis=0), dtype=np.float64)
    # P_{kn} = N_k W_{nk} = exp(log_terms - log_denom) -> shape (K, N)
    p_kn = np.exp(log_terms - log_denom[None, :])
    h_mat = np.diag(n_k) - p_kn @ p_kn.T
    cov = np.linalg.pinv(h_mat, rcond=1e-12) - np.diag(1.0 / n_k)
    diff_vec = np.zeros(k)
    diff_vec[0] = -1.0
    diff_vec[k - 1] = 1.0
    var_0_end = float(diff_vec @ cov @ diff_vec)
    err_0_end = math.sqrt(max(0.0, var_0_end))

    return {
        "dg_kj": float((f_hat[k - 1] - f_hat[0]) / beta),
        "err_kj": float(err_0_end / beta),
        "f_k_kj": (f_hat / beta).tolist(),
        "backend": "builtin_mbar",
    }


def run_gmx_bar(leg_dir: Path, n_states: int, discard_ps: float) -> tuple[float | None, float | None]:
    """Optionally cross-check BAR free energy using native ``gmx bar``."""
    exe = resolve_gmx_callable()
    if shutil.which(exe) is None:
        return None, None
    files = [str(leg_dir / f"lambda_{i:02d}" / "prod_dhdl.xvg") for i in range(n_states)]
    cmd = [
        exe, "bar",
        "-f", *files,
        "-b", f"{discard_ps:.2f}",
        "-o", str(leg_dir / "gmx_bar.xvg"),
        "-oi", str(leg_dir / "gmx_barint.xvg"),
    ]
    if Path(exe).name == "gmx_mpi":
        with _clean_mpi_env():
            proc = sp.run(cmd, capture_output=True, text=True)
    else:
        proc = sp.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        logger.warning("gmx bar failed in %s: %s", leg_dir, proc.stderr.strip()[:200])
        return None, None
    # Parse line like: "total   0.00 -  1.00,   DG 12.34 +/-  0.12"
    m = re.search(r"total\s+.*?DG\s+([+-]?\d+(?:\.\d+)?)\s+\+/-\s+([+-]?\d+(?:\.\d+)?)", proc.stdout)
    if not m:
        return None, None
    return float(m.group(1)), float(m.group(2))


# =============================================================================
# Plotting
# =============================================================================

def plot_dhdl_profile(
    mol_id: str,
    water_ti: dict[str, Any],
    octanol_ti: dict[str, Any],
    out_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 4.2), dpi=150)
    for label, ti_res, color, marker in [
        ("Water", water_ti, "#1f77b4", "o"),
        ("Octanol", octanol_ti, "#d95f02", "s"),
    ]:
        prof = ti_res["profiles"].get("vdw") or next(iter(ti_res["profiles"].values()))
        ax.errorbar(
            prof["lambda"],
            prof["mean"],
            yerr=prof["se"],
            label=f"{label} (dG_dec={ti_res['dg_kj']:.2f}±{ti_res['err_kj']:.2f} kJ/mol)",
            color=color,
            marker=marker,
            capsize=3,
            lw=1.6,
        )
    ax.axhline(0.0, color="gray", ls="--", lw=0.8)
    ax.set_xlabel(r"$\lambda_{\mathrm{vdW}}$ (0 = coupled, 1 = decoupled)")
    ax.set_ylabel(r"$\langle \partial H / \partial \lambda \rangle$ (kJ mol$^{-1}$)")
    ax.set_title(f"{mol_id}: Martini 3 Decoupling Profile")
    ax.legend(frameon=False, fontsize=9)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def plot_summary_figures(summary_rows: list[dict[str, Any]], plots_dir: Path) -> None:
    if not summary_rows:
        return
    plots_dir.mkdir(parents=True, exist_ok=True)

    exp = np.array([r["exp_dg_ow"] for r in summary_rows], dtype=float)
    mbar = np.array([r["dg_ow_mbar"] for r in summary_rows], dtype=float)
    mbar_err = np.array([r["dg_ow_mbar_err"] for r in summary_rows], dtype=float)
    bar = np.array([r["dg_ow_bar"] for r in summary_rows], dtype=float)
    ti = np.array([r["dg_ow_ti"] for r in summary_rows], dtype=float)
    ha = np.array([r["heavy_atoms"] for r in summary_rows], dtype=float)
    beads = np.array([r["n_beads"] for r in summary_rows], dtype=float)
    subsets = [r["subset"] for r in summary_rows]

    # 1. Parity plot (MBAR Octanol-Water ΔG vs Experimental ΔG in kJ/mol, Fig. 3B convention)
    fig, ax = plt.subplots(figsize=(6.2, 5.8), dpi=160)
    lo = min(float(np.min(exp)), float(np.min(mbar))) - 4.0
    hi = max(float(np.max(exp)), float(np.max(mbar))) + 4.0
    xs = np.linspace(lo, hi, 100)
    ax.plot(xs, xs, "k--", lw=1.2, label="y = x")
    ax.fill_between(xs, xs - 4.0, xs + 4.0, color="gray", alpha=0.14, label="±4 kJ/mol")

    palette = {"smiles_sized": "#7b68be", "sdf_random": "#e66101"}
    for sub in sorted(set(subsets)):
        mask = np.array([s == sub for s in subsets])
        ax.errorbar(
            exp[mask],
            mbar[mask],
            yerr=mbar_err[mask],
            fmt="o",
            ms=6,
            capsize=2.5,
            color=palette.get(sub, "#2ca02c"),
            label=f"{sub} (n={int(np.sum(mask))})",
            alpha=0.85,
        )

    diff = mbar - exp
    mae = float(np.mean(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    bias = float(np.mean(diff))
    if len(exp) >= 2 and np.std(exp) > 0 and np.std(mbar) > 0:
        r_p = float(np.asarray(stats.pearsonr(exp, mbar)[0]))
        r2 = r_p ** 2
        rho = float(np.asarray(stats.spearmanr(exp, mbar)[0]))
        stats_txt = f"n = {len(exp)}\nRMSE = {rmse:.2f} kJ/mol\nMAE = {mae:.2f} kJ/mol\nBias = {bias:+.2f} kJ/mol\nR² = {r2:.3f}\nρ = {rho:.3f}"
    else:
        stats_txt = f"n = {len(exp)}\nRMSE = {rmse:.2f} kJ/mol\nMAE = {mae:.2f} kJ/mol\nBias = {bias:+.2f} kJ/mol"

    ax.text(
        0.04, 0.96, stats_txt,
        transform=ax.transAxes, va="top", ha="left", fontsize=9.5,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#cccccc", alpha=0.9),
    )
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Experimental ΔG (kJ/mol)")
    ax.set_ylabel("SMartini ΔG (kJ/mol, MBAR)")
    ax.set_title("Octanol–Water Transfer Free Energy (ΔG_O→W): Calculated vs. Experimental")
    ax.legend(loc="lower right", frameon=True, fontsize=8.5)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(plots_dir / "fe_octanol_parity.png")
    plt.close(fig)

    # 2. Estimator consistency: TI & BAR vs MBAR (in kJ/mol)
    fig, ax = plt.subplots(figsize=(6.0, 5.2), dpi=160)
    lo2 = min(float(np.min(mbar)), float(np.min(bar)), float(np.min(ti))) - 2.0
    hi2 = max(float(np.max(mbar)), float(np.max(bar)), float(np.max(ti))) + 2.0
    ax.plot([lo2, hi2], [lo2, hi2], "k--", lw=1.0, label="Identity")
    ax.scatter(mbar, bar, s=42, alpha=0.85, label=f"BAR vs MBAR (MAE={np.mean(np.abs(bar-mbar)):.2f} kJ/mol)")
    ax.scatter(mbar, ti, s=42, marker="^", alpha=0.85, label=f"TI vs MBAR (MAE={np.mean(np.abs(ti-mbar)):.2f} kJ/mol)")
    ax.set_xlabel("ΔG_O→W (MBAR, kJ/mol)")
    ax.set_ylabel("ΔG_O→W (BAR / TI, kJ/mol)")
    ax.set_title("Free Energy Estimator Consistency (TI vs. BAR vs. MBAR)")
    ax.legend(frameon=True, fontsize=9)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(plots_dir / "estimator_comparison.png")
    plt.close(fig)

    # 3. Error vs molecular size (heavy atoms & CG beads)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3), dpi=160, sharey=True)
    axes[0].axhline(0.0, color="gray", ls="--", lw=0.9)
    axes[0].errorbar(ha, diff, yerr=mbar_err, fmt="o", capsize=2.5, color="#7b68be", alpha=0.85)
    axes[0].set_xlabel("Heavy Atom Count")
    axes[0].set_ylabel("ΔG Error (Calc − Exp, kJ/mol)")
    axes[0].set_title("Error vs. Heavy Atoms")
    axes[0].grid(alpha=0.25)

    axes[1].axhline(0.0, color="gray", ls="--", lw=0.9)
    axes[1].errorbar(beads, diff, yerr=mbar_err, fmt="s", capsize=2.5, color="#d95f02", alpha=0.85)
    axes[1].set_xlabel("CG Bead Count (Martini 3)")
    axes[1].set_title("Error vs. CG Beads")
    axes[1].grid(alpha=0.25)

    fig.suptitle("Martini 3 Octanol–Water ΔG Error Scaling with Molecular Size", y=1.02)
    fig.tight_layout()
    fig.savefig(plots_dir / "error_by_size.png", bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# Summary Tables & Markdown Report
# =============================================================================

def _calc_metrics(exp: np.ndarray, calc: np.ndarray) -> dict[str, float]:
    diff = calc - exp
    n = len(exp)
    mae = float(np.mean(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    bias = float(np.mean(diff))
    within_05 = 100.0 * float(np.mean(np.abs(diff) <= 0.5))
    within_10 = 100.0 * float(np.mean(np.abs(diff) <= 1.0))
    if n >= 2 and np.std(exp) > 0 and np.std(calc) > 0:
        r_p = float(np.asarray(stats.pearsonr(exp, calc)[0]))
        r2 = r_p ** 2
        rho = float(np.asarray(stats.spearmanr(exp, calc)[0]))
    else:
        r_p = float("nan")
        r2 = float("nan")
        rho = float("nan")
    return {
        "n": n,
        "rmse": rmse,
        "mae": mae,
        "bias": bias,
        "r2": r2,
        "r": r_p,
        "rho": rho,
        "within_05": within_05,
        "within_10": within_10,
    }


def _fmt_num(val: float, fmt: str = ".2f") -> str:
    if math.isnan(val):
        return "—"
    return format(val, fmt)


def _render_md_table(headers: list[str], rows: list[list[str]], align_right: set[int] | None = None) -> str:
    align_right = align_right or set()
    widths = [len(h) for h in headers]
    for r in rows:
        for i, cell in enumerate(r):
            widths[i] = max(widths[i], len(cell))

    def _fmt_row(r: list[str]) -> str:
        cells = []
        for i, cell in enumerate(r):
            cells.append(cell.rjust(widths[i]) if i in align_right else cell.ljust(widths[i]))
        return "| " + " | ".join(cells) + " |"

    sep = []
    for i, w in enumerate(widths):
        if i in align_right:
            sep.append("-" * max(2, w - 1) + ":")
        else:
            sep.append("-" * max(3, w))

    lines = [_fmt_row(headers), "| " + " | ".join(sep) + " |"]
    lines.extend(_fmt_row(r) for r in rows)
    return "\n".join(lines)


def build_report_markdown(summary_rows: list[dict[str, Any]], sort_by: str = "mol_id") -> str:
    """Build a clear Markdown comparison report (metrics + size breakdown + per-molecule table)."""
    rows = list(summary_rows)
    if sort_by == "abs_error":
        rows.sort(key=lambda r: abs(r["err_mbar_minus_exp"]), reverse=True)
    elif sort_by == "exp_logp":
        rows.sort(key=lambda r: r["exp_logp"])
    elif sort_by == "size":
        rows.sort(key=lambda r: (r["heavy_atoms"], r["mol_id"]))
    else:
        rows.sort(key=lambda r: r["mol_id"])

    exp_all = np.array([r["exp_dg_ow"] for r in rows], dtype=float)

    # 1. Estimator & subset metrics table (in kJ/mol for Octanol-Water ΔG_O->W)
    metric_headers = ["Group", "Estimator", "n", "RMSE (kJ/mol)", "MAE (kJ/mol)", "Bias (kJ/mol)", "R²", "r", "ρ", "≤2 kJ/mol", "≤4 kJ/mol"]
    metric_rows: list[list[str]] = []
    subsets_present = sorted({r["subset"] for r in rows})
    groups: list[tuple[str, list[dict[str, Any]]]] = [("All", rows)]
    if len(subsets_present) > 1:
        for sub in subsets_present:
            groups.append((sub, [r for r in rows if r["subset"] == sub]))

    for grp_name, grp_rows in groups:
        exp_g = np.array([r["exp_dg_ow"] for r in grp_rows], dtype=float)
        for est_label, est_key in [("MBAR", "dg_ow_mbar"), ("BAR", "dg_ow_bar"), ("TI", "dg_ow_ti")]:
            calc_g = np.array([r[est_key] for r in grp_rows], dtype=float)
            m = _calc_metrics(exp_g, calc_g)
            diff_g = calc_g - exp_g
            w2 = 100.0 * float(np.mean(np.abs(diff_g) <= 2.0))
            w4 = 100.0 * float(np.mean(np.abs(diff_g) <= 4.0))
            metric_rows.append([
                grp_name,
                est_label,
                str(m["n"]),
                _fmt_num(m["rmse"]),
                _fmt_num(m["mae"]),
                _fmt_num(m["bias"], "+.2f"),
                _fmt_num(m["r2"], ".3f"),
                _fmt_num(m["r"], ".3f"),
                _fmt_num(m["rho"], ".3f"),
                f"{w2:.1f}%",
                f"{w4:.1f}%",
            ])

    # 2. Size-bin breakdown (MBAR, kJ/mol)
    bin_order = ["XS_5-8", "S_9-13", "M_14-19", "L_20-27", "XL_28-45"]
    seen_bins = [b for b in bin_order if any(r["size_bin"] == b for r in rows)]
    other_bins = sorted({r["size_bin"] for r in rows} - set(seen_bins))
    size_headers = ["Size Bin", "n", "Avg HA", "Avg Beads", "RMSE (kJ/mol)", "MAE (kJ/mol)", "Bias (kJ/mol)"]
    size_rows: list[list[str]] = []
    for bname in seen_bins + other_bins:
        brows = [r for r in rows if r["size_bin"] == bname]
        exp_b = np.array([r["exp_dg_ow"] for r in brows], dtype=float)
        calc_b = np.array([r["dg_ow_mbar"] for r in brows], dtype=float)
        m = _calc_metrics(exp_b, calc_b)
        size_rows.append([
            bname,
            str(m["n"]),
            f"{np.mean([r['heavy_atoms'] for r in brows]):.1f}",
            f"{np.mean([r['n_beads'] for r in brows]):.1f}",
            _fmt_num(m["rmse"]),
            _fmt_num(m["mae"]),
            _fmt_num(m["bias"], "+.2f"),
        ])

    # 3. Per-molecule comparison table (kJ/mol, Fig. 3B convention ΔG_O->W = +RT ln(10) logP)
    mol_headers = [
        "ID", "Name", "Subset", "HA", "Beads",
        "Exp ΔG (kJ/mol)", "MBAR ΔG", "BAR ΔG", "TI ΔG",
        "Err (MBAR-Exp)", "dG_solv(W)", "dG_solv(O)", "Exp logP",
    ]
    mol_table_rows: list[list[str]] = []
    for r in rows:
        name_short = (r.get("name") or "")[:22]
        mol_table_rows.append([
            r["mol_id"],
            name_short if name_short else "—",
            r["subset"],
            str(r["heavy_atoms"]),
            str(r["n_beads"]),
            f"{r['exp_dg_ow']:+.2f}",
            f"{r['dg_ow_mbar']:+.2f} ± {r['dg_ow_mbar_err']:.2f}",
            f"{r['dg_ow_bar']:+.2f} ± {r['dg_ow_bar_err']:.2f}",
            f"{r['dg_ow_ti']:+.2f} ± {r['dg_ow_ti_err']:.2f}",
            f"{r['err_dg_ow_mbar']:+.2f}",
            f"{r['dg_solv_water_mbar']:+.2f}",
            f"{r['dg_solv_octanol_mbar']:+.2f}",
            f"{r['exp_logp']:+.2f}",
        ])

    sections = [
        "# Martini 3 Octanol–Water Transfer Free Energy Report",
        "",
        f"Completed compounds: **{len(rows)}** | Experimental ΔG_O→W range: `{exp_all.min():.2f}` to `{exp_all.max():.2f}` kJ/mol",
        "",
        "## Overall Accuracy (Octanol–Water ΔG_O→W in kJ/mol)",
        "",
        _render_md_table(metric_headers, metric_rows, align_right={2, 3, 4, 5, 6, 7, 8, 9, 10}),
        "",
        "## Error Breakdown by Molecular Size (MBAR, kJ/mol)",
        "",
        _render_md_table(size_headers, size_rows, align_right={1, 2, 3, 4, 5, 6}),
        "",
        "## Per-Molecule Results (kJ/mol)",
        "",
        _render_md_table(mol_headers, mol_table_rows, align_right={3, 4, 5, 6, 7, 8, 9, 10, 11, 12}),
        "",
        "## Plots",
        "",
        "- `plots/fe_octanol_parity.png` — Predicted (MBAR) vs. Experimental Octanol–Water ΔG (kJ/mol)",
        "- `plots/metrics_overview.png` — SASA (A), Octanol–Water ΔG (B), and Bonded Wasserstein (C) via `plot_metrics.py`",
        "- `plots/estimator_comparison.png` — TI vs. BAR vs. MBAR consistency check (kJ/mol)",
        "- `plots/error_by_size.png` — Signed ΔG error vs. heavy atoms and CG beads",
        "- `plots/dhdl_profiles/<MOL_ID>_dhdl.png` — Per-molecule decoupling curves",
        "",
    ]
    return "\n".join(sections)


# =============================================================================
# Main Analysis Driver
# =============================================================================

def analyze_leg(
    mol_id: str,
    solvent: str,
    cfg: FEConfig,
    use_gmx_bar: bool = False,
) -> dict[str, Any] | None:
    leg_dir = cfg.molecules_dir / mol_id / "fe" / solvent
    meta_path = leg_dir / "fe_leg_meta.json"
    if not meta_path.exists():
        return None
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    n_states = int(meta["n_states"])
    temp = float(meta["temperature"])

    parsed: list[dict[str, Any]] = []
    for i in range(n_states):
        lam_dir = leg_dir / f"lambda_{i:02d}"
        xvg = lam_dir / "prod_dhdl.xvg"
        prod_gro = lam_dir / "prod.gro"
        if not xvg.exists() or not prod_gro.exists():
            logger.debug("[%s/%s] Incomplete: missing finished lambda_%02d", mol_id, solvent, i)
            return None
        parsed.append(parse_dhdl_xvg(xvg, discard_ps=cfg.discard_ps))

    ti = compute_ti(parsed, meta["coul_lambdas"], meta["vdw_lambdas"])
    bar = compute_bar(parsed, temp)
    mbar = compute_mbar(parsed, temp)
    gmx_bar_dg, gmx_bar_err = run_gmx_bar(leg_dir, n_states, cfg.discard_ps) if use_gmx_bar else (None, None)

    return {
        "mol_id": mol_id,
        "solvent": solvent,
        "temperature": temp,
        "n_beads": int(meta["n_solute_beads"]),
        "n_states": n_states,
        "dg_dec_ti": ti["dg_kj"],
        "err_dec_ti": ti["err_kj"],
        "dg_dec_bar": bar["dg_kj"],
        "err_dec_bar": bar["err_kj"],
        "dg_dec_mbar": mbar["dg_kj"],
        "err_dec_mbar": mbar["err_kj"],
        "dg_dec_gmx_bar": gmx_bar_dg,
        "err_dec_gmx_bar": gmx_bar_err,
        "mbar_backend": mbar["backend"],
        "ti_detail": ti,
    }


FE_CACHE_NAME = "fe_result.json"


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _fe_legs_mtime(mol_id: str, cfg: FEConfig) -> float | None:
    """Return max mtime across all completed water+octanol prod_dhdl.xvg files, or None if incomplete."""
    mtimes: list[float] = []
    for solvent in ("water", "octanol"):
        leg_dir = cfg.molecules_dir / mol_id / "fe" / solvent
        meta_path = leg_dir / "fe_leg_meta.json"
        if not meta_path.exists():
            return None
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            n_states = int(meta["n_states"])
        except Exception:
            return None
        if n_states <= 0:
            return None
        for idx in range(n_states):
            lam_dir = leg_dir / f"lambda_{idx:02d}"
            xvg = lam_dir / "prod_dhdl.xvg"
            gro = lam_dir / "prod.gro"
            if not (xvg.exists() and gro.exists()):
                return None
            mtimes.append(xvg.stat().st_mtime)
    return max(mtimes) if mtimes else None


def analyze_and_cache_molecule(
    row: dict[str, Any],
    cfg: FEConfig,
    use_gmx_bar: bool = False,
    plots_dir: Path | None = None,
    force: bool = False,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """Analyze water+octanol legs for one molecule with atomic ``fe_result.json`` caching."""
    mol_id = row["mol_id"]
    mol_dir = cfg.molecules_dir / mol_id
    cache_path = mol_dir / FE_CACHE_NAME

    src_mtime = _fe_legs_mtime(mol_id, cfg)
    if not force and src_mtime is not None and cache_path.exists():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            cached_mtime = float(cached.get("source_mtime", -1.0))
            has_gmx = all(leg.get("dg_dec_gmx_bar") is not None for leg in cached.get("legs", []))
            if abs(cached_mtime - src_mtime) < 1e-3 and (not use_gmx_bar or has_gmx):
                return cached.get("summary"), list(cached.get("legs", []))
        except Exception:
            pass

    w_res = analyze_leg(mol_id, "water", cfg, use_gmx_bar=use_gmx_bar)
    o_res = analyze_leg(mol_id, "octanol", cfg, use_gmx_bar=use_gmx_bar)

    legs: list[dict[str, Any]] = []
    for res in (w_res, o_res):
        if res is not None:
            legs.append({k: v for k, v in res.items() if k != "ti_detail"})

    if w_res is None or o_res is None:
        return None, legs

    temp = w_res["temperature"]
    rt_ln10 = GAS_CONSTANT_KJ * temp * math.log(10.0)
    exp_logp = float(row["exp_logp"])
    exp_dg_ow = exp_logp * rt_ln10

    # dG_W->O = dG_solv(O) - dG_solv(W) = dG_dec(W) - dG_dec(O)
    # dG_O->W = dG_solv(W) - dG_solv(O) = dG_dec(O) - dG_dec(W) = +RT ln(10) * logP_OW (Fig. 3B sign)
    entry: dict[str, Any] = {
        "mol_id": mol_id,
        "subset": row.get("subset", ""),
        "input_type": row.get("input_type", ""),
        "smiles": row.get("smiles", ""),
        "name": row.get("name", ""),
        "heavy_atoms": int(row["heavy_atoms"]),
        "n_beads": w_res["n_beads"],
        "size_bin": row.get("size_bin", ""),
        "exp_logp": exp_logp,
        "exp_dg_ow": round(exp_dg_ow, 4),
        "dg_solv_water_mbar": -w_res["dg_dec_mbar"],
        "dg_solv_water_err": w_res["err_dec_mbar"],
        "dg_solv_octanol_mbar": -o_res["dg_dec_mbar"],
        "dg_solv_octanol_err": o_res["err_dec_mbar"],
    }
    for est in ("ti", "bar", "mbar"):
        dg_wo = w_res[f"dg_dec_{est}"] - o_res[f"dg_dec_{est}"]
        dg_ow = -dg_wo
        err_wo = math.hypot(w_res[f"err_dec_{est}"], o_res[f"err_dec_{est}"])
        logp_calc = dg_ow / rt_ln10
        logp_err = err_wo / rt_ln10
        entry[f"dg_ow_{est}"] = round(dg_ow, 4)
        entry[f"dg_ow_{est}_err"] = round(err_wo, 4)
        entry[f"dg_wo_{est}"] = round(dg_wo, 4)
        entry[f"dg_wo_{est}_err"] = round(err_wo, 4)
        entry[f"logp_{est}"] = round(logp_calc, 4)
        entry[f"logp_{est}_err"] = round(logp_err, 4)

    entry["err_dg_ow_mbar"] = round(entry["dg_ow_mbar"] - exp_dg_ow, 4)
    entry["err_mbar_minus_exp"] = round(entry["logp_mbar"] - exp_logp, 4)

    if plots_dir is not None:
        plot_dhdl_profile(
            mol_id,
            w_res["ti_detail"],
            o_res["ti_detail"],
            plots_dir / "dhdl_profiles" / f"{mol_id}_dhdl.png",
        )

    cache_payload = {
        "mol_id": mol_id,
        "source_mtime": src_mtime if src_mtime is not None else 0.0,
        "summary": entry,
        "legs": legs,
    }
    _atomic_write_text(cache_path, json.dumps(cache_payload, indent=2) + "\n")

    logger.info(
        "[%s] exp=%.2f | MBAR=%.2f±%.2f | BAR=%.2f±%.2f | TI=%.2f±%.2f | dG_W->O=%.2f kJ/mol",
        mol_id,
        exp_logp,
        entry["logp_mbar"], entry["logp_mbar_err"],
        entry["logp_bar"], entry["logp_bar_err"],
        entry["logp_ti"], entry["logp_ti_err"],
        entry["dg_wo_mbar"],
    )
    return entry, legs


def write_fe_outputs(
    summary_rows: list[dict[str, Any]],
    leg_rows: list[dict[str, Any]],
    cfg: FEConfig,
    make_plots: bool = True,
    sort_by: str = "mol_id",
) -> str:
    cfg.results_dir.mkdir(parents=True, exist_ok=True)
    plots_dir = cfg.results_dir / "plots"

    if leg_rows:
        leg_csv = cfg.results_dir / "fe_legs.csv"
        tmp_leg = leg_csv.with_name(f".{leg_csv.name}.{os.getpid()}.tmp")
        with open(tmp_leg, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(leg_rows[0].keys()))
            writer.writeheader()
            writer.writerows(leg_rows)
        os.replace(tmp_leg, leg_csv)
        logger.info("Wrote leg results -> %s", leg_csv)

    report_md = ""
    if summary_rows:
        sum_csv = cfg.results_dir / "fe_summary.csv"
        tmp_sum = sum_csv.with_name(f".{sum_csv.name}.{os.getpid()}.tmp")
        with open(tmp_sum, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(summary_rows[0].keys()))
            writer.writeheader()
            writer.writerows(summary_rows)
        os.replace(tmp_sum, sum_csv)
        logger.info("Wrote summary results (%d mols) -> %s", len(summary_rows), sum_csv)

        if make_plots:
            plot_summary_figures(summary_rows, plots_dir)
            logger.info("Wrote plots -> %s", plots_dir)

        report_md = build_report_markdown(summary_rows, sort_by=sort_by)
        report_path = cfg.results_dir / "fe_report.md"
        _atomic_write_text(report_path, report_md)
        logger.info("Wrote comparison report -> %s", report_path)
    return report_md


def merge_cached_fe(
    cfg: FEConfig,
    subset: str | None = None,
    mol_ids: list[str] | None = None,
    make_plots: bool = False,
    sort_by: str = "mol_id",
) -> tuple[list[dict[str, Any]], str]:
    """Merge existing per-molecule ``fe_result.json`` files atomically into summary CSV/report."""
    manifest = load_test_set(cfg.set_csv, subset=subset, mol_ids=mol_ids)
    summary_rows: list[dict[str, Any]] = []
    leg_rows: list[dict[str, Any]] = []
    for m in manifest:
        cache_path = cfg.molecules_dir / m["mol_id"] / FE_CACHE_NAME
        if not cache_path.exists():
            continue
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if cached.get("summary"):
            summary_rows.append(cached["summary"])
        for leg in cached.get("legs", []):
            leg_rows.append(leg)

    if not summary_rows and not leg_rows:
        return [], ""

    report_md = write_fe_outputs(
        summary_rows, leg_rows, cfg, make_plots=make_plots, sort_by=sort_by,
    )
    return summary_rows, report_md


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze Martini 3 TI/BAR/MBAR logP results and plot.")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--subset", type=str, default=None, choices=["smiles_sized", "sdf_random"])
    parser.add_argument("--mols", nargs="+", default=None)
    parser.add_argument("--gmx-bar", action="store_true", help="Also cross-check with native `gmx bar`")
    parser.add_argument("--force", action="store_true", help="Recompute from prod_dhdl.xvg ignoring fe_result.json cache")
    parser.add_argument("--merge", action="store_true", help="Only merge existing per-molecule fe_result.json caches")
    parser.add_argument("--no-plots", action="store_true", help="Skip generating PNG plots")
    parser.add_argument(
        "--sort", choices=["mol_id", "abs_error", "exp_logp", "size"], default="mol_id",
        help="Sort order for the per-molecule comparison table (default: mol_id)",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.merge:
        summary_rows, report_md = merge_cached_fe(
            cfg, subset=args.subset, mol_ids=args.mols, make_plots=not args.no_plots, sort_by=args.sort,
        )
        if not summary_rows:
            logger.warning("No cached %s files found under %s.", FE_CACHE_NAME, cfg.molecules_dir)
            return
        print("\n" + report_md)
        return

    rows = load_test_set(cfg.set_csv, subset=args.subset, mol_ids=args.mols)
    cfg.results_dir.mkdir(parents=True, exist_ok=True)
    plots_dir = None if args.no_plots else (cfg.results_dir / "plots")

    leg_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []

    for row in rows:
        mol_id = row["mol_id"]
        try:
            entry, legs = analyze_and_cache_molecule(
                row, cfg, use_gmx_bar=args.gmx_bar, plots_dir=plots_dir, force=args.force,
            )
        except Exception as exc:
            logger.warning("[%s] Analysis skipped due to error: %s", mol_id, exc)
            continue
        leg_rows.extend(legs)
        if entry is not None:
            summary_rows.append(entry)

    if summary_rows or leg_rows:
        report_md = write_fe_outputs(
            summary_rows, leg_rows, cfg, make_plots=not args.no_plots, sort_by=args.sort,
        )
        if report_md:
            print("\n" + report_md)
    else:
        logger.warning("No completed water+octanol pairs found to summarize yet.")


if __name__ == "__main__":
    main()
