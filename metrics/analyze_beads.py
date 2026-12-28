#!/usr/bin/env python
"""Diagnose Martini 3 bead-type assignment errors from completed FE benchmarks.

Attributes per-molecule Octanol–Water transfer free energy residuals
(``err = ΔG_calc - ΔG_exp``, where ``+`` = too lipophilic and ``-`` = too
hydrophilic) back to individual Martini 3 bead types and ``(fragment_smiles ->
bead_type)`` assignments using L2-regularized (Ridge) linear regression with
bootstrap 95% confidence intervals:

    err_m  ≈  sum_b  n_{m,b} * δ_b

Also computes:
  1. Whole-molecule additivity decomposition comparing:
       - ``ΔG_add = sum_b ΔG_M3(b)`` (tabulated single-bead Martini 3 values)
       - ``ΔG_FE`` (simulated CG Octanol–Water transfer free energy)
       - ``ΔG_exp`` (experimental reference)
     Separating *bead-assignment error* from *3D / non-additive Martini 3*
     effects (ring packing, steric burial, bonded constraints).
  2. Per-``(fragment_smiles, bead_type)`` attribution & residual spread
     (distinguishing systematic lookup bias from context-dependent ambiguity).
  3. SMartini vs. Martini 3 expert topology comparison whenever molecules match
     ``smartini/cgmd_params/martini_v3.0.0_small_molecules_v2.itp`` (MAD set).

Outputs (written to ``--out-dir``, default ``<work_dir>/``):
  - ``bead_attribution_summary.csv``
  - ``bead_attribution_report.md``
  - ``plots/bead_attribution.png``

Usage:
    mamba activate smartini
    python metrics/analyze_beads.py
    python metrics/analyze_beads.py --work-dirs metrics/work metrics/mad --out-dir metrics/mad
"""

from __future__ import annotations

import argparse
import ast
import csv
import datetime
import logging
import math
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from metrics.fe_config import FE_DIR, apply_work_dir_override, discover_work_dirs, get_martini_params_dir, load_config
from smartini.nonbonded import get_bead_types, read_delta_f_types

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s", force=True)
logger = logging.getLogger("metrics.beads")

PURPLE = "#7b68be"
DARK_PURPLE = "#5a46a0"
RED_LIPOPHILIC = "#c94c4c"
BLUE_HYDROPHILIC = "#3b76b8"

BEAD_SUMMARY_FIELDS = [
    "bead_type",
    "bead_size",
    "bead_class",
    "n_occ",
    "n_mols",
    "ridge_delta_kj_mol",
    "ci95_lo",
    "ci95_hi",
    "mean_mol_err_kj_mol",
    "mean_abs_mol_err_kj_mol",
    "top_fragments",
]


@dataclass
class BeadEntry:
    bead_type: str
    atom_names: str
    fragment_smiles: str
    logp_origin: str


@dataclass
class MolRecord:
    dataset: str
    mol_id: str
    name: str
    exp_dg: float
    calc_dg: float
    err_dg: float
    add_dg: float
    beads: list[BeadEntry]


def _parse_float(raw: Optional[str]) -> Optional[float]:
    if raw is None:
        return None
    s = raw.strip()
    if not s:
        return None
    try:
        val = float(s)
    except ValueError:
        return None
    return val if math.isfinite(val) else None


def _bead_size_and_class(btype: str) -> tuple[str, str]:
    s = btype.strip()
    if not s:
        return ("R", "?")
    if s[0] in ("T", "S") and len(s) >= 2:
        size = s[0]
        rest = s[1:]
    else:
        size = "R"
        rest = s
    cls = rest[0] if rest else "?"
    return (size, cls)


def parse_smartini_itp_beads(itp_path: Path) -> list[BeadEntry]:
    """Parse ``[atoms]`` bead types and fragment SMILES comments from a SMartini ITP."""
    beads: list[BeadEntry] = []
    section: Optional[str] = None
    with open(itp_path, "r", encoding="utf-8") as fh:
        for raw in fh:
            stripped = raw.strip()
            if not stripped:
                continue
            code_part = raw.split(";", 1)[0].strip()
            if not code_part:
                continue
            m = re.match(r"^\[\s*([^\]]+?)\s*\]$", code_part)
            if m:
                section = m.group(1).lower()
                continue
            if section != "atoms":
                continue
            parts = code_part.split()
            if len(parts) < 7:
                continue
            btype = parts[1].strip()
            # Skip virtual sites if present
            if btype.upper().startswith("VS") or btype.startswith("TC0"):
                continue
            comments = [c.strip() for c in raw.split(";")[1:]]
            atom_names = comments[0] if len(comments) >= 1 else ""
            frag_smi = comments[1] if len(comments) >= 2 else ""
            origin = comments[2] if len(comments) >= 3 else ""
            beads.append(
                BeadEntry(
                    bead_type=btype,
                    atom_names=atom_names,
                    fragment_smiles=frag_smi or "?",
                    logp_origin=origin,
                )
            )
    return beads


def parse_expert_mad_itp(itp_path: Path) -> dict[str, list[str]]:
    """Parse moleculetype -> bead_types mapping from Martini 3 small-molecules database."""
    out: dict[str, list[str]] = {}
    if not itp_path.exists():
        return out
    section: Optional[str] = None
    cur_mol: Optional[str] = None
    with open(itp_path, "r", encoding="utf-8") as fh:
        for raw in fh:
            code = raw.split(";", 1)[0].strip()
            if not code or code.startswith("#"):
                continue
            m = re.match(r"^\[\s*([^\]]+?)\s*\]$", code)
            if m:
                section = m.group(1).lower()
                if section == "moleculetype":
                    cur_mol = None
                continue
            if section == "moleculetype" and cur_mol is None:
                cur_mol = code.split()[0]
                out.setdefault(cur_mol, [])
            elif section == "atoms" and cur_mol is not None:
                parts = code.split()
                if len(parts) >= 7:
                    btype = parts[1].strip()
                    if btype.upper().startswith("VS") or btype.upper() == "D":
                        continue
                    out[cur_mol].append(btype)
    return out


def _find_mol_itp(work_dir: Path, mol_id: str) -> Optional[Path]:
    mol_dir = work_dir / "molecules" / mol_id
    for cand in (
        mol_dir / f"{mol_id}.itp",
        mol_dir / f"{mol_id}_initial.itp",
    ):
        if cand.exists():
            return cand
    return None


def load_work_dir_records(
    work_dir: Path,
    delta_f_map: dict[str, float],
) -> list[MolRecord]:
    """Load FE results and corresponding CG bead lists for one benchmark directory."""
    fe_csv = work_dir / "csv" / "fe_summary.csv"
    if not fe_csv.exists():
        fe_csv = work_dir / "fe_summary.csv"
    if not fe_csv.exists():
        logger.warning("Missing %s; skipping %s", work_dir / "csv" / "fe_summary.csv", work_dir)
        return []

    records: list[MolRecord] = []
    dataset_label = work_dir.name
    with open(fe_csv, "r", newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            mol_id = (row.get("mol_id") or "").strip()
            if not mol_id:
                continue
            exp_dg = _parse_float(row.get("exp_dg_ow"))
            calc_dg = _parse_float(row.get("dg_ow"))
            if calc_dg is None:
                calc_dg = _parse_float(row.get("dg_ow_mbar"))
            if exp_dg is None or calc_dg is None:
                continue

            itp_path = _find_mol_itp(work_dir, mol_id)
            if itp_path is None:
                continue
            beads = parse_smartini_itp_beads(itp_path)
            if not beads:
                continue

            add_vals = [delta_f_map[b.bead_type] for b in beads if b.bead_type in delta_f_map]
            add_dg = float(sum(add_vals)) if len(add_vals) == len(beads) else float("nan")
            records.append(
                MolRecord(
                    dataset=dataset_label,
                    mol_id=mol_id,
                    name=(row.get("name") or "").strip(),
                    exp_dg=exp_dg,
                    calc_dg=calc_dg,
                    err_dg=calc_dg - exp_dg,
                    add_dg=add_dg,
                    beads=beads,
                )
            )
    return records


def fit_ridge_with_bootstrap(
    records: list[MolRecord],
    feature_fn: Any,
    alpha: float = 2.0,
    n_boot: int = 400,
    seed: int = 42,
) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray]:
    """Fit Ridge regression ``err_m ≈ sum_j X[m, j] * w[j]`` with molecule-level bootstrap CIs."""
    vocab_counter: Counter[str] = Counter()
    mol_feats: list[Counter[str]] = []
    for rec in records:
        c: Counter[str] = Counter(feature_fn(rec))
        mol_feats.append(c)
        vocab_counter.update(c)

    features = sorted(vocab_counter.keys())
    if not features or not records:
        empty = np.array([], dtype=float)
        return [], empty, empty, empty

    idx_map = {f: i for i, f in enumerate(features)}
    n_mols = len(records)
    n_feat = len(features)

    X = np.zeros((n_mols, n_feat), dtype=float)
    y = np.array([rec.err_dg for rec in records], dtype=float)
    for m, c in enumerate(mol_feats):
        for f, cnt in c.items():
            X[m, idx_map[f]] = float(cnt)

    eye = alpha * np.eye(n_feat, dtype=float)
    w_hat = np.linalg.solve(X.T @ X + eye, X.T @ y)

    rng = np.random.default_rng(seed)
    boot_w = np.zeros((n_boot, n_feat), dtype=float)
    for b in range(n_boot):
        sample = rng.integers(0, n_mols, size=n_mols)
        Xb = X[sample]
        yb = y[sample]
        boot_w[b] = np.linalg.solve(Xb.T @ Xb + eye, Xb.T @ yb)

    ci_lo = np.percentile(boot_w, 2.5, axis=0)
    ci_hi = np.percentile(boot_w, 97.5, axis=0)
    return features, w_hat, ci_lo, ci_hi


def compute_bead_stats(
    records: list[MolRecord],
    alpha: float,
    n_boot: int,
) -> list[dict[str, Any]]:
    features, w_hat, ci_lo, ci_hi = fit_ridge_with_bootstrap(
        records,
        feature_fn=lambda rec: [b.bead_type for b in rec.beads],
        alpha=alpha,
        n_boot=n_boot,
    )
    occ: Counter[str] = Counter()
    mols_by_type: dict[str, list[MolRecord]] = defaultdict(list)
    frags_by_type: dict[str, Counter[str]] = defaultdict(Counter)

    for rec in records:
        seen: set[str] = set()
        for b in rec.beads:
            occ[b.bead_type] += 1
            frags_by_type[b.bead_type][b.fragment_smiles] += 1
            seen.add(b.bead_type)
        for bt in seen:
            mols_by_type[bt].append(rec)

    rows: list[dict[str, Any]] = []
    for i, bt in enumerate(features):
        mols = mols_by_type[bt]
        errs = np.array([m.err_dg for m in mols], dtype=float)
        size, cls = _bead_size_and_class(bt)
        top_frags = ", ".join(
            f"{smi}({cnt})" for smi, cnt in frags_by_type[bt].most_common(3)
        )
        rows.append(
            {
                "bead_type": bt,
                "bead_size": size,
                "bead_class": cls,
                "n_occ": int(occ[bt]),
                "n_mols": len(mols),
                "ridge_delta_kj_mol": float(w_hat[i]),
                "ci95_lo": float(ci_lo[i]),
                "ci95_hi": float(ci_hi[i]),
                "mean_mol_err_kj_mol": float(np.mean(errs)) if len(errs) else float("nan"),
                "mean_abs_mol_err_kj_mol": float(np.mean(np.abs(errs))) if len(errs) else float("nan"),
                "top_fragments": top_frags,
            }
        )
    rows.sort(key=lambda r: abs(r["ridge_delta_kj_mol"]), reverse=True)
    return rows


def compute_fragment_pair_stats(
    records: list[MolRecord],
    alpha: float,
    n_boot: int,
) -> list[dict[str, Any]]:
    def _pair_key(b: BeadEntry) -> str:
        return f"{b.fragment_smiles} -> {b.bead_type}"

    features, w_hat, ci_lo, ci_hi = fit_ridge_with_bootstrap(
        records,
        feature_fn=lambda rec: [_pair_key(b) for b in rec.beads],
        alpha=alpha,
        n_boot=n_boot,
    )
    occ: Counter[str] = Counter()
    mols_by_pair: dict[str, list[MolRecord]] = defaultdict(list)
    for rec in records:
        seen: set[str] = set()
        for b in rec.beads:
            k = _pair_key(b)
            occ[k] += 1
            seen.add(k)
        for k in seen:
            mols_by_pair[k].append(rec)

    rows: list[dict[str, Any]] = []
    for i, key in enumerate(features):
        frag_smi, btype = key.split(" -> ", 1)
        mols = mols_by_pair[key]
        errs = np.array([m.err_dg for m in mols], dtype=float)
        worst = sorted(mols, key=lambda m: abs(m.err_dg), reverse=True)[:3]
        ex_str = ", ".join(f"{m.mol_id}({m.err_dg:+.1f})" for m in worst)
        rows.append(
            {
                "pair": key,
                "fragment_smiles": frag_smi,
                "bead_type": btype,
                "n_occ": int(occ[key]),
                "n_mols": len(mols),
                "ridge_delta_kj_mol": float(w_hat[i]),
                "ci95_lo": float(ci_lo[i]),
                "ci95_hi": float(ci_hi[i]),
                "mean_mol_err_kj_mol": float(np.mean(errs)),
                "std_mol_err_kj_mol": float(np.std(errs, ddof=1)) if len(errs) > 1 else 0.0,
                "examples": ex_str,
            }
        )
    rows.sort(key=lambda r: abs(r["ridge_delta_kj_mol"]), reverse=True)
    return rows


def compute_additivity_summary(records: list[MolRecord]) -> dict[str, float]:
    valid = [r for r in records if math.isfinite(r.add_dg)]
    if len(valid) < 2:
        return {"n": float(len(valid))}
    exp = np.array([r.exp_dg for r in valid], dtype=float)
    calc = np.array([r.calc_dg for r in valid], dtype=float)
    add = np.array([r.add_dg for r in valid], dtype=float)

    def _pair_metrics(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float, float]:
        diff = a - b
        r_val = float(np.asarray(stats.pearsonr(a, b)[0])) if np.std(a) > 0 and np.std(b) > 0 else float("nan")
        return (
            r_val ** 2 if math.isfinite(r_val) else float("nan"),
            float(np.mean(np.abs(diff))),
            float(np.sqrt(np.mean(diff ** 2))),
            float(np.mean(diff)),
        )

    r2_fe_exp, mae_fe_exp, rmse_fe_exp, bias_fe_exp = _pair_metrics(calc, exp)
    r2_add_exp, mae_add_exp, rmse_add_exp, bias_add_exp = _pair_metrics(add, exp)
    r2_add_fe, mae_add_fe, rmse_add_fe, bias_add_fe = _pair_metrics(add, calc)
    return {
        "n": float(len(valid)),
        "r2_fe_exp": r2_fe_exp,
        "mae_fe_exp": mae_fe_exp,
        "rmse_fe_exp": rmse_fe_exp,
        "bias_fe_exp": bias_fe_exp,
        "r2_add_exp": r2_add_exp,
        "mae_add_exp": mae_add_exp,
        "rmse_add_exp": rmse_add_exp,
        "bias_add_exp": bias_add_exp,
        "r2_add_fe": r2_add_fe,
        "mae_add_fe": mae_add_fe,
        "rmse_add_fe": rmse_add_fe,
        "bias_add_fe": bias_add_fe,
    }


def compute_mad_expert_comparison(
    records: list[MolRecord],
    expert_map: dict[str, list[str]],
    delta_f_map: dict[str, float],
) -> Optional[dict[str, Any]]:
    matched = [r for r in records if r.mol_id in expert_map]
    # Deduplicate by mol_id if multiple work_dirs overlap
    seen_ids: set[str] = set()
    uniq: list[MolRecord] = []
    for r in matched:
        if r.mol_id not in seen_ids:
            seen_ids.add(r.mol_id)
            uniq.append(r)
    if not uniq:
        return None

    sm_cls: Counter[str] = Counter()
    ex_cls: Counter[str] = Counter()
    sm_sz: Counter[str] = Counter()
    ex_sz: Counter[str] = Counter()
    exact_set_match = 0
    same_n_beads = 0
    exp_add_errs: list[float] = []
    sm_add_errs: list[float] = []
    mismatch_rows: list[dict[str, Any]] = []

    for r in uniq:
        sm_types = [b.bead_type for b in r.beads]
        ex_types = expert_map[r.mol_id]
        for bt in sm_types:
            sz, cl = _bead_size_and_class(bt)
            sm_sz[sz] += 1
            sm_cls[cl] += 1
        for bt in ex_types:
            sz, cl = _bead_size_and_class(bt)
            ex_sz[sz] += 1
            ex_cls[cl] += 1
        if len(sm_types) == len(ex_types):
            same_n_beads += 1
        if Counter(sm_types) == Counter(ex_types):
            exact_set_match += 1

        if all(bt in delta_f_map for bt in ex_types) and math.isfinite(r.add_dg):
            ex_add = sum(delta_f_map[bt] for bt in ex_types)
            exp_add_errs.append(ex_add - r.exp_dg)
            sm_add_errs.append(r.add_dg - r.exp_dg)
        else:
            ex_add = float("nan")

        if Counter(sm_types) != Counter(ex_types):
            mismatch_rows.append(
                {
                    "mol_id": r.mol_id,
                    "name": r.name,
                    "err_dg": r.err_dg,
                    "sm_beads": " ".join(sm_types),
                    "ex_beads": " ".join(ex_types),
                    "sm_add_err": r.add_dg - r.exp_dg if math.isfinite(r.add_dg) else float("nan"),
                    "ex_add_err": ex_add - r.exp_dg if math.isfinite(ex_add) else float("nan"),
                }
            )

    mismatch_rows.sort(key=lambda d: abs(d["err_dg"]), reverse=True)
    return {
        "n_matched": len(uniq),
        "same_n_beads": same_n_beads,
        "exact_set_match": exact_set_match,
        "sm_class_counts": dict(sm_cls),
        "ex_class_counts": dict(ex_cls),
        "sm_size_counts": dict(sm_sz),
        "ex_size_counts": dict(ex_sz),
        "sm_add_mae": float(np.mean(np.abs(sm_add_errs))) if sm_add_errs else float("nan"),
        "ex_add_mae": float(np.mean(np.abs(exp_add_errs))) if exp_add_errs else float("nan"),
        "top_mismatches": mismatch_rows[:15],
    }


def write_summary_csv(path: Path, bead_rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=BEAD_SUMMARY_FIELDS)
        writer.writeheader()
        for r in bead_rows:
            out = dict(r)
            for k in (
                "ridge_delta_kj_mol",
                "ci95_lo",
                "ci95_hi",
                "mean_mol_err_kj_mol",
                "mean_abs_mol_err_kj_mol",
            ):
                v = out[k]
                out[k] = f"{v:.4f}" if isinstance(v, float) and math.isfinite(v) else ""
            writer.writerow(out)


def write_report_md(
    path: Path,
    work_dirs: list[Path],
    records: list[MolRecord],
    add_summary: dict[str, float],
    bead_rows: list[dict[str, Any]],
    pair_rows: list[dict[str, Any]],
    mad_cmp: Optional[dict[str, Any]],
    ridge_alpha: float,
    min_count: int,
) -> None:
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    ds_counts = Counter(r.dataset for r in records)
    ds_str = ", ".join(f"`{k}` (n={v})" for k, v in sorted(ds_counts.items()))

    lines = [
        "# SMartini Bead-Assignment Error Attribution Report",
        "",
        f"- **Generated:** {now}",
        f"- **Sources:** {ds_str} — total **{len(records)}** molecules, "
        f"**{sum(len(r.beads) for r in records)}** assigned beads",
        f"- **Sign convention:** `err = ΔG_calc - ΔG_exp` (`+` = too lipophilic, `-` = too hydrophilic)",
        f"- **Attribution model:** Ridge regression (`α = {ridge_alpha:.1f}`) with molecule-level bootstrap 95% CIs",
        "",
        "## 1. Whole-Molecule Additivity Decomposition",
        "",
        "Comparing simulated CG transfer free energy (`ΔG_FE`) against the additive sum of tabulated "
        "Martini 3 single-bead values (`ΔG_add = Σ ΔG_M3(b)`) separates **bead-type assignment error** "
        "from **3D / non-additive Martini 3 effects** (ring packing, steric shielding, bonded constraints).",
        "",
    ]

    if add_summary.get("n", 0) >= 2:
        lines.extend([
            "| Comparison | n | R² | MAE (kJ/mol) | RMSE (kJ/mol) | Bias (kJ/mol) |",
            "|---|---:|---:|---:|---:|---:|",
            f"| `ΔG_FE` vs. `ΔG_exp` (full MD) | {int(add_summary['n'])} | {add_summary['r2_fe_exp']:.3f} | "
            f"{add_summary['mae_fe_exp']:.2f} | {add_summary['rmse_fe_exp']:.2f} | {add_summary['bias_fe_exp']:+.2f} |",
            f"| `ΔG_add` vs. `ΔG_exp` (bead-sum proxy) | {int(add_summary['n'])} | {add_summary['r2_add_exp']:.3f} | "
            f"{add_summary['mae_add_exp']:.2f} | {add_summary['rmse_add_exp']:.2f} | {add_summary['bias_add_exp']:+.2f} |",
            f"| `ΔG_add` vs. `ΔG_FE` (non-additivity) | {int(add_summary['n'])} | {add_summary['r2_add_fe']:.3f} | "
            f"{add_summary['mae_add_fe']:.2f} | {add_summary['rmse_add_fe']:.2f} | {add_summary['bias_add_fe']:+.2f} |",
            "",
        ])

    lines.extend([
        f"## 2. Top Biased Martini 3 Bead Types (n_occ ≥ {min_count})",
        "",
        "| Bead Type | Occ | Mols | Ridge δ (kJ/mol/bead) | 95% Bootstrap CI | Mean Mol Err | Mean |Err| | Top Fragments |",
        "|---|---:|---:|---:|---|---:|---:|---|",
    ])
    filtered_beads = [r for r in bead_rows if r["n_occ"] >= min_count][:20]
    for r in filtered_beads:
        ci = f"[{r['ci95_lo']:+.2f}, {r['ci95_hi']:+.2f}]"
        lines.append(
            f"| `{r['bead_type']}` | {r['n_occ']} | {r['n_mols']} | {r['ridge_delta_kj_mol']:+.2f} | "
            f"{ci} | {r['mean_mol_err_kj_mol']:+.2f} | {r['mean_abs_mol_err_kj_mol']:.2f} | `{r['top_fragments']}` |"
        )

    lines.extend([
        "",
        f"## 3. Top Biased `(Fragment SMILES -> Bead Type)` Pairs (n_occ ≥ {min_count})",
        "",
        "| Fragment → Bead | Occ | Mols | Ridge δ (kJ/mol) | 95% CI | Mean Mol Err ± SD | Worst Molecules |",
        "|---|---:|---:|---:|---|---:|---|",
    ])
    filtered_pairs = [r for r in pair_rows if r["n_occ"] >= min_count][:25]
    for r in filtered_pairs:
        ci = f"[{r['ci95_lo']:+.2f}, {r['ci95_hi']:+.2f}]"
        lines.append(
            f"| `{r['pair']}` | {r['n_occ']} | {r['n_mols']} | {r['ridge_delta_kj_mol']:+.2f} | "
            f"{ci} | {r['mean_mol_err_kj_mol']:+.2f} ± {r['std_mol_err_kj_mol']:.2f} | {r['examples']} |"
        )

    if mad_cmp is not None:
        lines.extend([
            "",
            "## 4. SMartini vs. Martini 3 Expert Topologies (MAD Reference)",
            "",
            f"- **Matched MAD molecules:** {mad_cmp['n_matched']}",
            f"- **Same bead count:** {mad_cmp['same_n_beads']}/{mad_cmp['n_matched']} "
            f"({100.0 * mad_cmp['same_n_beads'] / mad_cmp['n_matched']:.1f}%)",
            f"- **Exact bead-type multiset match:** {mad_cmp['exact_set_match']}/{mad_cmp['n_matched']} "
            f"({100.0 * mad_cmp['exact_set_match'] / mad_cmp['n_matched']:.1f}%)",
            f"- **Additive bead-sum MAE vs. exp:** SMartini `{mad_cmp['sm_add_mae']:.2f}` kJ/mol vs. "
            f"Expert `{mad_cmp['ex_add_mae']:.2f}` kJ/mol",
            "",
            "| Category | SMartini | Martini 3 Expert |",
            "|---|---:|---:|",
        ])
        for cls in ("P", "N", "C", "X", "Q"):
            sm_v = mad_cmp["sm_class_counts"].get(cls, 0)
            ex_v = mad_cmp["ex_class_counts"].get(cls, 0)
            if sm_v or ex_v:
                lines.append(f"| Class `{cls}` | {sm_v} | {ex_v} |")
        for sz, lbl in (("T", "Tiny (`T`)"), ("S", "Small (`S`)"), ("R", "Regular (`R`)")):
            sm_v = mad_cmp["sm_size_counts"].get(sz, 0)
            ex_v = mad_cmp["ex_size_counts"].get(sz, 0)
            lines.append(f"| Size {lbl} | {sm_v} | {ex_v} |")

        if mad_cmp["top_mismatches"]:
            lines.extend([
                "",
                "### Largest FE-Error Molecules with SMartini ≠ Expert Beads",
                "",
                "| Mol ID | Name | FE Err (kJ/mol) | SMartini Beads | Expert Beads |",
                "|---|---|---:|---|---|",
            ])
            for m in mad_cmp["top_mismatches"]:
                lines.append(
                    f"| `{m['mol_id']}` | {m['name']} | {m['err_dg']:+.2f} | "
                    f"`{m['sm_beads']}` | `{m['ex_beads']}` |"
                )

    lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def plot_attribution_dashboard(
    out_path: Path,
    records: list[MolRecord],
    bead_rows: list[dict[str, Any]],
    pair_rows: list[dict[str, Any]],
    min_count: int = 3,
    top_n: int = 12,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.4))

    def _draw_barh(ax: Any, rows: list[dict[str, Any]], label_key: str, title: str) -> None:
        sel = [r for r in rows if r["n_occ"] >= min_count][:top_n]
        if not sel:
            ax.text(0.5, 0.5, "Insufficient data", ha="center", va="center", transform=ax.transAxes)
            ax.set_title(title, fontsize=10.5, fontweight="bold")
            return
        # Sort by signed value for visual clarity (hydrophilic top -> lipophilic bottom)
        sel = sorted(sel, key=lambda r: r["ridge_delta_kj_mol"])
        y_pos = np.arange(len(sel))
        vals = np.array([r["ridge_delta_kj_mol"] for r in sel], dtype=float)
        err_lo = np.maximum(0.0, vals - np.array([r["ci95_lo"] for r in sel], dtype=float))
        err_hi = np.maximum(0.0, np.array([r["ci95_hi"] for r in sel], dtype=float) - vals)
        colors = [RED_LIPOPHILIC if v >= 0 else BLUE_HYDROPHILIC for v in vals]
        labels = [f"{r[label_key]}  (n={r['n_occ']})" for r in sel]

        ax.axvline(0.0, color="black", linewidth=0.9, linestyle="--", zorder=1)
        ax.barh(y_pos, vals, color=colors, alpha=0.85, height=0.68, edgecolor="white", linewidth=0.4, zorder=2)
        ax.errorbar(
            vals, y_pos, xerr=[err_lo, err_hi], fmt="none", ecolor="#222222",
            elinewidth=1.0, capsize=2.5, zorder=3,
        )
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontsize=8.5)
        ax.set_xlabel("Ridge δ (kJ/mol per bead)\n← too hydrophilic | too lipophilic →", fontsize=9.0, fontweight="bold")
        ax.set_title(title, fontsize=10.2, fontweight="bold", pad=8)
        ax.grid(axis="x", linestyle=":", alpha=0.45, zorder=0)
        ax.tick_params(direction="in", top=True, right=True, length=3.5)

    _draw_barh(
        axes[0],
        bead_rows,
        label_key="bead_type",
        title=f"A. Top Biased Bead Types (n={len(records)} mols)",
    )
    _draw_barh(
        axes[1],
        pair_rows,
        label_key="pair",
        title=f"B. Top Biased Fragment → Bead Pairs",
    )

    # Panel C: Additive bead-sum proxy vs simulated FE
    ax_c = axes[2]
    valid = [r for r in records if math.isfinite(r.add_dg)]
    if len(valid) >= 2:
        add = np.array([r.add_dg for r in valid], dtype=float)
        calc = np.array([r.calc_dg for r in valid], dtype=float)
        lo = math.floor(min(float(add.min()), float(calc.min())) / 5.0) * 5.0 - 2.0
        hi = math.ceil(max(float(add.max()), float(calc.max())) / 5.0) * 5.0 + 2.0
        ax_c.plot([lo, hi], [lo, hi], color="black", linestyle=(0, (2, 2)), linewidth=1.1, zorder=1)
        ax_c.fill_between([lo, hi], [lo - 4.0, hi - 4.0], [lo + 4.0, hi + 4.0], color="#e8e4f3", alpha=0.45, zorder=0)
        r_val = float(np.asarray(stats.pearsonr(add, calc)[0]))
        mae = float(np.mean(np.abs(add - calc)))
        bias = float(np.mean(add - calc))
        ax_c.scatter(
            add, calc, s=22, color=PURPLE, alpha=0.82, edgecolors="white", linewidths=0.3,
            label=f"n={len(valid)}, R²={r_val**2:.2f}\nMAE={mae:.2f}, bias={bias:+.2f} kJ/mol",
            zorder=3,
        )
        ax_c.set_xlim(lo, hi)
        ax_c.set_ylim(lo, hi)
        ax_c.set_aspect("equal", adjustable="box")
        ax_c.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.9, fontsize=8.5)
    ax_c.set_xlabel("Additive Σ ΔG_M3(bead) (kJ/mol)", fontsize=9.5, fontweight="bold")
    ax_c.set_ylabel("Simulated CG ΔG_FE (kJ/mol)", fontsize=9.5, fontweight="bold")
    ax_c.set_title("C. Additivity Check (Proxy vs. Full MD)", fontsize=10.2, fontweight="bold", pad=8)
    ax_c.tick_params(direction="in", top=True, right=True, length=3.5)

    fig.tight_layout(w_pad=2.2)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_additive_parity(
    out_path: Path,
    records: list[MolRecord],
    title: Optional[str] = None,
) -> None:
    """Plot additive bead-sum ΔG (Σ ΔG_M3) vs. experimental ΔG in the FE parity style."""
    valid = [r for r in records if math.isfinite(r.add_dg) and math.isfinite(r.exp_dg)]
    if not valid:
        return

    exp = np.array([r.exp_dg for r in valid], dtype=float)
    add = np.array([r.add_dg for r in valid], dtype=float)
    datasets = [r.dataset for r in valid]

    fig, ax = plt.subplots(figsize=(6.2, 5.8), dpi=200)
    lo = min(float(np.min(exp)), float(np.min(add))) - 4.0
    hi = max(float(np.max(exp)), float(np.max(add))) + 4.0
    xs = np.linspace(lo, hi, 100)
    ax.plot(xs, xs, "k--", lw=1.2, label="y = x", zorder=1)
    ax.fill_between(xs, xs - 4.0, xs + 4.0, color="gray", alpha=0.14, label="±4 kJ/mol", zorder=0)

    palette = [PURPLE, "#e66101", "#1b9e77", "#3b76b8", "#d95f02", "#7570b3"]
    uniq_ds = sorted(set(datasets))
    for idx, ds in enumerate(uniq_ds):
        mask = np.array([d == ds for d in datasets])
        ax.scatter(
            exp[mask],
            add[mask],
            s=30,
            color=palette[idx % len(palette)],
            edgecolors="white",
            linewidths=0.4,
            alpha=0.88,
            label=f"{ds} (n={int(np.sum(mask))})",
            zorder=3,
        )

    diff = add - exp
    mae = float(np.mean(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    bias = float(np.mean(diff))
    if len(exp) >= 2 and np.std(exp) > 0 and np.std(add) > 0:
        r_p = float(np.asarray(stats.pearsonr(exp, add)[0]))
        r2 = r_p ** 2
        rho = float(np.asarray(stats.spearmanr(exp, add)[0]))
        slope, intercept = np.polyfit(exp, add, 1)
        fit_xs = np.linspace(float(np.min(exp)), float(np.max(exp)), 50)
        ax.plot(fit_xs, slope * fit_xs + intercept, color=DARK_PURPLE, lw=1.3, zorder=2)
        stats_txt = (
            f"n = {len(exp)}\n"
            f"RMSE = {rmse:.2f} kJ/mol\n"
            f"MAE = {mae:.2f} kJ/mol\n"
            f"Bias = {bias:+.2f} kJ/mol\n"
            f"R² = {r2:.3f}\n"
            f"ρ = {rho:.3f}"
        )
    else:
        stats_txt = (
            f"n = {len(exp)}\n"
            f"RMSE = {rmse:.2f} kJ/mol\n"
            f"MAE = {mae:.2f} kJ/mol\n"
            f"Bias = {bias:+.2f} kJ/mol"
        )

    ax.text(
        0.04,
        0.96,
        stats_txt,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=9.5,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#cccccc", alpha=0.92),
    )
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Experimental ΔG (kJ/mol)", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Additive Σ ΔG_M3(bead) (kJ/mol)", fontsize=10.5, fontweight="bold")
    ax.set_title(
        title or "Octanol–Water Transfer Free Energy: Tabulated Bead Sum vs. Experimental",
        fontsize=10.8,
        fontweight="bold",
        pad=10,
    )
    ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.9, fontsize=8.5)
    ax.tick_params(direction="in", top=True, right=True, length=4)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def reassign_records_with_nonbonded(
    records: list[MolRecord],
    work_dirs: list[Path],
    delta_f_map: dict[str, float],
) -> tuple[list[MolRecord], int, int]:
    """Re-type existing heavy-atom mappings using current ``smartini.nonbonded`` rules.

    Runs completely offline without MD or re-partitioning, updating each
    record's ``beads``, ``add_dg``, and additive-shifted ``calc_dg`` so rules in
    ``smartini/nonbonded.py`` can be benchmarked in seconds.
    """
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from smartini.solver import CG_molecule

    wd_by_name = {wd.name: wd for wd in work_dirs}
    ds_smiles: dict[tuple[str, str], str] = {}
    for wd in work_dirs:
        csv_path = wd / f"{wd.name}.csv"
        if not csv_path.is_file():
            csv_path = REPO_ROOT / "datasets" / wd.name / f"{wd.name}.csv"
        if csv_path.is_file():
            with open(csv_path, "r", newline="", encoding="utf-8") as fh:
                for row in csv.DictReader(fh):
                    mid = (row.get("mol_id") or "").strip()
                    if mid and row.get("smiles"):
                        ds_smiles[(wd.name, mid)] = row["smiles"].strip()

    logp_file = str((REPO_ROOT / "smartini" / "logP_smi_extended.dat").resolve())
    nb_logger = logging.getLogger("smartini.nonbonded")
    prev_level = nb_logger.level
    updated: list[MolRecord] = []
    n_mols_changed = 0
    n_beads_changed = 0

    for rec in records:
        wd = wd_by_name.get(rec.dataset)
        if wd is None:
            updated.append(rec)
            continue
        itp_path = _find_mol_itp(wd, rec.mol_id)
        if itp_path is None:
            updated.append(rec)
            continue

        aa_mapping = None
        itp_smiles = None
        for line in itp_path.read_text(encoding="utf-8").splitlines():
            if line.startswith("; Mapping:"):
                aa_mapping = ast.literal_eval(line.split(":", 1)[1].strip())
            elif line.startswith("; SMILES code"):
                itp_smiles = line.split(":", 1)[1].strip()
        if not aa_mapping:
            updated.append(rec)
            continue

        mol_dir = wd / "molecules" / rec.mol_id
        sdf_path = mol_dir / f"{rec.mol_id}.sdf"
        mol = None
        if sdf_path.is_file():
            suppl = Chem.SDMolSupplier(str(sdf_path))
            if suppl and suppl[0] is not None:
                mol = Chem.Mol(suppl[0])
                Chem.SanitizeMol(mol)
                mol = Chem.AddHs(mol, addCoords=True)
        if mol is None:
            smi = ds_smiles.get((rec.dataset, rec.mol_id)) or itp_smiles
            if smi:
                mol = Chem.MolFromSmiles(smi)
                if mol is not None:
                    mol = Chem.AddHs(mol)
        if mol is None:
            updated.append(rec)
            continue

        if mol.GetNumConformers() == 0:
            AllChem.Compute2DCoords(mol)
            conf = mol.GetConformer()
            for idx in range(mol.GetNumAtoms()):
                p = conf.GetAtomPosition(idx)
                conf.SetAtomPosition(idx, (float(idx) * 1.1234567, p.y, p.z))

        ha_mapping = [
            [idx for idx in bead if idx < mol.GetNumAtoms() and mol.GetAtomWithIdx(idx).GetAtomicNum() > 1]
            for bead in aa_mapping
        ]
        if any(not b for b in ha_mapping):
            updated.append(rec)
            continue

        feats = CG_molecule._factory.GetFeaturesForMol(mol)
        hbonda = sorted({i for f in feats if f.GetFamily() == "Acceptor" for i in f.GetAtomIds()})
        hbondd = sorted({i for f in feats if f.GetFamily() == "Donor" for i in f.GetAtomIds()})

        nb_logger.setLevel(logging.WARNING)
        try:
            new_bts, new_smis, new_anames, _ = get_bead_types(
                ha_mapping,
                mol,
                hbonda,
                hbondd,
                logp_file=logp_file,
                allow_web=False,
            )
        except Exception as exc:
            logger.warning("[%s:%s] Reassign failed (%s); keeping original beads", rec.dataset, rec.mol_id, exc)
            updated.append(rec)
            continue
        finally:
            nb_logger.setLevel(prev_level)

        if len(new_bts) != len(rec.beads):
            updated.append(rec)
            continue

        mol_changed = 0
        new_beads: list[BeadEntry] = []
        for old_b, bt, smi, aname in zip(rec.beads, new_bts, new_smis, new_anames):
            if bt != old_b.bead_type:
                mol_changed += 1
            new_beads.append(BeadEntry(bead_type=bt, atom_names=aname, fragment_smiles=smi, logp_origin="nonbonded"))

        if mol_changed:
            n_mols_changed += 1
            n_beads_changed += mol_changed

        add_vals = [delta_f_map[b.bead_type] for b in new_beads if b.bead_type in delta_f_map]
        new_add_dg = float(sum(add_vals)) if len(add_vals) == len(new_beads) else float("nan")
        delta_add = (new_add_dg - rec.add_dg) if (math.isfinite(new_add_dg) and math.isfinite(rec.add_dg)) else 0.0
        new_calc_dg = rec.calc_dg + delta_add
        updated.append(
            MolRecord(
                dataset=rec.dataset,
                mol_id=rec.mol_id,
                name=rec.name,
                exp_dg=rec.exp_dg,
                calc_dg=new_calc_dg,
                err_dg=new_calc_dg - rec.exp_dg,
                add_dg=new_add_dg,
                beads=new_beads,
            )
        )

    return updated, n_mols_changed, n_beads_changed


def main() -> None:
    parser = argparse.ArgumentParser(description="SMartini bead-type error attribution dashboard.")
    parser.add_argument("--config", type=Path, default=None, help="Path to metrics/config.yaml")
    parser.add_argument(
        "-w",
        "--work-dirs",
        nargs="+",
        type=str,
        default=None,
        help="One or more benchmark work dirs containing fe_summary.csv (e.g. metrics/mad or mad; default: cfg.work_dir)",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Combine all benchmark work dirs under metrics/ and write outputs to metrics/plots/",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory for summary CSV, report MD, and plot (default: first work-dir, or metrics/plots with --all)",
    )
    parser.add_argument("--ridge-alpha", type=float, default=2.0, help="Ridge L2 regularization strength (default: 2.0)")
    parser.add_argument("--n-boot", type=int, default=400, help="Bootstrap resamples for 95%% CIs (default: 400)")
    parser.add_argument("--min-count", type=int, default=3, help="Minimum bead occurrences shown in tables/plots (default: 3)")
    parser.add_argument(
        "--reassign",
        action="store_true",
        help="Re-assign bead types offline using current smartini/nonbonded.py rules on saved ITP mappings",
    )
    args = parser.parse_args()

    if args.all and args.work_dirs:
        parser.error("Cannot combine --all with -w/--work-dirs")

    if args.all:
        work_dirs = discover_work_dirs()
        if not work_dirs:
            logger.error("No benchmark work directories found under %s", FE_DIR)
            sys.exit(1)
        logger.info("Combining %d work directories: %s", len(work_dirs), ", ".join(wd.name for wd in work_dirs))
        out_dir = args.out_dir.resolve() if args.out_dir else (FE_DIR / "plots")
    else:
        base_cfg = load_config(args.config)
        try:
            if args.work_dirs:
                work_dirs = [
                    apply_work_dir_override(load_config(args.config), wd).work_dir
                    for wd in args.work_dirs
                ]
            else:
                work_dirs = [apply_work_dir_override(base_cfg, None).work_dir]
        except FileNotFoundError as exc:
            logger.error("%s", exc)
            sys.exit(1)
        out_dir = args.out_dir.resolve() if args.out_dir else work_dirs[0]

    delta_f_map = read_delta_f_types()
    records: list[MolRecord] = []
    for wd in work_dirs:
        recs = load_work_dir_records(wd, delta_f_map)
        logger.info("Loaded %d FE molecules from %s", len(recs), wd)
        records.extend(recs)

    if not records:
        logger.error("No completed FE molecules with ITPs found in %s", work_dirs)
        sys.exit(1)

    if args.reassign:
        before_add = compute_additivity_summary(records)
        records, n_mols_chg, n_beads_chg = reassign_records_with_nonbonded(records, work_dirs, delta_f_map)
        after_add = compute_additivity_summary(records)
        logger.info(
            "Reassigned with smartini/nonbonded.py: %d beads changed across %d/%d molecules",
            n_beads_chg,
            n_mols_chg,
            len(records),
        )
        if before_add.get("n", 0) >= 2 and after_add.get("n", 0) >= 2:
            logger.info(
                "Additive (Σ ΔG_M3 vs Exp): R² %.3f -> %.3f | MAE %.2f -> %.2f | RMSE %.2f -> %.2f | Bias %+.2f -> %+.2f",
                before_add["r2_add_exp"],
                after_add["r2_add_exp"],
                before_add["mae_add_exp"],
                after_add["mae_add_exp"],
                before_add["rmse_add_exp"],
                after_add["rmse_add_exp"],
                before_add["bias_add_exp"],
                after_add["bias_add_exp"],
            )
            logger.info(
                "Predicted FE (ΔG_FE + ΔΔG_add vs Exp): R² %.3f -> %.3f | MAE %.2f -> %.2f | RMSE %.2f -> %.2f | Bias %+.2f -> %+.2f",
                before_add["r2_fe_exp"],
                after_add["r2_fe_exp"],
                before_add["mae_fe_exp"],
                after_add["mae_fe_exp"],
                before_add["rmse_fe_exp"],
                after_add["rmse_fe_exp"],
                before_add["bias_fe_exp"],
                after_add["bias_fe_exp"],
            )

    bead_rows = compute_bead_stats(records, alpha=args.ridge_alpha, n_boot=args.n_boot)
    pair_rows = compute_fragment_pair_stats(records, alpha=args.ridge_alpha, n_boot=args.n_boot)
    add_summary = compute_additivity_summary(records)

    expert_itp = get_martini_params_dir() / "martini_v3.0.0_small_molecules_v2.itp"
    expert_map = parse_expert_mad_itp(expert_itp)
    mad_cmp = compute_mad_expert_comparison(records, expert_map, delta_f_map)

    summary_csv = out_dir / "csv" / "bead_attribution_summary.csv"
    report_md = out_dir / "bead_attribution_report.md"
    plot_dir = out_dir if (args.all or out_dir.name == "plots") else (out_dir / "plots")
    plot_png = plot_dir / "bead_attribution.png"
    parity_png = plot_dir / "bead_additive_parity.png"

    write_summary_csv(summary_csv, bead_rows)
    write_report_md(
        report_md,
        work_dirs=work_dirs,
        records=records,
        add_summary=add_summary,
        bead_rows=bead_rows,
        pair_rows=pair_rows,
        mad_cmp=mad_cmp,
        ridge_alpha=args.ridge_alpha,
        min_count=args.min_count,
    )
    plot_attribution_dashboard(
        plot_png,
        records=records,
        bead_rows=bead_rows,
        pair_rows=pair_rows,
        min_count=args.min_count,
    )
    parity_title = (
        "Octanol–Water ΔG: Tabulated Bead Sum vs. Experimental (Reassigned via nonbonded.py)"
        if args.reassign
        else None
    )
    plot_additive_parity(parity_png, records=records, title=parity_title)

    logger.info("Wrote %s", summary_csv)
    logger.info("Wrote %s", report_md)
    logger.info("Wrote %s", plot_png)
    logger.info("Wrote %s", parity_png)
    if add_summary.get("n", 0) >= 2:
        logger.info(
            "Additivity check (n=%d): FE vs Exp R²=%.3f (MAE=%.2f), Add vs Exp R²=%.3f (MAE=%.2f), Add vs FE R²=%.3f (MAE=%.2f)",
            int(add_summary["n"]),
            add_summary["r2_fe_exp"],
            add_summary["mae_fe_exp"],
            add_summary["r2_add_exp"],
            add_summary["mae_add_exp"],
            add_summary["r2_add_fe"],
            add_summary["mae_add_fe"],
        )


if __name__ == "__main__":
    main()
