#!/usr/bin/env python
"""Analyze Martini 3 bead-type assignment errors on the training set using additive ΔG_ow.

Adapted from ``metrics/analyze_beads.py`` to operate directly on the fast
per-bead total additive transfer free energy:

    ΔG_add = Σ ΔG_M3(bead)      vs.      ΔG_exp = R T ln(10) · logP_exp
    err    = ΔG_add - ΔG_exp    (`+` = too lipophilic, `-` = too hydrophilic)

Scans ``<work_dir>/molecules/*/cg_done.json`` in parallel (and caches to
``<work_dir>/beads_dataset.jsonl`` for fast reloads and downstream NN training),
fits L2-regularized Ridge regression with fast sparse weighted bootstrap 95%
confidence intervals for both individual Martini 3 bead types and
``(fragment_smiles -> bead_type)`` pairs, and writes reports and plots.

Outputs (written to ``--out-dir``, default ``training/``):
  - ``beads_dataset.jsonl``
  - ``bead_attribution_summary.csv``
  - ``fragment_pair_attribution.csv``
  - ``bead_attribution_report.md``
  - ``plots/bead_attribution.png``
  - ``plots/bead_additive_parity.png``
  - ``plots/bead_error_distribution.png``

Usage:
    python training/analyze_beads.py --refresh
    python training/analyze_beads.py --min-count 20 --ridge-alpha 10.0 --n-boot 400
"""

from __future__ import annotations

import argparse
import csv
import datetime
import json
import logging
import math
import os
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
from scipy import sparse, stats

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from smartini.nonbonded import read_delta_f_types

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s", force=True)
logger = logging.getLogger("training.analyze_beads")

PURPLE = "#7b68be"
DARK_PURPLE = "#5a46a0"
RED_LIPOPHILIC = "#c94c4c"
BLUE_HYDROPHILIC = "#3b76b8"

SIZE_BIN_ORDER = ["XXS_1-4", "XS_5-8", "S_9-13", "M_14-19", "L_20-27", "XL_28-45", "XXL_46+"]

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

PAIR_SUMMARY_FIELDS = [
    "pair",
    "fragment_smiles",
    "bead_type",
    "n_occ",
    "n_mols",
    "ridge_delta_kj_mol",
    "ci95_lo",
    "ci95_hi",
    "mean_mol_err_kj_mol",
    "std_mol_err_kj_mol",
    "examples",
]


@dataclass
class BeadEntry:
    bead_type: str
    atom_names: str
    fragment_smiles: str
    logp_origin: str


@dataclass
class MolRecord:
    mol_id: str
    smiles: str
    exp_logp: float
    exp_dg: float
    add_dg: float
    err_dg: float
    heavy_atoms: int
    mol_wt: float
    size_bin: str
    source: str
    n_beads: int
    beads: list[BeadEntry]


def _bead_size_and_class(btype: str) -> tuple[str, str]:
    s = btype.strip()
    if s.startswith("T") and len(s) >= 2:
        return "T", s[1]
    if s.startswith("S") and len(s) >= 2:
        return "S", s[1]
    return "R", s[0] if s else "?"


def _to_finite_float(val: Any) -> Optional[float]:
    if val is None or val == "":
        return None
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return None
    return fv if math.isfinite(fv) else None


def _parse_cg_done_dict(data: dict[str, Any], delta_f_map: dict[str, float]) -> Optional[MolRecord]:
    mol_id = str(data.get("mol_id") or "").strip()
    if not mol_id:
        return None
    exp_dg = _to_finite_float(data.get("exp_dg_ow"))
    raw_beads = data.get("beads") or []
    if exp_dg is None or not raw_beads:
        return None

    beads: list[BeadEntry] = []
    for b in raw_beads:
        bt = str(b.get("bead_type") or "").strip()
        if not bt:
            continue
        beads.append(
            BeadEntry(
                bead_type=bt,
                atom_names=str(b.get("atom_names") or ""),
                fragment_smiles=str(b.get("fragment_smiles") or "?"),
                logp_origin=str(b.get("logp_origin") or ""),
            )
        )
    if not beads:
        return None

    add_dg = _to_finite_float(data.get("add_dg"))
    if add_dg is None:
        if all(b.bead_type in delta_f_map for b in beads):
            add_dg = float(sum(delta_f_map[b.bead_type] for b in beads))
        else:
            return None

    exp_logp = _to_finite_float(data.get("exp_logp"))
    if exp_logp is None:
        exp_logp = exp_dg / (8.314462618e-3 * 300.0 * math.log(10.0))

    ha = int(data.get("heavy_atoms") or 0)
    mw = float(data.get("mol_wt") or 0.0)
    return MolRecord(
        mol_id=mol_id,
        smiles=str(data.get("smiles") or ""),
        exp_logp=exp_logp,
        exp_dg=exp_dg,
        add_dg=add_dg,
        err_dg=add_dg - exp_dg,
        heavy_atoms=ha,
        mol_wt=mw,
        size_bin=str(data.get("size_bin") or "unknown"),
        source=str(data.get("source") or "unknown"),
        n_beads=len(beads),
        beads=beads,
    )


def _read_single_json(path: Path) -> Optional[dict[str, Any]]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.tmp"
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def load_records(
    work_dir: Path,
    delta_f_map: dict[str, float],
    refresh: bool = False,
    limit: Optional[int] = None,
) -> list[MolRecord]:
    cache_path = work_dir / "beads_dataset.jsonl"
    raw_items: list[dict[str, Any]] = []

    if cache_path.is_file() and not refresh:
        logger.info("Loading cached dataset from %s ...", cache_path)
        with open(cache_path, "r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                try:
                    raw_items.append(json.loads(s))
                except json.JSONDecodeError:
                    continue
        logger.info("Loaded %d raw entries from cache.", len(raw_items))
    else:
        molecules_dir = work_dir / "molecules"
        if not molecules_dir.is_dir():
            logger.error("Missing molecules directory: %s", molecules_dir)
            return []
        logger.info("Scanning %s/*/cg_done.json ...", molecules_dir)
        json_paths: list[Path] = []
        with os.scandir(molecules_dir) as it:
            for entry in it:
                if entry.is_dir(follow_symlinks=False):
                    p = Path(entry.path) / "cg_done.json"
                    if p.is_file():
                        json_paths.append(p)
        json_paths.sort(key=lambda p: p.parent.name)
        logger.info("Found %d cg_done.json files; reading with 16 threads ...", len(json_paths))
        with ThreadPoolExecutor(max_workers=16) as pool:
            for obj in pool.map(_read_single_json, json_paths):
                if obj is not None:
                    raw_items.append(obj)

        raw_items.sort(key=lambda d: str(d.get("mol_id") or ""))
        if raw_items:
            tmp = cache_path.parent / f".{cache_path.name}.{os.getpid()}.tmp"
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            with open(tmp, "w", encoding="utf-8") as fh:
                for obj in raw_items:
                    fh.write(json.dumps(obj, separators=(",", ":")) + "\n")
            os.replace(tmp, cache_path)
            logger.info("Cached %d entries -> %s", len(raw_items), cache_path)

    records: list[MolRecord] = []
    skipped = 0
    for obj in raw_items:
        rec = _parse_cg_done_dict(obj, delta_f_map)
        if rec is None:
            skipped += 1
            continue
        records.append(rec)
    if skipped:
        logger.info("Skipped %d entries with missing ΔG or empty beads.", skipped)

    if limit is not None and limit > 0:
        records = records[:limit]
    return records


def fit_ridge_with_bootstrap(
    records: list[MolRecord],
    feature_fn: Callable[[MolRecord], list[str]],
    alpha: float = 5.0,
    n_boot: int = 400,
    min_feature_occ: int = 1,
    seed: int = 42,
) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray]:
    """Fit Ridge regression ``err_m ≈ sum_j X[m, j] * w[j]`` using sparse weighted normal equations."""
    vocab_counter: Counter[str] = Counter()
    mol_feats: list[Counter[str]] = []
    for rec in records:
        c: Counter[str] = Counter(feature_fn(rec))
        mol_feats.append(c)
        vocab_counter.update(c)

    features = sorted(f for f, cnt in vocab_counter.items() if cnt >= min_feature_occ)
    if not features or not records:
        empty = np.array([], dtype=float)
        return [], empty, empty, empty

    idx_map = {f: i for i, f in enumerate(features)}
    n_mols = len(records)
    n_feat = len(features)

    rows_idx: list[int] = []
    cols_idx: list[int] = []
    vals: list[float] = []
    for m, c in enumerate(mol_feats):
        for f, cnt in c.items():
            j = idx_map.get(f)
            if j is not None:
                rows_idx.append(m)
                cols_idx.append(j)
                vals.append(float(cnt))

    X = sparse.csr_matrix(
        (np.asarray(vals, dtype=float), (np.asarray(rows_idx, dtype=np.int32), np.asarray(cols_idx, dtype=np.int32))),
        shape=(n_mols, n_feat),
        dtype=float,
    )
    y = np.asarray([rec.err_dg for rec in records], dtype=float)

    eye = alpha * np.eye(n_feat, dtype=float)
    G_full = (X.T @ X).toarray() + eye
    rhs_full = X.T @ y
    w_hat = np.linalg.solve(G_full, rhs_full)

    if n_boot <= 0:
        nan_arr = np.full(n_feat, float("nan"), dtype=float)
        return features, w_hat, nan_arr, nan_arr

    Xt = X.T.tocsr()
    rng = np.random.default_rng(seed)
    boot_w = np.zeros((n_boot, n_feat), dtype=float)
    for b in range(n_boot):
        sample = rng.integers(0, n_mols, size=n_mols)
        w = np.bincount(sample, minlength=n_mols).astype(float)
        W = sparse.diags(w, format="csr")
        Gb = (Xt @ (W @ X)).toarray()
        Gb[np.diag_indices(n_feat)] += alpha
        rhs_b = Xt @ (w * y)
        boot_w[b] = np.linalg.solve(Gb, rhs_b)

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
        min_feature_occ=1,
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
        errs = np.asarray([m.err_dg for m in mols], dtype=float)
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
    min_count: int,
) -> list[dict[str, Any]]:
    def _pair_key(b: BeadEntry) -> str:
        return f"{b.fragment_smiles} -> {b.bead_type}"

    features, w_hat, ci_lo, ci_hi = fit_ridge_with_bootstrap(
        records,
        feature_fn=lambda rec: [_pair_key(b) for b in rec.beads],
        alpha=alpha,
        n_boot=n_boot,
        min_feature_occ=max(1, min_count),
    )
    feat_set = set(features)
    occ: Counter[str] = Counter()
    mols_by_pair: dict[str, list[MolRecord]] = defaultdict(list)
    for rec in records:
        seen: set[str] = set()
        for b in rec.beads:
            k = _pair_key(b)
            if k in feat_set:
                occ[k] += 1
                seen.add(k)
        for k in seen:
            mols_by_pair[k].append(rec)

    rows: list[dict[str, Any]] = []
    for i, key in enumerate(features):
        frag_smi, btype = key.split(" -> ", 1)
        mols = mols_by_pair[key]
        errs = np.asarray([m.err_dg for m in mols], dtype=float)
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


def compute_metrics(records: list[MolRecord]) -> dict[str, float]:
    n = len(records)
    if n == 0:
        return {"n": 0.0}
    exp = np.asarray([r.exp_dg for r in records], dtype=float)
    add = np.asarray([r.add_dg for r in records], dtype=float)
    diff = add - exp
    abs_diff = np.abs(diff)
    out: dict[str, float] = {
        "n": float(n),
        "mae": float(np.mean(abs_diff)),
        "rmse": float(np.sqrt(np.mean(diff ** 2))),
        "bias": float(np.mean(diff)),
        "median_err": float(np.median(diff)),
        "pct_within_4": float(100.0 * np.mean(abs_diff <= 4.0)),
        "pct_within_8": float(100.0 * np.mean(abs_diff <= 8.0)),
        "r2": float("nan"),
        "spearman": float("nan"),
    }
    if n >= 2 and np.std(exp) > 0 and np.std(add) > 0:
        r_p = float(np.asarray(stats.pearsonr(exp, add)[0]))
        rho = float(np.asarray(stats.spearmanr(exp, add)[0]))
        out["r2"] = r_p ** 2 if math.isfinite(r_p) else float("nan")
        out["spearman"] = rho
    return out


def compute_group_metrics(records: list[MolRecord], key_fn: Callable[[MolRecord], str], order: Optional[list[str]] = None) -> list[tuple[str, dict[str, float]]]:
    groups: dict[str, list[MolRecord]] = defaultdict(list)
    for r in records:
        groups[key_fn(r)].append(r)
    if order:
        keys = [k for k in order if k in groups] + sorted(k for k in groups if k not in order)
    else:
        keys = sorted(groups.keys(), key=lambda k: -len(groups[k]))
    return [(k, compute_metrics(groups[k])) for k in keys]


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]], float_keys: tuple[str, ...]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.tmp"
    with open(tmp, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            out = dict(r)
            for k in float_keys:
                v = out.get(k)
                out[k] = f"{v:.4f}" if isinstance(v, float) and math.isfinite(v) else ""
            writer.writerow(out)
    os.replace(tmp, path)


def write_report_md(
    path: Path,
    records: list[MolRecord],
    overall: dict[str, float],
    by_size: list[tuple[str, dict[str, float]]],
    by_source: list[tuple[str, dict[str, float]]],
    bead_rows: list[dict[str, Any]],
    pair_rows: list[dict[str, Any]],
    ridge_alpha: float,
    n_boot: int,
    min_count: int,
) -> None:
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    total_beads = sum(r.n_beads for r in records)
    cls_counts: Counter[str] = Counter()
    sz_counts: Counter[str] = Counter()
    for r in records:
        for b in r.beads:
            sz, cl = _bead_size_and_class(b.bead_type)
            sz_counts[sz] += 1
            cls_counts[cl] += 1

    lines = [
        "# SMartini Training Set Bead-Assignment Error Attribution Report",
        "",
        f"- **Generated:** {now}",
        f"- **Dataset:** **{len(records):,}** molecules, **{total_beads:,}** assigned beads "
        f"(mean `{total_beads / len(records):.2f}` beads/mol)",
        f"- **Proxy:** Additive Martini 3 transfer free energy `ΔG_add = Σ ΔG_M3(bead)` vs. experimental `ΔG_ow`",
        f"- **Sign convention:** `err = ΔG_add - ΔG_exp` (`+` = too lipophilic, `-` = too hydrophilic)",
        f"- **Attribution model:** Sparse weighted Ridge regression (`α = {ridge_alpha:.1f}`, `{n_boot}` molecule-level bootstraps)",
        "",
        "## 1. Overall Additive ΔG_ow Accuracy",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Molecules (`n`) | {int(overall['n']):,} |",
        f"| R² (Pearson) | {overall['r2']:.3f} |",
        f"| Spearman ρ | {overall['spearman']:.3f} |",
        f"| MAE | {overall['mae']:.2f} kJ/mol |",
        f"| RMSE | {overall['rmse']:.2f} kJ/mol |",
        f"| Mean bias | {overall['bias']:+.2f} kJ/mol |",
        f"| Median residual | {overall['median_err']:+.2f} kJ/mol |",
        f"| Within ±4 kJ/mol | {overall['pct_within_4']:.1f}% |",
        f"| Within ±8 kJ/mol | {overall['pct_within_8']:.1f}% |",
        "",
        "## 2. Accuracy by Heavy-Atom Size Bin",
        "",
        "| Size Bin | n | R² | MAE (kJ/mol) | RMSE (kJ/mol) | Bias (kJ/mol) | Within ±4 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, m in by_size:
        r2_s = f"{m['r2']:.3f}" if math.isfinite(m.get("r2", float("nan"))) else "—"
        lines.append(
            f"| `{name}` | {int(m['n']):,} | {r2_s} | {m['mae']:.2f} | {m['rmse']:.2f} | {m['bias']:+.2f} | {m['pct_within_4']:.1f}% |"
        )

    lines.extend([
        "",
        "## 3. Accuracy by Data Source",
        "",
        "| Source | n | R² | MAE (kJ/mol) | RMSE (kJ/mol) | Bias (kJ/mol) | Within ±4 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for name, m in by_source:
        r2_s = f"{m['r2']:.3f}" if math.isfinite(m.get("r2", float("nan"))) else "—"
        lines.append(
            f"| `{name}` | {int(m['n']):,} | {r2_s} | {m['mae']:.2f} | {m['rmse']:.2f} | {m['bias']:+.2f} | {m['pct_within_4']:.1f}% |"
        )

    lines.extend([
        "",
        f"## 4. Top Biased Martini 3 Bead Types (n_occ ≥ {min_count})",
        "",
        "| Bead Type | Occ | Mols | Ridge δ (kJ/mol/bead) | 95% Bootstrap CI | Mean Mol Err | Mean |Err| | Top Fragments |",
        "|---|---:|---:|---:|---|---:|---:|---|",
    ])
    for r in [x for x in bead_rows if x["n_occ"] >= min_count][:25]:
        ci = f"[{r['ci95_lo']:+.2f}, {r['ci95_hi']:+.2f}]" if math.isfinite(r["ci95_lo"]) else "—"
        lines.append(
            f"| `{r['bead_type']}` | {r['n_occ']:,} | {r['n_mols']:,} | {r['ridge_delta_kj_mol']:+.2f} | "
            f"{ci} | {r['mean_mol_err_kj_mol']:+.2f} | {r['mean_abs_mol_err_kj_mol']:.2f} | `{r['top_fragments']}` |"
        )

    lines.extend([
        "",
        f"## 5. Top Biased `(Fragment SMILES -> Bead Type)` Pairs (n_occ ≥ {min_count})",
        "",
        "| Fragment → Bead | Occ | Mols | Ridge δ (kJ/mol) | 95% CI | Mean Mol Err ± SD | Worst Molecules |",
        "|---|---:|---:|---:|---|---:|---|",
    ])
    for r in [x for x in pair_rows if x["n_occ"] >= min_count][:30]:
        ci = f"[{r['ci95_lo']:+.2f}, {r['ci95_hi']:+.2f}]" if math.isfinite(r["ci95_lo"]) else "—"
        lines.append(
            f"| `{r['pair']}` | {r['n_occ']:,} | {r['n_mols']:,} | {r['ridge_delta_kj_mol']:+.2f} | "
            f"{ci} | {r['mean_mol_err_kj_mol']:+.2f} ± {r['std_mol_err_kj_mol']:.2f} | {r['examples']} |"
        )

    lines.extend([
        "",
        "## 6. Bead Class and Size Distribution",
        "",
        "| Category | Count | Share |",
        "|---|---:|---:|",
    ])
    for cl in ("C", "N", "P", "X", "Q"):
        cnt = cls_counts.get(cl, 0)
        if cnt:
            lines.append(f"| Class `{cl}` | {cnt:,} | {100.0 * cnt / total_beads:.1f}% |")
    for sz, lbl in (("T", "Tiny (`T`)"), ("S", "Small (`S`)"), ("R", "Regular (`R`)")):
        cnt = sz_counts.get(sz, 0)
        lines.append(f"| Size {lbl} | {cnt:,} | {100.0 * cnt / total_beads:.1f}% |")

    lines.append("")
    _atomic_write_text(path, "\n".join(lines))


def plot_attribution_dashboard(
    out_path: Path,
    records: list[MolRecord],
    bead_rows: list[dict[str, Any]],
    pair_rows: list[dict[str, Any]],
    by_size: list[tuple[str, dict[str, float]]],
    min_count: int = 10,
    top_n: int = 15,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 6.0))

    def _draw_barh(ax: Any, rows: list[dict[str, Any]], label_key: str, title: str) -> None:
        sel = [r for r in rows if r["n_occ"] >= min_count][:top_n]
        if not sel:
            ax.text(0.5, 0.5, "Insufficient data", ha="center", va="center", transform=ax.transAxes)
            ax.set_title(title, fontsize=10.5, fontweight="bold")
            return
        sel = sorted(sel, key=lambda r: r["ridge_delta_kj_mol"])
        y_pos = np.arange(len(sel))
        vals = np.asarray([r["ridge_delta_kj_mol"] for r in sel], dtype=float)
        lo_arr = np.asarray([r["ci95_lo"] for r in sel], dtype=float)
        hi_arr = np.asarray([r["ci95_hi"] for r in sel], dtype=float)
        colors = [RED_LIPOPHILIC if v >= 0 else BLUE_HYDROPHILIC for v in vals]
        labels = [f"{r[label_key]}  (n={r['n_occ']:,})" for r in sel]

        ax.axvline(0.0, color="black", linewidth=0.9, linestyle="--", zorder=1)
        ax.barh(y_pos, vals, color=colors, alpha=0.85, height=0.68, edgecolor="white", linewidth=0.4, zorder=2)
        if np.all(np.isfinite(lo_arr)) and np.all(np.isfinite(hi_arr)):
            err_lo = np.maximum(0.0, vals - lo_arr)
            err_hi = np.maximum(0.0, hi_arr - vals)
            ax.errorbar(
                vals, y_pos, xerr=[err_lo, err_hi], fmt="none", ecolor="#222222",
                elinewidth=1.0, capsize=2.5, zorder=3,
            )
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontsize=8.3)
        ax.set_xlabel("Ridge δ (kJ/mol per bead)\n← too hydrophilic | too lipophilic →", fontsize=9.0, fontweight="bold")
        ax.set_title(title, fontsize=10.2, fontweight="bold", pad=8)
        ax.grid(axis="x", linestyle=":", alpha=0.45, zorder=0)
        ax.tick_params(direction="in", top=True, right=True, length=3.5)

    _draw_barh(
        axes[0],
        bead_rows,
        label_key="bead_type",
        title=f"A. Top Biased Bead Types (n={len(records):,} mols)",
    )
    _draw_barh(
        axes[1],
        pair_rows,
        label_key="pair",
        title="B. Top Biased Fragment → Bead Pairs",
    )

    # Panel C: MAE and signed bias by size bin
    ax_c = axes[2]
    if by_size:
        x = np.arange(len(by_size))
        w = 0.38
        maes = np.asarray([m["mae"] for _, m in by_size], dtype=float)
        biases = np.asarray([m["bias"] for _, m in by_size], dtype=float)
        ns = [int(m["n"]) for _, m in by_size]
        bin_labels = [k for k, _ in by_size]

        bars_mae = ax_c.bar(x - w / 2, maes, width=w, color=PURPLE, alpha=0.88, edgecolor="white", label="MAE (kJ/mol)", zorder=2)
        bias_colors = [RED_LIPOPHILIC if b >= 0 else BLUE_HYDROPHILIC for b in biases]
        ax_c.bar(x + w / 2, biases, width=w, color=bias_colors, alpha=0.82, edgecolor="white", label="Signed bias (kJ/mol)", zorder=2)
        ax_c.axhline(0.0, color="black", linewidth=0.9, linestyle="--", zorder=1)

        y_top = max(float(np.max(maes)), float(np.max(biases)), 1.0)
        y_bot = min(0.0, float(np.min(biases)))
        pad = 0.14 * (y_top - y_bot)
        ax_c.set_ylim(y_bot - 0.08 * (y_top - y_bot), y_top + pad)
        for xi, bar, n_val in zip(x, bars_mae, ns):
            top_y = max(bar.get_height(), float(biases[xi]), 0.0)
            ax_c.text(xi, top_y + 0.025 * (y_top - y_bot), f"n={n_val:,}", ha="center", va="bottom", fontsize=7.6, color="#333333")

        ax_c.set_xticks(x)
        ax_c.set_xticklabels(bin_labels, rotation=28, ha="right", fontsize=8.5)
        ax_c.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.9, fontsize=8.2)
    ax_c.set_ylabel("Error (kJ/mol)", fontsize=9.5, fontweight="bold")
    ax_c.set_title("C. Additive ΔG Error & Bias by Size Bin", fontsize=10.2, fontweight="bold", pad=8)
    ax_c.grid(axis="y", linestyle=":", alpha=0.45, zorder=0)
    ax_c.tick_params(direction="in", top=True, right=True, length=3.5)

    fig.tight_layout(w_pad=2.2)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=250, bbox_inches="tight")
    plt.close(fig)


def plot_additive_parity(
    out_path: Path,
    records: list[MolRecord],
    overall: dict[str, float],
) -> None:
    if not records:
        return
    exp = np.asarray([r.exp_dg for r in records], dtype=float)
    add = np.asarray([r.add_dg for r in records], dtype=float)

    lo = max(float(np.percentile(exp, 0.2)), float(np.min(exp))) - 3.0
    hi = min(float(np.percentile(exp, 99.8)), float(np.max(exp))) + 3.0
    add_lo = float(np.percentile(add, 0.5)) - 4.0
    add_hi = float(np.percentile(add, 99.5)) + 4.0
    p_lo = min(lo, add_lo)
    p_hi = max(hi, add_hi)

    fig, ax = plt.subplots(figsize=(6.8, 5.9), dpi=200)
    hb = ax.hexbin(
        exp, add, gridsize=65, extent=(p_lo, p_hi, p_lo, p_hi),
        cmap="Purples", norm=LogNorm(), mincnt=1, linewidths=0.1, zorder=2,
    )
    cb = fig.colorbar(hb, ax=ax, pad=0.02, fraction=0.045)
    cb.set_label("Molecule count (log scale)", fontsize=9.0, fontweight="bold")

    xs = np.linspace(p_lo, p_hi, 100)
    ax.plot(xs, xs, "k--", lw=1.2, label="y = x", zorder=3)
    ax.fill_between(xs, xs - 4.0, xs + 4.0, color="#999999", alpha=0.14, label="±4 kJ/mol", zorder=1)

    if len(exp) >= 2 and np.std(exp) > 0:
        slope, intercept = np.polyfit(exp, add, 1)
        fit_xs = np.linspace(float(np.min(exp)), float(np.max(exp)), 50)
        ax.plot(fit_xs, slope * fit_xs + intercept, color=DARK_PURPLE, lw=1.4, label=f"Fit: {slope:.2f}x {intercept:+.1f}", zorder=4)

    stats_txt = (
        f"n = {int(overall['n']):,}\n"
        f"RMSE = {overall['rmse']:.2f} kJ/mol\n"
        f"MAE = {overall['mae']:.2f} kJ/mol\n"
        f"Bias = {overall['bias']:+.2f} kJ/mol\n"
        f"R² = {overall['r2']:.3f}\n"
        f"ρ = {overall['spearman']:.3f}\n"
        f"≤4 kJ/mol: {overall['pct_within_4']:.1f}%"
    )
    ax.text(
        0.04, 0.96, stats_txt, transform=ax.transAxes, va="top", ha="left", fontsize=9.0,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#cccccc", alpha=0.92),
        zorder=5,
    )
    ax.set_xlim(p_lo, p_hi)
    ax.set_ylim(p_lo, p_hi)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Experimental ΔG_ow (kJ/mol)", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Additive Σ ΔG_M3(bead) (kJ/mol)", fontsize=10.5, fontweight="bold")
    ax.set_title("Training Set: Additive Bead-Sum ΔG_ow vs. Experimental", fontsize=11.0, fontweight="bold", pad=10)
    ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.5)
    ax.tick_params(direction="in", top=True, right=True, length=4)
    ax.grid(alpha=0.22, zorder=0)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_error_distribution(
    out_path: Path,
    records: list[MolRecord],
    overall: dict[str, float],
) -> None:
    if not records:
        return
    errs = np.asarray([r.err_dg for r in records], dtype=float)
    n_beads = np.asarray([r.n_beads for r in records], dtype=int)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.9), dpi=200)

    # Left panel: residual histogram (clipped view at 0.3..99.7 pct)
    h_lo = min(-20.0, float(np.percentile(errs, 0.3)))
    h_hi = max(20.0, float(np.percentile(errs, 99.7)))
    clipped = errs[(errs >= h_lo) & (errs <= h_hi)]
    ax1.hist(clipped, bins=75, color=PURPLE, alpha=0.80, edgecolor="white", linewidth=0.3, zorder=2)
    ax1.axvspan(-4.0, 4.0, color="#cccccc", alpha=0.28, label="±4 kJ/mol", zorder=1)
    ax1.axvline(0.0, color="black", lw=1.1, linestyle="--", label="Zero error", zorder=3)
    ax1.axvline(overall["bias"], color=RED_LIPOPHILIC, lw=1.5, label=f"Mean bias ({overall['bias']:+.2f})", zorder=4)
    ax1.set_xlim(h_lo, h_hi)
    ax1.set_xlabel("Residual err = ΔG_add − ΔG_exp (kJ/mol)", fontsize=9.8, fontweight="bold")
    ax1.set_ylabel("Molecule count", fontsize=9.8, fontweight="bold")
    ax1.set_title(f"A. Residual Distribution (n={len(errs):,})", fontsize=10.5, fontweight="bold", pad=8)
    ax1.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.9, fontsize=8.4)
    ax1.grid(axis="y", linestyle=":", alpha=0.45, zorder=0)
    ax1.tick_params(direction="in", top=True, right=True, length=3.5)

    # Right panel: residual vs n_beads with median & IQR
    y_lo = float(np.percentile(errs, 0.5)) - 3.0
    y_hi = float(np.percentile(errs, 99.5)) + 3.0
    max_b = int(min(np.max(n_beads), np.percentile(n_beads, 99.5)))
    ax2.hexbin(
        n_beads, errs, gridsize=(min(max_b, 35), 50), extent=(0.5, max_b + 0.5, y_lo, y_hi),
        cmap="Purples", norm=LogNorm(), mincnt=1, linewidths=0.1, alpha=0.72, zorder=1,
    )
    ax2.axhline(0.0, color="black", lw=1.1, linestyle="--", zorder=2)

    xs_b: list[int] = []
    meds: list[float] = []
    q25s: list[float] = []
    q75s: list[float] = []
    for b_cnt in range(1, max_b + 1):
        sub = errs[n_beads == b_cnt]
        if len(sub) >= 15:
            xs_b.append(b_cnt)
            meds.append(float(np.median(sub)))
            q25s.append(float(np.percentile(sub, 25)))
            q75s.append(float(np.percentile(sub, 75)))
    if xs_b:
        ax2.fill_between(xs_b, q25s, q75s, color=DARK_PURPLE, alpha=0.22, label="IQR (25th–75th)", zorder=3)
        ax2.plot(xs_b, meds, color=DARK_PURPLE, lw=2.0, marker="o", markersize=3.5, label="Median residual", zorder=4)

    ax2.set_xlim(0.5, max_b + 0.5)
    ax2.set_ylim(y_lo, y_hi)
    ax2.set_xlabel("Number of CG beads (n_beads)", fontsize=9.8, fontweight="bold")
    ax2.set_ylabel("Residual err = ΔG_add − ΔG_exp (kJ/mol)", fontsize=9.8, fontweight="bold")
    ax2.set_title("B. Residual Scaling with Bead Count", fontsize=10.5, fontweight="bold", pad=8)
    ax2.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.9, fontsize=8.4)
    ax2.grid(alpha=0.25, zorder=0)
    ax2.tick_params(direction="in", top=True, right=True, length=3.5)

    fig.tight_layout(w_pad=2.4)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze per-bead additive ΔG_ow errors on the training set.")
    parser.add_argument("-w", "--work-dir", type=str, default="training", help="Training directory containing molecules/*/cg_done.json (default: training)")
    parser.add_argument("--out-dir", type=str, default=None, help="Output directory (default: work-dir)")
    parser.add_argument("--refresh", action="store_true", help="Rescan molecules/*/cg_done.json and rebuild beads_dataset.jsonl cache")
    parser.add_argument("--limit", type=int, default=None, help="Optional cap on molecules loaded (for testing)")
    parser.add_argument("--ridge-alpha", type=float, default=5.0, help="Ridge L2 regularization strength (default: 5.0)")
    parser.add_argument("--n-boot", type=int, default=400, help="Molecule-level bootstrap resamples for 95%% CIs (default: 400)")
    parser.add_argument("--min-count", type=int, default=10, help="Minimum bead/pair occurrences for pair regression & tables/plots (default: 10)")
    parser.add_argument("--top-n", type=int, default=15, help="Number of top entries plotted per bar panel (default: 15)")
    args = parser.parse_args()

    work_dir = Path(args.work_dir)
    if not work_dir.is_absolute():
        work_dir = (REPO_ROOT / work_dir).resolve()
    out_dir = Path(args.out_dir) if args.out_dir else work_dir
    if not out_dir.is_absolute():
        out_dir = (REPO_ROOT / out_dir).resolve()

    delta_f_map = read_delta_f_types()
    records = load_records(work_dir, delta_f_map, refresh=args.refresh, limit=args.limit)
    if not records:
        logger.error("No valid cg_done.json records found in %s", work_dir)
        sys.exit(1)

    logger.info("Analyzing %d molecules (%d total beads) ...", len(records), sum(r.n_beads for r in records))
    overall = compute_metrics(records)
    by_size = compute_group_metrics(records, key_fn=lambda r: r.size_bin, order=SIZE_BIN_ORDER)
    by_source = compute_group_metrics(records, key_fn=lambda r: r.source)

    logger.info("Fitting Ridge attribution for bead types (alpha=%.1f, n_boot=%d) ...", args.ridge_alpha, args.n_boot)
    bead_rows = compute_bead_stats(records, alpha=args.ridge_alpha, n_boot=args.n_boot)
    logger.info("Fitting Ridge attribution for (fragment -> bead) pairs (min_count=%d) ...", args.min_count)
    pair_rows = compute_fragment_pair_stats(records, alpha=args.ridge_alpha, n_boot=args.n_boot, min_count=args.min_count)

    bead_csv = out_dir / "bead_attribution_summary.csv"
    pair_csv = out_dir / "fragment_pair_attribution.csv"
    report_md = out_dir / "bead_attribution_report.md"
    plot_dir = out_dir / "plots"
    dash_png = plot_dir / "bead_attribution.png"
    parity_png = plot_dir / "bead_additive_parity.png"
    dist_png = plot_dir / "bead_error_distribution.png"

    write_csv(
        bead_csv,
        BEAD_SUMMARY_FIELDS,
        bead_rows,
        ("ridge_delta_kj_mol", "ci95_lo", "ci95_hi", "mean_mol_err_kj_mol", "mean_abs_mol_err_kj_mol"),
    )
    write_csv(
        pair_csv,
        PAIR_SUMMARY_FIELDS,
        pair_rows,
        ("ridge_delta_kj_mol", "ci95_lo", "ci95_hi", "mean_mol_err_kj_mol", "std_mol_err_kj_mol"),
    )
    write_report_md(
        report_md,
        records=records,
        overall=overall,
        by_size=by_size,
        by_source=by_source,
        bead_rows=bead_rows,
        pair_rows=pair_rows,
        ridge_alpha=args.ridge_alpha,
        n_boot=args.n_boot,
        min_count=args.min_count,
    )
    plot_attribution_dashboard(
        dash_png,
        records=records,
        bead_rows=bead_rows,
        pair_rows=pair_rows,
        by_size=by_size,
        min_count=args.min_count,
        top_n=args.top_n,
    )
    plot_additive_parity(parity_png, records=records, overall=overall)
    plot_error_distribution(dist_png, records=records, overall=overall)

    logger.info("Wrote %s", bead_csv)
    logger.info("Wrote %s", pair_csv)
    logger.info("Wrote %s", report_md)
    logger.info("Wrote %s", dash_png)
    logger.info("Wrote %s", parity_png)
    logger.info("Wrote %s", dist_png)
    logger.info(
        "Overall additive ΔG_ow vs exp (n=%d): R²=%.3f | ρ=%.3f | MAE=%.2f | RMSE=%.2f | bias=%+.2f kJ/mol | ≤4 kJ/mol: %.1f%%",
        int(overall["n"]),
        overall["r2"],
        overall["spearman"],
        overall["mae"],
        overall["rmse"],
        overall["bias"],
        overall["pct_within_4"],
    )


if __name__ == "__main__":
    main()
