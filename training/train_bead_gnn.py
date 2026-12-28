#!/usr/bin/env python
"""Train the hierarchical AA -> CG GNN bead-type optimizer on ``training/graph_dataset.pt``.

Defaults to the discrete Straight-Through Softmax head with hard chemical &
steric constraints (size lock, H-bond mode lock, elemental class constraints,
ring-only ``TC5`` rule, and polarity-ladder ``--max-step`` limit).

Outputs (written to ``--out-dir``, default ``smartini/gnn_models/<head>_step<max_step>``):
  - ``best_model.pt``        (checkpoint with lowest exact discrete val MAE)
  - ``history.csv``          (per-epoch loss, train/val MAE, % beads changed)
  - ``val_predictions.csv``  (per-molecule initial vs. optimized beads & ΔG)
  - ``eval_summary.md``      (metrics by size_bin, constraint audit, top transitions)
  - ``plots/training_curves.png``
  - ``plots/val_parity_before_after.png``
  - ``plots/val_residual_and_transitions.png``

Usage:
    # Default discrete constrained GNN
    python training/train_bead_gnn.py --epochs 60

    # Stricter polarity-ladder step limit (max ±2 rungs) & heavy-atom cap
    python training/train_bead_gnn.py --max-step 2 --max-ha 45 --out-dir smartini/gnn_models/disc_s2_ha45

    # Baseline continuous delta head with nearest-valid-bead snapping
    python training/train_bead_gnn.py --head delta --max-step 4 --out-dir smartini/gnn_models/delta_s4
"""

from __future__ import annotations

import argparse
import csv
import datetime
import math
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
import torch
import torch.nn as nn
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
TRAINING_DIR = Path(__file__).resolve().parent
if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))

from bead_gnn import (
    IDX_TO_BEAD,
    BeadOptimizerGNN,
    audit_predictions_constraints,
    collate_graphs,
    compute_batch_valid_masks,
)

PURPLE = "#7b68be"
DARK_PURPLE = "#5a46a0"
RED_LIPOPHILIC = "#c94c4c"
BLUE_HYDROPHILIC = "#3b76b8"
SIZE_BIN_ORDER = ["XXS_1-4", "XS_5-8", "S_9-13", "M_14-19", "L_20-27", "XL_28-45", "XXL_46+"]


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _select_device(pref: str) -> torch.device:
    if pref == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(pref)


def _move_batch(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in batch.items():
        out[k] = v.to(device) if isinstance(v, torch.Tensor) else v
    return out


def _iter_batches(graphs: list[dict[str, Any]], indices: list[int], batch_size: int, shuffle: bool, rng: random.Random):
    idxs = list(indices)
    if shuffle:
        rng.shuffle(idxs)
    for start in range(0, len(idxs), batch_size):
        yield collate_graphs([graphs[i] for i in idxs[start : start + batch_size]])


def _calc_metrics(exp: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    n = len(exp)
    if n == 0:
        return {"n": 0.0}
    diff = pred - exp
    abs_diff = np.abs(diff)
    out = {
        "n": float(n),
        "mae": float(np.mean(abs_diff)),
        "rmse": float(np.sqrt(np.mean(diff ** 2))),
        "bias": float(np.mean(diff)),
        "pct_within_4": float(100.0 * np.mean(abs_diff <= 4.0)),
        "r2": float("nan"),
        "spearman": float("nan"),
    }
    if n >= 2 and np.std(exp) > 0 and np.std(pred) > 0:
        r_p = float(np.asarray(stats.pearsonr(exp, pred)[0]))
        rho = float(np.asarray(stats.spearmanr(exp, pred)[0]))
        out["r2"] = r_p ** 2 if math.isfinite(r_p) else float("nan")
        out["spearman"] = rho
    return out


def _evaluate(
    model: BeadOptimizerGNN,
    graphs: list[dict[str, Any]],
    indices: list[int],
    batch_size: int,
    device: torch.device,
    max_step: int,
    allow_hal_to_cn: bool,
    tau: float,
) -> dict[str, Any]:
    model.eval()
    exp_list: list[float] = []
    init_mol_list: list[float] = []
    pred_mol_list: list[float] = []
    train_mol_list: list[float] = []
    n_beads_list: list[int] = []
    ha_list: list[int] = []
    mol_ids: list[str] = []
    size_bins: list[str] = []
    init_beads_str: list[str] = []
    pred_beads_str: list[str] = []
    all_init_idx: list[np.ndarray] = []
    all_pred_idx: list[np.ndarray] = []
    all_flags: list[np.ndarray] = []

    with torch.no_grad():
        for raw_batch in _iter_batches(graphs, indices, batch_size, shuffle=False, rng=random.Random(0)):
            batch = _move_batch(raw_batch, device)
            valid_mask = compute_batch_valid_masks(
                batch["init_bead_idx"],
                batch["bead_chem_flags"],
                max_step=max_step,
                allow_hal_to_cn=allow_hal_to_cn,
            )
            out = model(batch, valid_mask, tau=tau)

            exp_np = batch["exp_dg"].cpu().numpy()
            init_mol_np = batch["init_add_dg"].cpu().numpy()
            pred_mol_np = out["pred_dg_mol"].cpu().numpy()
            train_mol_np = out["train_dg_mol"].cpu().numpy()
            nb_np = batch["n_beads"].cpu().numpy()
            ha_np = batch["heavy_atoms"].cpu().numpy()
            ii_np = batch["init_bead_idx"].cpu().numpy()
            pi_np = out["pred_idx"].cpu().numpy()
            fl_np = batch["bead_chem_flags"].cpu().numpy()

            exp_list.extend(exp_np.tolist())
            init_mol_list.extend(init_mol_np.tolist())
            pred_mol_list.extend(pred_mol_np.tolist())
            train_mol_list.extend(train_mol_np.tolist())
            n_beads_list.extend(nb_np.tolist())
            ha_list.extend(ha_np.tolist())
            mol_ids.extend(batch["mol_ids"])
            size_bins.extend(batch["size_bins"])
            all_init_idx.append(ii_np)
            all_pred_idx.append(pi_np)
            all_flags.append(fl_np)

            off = 0
            for nb in nb_np:
                init_beads_str.append(" ".join(IDX_TO_BEAD[int(x)] for x in ii_np[off : off + nb]))
                pred_beads_str.append(" ".join(IDX_TO_BEAD[int(x)] for x in pi_np[off : off + nb]))
                off += int(nb)

    exp_arr = np.asarray(exp_list, dtype=float)
    init_arr = np.asarray(init_mol_list, dtype=float)
    pred_arr = np.asarray(pred_mol_list, dtype=float)
    train_arr = np.asarray(train_mol_list, dtype=float)
    ii_all = np.concatenate(all_init_idx, axis=0)
    pi_all = np.concatenate(all_pred_idx, axis=0)
    fl_all = np.concatenate(all_flags, axis=0)

    audit = audit_predictions_constraints(
        ii_all, pi_all, fl_all, max_step=max_step, allow_hal_to_cn=allow_hal_to_cn,
    )
    transitions: Counter[str] = Counter()
    for ii, pi in zip(ii_all, pi_all):
        if int(ii) != int(pi):
            transitions[f"{IDX_TO_BEAD[int(ii)]} -> {IDX_TO_BEAD[int(pi)]}"] += 1

    return {
        "exp": exp_arr,
        "init_mol": init_arr,
        "pred_mol": pred_arr,
        "train_mol": train_arr,
        "n_beads": np.asarray(n_beads_list, dtype=int),
        "heavy_atoms": np.asarray(ha_list, dtype=int),
        "mol_ids": mol_ids,
        "size_bins": size_bins,
        "init_beads_str": init_beads_str,
        "pred_beads_str": pred_beads_str,
        "metrics_init": _calc_metrics(exp_arr, init_arr),
        "metrics_pred": _calc_metrics(exp_arr, pred_arr),
        "metrics_soft": _calc_metrics(exp_arr, train_arr),
        "audit": audit,
        "pct_changed": 100.0 * audit["n_changed"] / max(1, audit["n_beads"]),
        "transitions": transitions,
    }


def _plot_training_curves(out_path: Path, history: list[dict[str, float]]) -> None:
    epochs = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.3), dpi=180)

    axes[0].plot(epochs, [h["train_loss"] for h in history], color=PURPLE, lw=1.8, label="Total train loss")
    axes[0].plot(epochs, [h["train_huber"] for h in history], color=DARK_PURPLE, lw=1.4, linestyle="--", label="Huber ΔG loss")
    axes[0].set_xlabel("Epoch", fontweight="bold")
    axes[0].set_ylabel("Loss", fontweight="bold")
    axes[0].set_title("A. Training Loss", fontweight="bold")
    axes[0].legend(fontsize=8.5, frameon=True, facecolor="white")
    axes[0].grid(alpha=0.25)

    axes[1].plot(epochs, [h["train_mae_disc"] for h in history], color=BLUE_HYDROPHILIC, lw=1.7, label="Train MAE (discrete)")
    axes[1].plot(epochs, [h["val_mae_disc"] for h in history], color=RED_LIPOPHILIC, lw=1.9, label="Val MAE (discrete)")
    if history:
        axes[1].axhline(history[0]["val_mae_init"], color="black", lw=1.1, linestyle=":", label=f"Init SMartini ({history[0]['val_mae_init']:.2f})")
    axes[1].set_xlabel("Epoch", fontweight="bold")
    axes[1].set_ylabel("MAE (kJ/mol)", fontweight="bold")
    axes[1].set_title("B. Discrete ΔG_ow MAE", fontweight="bold")
    axes[1].legend(fontsize=8.5, frameon=True, facecolor="white")
    axes[1].grid(alpha=0.25)

    axes[2].plot(epochs, [h["val_pct_changed"] for h in history], color=PURPLE, lw=1.8, label="% Val beads changed")
    axes[2].set_xlabel("Epoch", fontweight="bold")
    axes[2].set_ylabel("% Beads Changed", fontweight="bold")
    axes[2].set_title("C. Bead Perturbation Rate", fontweight="bold")
    axes[2].legend(fontsize=8.5, frameon=True, facecolor="white")
    axes[2].grid(alpha=0.25)

    for ax in axes:
        ax.tick_params(direction="in", top=True, right=True, length=3.5)
    fig.tight_layout(w_pad=2.0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _plot_val_parity(out_path: Path, ev: dict[str, Any]) -> None:
    exp = ev["exp"]
    init_p = ev["init_mol"]
    opt_p = ev["pred_mol"]
    p_lo = min(float(np.percentile(exp, 0.5)), float(np.percentile(init_p, 0.5)), float(np.percentile(opt_p, 0.5))) - 4.0
    p_hi = max(float(np.percentile(exp, 99.5)), float(np.percentile(init_p, 99.5)), float(np.percentile(opt_p, 99.5))) + 4.0

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.4), dpi=180)
    panels = [
        (axes[0], init_p, ev["metrics_init"], "A. Initial SMartini (Scaffold Val)"),
        (axes[1], opt_p, ev["metrics_pred"], "B. GNN-Optimized Discrete (Scaffold Val)"),
    ]
    for ax, pred, m, title in panels:
        hb = ax.hexbin(
            exp, pred, gridsize=45, extent=(p_lo, p_hi, p_lo, p_hi),
            cmap="Purples", norm=LogNorm(), mincnt=1, linewidths=0.1, zorder=2,
        )
        fig.colorbar(hb, ax=ax, pad=0.02, fraction=0.045)
        xs = np.linspace(p_lo, p_hi, 50)
        ax.plot(xs, xs, "k--", lw=1.1, zorder=3)
        ax.fill_between(xs, xs - 4.0, xs + 4.0, color="#999999", alpha=0.14, zorder=1)
        if len(exp) >= 2 and np.std(exp) > 0:
            slope, intercept = np.polyfit(exp, pred, 1)
            fxs = np.linspace(float(np.min(exp)), float(np.max(exp)), 30)
            ax.plot(fxs, slope * fxs + intercept, color=DARK_PURPLE, lw=1.3, zorder=4)
        txt = (
            f"n = {int(m['n']):,}\n"
            f"MAE = {m['mae']:.2f} kJ/mol\n"
            f"RMSE = {m['rmse']:.2f} kJ/mol\n"
            f"Bias = {m['bias']:+.2f} kJ/mol\n"
            f"R² = {m['r2']:.3f} | ρ = {m['spearman']:.3f}\n"
            f"≤4 kJ/mol: {m['pct_within_4']:.1f}%"
        )
        ax.text(
            0.04, 0.96, txt, transform=ax.transAxes, va="top", ha="left", fontsize=8.8,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#cccccc", alpha=0.92),
            zorder=5,
        )
        ax.set_xlim(p_lo, p_hi)
        ax.set_ylim(p_lo, p_hi)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("Experimental ΔG_ow (kJ/mol)", fontweight="bold")
        ax.set_ylabel("Additive Σ ΔG_M3(bead) (kJ/mol)", fontweight="bold")
        ax.set_title(title, fontweight="bold", pad=8)
        ax.tick_params(direction="in", top=True, right=True, length=3.5)
        ax.grid(alpha=0.22, zorder=0)

    fig.tight_layout(w_pad=2.0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _plot_residual_and_transitions(out_path: Path, ev: dict[str, Any], top_n: int = 15) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.1), dpi=180)
    err_init = ev["init_mol"] - ev["exp"]
    err_opt = ev["pred_mol"] - ev["exp"]
    nb = ev["n_beads"]
    max_b = int(min(np.max(nb), np.percentile(nb, 99.0))) if len(nb) else 1

    for errs, color, label in [
        (err_init, "#777777", "Initial SMartini"),
        (err_opt, PURPLE, "GNN-Optimized"),
    ]:
        xs, meds, q25s, q75s = [], [], [], []
        for b in range(1, max_b + 1):
            sub = errs[nb == b]
            if len(sub) >= 10:
                xs.append(b)
                meds.append(float(np.median(sub)))
                q25s.append(float(np.percentile(sub, 25)))
                q75s.append(float(np.percentile(sub, 75)))
        if xs:
            ax1.fill_between(xs, q25s, q75s, color=color, alpha=0.16)
            ax1.plot(xs, meds, color=color, lw=2.0, marker="o", markersize=3.5, label=f"{label} (median ± IQR)")

    ax1.axhline(0.0, color="black", lw=1.1, linestyle="--")
    ax1.set_xlabel("Number of CG beads (n_beads)", fontweight="bold")
    ax1.set_ylabel("Residual ΔG_add − ΔG_exp (kJ/mol)", fontweight="bold")
    ax1.set_title("A. Scaffold Val Residual vs. Bead Count", fontweight="bold", pad=8)
    ax1.legend(fontsize=8.5, frameon=True, facecolor="white")
    ax1.grid(alpha=0.25)
    ax1.tick_params(direction="in", top=True, right=True, length=3.5)

    top_trans = ev["transitions"].most_common(top_n)
    if top_trans:
        top_trans = list(reversed(top_trans))
        labels = [k for k, _ in top_trans]
        counts = [v for _, v in top_trans]
        y = np.arange(len(labels))
        ax2.barh(y, counts, color=PURPLE, alpha=0.85, height=0.68, edgecolor="white")
        ax2.set_yticks(y)
        ax2.set_yticklabels(labels, fontsize=8.5)
        ax2.set_xlabel("Count on validation set", fontweight="bold")
    else:
        ax2.text(0.5, 0.5, "No bead transitions", ha="center", va="center", transform=ax2.transAxes)
    ax2.set_title(f"B. Top {top_n} Bead Transitions ({ev['pct_changed']:.1f}% changed)", fontweight="bold", pad=8)
    ax2.grid(axis="x", linestyle=":", alpha=0.45)
    ax2.tick_params(direction="in", top=True, right=True, length=3.5)

    fig.tight_layout(w_pad=2.2)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _write_eval_summary(
    path: Path,
    args: argparse.Namespace,
    ev: dict[str, Any],
    best_epoch: int,
    n_train: int,
    n_val: int,
) -> None:
    mi, mp = ev["metrics_init"], ev["metrics_pred"]
    au = ev["audit"]
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")

    lines = [
        "# Bead-Optimizer GNN Evaluation Summary (Scaffold Val Set)",
        "",
        f"- **Generated:** {now}",
        f"- **Head:** `{args.head}` | **max_step:** `{args.max_step}` | **allow_hal_to_cn:** `{args.allow_hal_to_cn}`",
        f"- **Model:** `hidden_dim={args.hidden_dim}`, `aa_layers={args.aa_layers}`, `cg_layers={args.cg_layers}`, `dropout={args.dropout}`",
        f"- **Loss:** `Huber(δ={args.huber_delta})` + `λ_prior={args.lambda_prior}` + `λ_ent={args.lambda_ent}`",
        f"- **Split:** train=`{n_train:,}` | val=`{n_val:,}` | best_epoch=`{best_epoch}`",
        "",
        "## 1. Overall Scaffold Validation Metrics",
        "",
        "| Model | n | R² | Spearman ρ | MAE (kJ/mol) | RMSE (kJ/mol) | Bias (kJ/mol) | Within ±4 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        f"| Initial SMartini | {int(mi['n']):,} | {mi['r2']:.3f} | {mi['spearman']:.3f} | {mi['mae']:.2f} | {mi['rmse']:.2f} | {mi['bias']:+.2f} | {mi['pct_within_4']:.1f}% |",
        f"| **GNN-Optimized (discrete)** | {int(mp['n']):,} | **{mp['r2']:.3f}** | **{mp['spearman']:.3f}** | **{mp['mae']:.2f}** | **{mp['rmse']:.2f}** | **{mp['bias']:+.2f}** | **{mp['pct_within_4']:.1f}%** |",
        "",
        "## 2. Hard Chemical & Steric Constraint Audit",
        "",
        "| Check | Count |",
        "|---|---:|",
        f"| Total validation beads | {au['n_beads']:,} |",
        f"| Beads changed | {au['n_changed']:,} ({ev['pct_changed']:.1f}%) |",
        f"| Validity mask violations | **{au['n_mask_violations']}** |",
        f"| Bead size (`T/S/R`) violations | **{au['n_size_violations']}** |",
        f"| H-bond mode (`0/a/d`) violations | **{au['n_hbond_violations']}** |",
        f"| Pure hydrocarbon → non-`C` violations | **{au['n_hc_violations']}** |",
        f"| Halogen constraint violations | **{au['n_hal_violations']}** |",
        f"| Non-ring `TC5` violations | **{au['n_tc5_violations']}** |",
        "",
        "## 3. Validation MAE & Bias by Size Bin",
        "",
        "| Size Bin | n | Init MAE | Opt MAE | Init Bias | Opt Bias |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    groups: dict[str, list[int]] = defaultdict(list)
    for idx, sb in enumerate(ev["size_bins"]):
        groups[sb].append(idx)
    ordered_bins = [b for b in SIZE_BIN_ORDER if b in groups] + sorted(b for b in groups if b not in SIZE_BIN_ORDER)
    for sb in ordered_bins:
        idxs = np.asarray(groups[sb], dtype=int)
        gi = _calc_metrics(ev["exp"][idxs], ev["init_mol"][idxs])
        gp = _calc_metrics(ev["exp"][idxs], ev["pred_mol"][idxs])
        lines.append(
            f"| `{sb}` | {len(idxs):,} | {gi['mae']:.2f} | **{gp['mae']:.2f}** | {gi['bias']:+.2f} | {gp['bias']:+.2f} |"
        )

    lines.extend([
        "",
        "## 4. Top 20 Bead Transitions (`old -> new`)",
        "",
        "| Transition | Count |",
        "|---|---:|",
    ])
    for trans, cnt in ev["transitions"].most_common(20):
        lines.append(f"| `{trans}` | {cnt:,} |")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train constrained discrete AA->CG GNN bead-type optimizer.")
    parser.add_argument("--data", type=str, default="training/graph_dataset.pt", help="Path to graph_dataset.pt")
    parser.add_argument("-o", "--out-dir", type=str, default=None, help="Output dir (default: smartini/gnn_models/<head>_step<max_step>)")
    # Model & constraint options
    parser.add_argument("--head", type=str, default="discrete", choices=["discrete", "delta"], help="Output head type (default: discrete)")
    parser.add_argument("--max-step", type=int, default=4, help="Max steps along polarity ladder (0 = unlimited within valid class, default: 4)")
    parser.add_argument("--allow-hal-to-cn", action="store_true", help="Allow mixed heteroatom+halogen beads to switch to C/N of same size")
    parser.add_argument("--hidden-dim", type=int, default=96)
    parser.add_argument("--aa-layers", type=int, default=3)
    parser.add_argument("--cg-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--max-delta", type=float, default=12.0, help="Max continuous ΔG shift for delta head (default: 12.0)")
    # Training options
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--huber-delta", type=float, default=4.0)
    parser.add_argument("--lambda-prior", type=float, default=0.15, help="Per-bead quadratic penalty toward initial ΔG_M3 (default: 0.15)")
    parser.add_argument("--lambda-ent", type=float, default=0.0, help="Optional entropy penalty for discrete head (default: 0.0)")
    parser.add_argument("--tau-start", type=float, default=1.0)
    parser.add_argument("--tau-end", type=float, default=0.15)
    parser.add_argument("--max-ha", type=int, default=None, help="Optional heavy-atom cap applied to training split only")
    parser.add_argument("--device", type=str, default="auto", help="auto | cpu | cuda")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    _set_seed(args.seed)
    device = _select_device(args.device)

    data_path = Path(args.data)
    if not data_path.is_absolute():
        data_path = (REPO_ROOT / data_path).resolve()
    out_dir = Path(args.out_dir) if args.out_dir else (REPO_ROOT / "smartini" / "gnn_models" / f"{args.head}_step{args.max_step}")
    if not out_dir.is_absolute():
        out_dir = (REPO_ROOT / out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_dir = out_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] Loading {data_path} on device={device} ...")
    bundle = torch.load(data_path, map_location="cpu", weights_only=False)
    graphs: list[dict[str, Any]] = bundle["graphs"]
    train_idx: list[int] = list(bundle["train_idx"])
    val_idx: list[int] = list(bundle["val_idx"])
    fdims = bundle["feature_dims"]

    if args.max_ha is not None:
        before = len(train_idx)
        train_idx = [i for i in train_idx if int(graphs[i]["heavy_atoms"]) <= args.max_ha]
        print(f"[INFO] Applied --max-ha {args.max_ha} to train split: {before} -> {len(train_idx)}")

    model = BeadOptimizerGNN(
        atom_dim=int(fdims["atom_dim"]),
        aa_edge_dim=int(fdims["aa_edge_dim"]),
        bead_static_dim=int(fdims["bead_static_dim"]),
        cg_edge_dim=int(fdims["cg_edge_dim"]),
        hidden_dim=args.hidden_dim,
        aa_layers=args.aa_layers,
        cg_layers=args.cg_layers,
        dropout=args.dropout,
        head_type=args.head,
        max_delta=args.max_delta,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[INFO] BeadOptimizerGNN ({args.head}, max_step={args.max_step}, params={n_params:,}) | train={len(train_idx):,} | val={len(val_idx):,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))
    huber = nn.HuberLoss(delta=args.huber_delta)

    # Pre-check initial SMartini baseline on val
    init_ev = _evaluate(model, graphs, val_idx, args.batch_size, device, args.max_step, args.allow_hal_to_cn, tau=args.tau_start)
    init_val_mae = init_ev["metrics_init"]["mae"]
    print(f"[INFO] Initial SMartini val MAE={init_val_mae:.3f} kJ/mol | RMSE={init_ev['metrics_init']['rmse']:.3f} | R²={init_ev['metrics_init']['r2']:.3f} | bias={init_ev['metrics_init']['bias']:+.3f}")

    best_val_mae = float("inf")
    best_epoch = 0
    best_state = None
    history: list[dict[str, float]] = []
    rng = random.Random(args.seed)

    t_start = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        frac = (epoch - 1) / max(1, args.epochs - 1)
        tau = args.tau_start * ((args.tau_end / max(args.tau_start, 1e-4)) ** frac)

        model.train()
        loss_sum = 0.0
        huber_sum = 0.0
        prior_sum = 0.0
        n_batches = 0
        tr_abs_errs: list[np.ndarray] = []

        for raw_batch in _iter_batches(graphs, train_idx, args.batch_size, shuffle=True, rng=rng):
            batch = _move_batch(raw_batch, device)
            valid_mask = compute_batch_valid_masks(
                batch["init_bead_idx"],
                batch["bead_chem_flags"],
                max_step=args.max_step,
                allow_hal_to_cn=args.allow_hal_to_cn,
            )
            optimizer.zero_grad()
            out = model(batch, valid_mask, tau=tau)

            l_huber = huber(out["train_dg_mol"], batch["exp_dg"])
            l_prior = ((out["train_dg_bead"] - out["init_dg_bead"]) ** 2).mean()
            loss = l_huber + args.lambda_prior * l_prior

            if args.head == "discrete" and args.lambda_ent > 0.0:
                p = out["probs"].clamp(min=1e-8)
                ent = -(p * p.log()).sum(dim=-1).mean()
                loss = loss + args.lambda_ent * ent

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            loss_sum += float(loss.item())
            huber_sum += float(l_huber.item())
            prior_sum += float(l_prior.item())
            n_batches += 1
            tr_abs_errs.append(torch.abs(out["pred_dg_mol"] - batch["exp_dg"]).detach().cpu().numpy())

        scheduler.step()
        tr_mae_disc = float(np.mean(np.concatenate(tr_abs_errs)))
        val_ev = _evaluate(model, graphs, val_idx, args.batch_size, device, args.max_step, args.allow_hal_to_cn, tau=tau)
        val_mae_disc = val_ev["metrics_pred"]["mae"]
        val_rmse_disc = val_ev["metrics_pred"]["rmse"]
        val_r2_disc = val_ev["metrics_pred"]["r2"]

        row = {
            "epoch": epoch,
            "tau": tau,
            "lr": optimizer.param_groups[0]["lr"],
            "train_loss": loss_sum / max(1, n_batches),
            "train_huber": huber_sum / max(1, n_batches),
            "train_prior": prior_sum / max(1, n_batches),
            "train_mae_disc": tr_mae_disc,
            "val_mae_init": init_val_mae,
            "val_mae_disc": val_mae_disc,
            "val_rmse_disc": val_rmse_disc,
            "val_r2_disc": val_r2_disc,
            "val_bias_disc": val_ev["metrics_pred"]["bias"],
            "val_pct_changed": val_ev["pct_changed"],
        }
        history.append(row)

        mark = ""
        if val_mae_disc < best_val_mae:
            best_val_mae = val_mae_disc
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            mark = " *"

        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs or mark:
            print(
                f"Ep {epoch:03d}/{args.epochs:03d} | τ={tau:.2f} | loss={row['train_loss']:.3f} | "
                f"tr_MAE={tr_mae_disc:.2f} | val_MAE={val_mae_disc:.2f} (init {init_val_mae:.2f}) | "
                f"R²={val_r2_disc:.3f} | chg={row['val_pct_changed']:.1f}%{mark}",
                flush=True,
            )

    elapsed = time.perf_counter() - t_start
    assert best_state is not None
    model.load_state_dict(best_state)
    ckpt_path = out_dir / "best_model.pt"
    torch.save(
        {
            "state_dict": best_state,
            "args": vars(args),
            "feature_dims": fdims,
            "vocab": bundle["vocab"],
            "best_epoch": best_epoch,
            "best_val_mae": best_val_mae,
        },
        ckpt_path,
    )

    best_ev = _evaluate(model, graphs, val_idx, args.batch_size, device, args.max_step, args.allow_hal_to_cn, tau=args.tau_end)
    au = best_ev["audit"]
    assert au["n_mask_violations"] == 0, f"Constraint violation detected: {au}"

    # Write history CSV
    with open(out_dir / "history.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)

    # Write val predictions CSV
    with open(out_dir / "val_predictions.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "mol_id", "size_bin", "heavy_atoms", "n_beads", "exp_dg",
                "init_add_dg", "pred_add_dg", "init_err", "pred_err",
                "init_beads", "pred_beads",
            ],
        )
        writer.writeheader()
        for i in range(len(best_ev["mol_ids"])):
            writer.writerow({
                "mol_id": best_ev["mol_ids"][i],
                "size_bin": best_ev["size_bins"][i],
                "heavy_atoms": int(best_ev["heavy_atoms"][i]),
                "n_beads": int(best_ev["n_beads"][i]),
                "exp_dg": f"{best_ev['exp'][i]:.4f}",
                "init_add_dg": f"{best_ev['init_mol'][i]:.4f}",
                "pred_add_dg": f"{best_ev['pred_mol'][i]:.4f}",
                "init_err": f"{best_ev['init_mol'][i] - best_ev['exp'][i]:.4f}",
                "pred_err": f"{best_ev['pred_mol'][i] - best_ev['exp'][i]:.4f}",
                "init_beads": best_ev["init_beads_str"][i],
                "pred_beads": best_ev["pred_beads_str"][i],
            })

    _write_eval_summary(out_dir / "eval_summary.md", args, best_ev, best_epoch, len(train_idx), len(val_idx))
    _plot_training_curves(plot_dir / "training_curves.png", history)
    _plot_val_parity(plot_dir / "val_parity_before_after.png", best_ev)
    _plot_residual_and_transitions(plot_dir / "val_residual_and_transitions.png", best_ev)

    mp = best_ev["metrics_pred"]
    print(
        f"\n[DONE] {elapsed:.1f}s | Best ep {best_epoch}: "
        f"val MAE {init_val_mae:.2f} -> {mp['mae']:.2f} kJ/mol | "
        f"RMSE {best_ev['metrics_init']['rmse']:.2f} -> {mp['rmse']:.2f} | "
        f"R² {best_ev['metrics_init']['r2']:.3f} -> {mp['r2']:.3f} | "
        f"bias {best_ev['metrics_init']['bias']:+.2f} -> {mp['bias']:+.2f} | "
        f"changed {best_ev['pct_changed']:.1f}% | violations=0"
    )
    print(f"[DONE] Saved outputs -> {out_dir}")


if __name__ == "__main__":
    main()
