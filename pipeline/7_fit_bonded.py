"""Adaptive, Wasserstein-guided cyclic bonded CG parameter fitting.

Runs up to ``fit_max_cycles`` (default 10) cycles of ``fit_steps_per_cycle``
(default 2) CG MD + bonded update iterations. Stops early as soon as
``max_W1(av_bond, av_angle, av_dih) < fit_w1_tol`` (default 0.05).

Between cycles without improvement, :class:`AdaptiveFitController` inspects
the cycle history (Wasserstein deltas per group, within-cycle overshoot,
signed mismatch oscillation, MD crashes, and previously tried actions on the
current best topology) and adapts the :class:`FitParams` used by
``pipeline/6_cgmd_upd.py``. Well-converged terms are locked and poorly
matched terms are updated more aggressively via per-term W1 gains.
"""

from __future__ import annotations

import copy
import datetime
import importlib.util
import json
import logging
import os
import pickle
import shutil
import subprocess as sp
import sys
from pathlib import Path
from typing import Any, Callable, Optional, Tuple

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import smartini
from smartini.config import CFG
from smartini.lpmath import (
    calculate_internal_coordinates,
    circular_mean,
    compute_internal_wasserstein,
    read_cg_trajectory,
    wrap_to_180,
)
from smartini.plots import plot_internal_coordinates_overlay
from smartini.topology import has_bonded_terms

logger = logging.getLogger("smartini")
smartini.setup_logging(level=logging.INFO)


def _load_step6_module():
    path = Path(__file__).resolve().parent / "6_cgmd_upd.py"
    spec = importlib.util.spec_from_file_location("smartini_step6_cgmd_upd", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_STEP6 = _load_step6_module()
FitParams = _STEP6.FitParams
update_topology_from_cg_vs_aa = _STEP6.update_topology_from_cg_vs_aa

_GROUP_KEY_MAP = (
    ("bond", "bond_wass_mean"),
    ("angle", "angle_wass_mean"),
    ("dihedral", "dihedral_wass_mean"),
)


def _worst_group(metrics: dict[str, Any]) -> Optional[str]:
    best_group: Optional[str] = None
    best_val = -1.0
    for group, key in _GROUP_KEY_MAP:
        val = metrics.get(key)
        if val is not None and np.isfinite(val) and float(val) > best_val:
            best_val = float(val)
            best_group = group
    return best_group


def _group_mean(metrics: dict[str, Any], group: str) -> Optional[float]:
    for g, key in _GROUP_KEY_MAP:
        if g == group:
            val = metrics.get(key)
            if val is not None and np.isfinite(val):
                return float(val)
    return None


def compute_signed_diagnostics(
    topo: Any,
    aa_internal: dict[Any, Any],
    cg_internal: dict[Any, Any],
) -> dict[str, dict[Any, tuple[float, float]]]:
    """Compute per-term signed ``(mu_aa - mu_cg, log(sigma_cg / sigma_aa))``.

    Used across consecutive steps to detect sign-flip oscillation.
    """
    diags: dict[str, dict[Any, tuple[float, float]]] = {
        "bond": {},
        "angle": {},
        "dihedral": {},
    }

    seen_bonds: set[tuple[int, int]] = set()
    for bond in topo.bonds:
        i, j = int(bond[0]), int(bond[1])
        key = (i, j)
        if key in seen_bonds:
            continue
        seen_bonds.add(key)
        aa_vals = aa_internal.get((i, j, "constraint"))
        if aa_vals is None:
            aa_vals = aa_internal.get((i, j, "bond"))
        cg_vals = cg_internal.get((i, j, "bond"))
        if aa_vals is None or cg_vals is None or len(aa_vals) == 0 or len(cg_vals) == 0:
            continue
        aa = np.asarray(aa_vals, dtype=float)
        cg = np.asarray(cg_vals, dtype=float)
        d_mu = float(np.mean(aa) - np.mean(cg))
        s_aa = max(float(np.std(aa)), 1e-9)
        s_cg = max(float(np.std(cg)), 1e-9)
        diags["bond"][key] = (d_mu, float(np.log(s_cg / s_aa)))

    seen_angles: set[tuple[int, int, int]] = set()
    for angle in topo.angles:
        i, j, k = int(angle[0]), int(angle[1]), int(angle[2])
        key = (i, j, k)
        if key in seen_angles:
            continue
        seen_angles.add(key)
        aa_vals = aa_internal.get((i, j, k, "angle"))
        cg_vals = cg_internal.get((i, j, k, "angle"))
        if aa_vals is None or cg_vals is None or len(aa_vals) == 0 or len(cg_vals) == 0:
            continue
        aa = np.asarray(aa_vals, dtype=float)
        cg = np.asarray(cg_vals, dtype=float)
        d_mu = float(np.mean(aa) - np.mean(cg))
        s_aa = max(float(np.std(aa)), 1e-9)
        s_cg = max(float(np.std(cg)), 1e-9)
        diags["angle"][key] = (d_mu, float(np.log(s_cg / s_aa)))

    seen_dihedrals: set[tuple[int, int, int, int]] = set()
    for dihedral in topo.dihedrals:
        i, j, k, l_idx = int(dihedral[0]), int(dihedral[1]), int(dihedral[2]), int(dihedral[3])
        key = (i, j, k, l_idx)
        if key in seen_dihedrals:
            continue
        seen_dihedrals.add(key)
        aa_vals = aa_internal.get((i, j, k, l_idx, "dihedral"))
        cg_vals = cg_internal.get((i, j, k, l_idx, "dihedral"))
        if aa_vals is None or cg_vals is None or len(aa_vals) == 0 or len(cg_vals) == 0:
            continue
        aa = np.asarray(aa_vals, dtype=float)
        cg = np.asarray(cg_vals, dtype=float)
        mu_aa = float(circular_mean(aa))
        mu_cg = float(circular_mean(cg))
        d_mu = float(wrap_to_180(mu_aa - mu_cg))
        s_aa = max(float(np.std(wrap_to_180(aa - mu_aa))), 1e-9)
        s_cg = max(float(np.std(wrap_to_180(cg - mu_cg))), 1e-9)
        diags["dihedral"][key] = (d_mu, float(np.log(s_cg / s_aa)))

    return diags


def _sign_flip_fraction(
    prev_diag: dict[Any, tuple[float, float]],
    curr_diag: dict[Any, tuple[float, float]],
) -> float:
    common = [k for k in prev_diag if k in curr_diag]
    if not common:
        return 0.0
    n_checks = 0
    n_flips = 0
    for k in common:
        pm, ps = prev_diag[k]
        cm, cs = curr_diag[k]
        if abs(pm) > 1e-6 and abs(cm) > 1e-6:
            n_checks += 1
            if pm * cm < 0:
                n_flips += 1
        if abs(ps) > 1e-3 and abs(cs) > 1e-3:
            n_checks += 1
            if ps * cs < 0:
                n_flips += 1
    return (n_flips / n_checks) if n_checks > 0 else 0.0


def _throttle_spiking_terms(
    base_per_term: Optional[dict[str, dict[Any, float]]],
    cand_per_term: Optional[dict[str, dict[Any, float]]],
    term_scales: dict[str, dict[Any, float]],
    thresh: float = 0.03,
) -> list[str]:
    """Halve update scale for terms whose W1 jumped by more than ``thresh``.

    A term already throttled to ``<= 0.15`` is temporarily frozen (``0.0``)
    so it cannot keep destabilizing coupled terms.
    """
    if not base_per_term or not cand_per_term:
        return []
    throttled: list[str] = []
    for group in ("bond", "constraint", "angle", "dihedral"):
        bmap = base_per_term.get(group, {})
        cmap = cand_per_term.get(group, {})
        smap = term_scales.setdefault(group, {})
        for key, cval in cmap.items():
            if key not in bmap:
                continue
            delta = float(cval) - float(bmap[key])
            if delta > thresh:
                old_s = float(smap.get(key, 1.0))
                if old_s <= 0.0:
                    continue
                new_s = 0.0 if old_s <= 0.15 else max(0.1, round(old_s * 0.5, 4))
                smap[key] = new_s
                throttled.append(f"{group}{key}:{old_s:.2f}->{new_s:.2f}(+{delta:.3f})")
    return throttled


def _format_worst_terms(
    per_term_w1: Optional[dict[str, dict[Any, float]]],
    top_k: int = 3,
) -> str:
    if not per_term_w1:
        return ""
    items: list[tuple[float, str]] = []
    for group in ("bond", "angle", "dihedral"):
        gmap = per_term_w1.get(group, {})
        for key, val in gmap.items():
            if val is not None and np.isfinite(val):
                items.append((float(val), f"{group[0]}{key}={float(val):.3f}"))
    if not items:
        return ""
    items.sort(key=lambda x: x[0], reverse=True)
    return ", ".join(label for _, label in items[:top_k])


def _params_snapshot(params: FitParams) -> dict[str, Any]:
    return {
        "alpha_bond": round(float(params.alpha_bond), 4),
        "alpha_angle": round(float(params.alpha_angle), 4),
        "alpha_dihedral": round(float(params.alpha_dihedral), 4),
        "k_damp_bond": round(float(params.k_damp_bond), 4),
        "k_damp_angle": round(float(params.k_damp_angle), 4),
        "k_max_ratio": round(float(params.k_max_ratio), 4),
        "lock_w1": round(float(params.lock_w1), 4),
        "bad_boost_max": round(float(params.bad_boost_max), 4),
        "focus_group": params.focus_group,
        "dihedral_smooth_sigma": round(float(params.dihedral_smooth_sigma), 4),
    }


class AdaptiveFitController:
    """History-aware controller that adapts :class:`FitParams` between cycles."""

    def __init__(
        self,
        params: FitParams,
        min_improve: float = 0.002,
        alpha_min: float = 0.02,
        initial_best: float = float("inf"),
    ) -> None:
        self.params = copy.deepcopy(params)
        self.base_lock_w1 = float(params.lock_w1)
        self.min_improve = float(min_improve)
        self.alpha_min = float(alpha_min)
        self.best_score = float(initial_best)
        self.history: list[dict[str, Any]] = []
        self.no_improve_streak: int = 0
        self.tried_actions_on_best: set[str] = set()
        self.damp_count_on_best: int = 0
        self.spike_count_on_best: int = 0
        self.last_action: Optional[str] = None
        self.term_scales: dict[str, dict[Any, float]] = {
            "bond": {},
            "constraint": {},
            "angle": {},
            "dihedral": {},
        }

    def _get_alpha(self, group: str) -> float:
        return float(getattr(self.params, f"alpha_{group}"))

    def _set_alpha(self, group: str, value: float) -> None:
        cap = float(getattr(self.params, f"alpha_cap_{group}"))
        setattr(self.params, f"alpha_{group}", float(np.clip(value, self.alpha_min, cap)))

    def _scale_k_damp(self, group: str, factor: float) -> None:
        if group in ("bond", "angle"):
            attr = f"k_damp_{group}"
            val = float(getattr(self.params, attr)) * float(factor)
            setattr(self.params, attr, float(np.clip(val, 0.15, 0.90)))

    def evaluate_cycle(
        self,
        start_metrics: dict[str, Any],
        step_metrics: list[dict[str, Any]],
        step_diags: list[dict[str, dict[Any, tuple[float, float]]]],
        md_failed: bool = False,
        spiked: bool = False,
    ) -> Tuple[bool, str, str]:
        """Evaluate one cycle and adapt ``self.params`` for the next cycle.

        Returns
        -------
        tuple[bool, str, str]
            ``(improved, diagnosis, action)``
        """
        start_score = float(start_metrics.get("max_mean_w1", float("inf")))
        if step_metrics:
            cycle_best_score = min(float(m["max_mean_w1"]) for m in step_metrics)
            end_metrics = step_metrics[-1]
            end_score = float(end_metrics["max_mean_w1"])
        else:
            cycle_best_score = float("inf")
            end_metrics = start_metrics
            end_score = float("inf")

        improved = (not md_failed) and (not spiked) and (cycle_best_score < self.best_score - self.min_improve)
        worst = _worst_group(end_metrics if (not md_failed and step_metrics) else start_metrics) or "angle"

        if improved:
            self.best_score = cycle_best_score
            self.no_improve_streak = 0
            self.tried_actions_on_best.clear()
            self.damp_count_on_best = 0
            self.spike_count_on_best = 0
            self.params.focus_group = None
            for smap in self.term_scales.values():
                for key, val in list(smap.items()):
                    if val > 0.0 and val < 1.0:
                        smap[key] = min(1.0, round(val * 1.25, 4))

            if (
                len(step_metrics) >= 2
                and float(step_metrics[-1]["max_mean_w1"]) > float(step_metrics[0]["max_mean_w1"]) + 0.002
            ):
                self._set_alpha(worst, self._get_alpha(worst) * 0.75)
                diagnosis = "improved_with_overshoot"
                action = f"gentle_damp_{worst}"
            else:
                diagnosis = "improved"
                action = "keep"
            self.last_action = action
            return True, diagnosis, action

        # No improvement: diagnose why and pick a non-repeating adaptation.
        self.no_improve_streak += 1

        if md_failed:
            for g in ("bond", "angle", "dihedral"):
                self._set_alpha(g, self._get_alpha(g) * 0.5)
            self.params.k_damp_bond = float(np.clip(self.params.k_damp_bond * 0.6, 0.15, 0.90))
            self.params.k_damp_angle = float(np.clip(self.params.k_damp_angle * 0.6, 0.15, 0.90))
            self.params.k_max_ratio = float(max(1.3, self.params.k_max_ratio * 0.8))
            self.params.bad_boost_max = float(max(1.5, self.params.bad_boost_max * 0.8))
            self.params.focus_group = None
            diagnosis = "md_crash"
            action = "crash_damp"
            self.tried_actions_on_best.add(action)
            self.last_action = action
            return False, diagnosis, action

        if spiked:
            self.spike_count_on_best += 1
            throttled = _throttle_spiking_terms(
                start_metrics.get("per_term_w1"),
                end_metrics.get("per_term_w1"),
                self.term_scales,
                thresh=0.03,
            )
            if throttled:
                logger.info("Throttled spiking terms: %s", ", ".join(throttled[:8]))

            spiked_groups: set[str] = set()
            for g, _ in _GROUP_KEY_MAP:
                sm = _group_mean(start_metrics, g)
                em = _group_mean(end_metrics, g)
                if sm is not None and em is not None and em > sm + 0.01:
                    spiked_groups.add(g)
            spiked_groups.add(worst)
            for g in spiked_groups:
                self._set_alpha(g, self._get_alpha(g) * 0.5)
                self._scale_k_damp(g, 0.65)
            self.params.bad_boost_max = float(max(1.2, self.params.bad_boost_max * 0.8))

            if self.spike_count_on_best == 1:
                if worst == "dihedral":
                    self.params.dihedral_smooth_sigma = float(
                        min(1.5, max(1.0, self.params.dihedral_smooth_sigma + 0.5))
                    )
                diagnosis = "w1_spike"
                action = f"spike_damp_{worst}"
                self.tried_actions_on_best.add(action)
                self.last_action = action
                return False, diagnosis, action

            # Repeated spike on same best: escalate instead of repeating spike_damp
            ang_mean = _group_mean(start_metrics, "angle") or 0.0
            start_ang_map = (start_metrics.get("per_term_w1") or {}).get("angle", {})
            max_ang_w1 = max((float(v) for v in start_ang_map.values()), default=0.0)
            angles_coupled = (ang_mean > 0.03) or (max_ang_w1 > 0.05) or ("angle" in spiked_groups)

            if angles_coupled and "focus_angle" not in self.tried_actions_on_best:
                self.params.focus_group = "angle"
                self._set_alpha("angle", min(0.15, self._get_alpha("angle")))
                diagnosis = "w1_spike_coupling"
                action = "focus_angle"
            elif f"focus_{worst}" not in self.tried_actions_on_best:
                self.params.focus_group = worst
                diagnosis = "w1_spike_isolate"
                action = f"focus_{worst}"
            elif "relax_lock" not in self.tried_actions_on_best:
                self.params.focus_group = None
                self.params.lock_w1 = float(max(0.0, 0.5 * self.base_lock_w1))
                for g in ("bond", "angle", "dihedral"):
                    self._set_alpha(g, 0.05)
                diagnosis = "w1_spike_relax"
                action = "relax_lock"
            else:
                self.params.focus_group = None
                for g in ("bond", "angle", "dihedral"):
                    self._set_alpha(g, self._get_alpha(g) * 0.5)
                    self._scale_k_damp(g, 0.7)
                diagnosis = "w1_spike_fine"
                action = "joint_fine"

            self.tried_actions_on_best.add(action)
            self.last_action = action
            return False, diagnosis, action

        # Oscillation / overshoot signals
        worsened = end_score > start_score + 0.005
        within_overshoot = (
            len(step_metrics) >= 2
            and float(step_metrics[0]["max_mean_w1"]) < start_score
            and float(step_metrics[1]["max_mean_w1"]) > float(step_metrics[0]["max_mean_w1"])
        )
        flip_frac = 0.0
        if len(step_diags) >= 2:
            flip_frac = _sign_flip_fraction(
                step_diags[0].get(worst, {}),
                step_diags[1].get(worst, {}),
            )
        oscillating = worsened or within_overshoot or flip_frac > 0.5 or (self.last_action == "boost")

        # Cross-group coupling signal: at least one group improved while another worsened
        improved_groups: list[str] = []
        worsened_groups: list[str] = []
        for g, _ in _GROUP_KEY_MAP:
            sm = _group_mean(start_metrics, g)
            em = _group_mean(end_metrics, g)
            if sm is not None and em is not None:
                if em < sm - 0.003:
                    improved_groups.append(g)
                elif em > sm + 0.003:
                    worsened_groups.append(g)
        coupled = bool(improved_groups and worsened_groups)

        stagnating = abs(end_score - start_score) <= 0.005 and not oscillating
        focus_action = f"focus_{worst}"

        if oscillating and self.damp_count_on_best < 2:
            self.params.focus_group = None
            self._set_alpha(worst, self._get_alpha(worst) * 0.5)
            self._scale_k_damp(worst, 0.65)
            if worst == "dihedral" and "smooth_dih" not in self.tried_actions_on_best:
                self.params.dihedral_smooth_sigma = float(
                    min(1.5, max(1.0, self.params.dihedral_smooth_sigma + 0.5))
                )
                self.tried_actions_on_best.add("smooth_dih")
            self.damp_count_on_best += 1
            diagnosis = "oscillation"
            action = "damp"
        elif coupled and focus_action not in self.tried_actions_on_best:
            self.params.focus_group = worst
            self._set_alpha(worst, min(0.30, max(self.alpha_min, self._get_alpha(worst))))
            diagnosis = "coupling"
            action = focus_action
        elif stagnating and "boost" not in self.tried_actions_on_best:
            self.params.focus_group = None
            self._set_alpha(worst, min(0.55, self._get_alpha(worst) * 1.5))
            self._scale_k_damp(worst, 1.25)
            self.params.bad_boost_max = float(min(3.5, self.params.bad_boost_max * 1.2))
            diagnosis = "stagnation"
            action = "boost"
        elif worst == "dihedral" and "smooth_dih" not in self.tried_actions_on_best:
            self.params.dihedral_smooth_sigma = float(
                min(1.5, max(1.5, self.params.dihedral_smooth_sigma + 0.5))
            )
            self.params.focus_group = "dihedral"
            self._set_alpha("dihedral", min(0.25, max(self.alpha_min, self._get_alpha("dihedral"))))
            diagnosis = "dihedral_noise"
            action = "smooth_dih"
        elif focus_action not in self.tried_actions_on_best:
            self.params.focus_group = worst
            self._set_alpha(worst, min(0.30, max(self.alpha_min, self._get_alpha(worst))))
            diagnosis = "coupling_fallback"
            action = focus_action
        elif "relax_lock" not in self.tried_actions_on_best:
            self.params.lock_w1 = float(max(0.0, 0.5 * self.base_lock_w1))
            self.params.focus_group = None
            for g in ("bond", "angle", "dihedral"):
                self._set_alpha(g, 0.10)
            diagnosis = "relax_lock"
            action = "relax_lock"
        else:
            self.params.focus_group = None
            for g in ("bond", "angle", "dihedral"):
                self._set_alpha(g, max(self.alpha_min, 0.5 * self._get_alpha(g)))
            self.params.k_damp_bond = 0.25
            self.params.k_damp_angle = 0.25
            diagnosis = "joint_fine"
            action = "joint_fine"

        self.tried_actions_on_best.add(action)
        self.last_action = action
        return False, diagnosis, action


def _log_subprocess_tail(label: str, exc: sp.CalledProcessError, tail_lines: int = 40) -> None:
    parts: list[str] = []
    for stream_name, text in (("stderr", exc.stderr), ("stdout", exc.stdout)):
        if text:
            lines = str(text).splitlines()
            snippet = "\n".join(lines[-tail_lines:])
            parts.append(f"--- {stream_name} (last {min(len(lines), tail_lines)} lines) ---\n{snippet}")
    if parts:
        logger.error("%s failed (exit %s):\n%s", label, exc.returncode, "\n".join(parts))
    else:
        logger.error("%s failed (exit %s) with no captured output.", label, exc.returncode)


def run_cg_md_subprocess(
    nsteps: int,
    dt: Optional[float],
    reuse_setup: bool,
    first_dt: float,
    cg_dir: Optional[Path] = None,
) -> None:
    """Invoke ``pipeline/5_cg_md.py`` as a subprocess, with 10 fs -> ``first_dt`` retry."""
    script_path = Path(__file__).resolve().parent / "5_cg_md.py"
    cg_root = cg_dir if cg_dir is not None else CFG.cg_dir
    has_setup = (cg_root / "system.gro").exists()

    cmd = [sys.executable, str(script_path), "nsteps", str(int(nsteps))]
    if dt is not None and dt > 0:
        cmd.extend(["dt", f"{float(dt):.4f}"])
    if reuse_setup and has_setup:
        cmd.append("md")

    try:
        sp.run(cmd, cwd=_REPO_ROOT, env=os.environ.copy(), check=True, capture_output=True, text=True)
    except sp.CalledProcessError as exc:
        _log_subprocess_tail("5_cg_md.py", exc)
        if reuse_setup and (dt is None or dt <= 0) and first_dt > 0:
            logger.warning(
                "CG MD failed at default dt; retrying with dt=%.4f ps.",
                float(first_dt),
            )
            retry_cmd = [
                sys.executable,
                str(script_path),
                "nsteps",
                str(int(nsteps)),
                "dt",
                f"{float(first_dt):.4f}",
            ]
            if has_setup:
                retry_cmd.append("md")
            try:
                sp.run(retry_cmd, cwd=_REPO_ROOT, env=os.environ.copy(), check=True, capture_output=True, text=True)
            except sp.CalledProcessError as retry_exc:
                _log_subprocess_tail(f"5_cg_md.py retry (dt={float(first_dt):.4f})", retry_exc)
                raise
        else:
            raise


_CG_BACKUP_FILES = ("samples.xtc", "topology.pdb", "topology.tpr")


def _backup_cg_files(rundir: Path, backup_dir: Path) -> None:
    if not rundir.exists():
        return
    present = [rundir / f for f in _CG_BACKUP_FILES if (rundir / f).exists()]
    if not present:
        return
    backup_dir.mkdir(parents=True, exist_ok=True)
    for src in present:
        shutil.copy2(src, backup_dir / src.name)


def _restore_cg_files(backup_dir: Path, rundir: Path) -> None:
    if not backup_dir.exists():
        return
    rundir.mkdir(parents=True, exist_ok=True)
    for name in _CG_BACKUP_FILES:
        src = backup_dir / name
        if src.exists():
            shutil.copy2(src, rundir / name)


def _clean_backup_dir(backup_dir: Path) -> None:
    if backup_dir.exists():
        shutil.rmtree(backup_dir, ignore_errors=True)


def _write_history(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _metrics_summary(metrics: dict[str, Any]) -> dict[str, Any]:
    return {
        "bond_wass_mean": metrics.get("bond_wass_mean"),
        "constraint_wass_mean": metrics.get("constraint_wass_mean"),
        "angle_wass_mean": metrics.get("angle_wass_mean"),
        "dihedral_wass_mean": metrics.get("dihedral_wass_mean"),
        "overall_wass_mean": metrics.get("overall_wass_mean"),
        "max_mean_w1": metrics.get("max_mean_w1"),
    }


_has_bonded_terms = has_bonded_terms


def _has_fittable_bonded_terms(topo: Any) -> bool:
    """Return True if ``topo`` has any bonds, angles, or dihedrals tracked by W1.

    Constraints alone have their equilibrium distance fitted in 4_boltz_inv.py
    and are excluded from W1 tracking, so they do not need CG MD fitting cycles.
    """
    return bool(
        getattr(topo, "bonds", None)
        or getattr(topo, "angles", None)
        or getattr(topo, "dihedrals", None)
    )


def run_smart_fitting(
    nsteps: Optional[int] = None,
    max_cycles: Optional[int] = None,
    steps_per_cycle: Optional[int] = None,
    w1_tol: Optional[float] = None,
    first_dt: Optional[float] = None,
    spike_tol: Optional[float] = None,
    make_plots: bool = False,
    wdir: Optional[Path] = None,
    mol_dir: Optional[Path] = None,
    cg_dir: Optional[Path] = None,
    molname: Optional[str] = None,
    cg_runname: Optional[str] = None,
    run_md_fn: Optional[Callable[[int, Optional[float], bool], None]] = None,
    load_cg_fn: Optional[Callable[[Any], dict[Any, Any]]] = None,
    save_topo_fn: Optional[Callable[[Any, Path], None]] = None,
) -> dict[str, Any]:
    """Run adaptive cyclic bonded fitting and return a JSON-safe summary dict."""
    nsteps_val = int(CFG.fit_cg_nsteps if nsteps is None else nsteps)
    max_cycles_val = int(CFG.fit_max_cycles if max_cycles is None else max_cycles)
    steps_per_cycle_val = int(CFG.fit_steps_per_cycle if steps_per_cycle is None else steps_per_cycle)
    w1_tol_val = float(CFG.fit_w1_tol if w1_tol is None else w1_tol)
    first_dt_val = float(CFG.fit_first_dt if first_dt is None else first_dt)
    spike_tol_val = float(CFG.fit_spike_tol if spike_tol is None else spike_tol)

    wdir_path = Path(CFG.wdir if wdir is None else wdir)
    mol_dir_path = Path(CFG.mol_dir if mol_dir is None else mol_dir)
    cg_dir_path = Path(CFG.cg_dir if cg_dir is None else cg_dir)
    mol_name = str(CFG.molname if molname is None else molname)
    run_name = str(CFG.cg_runname if cg_runname is None else cg_runname)

    itp_path = mol_dir_path / f"{mol_name}.itp"
    pkl_path = wdir_path / "internal_coords.pkl"
    history_path = wdir_path / "fit_history.json"
    log_path = wdir_path / "fitting.log"
    rundir = cg_dir_path / run_name
    backup_dir = rundir / ".best_cg"

    wdir_path.mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s [%(name)s] %(message)s")
    )
    attached_loggers: list[logging.Logger] = []
    for lg in (logger, _STEP6.logger):
        if lg is not None and lg not in attached_loggers:
            lg.addHandler(file_handler)
            attached_loggers.append(lg)

    try:
        if run_md_fn is None:
            def run_md_fn(steps: int, dt: Optional[float], reuse_setup: bool) -> None:
                run_cg_md_subprocess(
                    steps, dt=dt, reuse_setup=reuse_setup, first_dt=first_dt_val, cg_dir=cg_dir_path
                )

        if load_cg_fn is None:
            cg_pdb = rundir / "topology.pdb"
            cg_xtc = rundir / "samples.xtc"

            def load_cg_fn(topo_obj: Any) -> dict[Any, Any]:
                traj = read_cg_trajectory(cg_pdb, cg_xtc, start=0, stop=None, step=1)
                return calculate_internal_coordinates(traj, topo_obj)

        if save_topo_fn is None:
            def save_topo_fn(topo_obj: Any, out_path: Path) -> None:
                topo_obj.to_itp(out_file=out_path)

        current_topo = smartini.topology.read_itp(str(itp_path))
        if not _has_fittable_bonded_terms(current_topo):
            logger.info(
                "[%s] No fittable bonded terms (bonds/angles/dihedrals); skipping CG MD fitting and marking converged.",
                mol_name,
            )
            summary = {
                "mol_id": mol_name,
                "converged": True,
                "cycles_run": 0,
                "max_cycles": max_cycles_val,
                "steps_per_cycle": steps_per_cycle_val,
                "w1_tol": w1_tol_val,
                "best_max_w1": 0.0,
                "initial": None,
                "cycles": [],
                "completed_at": datetime.datetime.now().isoformat(timespec="seconds"),
            }
            _write_history(history_path, summary)
            return summary

        with open(pkl_path, "rb") as fh:
            aa_internal = pickle.load(fh)

        # Initial CG MD evaluation
        logger.info(
            "[%s] Initial CG MD evaluation (nsteps=%d, dt=%.4f ps)",
            mol_name, nsteps_val, first_dt_val,
        )
        run_md_fn(nsteps_val, first_dt_val if first_dt_val > 0 else None, False)
        current_cg = load_cg_fn(current_topo)
        current_metrics = compute_internal_wasserstein(
            aa_internal, current_cg, current_topo, include_per_term=True
        )

        best_topo = copy.deepcopy(current_topo)
        best_cg = current_cg
        best_metrics = current_metrics
        best_score = float(best_metrics["max_mean_w1"])
        _backup_cg_files(rundir, backup_dir)

        logger.info(
            "[%s] Initial W1: bonds=%s | angles=%s | dihedrals=%s | max=%.5f (tol=%.5f)",
            mol_name,
            best_metrics["bond_wass_mean"],
            best_metrics["angle_wass_mean"],
            best_metrics["dihedral_wass_mean"],
            best_score,
            w1_tol_val,
        )

        params = FitParams.from_cfg(CFG)
        controller = AdaptiveFitController(
            params=params,
            min_improve=float(CFG.fit_min_improve),
            alpha_min=float(CFG.alpha_min),
            initial_best=best_score,
        )

        summary: dict[str, Any] = {
            "mol_id": mol_name,
            "converged": best_score < w1_tol_val,
            "cycles_run": 0,
            "max_cycles": max_cycles_val,
            "steps_per_cycle": steps_per_cycle_val,
            "w1_tol": w1_tol_val,
            "best_max_w1": round(best_score, 5),
            "initial": _metrics_summary(best_metrics),
            "cycles": [],
        }
        _write_history(history_path, summary)

        converged = best_score < w1_tol_val
        cycles_run = 0

        try:
            for cycle in range(1, max_cycles_val + 1):
                if converged:
                    break
                cycles_run = cycle
                start_metrics = current_metrics
                params_before = _params_snapshot(controller.params)
                step_records: list[dict[str, Any]] = []
                step_metrics_list: list[dict[str, Any]] = []
                step_diags_list: list[dict[str, dict[Any, tuple[float, float]]]] = []
                md_failed = False
                spiked = False

                logger.info(
                    "[%s] Cycle %d/%d | start max_W1=%.5f | params=%s",
                    mol_name, cycle, max_cycles_val, float(start_metrics["max_mean_w1"]), params_before,
                )

                for step_idx in range(1, steps_per_cycle_val + 1):
                    candidate_topo = update_topology_from_cg_vs_aa(
                        current_topo,
                        aa_internal,
                        current_cg,
                        itp_path,
                        fit_params=controller.params,
                        per_term_w1=current_metrics.get("per_term_w1"),
                        per_term_scale=controller.term_scales,
                    )
                    try:
                        run_md_fn(nsteps_val, None, True)
                    except Exception as exc:
                        logger.warning(
                            "[%s] Cycle %d step %d CG MD failed: %s",
                            mol_name, cycle, step_idx, exc,
                        )
                        md_failed = True
                        break

                    cand_cg = load_cg_fn(candidate_topo)
                    cand_metrics = compute_internal_wasserstein(
                        aa_internal, cand_cg, candidate_topo, include_per_term=True
                    )
                    cand_diags = compute_signed_diagnostics(candidate_topo, aa_internal, cand_cg)

                    current_topo = candidate_topo
                    current_cg = cand_cg
                    current_metrics = cand_metrics

                    step_metrics_list.append(cand_metrics)
                    step_diags_list.append(cand_diags)
                    step_records.append({
                        "step": step_idx,
                        **_metrics_summary(cand_metrics),
                    })

                    cand_score = float(cand_metrics["max_mean_w1"])
                    worst_str = _format_worst_terms(cand_metrics.get("per_term_w1"), top_k=3)
                    logger.info(
                        "[%s]   step %d/%d: bonds=%s | angles=%s | dihedrals=%s | max=%.5f%s",
                        mol_name,
                        step_idx,
                        steps_per_cycle_val,
                        cand_metrics["bond_wass_mean"],
                        cand_metrics["angle_wass_mean"],
                        cand_metrics["dihedral_wass_mean"],
                        cand_score,
                        f" | worst: {worst_str}" if worst_str else "",
                    )

                    if cand_score < best_score:
                        best_score = cand_score
                        best_topo = copy.deepcopy(candidate_topo)
                        best_cg = cand_cg
                        best_metrics = cand_metrics
                        _backup_cg_files(rundir, backup_dir)

                    if cand_score < w1_tol_val:
                        converged = True
                        logger.info(
                            "[%s] Converged at cycle %d step %d: max_W1=%.5f < %.5f",
                            mol_name, cycle, step_idx, cand_score, w1_tol_val,
                        )
                        break

                    if cand_score > best_score + spike_tol_val:
                        logger.warning(
                            "[%s] W1 spiked: %.5f > best %.5f + %.5f; aborting cycle and reverting",
                            mol_name, cand_score, best_score, spike_tol_val,
                        )
                        spiked = True
                        break

                if converged:
                    improved = True
                    diagnosis = "converged"
                    action = "stop"
                else:
                    improved, diagnosis, action = controller.evaluate_cycle(
                        start_metrics=start_metrics,
                        step_metrics=step_metrics_list,
                        step_diags=step_diags_list,
                        md_failed=md_failed,
                        spiked=spiked,
                    )
                    logger.info(
                        "[%s] Cycle %d verdict: improved=%s | diagnosis=%s | action=%s | best_max_W1=%.5f",
                        mol_name, cycle, improved, diagnosis, action, best_score,
                    )
                    if (not improved) or md_failed or spiked or diagnosis == "improved_with_overshoot":
                        current_topo = copy.deepcopy(best_topo)
                        current_cg = best_cg
                        current_metrics = best_metrics
                        save_topo_fn(best_topo, itp_path)
                        _restore_cg_files(backup_dir, rundir)
                        logger.info("[%s] Restored best topology (max_W1=%.5f).", mol_name, best_score)

                cycle_record = {
                    "cycle": cycle,
                    "start_max_w1": start_metrics.get("max_mean_w1"),
                    "params_before": params_before,
                    "params_after": _params_snapshot(controller.params),
                    "steps": step_records,
                    "md_failed": md_failed,
                    "spiked": spiked,
                    "improved": improved,
                    "diagnosis": diagnosis,
                    "action": action,
                    "best_max_w1": round(best_score, 5),
                }
                summary["cycles"].append(cycle_record)
                summary["cycles_run"] = cycles_run
                summary["converged"] = converged
                summary["best_max_w1"] = round(best_score, 5)
                _write_history(history_path, summary)

            # Ensure best topology and matching CG trajectory are active on disk.
            save_topo_fn(best_topo, itp_path)
            _restore_cg_files(backup_dir, rundir)
        finally:
            _clean_backup_dir(backup_dir)

        summary["converged"] = converged
        summary["cycles_run"] = cycles_run
        summary["best_max_w1"] = round(best_score, 5)
        summary["best"] = _metrics_summary(best_metrics)
        summary["completed_at"] = datetime.datetime.now().isoformat(timespec="seconds")
        _write_history(history_path, summary)

        if make_plots:
            plot_internal_coordinates_overlay(
                aa_internal,
                best_cg,
                best_topo,
                output_file=wdir_path / "png" / "cva.png",
            )

        return summary
    finally:
        for lg in attached_loggers:
            lg.removeHandler(file_handler)
        file_handler.close()


def _parse_cli_args(argv: list[str]) -> dict[str, Any]:
    """Parse both positional ``key value`` style and ``--flag`` style arguments."""
    opts: dict[str, Any] = {
        "nsteps": None,
        "max_cycles": None,
        "steps_per_cycle": None,
        "w1_tol": None,
        "first_dt": None,
        "plot": False,
    }
    i = 0
    while i < len(argv):
        tok = argv[i]
        if tok in ("plot", "--plot"):
            opts["plot"] = True
            i += 1
        elif tok in ("nsteps", "--nsteps") and i + 1 < len(argv):
            opts["nsteps"] = int(argv[i + 1])
            i += 2
        elif tok in ("max_cycles", "--max-cycles") and i + 1 < len(argv):
            opts["max_cycles"] = int(argv[i + 1])
            i += 2
        elif tok in ("steps_per_cycle", "--steps-per-cycle") and i + 1 < len(argv):
            opts["steps_per_cycle"] = int(argv[i + 1])
            i += 2
        elif tok in ("w1_tol", "--w1-tol") and i + 1 < len(argv):
            opts["w1_tol"] = float(argv[i + 1])
            i += 2
        elif tok in ("first_dt", "--first-dt") and i + 1 < len(argv):
            opts["first_dt"] = float(argv[i + 1])
            i += 2
        else:
            raise ValueError(f"Unrecognized argument: {tok}")
    return opts


if __name__ == "__main__":
    cli = _parse_cli_args(sys.argv[1:])
    run_smart_fitting(
        nsteps=cli["nsteps"],
        max_cycles=cli["max_cycles"],
        steps_per_cycle=cli["steps_per_cycle"],
        w1_tol=cli["w1_tol"],
        first_dt=cli["first_dt"],
        make_plots=cli["plot"],
    )
