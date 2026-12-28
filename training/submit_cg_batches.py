#!/usr/bin/env python
"""Batch SLURM submission & execution for SMartini pipeline steps 2 -> 3.

Runs ligand preprocessing (``pipeline/2_preprocess_ligand.py``) and initial CG
topology generation (``pipeline/3_gen_cg_topo.py``) for molecules listed in
``training/training_set.csv`` (or any manifest CSV with the same schema),
splitting them into CPU batches of ``n`` molecules (default ``n=200``) via
``reforge.cli.dojob`` / ``sbatch``.

For each molecule, writes ``<work_dir>/molecules/<MOL_ID>/cg_done.json`` with
the assigned Martini 3 bead types, per-bead fragment SMILES, additive ΔG_ow
(sum of ``DELTA_F_TYPES``), experimental ΔG_ow, and residual ``err_add_dg``.
Run with ``--merge`` to collect all cached results into
``<work_dir>/cg_summary.csv`` and ``<work_dir>/failed.csv``.

Usage:
    # Preview batches of n=200 without submitting (skips completed by default)
    python training/submit_cg_batches.py --dry-run

    # Submit all remaining training molecules in batches of 200
    python training/submit_cg_batches.py

    # Run a small subset locally
    python training/submit_cg_batches.py --local --mols TRN00141 TRN05000

    # Merge cached per-molecule results into cg_summary.csv / failed.csv
    python training/submit_cg_batches.py --merge
"""

from __future__ import annotations

import argparse
import csv
import datetime
import importlib.util
import json
import logging
import math
import multiprocessing as mp
import os
import re
import shutil
import subprocess as sp
import sys
import traceback
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from reforge.cli import dojob
from smartini.nonbonded import read_delta_f_types

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s", force=True)
logger = logging.getLogger("training.cg_batch")

TRAINING_DIR = Path(__file__).resolve().parent
PIPELINE_DIR = REPO_ROOT / "pipeline"
GAS_CONSTANT_KJ = 8.314462618e-3
DEFAULT_TEMP_K = 300.0
RT_LN10 = GAS_CONSTANT_KJ * DEFAULT_TEMP_K * math.log(10.0)

SUMMARY_FIELDS = [
    "mol_id",
    "smiles",
    "exp_logp",
    "exp_dg_ow",
    "add_dg",
    "err_add_dg",
    "heavy_atoms",
    "mol_wt",
    "size_bin",
    "n_beads",
    "bead_types",
    "source",
    "inchi_key",
]
FAILED_FIELDS = ["mol_id", "step", "error", "failed_at"]


def _resolve_repo_path(p: str | Path) -> Path:
    path = Path(p)
    return path if path.is_absolute() else (REPO_ROOT / path).resolve()


def _chunked(items: list[Any], size: int) -> list[list[Any]]:
    return [items[i : i + size] for i in range(0, len(items), size)]


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".{path.name}.{os.getpid()}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as fh:
        fh.write(text)
    os.replace(tmp_path, path)


def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    _atomic_write_text(path, json.dumps(data, indent=2) + "\n")


def _atomic_write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".{path.name}.{os.getpid()}.tmp"
    with open(tmp_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})
    os.replace(tmp_path, path)


def _load_mols_file(mols_file: Path) -> list[str]:
    mol_ids: list[str] = []
    with open(mols_file, "r", encoding="utf-8") as fh:
        for line in fh:
            mid = line.strip()
            if mid and not mid.startswith("#"):
                mol_ids.append(mid)
    return mol_ids


def _load_manifest(
    csv_path: Path,
    size_bin: str | None = None,
    mol_ids: list[str] | None = None,
    limit: int | None = None,
) -> list[dict[str, str]]:
    id_set = set(mol_ids) if mol_ids else None
    rows: list[dict[str, str]] = []
    with open(csv_path, "r", newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if size_bin and row.get("size_bin") != size_bin:
                continue
            if id_set is not None and row.get("mol_id") not in id_set:
                continue
            rows.append(row)
    if mol_ids:
        by_id = {r["mol_id"]: r for r in rows}
        rows = [by_id[m] for m in mol_ids if m in by_id]
    if limit is not None:
        rows = rows[:limit]
    return rows


def _is_cg_completed(mol_id: str, molecules_dir: Path) -> bool:
    mol_dir = molecules_dir / mol_id
    return (mol_dir / "cg_done.json").is_file() and (mol_dir / f"{mol_id}_initial.itp").is_file()


def _ensure_pipeline_base_config(
    work_dir: Path,
    molecules_dir: Path,
    use_vsites: bool = False,
    logp_file: str | None = None,
    allow_web: bool = False,
) -> Path:
    root_cfg_path = REPO_ROOT / "config.yaml"
    with open(root_cfg_path, "r", encoding="utf-8") as fh:
        base_data = yaml.safe_load(fh) or {}

    base_data["systems_dir"] = str(molecules_dir.resolve())
    base_data["use_vsites"] = bool(use_vsites)
    base_data["allow_web"] = bool(allow_web)
    if logp_file is not None:
        base_data["logp_file"] = logp_file

    out_cfg = work_dir / "pipeline_base_config.yaml"
    _atomic_write_text(out_cfg, yaml.safe_dump(base_data, sort_keys=False))
    return out_cfg.resolve()


def _prepare_mol_inputs(
    row: dict[str, str],
    csv_path: Path,
    molecules_dir: Path,
    use_vsites: bool = False,
    force: bool = False,
) -> Path:
    mol_id = row["mol_id"]
    mol_dir = molecules_dir / mol_id
    mol_dir.mkdir(parents=True, exist_ok=True)

    input_type = (row.get("input_type") or "smiles").strip().lower()
    mol_cfg: dict[str, Any] = {
        "molname": mol_id,
        "use_vsites": bool(use_vsites),
    }

    target_sdf = mol_dir / f"{mol_id}.sdf"
    sdf_rel = (row.get("sdf_path") or "").strip()
    if input_type == "sdf" and sdf_rel:
        src_sdf = Path(sdf_rel)
        if not src_sdf.is_absolute():
            src_sdf = (csv_path.parent / src_sdf).resolve()
        if not src_sdf.is_file():
            raise FileNotFoundError(f"SDF not found for {mol_id}: {src_sdf}")
        if force or not target_sdf.is_file():
            shutil.copy2(src_sdf, target_sdf)
    else:
        smi = (row.get("smiles") or "").strip()
        if not smi:
            raise ValueError(f"Missing SMILES for {mol_id}")
        mol_cfg["smiles"] = smi
        if force and target_sdf.exists():
            target_sdf.unlink()

    _atomic_write_text(mol_dir / "config.yml", yaml.safe_dump(mol_cfg, sort_keys=False))
    return mol_dir


def _run_pipeline_step(
    script_name: str,
    mol_id: str,
    base_cfg_path: Path,
    timeout: int | None = 180,
    ntomp: int | None = None,
) -> None:
    script_path = PIPELINE_DIR / script_name
    if not script_path.is_file():
        raise FileNotFoundError(f"Missing pipeline script: {script_path}")

    env = os.environ.copy()
    env["SM_MOLNAME"] = mol_id
    env["SM_BASE_CONFIG"] = str(base_cfg_path.resolve())
    env.pop("SM_CONFIG_YML", None)
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{REPO_ROOT}{os.pathsep}{existing_pp}" if existing_pp else str(REPO_ROOT)
    if ntomp is not None:
        env["OMP_NUM_THREADS"] = str(ntomp)

    cmd = [sys.executable, str(script_path)]
    logger.info("[%s] Running %s", mol_id, " ".join(cmd))
    effective_timeout = timeout if (timeout is not None and timeout > 0) else None
    sp.run(cmd, cwd=str(REPO_ROOT), env=env, check=True, timeout=effective_timeout)


def _parse_initial_itp_beads(itp_path: Path) -> list[dict[str, str]]:
    """Extract real CG beads and comment metadata from an ITP ``[atoms]`` section."""
    beads: list[dict[str, str]] = []
    section: str | None = None
    with open(itp_path, "r", encoding="utf-8") as fh:
        for raw in fh:
            code_part = raw.split(";", 1)[0].strip()
            if not code_part or code_part.startswith("#"):
                continue
            m = re.match(r"^\[\s*([^\]]+?)\s*\]$", code_part)
            if m:
                section = m.group(1).strip().lower()
                continue
            if section != "atoms":
                continue
            parts = code_part.split()
            if len(parts) < 7:
                continue
            btype = parts[1].strip()
            if btype.upper().startswith("VS") or btype.startswith("TC0"):
                continue
            comments = [c.strip() for c in raw.split(";")[1:]]
            atom_names = comments[0] if len(comments) >= 1 else ""
            frag_smi = comments[1] if len(comments) >= 2 else ""
            origin = comments[2] if len(comments) >= 3 else ""
            beads.append(
                {
                    "bead_type": btype,
                    "atom_names": atom_names,
                    "fragment_smiles": frag_smi,
                    "logp_origin": origin,
                }
            )
    return beads


def _parse_float(value: str | None) -> float | None:
    if value is None:
        return None
    s = value.strip()
    if not s:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _parse_int(value: str | None) -> int | None:
    if value is None:
        return None
    s = value.strip()
    if not s:
        return None
    try:
        return int(s)
    except ValueError:
        return None


def _load_pipeline_module(mod_name: str, script_path: Path):
    spec = importlib.util.spec_from_file_location(mod_name, str(script_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load pipeline module from {script_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _process_single_mol_worker(
    mol_id: str,
    row: dict[str, str],
    csv_path: Path,
    molecules_dir: Path,
    mol_dir: Path,
    use_vsites: bool,
    logp_file: str | None,
    allow_web: bool,
    force: bool,
    delta_f_map: dict[str, float],
    print_ligand_info_fn: Any,
    gen_aa_molecule_fn: Any,
    ensure_ligand_sdf_fn: Any,
    chem_mod: Any,
    smartini_mod: Any,
    result_queue: Any,
) -> None:
    """Execute steps 2 -> 3 for one molecule inside an isolated forked child."""
    current_step = "prepare_inputs"
    try:
        _prepare_mol_inputs(row, csv_path, molecules_dir, use_vsites=use_vsites, force=force)
        input_type = (row.get("input_type") or "smiles").strip().lower()
        smiles_cfg = None if (input_type == "sdf" and (row.get("sdf_path") or "").strip()) else (row.get("smiles") or "").strip()

        current_step = "2_preprocess_ligand"
        ligand_sdf = ensure_ligand_sdf_fn(mol_dir, mol_id, smiles=smiles_cfg)
        print_ligand_info_fn(ligand_sdf, mol_id)

        current_step = "3_gen_cg_topo"
        mol, raw_mol = gen_aa_molecule_fn(mol_id, from_file=ligand_sdf, use_openff=(not bool(smiles_cfg)))
        smiles_no_iso = chem_mod.MolToSmiles(mol, isomericSmiles=False)
        chem_mod.MolToPDBFile(raw_mol, str(mol_dir / f"{mol_id}_aa.pdb"))

        cg_mol = smartini_mod.solver.CG_molecule(
            mol,
            smiles_no_iso,
            mol_id,
            use_vsites=use_vsites,
            logp_file_name=logp_file or "logP_smi_extended.dat",
            allow_web=allow_web,
            raw_molecule=raw_mol,
        )
        cg_mol.process()

        itp_path = mol_dir / f"{mol_id}_initial.itp"
        pdb_path = mol_dir / f"{mol_id}.pdb"
        map_path = mol_dir / f"{mol_id}.map"
        cg_mol.to_itp(itp_path)
        cg_mol.to_pdb(str(pdb_path))
        cg_mol.output_map(str(map_path))

        current_step = "parse_itp"
        if not itp_path.is_file():
            raise FileNotFoundError(f"Expected initial ITP not produced: {itp_path}")
        beads = _parse_initial_itp_beads(itp_path)
        if not beads:
            raise ValueError(f"No CG beads parsed from {itp_path}")
        bead_types = [b["bead_type"] for b in beads]

        exp_logp = _parse_float(row.get("exp_logp"))
        exp_dg_ow = round(exp_logp * RT_LN10, 4) if exp_logp is not None else None

        missing_types = [bt for bt in bead_types if bt not in delta_f_map]
        if missing_types:
            logger.warning("[%s] Bead types missing from DELTA_F_TYPES: %s", mol_id, missing_types)
            add_dg: float | None = None
            err_add_dg: float | None = None
        else:
            add_dg = round(float(sum(delta_f_map[bt] for bt in bead_types)), 4)
            err_add_dg = round(add_dg - exp_dg_ow, 4) if exp_dg_ow is not None else None

        record: dict[str, Any] = {
            "mol_id": mol_id,
            "smiles": (row.get("smiles") or "").strip(),
            "exp_logp": exp_logp,
            "exp_dg_ow": exp_dg_ow,
            "heavy_atoms": _parse_int(row.get("heavy_atoms")),
            "mol_wt": _parse_float(row.get("mol_wt")),
            "size_bin": (row.get("size_bin") or "").strip(),
            "source": (row.get("source") or "").strip(),
            "inchi_key": (row.get("inchi_key") or "").strip(),
            "n_beads": len(beads),
            "bead_types": bead_types,
            "beads": beads,
            "add_dg": add_dg,
            "err_add_dg": err_add_dg,
            "itp_file": str(itp_path.resolve()),
            "pdb_file": str(pdb_path.resolve()) if pdb_path.is_file() else "",
            "map_file": str(map_path.resolve()) if map_path.is_file() else "",
            "completed_at": datetime.datetime.now().isoformat(timespec="seconds"),
        }
        _atomic_write_json(mol_dir / "cg_done.json", record)
        (mol_dir / "failed.json").unlink(missing_ok=True)
        result_queue.put(("ok", current_step, len(beads), bead_types, add_dg, exp_dg_ow, err_add_dg))
    except (Exception, SystemExit) as exc:
        err_msg = f"SystemExit({exc.code})" if isinstance(exc, SystemExit) else str(exc)
        _atomic_write_json(
            mol_dir / "failed.json",
            {
                "mol_id": mol_id,
                "step": current_step,
                "error": err_msg,
                "failed_at": datetime.datetime.now().isoformat(timespec="seconds"),
            },
        )
        result_queue.put(("err", current_step, err_msg))


def run_cg_batch_worker(
    mol_ids: list[str],
    csv_path: Path,
    work_dir: Path,
    mol_timeout: int = 180,
    use_vsites: bool = False,
    logp_file: str | None = None,
    allow_web: bool = False,
    ntomp: int | None = None,
    force: bool = False,
) -> None:
    molecules_dir = work_dir / "molecules"
    molecules_dir.mkdir(parents=True, exist_ok=True)

    base_cfg_path = work_dir / "pipeline_base_config.yaml"
    if not base_cfg_path.is_file():
        base_cfg_path = _ensure_pipeline_base_config(
            work_dir, molecules_dir, use_vsites=use_vsites, logp_file=logp_file, allow_web=allow_web,
        )

    manifest_rows = _load_manifest(csv_path, mol_ids=mol_ids)
    manifest_by_id = {r["mol_id"]: r for r in manifest_rows}
    delta_f_map = read_delta_f_types()

    # Pre-import RDKit, SMartini, and pipeline step functions ONCE per batch
    if ntomp is not None:
        os.environ["OMP_NUM_THREADS"] = str(ntomp)
    os.environ["SM_BASE_CONFIG"] = str(base_cfg_path.resolve())
    os.environ.pop("SM_CONFIG_YML", None)

    use_fork = "fork" in mp.get_all_start_methods()
    fork_ctx = None
    print_ligand_info_fn = None
    gen_aa_molecule_fn = None
    ensure_ligand_sdf_fn = None
    chem_mod = None
    smartini_mod = None

    if use_fork:
        from rdkit import Chem as _Chem
        import smartini as _smartini
        from smartini.io import ensure_ligand_sdf as _ensure_ligand_sdf

        step2_mod = _load_pipeline_module("smartini_step2_preprocess", PIPELINE_DIR / "2_preprocess_ligand.py")
        step3_mod = _load_pipeline_module("smartini_step3_gen_cg_topo", PIPELINE_DIR / "3_gen_cg_topo.py")
        print_ligand_info_fn = step2_mod.print_ligand_info
        gen_aa_molecule_fn = step3_mod.gen_aa_molecule
        ensure_ligand_sdf_fn = _ensure_ligand_sdf
        chem_mod = _Chem
        smartini_mod = _smartini
        fork_ctx = mp.get_context("fork")

    succeeded: list[str] = []
    failed: list[tuple[str, str]] = []
    per_mol_timeout = (mol_timeout * 2) if (mol_timeout is not None and mol_timeout > 0) else None

    logger.info(
        "Starting CG batch (steps 2 -> 3) of %d molecules (%s..%s) | mode=%s | timeout=%ss | use_vsites=%s",
        len(mol_ids),
        mol_ids[0],
        mol_ids[-1],
        "fork" if use_fork else "subprocess",
        mol_timeout,
        use_vsites,
    )

    for mol_id in mol_ids:
        mol_dir = molecules_dir / mol_id
        if not force and _is_cg_completed(mol_id, molecules_dir):
            logger.info("[%s] Already completed (cg_done.json exists), skipping.", mol_id)
            succeeded.append(mol_id)
            continue

        row = manifest_by_id.get(mol_id)
        if row is None:
            msg = f"mol_id {mol_id} not found in {csv_path}"
            logger.error("[%s] %s", mol_id, msg)
            _atomic_write_json(
                mol_dir / "failed.json",
                {
                    "mol_id": mol_id,
                    "step": "manifest_lookup",
                    "error": msg,
                    "failed_at": datetime.datetime.now().isoformat(timespec="seconds"),
                },
            )
            failed.append((mol_id, msg))
            continue

        if fork_ctx is not None:
            q = fork_ctx.SimpleQueue()
            proc = fork_ctx.Process(
                target=_process_single_mol_worker,
                args=(
                    mol_id,
                    row,
                    csv_path,
                    molecules_dir,
                    mol_dir,
                    use_vsites,
                    logp_file,
                    allow_web,
                    force,
                    delta_f_map,
                    print_ligand_info_fn,
                    gen_aa_molecule_fn,
                    ensure_ligand_sdf_fn,
                    chem_mod,
                    smartini_mod,
                    q,
                ),
            )
            proc.start()
            proc.join(per_mol_timeout)
            if proc.is_alive():
                proc.kill()
                proc.join()
                err_msg = f"TimeoutExpired after {per_mol_timeout}s"
                logger.error("[%s] Failed (timeout): %s", mol_id, err_msg)
                _atomic_write_json(
                    mol_dir / "failed.json",
                    {
                        "mol_id": mol_id,
                        "step": "fork_timeout",
                        "error": err_msg,
                        "failed_at": datetime.datetime.now().isoformat(timespec="seconds"),
                    },
                )
                failed.append((mol_id, err_msg))
                continue

            if not q.empty():
                msg = q.get()
                if msg[0] == "ok":
                    _, _, n_beads, bead_types, add_dg, exp_dg_ow, err_add_dg = msg
                    succeeded.append(mol_id)
                    logger.info(
                        "[%s] Done: %d beads (%s) | add_dg=%s | exp_dg_ow=%s | err=%s",
                        mol_id,
                        n_beads,
                        " ".join(bead_types),
                        add_dg,
                        exp_dg_ow,
                        err_add_dg,
                    )
                else:
                    _, step, err_msg = msg
                    logger.error("[%s] Failed at %s: %s", mol_id, step, err_msg)
                    failed.append((mol_id, f"{step}: {err_msg}"))
                continue

            if proc.exitcode == 0 and _is_cg_completed(mol_id, molecules_dir):
                succeeded.append(mol_id)
            else:
                err_msg = f"Child process exited abnormally (exitcode={proc.exitcode})"
                logger.error("[%s] %s", mol_id, err_msg)
                if not (mol_dir / "failed.json").is_file():
                    _atomic_write_json(
                        mol_dir / "failed.json",
                        {
                            "mol_id": mol_id,
                            "step": "fork_crash",
                            "error": err_msg,
                            "failed_at": datetime.datetime.now().isoformat(timespec="seconds"),
                        },
                    )
                failed.append((mol_id, err_msg))
            continue

        # Subprocess fallback (only when fork start method is unavailable)
        current_step = "prepare_inputs"
        try:
            _prepare_mol_inputs(row, csv_path, molecules_dir, use_vsites=use_vsites, force=force)

            current_step = "2_preprocess_ligand"
            _run_pipeline_step("2_preprocess_ligand.py", mol_id, base_cfg_path, timeout=mol_timeout, ntomp=ntomp)

            current_step = "3_gen_cg_topo"
            _run_pipeline_step("3_gen_cg_topo.py", mol_id, base_cfg_path, timeout=mol_timeout, ntomp=ntomp)

            current_step = "parse_itp"
            itp_path = mol_dir / f"{mol_id}_initial.itp"
            pdb_path = mol_dir / f"{mol_id}.pdb"
            map_path = mol_dir / f"{mol_id}.map"
            if not itp_path.is_file():
                raise FileNotFoundError(f"Expected initial ITP not produced: {itp_path}")

            beads = _parse_initial_itp_beads(itp_path)
            if not beads:
                raise ValueError(f"No CG beads parsed from {itp_path}")
            bead_types = [b["bead_type"] for b in beads]

            exp_logp = _parse_float(row.get("exp_logp"))
            exp_dg_ow = round(exp_logp * RT_LN10, 4) if exp_logp is not None else None

            missing_types = [bt for bt in bead_types if bt not in delta_f_map]
            if missing_types:
                logger.warning("[%s] Bead types missing from DELTA_F_TYPES: %s", mol_id, missing_types)
                add_dg = None
                err_add_dg = None
            else:
                add_dg = round(float(sum(delta_f_map[bt] for bt in bead_types)), 4)
                err_add_dg = round(add_dg - exp_dg_ow, 4) if exp_dg_ow is not None else None

            record = {
                "mol_id": mol_id,
                "smiles": (row.get("smiles") or "").strip(),
                "exp_logp": exp_logp,
                "exp_dg_ow": exp_dg_ow,
                "heavy_atoms": _parse_int(row.get("heavy_atoms")),
                "mol_wt": _parse_float(row.get("mol_wt")),
                "size_bin": (row.get("size_bin") or "").strip(),
                "source": (row.get("source") or "").strip(),
                "inchi_key": (row.get("inchi_key") or "").strip(),
                "n_beads": len(beads),
                "bead_types": bead_types,
                "beads": beads,
                "add_dg": add_dg,
                "err_add_dg": err_add_dg,
                "itp_file": str(itp_path.resolve()),
                "pdb_file": str(pdb_path.resolve()) if pdb_path.is_file() else "",
                "map_file": str(map_path.resolve()) if map_path.is_file() else "",
                "completed_at": datetime.datetime.now().isoformat(timespec="seconds"),
            }
            _atomic_write_json(mol_dir / "cg_done.json", record)
            (mol_dir / "failed.json").unlink(missing_ok=True)
            succeeded.append(mol_id)
            logger.info(
                "[%s] Done: %d beads (%s) | add_dg=%s | exp_dg_ow=%s | err=%s",
                mol_id,
                len(beads),
                " ".join(bead_types),
                add_dg,
                exp_dg_ow,
                err_add_dg,
            )
        except (sp.TimeoutExpired, sp.CalledProcessError, Exception, SystemExit) as exc:
            if isinstance(exc, SystemExit):
                err_msg = f"SystemExit({exc.code})"
            elif isinstance(exc, sp.TimeoutExpired):
                err_msg = f"TimeoutExpired after {exc.timeout}s running {current_step}"
            else:
                err_msg = str(exc)
            logger.error("[%s] Failed at %s: %s", mol_id, current_step, err_msg)
            logger.debug(traceback.format_exc())
            _atomic_write_json(
                mol_dir / "failed.json",
                {
                    "mol_id": mol_id,
                    "step": current_step,
                    "error": err_msg,
                    "failed_at": datetime.datetime.now().isoformat(timespec="seconds"),
                },
            )
            failed.append((mol_id, f"{current_step}: {err_msg}"))

    logger.info(
        "CG batch finished: %d/%d succeeded; %d failed%s",
        len(succeeded),
        len(mol_ids),
        len(failed),
        f" ({', '.join(f'{m}: {e}' for m, e in failed[:5])}{'...' if len(failed) > 5 else ''})" if failed else "",
    )
    if failed and not succeeded:
        sys.exit(1)


def merge_results(work_dir: Path) -> None:
    molecules_dir = work_dir / "molecules"
    if not molecules_dir.is_dir():
        logger.warning("No molecules directory found at %s", molecules_dir)
        return

    summary_rows: list[dict[str, Any]] = []
    for path in sorted(molecules_dir.glob("*/cg_done.json")):
        try:
            rec = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("Could not read %s: %s", path, exc)
            continue
        btypes = rec.get("bead_types") or []
        summary_rows.append(
            {
                "mol_id": rec.get("mol_id", path.parent.name),
                "smiles": rec.get("smiles", ""),
                "exp_logp": "" if rec.get("exp_logp") is None else rec.get("exp_logp"),
                "exp_dg_ow": "" if rec.get("exp_dg_ow") is None else rec.get("exp_dg_ow"),
                "add_dg": "" if rec.get("add_dg") is None else rec.get("add_dg"),
                "err_add_dg": "" if rec.get("err_add_dg") is None else rec.get("err_add_dg"),
                "heavy_atoms": "" if rec.get("heavy_atoms") is None else rec.get("heavy_atoms"),
                "mol_wt": "" if rec.get("mol_wt") is None else rec.get("mol_wt"),
                "size_bin": rec.get("size_bin", ""),
                "n_beads": "" if rec.get("n_beads") is None else rec.get("n_beads"),
                "bead_types": " ".join(btypes) if isinstance(btypes, list) else str(btypes),
                "source": rec.get("source", ""),
                "inchi_key": rec.get("inchi_key", ""),
            }
        )

    failed_rows: list[dict[str, Any]] = []
    for path in sorted(molecules_dir.glob("*/failed.json")):
        try:
            rec = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("Could not read %s: %s", path, exc)
            continue
        failed_rows.append(
            {
                "mol_id": rec.get("mol_id", path.parent.name),
                "step": rec.get("step", ""),
                "error": rec.get("error", ""),
                "failed_at": rec.get("failed_at", ""),
            }
        )

    summary_csv = work_dir / "cg_summary.csv"
    failed_csv = work_dir / "failed.csv"

    _atomic_write_csv(summary_csv, SUMMARY_FIELDS, summary_rows)
    if failed_rows:
        _atomic_write_csv(failed_csv, FAILED_FIELDS, failed_rows)
    elif failed_csv.exists():
        failed_csv.unlink()

    errs = [float(r["err_add_dg"]) for r in summary_rows if r["err_add_dg"] != ""]
    logger.info("Merged %d succeeded molecules -> %s", len(summary_rows), summary_csv)
    if failed_rows:
        logger.info("Merged %d failed molecules -> %s", len(failed_rows), failed_csv)
    else:
        logger.info("No failed molecules found.")
    if errs:
        n = len(errs)
        mae = sum(abs(e) for e in errs) / n
        rmse = math.sqrt(sum(e * e for e in errs) / n)
        bias = sum(errs) / n
        logger.info(
            "Additive ΔG_ow vs exp ΔG_ow (n=%d): MAE=%.3f kJ/mol | RMSE=%.3f kJ/mol | bias=%+.3f kJ/mol",
            n, mae, rmse, bias,
        )


def submit_cg_batches(args: argparse.Namespace, csv_path: Path, work_dir: Path) -> None:
    requested_ids: list[str] | None = None
    if args.mols_file:
        requested_ids = _load_mols_file(_resolve_repo_path(args.mols_file))
    elif args.mols:
        requested_ids = list(args.mols)

    rows = _load_manifest(
        csv_path,
        size_bin=args.size_bin,
        mol_ids=requested_ids,
        limit=args.limit,
    )
    if not rows:
        logger.error("No compounds matched selection in %s", csv_path)
        sys.exit(1)

    molecules_dir = work_dir / "molecules"
    mol_ids = [r["mol_id"] for r in rows]

    if not args.force:
        before = len(mol_ids)
        mol_ids = [m for m in mol_ids if not _is_cg_completed(m, molecules_dir)]
        logger.info("Skipping %d already-completed molecules (%d remaining).", before - len(mol_ids), len(mol_ids))
        if not mol_ids:
            logger.info("All selected molecules are already completed. Use --force to recompute.")
            return

    batches = _chunked(mol_ids, args.batch_size)
    job_script = TRAINING_DIR / "run_cg_job.sh"
    if not job_script.is_file():
        raise FileNotFoundError(f"Missing SLURM wrapper script: {job_script}")

    slurm_log_dir = work_dir / "slurm_logs"
    if not args.dry_run:
        work_dir.mkdir(parents=True, exist_ok=True)
        slurm_log_dir.mkdir(parents=True, exist_ok=True)
        _ensure_pipeline_base_config(
            work_dir, molecules_dir, use_vsites=args.use_vsites, logp_file=args.logp_file, allow_web=args.allow_web,
        )

    logger.info(
        "Prepared %d CG batches (batch_size=%d) covering %d molecules | mode=%s",
        len(batches),
        args.batch_size,
        len(mol_ids),
        "dry-run" if args.dry_run else ("local" if args.local else "slurm"),
    )

    for b_idx, batch in enumerate(batches, start=1):
        tag = f"cg_b{b_idx:03d}_{batch[0]}-{batch[-1]}"
        mols_file = slurm_log_dir / f"{tag}.mols.txt"
        if not args.dry_run:
            _atomic_write_text(mols_file, "\n".join(batch) + "\n")

        py_args = [
            str(TRAINING_DIR / "submit_cg_batches.py"),
            "--run-batch",
            "--csv", str(csv_path.resolve()),
            "--work-dir", str(work_dir.resolve()),
            "--mols-file", str(mols_file.resolve()),
            "--mol-timeout", str(args.mol_timeout),
        ]
        if args.use_vsites:
            py_args.append("--use-vsites")
        if args.logp_file is not None:
            py_args.extend(["--logp-file", args.logp_file])
        if args.allow_web:
            py_args.append("--allow-web")
        if args.cpus is not None:
            py_args.extend(["--cpus", str(args.cpus)])
        if args.force:
            py_args.append("--force")

        sb_kwargs: dict[str, str] = {
            "p": args.partition,
            "q": args.qos,
            "t": args.time,
            "c": str(args.cpus),
            "mem": args.mem,
            "J": tag,
            "o": str(slurm_log_dir / f"{tag}.%A.out"),
            "e": str(slurm_log_dir / f"{tag}.%A.err"),
        }
        if args.gres:
            sb_kwargs["gres"] = args.gres

        if args.dry_run:
            gres_str = f" --gres={args.gres}" if args.gres else ""
            logger.info(
                "[DRY-RUN] Batch %02d/%02d (%d mols: %s..%s): sbatch -p %s -q %s -t %s -c %s --mem=%s%s -J %s %s %s",
                b_idx, len(batches), len(batch), batch[0], batch[-1],
                args.partition, args.qos, args.time, args.cpus, args.mem, gres_str, tag,
                job_script.name, " ".join(py_args),
            )
        else:
            logger.info(
                "Submitting CG batch %02d/%02d (%d mols: %s..%s)...",
                b_idx, len(batches), len(batch), batch[0], batch[-1],
            )
            dojob(not args.local, str(job_script), *py_args, **sb_kwargs)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Submit SMartini pipeline steps 2 -> 3 in SLURM batches (default n=200)."
    )
    parser.add_argument("--csv", type=str, default="training/training_set.csv", help="Manifest CSV (default: training/training_set.csv)")
    parser.add_argument("-w", "--work-dir", type=str, default="training", help="Working directory (default: training)")
    parser.add_argument("-n", "--batch-size", type=int, default=200, help="Molecules per SLURM job (default: 200)")
    parser.add_argument("--mols", nargs="+", default=None, help="Specific mol_id list")
    parser.add_argument("--mols-file", type=str, default=None, help="File containing one mol_id per line")
    parser.add_argument("--size-bin", type=str, default=None, help="Filter manifest by size_bin")
    parser.add_argument("--limit", type=int, default=None, help="Max molecules to include")
    parser.add_argument("--mol-timeout", type=int, default=180, help="Per-step subprocess timeout in seconds (0 = disabled, default: 180)")
    parser.add_argument("--use-vsites", action="store_true", help="Enable virtual sites in CG topology generation")
    parser.add_argument("--logp-file", type=str, default=None, help="Optional logP table filename/path override")
    parser.add_argument("--allow-web", action="store_true", help="Allow online vcclab.org ALOGPS queries for unseen fragments (default: offline)")
    parser.add_argument("--force", action="store_true", help="Re-run even if cg_done.json exists")
    parser.add_argument("--skip-completed", action="store_true", help=argparse.SUPPRESS)
    # SLURM options
    parser.add_argument("--partition", type=str, default="htc", help="SLURM partition (default: htc)")
    parser.add_argument("--qos", type=str, default="public", help="SLURM QoS (default: public)")
    parser.add_argument("--time", type=str, default="04:00:00", help="SLURM wall time (default: 04:00:00)")
    parser.add_argument("--cpus", type=int, default=1, help="SLURM cpus-per-task (default: 1)")
    parser.add_argument("--mem", type=str, default="4G", help="SLURM memory (default: 4G)")
    parser.add_argument("--gres", type=str, default="", help="SLURM gres (default: none / CPU)")
    # Modes
    parser.add_argument("--dry-run", action="store_true", help="Preview batch commands without submitting")
    parser.add_argument("--local", action="store_true", help="Run locally via bash instead of sbatch")
    parser.add_argument("--merge", action="store_true", help="Merge cached cg_done.json files into cg_summary.csv and failed.csv")
    parser.add_argument("--run-batch", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.batch_size < 1:
        parser.error("--batch-size must be >= 1")
    if args.mol_timeout < 0:
        parser.error("--mol-timeout must be >= 0")

    csv_path = _resolve_repo_path(args.csv)
    work_dir = _resolve_repo_path(args.work_dir)

    if args.merge:
        merge_results(work_dir)
        return

    if args.run_batch:
        if args.mols_file:
            mol_ids = _load_mols_file(_resolve_repo_path(args.mols_file))
        elif args.mols:
            mol_ids = list(args.mols)
        else:
            parser.error("--run-batch requires --mols or --mols-file")
        run_cg_batch_worker(
            mol_ids=mol_ids,
            csv_path=csv_path,
            work_dir=work_dir,
            mol_timeout=args.mol_timeout,
            use_vsites=args.use_vsites,
            logp_file=args.logp_file,
            allow_web=args.allow_web,
            ntomp=args.cpus,
            force=args.force,
        )
    else:
        if not csv_path.is_file():
            logger.error("Manifest CSV not found: %s", csv_path)
            sys.exit(1)
        submit_cg_batches(args, csv_path, work_dir)


if __name__ == "__main__":
    main()
