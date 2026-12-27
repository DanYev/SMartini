#!/usr/bin/env python
"""Audit all benchmark molecules and write ``metrics/work/failed.csv``.

Combines explicit per-molecule ``<mol_dir>/failed.json`` markers (written by
the batch runners) with on-disk inspection of AA-MD, bonded-fitting, and FE
artifacts (catching silent SLURM timeouts/OOMs).

Usage:
    python metrics/update_failed.py [--config metrics/config.yaml]
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from metrics.fe_config import apply_work_dir_override, load_config, refresh_failed_csv

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s", force=True)
logger = logging.getLogger("metrics.failed")


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit molecule failures and update work/failed.csv.")
    parser.add_argument("--config", type=str, default=None, help="Path to metrics/config.yaml")
    parser.add_argument("-w", "--work-dir", type=str, default=None, help="Override work_dir (e.g. metrics/mad or mad; auto-matches datasets/<name>/<name>.csv)")
    parser.add_argument(
        "--json-only",
        action="store_true",
        help="Only collect explicit failed.json markers (skip on-disk artifact inference)",
    )
    args = parser.parse_args()

    try:
        cfg = apply_work_dir_override(load_config(args.config), args.work_dir)
    except FileNotFoundError as exc:
        logger.error("%s", exc)
        sys.exit(1)
    rows, out_csv = refresh_failed_csv(cfg, audit_disk=not args.json_only)
    logger.info("Wrote %d failed/incomplete molecule(s) -> %s", len(rows), out_csv)
    for r in rows:
        print(f"  {r['mol_id']:8s} | {r['failed_step']:16s} | {r['error']}")


if __name__ == "__main__":
    main()
