#!/usr/bin/env python3
"""Compute the R-only, M-corrected coverage gate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from embryo4d.config import load_config
from embryo4d.eval.harness_m2 import evaluate, load_harness_data, m1_baseline_specs
from embryo4d.manifest import create_run_dir, get_git_info, hash_paths, write_manifest


M_COV_OFFSET = 0.054
EXPECTED_R_M = 13


def compute_threshold(evaluated: dict[str, Any]) -> dict[str, Any]:
    values: list[dict[str, Any]] = []
    g2_values: list[dict[str, Any]] = []
    for unit in evaluated["units"]:
        m = int(unit["m_by_gen"]["R"])
        if m != EXPECTED_R_M:
            raise RuntimeError(f"R M must be {EXPECTED_R_M}, got {m}")
        for embryo in unit["eval_embryos"]:
            row = next(row for row in evaluated["inner"]["rows"] if row["fold_id"] == unit["fold_id"] and row["embryo"] == embryo and row["generator"] == "R")
            fold_id = int(unit["fold_id"])
            embryo_name = str(embryo)
            values.append({"fold_id": fold_id, "embryo": embryo_name, "coverage_90_macro": float(row["coverage_90_macro"])})
            g2_row: dict[str, Any] = {"fold_id": fold_id, "embryo": embryo_name}
            for field in ("envelope_oob_macro", "overlap_lt_p01_real_macro"):
                if field not in row:
                    raise RuntimeError(f"R fold {fold_id} embryo {embryo_name} missing {field}")
                value = float(row[field])
                if not np.isfinite(value):
                    raise RuntimeError(f"R fold {fold_id} embryo {embryo_name} has non-finite {field}")
                g2_row[field] = value
            g2_values.append(g2_row)
    if len(values) != 51:
        raise RuntimeError(f"expected 51 R fold/embryo values, got {len(values)}")
    raw_values = np.asarray([row["coverage_90_macro"] for row in values], dtype=np.float64)
    if not np.all(np.isfinite(raw_values)):
        raise RuntimeError("R coverage_90_macro contains a non-finite value")
    raw = float(np.percentile(raw_values, 5, method="linear"))
    if not 0.55 <= raw <= 0.75:
        raise RuntimeError(f"raw coverage gate is outside [0.55, 0.75]: {raw}")
    envelope_values = np.asarray([row["envelope_oob_macro"] for row in g2_values], dtype=np.float64)
    overlap_values = np.asarray([row["overlap_lt_p01_real_macro"] for row in g2_values], dtype=np.float64)
    return {
        "values": values,
        "g2_values": g2_values,
        "g2_thr": {
            "envelope_oob_macro": float(np.percentile(envelope_values, 95, method="linear")),
            "overlap_lt_p01_real_macro": float(np.percentile(overlap_values, 95, method="linear")),
        },
        "raw": raw,
        "offset": M_COV_OFFSET,
        "thr_cov90": raw + M_COV_OFFSET,
        "r_m": EXPECTED_R_M,
        "m2_m": 32,
        "commit": get_git_info(Path.cwd()).get("commit"),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--max-workers", type=int, default=1)
    args = parser.parse_args()
    torch.set_num_threads(1)
    cfg = load_config(args.config)
    run_dir = args.run_dir or create_run_dir(cfg.runs_dir, "run_m2_cov90_threshold")
    output = args.output or run_dir / "cov90_threshold.json"
    data = load_harness_data(args.config)
    l0_spec = next(spec for spec in m1_baseline_specs() if spec.name == "L0")
    evaluated = evaluate([l0_spec], "inner", "centered", data, folds=list(range(17)), max_workers=args.max_workers)
    payload = compute_threshold(evaluated)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    manifest_path = write_manifest(
        run_dir=run_dir,
        script_name="run_m2_cov90_threshold",
        repo_root=cfg.repo_root,
        params={"max_workers": int(args.max_workers)},
        input_hashes={},
        output_hashes=hash_paths([output], repo_root=cfg.repo_root),
        git_info=get_git_info(cfg.repo_root),
    )
    print(output)
    print(manifest_path)


if __name__ == "__main__":
    main()
