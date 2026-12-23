#!/usr/bin/env python3
"""Re-evaluate M1 T5 Feasibility Check 1 under spec v1.0.1 (1a, 1b-i, 1b-ii) WITHOUT re-running 17 folds.

Loads an existing full 17-fold `m1_baselines_and_power.json` (preserving the original run untouched),
computes unaligned wall-clock LOO `raw_LOO_med` for both `centered` and `fixed` frames, re-evaluates
all 5 feasibility checks under v1.0.1, writes `data/derived/m1/raw_loo_rs_ratios.csv`, and emits a
new timestamped `m1_baselines_and_power_v101.json` + `manifest.json`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from embryo4d.config import load_config
from embryo4d.eval.constants import STAGES_MIN, select_eval_frames
from embryo4d.eval.runner import (
    _extract_true_stage_positions,
    compute_raw_loo_rmse_over_rs,
    evaluate_feasibility_checks_v101,
)
from embryo4d.manifest import create_run_dir, get_git_info, hash_paths, write_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Re-evaluate M1 Check 1 under spec v1.0.1 from saved 17-fold run.")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config.")
    parser.add_argument(
        "--baselines-json",
        type=str,
        required=True,
        help="Path to existing full 17-fold m1_baselines_and_power.json.",
    )
    parser.add_argument("--out-dir", type=str, default=None, help="Override data/derived/m1 output directory.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    git_info = get_git_info(cfg.repo_root)

    baselines_json = Path(args.baselines_json).resolve()
    data: dict[str, Any] = json.loads(baselines_json.read_text(encoding="utf-8"))

    derived = cfg.derived_dir
    m1_dir = Path(args.out_dir).resolve() if args.out_dir else (derived / "m1")
    m1_dir.mkdir(parents=True, exist_ok=True)

    traj_csv = derived / "trajectories.csv"
    traj_df = pd.read_csv(traj_csv)
    eval_frames_df = select_eval_frames(traj_df, stages=STAGES_MIN)
    embryos = sorted(traj_df["embryo"].astype(str).unique().tolist())

    true_stage_pos = _extract_true_stage_positions(traj_df, eval_frames_df, stages=STAGES_MIN)
    raw_loo = compute_raw_loo_rmse_over_rs(
        true_stage_pos=true_stage_pos,
        rs_tables=data["rs_tables"],
        embryos=embryos,
        stages=STAGES_MIN,
    )

    fc_v101 = evaluate_feasibility_checks_v101(
        results_by_frame=data["eval_results"]["frames"],
        p4_oracle_by_fold=data["eval_results"]["p4_oracle_by_fold"],
        raw_loo_rmse_over_rs=raw_loo,
        eval_embryos=embryos,
        power_out=data.get("power_results"),
    )

    # Export clean stage-by-stage CSV for both centered and fixed frames
    rows: list[dict[str, Any]] = []
    for frame in ("centered", "fixed"):
        rs_map = data["rs_tables"]["r_s_centered_um"] if frame == "centered" else data["rs_tables"]["r_s_fixed_um"]
        r_ph_map = data["eval_results"]["frames"][frame]["P1"]["R"]["stage_median_rmse_over_rs"]
        raw_map = raw_loo[frame]["stage_median"]
        for s in STAGES_MIN:
            rs_v = float(rs_map[str(s)] if str(s) in rs_map else rs_map[s])
            r_ph_v = float(r_ph_map[str(s)] if str(s) in r_ph_map else r_ph_map[s])
            raw_v = float(raw_map[s])
            rows.append(
                {
                    "frame": frame,
                    "stage_min": int(s),
                    "r_s_um": rs_v,
                    "raw_loo_median_ratio": raw_v,
                    "r_phase_median_ratio": r_ph_v,
                    "phase_minus_raw_ratio": r_ph_v - raw_v,
                }
            )
    raw_csv = m1_dir / "raw_loo_rs_ratios.csv"
    pd.DataFrame(rows).to_csv(raw_csv, index=False)

    # Save augmented v1.0.1 JSON without mutating the original run directory
    data_out = dict(data)
    data_out["spec_version"] = "v1.0.1"
    data_out["source_baselines_json"] = str(baselines_json.relative_to(cfg.repo_root))
    data_out["eval_results"] = dict(data["eval_results"])
    data_out["eval_results"]["raw_loo_rmse_over_rs"] = raw_loo
    data_out["eval_results"]["feasibility_checks"] = fc_v101

    run_dir = create_run_dir(cfg.runs_dir, "recheck_m1_feasibility_v101")
    out_json = run_dir / "m1_baselines_and_power_v101.json"
    out_json.write_text(json.dumps(data_out, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")

    manifest_path = write_manifest(
        run_dir=run_dir,
        script_name="recheck_m1_feasibility_v101",
        repo_root=cfg.repo_root,
        params={"baselines_json": str(baselines_json.relative_to(cfg.repo_root)), "spec_version": "v1.0.1"},
        input_hashes=hash_paths([baselines_json, traj_csv]),
        output_hashes=hash_paths([raw_csv, out_json]),
        git_info=git_info,
    )

    print("=== FEASIBILITY CHECKS (v1.0.1) ===")
    for k in (
        "check_1_p1_baseline_and_R_sanity",
        "check_2_p3_p4_discriminative",
        "check_3_p2_discriminative",
        "check_4_p3_blocks_mean_collapse",
        "check_5_p4_headroom",
    ):
        print(f"  {k}: {'PASS' if fc_v101[k]['passed'] else 'FAIL'} -> {fc_v101[k]}")
    print(f"ALL 5 PASSED: {fc_v101['all_5_passed']} | STOP FOR AUTHOR: {fc_v101['stop_for_author_decision']}")
    print(f"CSV: {raw_csv}")
    print(f"JSON: {out_json}")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
