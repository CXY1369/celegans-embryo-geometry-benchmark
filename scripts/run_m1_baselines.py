#!/usr/bin/env python3
"""T3/T5/T6 entry script: compute R_s & holdout branches, run all 6 baselines across 17 LOOCV folds
(centered & fixed frames), run all 5 feasibility checks, and run T6 joint 4-endpoint + Holm power simulation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from embryo4d.config import load_config
from embryo4d.eval.constants import (
    DEFAULT_SEEDS,
    DELTA_PRIMARY,
    HOLM_ALPHA,
    POWER_SIMULATIONS,
    STAGES_MIN,
    compute_rs_tables,
    select_eval_frames,
    select_holdout_branches,
)
from embryo4d.eval.power import run_t6_power_simulation
from embryo4d.eval.runner import evaluate_all_baselines_m1, evaluate_feasibility_checks_v101
from embryo4d.io.cshaper import read_stat_csv
from embryo4d.manifest import create_run_dir, get_git_info, hash_paths, write_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Run M1 T3 constants, T5 baselines + feasibility checks, and T6 power.")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config.")
    parser.add_argument("--out-dir", type=str, default=None, help="Override data/derived/m1 output directory.")
    parser.add_argument("--n-power-sims", type=int, default=POWER_SIMULATIONS, help="Monte Carlo sims for T6 power.")
    parser.add_argument("--skip-power", action="store_true", help="Skip T6 power simulation.")
    parser.add_argument(
        "--folds",
        nargs="+",
        default=None,
        help="Optional subset of test embryos to re-run (e.g. --folds Sample04 Sample05) for independent audit.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Number of parallel worker processes across (frame, fold) tasks (default: auto up to 8; 1 = sequential).",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    git_info = get_git_info(cfg.repo_root)

    derived = cfg.derived_dir
    m1_dir = Path(args.out_dir).resolve() if args.out_dir else (derived / "m1")
    m1_dir.mkdir(parents=True, exist_ok=True)

    traj_csv = derived / "trajectories.csv"
    cells_csv = derived / "cells.csv"
    events_csv = derived / "events.csv"
    lref_csv = derived / "lineage_reference.csv"
    fate_json = derived / "sample04_fate_h.json"

    traj_df = pd.read_csv(traj_csv)
    cells_df = pd.read_csv(cells_csv)
    events_df = pd.read_csv(events_csv)
    lref_df = pd.read_csv(lref_csv)
    fate_h_map = json.loads(fate_json.read_text(encoding="utf-8"))["cell_to_fate_name"]

    stat_paths: list[Path] = []
    stat_by_embryo: dict[str, pd.DataFrame] = {}
    tx_paths: list[Path] = []
    tx_by_embryo: dict[str, dict[str, Any]] = {}
    env_paths: list[Path] = []
    env_by_embryo: dict[str, dict[str, Any]] = {}

    for emb in cfg.embryos:
        sp = cfg.dataset_g_dir / emb / f"{emb}_Stat.csv"
        stat_paths.append(sp)
        stat_by_embryo[emb] = read_stat_csv(sp)

        tp = derived / "transforms" / f"{emb}.json"
        tx_paths.append(tp)
        tx_by_embryo[emb] = json.loads(tp.read_text(encoding="utf-8"))

        ep = m1_dir / "embryo_envelope" / f"{emb}.json"
        if not ep.is_file():
            ep = derived / "m1" / "embryo_envelope" / f"{emb}.json"
        if not ep.is_file():
            raise FileNotFoundError(f"Missing T2 embryo envelope {ep}; run scripts/run_m1_envelope.py first.")
        env_paths.append(ep)
        env_by_embryo[emb] = json.loads(ep.read_text(encoding="utf-8"))

    # T3 constants: eval frames, pairwise R_s tables, holdout branches
    eval_frames_df = select_eval_frames(traj_df, stages=STAGES_MIN)
    rs_tables = compute_rs_tables(traj_df, eval_frames_df, stages=STAGES_MIN)
    holdout_info = select_holdout_branches(
        cells_df=cells_df,
        events_df=events_df,
        traj_df=traj_df,
        lineage_ref_df=lref_df,
        eval_frames_df=eval_frames_df,
        seed=DEFAULT_SEEDS["holdout_branch_selection"],
    )

    # Save R_s table CSV
    rs_rows = [
        {
            "stage_min": st["stage_min"],
            "n_pairs": st["n_pairs"],
            "r_s_centered_um": st["r_s_centered_um"],
            "r_s_fixed_um": st["r_s_fixed_um"],
            "n_cells_median": st["n_cells_median"],
            "n_cells_min": st["n_cells_min"],
            "n_cells_max": st["n_cells_max"],
            "pairwise_shared_median": st["pairwise_shared_median"],
            "pairwise_shared_min": st["pairwise_shared_min"],
            "all_17_shared_count": st["all_17_shared_count"],
        }
        for st in rs_tables["stages"]
    ]
    rs_csv = m1_dir / "rs_table.csv"
    pd.DataFrame(rs_rows).to_csv(rs_csv, index=False)

    # T5: Run all 6 baselines across 17 folds (centered & fixed)
    eval_out = evaluate_all_baselines_m1(
        traj_df=traj_df,
        cells_df=cells_df,
        events_df=events_df,
        eval_frames_df=eval_frames_df,
        rs_tables=rs_tables,
        holdout_info=holdout_info,
        stat_by_embryo=stat_by_embryo,
        envelopes_by_embryo=env_by_embryo,
        fate_h_map=fate_h_map,
        transforms_by_embryo=tx_by_embryo,
        seeds=DEFAULT_SEEDS,
        stages=STAGES_MIN,
        subset_folds=args.folds,
        max_workers=args.workers,
    )

    eval_embs = sorted(args.folds) if args.folds else sorted(cfg.embryos)

    # T6: Joint 4-endpoint + Holm power simulation on primary centered frame (only on full 17 folds)
    power_out = None
    if not args.skip_power and args.folds is None:
        cent = eval_out["frames"]["centered"]
        embs = sorted(cfg.embryos)
        p1_d = np.array([cent["P1"]["L0"]["delta_vs_R_per_embryo"][e] - DELTA_PRIMARY for e in embs], dtype=np.float64)
        p2_d = np.array([cent["P2"]["L2_pooled"]["diff_vs_ancestor_per_embryo"][e] for e in embs], dtype=np.float64)
        p3_r = np.array([cent["P3"]["R"]["local_diff_vs_L0_per_embryo"][e] for e in embs], dtype=np.float64)
        p4_r = np.array([cent["P4"]["R"]["1.0"]["f1_diff_vs_L0_per_embryo"][e] for e in embs], dtype=np.float64)
        p3_l2 = np.array([cent["P3"]["L2"]["local_diff_vs_L0_per_embryo"][e] for e in embs], dtype=np.float64)
        p4_l2 = np.array([cent["P4"]["L2"]["1.0"]["f1_diff_vs_L0_per_embryo"][e] for e in embs], dtype=np.float64)

        power_out = run_t6_power_simulation(
            emp_diffs_primary_scale={"P1": p1_d, "P2": p2_d, "P3": p3_r, "P4": p4_r},
            emp_diffs_l2_scale={"P1": p1_d, "P2": p2_d, "P3": p3_l2, "P4": p4_l2},
            directions={"P1": "less", "P2": "less", "P3": "less", "P4": "greater"},
            n_sims=int(args.n_power_sims),
            alpha=HOLM_ALPHA,
            seed=DEFAULT_SEEDS["power_simulation"],
        )

        # Re-evaluate feasibility checks with T6 power MDE comparison attached cleanly
        eval_out["feasibility_checks"] = evaluate_feasibility_checks_v101(
            results_by_frame=eval_out["frames"],
            p4_oracle_by_fold=eval_out["p4_oracle_by_fold"],
            raw_loo_rmse_over_rs=eval_out["raw_loo_rmse_over_rs"],
            eval_embryos=eval_embs,
            power_out=power_out,
        )

    # Export clean CSV tables to data/derived/m1/
    # 1) Per-embryo primary endpoints table
    prim_rows: list[dict[str, Any]] = []
    for frame in ("centered", "fixed"):
        fr_d = eval_out["frames"][frame]
        for g_name in ("R", "L0", "L0_mean", "L1", "L2", "L2_B1"):
            for e in eval_embs:
                prim_rows.append(
                    {
                        "frame": frame,
                        "generator": g_name,
                        "embryo": e,
                        "p1_delta_vs_R": fr_d["P1"][g_name]["delta_vs_R_per_embryo"][e],
                        "p1_delta_vs_L0": fr_d["P1"][g_name]["delta_vs_L0_per_embryo"][e],
                        "p3_local": fr_d["P3"][g_name]["local_per_embryo"][e],
                        "p3_local_diff_vs_L0": fr_d["P3"][g_name]["local_diff_vs_L0_per_embryo"][e],
                        "p3_full": fr_d["P3"][g_name]["full_per_embryo"][e],
                        "p3_full_diff_vs_L0": fr_d["P3"][g_name]["full_diff_vs_L0_per_embryo"][e],
                        "p4_f1_1p0": fr_d["P4"][g_name]["1.0"]["f1_per_embryo"][e],
                        "p4_f1_1p0_diff_vs_L0": fr_d["P4"][g_name]["1.0"]["f1_diff_vs_L0_per_embryo"][e],
                        "p4_f1_0p5": fr_d["P4"][g_name]["0.5"]["f1_per_embryo"][e],
                        "p4_f1_2p0": fr_d["P4"][g_name]["2.0"]["f1_per_embryo"][e],
                    }
                )
    prim_csv = m1_dir / "baselines_primary_per_embryo.csv"
    pd.DataFrame(prim_rows).to_csv(prim_csv, index=False)

    # 2) P2 per-embryo holdout table
    p2_rows: list[dict[str, Any]] = []
    for frame in ("centered", "fixed"):
        fr_p2 = eval_out["frames"][frame]["P2"]
        for g_name in ("R", "ancestor", "L2_pooled"):
            for e in eval_embs:
                p2_rows.append(
                    {
                        "frame": frame,
                        "generator": g_name,
                        "embryo": e,
                        "p2_diff_vs_ancestor_eq8": fr_p2[g_name]["diff_vs_ancestor_per_embryo"][e],
                    }
                )
    p2_csv = m1_dir / "baselines_p2_per_embryo.csv"
    pd.DataFrame(p2_rows).to_csv(p2_csv, index=False)

    # 3) Per-stage guardrail & RMSE/R_s summary CSV
    stage_rows: list[dict[str, Any]] = []
    for frame in ("centered", "fixed"):
        fr_p1 = eval_out["frames"][frame]["P1"]
        for g_name in ("R", "L0", "L0_mean", "L1", "L2", "L2_B1"):
            for s in STAGES_MIN:
                stage_rows.append(
                    {
                        "frame": frame,
                        "generator": g_name,
                        "stage_min": int(s),
                        "median_rmse_over_rs": fr_p1[g_name]["stage_median_rmse_over_rs"][int(s)],
                        "median_excess_vs_R": fr_p1[g_name]["stage_median_excess_vs_R"][int(s)],
                    }
                )
    stage_csv = m1_dir / "baselines_stage_summary.csv"
    pd.DataFrame(stage_rows).to_csv(stage_csv, index=False)

    # 4) P4 per-fold calibration & oracle table
    p4_fold_rows: list[dict[str, Any]] = []
    cent_p4 = eval_out["frames"]["centered"]["P4"]
    for thr in ("1.0", "0.5", "2.0"):
        for e in eval_embs:
            cal = eval_out["p4_calibration_by_fold"][e][thr]
            ora = eval_out["p4_oracle_by_fold"][e][thr]
            p4_fold_rows.append(
                {
                    "threshold_um2": float(thr),
                    "test_embryo": e,
                    "db_lt16_um": cal["db_by_bin"]["<16"],
                    "db_16_64_um": cal["db_by_bin"]["16-64"],
                    "db_64_180_um": cal["db_by_bin"]["64-180"],
                    "db_gt180_um": cal["db_by_bin"][">180"],
                    "ref_positive_rate_macro": ora["ref_positive_rate_macro"],
                    "mean_v_eval_nodes": ora["mean_v_eval_nodes"],
                    "mean_ref_edges": ora["mean_ref_edges"],
                    "oracle_f1_macro": ora["oracle_f1_macro"],
                    "oracle_jaccard_macro": ora["oracle_jaccard_macro"],
                    "R_f1_macro": cent_p4["R"][thr]["f1_per_embryo"][e],
                    "L0_f1_macro": cent_p4["L0"][thr]["f1_per_embryo"][e],
                    "L1_f1_macro": cent_p4["L1"][thr]["f1_per_embryo"][e],
                    "L2_f1_macro": cent_p4["L2"][thr]["f1_per_embryo"][e],
                }
            )
    p4_csv = m1_dir / "p4_fold_calibration.csv"
    pd.DataFrame(p4_fold_rows).to_csv(p4_csv, index=False)

    # 5) L1 same-name diagnostic CSV
    l1_rows: list[dict[str, Any]] = []
    for frame in ("centered", "fixed"):
        for qtype in ("rollout_generated_mother_pos", "true_test_mother_pos"):
            for g, st in sorted(eval_out["l1_same_name_diagnostic"][frame][qtype].items()):
                l1_rows.append(
                    {
                        "frame": frame,
                        "query_source": qtype,
                        "generation": int(g),
                        "n_queries": int(st["n_queries"]),
                        "mean_same_name_frac": float(st["mean_same_name_frac"]),
                        "median_same_name_frac": float(st["median_same_name_frac"]),
                    }
                )
    l1_csv = m1_dir / "l1_same_name_diagnostic.csv"
    pd.DataFrame(l1_rows).to_csv(l1_csv, index=False)

    # 6) Fixed-frame centroid error by stage (the trajectory-level secondary check)
    centroid_rows: list[dict[str, Any]] = []
    for generator, summary in eval_out["frames"]["fixed"]["secondary"].items():
        for stage_min, error_um in summary["centroid_error_by_stage_mean"].items():
            centroid_rows.append(
                {
                    "frame": "fixed",
                    "generator": generator,
                    "stage_min": int(stage_min),
                    "centroid_error_um_mean": float(error_um),
                }
            )
    centroid_csv = m1_dir / "centroid_error_fixed_by_stage.csv"
    pd.DataFrame(centroid_rows).to_csv(centroid_csv, index=False)

    # Write full JSON & manifest into runs/run_m1_baselines/<ts>/
    run_dir = create_run_dir(cfg.runs_dir, "run_m1_baselines")
    payload = {
        "rs_tables": rs_tables,
        "holdout_info": holdout_info,
        "eval_results": eval_out,
        "power_results": power_out,
    }
    out_json = run_dir / "m1_baselines_and_power.json"
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")

    manifest_path = write_manifest(
        run_dir=run_dir,
        script_name="run_m1_baselines",
        repo_root=cfg.repo_root,
        params={"seeds": DEFAULT_SEEDS, "n_power_sims": int(args.n_power_sims), "skip_power": bool(args.skip_power)},
        input_hashes=hash_paths([traj_csv, cells_csv, events_csv, lref_csv, fate_json, *stat_paths, *tx_paths, *env_paths], repo_root=cfg.repo_root),
        output_hashes=hash_paths([rs_csv, prim_csv, p2_csv, stage_csv, p4_csv, l1_csv, centroid_csv, out_json], repo_root=cfg.repo_root),
        git_info=git_info,
    )

    fc = eval_out["feasibility_checks"]
    print("=== FEASIBILITY CHECKS (5/5 REQUIRED BEFORE REGISTRATION FREEZE) ===")
    for k in (
        "check_1_p1_baseline_and_R_sanity",
        "check_2_p3_p4_discriminative",
        "check_3_p2_discriminative",
        "check_4_p3_blocks_mean_collapse",
        "check_5_p4_headroom",
    ):
        print(f"  {k}: {'PASS' if fc[k]['passed'] else 'FAIL'} -> {fc[k]}")
    print(f"ALL 5 PASSED: {fc['all_5_passed']} | STOP FOR AUTHOR: {fc['stop_for_author_decision']}")
    print(f"Full results JSON: {out_json}")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
