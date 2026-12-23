#!/usr/bin/env python3
"""T2 entry script: fit solid ellipsoid `embryo_envelope` at t0 (and stability at ~100 & ~200 min)
for all 17 embryos, write `data/derived/m1/embryo_envelope/SampleXX.json`, and compute real-nuclei
out-of-bounds rate reference table (`data/derived/m1/envelope_real_oob.csv`).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from embryo4d.audit.envelope import (
    envelope_out_of_bounds,
    envelope_signed_distance,
    fit_embryo_envelope,
)
from embryo4d.config import load_config
from embryo4d.eval.constants import STAGES_MIN, select_eval_frames
from embryo4d.manifest import create_run_dir, get_git_info, hash_paths, write_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Run M1 T2 embryo envelope fitting and real OOB reference.")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config.")
    parser.add_argument("--out-dir", type=str, default=None, help="Override data/derived/m1 output directory.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    git_info = get_git_info(cfg.repo_root)

    derived = cfg.derived_dir
    m1_dir = Path(args.out_dir).resolve() if args.out_dir else (derived / "m1")
    env_dir = m1_dir / "embryo_envelope"
    env_dir.mkdir(parents=True, exist_ok=True)

    traj_csv = derived / "trajectories.csv"
    traj_df = pd.read_csv(traj_csv)
    eval_frames_df = select_eval_frames(traj_df, stages=STAGES_MIN)

    tx_paths: list[Path] = []
    env_paths: list[Path] = []
    env_summaries: list[dict[str, Any]] = []
    oob_rows: list[dict[str, Any]] = []

    for emb in cfg.embryos:
        tx_p = derived / "transforms" / f"{emb}.json"
        tx_paths.append(tx_p)
        tx = json.loads(tx_p.read_text(encoding="utf-8"))
        et = traj_df[traj_df["embryo"] == emb]

        env = fit_embryo_envelope(
            embryo=emb,
            dataset_g_dir=cfg.dataset_g_dir,
            transform_dict=tx,
            embryo_traj_df=et,
            voxel_um=cfg.seg_voxel_um,
            stability_targets_min=(100.0, 200.0),
        )
        out_p = env_dir / f"{emb}.json"
        out_p.write_text(json.dumps(env, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
        env_paths.append(out_p)

        t0_a = env["t0"]["semi_axes_um"]
        st100 = env["stability"]["t_100min"]
        st200 = env["stability"]["t_200min"]
        env_summaries.append(
            {
                "embryo": emb,
                "frame_t0": env["frame_t0"],
                "semi_axes_t0_um": t0_a,
                "mean_semi_axis_t0_um": env["t0"]["mean_semi_axis_um"],
                "fg_vol_t0_um3": env["t0"]["fg_volume_um3"],
                "ell_vol_t0_um3": env["t0"]["ellipsoid_volume_um3"],
                "t100_centroid_shift_um": st100["centroid_shift_norm_um"],
                "t100_semi_axes_um": st100["fit"]["semi_axes_um"],
                "t100_fg_vol_ratio": st100["fg_volume_ratio_vs_t0"],
                "t200_centroid_shift_um": st200["centroid_shift_norm_um"],
                "t200_semi_axes_um": st200["fit"]["semi_axes_um"],
                "t200_fg_vol_ratio": st200["fg_volume_ratio_vs_t0"],
            }
        )

        # Evaluate real nuclear out-of-bounds rate per stage in S (both fixed body-axis coords & centered)
        ef_e = eval_frames_df[eval_frames_df["embryo"] == emb]
        for r in ef_e.itertuples(index=False):
            f_pts = et.loc[et["frame"] == int(r.frame), ["ap", "lr", "dv"]].to_numpy(dtype=np.float64)
            f_pts_cent = f_pts - f_pts.mean(axis=0, keepdims=True)
            oob_fix = envelope_out_of_bounds(f_pts, env)
            oob_cent = envelope_out_of_bounds(f_pts_cent, env)
            sdist_fix = envelope_signed_distance(f_pts, env)
            oob_rows.append(
                {
                    "embryo": emb,
                    "stage_min": int(r.stage_min),
                    "frame": int(r.frame),
                    "n_cells": int(len(f_pts)),
                    "n_oob_fixed": int(oob_fix.sum()),
                    "oob_rate_fixed": float(oob_fix.mean()),
                    "n_oob_centered": int(oob_cent.sum()),
                    "oob_rate_centered": float(oob_cent.mean()),
                    "min_signed_dist_fixed_um": float(sdist_fix.min()),
                    "median_signed_dist_fixed_um": float(np.median(sdist_fix)),
                }
            )

    oob_df = pd.DataFrame(oob_rows)
    oob_csv = m1_dir / "envelope_real_oob.csv"
    oob_df.to_csv(oob_csv, index=False)

    per_emb_oob = oob_df.groupby("embryo", sort=True)[["oob_rate_fixed", "oob_rate_centered"]].mean()
    per_stage_oob = oob_df.groupby("stage_min", sort=True)[["oob_rate_fixed", "oob_rate_centered"]].mean()

    run_dir = create_run_dir(cfg.runs_dir, "run_m1_envelope")
    summary = {
        "n_embryos_fitted": len(env_summaries),
        "embryos": env_summaries,
        "real_oob_overall": {
            "mean_oob_fixed": float(per_emb_oob["oob_rate_fixed"].mean()),
            "median_oob_fixed": float(per_emb_oob["oob_rate_fixed"].median()),
            "max_embryo_oob_fixed": float(per_emb_oob["oob_rate_fixed"].max()),
            "mean_oob_centered": float(per_emb_oob["oob_rate_centered"].mean()),
            "median_oob_centered": float(per_emb_oob["oob_rate_centered"].median()),
            "per_embryo": per_emb_oob.to_dict(orient="index"),
            "per_stage": {int(k): v for k, v in per_stage_oob.to_dict(orient="index").items()},
        },
        "stability_aggregate": {
            "t100_fg_vol_shrink_pct_range": [
                float(100.0 * (1.0 - max(x["t100_fg_vol_ratio"] for x in env_summaries))),
                float(100.0 * (1.0 - min(x["t100_fg_vol_ratio"] for x in env_summaries))),
            ],
            "t200_fg_vol_shrink_pct_range": [
                float(100.0 * (1.0 - max(x["t200_fg_vol_ratio"] for x in env_summaries))),
                float(100.0 * (1.0 - min(x["t200_fg_vol_ratio"] for x in env_summaries))),
            ],
            "t200_centroid_shift_um_range": [
                float(min(x["t200_centroid_shift_um"] for x in env_summaries)),
                float(max(x["t200_centroid_shift_um"] for x in env_summaries)),
            ],
        },
    }
    summary_json = run_dir / "t2_summary.json"
    summary_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")

    manifest_path = write_manifest(
        run_dir=run_dir,
        script_name="run_m1_envelope",
        repo_root=cfg.repo_root,
        params={"voxel_um": cfg.seg_voxel_um, "stability_targets_min": [100.0, 200.0]},
        input_hashes=hash_paths([traj_csv, *tx_paths]),
        output_hashes=hash_paths([*env_paths, oob_csv, summary_json]),
        git_info=git_info,
    )

    print(f"Fitted {len(env_summaries)}/17 embryo envelopes -> {env_dir}")
    print(f"t=200 min fg volume shrinkage: {summary['stability_aggregate']['t200_fg_vol_shrink_pct_range'][0]:.1f}% - {summary['stability_aggregate']['t200_fg_vol_shrink_pct_range'][1]:.1f}%")
    print(f"Real nuclei OOB rate (S=10..200): fixed mean={100*summary['real_oob_overall']['mean_oob_fixed']:.2f}%, centered mean={100*summary['real_oob_overall']['mean_oob_centered']:.2f}%")
    print(f"Summary: {summary_json}")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
