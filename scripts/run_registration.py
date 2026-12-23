#!/usr/bin/env python3
"""T3 & T4 entry script: extract SegCell centroids, fit CD->SegCell affine transforms,
build right-handed body-axis frames (ap, lr, dv), run chirality/drift/SD1 checks,
and write `data/derived/transforms/SampleXX.json` + `data/derived/seg_centroids.csv`.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from embryo4d.config import load_config
from embryo4d.io.cshaper import (
    list_segcell_files,
    read_cd,
    read_lostcell_dir,
    read_name_dictionary,
    verify_cd_sha256,
)
from embryo4d.manifest import create_run_dir, hash_paths, write_manifest
from embryo4d.registration.affine import (
    apply_affine,
    extract_embryo_seg_centroids,
    fit_cd_to_seg_affine,
)
from embryo4d.registration.body_axes import (
    check_axis_drift,
    check_chirality,
    compute_body_axis_transform,
    cross_validate_with_sd1,
)


def _clean_json(obj: Any) -> Any:
    """Recursively convert NaN/Inf to None and numpy scalars to native Python types."""
    if isinstance(obj, dict):
        return {k: _clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean_json(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if not np.isfinite(v) else v
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return _clean_json(obj.tolist())
    return obj


def main() -> None:
    parser = argparse.ArgumentParser(description="Run T3 affine registration and T4 body-axis alignment.")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config.")
    parser.add_argument("--embryos", nargs="+", default=None, help="Subset of embryos (default: all 17).")
    parser.add_argument("--out-dir", type=str, default=None, help="Derived output directory override.")
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 4), help="Process pool workers.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    embryos = list(args.embryos) if args.embryos else list(cfg.embryos)
    derived_dir = Path(args.out_dir).resolve() if args.out_dir else cfg.derived_dir
    transforms_dir = derived_dir / "transforms"
    transforms_dir.mkdir(parents=True, exist_ok=True)

    # 1. Verify CD SHA256 against CD/SHA256SUMS
    sha_report = verify_cd_sha256(cfg.cd_dir, embryos=embryos)
    sha_mismatches = [k for k, v in sha_report.items() if not v["match"]]
    if sha_mismatches:
        raise RuntimeError(f"CD SHA256 mismatch for: {sha_mismatches}")

    name_dict_path = cfg.dataset_g_dir / "name_dictionary.csv"
    name_dict = read_name_dictionary(name_dict_path)

    # Load Standard Dataset 1 frame 1 for T4 cross-validation if present
    sd1_csv = cfg.derived_dir / "standard_ds1" / "frame_01.csv"
    sd1_df = pd.read_csv(sd1_csv) if sd1_csv.is_file() else None

    all_seg_body_dfs: list[pd.DataFrame] = []
    all_frame_res_dfs: list[pd.DataFrame] = []
    embryo_summaries: list[dict[str, Any]] = []
    input_files: list[Path] = [name_dict_path, cfg.cd_dir / "SHA256SUMS"]
    if sd1_csv.is_file():
        input_files.append(sd1_csv)
    output_files: list[Path] = []

    stop_alerts: list[str] = []

    for embryo in embryos:
        cd_path = cfg.cd_dir / f"CD{embryo}.txt"
        input_files.append(cd_path)
        cd_df = read_cd(cd_path)
        lost_by_frame = read_lostcell_dir(cfg.dataset_g_dir, embryo, name_dict)

        # Record first & last SegCell files + all CD files (hashing ~2,800 gzipped NIfTIs takes ~1.5s;
        # hash every SegCell file used so manifest input hashes are 100% complete per Section 1 rule!)
        seg_files = list_segcell_files(cfg.dataset_g_dir, embryo)
        input_files.extend(seg_files.values())

        # T3 Step 1: extract SegCell physical centroids & foreground centroids
        seg_df, fg_df, unknown_labels = extract_embryo_seg_centroids(
            dataset_g_dir=cfg.dataset_g_dir,
            embryo=embryo,
            name_dict=name_dict,
            voxel_um=cfg.seg_voxel_um,
            max_workers=args.workers,
        )
        if unknown_labels:
            stop_alerts.append(f"{embryo}: unknown SegCell labels {unknown_labels[:10]}")

        # T3 Steps 2-4: least-squares affine fit on all same-frame, same-cell, non-lost pairs
        fit = fit_cd_to_seg_affine(embryo, cd_df, seg_df, lost_by_frame)
        if not fit.scale_check_passed:
            stop_alerts.append(
                f"SECTION 6 #2 STOP: {embryo} T3 axis scales out of sanity range: {fit.axis_scales_um}"
            )

        fr_df = fit.frame_residuals.copy()
        fr_df.insert(0, "embryo", embryo)
        all_frame_res_dfs.append(fr_df)

        # T4 Step 1: map CD into SegCell physical coordinates
        cd_seg_pts = apply_affine(
            cd_df[["cd_x", "cd_y", "cd_z"]].to_numpy(dtype=np.float64),
            fit.affine_4x4,
        )
        cd_seg_df = cd_df[["frame", "cell"]].copy()
        cd_seg_df["seg_x"] = cd_seg_pts[:, 0]
        cd_seg_df["seg_y"] = cd_seg_pts[:, 1]
        cd_seg_df["seg_z"] = cd_seg_pts[:, 2]

        # T4 Steps 2-5: right-handed body-axis rotation (det=+1) and foreground centroid origin
        body_tx = compute_body_axis_transform(embryo, cd_seg_df, fg_df, max_axis_frames=3)

        # Transform CD nuclei into body axes for T4 checks
        cd_body_pts = body_tx.transform(cd_seg_pts)
        cd_body_df = cd_df[["frame", "cell"]].copy()
        cd_body_df["t_min"] = (cd_body_df["frame"] - body_tx.frame_t0) * cfg.dt_min_group1
        cd_body_df["ap"] = cd_body_pts[:, 0]
        cd_body_df["lr"] = cd_body_pts[:, 1]
        cd_body_df["dv"] = cd_body_pts[:, 2]

        # Transform SegCell centroids into body axes (Section 4 `seg_centroids.csv`)
        seg_body_pts = body_tx.transform(
            seg_df[["seg_x", "seg_y", "seg_z"]].to_numpy(dtype=np.float64)
        )
        seg_body_df = pd.DataFrame(
            {
                "embryo": embryo,
                "frame": seg_df["frame"].astype(np.int64),
                "cell": seg_df["cell"].astype(str),
                "ap": seg_body_pts[:, 0],
                "lr": seg_body_pts[:, 1],
                "dv": seg_body_pts[:, 2],
                "n_voxels": seg_df["n_voxels"].astype(np.int64),
            }
        )
        all_seg_body_dfs.append(seg_body_df)

        # T4 Step 7: chirality check (17/17 must be positive without any reflection)
        chirality = check_chirality(cd_body_df)
        if not chirality["passed"]:
            stop_alerts.append(
                f"SECTION 6 #1 STOP: {embryo} chirality failed without reflection: {chirality}"
            )

        # T4 Step 8: late-stage PCA axis drift
        drift = check_axis_drift(cd_body_df)

        # T4 Step 9: Standard Dataset 1 cross-validation
        sd1_val = (
            cross_validate_with_sd1(cd_body_df, sd1_df, frame_t0=body_tx.frame_t0, embryo=embryo)
            if sd1_df is not None
            else None
        )
        if sd1_val is not None and not (
            sd1_val["ours_t0_signs_ok"] and sd1_val["ap_signs_match"] and sd1_val["dv_signs_match"]
        ):
            stop_alerts.append(
                f"SECTION 6 #1 STOP: {embryo} AP/DV signs disagree with Standard Dataset 1: {sd1_val}"
            )

        # Save transforms/SampleXX.json (deterministic, no timestamps inside)
        tx_payload = _clean_json(
            {
                "embryo": embryo,
                "affine_cd_to_seg": fit.affine_4x4.tolist(),
                "affine_fit": fit.to_summary_dict(),
                "rotation_seg_to_body": body_tx.rotation_3x3.tolist(),
                "rotation_orthogonality_err": body_tx.orthogonality_err,
                "rotation_det": body_tx.det_r,
                "origin_um": body_tx.origin_um.tolist(),
                "nuc4_offset_um": body_tx.nuc4_offset_um.tolist(),
                "t0_fg_n_voxels": body_tx.t0_fg_n_voxels,
                "frame_t0": body_tx.frame_t0,
                "axis_frames": body_tx.axis_frames,
                "four_cell_frames": body_tx.four_cell_frames,
                "chirality": chirality,
                "drift": drift,
                "sd1_cross_validation": sd1_val,
            }
        )
        tx_path = transforms_dir / f"{embryo}.json"
        tx_path.write_text(json.dumps(tx_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        output_files.append(tx_path)

        embryo_summaries.append(
            {
                "embryo": embryo,
                "n_pairs": fit.n_pairs,
                "rmse_um": fit.rmse_um,
                "scale_x": fit.axis_scales_um["x"],
                "scale_y": fit.axis_scales_um["y"],
                "scale_z": fit.axis_scales_um["z"],
                "det": fit.det,
                "frame_t0": body_tx.frame_t0,
                "n_four_cell_frames": len(body_tx.four_cell_frames),
                "axis_frames": body_tx.axis_frames,
                "nuc4_offset_norm_um": float(np.linalg.norm(body_tx.nuc4_offset_um)),
                "ortho_err": body_tx.orthogonality_err,
                "det_r": body_tx.det_r,
                "chirality_aba_lr_um": chirality["abar_minus_abal_lr_um"],
                "chirality_abp_lr_um": chirality["abpr_minus_abpl_lr_um"],
                "sd1_raw_rmsd_um": sd1_val["raw_rmsd_um"] if sd1_val else None,
                "sd1_scaled_rmsd_um": sd1_val["scaled_rmsd_um"] if sd1_val else None,
                "sd1_kabsch_deg": sd1_val["kabsch_angle_deg"] if sd1_val else None,
            }
        )
        print(
            f"[{embryo}] pairs={fit.n_pairs:5d} rmse={fit.rmse_um:.4f}um "
            f"scales=({fit.axis_scales_um['x']:.4f},{fit.axis_scales_um['y']:.4f},{fit.axis_scales_um['z']:.4f}) "
            f"det={fit.det:+.6f} t0={body_tx.frame_t0} "
            f"chiral=({chirality['abar_minus_abal_lr_um']:+.2f},{chirality['abpr_minus_abpl_lr_um']:+.2f}) "
            f"sd1_rmsd={sd1_val['scaled_rmsd_um'] if sd1_val else float('nan'):.3f}um"
        )

    # Cross-embryo checks
    dets = [s["det"] for s in embryo_summaries]
    det_signs = {1 if d > 0 else -1 for d in dets}
    if len(det_signs) != 1:
        stop_alerts.append(f"SECTION 6 #1/#2 STOP: T3 affine determinants have mixed signs: {dets}")

    rmses = np.array([s["rmse_um"] for s in embryo_summaries], dtype=np.float64)
    median_rmse = float(np.median(rmses))
    rmse_outliers = [
        s["embryo"] for s in embryo_summaries if s["rmse_um"] > 2.0 * median_rmse
    ]

    sd1_rmsds = [s["sd1_scaled_rmsd_um"] for s in embryo_summaries if s["sd1_scaled_rmsd_um"] is not None]
    sd1_median_rmsd = float(np.median(sd1_rmsds)) if sd1_rmsds else None
    sd1_above_2um = [
        s["embryo"]
        for s in embryo_summaries
        if s["sd1_scaled_rmsd_um"] is not None and s["sd1_scaled_rmsd_um"] >= 2.0
    ]

    # Save data/derived/seg_centroids.csv (body coordinates, sorted deterministically)
    seg_all = (
        pd.concat(all_seg_body_dfs, ignore_index=True)
        .sort_values(["embryo", "frame", "cell"], kind="mergesort")
        .reset_index(drop=True)
    )
    seg_csv = derived_dir / "seg_centroids.csv"
    seg_all.to_csv(seg_csv, index=False)
    output_files.append(seg_csv)

    # Save run artifacts + manifest
    run_dir = create_run_dir(cfg.runs_dir, "run_registration")
    frame_res_all = pd.concat(all_frame_res_dfs, ignore_index=True)
    frame_res_csv = run_dir / "frame_residuals.csv"
    frame_res_all.to_csv(frame_res_csv, index=False)
    output_files.append(frame_res_csv)

    summary_payload = _clean_json(
        {
            "n_embryos": len(embryos),
            "median_rmse_um": median_rmse,
            "rmse_outliers_gt_2x_median": rmse_outliers,
            "all_det_same_sign": len(det_signs) == 1,
            "all_det_positive": all(d > 0 for d in dets),
            "sd1_median_scaled_rmsd_um": sd1_median_rmsd,
            "sd1_embryos_ge_2um": sd1_above_2um,
            "stop_alerts": stop_alerts,
            "embryos": embryo_summaries,
        }
    )
    summary_json = run_dir / "registration_summary.json"
    summary_json.write_text(json.dumps(summary_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    output_files.append(summary_json)

    manifest_path = write_manifest(
        run_dir=run_dir,
        script_name="run_registration",
        repo_root=cfg.repo_root,
        params={"embryos": embryos, "seg_voxel_um": cfg.seg_voxel_um, "dt_min_group1": cfg.dt_min_group1},
        input_hashes=hash_paths(input_files),
        output_hashes=hash_paths(output_files),
        extra={"n_seg_centroid_rows": int(len(seg_all)), "stop_alerts": stop_alerts},
    )

    print(f"\nWrote {seg_csv} ({len(seg_all)} rows)")
    print(f"Median T3 RMSE: {median_rmse:.4f} um | Outliers (>2x): {rmse_outliers}")
    print(f"All det(A) > 0: {all(d > 0 for d in dets)} | SD1 median scaled RMSD: {sd1_median_rmsd}")
    print(f"Manifest: {manifest_path}")

    if stop_alerts:
        raise RuntimeError("STOP CONDITIONS TRIGGERED:\n" + "\n".join(stop_alerts))


if __name__ == "__main__":
    main()
