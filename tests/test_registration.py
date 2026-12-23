"""Unit tests for T3 affine registration and T4 right-handed body-axis transform."""

from __future__ import annotations

import numpy as np
import pandas as pd

from embryo4d.registration.affine import apply_affine, fit_cd_to_seg_affine
from embryo4d.registration.body_axes import (
    check_axis_drift,
    check_chirality,
    compute_body_axis_transform,
    kabsch_rotation_3d,
    rotation_angle_deg,
)


def test_fit_cd_to_seg_affine_recovers_exact_transform_and_excludes_lost() -> None:
    rng = np.random.default_rng(42)
    # Realistic scale: xy ~ 0.088 um, z ~ 0.41 um, positive det
    true_a = np.array(
        [
            [0.0, 0.088, 0.0],
            [0.087, 0.0, 0.0],
            [0.0, 0.0, -0.41],
        ],
        dtype=np.float64,
    )
    # Note det([[0, 0.088, 0], [0.087, 0, 0], [0, 0, -0.41]]) = +0.088*0.087*0.41 > 0!
    true_t = np.array([10.0, 5.0, 28.0], dtype=np.float64)
    true_m = np.eye(4)
    true_m[:3, :3] = true_a
    true_m[:3, 3] = true_t

    cd_pts = rng.uniform([50, 50, 10], [450, 450, 60], size=(40, 3))
    seg_pts = apply_affine(cd_pts, true_m)

    # Corrupt 2 lost points heavily to verify they are excluded from fitting
    seg_pts_corrupt = seg_pts.copy()
    seg_pts_corrupt[0] += np.array([500.0, -500.0, 500.0])
    seg_pts_corrupt[1] += np.array([-300.0, 400.0, -200.0])

    cells = [f"ABa{'a' * (i % 4)}{i}" for i in range(40)]
    cd_df = pd.DataFrame(
        {
            "cell": cells,
            "frame": [1] * 20 + [2] * 20,
            "cd_x": cd_pts[:, 0],
            "cd_y": cd_pts[:, 1],
            "cd_z": cd_pts[:, 2],
        }
    )
    seg_df = pd.DataFrame(
        {
            "embryo": ["Test01"] * 40,
            "frame": [1] * 20 + [2] * 20,
            "cell": cells,
            "seg_x": seg_pts_corrupt[:, 0],
            "seg_y": seg_pts_corrupt[:, 1],
            "seg_z": seg_pts_corrupt[:, 2],
            "n_voxels": [1000] * 40,
        }
    )
    lost_by_frame = {1: {cells[0], cells[1]}}

    res = fit_cd_to_seg_affine("Test01", cd_df, seg_df, lost_by_frame)
    assert res.n_pairs == 38
    assert res.rmse_um < 1e-10
    assert res.det > 0
    assert res.scale_check_passed is True
    assert np.allclose(res.affine_4x4, true_m, atol=1e-10)
    assert np.isclose(res.axis_scales_um["x"], 0.087)
    assert np.isclose(res.axis_scales_um["y"], 0.088)
    assert np.isclose(res.axis_scales_um["z"], 0.41)


def test_body_axis_right_handed_pure_rotation_and_chirality() -> None:
    # Construct canonical 4-cell and 8-cell points in true (ap, lr, dv), then rotate by known SO(3)
    # Canonical 4-cell: ABa (-15, 0, 0), P2 (+19, 0, 0), EMS (0, 0, -8), ABp (0, 0, +8)
    canonical_4 = {
        "ABa": np.array([-15.0, 0.0, 0.0]),
        "ABp": np.array([0.0, 0.0, 8.0]),
        "EMS": np.array([0.0, 0.0, -8.0]),
        "P2": np.array([19.0, 0.0, 0.0]),
    }
    # Chirality cells at frame 3: ABar > ABal on lr, ABpr > ABpl on lr
    canonical_chiral = {
        "ABal": np.array([-16.0, -3.0, 1.0]),
        "ABar": np.array([-14.0, 3.0, 1.0]),
        "ABpl": np.array([2.0, -4.0, 8.0]),
        "ABpr": np.array([4.0, 4.0, 8.0]),
    }

    # Arbitrary proper rotation R_world (det = +1) and origin shift
    ang = np.deg2rad(37.0)
    r_z = np.array([[np.cos(ang), -np.sin(ang), 0], [np.sin(ang), np.cos(ang), 0], [0, 0, 1]])
    r_x = np.array([[1, 0, 0], [0, np.cos(0.4), -np.sin(0.4)], [0, np.sin(0.4), np.cos(0.4)]])
    r_world = r_z @ r_x  # maps canonical -> SegCell
    origin_seg = np.array([25.0, 32.0, 14.0])

    rows = []
    for f in (1, 2):
        for cell, pt in canonical_4.items():
            seg_pt = origin_seg + r_world @ pt
            rows.append({"frame": f, "cell": cell, "seg_x": seg_pt[0], "seg_y": seg_pt[1], "seg_z": seg_pt[2]})
    for cell, pt in canonical_chiral.items():
        seg_pt = origin_seg + r_world @ pt
        rows.append({"frame": 3, "cell": cell, "seg_x": seg_pt[0], "seg_y": seg_pt[1], "seg_z": seg_pt[2]})

    cd_seg_df = pd.DataFrame(rows)
    fg_df = pd.DataFrame(
        [
            {"frame": 1, "fg_n_voxels": 1000000, "fg_x": origin_seg[0], "fg_y": origin_seg[1], "fg_z": origin_seg[2]},
            {"frame": 2, "fg_n_voxels": 1000000, "fg_x": origin_seg[0], "fg_y": origin_seg[1], "fg_z": origin_seg[2]},
            {"frame": 3, "fg_n_voxels": 1000000, "fg_x": origin_seg[0], "fg_y": origin_seg[1], "fg_z": origin_seg[2]},
        ]
    )

    body_tx = compute_body_axis_transform("Test01", cd_seg_df, fg_df)
    assert body_tx.frame_t0 == 2
    assert body_tx.axis_frames == [1, 2]
    assert body_tx.orthogonality_err < 1e-12
    assert abs(body_tx.det_r - 1.0) < 1e-12
    assert np.allclose(body_tx.rotation_3x3, r_world.T, atol=1e-12)

    body_pts = body_tx.transform(cd_seg_df[["seg_x", "seg_y", "seg_z"]].to_numpy())
    traj_df = cd_seg_df[["frame", "cell"]].copy()
    traj_df["t_min"] = (traj_df["frame"] - body_tx.frame_t0) * 1.390
    traj_df["ap"] = body_pts[:, 0]
    traj_df["lr"] = body_pts[:, 1]
    traj_df["dv"] = body_pts[:, 2]

    ch = check_chirality(traj_df)
    assert ch["passed"] is True
    assert np.isclose(ch["abar_minus_abal_lr_um"], 6.0)
    assert np.isclose(ch["abpr_minus_abpl_lr_um"], 8.0)

    # Kabsch round-trip test
    r_est = kabsch_rotation_3d(body_pts[:4], body_pts[:4] @ r_z.T)
    assert np.isclose(rotation_angle_deg(r_est), 37.0, atol=1e-9)


def test_check_axis_drift_compressed_lr_ellipsoid() -> None:
    """Verify PCA drift reports PC1~AP, PC2~DV, PC3~LR on an LR-compressed embryo cloud."""
    rng = np.random.default_rng(7)
    n = 300
    pts = np.column_stack(
        [
            rng.normal(0.0, 12.5, size=n),  # AP (longest)
            rng.normal(0.0, 4.2, size=n),   # LR (compressed shortest)
            rng.normal(0.0, 8.2, size=n),   # DV (middle)
        ]
    )
    traj = pd.DataFrame(
        {
            "frame": [30] * n,
            "t_min": [40.0] * n,
            "ap": pts[:, 0],
            "lr": pts[:, 1],
            "dv": pts[:, 2],
        }
    )
    drift = check_axis_drift(traj, targets_min=(40.0, 80.0), tol_min=1.0)
    assert drift[0]["skipped"] is False
    assert drift[0]["pc1_ap_angle_deg"] < 10.0
    assert drift[0]["pc2_dv_angle_deg"] < 10.0
    assert drift[0]["pc3_lr_angle_deg"] < 10.0
    assert drift[0]["pc3_dv_angle_deg"] > 80.0
    assert drift[1]["skipped"] is True
