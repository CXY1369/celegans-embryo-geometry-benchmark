"""T4: Right-handed body-axis frame (ap, lr, dv) from 4-cell founder nuclei.

Conventions (M0 spec v1.0 Sections 2 and 5 T4):
- Component order is right-handed (ap, lr, dv):
    ap: anterior negative, posterior positive (e_ap = unit(P2 - ABa))
    dv: ventral negative, dorsal positive    (e_dv = unit(orth(ABp - EMS)))
    lr: left negative, right positive        (e_lr = e_dv x e_ap)
- Rotation matrix R has rows [e_ap; e_lr; e_dv] with det(R) = +1 (NO reflection/flip).
- Time zero `frame_t0` is the last frame where {ABa, ABp, EMS, P2} are all simultaneously present
  (= min(end_frame(ABa), end_frame(ABp)), CShaper AB2 Last Moment).
- Axis-estimation frames: up to 3 frames <= frame_t0 where all 4 founders are simultaneously present.
- Origin: SegCell foreground (label > 0) voxel centroid at frame_t0.
- Transformation: body_xyz = (seg_xyz - origin_um) @ R.T.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

FOUR_CELLS = ("ABa", "ABp", "EMS", "P2")
CHIRALITY_CELLS = ("ABal", "ABar", "ABpl", "ABpr")
DRIFT_TARGETS_MIN = (40.0, 80.0, 120.0, 160.0)


def _unit(vec: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(vec))
    if n <= 0.0:
        raise ValueError("Zero-norm vector encountered while constructing body axes")
    return vec / n


def find_four_cell_frames(cd_df: pd.DataFrame) -> list[int]:
    """Return sorted frame numbers where all four founder cells {ABa, ABp, EMS, P2} exist."""
    sub = cd_df[cd_df["cell"].isin(FOUR_CELLS)]
    counts = sub.groupby("frame")["cell"].nunique()
    return sorted(int(f) for f, c in counts.items() if int(c) == 4)


def find_t0_and_axis_frames(cd_df: pd.DataFrame, max_axis_frames: int = 3) -> tuple[int, list[int], list[int]]:
    """Find `frame_t0` (last 4-cell frame) and up to `max_axis_frames` frames ending at `frame_t0`.

    Also verifies `frame_t0 == min(end_frame(ABa), end_frame(ABp))`.
    """
    four_frames = find_four_cell_frames(cd_df)
    if not four_frames:
        raise ValueError("No frame contains all four founder cells {ABa, ABp, EMS, P2}")
    frame_t0 = four_frames[-1]

    aba_end = int(cd_df.loc[cd_df["cell"] == "ABa", "frame"].max())
    abp_end = int(cd_df.loc[cd_df["cell"] == "ABp", "frame"].max())
    if frame_t0 != min(aba_end, abp_end):
        raise ValueError(
            f"frame_t0={frame_t0} disagrees with min(ABa_end={aba_end}, ABp_end={abp_end})"
        )

    axis_frames = [f for f in four_frames if f <= frame_t0][-max_axis_frames:]
    return frame_t0, axis_frames, four_frames


@dataclass(frozen=True)
class BodyAxisTransform:
    """Body-axis rotation and origin for one embryo."""

    embryo: str
    rotation_3x3: np.ndarray  # rows: e_ap, e_lr, e_dv
    origin_um: np.ndarray  # (3,) SegCell fg centroid at frame_t0
    nuc4_mean_t0_um: np.ndarray  # (3,) mean of 4 founder nuclei at frame_t0 in SegCell coords
    nuc4_offset_um: np.ndarray  # (3,) nuc4_mean_t0_um - origin_um
    t0_fg_n_voxels: int
    frame_t0: int
    axis_frames: list[int]
    four_cell_frames: list[int]
    orthogonality_err: float
    det_r: float

    def transform(self, seg_xyz: np.ndarray) -> np.ndarray:
        """Transform SegCell physical coordinates (N, 3) into body coordinates (ap, lr, dv)."""
        pts = np.asarray(seg_xyz, dtype=np.float64)
        return (pts - self.origin_um) @ self.rotation_3x3.T


def compute_body_axis_transform(
    embryo: str,
    cd_seg_df: pd.DataFrame,
    fg_df: pd.DataFrame,
    max_axis_frames: int = 3,
) -> BodyAxisTransform:
    """Build pure right-handed rotation R (det=+1) and foreground-centroid origin for one embryo.

    `cd_seg_df` must have columns: `frame`, `cell`, `seg_x`, `seg_y`, `seg_z`.
    `fg_df` must have columns: `frame`, `fg_n_voxels`, `fg_x`, `fg_y`, `fg_z`.
    """
    frame_t0, axis_frames, four_frames = find_t0_and_axis_frames(cd_seg_df, max_axis_frames=max_axis_frames)

    # Average 4-cell positions across `axis_frames`
    sub = cd_seg_df[cd_seg_df["frame"].isin(axis_frames) & cd_seg_df["cell"].isin(FOUR_CELLS)]
    means = sub.groupby("cell")[["seg_x", "seg_y", "seg_z"]].mean()
    p_aba = means.loc["ABa"].to_numpy(dtype=np.float64)
    p_abp = means.loc["ABp"].to_numpy(dtype=np.float64)
    p_ems = means.loc["EMS"].to_numpy(dtype=np.float64)
    p_p2 = means.loc["P2"].to_numpy(dtype=np.float64)

    e_ap = _unit(p_p2 - p_aba)
    v = p_abp - p_ems
    e_dv = _unit(v - float(np.dot(v, e_ap)) * e_ap)
    e_lr = _unit(np.cross(e_dv, e_ap))

    rot = np.vstack([e_ap, e_lr, e_dv])
    ortho_err = float(np.linalg.norm(rot.T @ rot - np.eye(3), ord="fro"))
    det_r = float(np.linalg.det(rot))

    if ortho_err >= 1e-6 or abs(det_r - 1.0) >= 1e-6:
        raise RuntimeError(
            f"{embryo}: body-axis rotation failed SO(3) check: ortho_err={ortho_err:.3e}, det={det_r:.6f}"
        )

    # Origin = SegCell foreground centroid at frame_t0
    fg_row = fg_df.loc[fg_df["frame"] == frame_t0]
    if len(fg_row) != 1:
        raise ValueError(f"{embryo}: expected 1 foreground row for frame_t0={frame_t0}, found {len(fg_row)}")
    origin_um = fg_row[["fg_x", "fg_y", "fg_z"]].to_numpy(dtype=np.float64)[0]
    t0_fg_n_voxels = int(fg_row["fg_n_voxels"].iloc[0])

    t0_sub = cd_seg_df[(cd_seg_df["frame"] == frame_t0) & (cd_seg_df["cell"].isin(FOUR_CELLS))]
    nuc4_mean_t0 = t0_sub[["seg_x", "seg_y", "seg_z"]].to_numpy(dtype=np.float64).mean(axis=0)
    nuc4_offset = nuc4_mean_t0 - origin_um

    return BodyAxisTransform(
        embryo=embryo,
        rotation_3x3=rot,
        origin_um=origin_um,
        nuc4_mean_t0_um=nuc4_mean_t0,
        nuc4_offset_um=nuc4_offset,
        t0_fg_n_voxels=t0_fg_n_voxels,
        frame_t0=frame_t0,
        axis_frames=axis_frames,
        four_cell_frames=four_frames,
        orthogonality_err=ortho_err,
        det_r=det_r,
    )


def check_chirality(traj_df: pd.DataFrame) -> dict[str, Any]:
    """Check LR chirality on the first frame where {ABal, ABar, ABpl, ABpr} all appear.

    Requires lr(ABar) - lr(ABal) > 0 and lr(ABpr) - lr(ABpl) > 0.
    """
    sub = traj_df[traj_df["cell"].isin(CHIRALITY_CELLS)]
    counts = sub.groupby("frame")["cell"].nunique()
    valid_frames = sorted(int(f) for f, c in counts.items() if int(c) == 4)
    if not valid_frames:
        raise ValueError("No frame contains all four chirality cells {ABal, ABar, ABpl, ABpr}")

    f0 = valid_frames[0]
    f_df = sub[sub["frame"] == f0].set_index("cell")
    diff_aba = float(f_df.loc["ABar", "lr"] - f_df.loc["ABal", "lr"])
    diff_abp = float(f_df.loc["ABpr", "lr"] - f_df.loc["ABpl", "lr"])
    return {
        "frame": f0,
        "t_min": float(f_df["t_min"].iloc[0]),
        "abar_minus_abal_lr_um": diff_aba,
        "abpr_minus_abpl_lr_um": diff_abp,
        "passed": diff_aba > 0.0 and diff_abp > 0.0,
    }


def check_axis_drift(
    traj_df: pd.DataFrame,
    targets_min: tuple[float, ...] = DRIFT_TARGETS_MIN,
    tol_min: float = 1.0,
) -> list[dict[str, Any]]:
    """Estimate late-stage PCA axis drift at target times (tolerance 1.0 min). Report only.

    Note: In coverslip-compressed CShaper embryos, compression is along the LR axis (std ~4.2 um),
    while AP is longest (~12.5 um) and DV is middle (~8.2 um). Thus PC1~AP, PC2~DV, PC3~LR.
    We report both the spec-requested (PC1 vs e_ap, PC3 vs e_dv) and the physically matched
    (PC2 vs e_dv, PC3 vs e_lr) angles along with the three PCA standard deviations.
    """
    frame_times = traj_df.groupby("frame")["t_min"].first()
    records: list[dict[str, Any]] = []
    e_ap = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    e_lr = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    e_dv = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    for target in targets_min:
        diffs = (frame_times - target).abs()
        best_frame = int(diffs.idxmin())
        best_diff = float(diffs.loc[best_frame])
        if best_diff > tol_min:
            records.append(
                {
                    "target_min": float(target),
                    "frame": None,
                    "t_min": None,
                    "n_cells": 0,
                    "pc_stds_um": None,
                    "pc1_ap_angle_deg": None,
                    "pc2_dv_angle_deg": None,
                    "pc3_lr_angle_deg": None,
                    "pc3_dv_angle_deg": None,
                    "skipped": True,
                }
            )
            continue

        pts = traj_df.loc[traj_df["frame"] == best_frame, ["ap", "lr", "dv"]].to_numpy(dtype=np.float64)
        centered = pts - pts.mean(axis=0, keepdims=True)
        _, svals, vt = np.linalg.svd(centered, full_matrices=False)
        stds = (svals / np.sqrt(len(pts))).tolist()

        pc1, pc2, pc3 = vt[0].copy(), vt[1].copy(), vt[2].copy()
        if float(np.dot(pc1, e_ap)) < 0.0:
            pc1 = -pc1
        if float(np.dot(pc2, e_dv)) < 0.0:
            pc2 = -pc2
        pc3_for_lr = -pc3 if float(np.dot(pc3, e_lr)) < 0.0 else pc3
        pc3_for_dv = -pc3 if float(np.dot(pc3, e_dv)) < 0.0 else pc3

        ap_angle = float(np.degrees(np.arccos(np.clip(np.dot(pc1, e_ap), -1.0, 1.0))))
        pc2_dv_angle = float(np.degrees(np.arccos(np.clip(np.dot(pc2, e_dv), -1.0, 1.0))))
        pc3_lr_angle = float(np.degrees(np.arccos(np.clip(np.dot(pc3_for_lr, e_lr), -1.0, 1.0))))
        pc3_dv_angle = float(np.degrees(np.arccos(np.clip(np.dot(pc3_for_dv, e_dv), -1.0, 1.0))))
        records.append(
            {
                "target_min": float(target),
                "frame": best_frame,
                "t_min": float(frame_times.loc[best_frame]),
                "n_cells": int(len(pts)),
                "pc_stds_um": stds,
                "pc1_ap_angle_deg": ap_angle,
                "pc2_dv_angle_deg": pc2_dv_angle,
                "pc3_lr_angle_deg": pc3_lr_angle,
                "pc3_dv_angle_deg": pc3_dv_angle,
                "skipped": False,
            }
        )
    return records


def kabsch_rotation_3d(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Compute optimal SO(3) rotation R minimizing ||src @ R.T - dst||_F (det(R)=+1)."""
    h = src.T @ dst
    u, _, vt = np.linalg.svd(h)
    r = vt.T @ u.T
    if np.linalg.det(r) < 0.0:
        vt_fix = vt.copy()
        vt_fix[-1, :] *= -1.0
        r = vt_fix.T @ u.T
    return r


def rotation_angle_deg(r: np.ndarray) -> float:
    """Return geodesic rotation angle in degrees between SO(3) matrix R and I."""
    cos_val = float(np.clip((np.trace(r) - 1.0) / 2.0, -1.0, 1.0))
    return float(np.degrees(np.arccos(cos_val)))


def cross_validate_with_sd1(
    traj_df: pd.DataFrame,
    sd1_frame1_df: pd.DataFrame,
    frame_t0: int,
    embryo: str,
) -> dict[str, Any]:
    """Compare t0 4-founder nuclei against Standard Dataset 1 frame 1 for one embryo.

    Checks AP/DV sign agreement, raw centered RMSD, globally scaled RMSD, and Kabsch angle.
    """
    ours = (
        traj_df[(traj_df["frame"] == frame_t0) & (traj_df["cell"].isin(FOUR_CELLS))]
        .set_index("cell")
        .loc[list(FOUR_CELLS), ["ap", "lr", "dv"]]
        .to_numpy(dtype=np.float64)
    )
    sd1 = (
        sd1_frame1_df[(sd1_frame1_df["embryo"] == embryo) & (sd1_frame1_df["cell"].isin(FOUR_CELLS))]
        .set_index("cell")
        .loc[list(FOUR_CELLS), ["ap", "lr", "dv"]]
        .to_numpy(dtype=np.float64)
    )

    ours_t0_signs_ok = bool(
        ours[0, 0] < 0.0  # ABa ap < 0
        and ours[3, 0] > 0.0  # P2 ap > 0
        and ours[2, 2] < 0.0  # EMS dv < 0
        and ours[1, 2] > 0.0  # ABp dv > 0
    )
    sd1_signs_ok = bool(
        sd1[0, 0] < 0.0
        and sd1[3, 0] > 0.0
        and sd1[2, 2] < 0.0
        and sd1[1, 2] > 0.0
    )

    x = ours - ours.mean(axis=0, keepdims=True)
    y = sd1 - sd1.mean(axis=0, keepdims=True)

    # Check AP (ABa < 0, P2 > 0) and DV (EMS < 0, ABp > 0) pole signs after 4-nuclei centering too.
    # (Midline cells EMS/ABp on AP and ABa/P2 on DV sit near 0 um and naturally straddle 0.)
    ap_poles_centered_match = bool(x[0, 0] < 0.0 and x[3, 0] > 0.0 and y[0, 0] < 0.0 and y[3, 0] > 0.0)
    dv_poles_centered_match = bool(x[2, 2] < 0.0 and x[1, 2] > 0.0 and y[2, 2] < 0.0 and y[1, 2] > 0.0)
    ap_signs_match = bool(ours_t0_signs_ok and sd1_signs_ok and ap_poles_centered_match)
    dv_signs_match = bool(ours_t0_signs_ok and sd1_signs_ok and dv_poles_centered_match)

    raw_rmsd = float(np.sqrt(np.mean(np.sum((x - y) ** 2, axis=1))))

    # Fit optimal global scale s minimizing ||s * x - y||_F (in SD1 um)
    scale = float(np.sum(x * y) / np.sum(x * x))
    scaled_rmsd = float(np.sqrt(np.mean(np.sum((scale * x - y) ** 2, axis=1))))

    # Residual SO(3) rotation angle via Kabsch
    r_kabsch = kabsch_rotation_3d(x, y)
    kabsch_angle = rotation_angle_deg(r_kabsch)
    scale_rot = float(np.sum((x @ r_kabsch.T) * y) / np.sum(x * x))
    kabsch_scaled_rmsd = float(
        np.sqrt(np.mean(np.sum((scale_rot * (x @ r_kabsch.T) - y) ** 2, axis=1)))
    )

    return {
        "embryo": embryo,
        "frame_t0": frame_t0,
        "ours_t0_signs_ok": ours_t0_signs_ok,
        "sd1_signs_ok": sd1_signs_ok,
        "ap_signs_match": ap_signs_match,
        "dv_signs_match": dv_signs_match,
        "raw_rmsd_um": raw_rmsd,
        "global_scale_to_sd1": scale,
        "scaled_rmsd_um": scaled_rmsd,
        "kabsch_angle_deg": kabsch_angle,
        "kabsch_scaled_rmsd_um": kabsch_scaled_rmsd,
    }
