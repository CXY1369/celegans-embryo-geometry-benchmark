"""T3: Per-embryo affine registration from CD nucleus coordinates to SegCell physical coordinates (um)."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from embryo4d.io.cshaper import (
    SegCellFrameStats,
    extract_segcell_frame_stats,
    list_segcell_files,
)

# Sanity bounds from M0 spec v1.0 Section 5 T3 (detect column-order errors, not target values)
SCALE_XY_MIN_UM = 0.081
SCALE_XY_MAX_UM = 0.099
SCALE_Z_MIN_UM = 0.36
SCALE_Z_MAX_UM = 0.48

CELL_COUNT_BINS = (
    ("<16", 0, 15),
    ("16-64", 16, 64),
    ("64-180", 65, 180),
    (">180", 181, 10**9),
)


def cell_count_bin_label(n_cells: int) -> str:
    """Assign a frame cell count into the T3/T6 reporting bins: <16, 16-64, 64-180, >180."""
    for label, lo, hi in CELL_COUNT_BINS:
        if lo <= n_cells <= hi:
            return label
    return ">180"


_WORKER_NAME_DICT: dict[int, str] = {}
_WORKER_VOXEL_UM: float = 0.25


def _init_extract_worker(name_dict: dict[int, str], voxel_um: float) -> None:
    global _WORKER_NAME_DICT, _WORKER_VOXEL_UM
    _WORKER_NAME_DICT = name_dict
    _WORKER_VOXEL_UM = voxel_um


def _extract_worker(args: tuple[str, int]) -> SegCellFrameStats:
    path_str, frame = args
    return extract_segcell_frame_stats(
        path_str, frame=frame, name_dict=_WORKER_NAME_DICT, voxel_um=_WORKER_VOXEL_UM
    )


def extract_embryo_seg_centroids(
    dataset_g_dir: str | Path,
    embryo: str,
    name_dict: dict[int, str],
    voxel_um: float = 0.25,
    max_workers: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, list[tuple[int, int]]]:
    """Extract per-frame cell centroids and foreground centroids for one embryo.

    Returns:
        seg_df: DataFrame with columns [embryo, frame, cell, seg_x, seg_y, seg_z, n_voxels]
        fg_df: DataFrame with columns [embryo, frame, fg_n_voxels, fg_x, fg_y, fg_z]
        unknown_labels: list of (frame, label_id) not present in name_dict
    """
    seg_files = list_segcell_files(dataset_g_dir, embryo)
    tasks = [(str(p), frame) for frame, p in seg_files.items()]

    if max_workers == 1 or len(tasks) <= 4:
        results = [
            extract_segcell_frame_stats(p, frame=f, name_dict=name_dict, voxel_um=voxel_um)
            for p, f in tasks
        ]
    else:
        with ProcessPoolExecutor(
            max_workers=max_workers,
            initializer=_init_extract_worker,
            initargs=(name_dict, voxel_um),
        ) as pool:
            results = list(pool.map(_extract_worker, tasks, chunksize=8))

    results.sort(key=lambda s: s.frame)

    cell_rows: list[tuple[str, int, str, float, float, float, int]] = []
    fg_rows: list[tuple[str, int, int, float, float, float]] = []
    unknown: list[tuple[int, int]] = []

    for st in results:
        fg_rows.append(
            (
                embryo,
                st.frame,
                st.fg_n_voxels,
                st.fg_centroid_um[0],
                st.fg_centroid_um[1],
                st.fg_centroid_um[2],
            )
        )
        for lbl in st.unknown_labels:
            unknown.append((st.frame, lbl))
        for cell_name, n_vox, cx, cy, cz in st.cells:
            cell_rows.append((embryo, st.frame, cell_name, cx, cy, cz, n_vox))

    seg_df = pd.DataFrame(
        cell_rows,
        columns=["embryo", "frame", "cell", "seg_x", "seg_y", "seg_z", "n_voxels"],
    )
    fg_df = pd.DataFrame(
        fg_rows,
        columns=["embryo", "frame", "fg_n_voxels", "fg_x", "fg_y", "fg_z"],
    )
    return seg_df, fg_df, unknown


@dataclass(frozen=True)
class AffineFitResult:
    """Result of fitting a 3D affine transform from CD (X, Y, Z) to SegCell physical (um)."""

    embryo: str
    affine_4x4: np.ndarray  # shape (4, 4)
    n_pairs: int
    rmse_um: float
    singular_values: tuple[float, float, float]
    axis_scales_um: dict[str, float]  # keys: "x", "y", "z"
    det: float
    scale_check_passed: bool
    frame_residuals: pd.DataFrame  # columns: frame, n_cd_cells, n_pairs, cell_bin, rmse_um, median_err_um
    binned_residuals: dict[str, dict[str, float | int]]
    unpaired_cd_non_lost: list[str]  # unique cell names present in CD (seg_lost=False) but missing from SegCell
    unpaired_cd_lost: list[str]  # unique cell names marked seg_lost=True
    unpaired_seg_only: list[str]  # unique cell names present in SegCell but missing from CD at same frame

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "n_pairs": self.n_pairs,
            "rmse_um": self.rmse_um,
            "singular_values": list(self.singular_values),
            "axis_scales_um": dict(self.axis_scales_um),
            "det": self.det,
            "scale_check_passed": self.scale_check_passed,
            "binned_residuals": self.binned_residuals,
            "unpaired_cd_non_lost": self.unpaired_cd_non_lost,
            "unpaired_cd_lost_count": len(self.unpaired_cd_lost),
            "unpaired_seg_only": self.unpaired_seg_only,
        }


def apply_affine(points_xyz: np.ndarray, affine_4x4: np.ndarray) -> np.ndarray:
    """Apply a 4x4 affine matrix to an (N, 3) array of points."""
    pts = np.asarray(points_xyz, dtype=np.float64)
    a = affine_4x4[:3, :3]
    t = affine_4x4[:3, 3]
    return pts @ a.T + t


def fit_cd_to_seg_affine(
    embryo: str,
    cd_df: pd.DataFrame,
    seg_df: pd.DataFrame,
    lost_by_frame: dict[int, set[str]],
) -> AffineFitResult:
    """Fit least-squares 3D affine transform CD (cd_x, cd_y, cd_z) -> SegCell (seg_x, seg_y, seg_z).

    Uses ALL same-frame, same-cell pairs excluding `seg_lost` entries. Never renames CD cells.
    """
    cd_work = cd_df[["frame", "cell", "cd_x", "cd_y", "cd_z"]].copy()
    cd_work["seg_lost"] = [
        cell in lost_by_frame.get(int(f), set())
        for f, cell in zip(cd_work["frame"].to_numpy(), cd_work["cell"].to_numpy())
    ]

    seg_work = seg_df[["frame", "cell", "seg_x", "seg_y", "seg_z"]].copy()

    # Outer merge to identify unpaired names accurately
    merged_all = cd_work.merge(seg_work, on=["frame", "cell"], how="outer", indicator=True)
    cd_only = merged_all[merged_all["_merge"] == "left_only"]
    seg_only = merged_all[merged_all["_merge"] == "right_only"]

    unpaired_cd_non_lost = sorted(cd_only.loc[~cd_only["seg_lost"].astype(bool), "cell"].unique().tolist())
    unpaired_cd_lost = sorted(cd_work.loc[cd_work["seg_lost"], "cell"].unique().tolist())
    unpaired_seg_only = sorted(seg_only["cell"].unique().tolist())

    # Paired, non-lost points for fitting
    paired = merged_all[(merged_all["_merge"] == "both") & (~merged_all["seg_lost"].astype(bool))].copy()
    n_pairs = len(paired)
    if n_pairs < 4:
        raise ValueError(f"{embryo}: insufficient paired points for affine fit ({n_pairs} < 4)")

    p_cd = paired[["cd_x", "cd_y", "cd_z"]].to_numpy(dtype=np.float64)
    p_seg = paired[["seg_x", "seg_y", "seg_z"]].to_numpy(dtype=np.float64)

    design = np.hstack([p_cd, np.ones((n_pairs, 1), dtype=np.float64)])
    weights, _, _, _ = np.linalg.lstsq(design, p_seg, rcond=None)
    linear = weights[:3, :].T  # (3, 3)
    trans = weights[3, :]  # (3,)

    affine_4x4 = np.eye(4, dtype=np.float64)
    affine_4x4[:3, :3] = linear
    affine_4x4[:3, 3] = trans

    pred = apply_affine(p_cd, affine_4x4)
    errs = np.linalg.norm(pred - p_seg, axis=1)
    rmse_um = float(np.sqrt(np.mean(errs ** 2)))

    svals = tuple(float(v) for v in np.linalg.svd(linear, compute_uv=False))
    axis_scales = {
        "x": float(np.linalg.norm(linear[:, 0])),
        "y": float(np.linalg.norm(linear[:, 1])),
        "z": float(np.linalg.norm(linear[:, 2])),
    }
    det = float(np.linalg.det(linear))

    scale_ok = (
        SCALE_XY_MIN_UM <= axis_scales["x"] <= SCALE_XY_MAX_UM
        and SCALE_XY_MIN_UM <= axis_scales["y"] <= SCALE_XY_MAX_UM
        and SCALE_Z_MIN_UM <= axis_scales["z"] <= SCALE_Z_MAX_UM
    )

    # Per-frame residuals & cell-count binning
    paired["err_um"] = errs
    cd_counts = cd_df.groupby("frame")["cell"].count().to_dict()
    frame_rows: list[dict[str, Any]] = []
    for frame, grp in paired.groupby("frame", sort=True):
        f_int = int(frame)
        n_cd = int(cd_counts.get(f_int, len(grp)))
        f_errs = grp["err_um"].to_numpy(dtype=np.float64)
        frame_rows.append(
            {
                "frame": f_int,
                "n_cd_cells": n_cd,
                "n_pairs": len(f_errs),
                "cell_bin": cell_count_bin_label(n_cd),
                "rmse_um": float(np.sqrt(np.mean(f_errs ** 2))),
                "median_err_um": float(np.median(f_errs)),
            }
        )
    frame_res_df = pd.DataFrame(frame_rows)

    # Pooled and frame-median residual summary by cell-count bin
    paired["cell_bin"] = [cell_count_bin_label(int(cd_counts.get(int(f), 0))) for f in paired["frame"]]
    binned: dict[str, dict[str, float | int]] = {}
    for label, _, _ in CELL_COUNT_BINS:
        sub_p = paired[paired["cell_bin"] == label]
        sub_f = frame_res_df[frame_res_df["cell_bin"] == label] if not frame_res_df.empty else frame_res_df
        if len(sub_p) == 0:
            binned[label] = {"n_frames": 0, "n_pairs": 0, "pooled_rmse_um": float("nan"), "frame_rmse_median_um": float("nan"), "frame_rmse_max_um": float("nan")}
        else:
            e = sub_p["err_um"].to_numpy(dtype=np.float64)
            binned[label] = {
                "n_frames": int(len(sub_f)),
                "n_pairs": int(len(e)),
                "pooled_rmse_um": float(np.sqrt(np.mean(e ** 2))),
                "frame_rmse_median_um": float(sub_f["rmse_um"].median()),
                "frame_rmse_max_um": float(sub_f["rmse_um"].max()),
            }

    return AffineFitResult(
        embryo=embryo,
        affine_4x4=affine_4x4,
        n_pairs=n_pairs,
        rmse_um=rmse_um,
        singular_values=svals,
        axis_scales_um=axis_scales,
        det=det,
        scale_check_passed=scale_ok,
        frame_residuals=frame_res_df,
        binned_residuals=binned,
        unpaired_cd_non_lost=unpaired_cd_non_lost,
        unpaired_cd_lost=unpaired_cd_lost,
        unpaired_seg_only=unpaired_seg_only,
    )
