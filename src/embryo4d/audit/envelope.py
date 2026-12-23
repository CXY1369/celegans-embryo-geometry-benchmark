"""T2: Embryo envelope (`embryo_envelope`) solid ellipsoid fit from SegCell foreground voxels."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import pandas as pd

from embryo4d.io.cshaper import list_segcell_files


def fit_ellipsoid_from_segcell(
    segcell_path: str | Path,
    rotation_seg_to_body: np.ndarray,
    origin_um: np.ndarray,
    voxel_um: float = 0.25,
) -> dict[str, Any]:
    """Fit a uniform solid ellipsoid to SegCell foreground (label > 0) voxels in body-axis coordinates.

    Semi-axes: a_i = sqrt(5 * lambda_i), where lambda_i are eigenvalues of the 3x3 foreground covariance.
    Axes are stored as a 3x3 proper rotation matrix `axes_body` whose COLUMNS are the unit principal axes
    sorted by decreasing semi-axis length (a_1 >= a_2 >= a_3), with det(axes_body) = +1.
    """
    img = nib.load(str(segcell_path))
    data = np.asarray(img.dataobj)
    shape = data.shape
    flat = data.ravel()
    nz = np.flatnonzero(flat > 0)
    if nz.size == 0:
        raise ValueError(f"Empty SegCell foreground in {segcell_path}")

    ny, nz_dim = shape[1], shape[2]
    plane = ny * nz_dim
    ii = (nz // plane).astype(np.float64) * float(voxel_um)
    rem = nz % plane
    jj = (rem // nz_dim).astype(np.float64) * float(voxel_um)
    kk = (rem % nz_dim).astype(np.float64) * float(voxel_um)

    # Compute mean and covariance in SegCell coordinates first (avoids allocating full transformed array)
    n_vox = float(nz.size)
    mean_seg = np.array([ii.mean(), jj.mean(), kk.mean()], dtype=np.float64)
    di = ii - mean_seg[0]
    dj = jj - mean_seg[1]
    dk = kk - mean_seg[2]

    cov_seg = np.array(
        [
            [float(np.dot(di, di)), float(np.dot(di, dj)), float(np.dot(di, dk))],
            [float(np.dot(dj, di)), float(np.dot(dj, dj)), float(np.dot(dj, dk))],
            [float(np.dot(dk, di)), float(np.dot(dk, dj)), float(np.dot(dk, dk))],
        ],
        dtype=np.float64,
    ) / n_vox

    rot = np.asarray(rotation_seg_to_body, dtype=np.float64)
    orig = np.asarray(origin_um, dtype=np.float64)

    # Transform mean and covariance into body-axis coordinates: p_body = (p_seg - origin) @ R.T
    center_body = (mean_seg - orig) @ rot.T
    cov_body = rot @ cov_seg @ rot.T
    cov_body = 0.5 * (cov_body + cov_body.T)

    evals, evecs = np.linalg.eigh(cov_body)
    order = np.argsort(evals)[::-1]
    evals = np.maximum(evals[order], 0.0)
    q = evecs[:, order].copy()

    # Canonical orientation: align first two axes with positive body components, enforce det(Q) = +1
    for col in range(2):
        dom = int(np.argmax(np.abs(q[:, col])))
        if q[dom, col] < 0.0:
            q[:, col] *= -1.0
    if float(np.linalg.det(q)) < 0.0:
        q[:, 2] *= -1.0

    semi_axes = np.sqrt(5.0 * evals)
    ell_vol = float((4.0 / 3.0) * np.pi * semi_axes[0] * semi_axes[1] * semi_axes[2])
    fg_vol = float(n_vox * (float(voxel_um) ** 3))

    return {
        "fg_n_voxels": int(nz.size),
        "fg_volume_um3": fg_vol,
        "center_body_um": center_body.tolist(),
        "axes_body": q.tolist(),  # columns are unit principal axes
        "eigenvalues_um2": evals.tolist(),
        "semi_axes_um": semi_axes.tolist(),
        "mean_semi_axis_um": float(np.mean(semi_axes)),
        "ellipsoid_volume_um3": ell_vol,
    }


def _select_nearest_frame(frame_times: pd.Series, target_min: float, tol_min: float = 0.7) -> tuple[int, float]:
    """Select frame closest to target_min (tie -> smaller frame), enforcing |diff| <= tol_min."""
    ft = frame_times.sort_index()
    diffs = (ft - float(target_min)).abs()
    min_diff = float(diffs.min())
    if min_diff > float(tol_min) + 1e-12:
        raise ValueError(f"No frame within {tol_min} min of {target_min} min (closest diff={min_diff:.4f})")
    candidates = diffs.index[np.isclose(diffs.to_numpy(dtype=np.float64), min_diff, rtol=0.0, atol=1e-12)]
    best_frame = int(min(candidates))
    return best_frame, float(ft.loc[best_frame])


def fit_embryo_envelope(
    embryo: str,
    dataset_g_dir: str | Path,
    transform_dict: dict[str, Any],
    embryo_traj_df: pd.DataFrame,
    voxel_um: float = 0.25,
    stability_targets_min: tuple[float, ...] = (100.0, 200.0),
) -> dict[str, Any]:
    """Fit primary T2 `embryo_envelope` at `frame_t0` and stability fits near 100 and 200 min."""
    seg_files = list_segcell_files(dataset_g_dir, embryo)
    frame_t0 = int(transform_dict["frame_t0"])
    rot = np.asarray(transform_dict["rotation_seg_to_body"], dtype=np.float64)
    origin_um = np.asarray(transform_dict["origin_um"], dtype=np.float64)

    if frame_t0 not in seg_files:
        raise FileNotFoundError(f"{embryo}: SegCell file missing for frame_t0={frame_t0}")

    t0_fit = fit_ellipsoid_from_segcell(seg_files[frame_t0], rot, origin_um, voxel_um=voxel_um)
    t0_axes = np.asarray(t0_fit["semi_axes_um"], dtype=np.float64)
    t0_center = np.asarray(t0_fit["center_body_um"], dtype=np.float64)

    frame_times = embryo_traj_df.groupby("frame")["t_min"].first()
    stability: dict[str, Any] = {}
    for target in stability_targets_min:
        f_best, t_actual = _select_nearest_frame(frame_times, target_min=target, tol_min=0.7)
        if f_best not in seg_files:
            raise FileNotFoundError(f"{embryo}: SegCell file missing for frame={f_best} (target {target} min)")
        fit_t = fit_ellipsoid_from_segcell(seg_files[f_best], rot, origin_um, voxel_um=voxel_um)
        a_t = np.asarray(fit_t["semi_axes_um"], dtype=np.float64)
        c_t = np.asarray(fit_t["center_body_um"], dtype=np.float64)
        shift_vec = c_t - t0_center
        stability[f"t_{int(target)}min"] = {
            "target_min": float(target),
            "frame": int(f_best),
            "t_min": float(t_actual),
            "fit": fit_t,
            "centroid_shift_body_um": shift_vec.tolist(),
            "centroid_shift_norm_um": float(np.linalg.norm(shift_vec)),
            "semi_axes_diff_um": (a_t - t0_axes).tolist(),
            "semi_axes_rel_change": ((a_t - t0_axes) / t0_axes).tolist(),
            "fg_volume_ratio_vs_t0": float(fit_t["fg_volume_um3"] / t0_fit["fg_volume_um3"]),
            "ellipsoid_volume_ratio_vs_t0": float(fit_t["ellipsoid_volume_um3"] / t0_fit["ellipsoid_volume_um3"]),
        }

    return {
        "embryo": str(embryo),
        "name": "embryo_envelope",
        "frame_t0": frame_t0,
        "voxel_um": float(voxel_um),
        "t0": t0_fit,
        "stability": stability,
    }


def envelope_normalized_radius(points_body: np.ndarray, envelope_dict: dict[str, Any]) -> np.ndarray:
    """Compute ellipsoid normalized radial coordinate sqrt(sum_i (u_i / a_i)^2) for points in body-axis coords."""
    t0 = envelope_dict["t0"] if "t0" in envelope_dict else envelope_dict
    pts = np.asarray(points_body, dtype=np.float64)
    center = np.asarray(t0["center_body_um"], dtype=np.float64)
    axes = np.asarray(t0["axes_body"], dtype=np.float64)  # columns are unit principal axes
    semi = np.asarray(t0["semi_axes_um"], dtype=np.float64)

    u = (pts - center) @ axes
    scaled_sq = np.sum((u / semi) ** 2, axis=-1)
    return np.sqrt(np.maximum(scaled_sq, 0.0))


def envelope_out_of_bounds(points_body: np.ndarray, envelope_dict: dict[str, Any]) -> np.ndarray:
    """Return boolean mask for points strictly outside the embryo envelope: sum_i (u_i / a_i)^2 > 1."""
    r_ell = envelope_normalized_radius(points_body, envelope_dict)
    return (r_ell ** 2) > 1.0


def envelope_signed_distance(points_body: np.ndarray, envelope_dict: dict[str, Any]) -> np.ndarray:
    """Compute approximate signed distance to envelope: (1 - sqrt(sum_i (u_i / a_i)^2)) * mean(a_i)."""
    t0 = envelope_dict["t0"] if "t0" in envelope_dict else envelope_dict
    mean_a = float(t0["mean_semi_axis_um"])
    r_ell = envelope_normalized_radius(points_body, envelope_dict)
    return (1.0 - r_ell) * mean_a
