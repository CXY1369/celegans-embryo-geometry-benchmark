"""Frozen frame selection, foreground geometry, and metrics for the CShaper screen."""

import json

import numpy as np
import pandas as pd
from scipy import ndimage

from embryo4d.geometry.power_formal import site_grid_index
from embryo4d.manifest import sha256_file

SPACING = 0.5
POINT_VOLUME = 0.125
STOP = 0.940
JUDGED = ("4–11", "12–23", "24–49")
MIN_EMBRYOS = (10, 16, 16)
GAP_T0 = 3
GAP_SEEN = 3
N_SEEN = 115
R1_TOL = 0.02
R1_MAX_ITER = 300
R1_DAMPING = 0.5

EMBRYOS = tuple(f"Sample{i:02d}" for i in range(4, 21))
FRAME_KEY = ["embryo", "frame"]
LIST_KEY = [*FRAME_KEY, "stage"]
LIST_COLUMNS = ["embryo", "stage", "frame", "n_candidates"]


def seen_frames(tables: list[pd.DataFrame]) -> set[tuple[str, int]]:
    return {
        (embryo, int(frame))
        for table in tables
        for embryo, frame in table[FRAME_KEY].drop_duplicates().itertuples(index=False, name=None)
    }


def build_frame_list(
    coverage: pd.DataFrame, starts: dict[str, int], seen: set[tuple[str, int]],
) -> tuple[pd.DataFrame, dict]:
    old_by_embryo = {}
    for embryo, frame in seen:
        old_by_embryo.setdefault(embryo, []).append(frame)
    passing = coverage.loc[coverage["pass_10"].eq(True)]
    by_stage_embryo = passing.groupby(["stage", "embryo"])["frame"].agg(list).to_dict()
    selected = []
    totals = dict.fromkeys(JUDGED, 0)
    for stage in JUDGED:
        for embryo in EMBRYOS:
            frames = by_stage_embryo.get((stage, embryo), ())
            if not frames:
                continue
            old = old_by_embryo.get(embryo, ())
            candidates = sorted(
                int(frame) for frame in frames
                if frame - starts[embryo] >= GAP_T0 and all(abs(frame - f) >= GAP_SEEN for f in old)
            )
            if candidates:
                n = len(candidates)
                totals[stage] += n
                selected.append((embryo, stage, candidates[(n - 1) // 2], n))
    return pd.DataFrame(selected, columns=LIST_COLUMNS), totals


def list_status(frame_list: pd.DataFrame) -> str | None:
    for stage, minimum in zip(JUDGED, MIN_EMBRYOS):
        n = frame_list.loc[frame_list["stage"].eq(stage), "embryo"].nunique()
        if n < minimum:
            return f"停：{stage} 只有 {n} 胚"
    return None


def same_list(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    left = set(a[LIST_KEY].itertuples(index=False, name=None))
    right = set(b[LIST_KEY].itertuples(index=False, name=None))
    return len(left) == len(a) and len(right) == len(b) and left == right


def site_radii(targets, point_volume=POINT_VOLUME) -> np.ndarray:
    return np.cbrt(3 * np.asarray(targets, dtype=np.float64) * point_volume / (4 * np.pi))


def gaussian_score(points_um, sites_um, targets, point_volume=POINT_VOLUME) -> np.ndarray:
    points = np.asarray(points_um, dtype=np.float64)
    sites = np.asarray(sites_um, dtype=np.float64)
    sigma = site_radii(targets, point_volume) / np.sqrt(5)
    score = np.zeros(len(points), dtype=np.float64)
    for i in range(len(sites)):
        delta = points - sites[i]
        score += np.exp(-np.square(delta).sum(axis=1) / (2 * sigma[i] ** 2))
    return score


def select_top_k(score, flat_idx, k) -> np.ndarray:
    if k > len(score):
        raise ValueError("K exceeds the number of scored points")
    flat_idx = np.asarray(flat_idx)
    order = np.lexsort((flat_idx, -np.asarray(score)))
    return np.sort(flat_idx[order[:k]])


def frame_status(plan, sites, targets, g_count, k, n_shell) -> str | None:
    if plan is None:
        return "invalid_input"
    if not plan.is_common.any():
        return "no_common_cells"
    if (sites is None or any(site is None for site in sites)
            or not np.isfinite(sites).all() or (np.asarray(targets) <= 0).any() or g_count == 0):
        return "invalid_input"
    if k > n_shell:
        return "infeasible"
    return None


def fg_dice(n_inter, n_p, n_g) -> float:
    total = n_p + n_g
    return 2 * n_inter / total if total else np.nan


def capacity(k, g, a, n_shell) -> dict:
    return {
        "g_minus_k": g - k,
        "u_k": fg_dice(min(k, a), k, g) if k <= n_shell else np.nan,
        "a_over_g": a / g if g else np.nan,
    }


def check_capacity(n_inter, k, a) -> None:
    if n_inter > min(k, a):
        raise RuntimeError(f"实现错误：|P ∩ G| = {n_inter} > min(K, a) = {min(k, a)}")


def cell_points(grid, p_mask, common_labels) -> tuple[np.ndarray, np.ndarray]:
    labels = np.asarray(common_labels, dtype=np.intp)
    size = int(labels.max(initial=0)) + 1
    return (
        np.bincount(grid.ravel(), minlength=size)[labels],
        np.bincount(grid[p_mask], minlength=size)[labels],
    )


def coverage_stats(values) -> dict:
    return {
        "cov_med": float(np.median(values)) if len(values) else np.nan,
        "cov_p10": float(np.percentile(values, 10)) if len(values) else np.nan,
        "cov_min": float(np.min(values)) if len(values) else np.nan,
    }


def cell_coverage(grid, p_mask, common_labels) -> dict:
    true_points, in_p = cell_points(grid, p_mask, common_labels)
    present = true_points > 0
    return coverage_stats(in_p[present] / true_points[present])


def component_stats(p_mask) -> dict:
    labels, n = ndimage.label(p_mask)
    sizes = np.bincount(labels[p_mask])
    return {"n_components": n, "largest_frac": float(sizes.max() / sizes.sum()) if n else np.nan}


def sites_outside(site_list, rotation, origin, grid_shape, p_mask) -> int:
    indices = (site_grid_index(site, rotation, origin, grid_shape, SPACING) for site in site_list)
    return sum(index is None or not p_mask[index] for index in indices)


def signed_distance_fill(f0, f2, k, spacing=SPACING) -> np.ndarray:
    distance = (ndimage.distance_transform_edt(~f0, sampling=spacing)
                - ndimage.distance_transform_edt(f0, sampling=spacing))
    flat = np.flatnonzero(f2)
    order = np.lexsort((flat, distance[f2]))
    return np.sort(flat[order[:k]])


def verdict(frames: pd.DataFrame, frame_list: pd.DataFrame) -> dict:
    if not same_list(frames, frame_list):
        raise ValueError("实现错误：frames 与名单不符")
    valid = frames["status"].eq("valid")
    if not np.isfinite(frames.loc[valid, "d_fg"]).all():
        raise ValueError("实现错误：有效帧的 d_fg 非有限")
    stage_dfg = frames.loc[valid].groupby("stage")["d_fg"].median().reindex(JUDGED).to_dict()
    all_valid = bool(valid.all())
    dfg_ok = all(value >= STOP for value in stage_dfg.values())
    return {
        "all_valid": all_valid, "stage_dfg": stage_dfg, "dfg_ok": dfg_ok,
        "passed": all_valid and dfg_ok, "failure_counts": frames.loc[~valid, "status"].value_counts().to_dict(),
    }


def paired_differences(frames: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for stage in JUDGED:
        part = frames.loc[frames["stage"].eq(stage)]
        valid = part["status"].eq("valid")
        for ref, ref_valid in (("R1", "converged"), ("R2", "valid"), ("F0", "valid")):
            name = ref.lower()
            status = part[f"{name}_status"]
            ref_ok = status.eq(ref_valid)
            pairs = part.loc[valid & ref_ok]
            diff = pairs["d_fg"] - pairs[f"d_{name}"]
            rows.append(dict(
                stage=stage, ref=ref, n_list=len(part), n_pairs=len(diff), n_ref_failed=int((~ref_ok).sum()),
                diff_med=diff.median() if len(diff) else np.nan,
                n_pos=int(diff.gt(0).sum()), n_zero=int(diff.eq(0).sum()), n_neg=int(diff.lt(0).sum()),
                ref_status_counts=json.dumps(status.value_counts().to_dict(), sort_keys=True),
            ))
    return pd.DataFrame(rows)


def save_handoff(path, flat_idx, grid_shape, plan, lag_labels, sites_um) -> str:
    mothers = sorted(lag_labels)
    np.savez(
        path,
        flat_idx=np.sort(np.asarray(flat_idx, dtype=np.int64)),
        grid_shape=np.asarray(grid_shape, dtype=np.int64),
        labels=np.asarray(plan.labels, dtype=np.int64),
        cell_names=np.asarray(plan.cell_names, dtype=np.str_),
        mother=np.asarray([name if name is not None else "" for name in plan.mother], dtype=np.str_),
        is_common=np.asarray(plan.is_common, dtype=bool),
        targets=np.asarray(plan.targets, dtype=np.int64),
        site_um=np.asarray(sites_um, dtype=np.float64),
        lag_mother=np.asarray(mothers, dtype=np.str_),
        lag_label=np.asarray([lag_labels[name] for name in mothers], dtype=np.int64),
        K=np.array(np.sum(plan.targets, dtype=np.int64), dtype=np.int64),
    )
    return sha256_file(path)


def load_handoff(path) -> dict:
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}
