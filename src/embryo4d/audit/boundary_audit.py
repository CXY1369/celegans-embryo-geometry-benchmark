"""Pure geometry and volume calculations for the fixed boundary audit."""

import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt
from scipy.spatial import ConvexHull, Delaunay, QhullError

SPACING = 0.5
VOXEL_UM3 = 0.25 ** 3
SHELLS = ("E", "F0", "F1", "F2", "F4", "EF2", "CH0", "CH2")
CONVEX = {"E": True, "F0": False, "F1": False, "F2": False, "F4": False, "EF2": False, "CH0": True, "CH2": True}
JUDGED_STAGES = ("4–11", "12–23", "24–49")
MED_MIN, P10_MIN, MAX_FAIL = 0.90, 0.80, 1
LOOSE_FILL = 0.70
N_REF_MIN = 3


def dilate(mask: np.ndarray, d_um: float, spacing: float = SPACING) -> np.ndarray:
    if not mask.any():
        return mask.copy()
    return mask | (distance_transform_edt(~mask, sampling=spacing) <= d_um)


def convex_hull_mask(mask: np.ndarray) -> np.ndarray:
    points = np.argwhere(mask)
    try:
        hull = ConvexHull(points)
        triangulation = Delaunay(points[hull.vertices])
        lattice = np.indices(mask.shape, dtype=np.int32).reshape(3, -1).T
        return mask | (triangulation.find_simplex(lattice) >= 0).reshape(mask.shape)
    except QhullError as exc:
        raise ValueError("Cannot construct a three-dimensional convex hull") from exc


def build_shells(f0: np.ndarray, ellipsoid: np.ndarray) -> dict[str, np.ndarray]:
    if f0.shape != ellipsoid.shape or f0.dtype != bool or ellipsoid.dtype != bool:
        raise ValueError("F0 and E must be boolean arrays of the same shape")
    if not f0.any() or not ellipsoid.any():
        raise ValueError("Empty initial shell")
    distance = distance_transform_edt(~f0, sampling=SPACING)
    f1, f2, f4 = (f0 | (distance <= d) for d in (0.5, 1.0, 2.0))
    ch0 = convex_hull_mask(f0)
    return {
        "E": ellipsoid, "F0": f0, "F1": f1, "F2": f2, "F4": f4,
        "EF2": ellipsoid | f2, "CH0": ch0, "CH2": dilate(ch0, 1.0),
    }


def touches_border(mask: np.ndarray) -> bool:
    return any(np.take(mask, (0, -1), axis=axis).any() for axis in range(mask.ndim))


def relation(frame: int, frame_t0: int) -> str:
    if frame < frame_t0:
        return "before"
    return "after" if frame > frame_t0 else "same"


def frame_counts(grid: np.ndarray, a1: np.ndarray, shell: np.ndarray) -> dict:
    fg = grid > 0
    n_fg, n_a1, n_shell = (int(mask.sum()) for mask in (fg, a1, shell))
    if not n_fg or not n_shell:
        raise ValueError("Frame foreground and shell must both be nonempty")
    return {
        "fg_points": n_fg, "a1_points": n_a1, "shell_points": n_shell,
        "inside_frac": int((fg & shell).sum()) / n_fg,
        "fill_fg": n_fg / n_shell, "fill_a1": n_a1 / n_shell,
        "capacity_fg": n_fg <= n_shell, "capacity_a1": n_a1 <= n_shell,
    }


def outside_centroid(grid: np.ndarray, shell: np.ndarray, body: np.ndarray) -> tuple[float, float, float]:
    points = body[((grid > 0) & ~shell).ravel()]
    if len(points) == 0:
        return (np.nan, np.nan, np.nan)
    ap, lr, dv = points.mean(axis=0)
    return float(ap), float(lr), float(dv)


def recenter_shift(
    c_t0: np.ndarray, c_t: np.ndarray, rotation: np.ndarray, spacing: float = SPACING,
) -> np.ndarray:
    return np.rint((c_t0 - c_t) @ rotation / spacing).astype(int)


def recentered_inside_frac(grid: np.ndarray, shell: np.ndarray, shift: np.ndarray) -> float:
    moved = np.argwhere(grid > 0) + np.asarray(shift, dtype=int)
    if len(moved) == 0:
        raise ValueError("Cannot recenter an empty foreground")
    valid = ((moved >= 0) & (moved < grid.shape)).all(axis=1)
    return int(shell[tuple(moved[valid].T)].sum()) / len(moved)


def cell_containment(grid: np.ndarray, shell: np.ndarray) -> pd.DataFrame:
    if np.any(grid < 0):
        raise ValueError("Negative segmentation label")
    size = int(grid.max()) + 1
    total = np.bincount(grid.ravel(), minlength=size)
    inside = np.bincount(grid[shell], minlength=size)
    labels = np.flatnonzero(total[1:]) + 1
    return pd.DataFrame({
        "label": labels, "n_true": total[labels], "n_inside": inside[labels],
        "cell_in": inside[labels] / total[labels],
    })


def frame_summary(cells: pd.DataFrame) -> dict:
    values = cells["cell_in"].to_numpy()
    return {
        "n_cells": len(values),
        "cell_in_med": float(np.median(values)) if len(values) else np.nan,
        "cell_in_p10": float(np.percentile(values, 10)) if len(values) else np.nan,
        "n_cells_below_080": int((values < P10_MIN).sum()),
    }


def frame_passes(counts: dict, summary: dict) -> bool:
    return bool(
        counts["capacity_fg"] and summary["cell_in_med"] >= MED_MIN and summary["cell_in_p10"] >= P10_MIN
    )


def shell_verdicts(frames: pd.DataFrame) -> pd.DataFrame:
    judged = frames.loc[frames["rel"].eq("after") & frames["stage"].isin(JUDGED_STAGES)]
    index = pd.MultiIndex.from_product((SHELLS, JUDGED_STAGES), names=["shell", "stage"])
    verdicts = (
        judged.groupby(["shell", "stage"])["passes"]
        .agg(n_judged="size", n_pass="sum")
        .reindex(index, fill_value=0)
        .reset_index()
    )
    verdicts["stage_passes"] = verdicts["n_judged"].gt(0) & (
        verdicts["n_judged"] - verdicts["n_pass"]
    ).le(MAX_FAIL)
    verdicts["shell_passes"] = verdicts.groupby("shell")["stage_passes"].transform("all")
    return verdicts


def recommended_shell(verdicts: pd.DataFrame, shells: pd.DataFrame) -> tuple[str | None, list[str]]:
    passed = set(verdicts.loc[verdicts["shell_passes"], "shell"])
    if not passed:
        return None, []
    medians = shells.loc[shells["shell"].isin(passed)].groupby("shell")["shell_points"].median()
    tied = [shell for shell in SHELLS if shell in passed and medians[shell] == medians.min()]
    return tied[0], tied if len(tied) > 1 else []


def extent(points_body: np.ndarray) -> dict:
    lower, upper = np.percentile(points_body, [0.5, 99.5], axis=0)
    result = {}
    for axis, center, lo, hi in zip(("ap", "lr", "dv"), points_body.mean(axis=0), lower, upper, strict=True):
        result.update({f"c_{axis}": float(center), f"{axis}_lo": float(lo), f"{axis}_hi": float(hi)})
    return result


def total_volume(vol: pd.DataFrame) -> pd.DataFrame:
    return vol.groupby(["embryo", "frame"], as_index=False)["n_voxels"].sum().rename(
        columns={"n_voxels": "v_tot_vox"}
    )


def division_table(vol: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    if vol.duplicated(["embryo", "frame", "cell"]).any():
        raise ValueError("Duplicate embryo, frame, cell in volume table")
    if events.duplicated(["embryo", "mother"]).any():
        raise ValueError("Duplicate embryo, mother in event table")

    by_cell = {
        key: group.set_index("frame")["n_voxels"].sort_index()
        for key, group in vol.groupby(["embryo", "cell"], sort=False)
    }
    empty = pd.Series(dtype=float)
    records = []
    for event in events.itertuples(index=False):
        mother = by_cell.get((event.embryo, event.mother), empty)
        tail = mother.loc[mother.index <= event.mother_end_frame].tail(3)
        v_m = float(tail.median()) if len(tail) else np.nan
        gap_m = event.mother_end_frame - tail.index[-1] if len(tail) else np.nan
        d1 = by_cell.get((event.embryo, event.daughter_1), empty)
        d2 = by_cell.get((event.embryo, event.daughter_2), empty)
        window = pd.Index(range(event.birth_frame + 2, event.birth_frame + 5))
        common = window.intersection(d1.index).intersection(d2.index)
        v_d1 = v_d2 = r = s = np.nan
        status = "no_sisters"
        if len(common):
            v_d1, v_d2 = float(d1.loc[common].median()), float(d2.loc[common].median())
            s = v_d1 / (v_d1 + v_d2)
            status = "no_mother"
            if len(tail):
                r = (v_d1 + v_d2) / v_m
                status = "ok"
        records.append({
            "v_m_vox": v_m, "n_m": len(tail), "gap_m": gap_m,
            "v_d1_vox": v_d1, "v_d2_vox": v_d2, "n_common": len(common),
            "r": r, "s": s, "status": status,
        })
    columns = ["v_m_vox", "n_m", "gap_m", "v_d1_vox", "v_d2_vox", "n_common", "r", "s", "status"]
    return pd.concat([events.reset_index(drop=True), pd.DataFrame(records, columns=columns)], axis=1)


def _reference_medians(table: pd.DataFrame, key: str, value: str) -> dict[str, tuple[float, int]]:
    result = {}
    for name, group in table.groupby(key, sort=False):
        values = group[value].to_numpy(dtype=float)
        finite = values[np.isfinite(values)]
        result[name] = (float(np.median(finite)) if len(finite) >= N_REF_MIN else np.nan, len(finite))
    return result


def split_prediction(div: pd.DataFrame, heldout: str) -> dict[str, tuple[float, int]]:
    return _reference_medians(div.loc[div["embryo"].ne(heldout)], "mother", "s")


def loo_split(div: pd.DataFrame) -> pd.DataFrame:
    predictions = {embryo: split_prediction(div, embryo) for embryo in div["embryo"].unique()}
    pairs = [predictions[e].get(m, (np.nan, 0)) for e, m in zip(div["embryo"], div["mother"], strict=True)]
    return div.assign(s_pred=[p[0] for p in pairs], n_ref=[p[1] for p in pairs])


def daughters_map(events: pd.DataFrame) -> dict[str, tuple[str, str]]:
    pairs = events[["mother", "daughter_1", "daughter_2"]].drop_duplicates()
    if pairs["mother"].duplicated().any():
        raise ValueError("Inconsistent daughter pair for the same mother")
    return {mother: (d1, d2) for mother, d1, d2 in pairs.itertuples(index=False, name=None)}


def propagate(
    v0: dict[str, float], daughters: dict[str, tuple[str, str]], s_pred: dict[str, float],
) -> dict[str, float]:
    values = dict(v0)
    pending = list(v0)
    while pending:
        mother = pending.pop()
        if mother not in daughters:
            continue
        d1, d2 = daughters[mother]
        if d1 == d2 or d1 in values or d2 in values:
            raise ValueError(f"Division does not form a tree at {mother}")
        share = s_pred.get(mother, np.nan)
        values[d1] = values[mother] * share
        values[d2] = values[mother] * (1 - share)
        pending.extend((d1, d2))
    return values


def stage_multiplier(ratios: pd.DataFrame, heldout: str) -> dict[str, tuple[float, int]]:
    refs = ratios.loc[ratios["embryo"].ne(heldout) & ratios["rel"].eq("after")]
    return _reference_medians(refs, "stage", "v_tot_over_t0")
