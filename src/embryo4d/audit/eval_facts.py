"""Pure measurements for the CShaper evaluation facts tables."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist

from embryo4d.eval.metrics import build_training_knn_graph
from embryo4d.geometry import power

DECIDED = ("gain", "loss", "same_yes", "same_no")
RECORDED_CONTACT = ("gain", "loss", "same_yes")
EVENT_KEY = ["embryo", "mother", "j", "post_window"]
EDGE_COLUMNS = ["u", "v", "m", "kept", "in_heldout", "B_e_um", "mean_len_um"]


def positive_stat(value) -> bool:
    return value is not None and np.isfinite(value) and value > 0


def pair_state(stat_value, has_adj) -> str:
    if has_adj and positive_stat(stat_value):
        return "yes"
    if not has_adj and (stat_value is None or stat_value == 0 or np.isnan(stat_value)):
        return "no"
    return "conflict"


def post_frame_state(d1_state, d2_state) -> str:
    if "yes" in (d1_state, d2_state):
        return "yes"
    return "no" if d1_state == d2_state == "no" else "conflict"


def window_state(first, second) -> str:
    if "conflict" in (first, second):
        return "undecidable"
    return first if first == second else "unstable"


def transition(pre, post) -> str:
    if "undecidable" in (pre, post):
        return "undecidable"
    if "unstable" in (pre, post):
        return "unstable"
    if pre == post:
        return f"same_{pre}"
    return "gain" if pre == "no" else "loss"


def reference_flags(events: pd.DataFrame, min_embryos: int = 8) -> pd.DataFrame:
    """Count each matching embryo once and subtract the held-out embryo's vote."""
    if events.duplicated(EVENT_KEY).any():
        raise ValueError("Reference events must be unique by embryo, mother, j and window")
    result = events.assign(
        ref_support=events["outcome"].isin(DECIDED).astype(int),
        ref_yes=events["outcome"].isin(RECORDED_CONTACT).astype(int),
    )
    cols = ["ref_support", "ref_yes"]
    totals = result.groupby(EVENT_KEY[1:], sort=False)[cols].transform("sum")
    result[cols] = totals - result[cols]
    return result.assign(j_in_ref=result["ref_yes"].ge(min_embryos))


def lower_median_frame(frames) -> int:
    ordered = sorted(frames)
    if not ordered:
        raise ValueError("At least one eligible frame is required")
    return ordered[(len(ordered) - 1) // 2]


def pairwise_half_mean(vectors) -> float:
    m = len(vectors)
    if m < 2:
        raise ValueError("At least two vectors are required")
    return float(pdist(vectors).sum() / (m * (m - 1)))


def fold_scale(
    train_positions: dict[str, dict[str, np.ndarray]], heldout_names: set[str], m_min: int, k: int = 6
) -> tuple[pd.DataFrame, pd.DataFrame]:
    by_name = {}
    for embryo, coords in train_positions.items():
        if not coords:
            continue
        center = np.mean(list(coords.values()), axis=0)
        for name, point in coords.items():
            by_name.setdefault(name, {})[embryo] = point - center

    supported = {name: values for name, values in by_name.items() if len(values) >= m_min}
    means = {name: np.mean(list(values.values()), axis=0) for name, values in supported.items()}
    edge_rows = []
    for u, v in build_training_knn_graph(means, set(supported), k=k):
        shared = supported[u].keys() & supported[v].keys()
        vectors = [train_positions[e][u] - train_positions[e][v] for e in sorted(shared)]
        m = len(vectors)
        edge_rows.append(dict(
            u=u, v=v, m=m, kept=m >= m_min, in_heldout=u in heldout_names and v in heldout_names,
            B_e_um=pairwise_half_mean(vectors) if m >= max(m_min, 2) else np.nan,
            mean_len_um=np.linalg.norm(vectors, axis=1).mean() if m else np.nan,
        ))

    name_rows = [
        dict(cell=name, m=len(values), in_heldout=name in heldout_names,
             B_c_um=pairwise_half_mean(list(values.values())) if len(values) >= 2 else np.nan)
        for name, values in sorted(supported.items())
    ]
    return (
        pd.DataFrame(edge_rows, columns=EDGE_COLUMNS).astype({"kept": bool, "in_heldout": bool}),
        pd.DataFrame(name_rows, columns=["cell", "m", "in_heldout", "B_c_um"]).astype({"in_heldout": bool}),
    )


def axis_half_widths(t0: dict) -> np.ndarray:
    return np.linalg.norm(np.asarray(t0["axes_body"]) * t0["semi_axes_um"], axis=1)


def median_widths(widths, excluded) -> np.ndarray:
    return np.median([width for embryo, width in widths.items() if embryo not in excluded], axis=0)


def normalized_radius(points_body, half_widths) -> np.ndarray:
    return np.linalg.norm(np.asarray(points_body) / half_widths, axis=-1)


def oob_stats(radius) -> dict:
    radius = np.asarray(radius)
    if not radius.size or not np.isfinite(radius).all():
        return dict.fromkeys(("n_out", "frac_out", "mean_excess", "r_max"), np.nan)
    outside = radius > 1
    return dict(n_out=int(outside.sum()), frac_out=outside.mean(),
                mean_excess=np.maximum(radius - 1, 0).mean(), r_max=radius.max())


def body_grid(lower, upper, spacing) -> np.ndarray:
    starts = np.ceil(np.asarray(lower) / spacing).astype(int)
    stops = np.floor(np.asarray(upper) / spacing).astype(int)
    axes = [spacing * np.arange(start, stop + 1) for start, stop in zip(starts, stops)]
    return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)


def voronoi_pairs(grid_points, mask, sites) -> tuple[set[tuple[int, int]], int]:
    label_grid = np.zeros(mask.shape, dtype=np.int32)
    assigned = power.assign(grid_points[mask], sites, np.zeros(len(sites)))
    label_grid[mask] = assigned + 1
    return set(power.contact_areas(label_grid, 1.0)), len(sites) - len(np.unique(assigned))
