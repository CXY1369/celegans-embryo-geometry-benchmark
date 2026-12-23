"""Measurements for the CShaper segmentation audit, with no input/output."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from itertools import product
from math import comb

import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.stats import spearmanr

from embryo4d.audit.envelope import envelope_normalized_radius, envelope_out_of_bounds

VOXEL_UM = 0.25
GRID_STEP_UM2 = 0.07519375
STAGES = ("<4", "4–11", "12–23", "24–49", "50–99", "100–199", "200–350", ">350")
CANDIDATES = ("adj6", "adj18", "adj26", "gap1_axis", "shared_zero")
NEIGHBORS = tuple(d for d in product((-1, 0, 1), repeat=3) if d != (0, 0, 0))
PAIR_STATES = ("n_pair_positive", "n_pair_zero", "n_pair_nan", "n_pair_absent")


def stage(n_nuc: int) -> str:
    return STAGES[np.searchsorted((4, 12, 24, 50, 100, 200, 351), n_nuc, side="right")]


def ratio(numerator, denominator):
    return numerator / denominator if denominator else np.nan


def coverage_thresholds(fg: int, common: int, n_nuc: int, n_common: int) -> dict:
    excluded = fg - common
    valid = fg > 0 and n_nuc > 0
    return {
        "excluded_fg_frac": ratio(excluded, fg),
        "nuc_with_seg_frac": ratio(n_common, n_nuc),
        "pass_10": valid and excluded * 10 <= fg and n_common * 10 >= n_nuc * 9,
        "pass_05": valid and excluded * 20 <= fg and n_common * 20 >= n_nuc * 19,
    }


@dataclass
class Coverage:
    metrics: dict
    names: set[str]
    labels_by_name: dict[str, int] | None
    anomalies: dict[str, dict]


def coverage(
    counts: dict[int, int],
    names: dict[int, str],
    nucleus_names,
    daughters: dict[str, tuple[str, str]],
) -> Coverage:
    nuc_rows = Counter(nucleus_names)
    nuclei = set(nuc_rows)
    seg_rows = Counter(names[label] for label in counts if label in names)
    segmented = set(seg_rows)
    common = nuclei & segmented
    nuc_only = nuclei - segmented
    parents_in_seg = {
        daughter: mother
        for mother, children in daughters.items() if mother in segmented
        for daughter in children
    }
    missing_with_parent = nuc_only & parents_in_seg.keys()
    categories = Counter()
    volumes = Counter()
    for label, count in counts.items():
        if label not in names:
            kind, detail = "unnamed", "unnamed"
        elif (name := names[label]) in nuclei:
            kind, detail = "common", "common"
        elif name not in daughters:
            kind, detail = "other", "other_no_event"
        elif (n_daughters := len(nuclei.intersection(daughters[name]))) == 0:
            kind, detail = "other", "other_event_no_daughter"
        else:
            kind, detail = "lag", ("lag_one_daughter" if n_daughters == 1 else "lag_two_daughters")
        categories[detail] += 1
        volumes[kind] += count

    anomalies = {}
    duplicate_nuclei = {name: count for name, count in nuc_rows.items() if count > 1}
    duplicate_labels = {
        name: sorted(label for label in counts if names.get(label) == name)
        for name, count in seg_rows.items() if count > 1
    }
    if duplicate_nuclei:
        anomalies["duplicate_nucleus_names"] = duplicate_nuclei
    if duplicate_labels:
        anomalies["duplicate_label_names"] = duplicate_labels
    by_name = None if duplicate_labels else {
        names[label]: label for label in counts if label in names
    }

    fg = sum(counts.values())
    assert sum(volumes[kind] for kind in ("common", "unnamed", "lag", "other")) == fg
    return Coverage({
        "n_nuc": len(nuclei),
        "n_nuc_rows": sum(nuc_rows.values()),
        "n_seg": len(counts),
        "n_seg_unnamed": categories["unnamed"],
        "n_common": len(common),
        "n_nuc_only": len(nuc_only),
        "n_seg_only": len(segmented - nuclei),
        "sets_equal": nuclei == segmented,
        "strict_equal": nuclei == segmented and categories["unnamed"] == 0,
        "n_nuc_only_mother_in_seg": len(missing_with_parent),
        "n_nuc_only_mother_also_in_nuc": sum(
            parents_in_seg[daughter] in nuclei for daughter in missing_with_parent
        ),
        "n_nuc_only_other": len(nuc_only - missing_with_parent),
        **{f"n_{key}": categories[key] for key in (
            "lag_one_daughter", "lag_two_daughters", "other_no_event", "other_event_no_daughter"
        )},
        "fg_voxels": fg,
        **{f"fg_{key}_voxels": volumes[key] for key in ("common", "unnamed", "lag", "other")},
        **{f"fg_{key}_frac": ratio(volumes[key], fg) for key in ("unnamed", "lag", "other")},
        **coverage_thresholds(fg, volumes["common"], len(nuclei), len(common)),
        "stage": stage(len(nuclei)),
    }, segmented, by_name, anomalies)


def middle_frames(rows: pd.DataFrame) -> dict:
    ordered = rows.sort_values("frame")
    passed = ordered.loc[ordered["pass_10"], "frame"]
    middle = ordered.iloc[(len(ordered) - 1) // 2]
    return {
        "mid_pass_frame": int(passed.iloc[(len(passed) - 1) // 2]) if len(passed) else None,
        "mid_frame": int(middle["frame"]),
        "mid_frame_pass_10": bool(middle["pass_10"]),
    }


def _pair_counts(first, second, base: int) -> Counter:
    low = np.minimum(first, second).astype(np.int64)
    high = np.maximum(first, second)
    codes, counts = np.unique(low * base + high, return_counts=True)
    return Counter({divmod(int(code), base): int(count) for code, count in zip(codes, counts)})


def _shifted(labels, offset):
    first = tuple(slice(None, -d or None) if d >= 0 else slice(-d, None) for d in offset)
    second = tuple(slice(d, None) if d >= 0 else slice(None, d) for d in offset)
    return labels[first], labels[second]


def neighbor_pairs(labels: np.ndarray) -> dict[str, Counter]:
    by_dimension = {1: Counter(), 2: Counter(), 3: Counter()}
    gap1 = Counter()
    base = int(labels.max()) + 1
    for offset in NEIGHBORS:
        # Each undirected offset is represented by just one orientation.
        if offset < (0, 0, 0):
            continue
        first, second = _shifted(labels, offset)
        mask = (first > 0) & (second > 0) & (first != second)
        dimension = sum(d != 0 for d in offset)
        by_dimension[dimension].update(_pair_counts(first[mask], second[mask], base))
        if dimension == 1:
            axis = offset.index(1)
            middle = labels[tuple(slice(1, -1) if i == axis else slice(None) for i in range(3))]
            first, second = _shifted(labels, tuple(2 * d for d in offset))
            mask = (first > 0) & (middle == 0) & (second > 0) & (first != second)
            gap1.update(_pair_counts(first[mask], second[mask], base))
    faces = by_dimension[1]
    edges = faces + by_dimension[2]
    return {"adj6": faces, "adj18": edges, "adj26": edges + by_dimension[3], "gap1_axis": gap1}


@dataclass
class ZeroNeighbors:
    near_positive: tuple[np.ndarray, ...]
    between: np.ndarray
    shared_pairs: Counter
    n_zero_multi: int


def zero_neighbors(labels: np.ndarray) -> ZeroNeighbors:
    # The maximum filter identifies just the zeros with a positive voxel in range.
    near = np.nonzero((labels == 0) & (ndimage.maximum_filter(labels, size=3, mode="constant") > 0))
    padded = np.pad(labels, 1)
    first = np.zeros(len(near[0]), dtype=labels.dtype)
    second = np.zeros_like(first)
    multi = np.zeros(len(first), dtype=bool)
    for dx, dy, dz in NEIGHBORS:
        neighbor = padded[near[0] + dx + 1, near[1] + dy + 1, near[2] + dz + 1]
        new_label = (neighbor > 0) & (neighbor != first) & (neighbor != second)
        multi |= new_label & (second != 0)
        second[new_label & (first != 0) & (second == 0)] = neighbor[
            new_label & (first != 0) & (second == 0)
        ]
        first[new_label & (first == 0)] = neighbor[new_label & (first == 0)]
    between = second > 0
    shared = between & ~multi
    pairs = _pair_counts(first[shared], second[shared], int(labels.max()) + 1)
    return ZeroNeighbors(near, between, pairs, int(multi.sum()))


def zero_classes(labels: np.ndarray, neighbors: ZeroNeighbors) -> tuple:
    zero = labels == 0
    components, n_components = ndimage.label(zero, structure=ndimage.generate_binary_structure(3, 1))
    on_boundary = np.zeros(n_components + 1, dtype=bool)
    for axis in range(3):
        on_boundary[components.take([0, -1], axis=axis)] = True
    on_boundary[0] = False
    near_connected = on_boundary[components[neighbors.near_positive]]
    n_out = int(on_boundary[components].sum())
    n_zero = int(zero.sum())
    result = []
    for is_out, total in ((True, n_out), (False, n_zero - n_out)):
        mask = near_connected == is_out
        n_near = int(mask.sum())
        n_between = int((mask & neighbors.between).sum())
        result.append((total - n_near, n_near - n_between, n_between))
    assert sum(map(sum, result)) == n_zero
    assert sum(neighbors.shared_pairs.values()) + neighbors.n_zero_multi == sum(r[2] for r in result)
    return tuple(result)


def nuclei_envelope(points_body: np.ndarray, t0: dict) -> dict:
    radii = envelope_normalized_radius(points_body, t0)
    n_out = int(envelope_out_of_bounds(points_body, t0).sum())
    quantiles = np.percentile(radii, [50, 90, 99, 100]) if len(radii) else [np.nan] * 4
    return {
        "n_nuc_rows": len(radii), "n_nuc_outside": n_out, "nuc_outside_frac": ratio(n_out, len(radii)),
        **dict(zip(("radius_median", "radius_p90", "radius_p99", "radius_max"), quantiles)),
    }


def _outside_axis_counts(outside_body: np.ndarray, t0: dict) -> np.ndarray:
    axes = np.asarray(t0["axes_body"])
    principal = (outside_body - t0["center_body_um"]) @ axes
    axis = np.argmax(np.abs(principal) / t0["semi_axes_um"], axis=1)
    return np.bincount(axis, minlength=3)


def outside_axes(points_body: np.ndarray, t0: dict) -> np.ndarray:
    return _outside_axis_counts(points_body[envelope_out_of_bounds(points_body, t0)], t0)


def foreground_envelope(indices: np.ndarray, transform: dict, t0: dict) -> dict:
    points_body = (indices * VOXEL_UM - transform["origin_um"]) @ np.asarray(
        transform["rotation_seg_to_body"]
    ).T
    axes = outside_axes(points_body, t0)
    n_out = int(axes.sum())
    vol = len(indices) * VOXEL_UM ** 3
    ellipsoid_vol = t0["ellipsoid_volume_um3"]
    return {
        "fg_volume_um3": vol, "ellipsoid_volume_um3": ellipsoid_vol,
        "fg_volume_over_ellipsoid": ratio(vol, ellipsoid_vol),
        "fg_outside_voxels": n_out, "fg_outside_frac": ratio(n_out, len(indices)),
        **{f"fg_outside_axis{i}_frac": ratio(int(count), n_out) for i, count in enumerate(axes, 1)},
    }


def on_grid(values: np.ndarray) -> np.ndarray:
    multiples = values / GRID_STEP_UM2
    return np.abs(multiples - np.rint(multiples)) < 1e-3


def grid_stats(values: np.ndarray) -> dict:
    positive = values[values > 0]
    n_positive = len(positive)
    n_grid = int(on_grid(positive).sum())
    smallest = float(positive.min()) if n_positive else np.nan
    return {
        "n_positive": n_positive, "n_grid": n_grid, "grid_frac": ratio(n_grid, n_positive),
        "min_positive": smallest, "min_positive_over_u": smallest / GRID_STEP_UM2,
    }


class StatPairs:
    """Raw rows and their merged unordered-pair values for each frame."""

    def __init__(self, table: pd.DataFrame):
        self.frame_ids = {int(col) for col in table.columns if col.isdigit()}
        ordered_frames = sorted(self.frame_ids)
        self.raw = table[[str(frame) for frame in ordered_frames]].to_numpy(dtype=float)
        self._frame_index = {frame: idx for idx, frame in enumerate(ordered_frames)}
        endpoint_names = table[["cell1", "cell2"]].to_numpy(dtype=str)
        names, indices = np.unique(endpoint_names, return_inverse=True)
        self._names = names
        self._name_ids = {name: idx for idx, name in enumerate(names)}
        self._endpoints = indices.reshape(-1, 2)
        unordered = np.sort(self._endpoints, axis=1)
        self_rows = unordered[:, 0] == unordered[:, 1]
        self.n_self_rows = int(self_rows.sum())
        rows = np.flatnonzero(~self_rows)
        pairs, first, groups, counts = np.unique(
            unordered[rows], axis=0, return_index=True, return_inverse=True, return_counts=True
        )
        self._pairs = pairs
        self._values = self.raw[rows[first]].copy()
        duplicates = np.flatnonzero(counts > 1)
        self.n_duplicate_pairs = len(duplicates)
        self.conflicts = []
        for group in duplicates:
            values = self.raw[rows[groups == group]]
            self._values[group] = np.fmax.reduce(values, axis=0)
            unequal = np.fmin.reduce(values, axis=0) < self._values[group]
            for idx in np.flatnonzero(unequal):
                pair = tuple(names[pairs[group]])
                distinct = np.unique(values[:, idx][np.isfinite(values[:, idx])])
                self.conflicts.append((ordered_frames[idx], pair, distinct.tolist()))

    def raw_frame(self, frame: int) -> np.ndarray | None:
        return self.raw[:, self._frame_index[frame]] if frame in self._frame_index else None

    def table_names(self, raw_frame: np.ndarray) -> set[str]:
        ids = np.unique(self._endpoints[~np.isnan(raw_frame)])
        return set(self._names[ids])

    def _pair_mask(self, names: set[str]) -> np.ndarray:
        included = np.zeros(len(self._names), dtype=bool)
        included[[self._name_ids[name] for name in names if name in self._name_ids]] = True
        return included[self._pairs].all(axis=1)

    def named_pairs(self, frame: int, names: set[str]) -> dict:
        mask = self._pair_mask(names)
        return {
            tuple(pair): value
            for pair, value in zip(self._names[self._pairs[mask]], self._values[mask, self._frame_index[frame]])
        }

    def rows_outside(self, names: set[str]) -> int:
        included = np.zeros(len(self._names), dtype=bool)
        included[[self._name_ids[name] for name in names if name in self._name_ids]] = True
        return len(self._endpoints) - int(included[self._endpoints].all(axis=1).sum())

    def record_states(self, frame: int, common: set[str] | None) -> dict:
        total = comb(len(common), 2) if common is not None else np.nan
        if common is None or frame not in self._frame_index:
            return {"n_common_pairs": total, **dict.fromkeys((*PAIR_STATES, "n_decidable"), np.nan)}
        values = self._values[self._pair_mask(common), self._frame_index[frame]]
        positive = int((values > 0).sum())
        zero = int((values == 0).sum())
        nan = int(np.isnan(values).sum())
        absent = total - len(values)
        assert positive + zero + nan + absent == total
        return {
            "n_common_pairs": total, "n_pair_positive": positive, "n_pair_zero": zero,
            "n_pair_nan": nan, "n_pair_absent": absent, "n_decidable": positive + zero,
        }


def compare_pairs(candidate: dict | None, stat: dict | None, method: str) -> dict:
    result = dict.fromkeys((
        "n_stat_positive", "n_candidate", "n_intersection", "jaccard", "only_stat",
        "only_candidate", "only_candidate_zero", "only_candidate_nan", "only_candidate_absent",
        "proxy_ratio_median", "proxy_ratio_p10", "proxy_ratio_p90", "shared_grid_round_equals_count",
        *(f"shared_{group}_{metric}" for group in ("all", "grid", "off_grid")
          for metric in ("n_pairs", "spearman", "area_over_u_count_median")),
    ), np.nan)
    if candidate is None or stat is None:
        return result

    candidates = {pair for pair, count in candidate.items() if count >= 1}
    positive = {pair for pair, value in stat.items() if value > 0}
    both = sorted(candidates & positive)
    candidate_only = candidates - positive
    result.update(
        n_stat_positive=len(positive), n_candidate=len(candidates), n_intersection=len(both),
        jaccard=ratio(len(both), len(candidates | positive)),
        only_stat=len(positive - candidates), only_candidate=len(candidate_only),
        only_candidate_zero=sum(stat.get(pair) == 0 for pair in candidate_only),
        only_candidate_nan=sum(np.isnan(stat[pair]) for pair in candidate_only if pair in stat),
        only_candidate_absent=sum(pair not in stat for pair in candidate_only),
    )
    counts = np.array([candidate[pair] for pair in both], dtype=float)
    areas = np.array([stat[pair] for pair in both], dtype=float)
    if method in ("adj6", "gap1_axis") and both:
        p10, median, p90 = np.percentile(counts * VOXEL_UM ** 2 / areas, [10, 50, 90])
        result.update(proxy_ratio_median=median, proxy_ratio_p10=p10, proxy_ratio_p90=p90)
    if method == "shared_zero":
        grid = on_grid(areas)
        for group, mask in (("all", np.ones(len(areas), dtype=bool)), ("grid", grid), ("off_grid", ~grid)):
            group_area, group_count = areas[mask], counts[mask]
            prefix = f"shared_{group}"
            result[f"{prefix}_n_pairs"] = len(group_area)
            if len(group_area):
                result[f"{prefix}_area_over_u_count_median"] = np.median(
                    group_area / (GRID_STEP_UM2 * group_count)
                )
            if len(group_area) >= 2 and np.ptp(group_area) > 0 and np.ptp(group_count) > 0:
                result[f"{prefix}_spearman"] = spearmanr(group_count, group_area).statistic
        result["shared_grid_round_equals_count"] = int(
            (np.rint(areas[grid] / GRID_STEP_UM2) == counts[grid]).sum()
        )
    return result
