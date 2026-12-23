"""Fold-local diagnostics for causal anchor deviations and cell geometry."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from functools import lru_cache, partial
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree

from embryo4d.baselines.base import build_b2_test_inputs, prepare_train_tables
from embryo4d.eval.metrics import compute_envelope_oob_rate, fair_energy_score
from embryo4d.models.anchor import centered_anchor
from embryo4d.models.features import (
    DT_MIN, KNN_K, B2EventCursor, DivisionRecord, FrameState, build_frames_and_samples, knn_neighbors,
)
from embryo4d.models.reversion import WINDOWS, deviation_triples, iv_beta


def eta_fingerprint(
    states: Sequence[FrameState],
    dd_by_state: Sequence[np.ndarray],
    moving_by_state: Sequence[np.ndarray],
    band: tuple[float, float] = (0.8, 1.25),
    whiten: bool = False,
    *,
    graphs: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray]] | None = None,
) -> dict:
    """Pool relative radial and transverse innovations from fixed contact graphs."""
    from embryo4d.models.noise_prior import bond_graph

    values = [np.asarray(dd, dtype=np.float64) for dd in dd_by_state]
    if len(values) != len(states) or len(moving_by_state) != len(states):
        raise ValueError("states, displacement arrays, and moving indices must align")
    if graphs is not None and len(graphs) != len(states):
        raise ValueError("cached graphs must align with states")
    if any(dd.shape != (len(moving), 3) for dd, moving in zip(values, moving_by_state, strict=True)):
        raise ValueError("displacements must have one 3-vector per moving cell")

    n_zero_axes = 0
    if whiten and any(len(dd) for dd in values):
        sigma = np.concatenate(values, axis=0).std(axis=0)
        n_zero_axes = int(np.count_nonzero(sigma == 0.0))
        sigma[sigma == 0.0] = 1.0
        values = [dd / sigma for dd in values]

    radial = []
    transverse = []
    variances = []
    skipped = 0
    for i, (state, dd, moving) in enumerate(zip(states, values, moving_by_state, strict=True)):
        variance = float(dd.var(axis=0).mean()) if len(dd) else 0.0
        if variance == 0.0:
            skipped += 1
            continue
        variances.append(variance)
        pairs, distances, directions = bond_graph(state.pos, moving) if graphs is None else graphs[i]
        contact = (distances >= band[0]) & (distances < band[1])
        ixs, jxs = pairs[contact].T
        unit = directions[contact]
        relative = dd[ixs] - dd[jxs]
        along = np.einsum("ij,ij->i", relative, unit)
        orthogonal = relative - along[:, None] * unit
        radial.append(along)
        transverse.append(np.einsum("ij,ij->i", orthogonal, orthogonal) / 2.0)

    n_pairs = sum(map(len, radial))
    eta_par = eta_perp = ratio = float("nan")
    if n_pairs:
        variance_scale = 2.0 * float(np.mean(variances))
        eta_par = float(np.var(np.concatenate(radial)) / variance_scale)
        eta_perp = float(np.mean(np.concatenate(transverse)) / variance_scale)
        if eta_perp > 0.0:
            ratio = eta_par / eta_perp
    return {
        "eta_par": eta_par, "eta_perp": eta_perp, "ratio": ratio, "n_pairs": n_pairs,
        "n_states": len(variances), "n_skipped": skipped, "n_zero_axes": n_zero_axes,
    }


def _grid_state(state: FrameState) -> FrameState:
    grid = int(round(state.t_min / DT_MIN))
    if abs(state.t_min - grid * DT_MIN) > 1e-6:
        raise ValueError("diagnostic state time must lie on the DT_MIN grid")
    return replace(state, frame=grid, t_min=grid * DT_MIN, pos=state.pos - state.pos.mean(axis=0))


def single_step_dd(gen, state, events_next, seeds, z_scale, *, test_inputs=None, keep_trace=False) -> dict:
    """Follow the model's one-step path from an observed state using shared lineage."""
    if z_scale not in (0.0, 1.0):
        raise ValueError("diagnostic z_scale must be 0 or 1")
    state = _grid_state(state)
    divisions, disappear = events_next
    collected = defaultdict(list)
    original_mode = gen.sampling_mode
    gen.sampling_mode = "all_mean" if z_scale == 0.0 else "full"
    try:
        for seed in seeds:
            trace = {}
            end = gen._step(state, divisions, disappear, gen._make_rngs(int(seed)), test_inputs, trace=trace)
            old_idx = trace["kept_idx"]
            new_idx = trace["kept_new_idx"]
            # The trace already contains a_next - a_start on the aligned kept cells.
            base = state.pos[old_idx] + trace["delta_a"]
            collected["dd_pre"].append(trace["pos_pre_pi"][new_idx] - base)
            collected["dd_post"].append(trace["pos_post_pi"][new_idx] - base)
            collected["dd_model"].append(trace["dd_flow"] + trace["dd_det"])
            collected["z"].append(trace["z"])
            collected["edge_miss"].append(trace["edge_miss"])
            if keep_trace:
                collected["traces"].append((end, trace))
    finally:
        gen.sampling_mode = original_mode
    if "dd_pre" not in collected:
        raise ValueError("single_step_dd requires at least one seed")

    return {
        **{key: np.stack(collected[key]) for key in ("dd_pre", "dd_post", "dd_model", "z")},
        "keys": tuple(state.attrs.keys[int(idx)] for idx in old_idx),
        "moving_idx": old_idx,
        "edge_miss": collected["edge_miss"],
        "traces": collected["traces"],
    }


def conditional_innovation(dd_samples: np.ndarray) -> np.ndarray:
    """Remove the starting state's ensemble-mean displacement from each sample."""
    return dd_samples - dd_samples.mean(axis=0, keepdims=True)


def _neighborhood(state: FrameState) -> tuple[np.ndarray, np.ndarray]:
    k = min(KNN_K, max(len(state.pos) - 1, 0))
    neighbors = knn_neighbors(state.pos, k)
    distances = np.linalg.norm(state.pos[neighbors] - state.pos[:, None], axis=2)
    return neighbors, distances


def _keyed_edges(state: FrameState, neighbors: np.ndarray) -> set[tuple[str, str]]:
    keys = state.attrs.keys
    return {tuple(sorted((keys[i], keys[j]))) for i, row in enumerate(neighbors) for j in row}


def _distance_summary(nearest: np.ndarray, ratio: np.ndarray, thresholds: Mapping[str, float]) -> dict:
    if not len(nearest):
        return {"n_cells": 0, "below_p01": None, "below_p10": None, "nn_mean": None, "nn_cv": None,
                "nn1_nn6_median": None}
    mean = float(nearest.mean())
    return {
        "n_cells": len(nearest),
        "below_p01": float(np.mean(nearest < thresholds["p01"])),
        "below_p10": float(np.mean(nearest < thresholds["p10"])),
        "nn_mean": mean, "nn_cv": float(nearest.std() / mean) if mean else None,
        "nn1_nn6_median": float(np.median(ratio[np.isfinite(ratio)])) if np.any(np.isfinite(ratio)) else None,
    }


def _multistep_metrics(state, start_edges, start_keys, thresholds):
    neighbors, distances = _neighborhood(state)
    edges = _keyed_edges(state, neighbors)
    common = start_keys.intersection(state.attrs.keys)
    old_common = {edge for edge in start_edges if edge[0] in common and edge[1] in common}
    new_common = {edge for edge in edges if edge[0] in common and edge[1] in common}

    def turnover(old, new):
        return len(old ^ new) / len(old | new) if old or new else 0.0

    if distances.shape[1]:
        nearest = distances[:, 0]
        spread = distances.mean(axis=1)
        ratio = np.divide(nearest, spread, out=np.full(len(nearest), np.nan), where=spread > 0.0)
        age = state.t_min - state.attrs.birth_t_min
        newborn = ~state.attrs.is_t0 & (age <= 10.0)
    else:
        nearest = ratio = np.empty(0)
        newborn = np.empty(0, dtype=bool)
    return {
        "all": _distance_summary(nearest, ratio, thresholds),
        "newborn": _distance_summary(nearest[newborn], ratio[newborn], thresholds),
        "other": _distance_summary(nearest[~newborn], ratio[~newborn], thresholds),
        "neighbor_turnover": turnover(start_edges, edges),
        "neighbor_turnover_common": turnover(old_common, new_common),
    }


def multistep(
    gen, truth_frames, start_frame, h_list=(0, 1, 3, 5, 10), seeds=(), thresholds=None, *, test_inputs=None,
) -> dict:
    """Compare shared rollout prefixes with truth indexed by its original frame number."""
    if len(h_list) == 0 or len(seeds) == 0 or thresholds is None:
        raise ValueError("multistep requires horizons, seeds, and training reference cutoffs")
    truth_lookup = {(s.embryo, s.frame): s for s in truth_frames}
    longest = max(h_list)
    track_projection = getattr(gen, "pi_params", None) is not None

    def rollout(seed, mode):
        traces = []
        trace_arg = {"traces": traces} if track_projection else {}
        traj = gen.rollout_from(start_frame, test_inputs, longest, int(seed), sampling_mode=mode, **trace_arg)
        mothers = _moved_mothers(traj, traces, test_inputs) if track_projection else []
        return traj, mothers

    sampled = [rollout(seed, "full") for seed in seeds]
    deterministic, deterministic_mothers = rollout(seeds[0], "all_mean")
    start_edges = _keyed_edges(start_frame, _neighborhood(start_frame)[0])
    start_keys = set(start_frame.attrs.keys)
    result = {}
    for h in h_list:
        truth = truth_lookup.get((start_frame.embryo, start_frame.frame + h))
        result[h] = {
            "t_min": start_frame.t_min + h * DT_MIN,
            "truth_missing": truth is None,
            "truth": _multistep_metrics(truth, start_edges, start_keys, thresholds) if truth is not None else None,
            "samples": [_multistep_metrics(traj[h], start_edges, start_keys, thresholds) for traj, _ in sampled],
            "deterministic": _multistep_metrics(deterministic[h], start_edges, start_keys, thresholds),
        }
        if track_projection:
            result[h]["projection_mothers"] = {
                "samples": [mothers[h] for _, mothers in sampled],
                "deterministic": deterministic_mothers[h],
            }
    return result


def _moved_mothers(traj, traces, test_inputs):
    """Count mothers displaced by the preceding projection on each rollout prefix."""
    cursor = B2EventCursor(test_inputs)
    cursor.pop_until(traj[0].t_min)
    moved = n_divisions = 0
    result = [{"n_moved": 0, "n_divisions": 0, "rate": None}]
    for i, (state, next_) in enumerate(zip(traj, traj[1:])):
        divisions, _ = cursor.pop_until(next_.t_min)
        n_divisions += len(divisions)
        if divisions and i > 0:
            prev = traces[i - 1]
            mothers = [state.attrs.keys.index(event.mother_key) for event in divisions]
            delta = prev["pos_post_pi"][mothers] - prev["pos_pre_pi"][mothers]
            moved += int(np.count_nonzero(np.linalg.norm(delta, axis=1) > 1e-12))
        result.append({"n_moved": moved, "n_divisions": n_divisions, "rate": _ratio_or_none(moved, n_divisions)})
    return result


def curvature_free_beta(rows, neighbors, *, min_strength, min_samples, dd_next=None) -> dict:
    """Subtract the current-frame neighbors' deviations before lagged IV."""
    grouped = defaultdict(dict)
    columns = ("d_prev", "d_curr", "d_next")
    for i, row in enumerate(rows):
        values = [row[name] for name in columns]
        if dd_next is not None:
            values[-1] = row["d_curr"] + dd_next[i]
        group = (row["embryo"], row["frame"])
        grouped[group][row["key"]] = np.asarray(values)

    local = []
    for group, values in grouped.items():
        for key, values_i in values.items():
            nearby = neighbors[group][key]
            if len(nearby) and all(j in values for j in nearby):
                centered = values_i - np.mean([values[j] for j in nearby], axis=0)
                local.append(dict(zip(columns, centered, strict=True)))
    return iv_beta(local, min_strength=min_strength, min_samples=min_samples)


@dataclass(frozen=True)
class TruthDivision:
    state: FrameState
    divisions: tuple[DivisionRecord, ...]
    daughter_idx: int
    observed: np.ndarray
    other: np.ndarray
    cutoffs: Mapping[str, float]
    disappear: tuple[str, ...] = ()

    @property
    def event(self) -> DivisionRecord:
        return self.divisions[self.daughter_idx]


def _average_optional(values) -> float | None:
    present = [value for value in values if value is not None]
    return float(np.mean(present)) if present else None


def _division_metrics(pred: np.ndarray, truth: TruthDivision) -> dict:
    mid = pred.mean(axis=1)
    sep = pred[:, 1] - pred[:, 0]
    true_mid = truth.observed.mean(axis=0)
    true_sep = truth.observed[1] - truth.observed[0]
    spacing = np.linalg.norm(sep, axis=1)
    denom = spacing * np.linalg.norm(true_sep)
    valid = denom > 0.0
    cos = (sep[valid] @ true_sep) / denom[valid]
    metrics = {
        "midpoint_error": float(np.linalg.norm(mid - true_mid, axis=1).mean()),
        "separation_error": float(np.linalg.norm(sep - true_sep, axis=1).mean()),
        "direction_error_deg": _average_optional(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))),
        "spacing_lower_tail": float(np.mean(spacing < truth.cutoffs["sister_p05"])),
        "sister_minimum_spacing": float(spacing.min()),
        "other_below_p01": None, "other_below_p10": None, "daughter_neighbor_distance_error": None,
    }
    if len(pred) >= 2:
        metrics["energy_score"] = fair_energy_score(
            np.column_stack((mid, sep)), np.concatenate((true_mid, true_sep)),
        )
    if len(truth.other):
        actual = np.linalg.norm(truth.observed[:, None, :] - truth.other, axis=2)
        sampled = np.linalg.norm(pred[:, :, None, :] - truth.other, axis=3)
        nearest = sampled.min(axis=2)
        k = min(KNN_K, len(truth.other))
        order = np.argsort(actual, axis=1, kind="stable")[:, :k]
        delta = np.take_along_axis(sampled - actual, order[None, :, :], axis=2)
        metrics.update(
            other_below_p01=float(np.mean(nearest < truth.cutoffs["p01"])),
            other_below_p10=float(np.mean(nearest < truth.cutoffs["p10"])),
            daughter_neighbor_distance_error=float(np.abs(delta).mean()),
        )
    return metrics


def _summarize_divisions(rows) -> dict:
    if not rows:
        return {"n_divisions": 0, "midpoint_error": None, "separation_error": None, "spacing_lower_tail": None}
    summary = {key: _average_optional([row[key] for row in rows]) for key in rows[0]}
    for key in ("sister_minimum_spacing", "mean_sister_minimum_spacing"):
        summary[key] = min(row[key] for row in rows)
    return {"n_divisions": len(rows), **summary}


def division_screen(gen_by_arm, truth_divisions, windows, n_samples=16, seed=20261202, *, fold=0, embryos=None) -> dict:
    """Score each observed division using matched sample seeds and mean placements."""
    if n_samples < 2:
        raise ValueError("division screen requires at least two samples for energy scores")
    grouped = defaultdict(list)
    for event in truth_divisions:
        grouped[(event.state.embryo, event.state.frame)].append(event)
    embryos = sorted({embryo for embryo, _ in grouped} if embryos is None else embryos)
    rng = np.random.default_rng(seed)
    seeds_by_frame = {frame: rng.integers(0, 2**31, size=n_samples) for frame in sorted(grouped)}
    last_end = max((hi for _, hi in windows), default=None)
    results = {}
    for arm, gen in gen_by_arm.items():
        by_embryo = defaultdict(list)
        for frame, events in sorted(grouped.items()):
            first = events[0]
            seeds = seeds_by_frame[frame]

            def sample(one_seed, mean=False):
                arrays = gen.sample_divisions_from_state(
                    first.state, first.divisions, int(one_seed), mean=mean, disappear=first.disappear,
                )
                positions = np.stack(arrays, axis=1)
                if not np.isfinite(positions).all():
                    raise FloatingPointError(f"non-finite division placements for {arm} at {frame}")
                return positions

            draws = np.stack([sample(one_seed) for one_seed in seeds])
            means = sample(seeds[0], mean=True)[None, :, :, :]
            for truth in events:
                i = truth.daughter_idx
                sampled = _division_metrics(draws[:, i], truth)
                deterministic = _division_metrics(means[:, i], truth)
                is_t0 = bool(truth.state.attrs.is_t0[truth.state.attrs.keys.index(truth.event.mother_key)])
                by_embryo[frame[0]].append((truth.event.t_min, is_t0, {
                    **sampled, **{f"mean_{key}": value for key, value in deterministic.items()},
                }))

        rows = []
        for embryo in embryos:
            all_rows = by_embryo[embryo]
            for lo, hi in windows:
                in_window = [(t0, row) for t, t0, row in all_rows if lo <= t < hi or t == hi == last_end]
                rows.append({
                    "arm": arm, "embryo": embryo, "fold": fold, "window": f"{lo:g}-{hi:g}",
                    **_summarize_divisions([row for _, row in in_window]),
                    "t0_mothers": _summarize_divisions([row for t0, row in in_window if t0]),
                })
        results[arm] = rows
    return results


def _calibration_cutoffs(data, train_embryos) -> dict[int, dict[str, float]]:
    train_states = data.traj_df.loc[data.traj_df["embryo"].isin(train_embryos)]
    train_stages = data.eval_frames_df.loc[data.eval_frames_df["embryo"].isin(train_embryos)]
    stages_by_frame = defaultdict(list)
    for row in train_stages.itertuples(index=False):
        stages_by_frame[(row.embryo, int(row.frame))].append(int(row.stage_min))
    selected = train_states.merge(train_stages[["embryo", "frame"]].drop_duplicates(), on=["embryo", "frame"])
    all_distances = defaultdict(list)
    for (embryo, raw_frame), points in selected.groupby(["embryo", "frame"], sort=True):
        pos = points[["ap", "lr", "dv"]].to_numpy(dtype=np.float64)
        if len(pos) >= 2:
            nearest = cKDTree(pos).query(pos, k=2)[0][:, 1]
            for stage in stages_by_frame[(embryo, raw_frame)]:
                all_distances[stage].append(nearest)
    if not all_distances:
        raise ValueError("diagnostic overlap thresholds require training stage coordinates")
    quantiles = {"p005": 0.5, "p01": 1.0, "p02": 2.0, "p05": 5.0, "p10": 10.0}
    result = {}
    for stage, parts in all_distances.items():
        values = np.percentile(np.concatenate(parts), list(quantiles.values()))
        result[stage] = dict(zip(quantiles, map(float, values), strict=True))
    return result


def _near_stage(cutoffs, t_min):
    return min(cutoffs, key=lambda stage: (abs(stage - t_min), stage))


def _truth_by_frame(data, embryos):
    tables = prepare_train_tables(data.traj_df, data.cells_df, data.events_df, embryos, frame="centered", mode="B2")
    frames, _, _ = build_frames_and_samples(tables)
    by_embryo = {embryo: [] for embryo in embryos}
    for state in frames:
        by_embryo[state.embryo].append(state)
    test_inputs, events_next = {}, {}
    for embryo, states in by_embryo.items():
        traj, cells, events = (
            table.loc[table["embryo"] == embryo] for table in (tables.trajectories, tables.cells, tables.events)
        )
        inputs = build_b2_test_inputs(embryo, traj, cells, events, [], frame="fixed")
        test_inputs[embryo] = inputs
        cursor = B2EventCursor(inputs)
        for state in states:
            cursor.pop_until(state.t_min)
            events_next[(embryo, state.frame)] = cursor.pop_until(state.t_min + DT_MIN)
    return by_embryo, test_inputs, events_next


def _required_truth_divisions(data, train_embryos, truth_lookup, events_next, cutoffs, end_min):
    events = data.events_df
    train = events.loc[events["embryo"].isin(train_embryos) & (events["t_div_min"] > 0.0)]
    first = train[["d1_birth_ap", "d1_birth_lr", "d1_birth_dv"]].to_numpy(dtype=np.float64)
    second = train[["d2_birth_ap", "d2_birth_lr", "d2_birth_dv"]].to_numpy(dtype=np.float64)
    if not len(first):
        raise ValueError("division spacing thresholds require training division observations")
    sister_p05 = float(np.percentile(np.linalg.norm(second - first, axis=1), 5))
    cases = []
    for key, state in sorted(truth_lookup.items()):
        divisions, disappear = events_next[key]
        next_ = truth_lookup.get((state.embryo, state.frame + 1))
        if next_ is None or not divisions:
            continue
        next_idx = {cell: i for i, cell in enumerate(next_.attrs.keys)}
        for index, event in enumerate(divisions):
            if any(cell not in next_idx for cell in event.daughter_keys) or event.t_min > end_min:
                continue
            daughter_idx = np.array([next_idx[cell] for cell in event.daughter_keys])
            others = np.ones(len(next_.pos), dtype=bool)
            others[daughter_idx] = False
            cases.append(TruthDivision(
                state, tuple(divisions), index, next_.pos[daughter_idx], next_.pos[others],
                {**cutoffs[_near_stage(cutoffs, event.t_min)], "sister_p05": sister_p05}, tuple(disappear),
            ))
    return cases


def _paired_indices(state, next_):
    next_idx = {key: i for i, key in enumerate(next_.attrs.keys)}
    old = np.array([i for i, key in enumerate(state.attrs.keys) if key in next_idx], dtype=np.int64)
    new = np.array([next_idx[state.attrs.keys[i]] for i in old], dtype=np.int64)
    return old, new


def _eta_report(states, displacements, moving, graphs):
    return {
        **eta_fingerprint(states, displacements, moving, graphs=graphs),
        "whitened": eta_fingerprint(states, displacements, moving, whiten=True, graphs=graphs),
    }


def _ratio_or_none(numerator, denominator):
    return float(numerator / denominator) if denominator else None


def _projection_row(gen, end, trace, right, events_next, cutoffs, envelope):
    from embryo4d.models.exclusion import birth_sister_pairs_sampled
    from embryo4d.models.repulsion import COINCIDENT_UM, _edge_geometry, r0_at, undirected_knn_pairs

    divisions, _ = events_next
    params = gen.pi_params
    radius = r0_at(params, end.t_min)
    n_kept = len(trace["kept_idx"])
    sister_pairs = birth_sister_pairs_sampled(n_kept, len(divisions))
    pre, post = trace["pos_pre_pi"], trace["pos_post_pi"]

    def geometry(pos):
        nearest = cKDTree(pos).query(pos, k=2)[0][:, 1] if len(pos) > 1 else np.empty(0)
        pairs = undirected_knn_pairs(pos, params.knn)
        distances, _ = _edge_geometry(pos, pairs)
        return {
            **{label: _ratio_or_none(np.count_nonzero(nearest < cutoff), len(nearest))
               for label, cutoff in cutoffs.items()},
            "wall_ratio": _ratio_or_none(np.count_nonzero((distances >= 0.99 * radius) &
                                                        (distances <= 1.01 * radius)), len(distances)),
            "oob": compute_envelope_oob_rate(pos, envelope),
        }

    true_idx = {key: i for i, key in enumerate(right.attrs.keys)}
    observed_pairs = np.asarray([
        (true_idx[end.attrs.keys[i]], true_idx[end.attrs.keys[j]])
        for i, j in sister_pairs if end.attrs.keys[i] in true_idx and end.attrs.keys[j] in true_idx
    ], dtype=np.int64).reshape(-1, 2)
    valid_pairs = np.asarray([
        (i, j) for i, j in sister_pairs if end.attrs.keys[i] in true_idx and end.attrs.keys[j] in true_idx
    ], dtype=np.int64).reshape(-1, 2)
    true_r, _ = _edge_geometry(right.pos, observed_pairs)
    post_r, _ = _edge_geometry(post, valid_pairs)
    true_close = true_r < radius
    pairs = undirected_knn_pairs(pre, params.knn)
    distances, _ = _edge_geometry(pre, pairs)
    sister_set = {tuple(pair) for pair in sister_pairs}
    sister = np.asarray([tuple(pair) in sister_set for pair in pairs], dtype=bool)
    newborn_edge = np.any(pairs >= n_kept, axis=1)
    active = (distances > COINCIDENT_UM) & (distances < radius) & ~sister
    categories = {"sisters": sister, "daughter_other": newborn_edge & ~sister, "other": ~newborn_edge}
    return {
        "pre": geometry(pre), "post": geometry(post), "truth": geometry(right.pos),
        "active_edges": {label: int(np.count_nonzero(mask & active)) for label, mask in categories.items()},
        "edges": {label: int(np.count_nonzero(mask)) for label, mask in categories.items()},
        "n_sisters": len(true_r), "n_truth_close_sisters": int(np.count_nonzero(true_close)),
        "n_preserved_close_sisters": int(np.count_nonzero(true_close & (post_r < radius))),
        "n_truth_sisters_below_p01": int(np.count_nonzero(true_r < cutoffs["p01"])),
        "n_post_sisters_below_p01": int(np.count_nonzero(post_r < cutoffs["p01"])),
        "moved_cell_fraction": _ratio_or_none(trace["pi_stats"]["n_moved_cells"], len(pre)),
        "rms_displacement": trace["pi_stats"]["disp_rms"],
        "p99_displacement": trace["pi_stats"]["disp_p99"],
    }


def _summarize_projection(rows):
    def count(key):
        return sum(row[key] for row in rows)

    return {
        "metrics": {
            name: {metric: _average_optional([row[name][metric] for row in rows]) for metric in rows[0][name]}
            for name in ("pre", "post", "truth")
        },
        "edge_push_rate": {
            name: _ratio_or_none(sum(row["active_edges"][name] for row in rows),
                                sum(row["edges"][name] for row in rows))
            for name in rows[0]["edges"]
        },
        "n_steps": len(rows),
        "preserved_close_sister_rate": _ratio_or_none(count("n_preserved_close_sisters"), count("n_truth_close_sisters")),
        "sister_below_p01_truth": _ratio_or_none(count("n_truth_sisters_below_p01"), count("n_sisters")),
        "sister_below_p01_post": _ratio_or_none(count("n_post_sisters_below_p01"), count("n_sisters")),
        "movement_per_step": {
            metric: _average_optional([row[metric] for row in rows])
            for metric in ("moved_cell_fraction", "rms_displacement", "p99_displacement")
        },
    }


def _fingerprints(gens, lookup, inputs, events_next, diagnostics_seed, truth_dev, audit, cutoffs, envelopes):
    from embryo4d.models.noise_prior import bond_graph

    possible = []
    for (embryo, original_frame), state in sorted(lookup.items()):
        right = lookup.get((embryo, original_frame + 1))
        if right is not None and 100.0 <= state.t_min <= 180.0:
            old, new = _paired_indices(state, right)
            if len(old) >= 50:
                possible.append((state, right, old, new))
    if len(possible) < 40:
        raise ValueError(f"U27.1 requires 40 eligible truth frames, found {len(possible)}")
    rng = np.random.default_rng(diagnostics_seed)
    chosen = [possible[i] for i in rng.choice(len(possible), 40, replace=False)]
    seeds = tuple(map(int, rng.integers(0, 2**31, size=8)))
    states, _, moving, _ = map(list, zip(*chosen, strict=True))
    graphs = [bond_graph(state.pos, idx) for state, idx in zip(states, moving, strict=True)]
    truth = [truth_dev(right)[new] - truth_dev(state)[old] for state, right, old, new in chosen]
    result = {"truth": _eta_report(states, truth, moving, graphs)}
    audit["fingerprint_frames"] = [
        {"embryo": state.embryo, "frame": state.frame, "t_min": state.t_min} for state in states
    ]
    audit["fingerprint_seeds"] = list(seeds)
    repeated_states = [state for state in states for _ in seeds]
    repeated_indices = [idx for idx in moving for _ in seeds]
    repeated_graphs = [graph for graph in graphs for _ in seeds]
    for arm, gen in gens.items():
        pooled = defaultdict(list)
        pi_rows, edge_miss = [], []
        keep_trace = getattr(gen, "pi_params", None) is not None
        for state, right, old, _ in chosen:
            key = (state.embryo, state.frame)
            evaluation = single_step_dd(gen, state, events_next[key], seeds, 1.0,
                                        test_inputs=inputs[state.embryo], keep_trace=keep_trace)
            measured = {key: i for i, key in enumerate(evaluation["keys"])}
            ids = [measured[state.attrs.keys[i]] for i in old]
            for field in ("dd_pre", "dd_post", "z"):
                pooled[field].extend(evaluation[field][:, ids])
            pooled["conditional"].extend(conditional_innovation(evaluation["dd_post"][:, ids]))
            edge_miss.extend(value for value in evaluation["edge_miss"] if np.isfinite(value))
            if keep_trace:
                threshold = cutoffs[_near_stage(cutoffs, right.t_min)]
                pi_rows.extend(
                    _projection_row(gen, end, trace, right, events_next[key], threshold, envelopes[state.embryo])
                    for end, trace in evaluation["traces"]
                )
        primary = _eta_report(repeated_states, pooled["dd_post"], repeated_indices, repeated_graphs)
        primary["pre_pi"] = _eta_report(repeated_states, pooled["dd_pre"], repeated_indices, repeated_graphs)
        primary["conditional"] = _eta_report(repeated_states, pooled["conditional"], repeated_indices, repeated_graphs)
        if getattr(gen, "noise_prior", "none") != "none":
            primary["z"] = _eta_report(repeated_states, pooled["z"], repeated_indices, repeated_graphs)
        if edge_miss:
            primary["edge_miss"] = float(np.mean(edge_miss))
        if pi_rows:
            primary["pi_audit"] = _summarize_projection(pi_rows)
        result[arm] = primary
    return result


def _iv_and_curvature(gens, frames, lookup, test_inputs, events_next, anchor, seed, want_iv, want_curvature, rules):
    rows = deviation_triples(frames, lambda embryo: anchor)
    by_key = defaultdict(dict)
    neighbors = {}
    for key in sorted({(row["embryo"], row["frame"]) for row in rows}):
        state = lookup[key]
        if want_curvature:
            keys = state.attrs.keys
            neighbors[key] = {
                key_i: tuple(keys[j] for j in nn)
                for key_i, nn in zip(keys, _neighborhood(state)[0], strict=True)
            }
        for arm, gen in gens.items():
            readout = single_step_dd(gen, state, events_next[key], (seed,), 0.0, test_inputs=test_inputs[key[0]])
            by_key[key][arm] = {
                cell: (flow, post) for cell, flow, post in zip(
                    readout["keys"], readout["dd_model"][0], readout["dd_post"][0], strict=True,
                )
            }
    iv, local = {}, {}
    rows = [row for row in rows
            if all(row["key"] in values for values in by_key[(row["embryo"], row["frame"])].values())]

    def select_model(subset, arm, component):
        return np.asarray([
            by_key[(row["embryo"], row["frame"])][arm][row["key"]][component] for row in subset
        ]).reshape(-1, 3)

    limits = {name: rules[name] for name in ("min_strength", "min_samples")}
    estimate = partial(iv_beta, **limits)
    if want_iv:
        for lo, hi in WINDOWS:
            in_window = [row for row in rows if row["window"] == (lo, hi)]
            layers = {}
            for layer in ("all", "t0", "newborn", "other"):
                subset = in_window if layer == "all" else [row for row in in_window if row["layer"] == layer]
                model = {arm: estimate(subset, select_model(subset, arm, 0)) for arm in gens}
                layers[layer] = {"beta_true": estimate(subset), "beta_model": model.get("C_t0"), "beta_by_arm": model}
            iv[f"{lo:g}-{hi:g}"] = layers
    if want_curvature:
        curvature_estimate = partial(curvature_free_beta, **limits)
        for lo, hi in ((0, 40), (40, 100), (100, 180)):
            entries = [row for row in rows if lo <= row["t_min"] < hi or row["t_min"] == hi == 180]
            local[f"{lo}-{hi}"] = {
                "truth": curvature_estimate(entries, neighbors),
                **{arm: curvature_estimate(entries, neighbors, dd_next=select_model(entries, arm, 1)) for arm in gens},
            }
    return iv, local


def fold_diagnostics(data, unit, gens, *, diagnostics_seed, kinds, rules, embryo_limit=None, division_limit=None) -> dict:
    """Score only the unit's held-out truths using training-only anchors and distance cutoffs."""
    train_embryos = tuple(sorted(unit["train_embryos"]))
    embryos = sorted(unit["eval_embryos"])
    if set(train_embryos).intersection(embryos):
        raise ValueError("diagnostic training and held-out embryos must be disjoint")
    if embryo_limit is not None:
        embryos = embryos[:embryo_limit]
    frames, inputs, events_next = _truth_by_frame(data, embryos)
    lookup = {(state.embryo, state.frame): state for states in frames.values() for state in states}
    stage: dict = {"fingerprints": {}, "iv": {}, "division": {}, "multistep": {}, "curvature": {}}
    audit = {"training_embryos": list(train_embryos), "eval_embryos": embryos, "diagnostics_seed": diagnostics_seed}
    kinds = set(kinds)
    need_cutoffs = bool(kinds & {"division", "multistep"}) or (
        "fingerprints" in kinds and any(getattr(gen, "pi_params", None) is not None for gen in gens.values())
    )
    cutoffs = _calibration_cutoffs(data, train_embryos) if need_cutoffs else {}
    if need_cutoffs:
        audit["nearest_neighbor_cutoffs"] = cutoffs
    if "division" in kinds:
        early, screen, late = (tuple(rules["division"][f"{name}_window"]) for name in ("early", "screen", "late"))
        # Keep the descriptive window between the two decision windows.
        windows = (early, screen, (screen[1], late[0]), late) if screen[1] < late[0] else (early, screen, late)
        cases = _required_truth_divisions(data, train_embryos, lookup, events_next, cutoffs, late[1])
        audit["available_division_count"] = len(cases)
        if division_limit is not None:
            cases = cases[:division_limit]
        audit["n_division_events"] = len(cases)
        start = perf_counter()
        stage["division"] = division_screen(
            gens, cases, windows,
            seed=diagnostics_seed, fold=unit.get("cv_fold", 0), embryos=embryos,
        )
        audit["division_screen_seconds"] = perf_counter() - start
    if "multistep" in kinds:
        rng = np.random.default_rng(diagnostics_seed + 100)
        seeds = tuple(map(int, rng.integers(0, 2**31, size=4)))
        audit["multistep_seeds"] = list(seeds)
        for arm, gen in gens.items():
            stage["multistep"][arm] = {}
            for embryo, states in frames.items():
                start = min(states, key=lambda state: (abs(state.t_min - 120.0), state.frame))
                threshold = cutoffs[_near_stage(cutoffs, start.t_min)]
                stage["multistep"][arm][embryo] = multistep(
                    gen, states, start, seeds=seeds, thresholds=threshold, test_inputs=inputs[embryo],
                )
    if kinds & {"fingerprints", "iv", "curvature"}:
        anchor = gens.get("C_t0", next(iter(gens.values()))).anchor
        if anchor is None:
            raise ValueError("diagnostics require a fitted causal anchor")

        @lru_cache(None)
        def raw_anchor(embryo, raw_frame):
            return anchor.raw(lookup[(embryo, raw_frame)])

        class TruthAnchor:
            def raw(self, state):
                return raw_anchor(state.embryo, state.frame)

        source = TruthAnchor()

        def truth_dev(state):
            return state.pos - state.pos.mean(axis=0) - centered_anchor(source, state)[0]

        if "fingerprints" in kinds:
            stage["fingerprints"] = _fingerprints(
                gens, lookup, inputs, events_next, diagnostics_seed, truth_dev, audit, cutoffs, data.envelopes_by_embryo,
            )
        if kinds & {"iv", "curvature"}:
            stage["iv"], stage["curvature"] = _iv_and_curvature(
                gens, frames, lookup, inputs, events_next, source, diagnostics_seed, "iv" in kinds, "curvature" in kinds,
                rules["reversion"],
            )
    return {**stage, "audit": audit}
