"""Lagged-IV drift estimates and the T1 deterministic reversion displacement."""

from __future__ import annotations

from dataclasses import replace
from typing import Callable, Mapping, Sequence

import numpy as np

from embryo4d.models.anchor import AnchorSource, DeviationSet, centered_anchor
from embryo4d.models.features import FrameState, TrainingSet
from embryo4d.models.migration import _migration_rows_by_frame
from embryo4d.models.repulsion import RepulsionParams, r0_at


REVERSION_FORM = "kappa_piecewise_v1"
WINDOWS = ((0.0, 20.0), (20.0, 40.0), (40.0, 100.0), (100.0, 180.0))
KAPPA_NODES = (10.0, 30.0, 70.0, 140.0)


def deviation_triples(
    frames_by_embryo: Mapping[str, Sequence[FrameState]], anchor_for: Callable[[str], AnchorSource],
) -> list[dict]:
    """Collect same-cell deviations across consecutive original frames with table support."""
    rows = []
    for embryo, frames in sorted(frames_by_embryo.items()):
        if len(frames) < 3:
            continue
        source = anchor_for(embryo)
        ordered = sorted(frames, key=lambda state: state.frame)
        deviations = {}
        for prev, curr, next_ in zip(ordered, ordered[1:], ordered[2:]):
            if prev.frame + 1 != curr.frame or curr.frame + 1 != next_.frame:
                continue
            t_min = curr.t_min
            window = next((bounds for bounds in WINDOWS if bounds[0] <= t_min < bounds[1]), None)
            if t_min == WINDOWS[-1][1]:
                window = WINDOWS[-1]
            if window is None:
                continue
            for state in (prev, curr, next_):
                if state.frame not in deviations:
                    anchor, in_table = centered_anchor(source, state)
                    dev = state.pos - state.pos.mean(axis=0, keepdims=True) - anchor
                    deviations[state.frame] = {key: value for key, value, ok in zip(state.attrs.keys, dev, in_table, strict=True) if ok}
            prev_dev, curr_dev, next_dev = (deviations[state.frame] for state in (prev, curr, next_))
            for i, key in enumerate(curr.attrs.keys):
                if key not in prev_dev or key not in curr_dev or key not in next_dev:
                    continue
                if curr.attrs.is_t0[i]:
                    layer = "t0"
                elif t_min - curr.attrs.birth_t_min[i] <= 10.0:
                    layer = "newborn"
                else:
                    layer = "other"
                rows.append({
                    "embryo": embryo, "frame": curr.frame, "key": key, "t_min": t_min, "window": window,
                    "layer": layer, "d_prev": prev_dev[key], "d_curr": curr_dev[key], "d_next": next_dev[key],
                })
    return rows


def iv_beta(
    rows: Sequence[dict], dd_next: np.ndarray | None = None, *, min_strength: float, min_samples: int,
) -> dict:
    """Estimate the no-intercept slope using the previous deviation as the instrument."""
    prev = np.asarray([row["d_prev"] for row in rows], dtype=np.float64).reshape(-1, 3)
    curr = np.asarray([row["d_curr"] for row in rows], dtype=np.float64).reshape(-1, 3)
    if dd_next is None:
        next_ = np.asarray([row["d_next"] for row in rows], dtype=np.float64).reshape(-1, 3)
        dd_next = next_ - curr
    else:
        dd_next = np.asarray(dd_next, dtype=np.float64)
        if dd_next.shape != curr.shape:
            raise ValueError("dd_next must have shape (len(rows), 3)")

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        denominator = np.sum(curr * prev)
        beta = float(np.sum(dd_next * prev) / denominator)
        strength = float(denominator / (np.linalg.norm(curr) * np.linalg.norm(prev)))
    n = len(rows)
    valid = np.isfinite(beta) and np.isfinite(strength)
    return {"beta": beta if valid else float("nan"), "strength": strength,
            "n": n, "weak": bool(not valid or strength < min_strength or n < min_samples)}


def fit_kappa(training: TrainingSet, loo_sources: Mapping[str, AnchorSource], *, reversion_rules: Mapping) -> dict:
    """Fit nonnegative piecewise-linear drift strengths using leave-one-out anchor deviations."""
    frames: dict[str, list[FrameState]] = {}
    for state in training.frames:
        frames.setdefault(state.embryo, []).append(state)
    groups = {window: [] for window in WINDOWS}
    for row in deviation_triples(frames, loo_sources.__getitem__):
        groups[row["window"]].append(row)
    kappa_table, estimates, weak_windows = {}, {}, []
    for node, window in zip(KAPPA_NODES, WINDOWS, strict=True):
        lo, hi = window
        label = f"{lo:g}-{hi:g}"
        estimate = iv_beta(groups[window], min_strength=reversion_rules["min_strength"],
                           min_samples=reversion_rules["min_samples"])
        beta = estimate["beta"]
        estimates[label] = estimate
        kappa_table[node] = max(0.0, -beta) if np.isfinite(beta) else 0.0
        if estimate["weak"]:
            weak_windows.append(label)
    return {"kappa_table": kappa_table, "beta": estimates, "weak_windows": weak_windows}


def reversion_displacement(
    pos: np.ndarray, anchor_cen: np.ndarray, t_min: float, moving_idx: np.ndarray,
    kappa_table: Mapping[float, float], r0_um: float,
) -> np.ndarray:
    """Return the clipped drift for moving cells and zero displacement for the rest."""
    pos = np.asarray(pos, dtype=np.float64)
    disp = np.zeros_like(pos)
    if not len(moving_idx):
        return disp
    nodes, values = zip(*sorted(kappa_table.items()), strict=True)
    kappa = np.interp(t_min, nodes, values)
    moving = -kappa * (pos[moving_idx] - pos.mean(axis=0) - anchor_cen[moving_idx])
    norm = np.linalg.norm(moving, axis=1)
    limit = 0.5 * r0_um
    clipped = norm > limit
    moving[clipped] *= (limit / norm[clipped])[:, None]
    disp[moving_idx] = moving
    return disp


def reversion_residual(
    train: TrainingSet, deviation: DeviationSet, kappa_table: Mapping[float, float],
    sources: Mapping[str, AnchorSource], r0_params: RepulsionParams,
) -> DeviationSet:
    """Subtract T1 from the clean residual target and recompute the supervised noise scale."""
    q = deviation.delta_d.copy()
    det_disp = np.zeros_like(q) if deviation.det_disp is None else deviation.det_disp.copy()
    for frame, row_by_cell in _migration_rows_by_frame(train).items():
        state = train.frames[frame]
        moving = np.fromiter(row_by_cell, dtype=np.int64)
        rows = np.fromiter(row_by_cell.values(), dtype=np.int64)
        anchor, _ = centered_anchor(sources[state.embryo], state)
        disp = reversion_displacement(state.pos, anchor, state.t_min, moving, kappa_table, r0_at(r0_params, state.t_min))
        q[rows] -= disp[moving]
        det_disp[rows] += disp[moving]
    return replace(deviation, delta_d=q, sigma_z=np.std(q[deviation.supervised], axis=0, ddof=0), det_disp=det_disp)
