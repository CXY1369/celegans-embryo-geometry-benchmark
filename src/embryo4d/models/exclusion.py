"""One short-range exclusion step for migration features and rollouts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np
import pandas as pd

from embryo4d.baselines.base import TrainTables
from embryo4d.models.features import KNN_K, FrameState, TrainingSet
from embryo4d.models.repulsion import (
    COINCIDENT_UM,
    RepulsionFit,
    _edge_geometry,
    _sum_forces,
    r0_at,
    undirected_knn_pairs,
)


PI_FORM = "short_range_exclusion_v1"


@dataclass(frozen=True)
class ExclusionParams:
    r0_mid_t: np.ndarray
    r0_um: np.ndarray
    relax: float = 0.5
    cap_frac: float = 0.5
    knn: int = KNN_K
    iters: int = 1

    def metadata(self) -> dict:
        return {
            "form": PI_FORM, "percentile": 10, "relax": self.relax, "cap_frac": self.cap_frac,
            "knn": self.knn, "iters": self.iters, "skip_newborn_sisters": True,
            "r_table": {"mid_t_min": self.r0_mid_t.tolist(), "d_um": self.r0_um.tolist()},
        }


def exclusion_params_from_fit(fit: RepulsionFit) -> ExclusionParams:
    return ExclusionParams(np.asarray(fit.r0_mid_t, dtype=np.float64), np.asarray(fit.r0_um, dtype=np.float64))


def apply_exclusion(
    pos: np.ndarray, t_min: float, params: ExclusionParams, skip_pairs: np.ndarray | None = None,
) -> tuple[np.ndarray, dict]:
    """Push short edges apart, cap each total displacement, then recenter."""
    stats = {
        "n_active_pairs": 0, "n_moved_cells": 0, "n_clipped": 0, "n_skipped_pairs": 0,
        "n_skip_listed": 0 if skip_pairs is None else len(skip_pairs), "disp_rms": 0.0, "disp_p99": 0.0,
    }
    if len(pos) < 2:
        return pos.copy(), stats

    radius = r0_at(params, t_min)
    pairs = undirected_knn_pairs(pos, params.knn)
    distance, direction = _edge_geometry(pos, pairs)
    active = (distance > COINCIDENT_UM) & (distance < radius)
    if skip_pairs is not None and len(skip_pairs):
        skipped = np.any(
            np.all(pairs[:, None, :] == np.sort(skip_pairs, axis=1)[None, :, :], axis=2), axis=1,
        )
        stats["n_skipped_pairs"] = int(np.count_nonzero(active & skipped))
        active &= ~skipped
    stats["n_active_pairs"] = int(np.count_nonzero(active))
    if not stats["n_active_pairs"]:
        return pos.copy(), stats

    push = 0.5 * params.relax * (radius - distance[active])
    disp = _sum_forces(len(pos), pairs[active], push[:, None] * direction[active])
    norm = np.linalg.norm(disp, axis=1)
    limit = params.cap_frac * radius
    clipped = norm > limit
    disp[clipped] *= (limit / norm[clipped])[:, None]
    norm[clipped] = limit
    moved = norm[norm > 0.0]
    stats["n_clipped"] = int(np.count_nonzero(clipped))
    stats["n_moved_cells"] = len(moved)
    if len(moved):
        stats["disp_rms"] = float(np.sqrt(np.mean(moved**2)))
        stats["disp_p99"] = float(np.percentile(moved, 99))

    out = pos + disp
    out -= out.mean(axis=0)
    return out, stats


def birth_sister_pairs_sampled(n_kept: int, n_divisions: int) -> np.ndarray:
    """Index the adjacent daughter rows appended by the lineage step."""
    return (n_kept + np.arange(2 * n_divisions, dtype=np.int64)).reshape(-1, 2)


def birth_sister_pairs_truth(
    state: FrameState, events_by_embryo: Mapping[str, pd.DataFrame],
) -> np.ndarray:
    """Find the daughter indices whose event belongs to this original frame."""
    events = events_by_embryo.get(state.embryo)
    if events is None:
        return np.empty((0, 2), dtype=np.int64)
    births = events.loc[
        (events["t_div_min"] > 0.0) & (events["birth_frame"] == state.frame), ["daughter_1", "daughter_2"],
    ]
    indices = {key: index for index, key in enumerate(state.attrs.keys)}
    pairs = [
        (indices[first], indices[second])
        for first, second in births.itertuples(index=False, name=None)
        if first in indices and second in indices
    ]
    return np.asarray(pairs, dtype=np.int64).reshape(-1, 2)


def sisters_by_train_frame(training: TrainingSet, tables: TrainTables) -> dict[int, np.ndarray]:
    """Cache only training indices that have a pair to skip."""
    events_by_embryo = dict(tuple(tables.events.groupby("embryo", sort=False)))
    result = {}
    for frame_idx, state in enumerate(training.frames):
        pairs = birth_sister_pairs_truth(state, events_by_embryo)
        if len(pairs):
            result[frame_idx] = pairs
    return result
