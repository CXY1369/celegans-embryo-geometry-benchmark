"""Causal L0 anchors and migration deviations."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Mapping, Protocol, Sequence

import numpy as np
import pandas as pd

from embryo4d.baselines.base import TrainTables
from embryo4d.baselines.l0 import L0Generator, resolve_phase
from embryo4d.events.lineage import parse_cell_name
from embryo4d.models.features import FrameState, TrainingSet


T0_BIRTH_RULES = ("zero", "median_beff_v1")


class CVDataStop(ValueError):
    """A registered scientific stop caused by missing supervision."""


def _effective_birth(
    birth_t: float, div_t: float, cell: str, founder: str, generation: int, l0: L0Generator,
) -> tuple[float, float, str]:
    has_birth = np.isfinite(birth_t)
    has_division = np.isfinite(div_t)
    if has_birth and has_division and div_t > birth_t + 1e-9:
        return float(birth_t), float(div_t - birth_t), "observed"

    # Match resolve_phase's duration precedence and minimum duration.
    for source, value in (
        ("km", l0.cell_km.get(cell)),
        ("fg_km", l0.fg_km.get((founder, generation))),
        ("cell_obs", l0.cell_obs_dur.get(cell)),
        ("gen_obs", l0.gen_obs_dur.get(generation)),
        ("default_30", 30.0),
    ):
        if value:
            duration = max(float(value), float(l0.dt_min))
            break
    if has_birth:
        return float(birth_t), duration, source
    if has_division:
        return float(div_t) - duration, duration, source
    return float("nan"), duration, "none"


def fit_t0_birth_table(tables: TrainTables, l0: L0Generator) -> tuple[dict[str, float], dict[str, Any]]:
    traj = tables.trajectories.loc[tables.trajectories["t_min"] >= 0.0]
    t0_cells: set[tuple[str, str]] = set()
    for embryo, group in traj.groupby("embryo", sort=True):
        near_zero = np.isclose(group["t_min"], 0.0, rtol=0.0, atol=1e-12)
        frames = sorted(group.loc[near_zero, "frame"].unique())
        if len(frames) != 1:
            raise ValueError(f"{embryo}: expected one t0 frame, found {frames}")
        t0_cells.update((str(embryo), str(cell)) for cell in group.loc[group["frame"] == frames[0], "cell"])

    late = tables.events.loc[tables.events["late_unconfirmed_2f"], ["embryo", "mother"]]
    late_pairs = set(late.astype(str).itertuples(index=False, name=None))
    births: dict[str, list[float]] = defaultdict(list)
    sources: dict[str, Counter[str]] = defaultdict(Counter)
    dropped: Counter[str] = Counter()
    for row in tables.cells.itertuples(index=False):
        embryo, cell = str(row.embryo), str(row.cell)
        if (embryo, cell) not in t0_cells:
            continue
        birth = float(row.birth_t_min) if pd.notna(row.birth_t_min) else float("nan")
        division = float(row.div_t_min) if pd.notna(row.div_t_min) and (embryo, cell) not in late_pairs else float("nan")
        founder = str(row.founder) if pd.notna(row.founder) else ""
        effective, _, source = _effective_birth(birth, division, cell, founder, int(row.generation), l0)
        if np.isnan(effective):
            dropped[cell] += 1
        else:
            births[cell].append(effective)
            sources[cell][source] += 1

    table = {cell: float(np.median(births[cell])) for cell in sorted(births)}
    info = {
        "rule": "median_beff_v1",
        "n_rows": {cell: len(births[cell]) for cell in table},
        "dur_source": {cell: dict(sources[cell]) for cell in table},
        "dropped": dict(dropped),
        "cells_without_record": sorted({cell for _, cell in t0_cells} - table.keys()),
    }
    return table, info


class AnchorSource(Protocol):
    def raw(self, state: FrameState) -> tuple[np.ndarray, np.ndarray]:
        """Return uncentered anchors and the corresponding table-membership mask."""


def centered_anchor(source: AnchorSource, state: FrameState) -> tuple[np.ndarray, np.ndarray]:
    raw, in_table = source.raw(state)
    raw = np.asarray(raw, dtype=np.float64)
    in_table = np.asarray(in_table, dtype=bool)
    if raw.shape != (len(state.attrs.keys), 3) or in_table.shape != (len(state.attrs.keys),):
        raise ValueError("anchor shape does not match frame")
    if not np.all(np.isfinite(raw)):
        raise ValueError("non-finite anchor")
    return raw - raw.mean(axis=0, keepdims=True), in_table.copy()


class CausalAnchor:
    def __init__(
        self, l0: L0Generator, train_embryos: tuple[str, ...],
        t0_birth: Mapping[str, float] | None = None, t0_birth_info: dict | None = None,
    ) -> None:
        self.l0 = l0
        self.train_embryos = tuple(str(x) for x in train_embryos)
        self.t0_birth = t0_birth
        self.t0_birth_info = t0_birth_info

    @classmethod
    def fit(cls, tables: TrainTables, t0_birth_rule: str = "zero") -> "CausalAnchor":
        if tables.mode != "B2":
            raise ValueError(f"CausalAnchor requires tables.mode='B2', got {tables.mode!r}")
        if t0_birth_rule not in T0_BIRTH_RULES:
            raise ValueError(f"unsupported t0 birth rule: {t0_birth_rule!r}")
        l0 = L0Generator(deterministic_mean=True)
        l0.fit(tables, {}, "B2", "centered")
        embryos = tuple(sorted(str(x) for x in tables.trajectories["embryo"].astype(str).unique()))
        if t0_birth_rule == "median_beff_v1":
            table, info = fit_t0_birth_table(tables, l0)
            return cls(l0, embryos, table, info)
        return cls(l0, embryos)

    def raw(self, state: FrameState) -> tuple[np.ndarray, np.ndarray]:
        values: list[np.ndarray] = []
        in_table: list[bool] = []
        for key, generation, birth, is_t0 in zip(
            state.attrs.keys,
            state.attrs.generation,
            state.attrs.birth_t_min,
            state.attrs.is_t0,
            strict=True,
        ):
            key = str(key)
            info = parse_cell_name(key)
            if bool(is_t0):
                birth_t = 0.0 if self.t0_birth is None else float(self.t0_birth.get(key, 0.0))
            else:
                birth_t = float(birth)
            phi = resolve_phase(
                float(state.t_min),
                birth_t,
                float("nan"),
                key,
                info.founder,
                int(generation),
                self.l0.cell_km,
                self.l0.fg_km,
                self.l0.cell_obs_dur,
                self.l0.gen_obs_dur,
                self.l0.dt_min,
            )
            mu, _ = self.l0._lookup_mu_chol_at_phi(key, phi, info.founder, int(generation))
            values.append(np.asarray(mu, dtype=np.float64))
            in_table.append(key in self.l0.cell_mu)
        return np.asarray(values, dtype=np.float64), np.asarray(in_table, dtype=bool)


class SyntheticAnchor:
    def __init__(self, table: dict[int, np.ndarray], keys: tuple[str, ...]) -> None:
        self.keys = tuple(str(key) for key in keys)
        self.table = {
            int(frame): np.asarray(values, dtype=np.float64).copy()
            for frame, values in table.items()
        }
        for frame, values in self.table.items():
            if values.shape != (len(self.keys), 3):
                raise ValueError(f"synthetic anchor frame {frame} has shape {values.shape}")

    def raw(self, state: FrameState) -> tuple[np.ndarray, np.ndarray]:
        if int(state.frame) not in self.table:
            raise KeyError(state.frame)
        if tuple(state.attrs.keys) != self.keys:
            index = {key: i for i, key in enumerate(self.keys)}
            try:
                values = self.table[int(state.frame)][[index[str(key)] for key in state.attrs.keys]]
            except KeyError as exc:
                raise KeyError(str(exc)) from exc
        else:
            values = self.table[int(state.frame)]
        return values.copy(), np.ones(len(state.attrs.keys), dtype=bool)


def subset_train_tables(tables: TrainTables, embryos: Sequence[str]) -> TrainTables:
    selected = {str(embryo) for embryo in embryos}

    def filter_frame(frame):
        return frame.loc[frame["embryo"].astype(str).isin(selected)].reset_index(drop=True)

    return TrainTables(
        trajectories=filter_frame(tables.trajectories),
        cells=filter_frame(tables.cells),
        events=filter_frame(tables.events),
        last_frames={key: value for key, value in tables.last_frames.items() if str(key) in selected},
        dt_min=tables.dt_min,
        frame=tables.frame,
        mode=tables.mode,
        holdout_descendants=tables.holdout_descendants,
    )


def loo_causal_anchors(tables: TrainTables, t0_birth_rule: str = "zero") -> dict[str, CausalAnchor]:
    embryos = tuple(sorted(str(x) for x in tables.trajectories["embryo"].astype(str).unique()))
    return {
        embryo: CausalAnchor.fit(
            subset_train_tables(tables, [other for other in embryos if other != embryo]), t0_birth_rule,
        )
        for embryo in embryos
    }


@dataclass(frozen=True)
class DeviationSet:
    anchor_cen: tuple[np.ndarray, ...]
    delta_d: np.ndarray
    supervised: np.ndarray
    sigma_z: np.ndarray
    dropped_by_window: dict[str, int]
    delta_a: np.ndarray | None = None
    det_disp: np.ndarray | None = None


def _window_for_time(t_min: float) -> str:
    if 10.0 <= t_min <= 40.0:
        return "10-40"
    if 50.0 <= t_min <= 90.0:
        return "50-90"
    if 100.0 <= t_min <= 140.0:
        return "100-140"
    if 150.0 <= t_min <= 200.0:
        return "150-200"
    return "other"


def build_deviation_set(train: TrainingSet, sources: Mapping[str, AnchorSource]) -> DeviationSet:
    anchors: list[np.ndarray] = []
    table_masks: list[np.ndarray] = []
    for state in train.frames:
        if state.embryo not in sources:
            raise KeyError(state.embryo)
        anchor, mask = centered_anchor(sources[state.embryo], state)
        anchors.append(anchor)
        table_masks.append(mask)

    frame_lookup = {(state.embryo, int(state.frame)): (index, state) for index, state in enumerate(train.frames)}
    delta_d = np.empty_like(train.migration.delta, dtype=np.float64)
    delta_a = np.empty_like(delta_d)
    supervised = np.zeros(len(train.migration.delta), dtype=bool)
    dropped = {key: 0 for key in ("10-40", "50-90", "100-140", "150-200", "other")}
    for row, (frame_idx, cell_idx) in enumerate(
        zip(train.migration.frame_idx, train.migration.cell_idx, strict=True)
    ):
        frame_index = int(frame_idx)
        state = train.frames[frame_index]
        next_item = frame_lookup.get((state.embryo, int(state.frame) + 1))
        if next_item is None:
            raise ValueError(f"missing next frame for {state.embryo}:{state.frame}")
        next_index, next_state = next_item
        key = str(state.attrs.keys[int(cell_idx)])
        try:
            next_cell = next_state.attrs.keys.index(key)
        except ValueError as exc:
            raise ValueError(f"missing next-frame cell {state.embryo}:{state.frame}:{key}") from exc
        anchor_step = anchors[next_index][next_cell] - anchors[frame_index][int(cell_idx)]
        delta_a[row] = anchor_step
        delta_d[row] = train.migration.delta[row] - anchor_step
        supervised[row] = bool(table_masks[frame_index][int(cell_idx)] and table_masks[next_index][next_cell])
        if not supervised[row]:
            dropped[_window_for_time(float(state.t_min))] += 1

    if not np.any(supervised):
        raise ValueError("no supervised migration rows")
    sigma_z = np.std(delta_d[supervised], axis=0, ddof=0)
    return DeviationSet(tuple(anchors), delta_d, supervised, sigma_z, dropped, delta_a, np.zeros_like(delta_d))
