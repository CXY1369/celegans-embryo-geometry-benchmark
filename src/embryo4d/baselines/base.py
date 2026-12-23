"""Unified T4 Generator interface, TrainTables preparation (centered/fixed), and B2TestInputs."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from embryo4d.audit.flags import compute_embryo_last_frames, flag_division_events

SAMPLE_COLUMNS: tuple[str, ...] = ("sample_id", "cell_key", "t_min", "ap", "lr", "dv")


@dataclass
class TrainTables:
    """Training split tables already transformed into the target coordinate frame and mode."""

    trajectories: pd.DataFrame
    cells: pd.DataFrame
    events: pd.DataFrame  # includes `late_unconfirmed_2f` boolean column
    last_frames: dict[str, int]
    dt_min: float = 1.390
    frame: str = "centered"
    mode: str = "B2"
    holdout_descendants: frozenset[str] = frozenset()
    dt_by_embryo: dict[str, float] | None = None


@dataclass(frozen=True)
class B2TestInputs:
    """Protocol S test inputs for B2 mode (zero test coordinates after t0)."""

    embryo: str
    t0_state: dict[str, np.ndarray]  # ABa, ABp, EMS, P2 at t_min == 0.0 (in `frame`)
    eval_schedule: tuple[tuple[int | None, int, float, tuple[str, ...]], ...]  # (stage_min, frame, t_min, active_cells)
    lineage_events: tuple[tuple[float, str, str, str, str], ...]  # (t_div_min, mother, d1, d2, letter_axis) for t_div > 0
    cell_lifespans: dict[str, dict[str, Any]]  # cell -> {birth_t_min, div_t_min, end_t_min, founder, generation, birth_axis, mother}


TestInputs = B2TestInputs


class BaseGenerator(ABC):
    """Unified T4 generator interface used by all M1 baselines and M2 models."""

    name: str = "base"

    @abstractmethod
    def fit(
        self,
        train_tables: TrainTables,
        registration: dict[str, Any],
        mode: str,
        frame: str,
    ) -> None:
        """Fit the generator strictly on `train_tables` under `mode` ('B1'/'B2') and `frame` ('centered'/'fixed')."""

    @abstractmethod
    def sample(
        self,
        test_inputs: TestInputs,
        M: int,
        seeds: list[int],
    ) -> pd.DataFrame:
        """Generate `M` trajectories returning DataFrame with columns `sample_id, cell_key, t_min, ap, lr, dv`."""

    @abstractmethod
    def start_b1(
        self,
        t0_state: dict[str, np.ndarray],
        t0_generations: dict[str, int],
        M: int,
        seeds: list[int],
    ) -> Any:
        """Start a causal B1 handler; the evaluator pushes one event at a time via `on_event`."""


def center_trajectories_and_events(
    traj_df: pd.DataFrame,
    events_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Subtract each `(embryo, frame)` all-nuclei centroid from both `trajectories` and `events`.

    Used for same-frame (`centered`) baseline fitting per M1 spec v1.0 §2.1 & T5 #1.
    """
    tdf = traj_df.copy()
    cents = tdf.groupby(["embryo", "frame"], sort=False)[["ap", "lr", "dv"]].transform("mean")
    tdf["ap"] = tdf["ap"] - cents["ap"]
    tdf["lr"] = tdf["lr"] - cents["lr"]
    tdf["dv"] = tdf["dv"] - cents["dv"]

    # Map (embryo, frame) -> centroid to shift event endpoints consistently
    f_cent = traj_df.groupby(["embryo", "frame"], sort=False)[["ap", "lr", "dv"]].mean()
    cent_map = {
        (str(e), int(f)): (float(r.ap), float(r.lr), float(r.dv))
        for (e, f), r in f_cent.iterrows()
    }

    edf = events_df.copy()
    if not edf.empty:
        embs = edf["embryo"].astype(str).tolist()
        m_frs = edf["mother_end_frame"].astype(int).tolist()
        b_frs = edf["birth_frame"].astype(int).tolist()
        m_c = np.array([cent_map[(e, f)] for e, f in zip(embs, m_frs)], dtype=np.float64)
        b_c = np.array([cent_map[(e, f)] for e, f in zip(embs, b_frs)], dtype=np.float64)

        edf["mother_end_ap"] = edf["mother_end_ap"].to_numpy(dtype=np.float64) - m_c[:, 0]
        edf["mother_end_lr"] = edf["mother_end_lr"].to_numpy(dtype=np.float64) - m_c[:, 1]
        edf["mother_end_dv"] = edf["mother_end_dv"].to_numpy(dtype=np.float64) - m_c[:, 2]
        edf["d1_birth_ap"] = edf["d1_birth_ap"].to_numpy(dtype=np.float64) - b_c[:, 0]
        edf["d1_birth_lr"] = edf["d1_birth_lr"].to_numpy(dtype=np.float64) - b_c[:, 1]
        edf["d1_birth_dv"] = edf["d1_birth_dv"].to_numpy(dtype=np.float64) - b_c[:, 2]
        edf["d2_birth_ap"] = edf["d2_birth_ap"].to_numpy(dtype=np.float64) - b_c[:, 0]
        edf["d2_birth_lr"] = edf["d2_birth_lr"].to_numpy(dtype=np.float64) - b_c[:, 1]
        edf["d2_birth_dv"] = edf["d2_birth_dv"].to_numpy(dtype=np.float64) - b_c[:, 2]

    return tdf, edf


def prepare_train_tables(
    traj_df: pd.DataFrame,
    cells_df: pd.DataFrame,
    events_df: pd.DataFrame,
    train_embryos: list[str],
    frame: str = "centered",
    mode: str = "B2",
    drop_descendants: set[str] | frozenset[str] | None = None,
    dt_min: float = 1.390,
    dt_by_embryo: dict[str, float] | None = None,
) -> TrainTables:
    """Slice training embryos, apply same-frame centering if `frame=='centered'`, flag late divisions,
    and optionally remove P2 holdout descendants (while keeping holdout roots in training)."""
    t_sub = traj_df[traj_df["embryo"].isin(train_embryos)].copy()
    c_sub = cells_df[cells_df["embryo"].isin(train_embryos)].copy()
    e_sub = events_df[events_df["embryo"].isin(train_embryos)].copy()

    last_frames = compute_embryo_last_frames(t_sub)

    if frame == "centered":
        # Center BEFORE dropping holdout descendants so per-frame embryo centroid uses all nuclei!
        t_sub, e_sub = center_trajectories_and_events(t_sub, e_sub)
    elif frame != "fixed":
        raise ValueError(f"Invalid coordinate frame: {frame!r}")

    e_sub = flag_division_events(e_sub, last_frames=last_frames, last_n_frames=2)

    desc_set = frozenset(drop_descendants) if drop_descendants else frozenset()
    if desc_set:
        t_sub = t_sub[~t_sub["cell"].isin(desc_set)].reset_index(drop=True)
        c_sub = c_sub[~c_sub["cell"].isin(desc_set)].reset_index(drop=True)
        # Also remove any division whose daughters are holdout descendants (including root -> root's daughters!)
        e_sub = e_sub[
            ~(e_sub["daughter_1"].isin(desc_set) | e_sub["daughter_2"].isin(desc_set))
        ].reset_index(drop=True)
    else:
        t_sub = t_sub.reset_index(drop=True)
        c_sub = c_sub.reset_index(drop=True)
        e_sub = e_sub.reset_index(drop=True)

    return TrainTables(
        trajectories=t_sub,
        cells=c_sub,
        events=e_sub,
        last_frames=last_frames,
        dt_min=float(dt_min),
        frame=frame,
        mode=mode,
        holdout_descendants=desc_set,
        dt_by_embryo=dt_by_embryo,
    )


def build_b2_test_inputs(
    embryo: str,
    embryo_traj_df: pd.DataFrame,
    embryo_cells_df: pd.DataFrame,
    embryo_events_df: pd.DataFrame,
    eval_frames: list[tuple[int | None, int, float]],  # (stage_min_or_None, frame, t_min)
    frame: str = "centered",
) -> B2TestInputs:
    """Build `B2TestInputs` for one test embryo containing ZERO post-t0 coordinate information."""
    t0_rows = embryo_traj_df[embryo_traj_df["t_min"] == 0.0]
    t0_pts = t0_rows[["ap", "lr", "dv"]].to_numpy(dtype=np.float64)
    if frame == "centered":
        t0_pts = t0_pts - t0_pts.mean(axis=0, keepdims=True)
    elif frame != "fixed":
        raise ValueError(f"Invalid coordinate frame: {frame!r}")
    t0_state = {
        str(c): t0_pts[i].copy()
        for i, c in enumerate(t0_rows["cell"].astype(str).tolist())
    }

    frame_t_map = embryo_traj_df.groupby("frame")["t_min"].first().to_dict()
    eval_schedule: list[tuple[int | None, int, float, tuple[str, ...]]] = []
    for stage_min, fr, t_eval in sorted(eval_frames, key=lambda x: (x[2], x[1])):
        active = tuple(
            sorted(embryo_traj_df.loc[embryo_traj_df["frame"] == int(fr), "cell"].astype(str).tolist())
        )
        eval_schedule.append((int(stage_min) if stage_min is not None else None, int(fr), float(t_eval), active))

    ev_post = embryo_events_df[embryo_events_df["t_div_min"] > 0.0].sort_values(
        ["t_div_min", "mother"], kind="mergesort"
    )
    lineage_events = tuple(
        (
            float(r.t_div_min),
            str(r.mother),
            str(r.daughter_1),
            str(r.daughter_2),
            str(r.letter_axis),
        )
        for r in ev_post.itertuples(index=False)
    )

    cell_lifespans: dict[str, dict[str, Any]] = {}
    for r in embryo_cells_df.itertuples(index=False):
        c = str(r.cell)
        cell_lifespans[c] = {
            "mother": str(r.mother) if pd.notna(r.mother) else "",
            "founder": str(r.founder) if pd.notna(r.founder) else "",
            "generation": int(r.generation),
            "birth_axis": str(r.birth_axis),
            "birth_t_min": float(r.birth_t_min) if pd.notna(r.birth_t_min) else float("nan"),
            "div_t_min": float(r.div_t_min) if pd.notna(r.div_t_min) else float("nan"),
            "end_t_min": float(frame_t_map[int(r.end_frame)]),
            "end_reason": str(r.end_reason),
        }

    return B2TestInputs(
        embryo=str(embryo),
        t0_state=t0_state,
        eval_schedule=tuple(eval_schedule),
        lineage_events=lineage_events,
        cell_lifespans=cell_lifespans,
    )
