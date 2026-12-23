"""Du 2019 lineage tracks and guarded body-axis coordinate access."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re

import numpy as np
import pandas as pd

from embryo4d.baselines.base import TrainTables, prepare_train_tables
from embryo4d.eval.constants import STAGES_MIN, select_eval_frames
from embryo4d.events.lineage import build_embryo_cells_and_events
from embryo4d.registration.body_axes import (
    FOUR_CELLS,
    compute_body_axis_transform,
    find_t0_and_axis_frames,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
RAW_DIR = REPO_ROOT / "data/raw_archive/du2019_S-BIAD169"
ARCHIVE_SHA256 = "b01fefc56a26b981499cec75f2e03af832725b5a5c7367a2f373910800ccc55e"
DU_ALL = tuple(f"EMB{i:02}" for i in range(1, 29))
DU_OPEN = DU_ALL[:6]
DU_EXTRA = ("EMB25",)
DU_EVAL = tuple(e for e in DU_ALL[6:] if e not in DU_EXTRA)
DU_FOLDS = {"A": DU_EVAL[0::3], "B": DU_EVAL[1::3], "C": DU_EVAL[2::3]}
DT_DU = 1.25
LR_COEFFICIENT = 0.7879761130026187
VOXEL_UM = (0.22, 0.22, 1.00)
HEADER = ["time", "cell_name", "X", "Y", "Z"]
_INTEGER = re.compile(r"[+-]?[0-9]+")
_SEG = ["seg_x", "seg_y", "seg_z"]
_AXES = ["ap", "lr", "dv"]
_CHIRALITY_PAIRS = (("ABal", "ABar"), ("ABpl", "ABpr"))


class SealedDataError(RuntimeError):
    """Coordinates are unavailable for this embryo without valid authorization."""


@dataclass(frozen=True, eq=False)
class Unsealed:
    lock_sha256: str
    marker_path: Path


_ISSUED: set[Unsealed] = set()
if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_ISSUED.clear)


def issue_unsealed(lock_sha256: str, marker_path: Path) -> Unsealed:
    """Consume the single opening attempt before issuing in-process access."""
    parent = marker_path.parent
    parent.mkdir(parents=True, exist_ok=True)
    try:
        stream = open(marker_path, "x", encoding="utf-8")
    except FileExistsError as exc:
        raise FileExistsError(f"已经开封过: {marker_path}") from exc
    with stream:
        json.dump({
            "lock_sha256": lock_sha256,
            "started_utc": datetime.now(timezone.utc).isoformat(),
            "pid": os.getpid(),
        }, stream)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    directory = os.open(parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)
    issued = Unsealed(lock_sha256, marker_path)
    _ISSUED.add(issued)
    return issued


def _check_coordinate_access(embryo: str, unsealed: Unsealed | None) -> None:
    if embryo not in DU_ALL:
        raise SealedDataError(f"{embryo}: coordinates are unavailable")
    if embryo not in DU_OPEN and not any(issued is unsealed for issued in _ISSUED):
        raise SealedDataError(f"{embryo}: coordinates are unavailable")


def _track_path(embryo: str) -> Path:
    return RAW_DIR / "extracted" / f"WT-{embryo}.txt"


def read_du_names(embryo: str) -> pd.DataFrame:
    """Use only frame and cell name from each row, regardless of the suffix."""
    if embryo not in DU_ALL:
        raise ValueError(f"{embryo}: line 1")
    rows = []
    first_line_by_frame: dict[int, int] = {}
    seen: set[tuple[int, str]] = set()
    # An opaque suffix must not cause a decoding error, either.
    with _track_path(embryo).open(encoding="utf-8", errors="surrogateescape", newline="\n") as stream:
        if stream.readline().rstrip("\r\n").split("\t") != HEADER:
            raise ValueError(f"{embryo}: line 1")
        for line_number, line in enumerate(stream, start=2):
            fields = line.split("\t", 2)
            if len(fields) < 2 or not _INTEGER.fullmatch(fields[0]):
                raise ValueError(f"{embryo}: line {line_number}")
            cell = fields[1].rstrip("\r\n")
            if not cell:
                raise ValueError(f"{embryo}: line {line_number}")
            try:
                frame = int(fields[0])
            except ValueError:
                raise ValueError(f"{embryo}: line {line_number}") from None
            if frame < 1 or (frame, cell) in seen:
                raise ValueError(f"{embryo}: line {line_number}")
            seen.add((frame, cell))
            first_line_by_frame.setdefault(frame, line_number)
            rows.append((embryo, frame, cell))
    if not rows:
        raise ValueError(f"{embryo}: line 2")
    for expected, frame in enumerate(sorted(first_line_by_frame), start=1):
        if frame != expected:
            raise ValueError(f"{embryo}: line {first_line_by_frame[frame]}")
    return pd.DataFrame(rows, columns=["embryo", "frame", "cell"])


def read_du_coordinates(embryo: str, *, unsealed: Unsealed | None = None) -> pd.DataFrame:
    """Load tracks in micrometers after verifying coordinate access."""
    _check_coordinate_access(embryo, unsealed)
    track = read_du_names(embryo)
    points = []
    with _track_path(embryo).open(encoding="utf-8") as stream:
        next(stream)
        for line_number, line in enumerate(stream, start=2):
            xyz = line.rstrip("\r\n").split("\t")[2:]
            if len(xyz) != 3 or not all(_INTEGER.fullmatch(value) for value in xyz):
                raise ValueError(f"{embryo}: line {line_number}")
            points.append(tuple(map(int, xyz)))
    track[_SEG] = np.asarray(points) * VOXEL_UM
    return track[["embryo", "cell", "frame", *_SEG]]


@dataclass(frozen=True)
class DuAxes:
    embryo: str
    frame_t0: int
    axis_frames: list[int]
    rotation_3x3: np.ndarray
    traj_df: pd.DataFrame


class AxisGeometryError(ValueError):
    """One of the registered geometric failures of the body-axis fit."""

    def __init__(self, reason: str):
        self.reason = reason
        super().__init__(reason)


def _geometry_reason(error: ValueError | RuntimeError) -> str | None:
    message = str(error)
    if isinstance(error, ValueError):
        if message.startswith("No frame contains all four founder cells"):
            return "no_four_cell_frame"
        if message.startswith("frame_t0=") and "disagrees with min(ABa_end=" in message:
            return "t0_mismatch"
        if message.startswith("Zero-norm vector encountered"):
            return "zero_norm"
        if "expected 1 foreground row" in message:
            return "t0_foreground_rows"
    if isinstance(error, RuntimeError) and "body-axis rotation failed SO(3) check" in message:
        return "not_so3"
    return None


def axes_from_coordinates(embryo: str, data: pd.DataFrame) -> DuAxes:
    try:
        frame_t0, axis_frames, _ = find_t0_and_axis_frames(data)
    except (ValueError, RuntimeError) as exc:
        reason = _geometry_reason(exc)
        if reason is None:
            raise
        raise AxisGeometryError(reason) from exc
    data["t_min"] = (data.frame - frame_t0) * DT_DU
    origin = data.loc[(data.frame == frame_t0) & data.cell.isin(FOUR_CELLS), _SEG].mean()
    origin_row = dict(zip(["fg_x", "fg_y", "fg_z"], origin, strict=True))
    foreground = pd.DataFrame([dict(frame=frame_t0, fg_n_voxels=0, **origin_row)])
    try:
        transform = compute_body_axis_transform(embryo, data, foreground)
    except (ValueError, RuntimeError) as exc:
        reason = _geometry_reason(exc)
        if reason is None:
            raise
        raise AxisGeometryError(reason) from exc
    data[_AXES] = transform.transform(data[_SEG].to_numpy())
    traj = data[["embryo", "cell", "frame", "t_min", *_AXES]]
    return DuAxes(embryo, frame_t0, axis_frames, transform.rotation_3x3, traj)


@dataclass(frozen=True)
class DuEmbryo:
    embryo: str
    frame_t0: int
    axis_frames: list[int]
    rotation_3x3: np.ndarray
    traj_df: pd.DataFrame
    cells_df: pd.DataFrame
    events_df: pd.DataFrame
    builder_notes: dict[str, int]


def tables_from_axes(axes: DuAxes) -> DuEmbryo:
    traj = axes.traj_df
    built = build_embryo_cells_and_events(axes.embryo, traj, axes.frame_t0, dt_min=DT_DU)
    notes = {
        name: len(getattr(built, name))
        for name in (
            "single_daughter_divisions", "non_adjacent_divisions", "asynchronous_sister_births",
            "non_contiguous_cells", "unrecognized_names",
        )
    }
    traj = traj.sort_values(["frame", "cell"], kind="mergesort").reset_index(drop=True)
    return DuEmbryo(axes.embryo, axes.frame_t0, axes.axis_frames, axes.rotation_3x3,
                    traj, built.cells_df, built.events_df, notes)


def build_du_embryo(embryo: str, *, unsealed: Unsealed | None = None) -> DuEmbryo:
    data = read_du_coordinates(embryo, unsealed=unsealed)
    return tables_from_axes(axes_from_coordinates(embryo, data))


@dataclass(frozen=True)
class DuTables:
    traj_df: pd.DataFrame
    cells_df: pd.DataFrame
    events_df: pd.DataFrame
    embryos: dict[str, DuEmbryo]


def concat_du(embryos: Sequence[DuEmbryo]) -> DuTables:
    built = {item.embryo: item for item in embryos}
    return DuTables(
        pd.concat([e.traj_df for e in built.values()], ignore_index=True),
        pd.concat([e.cells_df for e in built.values()], ignore_index=True),
        pd.concat([e.events_df for e in built.values()], ignore_index=True),
        built,
    )


def build_du_tables(embryos: Sequence[str], *, unsealed: Unsealed | None = None) -> DuTables:
    for embryo in embryos:
        _check_coordinate_access(embryo, unsealed)
    return concat_du([build_du_embryo(embryo, unsealed=unsealed) for embryo in dict.fromkeys(embryos)])


def du_train_tables(tables: DuTables, embryos: Sequence[str]) -> TrainTables:
    return prepare_train_tables(tables.traj_df, tables.cells_df, tables.events_df, list(embryos),
                                frame="centered", mode="B2", dt_min=DT_DU)


def chirality_pairs(traj_df: pd.DataFrame) -> dict:
    result = {"passed": True}
    for prefix, (left, right) in zip(("aba", "abp"), _CHIRALITY_PAIRS, strict=True):
        left_lr = traj_df.loc[traj_df.cell == left].set_index("frame")["lr"]
        right_lr = traj_df.loc[traj_df.cell == right].set_index("frame")["lr"]
        common = set(left_lr.index) & set(right_lr.index)
        frame = int(min(common)) if common else None
        diff = None
        passed = False
        if frame is not None:
            lo, hi = float(left_lr.loc[frame]), float(right_lr.loc[frame])
            diff = hi - lo
            passed = bool(np.isfinite([lo, hi, diff]).all() and diff > 0.0)
        result[f"{prefix}_frame"] = frame
        result[f"{prefix}_diff"] = diff
        result["passed"] = result["passed"] and passed
    return result


def stage_lr_ratio(du_traj: pd.DataFrame, source_traj: pd.DataFrame) -> dict:
    def stage_medians(traj):
        frames = select_eval_frames(traj, stages=STAGES_MIN)
        points = traj.merge(frames[["embryo", "frame", "stage_min"]], on=["embryo", "frame"])
        widths = [
            (stage, lr.std(ddof=0))
            for (_, stage), lr in points.groupby(["embryo", "stage_min"])["lr"]
        ]
        return pd.DataFrame(widths, columns=["stage", "width"]).groupby("stage").width.median()

    du, source = stage_medians(du_traj), stage_medians(source_traj)
    by_stage = {s: float(du[s] / source[s]) for s in STAGES_MIN}
    m = float(np.median(list(by_stage.values())))
    return {"by_stage": by_stage, "m": m, "c": 1 / m}
