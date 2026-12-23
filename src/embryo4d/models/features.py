"""M2 level-1 frame features, training samples, and lineage attributes."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
import torch

from embryo4d.baselines.base import B2TestInputs, TrainTables
from embryo4d.eval.anonymize import KNOWN_B1_NAMES, is_valid_b1_key


DT_MIN = 1.39
KNN_K = 6
POS_SCALE_UM = 10.0
TIME_SCALE_MIN = 100.0
AGE_SCALE_MIN = 10.0
GEN_SCALE = 10.0
DEPTH_SCALE = 10.0
B1_ANCESTORS = tuple(sorted(KNOWN_B1_NAMES))
B2_ROOTS = ("AB", "P1", "EMS", "P2", "MS", "E", "C", "P3", "D", "P4")
B2_SPECIAL = ("Z2", "Z3")
B2_LETTERS = ("a", "p", "l", "r", "d", "v")
MAX_LETTER_DEPTH = 10
_B2_LETTER_NAME = re.compile(r"^(AB|MS|E|C|D)([aplrdv]*)$")


@dataclass(frozen=True)
class GroupSpec:
    name: str
    mode: str
    identity: str | None
    graph: bool
    symmetric: bool
    generator_idx: int


GROUPS = {
    "A": GroupSpec("A", "B1", None, False, True, 7),
    "B1": GroupSpec("B1", "B1", "B1", False, True, 8),
    "B2": GroupSpec("B2", "B2", "B2", False, False, 9),
    "C1": GroupSpec("C1", "B1", "B1", True, True, 10),
    "C2": GroupSpec("C2", "B2", "B2", True, False, 11),
}


def _scalar_columns(group: GroupSpec) -> tuple[str, ...]:
    if group.name == "A":
        return ("t", "gen", "age", "is_t0")
    if group.name == "B1":
        return ("t", "gen", "age", "is_t0", "depth")
    if group.name == "B2":
        return ("t", "gen", "age", "is_t0")
    if group.name == "C1":
        return ("t", "gen", "age", "is_t0", "depth", "rho")
    if group.name == "C2":
        return ("t", "gen", "age", "is_t0", "rho")
    raise KeyError(group.name)


def b1_identity(key: str) -> tuple[int, int]:
    key = str(key)
    if not is_valid_b1_key(key):
        raise ValueError(f"invalid B1 key: {key!r}")
    ancestor = key.split(".", 1)[0]
    return B1_ANCESTORS.index(ancestor), key.count(".")


def b2_identity(name: str) -> tuple[int, np.ndarray, int]:
    name = str(name)
    if name in B2_ROOTS:
        root = name
        letters = ""
        special = -1
    elif name in B2_SPECIAL:
        root = "P4"
        letters = ""
        special = B2_SPECIAL.index(name)
    else:
        match = _B2_LETTER_NAME.fullmatch(name)
        if match is None:
            raise ValueError(f"invalid B2 key: {name!r}")
        root, letters = match.groups()
        special = -1
    if len(letters) > MAX_LETTER_DEPTH:
        raise ValueError(f"B2 key is deeper than {MAX_LETTER_DEPTH}: {name!r}")
    encoded = np.full(MAX_LETTER_DEPTH, -1, dtype=np.int64)
    letter_map = {letter: i for i, letter in enumerate(B2_LETTERS)}
    for i, letter in enumerate(letters):
        encoded[i] = letter_map[letter]
    return B2_ROOTS.index(root), encoded, special


@dataclass(frozen=True)
class CellAttrs:
    keys: tuple[str, ...]
    generation: np.ndarray
    birth_t_min: np.ndarray
    is_t0: np.ndarray


@dataclass(frozen=True)
class FrameState:
    embryo: str
    frame: int
    t_min: float
    attrs: CellAttrs
    pos: np.ndarray


@dataclass(frozen=True)
class MigrationSamples:
    frame_idx: np.ndarray
    cell_idx: np.ndarray
    delta: np.ndarray


@dataclass(frozen=True)
class DivisionSamples:
    frame_idx: np.ndarray
    mother_idx: np.ndarray
    d_first: np.ndarray
    d_second: np.ndarray


@dataclass(frozen=True)
class TrainingSet:
    mode: str
    frame_name: str
    embryos: tuple[str, ...]
    frames: tuple[FrameState, ...]
    migration: MigrationSamples
    division: DivisionSamples
    envelope_axes: np.ndarray
    sigma_z: np.ndarray


def _position_order(pos: np.ndarray) -> np.ndarray:
    return np.lexsort((pos[:, 2], pos[:, 1], pos[:, 0]))


def _validate_no_duplicate_positions(pos: np.ndarray) -> None:
    if len(pos) > 1 and np.any(np.all(pos[1:] == pos[:-1], axis=1)):
        raise ValueError("duplicate positions within frame")


def build_frames_and_samples(
    tables: TrainTables,
) -> tuple[tuple[FrameState, ...], MigrationSamples, DivisionSamples]:
    traj_cols = ("embryo", "cell", "frame", "t_min", "ap", "lr", "dv")
    cell_cols = ("embryo", "cell", "generation", "birth_t_min")
    event_cols = (
        "embryo", "mother", "daughter_1", "daughter_2", "mother_end_frame", "birth_frame",
        "t_div_min", "late_unconfirmed_2f", "mother_end_ap", "mother_end_lr", "mother_end_dv",
        "d1_birth_ap", "d1_birth_lr", "d1_birth_dv", "d2_birth_ap", "d2_birth_lr", "d2_birth_dv",
    )
    traj = tables.trajectories.loc[:, traj_cols].copy()
    cells = tables.cells.loc[:, cell_cols].copy()
    events = tables.events.loc[:, event_cols].copy()

    cell_info: dict[tuple[str, str], tuple[int, float]] = {}
    for row in cells.itertuples(index=False):
        key = str(row.cell)
        if tables.mode == "B1":
            b1_identity(key)
        elif tables.mode == "B2":
            b2_identity(key)
        else:
            raise ValueError(f"invalid training mode: {tables.mode!r}")
        cell_info[(str(row.embryo), key)] = (
            int(row.generation),
            float(row.birth_t_min) if np.isfinite(row.birth_t_min) else float("nan"),
        )

    traj = traj[traj["t_min"] >= 0.0].copy()
    t0_frames: dict[str, int] = {}
    t0_cells: set[tuple[str, str]] = set()
    for embryo, group in traj.groupby("embryo", sort=True):
        values = sorted(group.loc[np.isclose(group["t_min"], 0.0, rtol=0.0, atol=1e-12), "frame"].unique())
        if len(values) != 1:
            raise ValueError(f"{embryo}: expected one t0 frame, found {values}")
        t0_frames[str(embryo)] = int(values[0])
        t0_cells.update((str(embryo), str(c)) for c in group.loc[group["frame"] == values[0], "cell"])

    frames_unsorted: list[FrameState] = []
    frame_lookup: dict[tuple[str, int], FrameState] = {}
    frame_keys: dict[tuple[str, int], dict[str, int]] = {}
    for (embryo, frame), group in traj.groupby(["embryo", "frame"], sort=False):
        t_values = group["t_min"].to_numpy(dtype=np.float64)
        if not np.all(t_values == t_values[0]):
            raise ValueError(f"{embryo} frame {frame}: inconsistent t_min")
        raw_pos = group[["ap", "lr", "dv"]].to_numpy(dtype=np.float64)
        order = _position_order(raw_pos)
        pos = raw_pos[order]
        _validate_no_duplicate_positions(pos)
        keys = tuple(str(x) for x in group.iloc[order]["cell"].tolist())
        generations = np.empty(len(keys), dtype=np.int64)
        births = np.full(len(keys), np.nan, dtype=np.float64)
        is_t0 = np.array([(str(embryo), key) in t0_cells for key in keys], dtype=bool)
        for i, key in enumerate(keys):
            info_key = (str(embryo), key)
            if info_key not in cell_info:
                raise KeyError(f"missing cell attributes for {info_key}")
            generations[i] = cell_info[info_key][0]
            if not is_t0[i]:
                births[i] = cell_info[info_key][1]
                if not np.isfinite(births[i]):
                    raise ValueError(f"non-t0 cell has non-finite birth_t_min: {info_key}")
        attrs = CellAttrs(keys, generations, births, is_t0)
        state = FrameState(str(embryo), int(frame), float(t_values[0]), attrs, pos)
        frames_unsorted.append(state)

    frames = tuple(sorted(frames_unsorted, key=lambda s: (s.embryo, s.frame)))
    for frame_idx, state in enumerate(frames):
        frame_lookup[(state.embryo, state.frame)] = state
        frame_keys[(state.embryo, state.frame)] = {key: i for i, key in enumerate(state.attrs.keys)}

    migration_frame: list[int] = []
    migration_cell: list[int] = []
    migration_delta: list[np.ndarray] = []
    for embryo in sorted({state.embryo for state in frames}):
        emb_frames = [state for state in frames if state.embryo == embryo]
        for left, right in zip(emb_frames, emb_frames[1:]):
            if right.frame != left.frame + 1:
                continue
            left_idx = frame_keys[(left.embryo, left.frame)]
            right_idx = frame_keys[(right.embryo, right.frame)]
            frame_idx = frames.index(left)
            for key in left.attrs.keys:
                if key in right_idx:
                    migration_frame.append(frame_idx)
                    migration_cell.append(left_idx[key])
                    migration_delta.append(right.pos[right_idx[key]] - left.pos[left_idx[key]])
    migration = MigrationSamples(
        np.asarray(migration_frame, dtype=np.int64),
        np.asarray(migration_cell, dtype=np.int64),
        np.asarray(migration_delta, dtype=np.float64).reshape((-1, 3)),
    )

    div_rows: list[tuple[int, int, np.ndarray, np.ndarray]] = []
    for row in events.itertuples(index=False):
        if float(row.t_div_min) <= 0.0 or bool(row.late_unconfirmed_2f):
            continue
        if int(row.birth_frame) != int(row.mother_end_frame) + 1:
            raise ValueError(
                f"{row.embryo}: birth_frame != mother_end_frame + 1 for {row.mother}"
            )
        lookup_key = (str(row.embryo), int(row.mother_end_frame))
        if lookup_key not in frame_lookup:
            raise KeyError(f"missing mother frame: {lookup_key}")
        state = frame_lookup[lookup_key]
        key = str(row.mother)
        if key not in frame_keys[lookup_key]:
            raise KeyError(f"missing mother {key!r} in {lookup_key}")
        mother_idx = frame_keys[lookup_key][key]
        mother_pos = np.array([row.mother_end_ap, row.mother_end_lr, row.mother_end_dv], dtype=np.float64)
        if not np.all(np.abs(mother_pos - state.pos[mother_idx]) <= 1e-9):
            raise ValueError(f"mother position mismatch for {row.embryo}:{key}")
        first = np.array([row.d1_birth_ap, row.d1_birth_lr, row.d1_birth_dv], dtype=np.float64)
        second = np.array([row.d2_birth_ap, row.d2_birth_lr, row.d2_birth_dv], dtype=np.float64)
        div_rows.append((frames.index(state), mother_idx, first, second))
    div_rows.sort(key=lambda x: (x[0], x[1]))
    division = DivisionSamples(
        np.asarray([x[0] for x in div_rows], dtype=np.int64),
        np.asarray([x[1] for x in div_rows], dtype=np.int64),
        np.asarray([x[2] for x in div_rows], dtype=np.float64).reshape((-1, 3)),
        np.asarray([x[3] for x in div_rows], dtype=np.float64).reshape((-1, 3)),
    )
    return frames, migration, division


def envelope_body_axes(envelope: Mapping[str, object]) -> np.ndarray:
    obj = envelope["t0"] if "t0" in envelope else envelope
    axes = np.asarray(obj["axes_body"], dtype=np.float64)
    semi = np.asarray(obj["semi_axes_um"], dtype=np.float64)
    rows = np.argmax(np.abs(axes), axis=0)
    if sorted(rows.tolist()) != [0, 1, 2]:
        raise ValueError("envelope axes columns do not map to distinct body rows")
    out = np.empty(3, dtype=np.float64)
    out[rows] = semi
    return out


def build_training_set(
    tables: TrainTables,
    train_envelopes: Mapping[str, Mapping[str, object]],
) -> TrainingSet:
    frames, migration, division = build_frames_and_samples(tables)
    embryos = tuple(sorted(str(x) for x in tables.trajectories["embryo"].astype(str).unique()))
    if set(train_envelopes) != set(embryos):
        raise ValueError(f"envelope embryos do not match tables: {sorted(train_envelopes)} != {sorted(embryos)}")
    axes = np.stack([envelope_body_axes(train_envelopes[e]) for e in embryos], axis=0).mean(axis=0)
    sigma_z = np.std(migration.delta, axis=0, ddof=0) if len(migration.delta) else np.zeros(3, dtype=np.float64)
    return TrainingSet(
        mode=tables.mode,
        frame_name=tables.frame,
        embryos=embryos,
        frames=frames,
        migration=migration,
        division=division,
        envelope_axes=axes,
        sigma_z=sigma_z,
    )


@dataclass(frozen=True)
class FrameFeatures:
    x_rel: np.ndarray
    scalars: np.ndarray
    b1_ancestor: np.ndarray | None
    b2_root: np.ndarray | None
    b2_letters: np.ndarray | None
    b2_special: np.ndarray | None
    nbr: np.ndarray | None


def knn_neighbors(pos: np.ndarray, k: int = KNN_K) -> np.ndarray:
    pos = np.asarray(pos, dtype=np.float64)
    if pos.ndim != 2 or pos.shape[1] != 3:
        raise ValueError(f"positions must have shape (N, 3), got {pos.shape}")
    n = len(pos)
    out = np.full((n, k), -1, dtype=np.int64)
    k_eff = min(k, n - 1)
    if k_eff <= 0:
        return out
    diff = pos[None, :, :] - pos[:, None, :]
    d2 = diff[..., 0] ** 2 + diff[..., 1] ** 2 + diff[..., 2] ** 2
    idx = np.arange(n)
    d2 = d2.copy()
    d2[idx, idx] = np.inf
    idx_key = np.broadcast_to(idx, (n, n))
    ap_key = np.broadcast_to(pos[:, 0], (n, n))
    lr_key = np.broadcast_to(pos[:, 1], (n, n))
    dv_key = np.broadcast_to(pos[:, 2], (n, n))
    order = np.lexsort((idx_key, dv_key, lr_key, ap_key, d2), axis=1)
    out[:, :k_eff] = order[:, :k_eff]
    return out


def encode_frame(
    state: FrameState,
    group: str,
    envelope_axes: Sequence[float] | np.ndarray,
    pos: np.ndarray | None = None,
) -> FrameFeatures:
    if group not in GROUPS:
        raise KeyError(group)
    spec = GROUPS[group]
    p = state.pos if pos is None else np.asarray(pos, dtype=np.float64)
    if p.shape != state.pos.shape:
        raise ValueError(f"position shape mismatch: {p.shape} != {state.pos.shape}")
    x_rel = p - p.mean(axis=0, keepdims=True)
    t = float(state.t_min) / TIME_SCALE_MIN
    age = np.where(state.attrs.is_t0, float(state.t_min) / AGE_SCALE_MIN, (float(state.t_min) - state.attrs.birth_t_min) / AGE_SCALE_MIN)
    scalars = [
        np.full(len(p), t, dtype=np.float64),
        state.attrs.generation.astype(np.float64) / GEN_SCALE,
        age.astype(np.float64),
        state.attrs.is_t0.astype(np.float64),
    ]
    b1_ancestor = None
    b2_root = None
    b2_letters = None
    b2_special = None
    if spec.identity == "B1":
        b1_ancestor = np.asarray([b1_identity(key)[0] for key in state.attrs.keys], dtype=np.int64)
        depth = np.asarray([b1_identity(key)[1] for key in state.attrs.keys], dtype=np.float64)
        if group in {"B1", "C1"}:
            scalars.append(depth / DEPTH_SCALE)
    elif spec.identity == "B2":
        encoded = [b2_identity(key) for key in state.attrs.keys]
        b2_root = np.asarray([x[0] for x in encoded], dtype=np.int64)
        b2_letters = np.stack([x[1] for x in encoded], axis=0)
        b2_special = np.asarray([x[2] for x in encoded], dtype=np.int64)
    if spec.graph:
        axes = np.asarray(envelope_axes, dtype=np.float64)
        if axes.shape != (3,) or np.any(axes <= 0.0):
            raise ValueError("envelope_axes must be three positive semi-axes")
        rho = np.sqrt(np.sum((x_rel / axes[None, :]) ** 2, axis=1))
        scalars.append(rho)
    scalar_array = np.column_stack(scalars).astype(np.float64, copy=False)
    nbr = knn_neighbors(p) if spec.graph else None
    return FrameFeatures(x_rel, scalar_array, b1_ancestor, b2_root, b2_letters, b2_special, nbr)


def torch_frame_features(
    attrs: CellAttrs,
    t_min: float,
    pos_t: torch.Tensor,
    group: str,
    envelope_axes: Sequence[float] | np.ndarray,
):
    """Build frame features from a torch position tensor without detaching positions."""
    from embryo4d.models.networks import TorchFeatures

    if group not in GROUPS:
        raise KeyError(group)
    if pos_t.ndim != 2 or pos_t.shape[1] != 3 or pos_t.dtype != torch.float32:
        raise ValueError("pos_t must be a float32 tensor with shape (N, 3)")
    if pos_t.shape[0] != len(attrs.keys):
        raise ValueError("pos_t row count must match attrs")
    spec = GROUPS[group]
    pos_work = pos_t.to(torch.float64)
    x_rel_work = pos_work - pos_work.mean(dim=0)
    x_rel = x_rel_work.to(torch.float32)
    t = pos_t.new_full((len(attrs.keys),), float(t_min) / TIME_SCALE_MIN)
    generation = torch.as_tensor(attrs.generation, dtype=torch.float32, device=pos_t.device) / GEN_SCALE
    birth = torch.as_tensor(attrs.birth_t_min, dtype=torch.float32, device=pos_t.device)
    is_t0 = torch.as_tensor(attrs.is_t0, dtype=torch.bool, device=pos_t.device)
    age = torch.where(
        is_t0,
        pos_t.new_full((len(attrs.keys),), float(t_min) / AGE_SCALE_MIN),
        (pos_t.new_tensor(float(t_min)) - birth) / AGE_SCALE_MIN,
    )
    scalars_list = [t, generation, age, is_t0.to(torch.float32)]

    b1_ancestor = None
    b2_root = None
    b2_letters = None
    b2_special = None
    if spec.identity == "B1":
        b1_values = [b1_identity(key) for key in attrs.keys]
        b1_ancestor = torch.as_tensor([x[0] for x in b1_values], dtype=torch.int64, device=pos_t.device)
        if group in {"B1", "C1"}:
            scalars_list.append(torch.as_tensor([x[1] for x in b1_values], dtype=torch.float32, device=pos_t.device) / DEPTH_SCALE)
    elif spec.identity == "B2":
        encoded = [b2_identity(key) for key in attrs.keys]
        b2_root = torch.as_tensor([x[0] for x in encoded], dtype=torch.int64, device=pos_t.device)
        b2_letters = torch.as_tensor(np.stack([x[1] for x in encoded], axis=0), dtype=torch.int64, device=pos_t.device)
        b2_special = torch.as_tensor([x[2] for x in encoded], dtype=torch.int64, device=pos_t.device)
    if spec.graph:
        axes = np.asarray(envelope_axes, dtype=np.float32)
        if axes.shape != (3,) or np.any(axes <= 0.0):
            raise ValueError("envelope_axes must be three positive semi-axes")
        axes_t = torch.as_tensor(axes, dtype=pos_t.dtype, device=pos_t.device)
        axes_work = axes_t.to(torch.float64)
        rho = torch.sqrt(torch.sum((x_rel_work / axes_work[None, :]) ** 2, dim=1)).to(torch.float32)
        scalars_list.append(rho)
    scalars = torch.stack(scalars_list, dim=1)
    nbr = None
    if spec.graph:
        nbr = torch.as_tensor(knn_neighbors(pos_t.detach().cpu().numpy()), dtype=torch.int64, device=pos_t.device)
    return TorchFeatures(
        x_rel=x_rel,
        scalars=scalars,
        b1_ancestor=b1_ancestor,
        b2_root=b2_root,
        b2_letters=b2_letters,
        b2_special=b2_special,
        nbr=nbr,
    )


@dataclass(frozen=True)
class DivisionRecord:
    t_min: float
    mother_key: str
    daughter_keys: tuple[str, str]


def _sort_attrs(keys: Sequence[str], pos: np.ndarray, generation: Sequence[int], birth: Sequence[float], is_t0: Sequence[bool]) -> tuple[CellAttrs, np.ndarray]:
    p = np.asarray(pos, dtype=np.float64)
    order = _position_order(p)
    return CellAttrs(
        tuple(str(keys[i]) for i in order),
        np.asarray(generation, dtype=np.int64)[order],
        np.asarray(birth, dtype=np.float64)[order],
        np.asarray(is_t0, dtype=bool)[order],
    ), p[order]


def t0_attrs_b1(t0_state: Mapping[str, np.ndarray], t0_generations: Mapping[str, int]) -> tuple[CellAttrs, np.ndarray]:
    keys = tuple(str(k) for k in t0_state)
    return _sort_attrs(
        keys,
        np.stack([np.asarray(t0_state[k], dtype=np.float64) for k in keys]),
        [t0_generations[k] for k in keys],
        [np.nan] * len(keys),
        [True] * len(keys),
    )


def t0_attrs_b2(test_inputs: B2TestInputs) -> tuple[CellAttrs, np.ndarray]:
    keys = tuple(str(k) for k in test_inputs.t0_state)
    return _sort_attrs(
        keys,
        np.stack([np.asarray(test_inputs.t0_state[k], dtype=np.float64) for k in keys]),
        [int(test_inputs.cell_lifespans[k]["generation"]) for k in keys],
        [np.nan] * len(keys),
        [True] * len(keys),
    )


def apply_lineage_step(
    attrs: CellAttrs,
    divisions: Sequence[DivisionRecord],
    disappear_keys: Sequence[str],
) -> tuple[CellAttrs, np.ndarray]:
    mothers = [str(d.mother_key) for d in divisions]
    disappear = [str(k) for k in disappear_keys]
    if len(set(mothers)) != len(mothers):
        raise ValueError("duplicate division mothers")
    if len(set(disappear)) != len(disappear):
        raise ValueError("duplicate disappear keys")
    if set(mothers) & set(disappear):
        raise ValueError("division mothers and disappear keys overlap")
    key_to_idx = {key: i for i, key in enumerate(attrs.keys)}
    for key in mothers + disappear:
        if key not in key_to_idx:
            raise KeyError(key)
    existing = set(attrs.keys)
    daughters = [str(k) for d in divisions for k in d.daughter_keys]
    if len(set(daughters)) != len(daughters) or existing.intersection(daughters):
        raise ValueError("daughter key already exists")
    removed = set(mothers) | set(disappear)
    kept_idx = np.asarray([i for i, key in enumerate(attrs.keys) if key not in removed], dtype=np.int64)
    new_keys = [attrs.keys[i] for i in kept_idx]
    new_generation = [int(attrs.generation[i]) for i in kept_idx]
    new_birth = [float(attrs.birth_t_min[i]) for i in kept_idx]
    new_is_t0 = [bool(attrs.is_t0[i]) for i in kept_idx]
    for record in divisions:
        mother_idx = key_to_idx[record.mother_key]
        for daughter in record.daughter_keys:
            new_keys.append(str(daughter))
            new_generation.append(int(attrs.generation[mother_idx]) + 1)
            new_birth.append(float(record.t_min))
            new_is_t0.append(False)
    return CellAttrs(tuple(new_keys), np.asarray(new_generation, dtype=np.int64), np.asarray(new_birth, dtype=np.float64), np.asarray(new_is_t0, dtype=bool)), kept_idx


class B2EventCursor:
    def __init__(self, test_inputs: B2TestInputs) -> None:
        self._divisions = [DivisionRecord(float(row[0]), str(row[1]), (str(row[2]), str(row[3]))) for row in test_inputs.lineage_events]
        disappear: list[tuple[float, str]] = []
        for key, lifespan in test_inputs.cell_lifespans.items():
            if lifespan.get("end_reason") == "no_daughters":
                time = float(lifespan["end_t_min"]) + 0.5 * DT_MIN
                if time > 0.0:
                    disappear.append((time, str(key)))
        self._disappear = [key for _, key in sorted(disappear, key=lambda x: (x[0], x[1]))]
        self._disappear_times = [time for time, _ in sorted(disappear, key=lambda x: (x[0], x[1]))]
        self._division_idx = 0
        self._disappear_idx = 0

    def pop_until(self, t_hi: float) -> tuple[list[DivisionRecord], list[str]]:
        limit = float(t_hi) + 1e-9
        divisions: list[DivisionRecord] = []
        while self._division_idx < len(self._divisions) and self._divisions[self._division_idx].t_min <= limit:
            divisions.append(self._divisions[self._division_idx])
            self._division_idx += 1
        disappear: list[str] = []
        while self._disappear_idx < len(self._disappear_times) and self._disappear_times[self._disappear_idx] <= limit:
            disappear.append(self._disappear[self._disappear_idx])
            self._disappear_idx += 1
        return divisions, disappear
