"""Short-range pair repulsion and its training-fold lag-IV strength estimate."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import hashlib
import time
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from embryo4d.models.anchor import AnchorSource, DeviationSet, centered_anchor
from embryo4d.models.features import KNN_K, TrainingSet, knn_neighbors
from embryo4d.models.migration import _moving_cells_by_frame


REPULSION_FORM = "pair_quadratic_v1"
ALPHA_ESTIMATOR = "lagIV_multiforce_nonsister"
CLIP_FRAC = 0.5
COINCIDENT_UM = 1e-6
R0_BIN_MIN = 20.0
FIT_T_MAX_MIN = 200.16
ALPHA_N_BOOT = 2000
ALPHA_BOOT_SEED = 20261231
BOOTSTRAP_TIMEOUT_S = 1800.
MIN_PAIRS = 500


@dataclass(frozen=True)
class RepulsionParams:
    alpha: float
    r0_mid_t: np.ndarray
    r0_um: np.ndarray
    clip_frac: float = CLIP_FRAC
    knn: int = KNN_K


@dataclass(frozen=True)
class FitFrame:
    embryo: str
    frame: int
    t_min: float
    keys: tuple[str, ...]
    pos: np.ndarray
    anchor: np.ndarray
    anchor_ok: np.ndarray


@dataclass(frozen=True)
class FitInputs:
    frames: tuple[FitFrame, ...]
    sisters: frozenset[tuple[str, frozenset[str]]]
    train_embryos: tuple[str, ...]
    input_sha256: str


@dataclass(frozen=True)
class RepulsionFit:
    r0_mid_t: tuple[float, ...]
    r0_um: tuple[float, ...]
    alpha: float
    alpha_ci: tuple[float, float]
    iv_denominator: float
    n_pairs: int
    dropped: dict[str, int]
    n_coincident: int
    sensitivities: dict[str, dict[str, float]]
    boot_alphas: tuple[float, ...]
    n_boot: int
    boot_seed: int
    train_embryos: tuple[str, ...]
    input_sha256: str
    stop_reasons: tuple[str, ...]
    boot_seconds: float = field(default=0., compare=False)

    def params(self) -> RepulsionParams:
        return RepulsionParams(self.alpha, np.asarray(self.r0_mid_t), np.asarray(self.r0_um))

    def metadata(self) -> dict:
        return {
            "form": REPULSION_FORM, "knn": KNN_K, "clip": CLIP_FRAC,
            "r0_table": {"mid_t_min": list(self.r0_mid_t), "r0_um": list(self.r0_um)},
            "alpha": self.alpha, "alpha_ci": list(self.alpha_ci), "alpha_estimator": ALPHA_ESTIMATOR,
            "iv_denominator": self.iv_denominator, "n_pairs": self.n_pairs,
            "n_boot": self.n_boot, "boot_seed": self.boot_seed,
            "input_sha256": self.input_sha256, "sensitivities": self.sensitivities,
        }

    def to_json(self) -> dict:
        return {
            **self.metadata(),
            "dropped": self.dropped, "n_coincident": self.n_coincident,
            "boot_alphas": list(self.boot_alphas), "train_embryos": list(self.train_embryos),
            "stop_reasons": list(self.stop_reasons), "boot_seconds": self.boot_seconds,
        }

    @classmethod
    def from_json(cls, payload: dict) -> RepulsionFit:
        if payload.get("form") != REPULSION_FORM:
            raise ValueError("repulsion fit form does not match")
        return cls(
            r0_mid_t=tuple(payload["r0_table"]["mid_t_min"]), r0_um=tuple(payload["r0_table"]["r0_um"]),
            alpha=payload["alpha"], alpha_ci=tuple(payload["alpha_ci"]),
            iv_denominator=payload["iv_denominator"], n_pairs=payload["n_pairs"],
            dropped=payload["dropped"], n_coincident=payload["n_coincident"],
            sensitivities=payload["sensitivities"], boot_alphas=tuple(payload["boot_alphas"]),
            n_boot=payload["n_boot"], boot_seed=payload["boot_seed"],
            train_embryos=tuple(payload["train_embryos"]), input_sha256=payload["input_sha256"],
            stop_reasons=tuple(payload["stop_reasons"]), boot_seconds=payload["boot_seconds"],
        )


class RepulsionStop(RuntimeError):
    """The training-fold estimate reached a scientific stop condition."""


def r0_at(params: RepulsionParams, t_min: float) -> float:
    return float(np.interp(t_min, params.r0_mid_t, params.r0_um))


def r0_table(nn_by_time: Sequence[tuple[float, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    bins = [[] for _ in range(10)]
    for t_min, distance in nn_by_time:
        if 0. <= t_min <= FIT_T_MAX_MIN and len(distance):
            bins[min(int(t_min // R0_BIN_MIN), 9)].append(distance)
    if any(not distances for distances in bins):
        empty = [i for i, distances in enumerate(bins) if not distances]
        raise ValueError(f"no nearest-neighbor distances in r0 bins {empty}")
    mid = (np.arange(10, dtype=np.float64) + 0.5) * R0_BIN_MIN
    mid[-1] = 190.08  # Midpoint of the inclusive [180, 200.16] bin.
    return mid, np.array([np.percentile(np.concatenate(distances), 10) for distances in bins])


def _pairs_from_neighbors(nbr: np.ndarray) -> np.ndarray:
    i, column = np.nonzero(nbr >= 0)
    j = nbr[i, column]
    pairs = np.column_stack((np.minimum(i, j), np.maximum(i, j)))
    return np.unique(pairs, axis=0).astype(np.int64, copy=False)


def undirected_knn_pairs(pos: np.ndarray, k: int = KNN_K) -> np.ndarray:
    return _pairs_from_neighbors(knn_neighbors(pos, k))


def _edge_geometry(pos: np.ndarray, pairs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    dx = pos[pairs[:, 0]] - pos[pairs[:, 1]]
    distance = np.linalg.norm(dx, axis=1)
    direction = np.divide(
        dx, distance[:, None], out=np.zeros_like(dx), where=(distance > COINCIDENT_UM)[:, None],
    )
    return distance, direction


def _sum_forces(n: int, pairs: np.ndarray, vectors: np.ndarray) -> np.ndarray:
    force = np.zeros((n, 3), dtype=np.float64)
    np.add.at(force, np.concatenate((pairs[:, 0], pairs[:, 1])), np.concatenate((vectors, -vectors)))
    return force


def _position_forces(pos: np.ndarray, r0: float, k: int) -> tuple[np.ndarray, int, int]:
    pos = np.asarray(pos, dtype=np.float64)
    pairs = undirected_knn_pairs(pos, k)
    distance, direction = _edge_geometry(pos, pairs)
    coincident = distance <= COINCIDENT_UM
    active = ~coincident & (distance < r0)
    weight = (1. - distance[active] / r0) ** 2
    force = _sum_forces(len(pos), pairs[active], weight[:, None] * direction[active])
    return force, int(coincident.sum()), int(active.sum())


def unit_forces(pos: np.ndarray, r0: float) -> tuple[np.ndarray, int]:
    force, n_coincident, _ = _position_forces(pos, r0, KNN_K)
    return force, n_coincident


def repulsion_displacement(
    pos: np.ndarray, t_min: float, moving_idx: np.ndarray, params: RepulsionParams,
) -> tuple[np.ndarray, dict[str, int]]:
    r0 = r0_at(params, t_min)
    force, n_coincident, n_active_pairs = _position_forces(pos, r0, params.knn)
    disp = np.zeros_like(force)
    moving = params.alpha * force[moving_idx]
    norm = np.linalg.norm(moving, axis=1)
    limit = params.clip_frac * r0
    clipped = norm > limit
    moving[clipped] *= (limit / norm[clipped])[:, None]
    disp[moving_idx] = moving
    return disp, {"n_coincident": n_coincident, "n_clipped": int(clipped.sum()), "n_active_pairs": n_active_pairs}


def sister_pairs(events: pd.DataFrame) -> frozenset[tuple[str, frozenset[str]]]:
    return frozenset(
        (str(row.embryo), frozenset((str(row.daughter_1), str(row.daughter_2))))
        for row in events.itertuples(index=False)
    )


def fit_inputs(train: TrainingSet, sources: Mapping[str, AnchorSource], events: pd.DataFrame) -> FitInputs:
    frames = []
    sha = hashlib.sha256()
    for state in sorted(train.frames, key=lambda frame: (frame.embryo, frame.frame)):
        anchor, anchor_ok = centered_anchor(sources[state.embryo], state)
        pos = np.asarray(state.pos, dtype=np.float64)
        t_min = float(state.t_min)
        frame = int(state.frame)
        keys = state.attrs.keys
        frames.append(FitFrame(state.embryo, frame, t_min, keys, pos, anchor, anchor_ok))
        for value in (state.embryo, str(frame), repr(t_min), "\x1f".join(keys)):
            sha.update(value.encode("utf-8"))
        sha.update(pos.tobytes(order="C"))
        sha.update(anchor.tobytes(order="C"))
        sha.update(anchor_ok.tobytes(order="C"))
    sisters = sister_pairs(events)
    for embryo, keys in sorted((embryo, tuple(sorted(pair))) for embryo, pair in sisters):
        for value in (embryo, *keys):
            sha.update(value.encode("utf-8"))
    return FitInputs(tuple(frames), sisters, tuple(sorted(train.embryos)), sha.hexdigest())


@dataclass(frozen=True)
class _FitGeometry:
    times: np.ndarray
    offsets: np.ndarray
    edge_frame: np.ndarray
    edges: np.ndarray
    distance: np.ndarray
    direction: np.ndarray
    candidates: dict[int, np.ndarray]
    n_coincident: dict[int, int]
    nn_by_embryo: tuple[list[tuple[float, np.ndarray]], ...]

    def forces(self, r0: np.ndarray) -> np.ndarray:
        edge_r0 = r0[self.edge_frame]
        active = (self.distance > COINCIDENT_UM) & (self.distance < edge_r0)
        weights = (1. - self.distance[active] / edge_r0[active]) ** 2
        return _sum_forces(int(self.offsets[-1]), self.edges[active], weights[:, None] * self.direction[active])


def _prepare_geometry(inputs: FitInputs) -> _FitGeometry:
    frames = inputs.frames
    times = np.array([f.t_min for f in frames], dtype=np.float64)
    offsets = np.cumsum([0, *(len(f.keys) for f in frames)], dtype=np.int64)
    index = {(frame.embryo, frame.frame): i for i, frame in enumerate(frames)}
    embryo_index = {name: i for i, name in enumerate(sorted(inputs.train_embryos))}
    nn_by_embryo = tuple([] for _ in embryo_index)
    edge_frames, pairs, distance, direction = [], [], [], []
    candidates, n_coincident = {}, {}
    needed = set()
    for frame in frames:
        if frame.t_min <= FIT_T_MAX_MIN:
            for shift in (0, 1, 2):
                target = index.get((frame.embryo, frame.frame + shift))
                if target is not None:
                    needed.add(target)
    for i in sorted(needed):
        frame = frames[i]
        pos = np.asarray(frame.pos, dtype=np.float64)
        nbr = knn_neighbors(pos, KNN_K)
        nearest = nbr[:, 0]
        valid = np.flatnonzero(nearest >= 0)
        if frame.t_min <= FIT_T_MAX_MIN:
            nn_distance = np.linalg.norm(pos[valid] - pos[nearest[valid]], axis=1)
            nn_by_embryo[embryo_index[frame.embryo]].append((frame.t_min, nn_distance))
        candidates[i] = _pairs_from_neighbors(nbr[:, :1])
        frame_pairs = _pairs_from_neighbors(nbr)
        r, u = _edge_geometry(pos, frame_pairs)
        edge_frames.append(np.full(len(frame_pairs), i, dtype=np.int64))
        pairs.append(frame_pairs + offsets[i])
        distance.append(r)
        direction.append(u)
        n_coincident[i] = int(np.count_nonzero(r <= COINCIDENT_UM))
    return _FitGeometry(
        times, offsets, np.concatenate(edge_frames) if edge_frames else np.empty(0, dtype=np.int64),
        np.concatenate(pairs) if pairs else np.empty((0, 2), dtype=np.int64),
        np.concatenate(distance) if distance else np.empty(0),
        np.concatenate(direction) if direction else np.empty((0, 3)),
        candidates, n_coincident, nn_by_embryo,
    )


@dataclass(frozen=True)
class _FitPairs:
    ref_frame: np.ndarray
    mid_frame: np.ndarray
    embryo: np.ndarray
    ref_pair: np.ndarray
    mid_pair: np.ndarray
    ref_distance: np.ndarray
    mid_distance: np.ndarray
    direction: np.ndarray
    y: np.ndarray
    dropped: dict[str, int]
    force_frames: set[int]

    def evaluate(self, force: np.ndarray, r0: np.ndarray) -> _PairRows:
        use = self.ref_distance < r0[self.ref_frame]
        ref = self.ref_pair[use]
        mid = self.mid_pair[use]
        direction = self.direction[use]
        z = np.einsum("ij,ij->i", force[ref[:, 0]] - force[ref[:, 1]], direction)
        x = np.einsum("ij,ij->i", force[mid[:, 0]] - force[mid[:, 1]], direction)
        return _PairRows(
            self.embryo[use], self.ref_frame[use], self.ref_distance[use] / r0[self.ref_frame[use]],
            self.mid_distance[use] / r0[self.mid_frame[use]], r0[self.mid_frame[use]], self.y[use], x, z,
        )


@dataclass(frozen=True)
class _PairRows:
    embryo: np.ndarray
    ref_frame: np.ndarray
    ref_ratio: np.ndarray
    mid_ratio: np.ndarray
    mid_r0: np.ndarray
    y: np.ndarray
    x: np.ndarray
    z: np.ndarray


def _fit_pairs(inputs: FitInputs, geometry: _FitGeometry, lag: int) -> _FitPairs:
    frames = inputs.frames
    frame_index = {(frame.embryo, frame.frame): i for i, frame in enumerate(frames)}
    embryo_index = {name: i for i, name in enumerate(sorted(inputs.train_embryos))}
    name_index = [{key: i for i, key in enumerate(frame.keys)} for frame in frames]
    dropped = dict.fromkeys(("missing", "sister", "anchor", "coincident", "far"), 0)
    ref_frames, mid_frames, embryos = [], [], []
    ref_pairs, mid_pairs, ref_distances, mid_distances, directions, y = [], [], [], [], [], []
    force_frames = set()
    for ref_i, candidates in geometry.candidates.items():
        ref = frames[ref_i]
        if lag == 0:
            # Compare estimators on the same current frames as the primary fit.
            previous = frame_index.get((ref.embryo, ref.frame - 1))
            if previous is None or frames[previous].t_min > FIT_T_MAX_MIN:
                continue
        elif ref.t_min > FIT_T_MAX_MIN:
            continue
        mid_i = frame_index.get((ref.embryo, ref.frame + lag))
        next_i = frame_index.get((ref.embryo, ref.frame + lag + 1))
        if mid_i is None or next_i is None:
            continue
        force_frames.update((ref_i, mid_i))
        mid, nxt = frames[mid_i], frames[next_i]
        mid_index, next_index = name_index[mid_i], name_index[next_i]
        for a, b in candidates:
            i, j = (a, b) if ref.keys[a] < ref.keys[b] else (b, a)
            left, right = ref.keys[i], ref.keys[j]
            m, n = mid_index.get(left), mid_index.get(right)
            p, q = next_index.get(left), next_index.get(right)
            if m is None or n is None or p is None or q is None:
                dropped["missing"] += 1
                continue
            if (ref.embryo, frozenset((left, right))) in inputs.sisters:
                dropped["sister"] += 1
                continue
            if not (mid.anchor_ok[m] and mid.anchor_ok[n] and nxt.anchor_ok[p] and nxt.anchor_ok[q]):
                dropped["anchor"] += 1
                continue
            ref_dx = ref.pos[i] - ref.pos[j]
            r = np.linalg.norm(ref_dx)
            if r <= COINCIDENT_UM:
                dropped["coincident"] += 1
                continue
            u = ref_dx / r
            mid_dx = mid.pos[m] - mid.pos[n]
            next_dx = nxt.pos[p] - nxt.pos[q]
            anchor_delta = (nxt.anchor[p] - nxt.anchor[q]) - (mid.anchor[m] - mid.anchor[n])
            ref_frames.append(ref_i)
            mid_frames.append(mid_i)
            embryos.append(embryo_index[ref.embryo])
            ref_pairs.append((i + geometry.offsets[ref_i], j + geometry.offsets[ref_i]))
            mid_pairs.append((m + geometry.offsets[mid_i], n + geometry.offsets[mid_i]))
            ref_distances.append(r)
            mid_distances.append(np.linalg.norm(mid_dx))
            directions.append(u)
            y.append((next_dx - mid_dx - anchor_delta) @ u)
    return _FitPairs(
        np.asarray(ref_frames, dtype=np.int64), np.asarray(mid_frames, dtype=np.int64),
        np.asarray(embryos, dtype=np.int64), np.asarray(ref_pairs, dtype=np.int64).reshape(-1, 2),
        np.asarray(mid_pairs, dtype=np.int64).reshape(-1, 2),
        np.asarray(ref_distances), np.asarray(mid_distances), np.asarray(directions).reshape(-1, 3),
        np.asarray(y), dropped, force_frames,
    )


def _ratio(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator != 0. and np.isfinite(denominator) else float("nan")


def _iv_summary(y: np.ndarray, x: np.ndarray, z: np.ndarray) -> dict[str, float]:
    return {"alpha": _ratio(np.sum(z * y), np.sum(z * x)), "n": len(y)}


def _iv_sums_by_embryo(rows: _PairRows, n_embryos: int) -> tuple[np.ndarray, np.ndarray]:
    return (
        np.bincount(rows.embryo, weights=rows.z * rows.y, minlength=n_embryos),
        np.bincount(rows.embryo, weights=rows.z * rows.x, minlength=n_embryos),
    )


def _nearest_samples(geometry: _FitGeometry, draw: np.ndarray) -> list[tuple[float, np.ndarray]]:
    return [row for i in draw for row in geometry.nn_by_embryo[i]]


def _lag_iv_rows(inputs: FitInputs, params: RepulsionParams) -> _PairRows:
    """Evaluate the primary fit pairs for the radial residual diagnostic."""
    geometry = _prepare_geometry(inputs)
    candidates = _fit_pairs(inputs, geometry, lag=1)
    r0 = np.interp(geometry.times, params.r0_mid_t, params.r0_um)
    return candidates.evaluate(geometry.forces(r0), r0)


def fit_repulsion(
    inputs: FitInputs, *, n_boot: int = ALPHA_N_BOOT, seed: int = ALPHA_BOOT_SEED,
    r0_override: tuple[np.ndarray, np.ndarray] | None = None,
) -> RepulsionFit:
    geometry = _prepare_geometry(inputs)
    embryos = tuple(sorted(inputs.train_embryos))
    n_embryos = len(embryos)
    all_embryos = np.arange(n_embryos)
    if r0_override is None:
        samples = _nearest_samples(geometry, all_embryos)
        try:
            mid_t, r0_um = r0_table(samples)
        except ValueError:
            nan = float("nan")
            return RepulsionFit(
                (), (), nan, (nan, nan), nan, 0, {}, 0, {}, (), n_boot, seed, embryos,
                inputs.input_sha256, ("r0_empty_bin",),
            )
    else:
        mid_t, r0_um = r0_override

    candidates = _fit_pairs(inputs, geometry, lag=1)
    r0 = np.interp(geometry.times, mid_t, r0_um)
    force = geometry.forces(r0)
    rows = candidates.evaluate(force, r0)
    denominator = float(np.sum(rows.z * rows.x))
    alpha = _ratio(np.sum(rows.z * rows.y), denominator)
    n_pairs = len(rows.y)
    n_coincident = sum(geometry.n_coincident[i] for i in candidates.force_frames)
    dropped = {**candidates.dropped, "far": len(candidates.y) - n_pairs}

    pair_x = 2. * np.maximum(1. - rows.mid_ratio, 0.) ** 2
    pair_z = 2. * (1. - rows.ref_ratio) ** 2
    lag2 = _fit_pairs(inputs, geometry, lag=2).evaluate(force, r0)
    instant = _fit_pairs(inputs, geometry, lag=0).evaluate(force, r0)
    sensitivities = {
        "lagIV_pair_nonsister": _iv_summary(rows.y, pair_x, pair_z),
        "lagIV_multiforce_rel_nonsister": _iv_summary(rows.y, rows.x * rows.mid_r0, rows.z),
        "lag2IV_multiforce_nonsister": _iv_summary(lag2.y, lag2.x, lag2.z),
        "inst_multiforce_nonsister": _iv_summary(instant.y, instant.x, instant.x),
    }
    ref_time = geometry.times[rows.ref_frame]
    for label, select in (
        ("0_60", (0. <= ref_time) & (ref_time < 60.)),
        ("60_120", (60. <= ref_time) & (ref_time < 120.)),
        ("120_200", (120. <= ref_time) & (ref_time <= FIT_T_MAX_MIN)),
    ):
        sensitivities[f"window_{label}"] = _iv_summary(rows.y[select], rows.x[select], rows.z[select])

    start = time.perf_counter()
    rng = np.random.default_rng(seed)
    boot = []
    # At fixed r0 the pair set and forces are identical on every draw. Adding
    # per-embryo IV sums with multiplicity gives the same estimate as refitting.
    fixed_sums = _iv_sums_by_embryo(rows, n_embryos) if r0_override is not None else None
    for draw_count in range(1, n_boot + 1):
        draw = rng.choice(all_embryos, size=n_embryos, replace=True)
        if fixed_sums is None:
            samples = _nearest_samples(geometry, draw)
            try:
                boot_mid, boot_r0_um = r0_table(samples)
            except ValueError:
                estimate = float("nan")
            else:
                boot_r0 = np.interp(geometry.times, boot_mid, boot_r0_um)
                boot_rows = candidates.evaluate(geometry.forces(boot_r0), boot_r0)
                numerators, denominators = _iv_sums_by_embryo(boot_rows, n_embryos)
                estimate = _ratio(numerators[draw].sum(), denominators[draw].sum())
        else:
            numerators, denominators = fixed_sums
            estimate = _ratio(numerators[draw].sum(), denominators[draw].sum())
        boot.append(estimate)
        if time.perf_counter() - start > BOOTSTRAP_TIMEOUT_S:
            raise TimeoutError(f"repulsion bootstrap exceeded {BOOTSTRAP_TIMEOUT_S:g} seconds after {draw_count} draws")
    boot_seconds = time.perf_counter() - start
    lo, hi = map(float, np.percentile(boot, [2.5, 97.5]))

    stop = []
    if not np.isfinite(alpha):
        stop.append("alpha_nonfinite")
    if alpha <= 0.:
        stop.append("alpha_nonpositive")
    if lo <= 0. <= hi:
        stop.append("ci_includes_zero")
    if n_pairs < MIN_PAIRS:
        stop.append("n_pairs_lt_500")
    if not np.isfinite(boot).all():
        stop.append("bootstrap_nonfinite")
    return RepulsionFit(
        tuple(map(float, mid_t)), tuple(map(float, r0_um)), alpha, (lo, hi), denominator, n_pairs,
        dropped, n_coincident, sensitivities, tuple(boot), n_boot, seed, embryos, inputs.input_sha256,
        tuple(stop), boot_seconds,
    )


def residual_deviation(
    train: TrainingSet, deviation: DeviationSet, params: RepulsionParams, *, recompute_sigma: bool = True,
) -> DeviationSet:
    q = deviation.delta_d.copy()
    det_disp = np.zeros_like(q) if deviation.det_disp is None else deviation.det_disp.copy()
    for frame, moving in _moving_cells_by_frame(train).items():
        state = train.frames[frame]
        disp, _ = repulsion_displacement(state.pos, state.t_min, moving, params)
        rows = np.flatnonzero(train.migration.frame_idx == frame)
        row_disp = disp[train.migration.cell_idx[rows]]
        q[rows] -= row_disp
        det_disp[rows] += row_disp
    sigma_z = np.std(q[deviation.supervised], axis=0, ddof=0) if recompute_sigma else deviation.sigma_z
    return replace(deviation, delta_d=q, sigma_z=sigma_z, det_disp=det_disp)
