"""Synthetic named-cell OU data used by the M2 direction-A precheck."""

from __future__ import annotations

from itertools import product

import numpy as np

from embryo4d.models.features import (
    DT_MIN,
    GROUPS,
    CellAttrs,
    DivisionSamples,
    FrameState,
    MigrationSamples,
    TrainingSet,
)
from embryo4d.models.anchor import SyntheticAnchor


OU_BETA = np.array([-0.0426, -0.0456, -0.0235], dtype=np.float64)
OU_NOISE_STD = np.array([0.42, 0.36, 0.40], dtype=np.float64)
SYN_ENVELOPE_AXES = np.array([25.0, 17.0, 15.0], dtype=np.float64)
D2_BETA = np.array([-0.0361, -0.0445, -0.0233], dtype=np.float64)
D2_STD = np.array([1.557, 1.229, 1.907], dtype=np.float64)
D2_NOISE_STD = D2_STD * np.sqrt(1.0 - (1.0 + D2_BETA) ** 2)
D2S_BETA = np.array([-0.0256, -0.0357, -0.0173], dtype=np.float64)
D2S_STD = np.array([1.595, 1.243, 1.911], dtype=np.float64)
D2S_NOISE_STD = D2S_STD * np.sqrt(1.0 - (1.0 + D2S_BETA) ** 2)


def synthetic_keys(n_letters: int) -> tuple[str, ...]:
    """Return ``AB`` followed by all a/p lineage paths, in sorted order."""
    if int(n_letters) != n_letters or n_letters < 0:
        raise ValueError("n_letters must be a non-negative integer")
    return tuple(sorted("AB" + "".join(path) for path in product("ap", repeat=int(n_letters))))


def _axis_array(value: np.ndarray | list[float] | tuple[float, ...], name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.shape != (3,):
        raise ValueError(f"{name} must have shape (3,), got {array.shape}")
    return array


def make_canonical(
    keys: tuple[str, ...] | list[str],
    r2: np.ndarray | list[float] | tuple[float, ...],
    scale: np.ndarray | list[float] | tuple[float, ...],
    sigma_v: np.ndarray | list[float] | tuple[float, ...],
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Construct additive-plus-residual canonical positions and drift velocities."""
    keys = tuple(str(key) for key in keys)
    if not keys or any(not key.startswith("AB") for key in keys):
        raise ValueError("keys must be non-empty AB lineage names")
    n_letters = len(keys[0]) - 2
    if any(len(key) != n_letters + 2 or any(letter not in "ap" for letter in key[2:]) for key in keys):
        raise ValueError("keys must have a common a/p lineage depth")
    r2 = _axis_array(r2, "r2")
    scale = _axis_array(scale, "scale")
    sigma_v = _axis_array(sigma_v, "sigma_v")
    if np.any((r2 < 0.0) | (r2 > 1.0)) or np.any(scale < 0.0) or np.any(sigma_v < 0.0):
        raise ValueError("r2 must be in [0, 1] and scales must be non-negative")

    rng = np.random.default_rng(seed)
    n_cells = len(keys)
    effects = rng.normal(size=(n_letters, 2, 3))
    tree = np.zeros((n_cells, 3), dtype=np.float64)
    for i, key in enumerate(keys):
        for depth, letter in enumerate(key[2:]):
            tree[i] += effects[depth, 0 if letter == "a" else 1]
    residual = rng.normal(size=(n_cells, 3))

    def standardize(array: np.ndarray) -> np.ndarray:
        centered = array - array.mean(axis=0, keepdims=True)
        std = centered.std(axis=0, ddof=0)
        if np.any(std <= 0.0):
            raise ValueError("canonical component has zero variance")
        return centered / std

    tree = standardize(tree)
    residual = standardize(residual)
    mu0 = scale[None, :] * (np.sqrt(r2)[None, :] * tree + np.sqrt(1.0 - r2)[None, :] * residual)
    mu0 -= mu0.mean(axis=0, keepdims=True)
    velocity = rng.normal(size=(n_cells, 3)) * sigma_v[None, :]
    velocity -= velocity.mean(axis=0, keepdims=True)
    return mu0, velocity


def canonical_at(mu0: np.ndarray, v: np.ndarray, k: int, k_mid: int = 72) -> np.ndarray:
    """Return the uncentered canonical position at integer frame ``k``."""
    return np.asarray(mu0, dtype=np.float64) + np.asarray(v, dtype=np.float64) * (int(k) - int(k_mid))


def _kernel_frames_and_neighbors(
    mu_cen_frames: list[np.ndarray], k_nn: int,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    if not isinstance(mu_cen_frames, list) or not mu_cen_frames:
        raise ValueError("mu_cen_frames must be a non-empty list")
    frames = [np.asarray(frame, dtype=np.float64) for frame in mu_cen_frames]
    first_shape = frames[0].shape
    if len(first_shape) != 2 or first_shape[1] != 3 or first_shape[0] <= int(k_nn):
        raise ValueError("mu_cen_frames must contain (N, 3) arrays with N > k_nn")
    if any(frame.shape != first_shape or not np.all(np.isfinite(frame)) for frame in frames):
        raise ValueError("mu_cen_frames must have matching finite shapes")
    if int(k_nn) != k_nn or int(k_nn) <= 0 or int(k_nn) >= first_shape[0]:
        raise ValueError("k_nn must be a positive integer smaller than the number of cells")
    distances: list[np.ndarray] = []
    neighbors: list[np.ndarray] = []
    for frame in frames:
        distance = np.linalg.norm(frame[:, None, :] - frame[None, :, :], axis=2)
        np.fill_diagonal(distance, np.inf)
        distances.append(distance)
        neighbors.append(np.argpartition(distance, int(k_nn), axis=1)[:, : int(k_nn)])
    return distances, neighbors


def _center_covariance(sigma: np.ndarray) -> np.ndarray:
    return sigma - sigma.mean(axis=1, keepdims=True) - sigma.mean(axis=0, keepdims=True) + sigma.mean()


def kernel_nn_score(
    mu_cen_frames: list[np.ndarray],
    length: float,
    beta: np.ndarray | list[float] | tuple[float, ...],
    eval_frames: range,
    k_nn: int = 6,
) -> np.ndarray:
    """Return mean six-nearest-neighbor correlations for each OU axis."""
    if not np.isfinite(length) or float(length) <= 0.0:
        raise ValueError("length must be positive and finite")
    if not isinstance(eval_frames, range) or eval_frames.step <= 0:
        raise ValueError("eval_frames must be a forward range")
    beta = _axis_array(beta, "beta")
    distances, neighbors = _kernel_frames_and_neighbors(mu_cen_frames, k_nn)
    eval_indices = list(eval_frames)
    if not eval_indices or eval_indices[0] < 0 or eval_indices[-1] >= len(distances):
        raise ValueError("eval_frames must be non-empty and within the available frames")
    n_cells = distances[0].shape[0]
    sigma0 = np.exp(-distances[0] / float(length))
    np.fill_diagonal(sigma0, 1.0)
    sigma = np.repeat(sigma0[None, :, :], 3, axis=0)
    scores: list[list[float]] = [[] for _ in range(3)]
    factors = (1.0 + beta) ** 2
    for frame_no in range(len(distances)):
        if frame_no > 0:
            kernel = np.exp(-distances[frame_no] / float(length))
            np.fill_diagonal(kernel, 1.0)
            sigma = factors[:, None, None] * sigma + (1.0 - factors)[:, None, None] * kernel
        if frame_no in eval_indices:
            covariance = np.stack([_center_covariance(axis_sigma) for axis_sigma in sigma], axis=0)
            diagonal = np.diagonal(covariance, axis1=1, axis2=2)
            if not np.all(np.isfinite(diagonal)) or np.any(diagonal <= 0.0):
                raise ValueError("centered covariance has non-positive or non-finite diagonal")
            denom = np.sqrt(diagonal[:, :, None] * diagonal[:, None, :])
            correlation = covariance / denom
            nearest = neighbors[frame_no]
            row = np.arange(n_cells)[:, None]
            for axis in range(3):
                scores[axis].append(float(np.mean(correlation[axis][row, nearest])))
    return np.asarray([np.mean(axis_scores) for axis_scores in scores], dtype=np.float64)


def calibrate_kernel_length(
    mu_cen_frames: list[np.ndarray],
    beta: np.ndarray | list[float] | tuple[float, ...],
    eval_frames: range,
    target: float = 0.5,
    k_nn: int = 6,
) -> float:
    """Log-bisect the spatial kernel length against the lagged OU score."""
    if not np.isfinite(target) or not 0.0 < float(target) < 1.0:
        raise ValueError("target must be in (0, 1)")
    _kernel_frames_and_neighbors(mu_cen_frames, k_nn)
    beta = _axis_array(beta, "beta")

    def score(length: float) -> float:
        return float(np.mean(kernel_nn_score(mu_cen_frames, length, beta, eval_frames, k_nn)))

    lo, hi = 0.1, 1000.0
    lo_score = score(lo)
    hi_score = score(hi)
    if lo_score > float(target) or hi_score < float(target):
        raise ValueError(f"target {target} is outside kernel score range [{lo_score}, {hi_score}]")
    for _ in range(80):
        mid = float(np.sqrt(lo * hi))
        if score(mid) < float(target):
            lo = mid
        else:
            hi = mid
    return float(np.sqrt(lo * hi))


def make_ou_training_set(
    group: str,
    keys: tuple[str, ...] | list[str],
    mu0: np.ndarray,
    v: np.ndarray,
    beta: np.ndarray | list[float] | tuple[float, ...],
    noise_std: np.ndarray | list[float] | tuple[float, ...],
    n_embryos: int,
    n_frames: int,
    seed: int,
    embryo_prefix: str = "syn",
    *,
    kernel_length_um: float | None = None,
) -> tuple[TrainingSet, np.ndarray]:
    """Generate centered named-cell OU trajectories and migration samples."""
    if group not in {"B2", "C2"}:
        raise ValueError(f"synthetic OU supports only B2 and C2, got {group!r}")
    keys = tuple(str(key) for key in keys)
    mu0 = np.asarray(mu0, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    if mu0.shape != (len(keys), 3) or v.shape != (len(keys), 3):
        raise ValueError("mu0 and v must both have shape (n_cells, 3)")
    beta = _axis_array(beta, "beta")
    noise_std = _axis_array(noise_std, "noise_std")
    if np.any((1.0 + beta) ** 2 >= 1.0):
        raise ValueError("OU process must be stationary on every axis")
    if int(n_embryos) <= 0 or int(n_frames) <= 0:
        raise ValueError("n_embryos and n_frames must be positive")
    if kernel_length_um is not None and (not np.isfinite(kernel_length_um) or kernel_length_um <= 0.0):
        raise ValueError("kernel_length_um must be positive and finite")

    rng = np.random.default_rng(seed)
    n_cells = len(keys)
    sigma_eq = noise_std / np.sqrt(1.0 - (1.0 + beta) ** 2)
    attrs = CellAttrs(
        keys,
        np.zeros(n_cells, dtype=np.int64),
        np.zeros(n_cells, dtype=np.float64),
        np.ones(n_cells, dtype=bool),
    )
    frames: list[FrameState] = []
    frame_idx: list[int] = []
    cell_idx: list[int] = []
    deltas: list[np.ndarray] = []
    centered_deviations = np.empty((int(n_embryos), int(n_frames), n_cells, 3), dtype=np.float64)
    kernel_factors: list[np.ndarray] | None = None
    if kernel_length_um is not None:
        kernel_factors = []
        for frame_no in range(int(n_frames)):
            mu = canonical_at(mu0, v, frame_no)
            mu -= mu.mean(axis=0, keepdims=True)
            distances = np.linalg.norm(mu[:, None, :] - mu[None, :, :], axis=2)
            kernel_factors.append(np.linalg.cholesky(np.exp(-distances / float(kernel_length_um)) + 1e-9 * np.eye(n_cells)))
    for embryo_no in range(int(n_embryos)):
        if kernel_factors is None:
            deviation = rng.normal(0.0, sigma_eq[None, :], size=(n_cells, 3))
        else:
            deviation = (kernel_factors[0] @ rng.normal(size=(n_cells, 3))) * sigma_eq[None, :]
        embryo = f"{embryo_prefix}{embryo_no:02d}"
        for frame_no in range(int(n_frames)):
            mu = canonical_at(mu0, v, frame_no)
            mu -= mu.mean(axis=0, keepdims=True)
            position = mu + deviation
            position -= position.mean(axis=0, keepdims=True)
            frame_idx_global = len(frames)
            frames.append(FrameState(embryo, frame_no, frame_no * DT_MIN, attrs, position.copy()))
            centered_deviations[embryo_no, frame_no] = position - mu
            if frame_no + 1 >= int(n_frames):
                continue
            if kernel_factors is None:
                innovation = rng.normal(0.0, noise_std[None, :], size=(n_cells, 3))
            else:
                innovation = (kernel_factors[frame_no + 1] @ rng.normal(size=(n_cells, 3))) * noise_std[None, :]
            next_deviation = deviation + beta[None, :] * deviation + innovation
            next_mu = canonical_at(mu0, v, frame_no + 1)
            next_mu -= next_mu.mean(axis=0, keepdims=True)
            next_position = next_mu + next_deviation
            next_position -= next_position.mean(axis=0, keepdims=True)
            for cell_no in range(n_cells):
                frame_idx.append(frame_idx_global)
                cell_idx.append(cell_no)
                deltas.append(next_position[cell_no] - position[cell_no])
            deviation = next_deviation

    delta = np.asarray(deltas, dtype=np.float64).reshape((-1, 3))
    empty_i = np.empty(0, dtype=np.int64)
    empty_v = np.empty((0, 3), dtype=np.float64)
    train = TrainingSet(
        GROUPS[group].mode,
        "centered",
        tuple(f"{embryo_prefix}{i:02d}" for i in range(int(n_embryos))),
        tuple(frames),
        MigrationSamples(np.asarray(frame_idx, dtype=np.int64), np.asarray(cell_idx, dtype=np.int64), delta),
        DivisionSamples(empty_i, empty_i, empty_v, empty_v),
        SYN_ENVELOPE_AXES.copy(),
        delta.std(axis=0, ddof=0),
    )
    return train, centered_deviations


def synthetic_anchor_tables(train: TrainingSet) -> tuple[SyntheticAnchor, dict[str, SyntheticAnchor]]:
    if not train.frames:
        raise ValueError("training set has no frames")
    by_frame: dict[int, dict[str, list[np.ndarray]]] = {}
    for state in train.frames:
        frame_values = by_frame.setdefault(int(state.frame), {})
        for key, position in zip(state.attrs.keys, state.pos, strict=True):
            frame_values.setdefault(str(key), []).append(np.asarray(position, dtype=np.float64))
    keys = tuple(train.frames[0].attrs.keys)
    inference: dict[int, np.ndarray] = {}
    for frame, values in by_frame.items():
        inference[frame] = np.stack([np.mean(values[str(key)], axis=0) for key in keys])
    inference_source = SyntheticAnchor(inference, keys)
    loo: dict[str, SyntheticAnchor] = {}
    for embryo in train.embryos:
        table: dict[int, np.ndarray] = {}
        for frame, values in by_frame.items():
            table[frame] = np.stack([
                np.mean(
                    [
                        state.pos[state.attrs.keys.index(str(key))]
                        for state in train.frames
                        if state.frame == frame and state.embryo != embryo and str(key) in state.attrs.keys
                    ],
                    axis=0,
                )
                for key in keys
            ])
        loo[str(embryo)] = SyntheticAnchor(table, keys)
    return inference_source, loo
