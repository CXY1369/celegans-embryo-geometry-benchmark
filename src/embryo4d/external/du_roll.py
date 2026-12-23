"""Roll estimation and trajectory rotation in Du embryo body axes."""

from dataclasses import dataclass
from math import atan2, ceil, degrees, hypot
from collections.abc import Sequence

import numpy as np
import pandas as pd


RHO_EPS = 1e-12
GAUGE_EPS = 1e-6
CONVERGE_DEG = 0.01
MAX_ITER = 50

Positions = dict[str, np.ndarray]


def wrap(deg):
    wrapped = (np.asarray(deg) + 180) % 360 - 180
    wrapped = np.where(wrapped == -180, 180, wrapped)
    return float(wrapped) if wrapped.ndim == 0 else wrapped


def rotate(points: np.ndarray, deg) -> np.ndarray:
    ap, lr, dv = np.asarray(points, dtype=float).T
    radians = np.radians(deg)
    c, s = np.cos(radians), np.sin(radians)
    return np.column_stack((ap, lr * c - dv * s, lr * s + dv * c))


@dataclass(frozen=True)
class RollFit:
    angle: float | None
    rho: float | None
    n_common: int
    reason: str | None


def roll_angle(y: Positions, m: Positions) -> RollFit:
    names = sorted(y.keys() & m.keys())
    n = len(names)
    if n < 3:
        return RollFit(None, None, n, "too_few_common")
    y_points = np.array([y[name] for name in names], dtype=float)
    m_points = np.array([m[name] for name in names], dtype=float)
    if not (np.isfinite(y_points).all() and np.isfinite(m_points).all()):
        return RollFit(None, None, n, "nonfinite")
    with np.errstate(over="ignore", invalid="ignore"):
        yl, yd = (y_points - y_points.mean(axis=0)).T[1:]
        ml, md = (m_points - m_points.mean(axis=0)).T[1:]
        a = np.sum(yl * ml + yd * md)
        b = np.sum(yl * md - yd * ml)
        scale = np.sum(np.hypot(yl, yd) * np.hypot(ml, md))
    if not np.isfinite([a, b, scale]).all():
        return RollFit(None, None, n, "nonfinite")
    if scale == 0:
        return RollFit(None, None, n, "zero_scale")
    rho = hypot(a, b) / scale
    if rho <= RHO_EPS:
        return RollFit(None, rho, n, "weak_alignment")
    return RollFit(wrap(degrees(atan2(b, a))), rho, n, None)


def template(centered: dict[str, Positions], angles: dict[str, float]) -> Positions:
    by_name: dict[str, list[np.ndarray]] = {}
    for donor, positions in centered.items():
        if positions:
            rotated = rotate(np.array(list(positions.values())), angles[donor])
            for name, xyz in zip(positions, rotated, strict=True):
                by_name.setdefault(name, []).append(xyz)
    minimum = ceil(len(centered) / 2)
    return {name: np.mean(xyz, axis=0) for name, xyz in by_name.items() if len(xyz) >= minimum}


class TemplateFailure(ValueError):
    def __init__(self, reason: str):
        self.reason = reason
        super().__init__(reason)


@dataclass(frozen=True)
class StageTemplate:
    angles: dict[str, float]
    fits: dict[str, RollFit]
    template: Positions
    n_iter: int


def circular_mean(angles: Sequence[float]) -> float:
    radians = np.radians(angles)
    s, c = np.sin(radians).mean(), np.cos(radians).mean()
    if not np.isfinite([s, c]).all() or hypot(s, c) < GAUGE_EPS:
        raise TemplateFailure("gauge")
    return degrees(atan2(s, c))


def _absolute_fits(centered: dict[str, Positions], angles: dict[str, float]) -> dict[str, RollFit]:
    return {
        donor: roll_angle(positions, template(
            {other: cells for other, cells in centered.items() if other != donor}, angles
        ))
        for donor, positions in centered.items()
    }


def fit_stage_template(centered: dict[str, Positions]) -> StageTemplate:
    previous = dict.fromkeys(centered, 0.)
    for iteration in range(1, MAX_ITER + 1):
        fits = _absolute_fits(centered, previous)
        if any(fit.angle is None for fit in fits.values()):
            raise TemplateFailure("inestimable")
        gauge = circular_mean([fit.angle for fit in fits.values()])
        angles = {donor: wrap(fit.angle - gauge) for donor, fit in fits.items()}
        if all(abs(wrap(angle - previous[donor])) < CONVERGE_DEG for donor, angle in angles.items()):
            return StageTemplate(angles, fits, template(centered, angles), iteration)
        previous = angles
    raise TemplateFailure("not_converged")


def unwrap_nodes(times: Sequence[float], angles: Sequence[float]) -> np.ndarray:
    times = np.asarray(times, dtype=float)
    angles = np.asarray(angles, dtype=float)
    if times.ndim != 1 or times.shape != angles.shape or not np.all(np.diff(np.r_[0., times]) > 0):
        raise ValueError("Roll nodes must have matching angles and strictly increasing positive times")
    return np.cumsum(wrap(np.diff(np.r_[0., angles])))


def frame_angles(t_min: np.ndarray, node_times, node_angles) -> np.ndarray:
    return np.interp(t_min, np.r_[0., node_times], np.r_[0., unwrap_nodes(node_times, node_angles)])


def deroll_trajectory(traj_df: pd.DataFrame, node_times, node_angles) -> pd.DataFrame:
    result = traj_df.copy()
    degrees_by_row = frame_angles(traj_df["t_min"].to_numpy(), node_times, node_angles)
    rotated = rotate(traj_df[["ap", "lr", "dv"]].to_numpy(), degrees_by_row)
    result[["lr", "dv"]] = rotated[:, 1:]
    return result
