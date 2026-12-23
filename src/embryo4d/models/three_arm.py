"""Shared fold fit and causal, frame-local N/S/P propagation."""

from dataclasses import dataclass
import hashlib

import numpy as np
import pandas as pd
from scipy.optimize import nnls

from embryo4d.audit.eval_facts import axis_half_widths, median_widths, normalized_radius
from embryo4d.baselines.base import prepare_train_tables
from embryo4d.baselines.l2 import (
    MIN_SAMPLES_CELL_L2, L2Generator, _positive_daughter_is_d1, sample_vmf_3d,
)
from embryo4d.events.lineage import parse_cell_name
from embryo4d.models.exclusion import ExclusionParams, apply_exclusion
from embryo4d.models.features import DT_MIN, KNN_K, knn_neighbors
from embryo4d.models.repulsion import (
    COINCIDENT_UM, FIT_T_MAX_MIN, R0_BIN_MIN, _edge_geometry, _sum_forces,
    r0_table, undirected_knn_pairs,
)

N_SUB = 8
CUT = 1.6
CAP_FRAC = 0.5
K_MAX = 0.25 / (DT_MIN / N_SUB)
SHELL_MAX = 5.0
MASTER_SEED = 20261214
M_TRAJ = 32
ARMS = ("N", "S", "P")
_XYZ = ["ap", "lr", "dv"]


class Divergence(RuntimeError):
    def __init__(self, where: str, reason: str):
        self.where = where
        self.reason = reason
        super().__init__(f"{where}: {reason}")


class FitStop(ValueError):
    """A prespecified reason to stop the common fold fit."""


def name_hash(s: str) -> int:
    return int.from_bytes(hashlib.sha256(s.encode("utf-8")).digest()[:8], "big")


def event_rng(traj_id: int, embryo: str, mother_end_frame: int, mother: str,
              purpose: str) -> np.random.Generator:
    if purpose not in {"axis", "dist"}:
        raise ValueError(f"unknown event RNG purpose: {purpose}")
    seed = np.random.SeedSequence([
        MASTER_SEED, traj_id, name_hash(embryo), int(mother_end_frame), name_hash(mother), name_hash(purpose),
    ])
    return np.random.Generator(np.random.PCG64(seed))


def l0_causal_seeds(embryo: str) -> list[int]:
    seed = np.random.SeedSequence([MASTER_SEED, name_hash("L0_causal"), name_hash(embryo)])
    return [int(value) for value in seed.generate_state(M_TRAJ, dtype=np.uint32)]


def nearest_samples(train_traj: pd.DataFrame) -> list[tuple[float, np.ndarray]]:
    nn = []
    times = train_traj.loc[train_traj.t_min.between(0., FIT_T_MAX_MIN)]
    for _, rows in times.groupby(["embryo", "frame"], sort=True):
        if len(rows) >= 2:
            pos = rows[_XYZ].to_numpy(dtype=np.float64)
            near = knn_neighbors(pos, 1)[:, 0]
            nn.append((float(rows.t_min.iloc[0]), np.linalg.norm(pos - pos[near], axis=1)))
    return nn


def radius_tables(nn) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    nn = list(nn)
    try:
        mid, p10 = r0_table(nn)
    except ValueError as exc:
        raise FitStop(str(exc)) from exc
    bins = [[] for _ in range(10)]
    for t_min, distance in nn:
        if 0 <= t_min <= FIT_T_MAX_MIN and len(distance):
            bins[min(int(t_min // R0_BIN_MIN), 9)].append(distance)
    p50 = np.array([np.percentile(np.concatenate(distances), 50) for distances in bins])
    if not np.isfinite([mid, p10, p50]).all() or np.any(p10 <= 0) or np.any(p50 <= 0):
        raise FitStop("radius table must be finite with positive radii")
    return mid, p10, p50


def radius_at(mid, values, t_min) -> float:
    return float(np.interp(t_min, mid, values))


def unit_columns(pos: np.ndarray, r: float, skip_pairs: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    if not np.isfinite(pos).all():
        raise Divergence("interact", "nonfinite")
    if len(pos) < 2:
        return np.zeros((len(pos), 3)), np.zeros((len(pos), 3))

    pairs = undirected_knn_pairs(pos, KNN_K)
    distance, direction = _edge_geometry(pos, pairs)
    active = distance > COINCIDENT_UM
    if skip_pairs is not None and len(skip_pairs):
        skip_pairs = np.sort(skip_pairs, axis=1)
        active &= ~np.any(np.all(pairs[:, None, :] == skip_pairs[None, :, :], axis=2), axis=1)
    repel = active & (distance < r)
    attract = active & (distance >= r) & (distance < CUT * r)
    rep_vec = (r - distance[repel])[:, None] * direction[repel]
    gap = distance[attract] - r
    w = gap / (0.6 * r)
    adh_vec = (-gap * (1.0 - w))[:, None] * direction[attract]
    return _sum_forces(len(pos), pairs[repel], rep_vec), _sum_forces(len(pos), pairs[attract], adh_vec)


def capped_displacement(pos, r, k_rep, k_adh, h, skip_pairs) -> np.ndarray:
    a, g = unit_columns(pos, r, skip_pairs)
    disp = h * (k_rep * a + k_adh * g)
    limit = CAP_FRAC * r * h / DT_MIN
    norms = np.linalg.norm(disp, axis=1)
    clip = norms > limit
    disp[clip] *= (limit / norms[clip])[:, None]
    if not np.isfinite(disp).all():
        raise Divergence("interact", "nonfinite")
    return disp


def substep_displacement(pos, r, k_rep, k_adh, h, skip_pairs) -> np.ndarray:
    disp = capped_displacement(pos, r, k_rep, k_adh, h, skip_pairs)
    if len(disp):
        disp -= disp.mean(axis=0)
    if not np.isfinite(disp).all():
        raise Divergence("interact", "nonfinite")
    return disp


def solve_stiffness(Mw: np.ndarray, bw: np.ndarray) -> dict:
    n_rows = len(Mw)
    if n_rows == 0 or not (np.isfinite(Mw).all() and np.isfinite(bw).all()):
        raise FitStop("stiffness regression requires finite, nonempty inputs")
    U, s, Vt = np.linalg.svd(Mw, full_matrices=False)
    tol = s[0] * max(n_rows, 2) * np.finfo(np.float64).eps
    rank = int((s > tol).sum())
    raw = np.zeros(2, dtype=np.float64)
    if rank == 2:
        try:
            raw = nnls(Mw, bw)[0]
        except Exception as exc:
            raise FitStop("stiffness NNLS failed") from exc
    elif rank == 1:
        v = Vt[0].copy()
        # Amendment 1 masks the retained component without renormalizing it.
        v[s[0] * np.abs(v) <= tol] = 0.
        q = (U[:, 0] @ bw) / s[0]
        if not np.isfinite(q):
            raise FitStop("stiffness rank-one target is nonfinite")
        if q != 0:
            p = np.maximum(np.sign(q) * v, 0.)
            if p.any():
                raw = abs(q) * p / (p @ p)
    if not np.isfinite(raw).all():
        raise FitStop("stiffness solution is nonfinite")
    used = np.minimum(raw, K_MAX)
    residual = Mw @ used - bw
    denom = bw @ bw
    return dict(raw=raw, used=used, is_zero=used == 0, clipped=raw > K_MAX, rank=rank,
                cond=float(s[0] / s[1]) if rank == 2 else float("inf"), n_rows=n_rows,
                rss_ratio=float((residual @ residual) / denom) if denom != 0 else float("nan"))


def regression_system(train_traj, vel_of, mid, p50) -> tuple[np.ndarray, np.ndarray, dict]:
    matrices, targets, steps_by_embryo = [], [], {}
    grouped = train_traj.groupby("embryo", sort=True)
    for embryo, rows in grouped:
        frames = {fr: group.sort_values("cell") for fr, group in rows.groupby("frame", sort=True)}
        start = rows.loc[rows.t_min.eq(0.), "frame"].unique()
        f50 = next((fr for fr, group in frames.items() if len(group) >= 50), None)
        if f50 is None:
            raise FitStop(f"{embryo}: no f50")
        if len(start) != 1:
            raise FitStop(f"{embryo}: no uniquely defined t0 for regression")

        eligible = []
        for fr in range(int(start[0]), int(f50) - 1):
            if fr not in frames or fr + 1 not in frames:
                continue
            before, after = frames[fr], frames[fr + 1]
            if not before.cell.is_unique or not after.cell.is_unique:
                continue
            if np.array_equal(before.cell.to_numpy(), after.cell.to_numpy()):
                eligible.append((before, after))
        if not eligible:
            raise FitStop(f"{embryo}: no eligible regression step")
        steps_by_embryo[embryo] = len(eligible)

        for before, after in eligible:
            x0, x1 = (rows[_XYZ].to_numpy(dtype=np.float64) for rows in (before, after))
            v = np.asarray([vel_of(name) for name in before.cell])
            if not (np.isfinite(x0).all() and np.isfinite(x1).all() and np.isfinite(v).all()):
                raise FitStop(f"{embryo}: nonfinite regression input")
            r = radius_at(mid, p50, float(after.t_min.iloc[0]))
            a, g = unit_columns(x0, r, None)
            y = x1 - x0 - DT_MIN * v
            A, G = DT_MIN * a, DT_MIN * g
            factor = np.sqrt(1.0 / (grouped.ngroups * len(eligible) * len(before)))
            matrices.append(factor * np.column_stack([
                (A - A.mean(axis=0)).ravel(), (G - G.mean(axis=0)).ravel(),
            ]))
            targets.append(factor * (y - y.mean(axis=0)).ravel())

    if not matrices:
        raise FitStop("no regression samples")
    Mw, bw = np.concatenate(matrices), np.concatenate(targets)
    return Mw, bw, dict(n_steps=sum(steps_by_embryo.values()), n_rows=len(bw), steps_by_embryo=steps_by_embryo)


@dataclass(frozen=True)
class SharedFit:
    train_embryos: tuple[str, ...]
    gen: L2Generator
    meta: dict[str, tuple[str, int]]
    mid: np.ndarray
    p10: np.ndarray
    p50: np.ndarray
    half_widths: np.ndarray
    k_rep: float
    k_adh: float
    stiffness: dict


def _meta_or_parse(meta, name) -> tuple[str, int]:
    if name in meta:
        return meta[name]
    parsed = parse_cell_name(name)
    return parsed.founder, parsed.generation


def fit_shared(traj_df, cells_df, events_df, train_embryos, t0_by_embryo) -> SharedFit:
    train_embryos = tuple(train_embryos)
    if any(not table.embryo.isin(train_embryos).all() for table in (traj_df, cells_df, events_df)):
        raise ValueError("shared fit received rows outside the training fold")

    traj = traj_df[traj_df.t_min >= 0.]
    events = events_df.sort_values(["embryo", "mother_end_frame", "mother"], kind="mergesort")
    if events.duplicated(["embryo", "mother"]).any():
        raise FitStop("duplicate training event key")

    meta = {}
    for row in cells_df[["cell", "founder", "generation"]].itertuples(index=False):
        try:
            parsed = _meta_or_parse({}, row.cell)
        except (AttributeError, ValueError) as exc:
            raise FitStop(f"inconsistent cell metadata: {row.cell}") from exc
        founder = str(row.founder) if pd.notna(row.founder) else ""
        if (founder, row.generation) != parsed or meta.get(row.cell, parsed) != parsed:
            raise FitStop(f"inconsistent cell metadata: {row.cell}")
        meta[row.cell] = parsed

    tables = prepare_train_tables(traj, cells_df, events, list(train_embryos), frame="fixed",
                                  mode="B2", drop_descendants=None, dt_min=DT_MIN)
    gen = L2Generator()
    gen.fit(tables, {}, "B2", "fixed")
    mid, p10, p50 = radius_tables(nearest_samples(traj))
    widths = median_widths({e: axis_half_widths(t0_by_embryo[e]) for e in train_embryos}, excluded=())
    if widths.shape != (3,) or not np.isfinite(widths).all() or np.any(widths <= 0):
        raise FitStop("training envelope half widths must be finite and positive")
    if set(traj.embryo) != set(train_embryos):
        raise FitStop("training embryo has no regression steps")

    def vel_of(name):
        return gen._get_vel(name, *_meta_or_parse(meta, name))

    Mw, bw, info = regression_system(traj, vel_of, mid, p50)
    sol = solve_stiffness(Mw, bw)
    k_rep, k_adh = sol["used"]
    return SharedFit(train_embryos, gen, meta, mid, p10, p50, widths, float(k_rep), float(k_adh), {**sol, **info})


def lookup_meta(fit, name) -> tuple[str, int]:
    return _meta_or_parse(fit.meta, name)


def velocity(fit, name) -> np.ndarray:
    return fit.gen._get_vel(name, *lookup_meta(fit, name))


def velocity_level(fit, name) -> str:
    founder, generation = lookup_meta(fit, name)
    if name in fit.gen.cell_vel:
        return "cell"
    if (founder, generation) in fit.gen.fg_vel:
        return "founder_generation"
    if generation in fit.gen.gen_vel:
        return "generation"
    return "global"


def division_level(fit, mother, letter_axis) -> str:
    founder, generation = lookup_meta(fit, mother)
    if mother in fit.gen.mother_params:
        return "mother"
    p_fga = fit.gen.fga_div_params.get((founder, generation, letter_axis))
    if p_fga is not None and p_fga["n"] >= MIN_SAMPLES_CELL_L2:
        return "founder_generation_axis"
    if (founder, generation) in fit.gen.fg_div_params:
        return "founder_generation"
    if p_fga is not None:
        return "founder_generation_axis_small"
    if generation in fit.gen.gen_div_params:
        return "generation"
    return "global"


def check_state(pos: np.ndarray, half_widths: np.ndarray, where: str) -> None:
    if not np.isfinite(pos).all():
        raise Divergence(where, "nonfinite")
    if np.any(normalized_radius(pos, half_widths) > SHELL_MAX):
        raise Divergence(where, "shell")


@dataclass
class State:
    names: list[str]
    pos: np.ndarray
    newborn: set[frozenset[str]]
    substep: int


def _sister_indices(state: State) -> np.ndarray | None:
    if not state.newborn:
        return None
    index = {name: i for i, name in enumerate(state.names)}
    return np.array(sorted(tuple(sorted(index[name] for name in pair)) for pair in state.newborn), dtype=np.int64)


class Propagator:
    def __init__(self, fit: SharedFit, arm: str, interact: bool = True):
        if arm not in ARMS:
            raise ValueError(f"unknown arm: {arm}")
        self.fit = fit
        self.arm = arm
        self.c_arm = float(arm == "P" and interact)
        self.h = DT_MIN / N_SUB

    def start(self, names: list[str], pos: np.ndarray) -> State:
        order = sorted(range(len(names)), key=names.__getitem__)
        state = State([names[i] for i in order], np.asarray(pos, dtype=np.float64)[order], set(), 0)
        state.pos += 0.0
        check_state(state.pos, self.fit.half_widths, "init")
        return state

    def substeps(self, state: State, t_next: float, n: int) -> None:
        v = np.array([velocity(self.fit, name) for name in state.names])
        for _ in range(n):
            state.pos = state.pos + self.h * v
            check_state(state.pos, self.fit.half_widths, "free")
            if self.arm == "P":
                r = radius_at(self.fit.mid, self.fit.p50, t_next)
                disp = substep_displacement(state.pos, r, self.fit.k_rep, self.fit.k_adh,
                                            self.h, _sister_indices(state))
            else:
                disp = np.zeros_like(state.pos)
            state.pos = state.pos + self.c_arm * disp
            state.pos += 0.0
            check_state(state.pos, self.fit.half_widths, "interact")
            state.substep += 1

    def divide(self, state: State, batch: list[tuple[str, str, str, str]],
               embryo: str, frame: int, traj_id: int) -> None:
        before = dict(zip(state.names, state.pos, strict=True))
        mothers = [mother for mother, _, _, _ in batch]
        daughters = [d for _, d1, d2, _ in batch for d in (d1, d2)]
        if len(set(mothers)) != len(mothers) or not set(mothers) <= before.keys():
            raise ValueError("duplicate or missing mother in division batch")
        if len(set(daughters)) != len(daughters) or set(daughters) & before.keys():
            raise ValueError("duplicate or already present daughter in division batch")

        after = before.copy()
        newborn = set()
        for mother, d1, d2, letter_axis in sorted(batch):
            params = self.fit.gen._get_div_params(mother, *lookup_meta(self.fit, mother), letter_axis)
            u = sample_vmf_3d(params["mu"], params["kappa"], event_rng(traj_id, embryo, frame, mother, "axis"))
            dists = params["dists"]
            d = float(dists[int(event_rng(traj_id, embryo, frame, mother, "dist").integers(0, len(dists)))])
            sign = 1.0 if _positive_daughter_is_d1(d1, d2, letter_axis) else -1.0
            mid = before[mother] + params["mid_offset"]
            v_m = velocity(self.fit, mother)
            for daughter, side in ((d1, sign), (d2, -sign)):
                after[daughter] = mid + side * 0.5 * d * u - 0.5 * DT_MIN * (v_m + velocity(self.fit, daughter))
            del after[mother]
            newborn.add(frozenset((d1, d2)))

        state.names = sorted(after)
        state.pos = np.array([after[name] for name in state.names], dtype=np.float64)
        state.newborn.update(newborn)
        state.pos += 0.0
        check_state(state.pos, self.fit.half_widths, "divide")

    def finish_step(self, state: State, t_next: float) -> None:
        if self.arm == "S":
            center = state.pos.mean(axis=0)
            out, _ = apply_exclusion(state.pos - center, t_next, ExclusionParams(self.fit.mid, self.fit.p10),
                                     _sister_indices(state))
            state.pos = out + center
            state.pos += 0.0
            check_state(state.pos, self.fit.half_widths, "project")
        state.newborn.clear()
        state.substep = 0
