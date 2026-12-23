"""Combine the causal L0 short-range kernel and whole-embryo linear field."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from embryo4d.baselines.base import B2TestInputs, SAMPLE_COLUMNS
from embryo4d.baselines.l0_causal import L0CausalGenerator
from embryo4d.baselines.l0_corr import (
    DIRECTION_MIN_NORM,
    KERNEL_JITTER,
    XYZ,
    _empirical_moments,
    _kernel,
    _lookup,
    _project_moments,
    _stage_scale,
    estimate_corr_params,
    lookup_query,
    query_share,
)
from embryo4d.eval.constants import STAGES_MIN, select_eval_frames

SHARE_CAP = 0.90
LAMBDA_GRID = np.arange(21) / 20
JOINT_STEP = 50
NEAR_UM = 8.0
MIN_DIRECTION_CELLS = 12


class L0MixGenerator(L0CausalGenerator):
    def __init__(self, mode: str, fixed_params: dict | None = None, audit: list | None = None):
        if mode not in {"mix", "joint"}:
            raise ValueError(f"unknown mix mode: {mode!r}")
        super().__init__(deterministic_mean=False, audit=audit)
        self.mix_mode = mode
        self.fixed_params = fixed_params

    def fit(self, train_tables, registration, mode, frame) -> None:
        super().fit(train_tables, registration, mode, frame)
        base, diagnostics = {}, {}
        if self.fixed_params is None:
            kernel, _ = estimate_corr_params(self, train_tables, "kernel")
            linear, _ = estimate_corr_params(self, train_tables, "linear")
            a, ell, b = kernel["share"], kernel["ell"], linear["share"]
            base = {"a": a, "ell": ell, "b": b}
            params, diagnostics = estimate_mix_params(self, train_tables, a, ell, b, self.mix_mode)
        else:
            params = self.fixed_params
        alpha, beta, ell = params["alpha"], params["beta"], params["ell"]
        if set(alpha) != set(STAGES_MIN) or set(beta) != set(STAGES_MIN):
            raise ValueError("alpha and beta keys must match STAGES_MIN")
        for stage in STAGES_MIN:
            if not (0 <= alpha[stage] and 0 <= beta[stage] and alpha[stage] + beta[stage] <= SHARE_CAP + 1e-12):
                raise ValueError(f"invalid alpha or beta share at stage {stage}")
        if ell is None and any(value > 0 for value in alpha.values()):
            raise ValueError("ell is required with a positive alpha")
        self.mix_params = {"alpha": dict(alpha), "beta": dict(beta), "ell": ell}
        if self.audit is not None:
            self.audit.append({
                "event": "mix_fit", "mode": self.mix_mode, "mix_params": self.mix_params,
                "base": base, "diagnostics": diagnostics,
            })

    def sample(self, test_inputs: B2TestInputs, M: int, seeds: list[int]) -> pd.DataFrame:
        if not isinstance(test_inputs, B2TestInputs):
            raise TypeError("L0Generator requires B2TestInputs (mode='B2')")
        if len(seeds) != int(M):
            raise ValueError(f"Expected {M} seeds, got {len(seeds)}")
        if self.audit is not None:
            self.audit.append({
                "event": "sample", "embryo": test_inputs.embryo,
                "n_queries": sum(len(active) for _, _, _, active in test_inputs.eval_schedule),
                "n_t0_queries": sum(
                    c in test_inputs.t0_state for _, _, _, active in test_inputs.eval_schedule for c in active
                ),
            })
        inputs = self.causal_inputs(test_inputs)
        all_eval_cells = sorted({c for _, _, _, active in inputs.eval_schedule for c in active})
        known = [c for c in all_eval_cells if c in self.cell_mu]
        known_index = {c: i for i, c in enumerate(known)}
        cached_params = {}
        for _, _, time, active in inputs.eval_schedule:
            for cell in active:
                cached_params[time, cell] = lookup_query(self, inputs, time, cell)
        queries = [
            (time, active, query_share(self.mix_params["alpha"], stage, time),
             query_share(self.mix_params["beta"], stage, time))
            for stage, _, time, active in inputs.eval_schedule
        ]

        need_kernel = any(value > 0 for value in self.mix_params["alpha"].values()) and bool(known)
        need_linear = any(value > 0 for value in self.mix_params["beta"].values())
        if need_kernel:
            reference = np.array([self.cell_mu[c][5] for c in known])
            kernel = _kernel(cdist(reference, reference), self.mix_params["ell"])
            kernel_factor = np.linalg.cholesky(kernel + KERNEL_JITTER * np.eye(len(known)))
            kernel_factor /= np.sqrt(1.0 + KERNEL_JITTER)
        directions = {}
        if need_linear:
            for key, (mu, _) in cached_params.items():
                if key[1] in known_index:
                    norm = np.linalg.norm(mu)
                    if norm >= DIRECTION_MIN_NORM:
                        directions[key] = mu / norm
        # Query weights are reused across samples. Compute the single-component
        # weights separately to preserve the frozen endpoint arithmetic.
        weighted_queries = [
            (time, active, alpha, beta, np.sqrt(1 - alpha), np.sqrt(alpha),
             np.sqrt(1 - beta), np.sqrt(beta), np.sqrt(max(0.0, 1 - alpha - beta)))
            for time, active, alpha, beta in queries
        ]

        rows = []
        for m in range(int(M)):
            rng = np.random.default_rng(int(seeds[m]))
            eps = {c: rng.standard_normal(3) for c in all_eval_cells}
            if need_kernel or need_linear:
                rng_u = np.random.default_rng(np.random.SeedSequence([int(seeds[m]), 0xC044]))
                if need_kernel:
                    shared = kernel_factor @ rng_u.standard_normal((len(known), 3))
                if need_linear:
                    field = rng_u.standard_normal((3, 3))
            for time, active, alpha, beta, independent_k, weight_k, independent_l, weight_l, independent_both in weighted_queries:
                for cell in active:
                    key = (time, cell)
                    mu, chol = cached_params[key]
                    use_k = alpha != 0.0 and need_kernel and cell in known_index
                    use_l = beta != 0.0 and key in directions
                    z = eps[cell]
                    if use_k and use_l:
                        z = (independent_both * z + weight_k * shared[known_index[cell]]
                             + weight_l * (field @ directions[key]))
                    elif use_k:
                        z = independent_k * z + weight_k * shared[known_index[cell]]
                    elif use_l:
                        z = independent_l * z + weight_l * (field @ directions[key])
                    pos = mu + chol @ z
                    rows.append((m, cell, float(time), float(pos[0]), float(pos[1]), float(pos[2])))
        return pd.DataFrame(rows, columns=list(SAMPLE_COLUMNS))


@dataclass
class _MixUnit:
    chols: np.ndarray
    distances: np.ndarray
    directions: np.ndarray
    valid: np.ndarray
    empirical: np.ndarray | None


def _collect_mix_units(gen, train_tables):
    """Use the kernel roster and retain direction validity for each cell.

    Mirroring collection here is a task-specific choice to keep the frozen
    l0_corr file intact. Ordinarily both estimators would share the collector.
    """
    traj = train_tables.trajectories
    frames = select_eval_frames(traj, stages=STAGES_MIN)
    nonnegative = traj.loc[traj["t_min"] >= 0.0]
    t0_cells = set()
    for embryo, group in nonnegative.groupby("embryo", sort=True):
        near_zero = np.isclose(group["t_min"], 0.0, rtol=0.0, atol=1e-12)
        t0_frames = sorted(group.loc[near_zero, "frame"].unique())
        if len(t0_frames) != 1:
            raise ValueError(f"{embryo}: expected one t0 frame, found {t0_frames}")
        t0_cells.update((str(embryo), str(c)) for c in group.loc[group["frame"] == t0_frames[0], "cell"])

    metadata = {(str(r.embryo), str(r.cell)): r for r in train_tables.cells.itertuples(index=False)}
    selected = traj.merge(frames[["embryo", "frame", "stage_min"]], on=["embryo", "frame"], how="inner")
    selected = selected.sort_values(["embryo", "stage_min", "cell"])
    groups = {key: group for key, group in selected.groupby(["embryo", "stage_min"], sort=False)}
    result = {stage: [] for stage in STAGES_MIN}
    fallback_count = gen.n_unseen_fallbacks
    for embryo, stage, time in frames[["embryo", "stage_min", "t_min"]].itertuples(index=False, name=None):
        references, directions, valid, chols, residuals = [], [], [], [], []
        group = groups.get((embryo, stage))
        if group is not None:
            for row in group.itertuples(index=False):
                cell = str(row.cell)
                key = (embryo, cell)
                if cell not in gen.cell_mu or key not in metadata:
                    continue
                meta = metadata[key]
                birth = gen.t0_birth.get(cell, 0.0) if key in t0_cells else meta.birth_t_min
                if pd.isna(birth) or not np.isfinite(birth):
                    continue
                founder = str(meta.founder) if pd.notna(meta.founder) else ""
                mu, chol = _lookup(gen, cell, time, birth, np.nan, founder, int(meta.generation))
                norm = np.linalg.norm(mu)
                valid.append(norm >= DIRECTION_MIN_NORM)
                directions.append(mu / norm if valid[-1] else np.zeros(3))
                references.append(gen.cell_mu[cell][5])
                chols.append(chol)
                residuals.append(np.array([getattr(row, axis) for axis in XYZ]) - mu)
        chol = np.asarray(chols).reshape(-1, 3, 3)
        reference = np.asarray(references).reshape(-1, 3)
        empirical = _empirical_moments(chol, np.asarray(residuals)) if len(chol) >= 3 else None
        result[stage].append(_MixUnit(
            chol, cdist(reference, reference), np.asarray(directions).reshape(-1, 3),
            np.asarray(valid, dtype=bool), empirical,
        ))
    assert gen.n_unseen_fallbacks == fallback_count
    return result


@dataclass
class _StageObjective:
    obs: np.ndarray
    near: np.ndarray
    zero: np.ndarray
    kernel_step: np.ndarray
    linear_step: np.ndarray
    scales: np.ndarray

    def prediction(self, alpha, beta):
        w0, wk, wl = self.scales
        return (self.zero + alpha * self.kernel_step + beta * self.linear_step) / (w0 + alpha * wk + beta * wl)

    def loss(self, alpha, beta):
        return float(np.mean((self.obs - self.prediction(alpha, beta))**2))

    def losses(self, candidates):
        # As in the frozen estimator, expand the sum of squares of
        # obs * w - M so grid fitting scales with pairs plus candidates.
        residuals = np.vstack((
            self.obs * self.scales[0] - self.zero,
            self.obs * self.scales[1] - self.kernel_step,
            self.obs * self.scales[2] - self.linear_step,
        ))
        gram = residuals @ residuals.T / len(self.obs)
        weights = np.column_stack((np.ones(len(candidates)), np.asarray(candidates)))
        return np.einsum("ij,jk,ik->i", weights, gram, weights) / (weights @ self.scales)**2

    def describe(self, alpha, beta):
        model = self.prediction(alpha, beta)
        squared = (self.obs - model)**2
        return {
            "alpha": alpha, "beta": beta,
            "loss": float(squared.mean()),
            "loss_near": float(squared[self.near].mean()) if self.near.any() else None,
            "loss_far": float(squared[~self.near].mean()) if not self.near.all() else None,
            "n_pairs": len(self.obs), "n_near": int(self.near.sum()),
            "near_fit": {
                "empirical": float(self.obs[self.near].mean()), "model": float(model[self.near].mean()),
            } if self.near.any() else None,
        }


def _stage_objective(units, scale, ell):
    zero, kernel, linear = [], [], []
    indices = [np.triu_indices(len(u.chols), k=1) for u in units]
    for unit in units:
        eye = np.eye(len(unit.chols))
        ck = (_kernel(unit.distances, ell) + KERNEL_JITTER * eye) / (1.0 + KERNEL_JITTER)
        cl = unit.directions @ unit.directions.T
        np.fill_diagonal(cl, 1.0)
        zero.append(_project_moments(unit.chols, eye))
        kernel.append(_project_moments(unit.chols, ck))
        linear.append(_project_moments(unit.chols, cl))

    def flatten(matrices):
        return np.concatenate([matrix[idx] for matrix, idx in zip(matrices, indices, strict=True)])

    w0, wk, wl = map(_stage_scale, (zero, kernel, linear))
    m0 = flatten(zero)
    return _StageObjective(
        flatten([u.empirical for u in units]) / scale,
        flatten([u.distances for u in units]) < NEAR_UM,
        m0, flatten(kernel) - m0, flatten(linear) - m0, np.array([w0, wk - w0, wl - w0]),
    )


def _select_joint(candidates, losses):
    order = sorted(range(len(candidates)), key=lambda i: candidates[i][::-1])
    return candidates[order[int(np.argmin(np.asarray(losses)[order]))]]


def _fit_joint(objective, force_zero):
    cap = round(SHARE_CAP * JOINT_STEP)
    grid = [(i, j) for j in range(1 if force_zero else cap + 1) for i in range(cap + 1 - j)]
    candidates = [(i / JOINT_STEP, j / JOINT_STEP) for i, j in grid]
    losses = objective.losses(candidates)
    pair = _select_joint(candidates, losses)
    best = candidates.index(pair)
    i, j = grid[best]
    by_grid = dict(zip(grid, losses, strict=True))
    gaps = [by_grid[neighbor] - losses[best]
            for neighbor in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1))
            if neighbor in by_grid]
    return pair, float(min(gaps)) if gaps else None


def estimate_mix_params(gen, train_tables, a, ell, b, mode):
    """Fit mixture shares from the supplied training tables."""
    if mode not in {"joint", "mix"}:
        raise ValueError(f"unknown mix mode: {mode!r}")
    objectives, skipped, forced, pair_counts = {}, {}, [], {}
    for stage, units in _collect_mix_units(gen, train_tables).items():
        eligible = [unit for unit in units if unit.empirical is not None]
        pair_counts[stage] = sum(len(u.chols) * (len(u.chols) - 1) // 2 for u in eligible)
        if not pair_counts[stage]:
            skipped[stage] = "no eligible pairs"
            continue
        scale = _stage_scale([unit.empirical for unit in eligible])
        if scale == 0.0 or not np.isfinite(scale):
            skipped[stage] = "zero or nonfinite empirical scale"
            continue
        if min(int(unit.valid.sum()) for unit in units) < MIN_DIRECTION_CELLS:
            forced.append(stage)
        objectives[stage] = _stage_objective(eligible, scale, ell)

    def mix_pair(stage, fraction):
        return ((1 - fraction) * a[stage], fraction * b[stage]) if b[stage] > 0 else (a[stage], 0.0)

    params = {"alpha": {}, "beta": {}, "ell": ell}
    diagnostics = {
        "mode": mode, "skipped_stages": skipped, "beta_forced_zero": forced, "stages": {},
        "kernel_only_loss": 0.0,
    }
    if mode == "mix":
        by_lambda = np.zeros(len(LAMBDA_GRID))
        for stage, objective in objectives.items():
            by_lambda += [objective.loss(*mix_pair(stage, value)) for value in LAMBDA_GRID]
        fraction = float(LAMBDA_GRID[int(np.argmin(by_lambda))])
        diagnostics.update({"lambda": fraction, "loss_by_lambda": by_lambda.tolist()})

    kernel_near, total_loss = {}, 0.0
    for stage in STAGES_MIN:
        objective = objectives.get(stage)
        gap = None
        if mode == "mix":
            alpha, beta = mix_pair(stage, fraction)
        elif objective is None:
            alpha, beta = 0.0, 0.0
        else:
            (alpha, beta), gap = _fit_joint(objective, stage in forced)
        params["alpha"][stage], params["beta"][stage] = alpha, beta
        if objective is None:
            details = {
                "alpha": alpha, "beta": beta, "loss": None, "loss_near": None, "loss_far": None,
                "n_pairs": pair_counts[stage], "n_near": 0, "near_fit": None,
            }
            kernel_near[stage] = None
        else:
            details = objective.describe(alpha, beta)
            total_loss += details["loss"]
            kernel_details = objective.describe(a[stage], 0.0)
            diagnostics["kernel_only_loss"] += kernel_details["loss"]
            kernel_near[stage] = kernel_details["loss_near"]
        if mode == "joint":
            details["neighbor_gap"] = gap
        diagnostics["stages"][stage] = details
    diagnostics["total_loss"] = total_loss
    diagnostics["kernel_only_loss_near"] = kernel_near
    return params, diagnostics
