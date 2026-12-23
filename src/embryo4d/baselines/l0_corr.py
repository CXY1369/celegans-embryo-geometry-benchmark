"""Train-only moment fitting and correlated sampling for the causal L0 lookup."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from embryo4d.baselines.base import B2TestInputs, SAMPLE_COLUMNS
from embryo4d.baselines.l0 import resolve_phase
from embryo4d.baselines.l0_causal import L0CausalGenerator
from embryo4d.eval.constants import FRAME_TOL_MIN, STAGES_MIN, select_eval_frames

KERNEL_JITTER = 1e-10
DIRECTION_MIN_NORM = 1e-9
SHARE_GRID = np.arange(91) / 100
LENGTH_GRID = (8, 12, 16, 24, 32, 48, 64, 96)
XYZ = ["ap", "lr", "dv"]


def query_share(shares, stage_min, t_eval, stages=STAGES_MIN):
    if stage_min is not None:
        return shares[stage_min]
    return float(np.interp(t_eval, stages, [shares[stage] for stage in stages]))


def _lookup(gen, cell, time, birth, division, founder, generation):
    phase = resolve_phase(
        time, birth, division, cell, founder, generation,
        gen.cell_km, gen.fg_km, gen.cell_obs_dur, gen.gen_obs_dur, gen.dt_min,
    )
    return gen._lookup_mu_chol_at_phi(cell, phase, founder, generation)


def lookup_query(gen, inputs, time, cell):
    """Look up a scheduled cell after the caller has applied causal_inputs."""
    ls = inputs.cell_lifespans[cell]
    return _lookup(gen, cell, time, ls["birth_t_min"], ls["div_t_min"], ls["founder"], ls["generation"])


def _kernel(distances, ell):
    return np.exp(-distances / ell)


class L0CorrGenerator(L0CausalGenerator):
    def __init__(
        self, structure: str, inflate: bool = False, fixed_params: dict | None = None, audit: list | None = None,
        *, stages=STAGES_MIN, tol_min=FRAME_TOL_MIN,
    ) -> None:
        if structure not in {"none", "kernel", "linear"}:
            raise ValueError(f"unknown correlation structure: {structure!r}")
        super().__init__(deterministic_mean=False, audit=audit)
        self.structure = structure
        self.inflate = inflate
        self.fixed_params = fixed_params
        self.stages = tuple(stages)
        self.tol_min = tol_min

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        if state.get("tol_min") == FRAME_TOL_MIN:
            # Preserve the serialized payload of default fits.
            state.pop("tol_min")
        return state

    def __setstate__(self, state) -> None:
        self.__dict__.update(state)
        # Previously frozen fits may predate configurable stages or tolerance.
        self.__dict__.setdefault("stages", STAGES_MIN)
        self.__dict__.setdefault("tol_min", FRAME_TOL_MIN)

    def fit(self, train_tables, registration, mode, frame) -> None:
        super().fit(train_tables, registration, mode, frame)
        diagnostics = {}
        if self.structure == "none":
            params = {"share": dict.fromkeys(self.stages, 0.0), "ell": None}
        elif self.fixed_params is not None:
            params = self.fixed_params
        else:
            params, diagnostics = estimate_corr_params(
                self, train_tables, self.structure, stages=self.stages, tol_min=self.tol_min,
            )
        if set(params["share"]) != set(self.stages):
            raise ValueError("corr_params share keys must match configured stages (STAGES_MIN by default)")
        self.corr_params = {"share": dict(params["share"]), "ell": params["ell"]}
        if self.audit is not None:
            self.audit.append({
                "event": "corr_fit", "structure": self.structure, "inflate": self.inflate,
                "corr_params": self.corr_params, "diagnostics": diagnostics,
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
            (time, active, query_share(self.corr_params["share"], stage, time, stages=self.stages))
            for stage, _, time, active in inputs.eval_schedule
        ]

        kernel_factor = None
        if self.structure == "kernel" and known:
            reference = np.array([self.cell_mu[c][5] for c in known])
            kernel = _kernel(cdist(reference, reference), self.corr_params["ell"])
            kernel_factor = np.linalg.cholesky(kernel + KERNEL_JITTER * np.eye(len(known)))
            kernel_factor /= np.sqrt(1.0 + KERNEL_JITTER)
        directions = {}
        if self.structure == "linear":
            for key, (mu, _) in cached_params.items():
                if key[1] in known_index:
                    norm = np.linalg.norm(mu)
                    if norm >= DIRECTION_MIN_NORM:
                        directions[key] = mu / norm
        inflation = {
            c: np.sqrt(1 + 1 / self.cell_n[c])
            for c in all_eval_cells if self.inflate and self.cell_n.get(c, 0) >= 1
        }

        rows = []
        for m in range(int(M)):
            rng = np.random.default_rng(int(seeds[m]))
            eps = {c: rng.standard_normal(3) for c in all_eval_cells}
            if self.structure != "none":
                rng_u = np.random.default_rng(np.random.SeedSequence([int(seeds[m]), 0xC044]))
                if kernel_factor is not None:
                    shared = kernel_factor @ rng_u.standard_normal((len(known), 3))
                elif self.structure == "linear":
                    field = rng_u.standard_normal((3, 3))
            for time, active, share in queries:
                if share != 0.0:
                    independent_weight, shared_weight = np.sqrt(1 - share), np.sqrt(share)
                for cell in active:
                    mu, chol = cached_params[time, cell]
                    z = eps[cell]
                    if share != 0.0:
                        if kernel_factor is not None and cell in known_index:
                            z = independent_weight * z + shared_weight * shared[known_index[cell]]
                        elif (time, cell) in directions:
                            z = independent_weight * z + shared_weight * (field @ directions[time, cell])
                    if cell in inflation:
                        pos = mu + inflation[cell] * (chol @ z)
                    else:
                        pos = mu + chol @ z
                    rows.append((m, cell, float(time), float(pos[0]), float(pos[1]), float(pos[2])))
        return pd.DataFrame(rows, columns=list(SAMPLE_COLUMNS))


@dataclass
class _StageUnit:
    chols: np.ndarray
    distances: np.ndarray
    directions: np.ndarray | None
    empirical: np.ndarray | None


def _empirical_moments(chols, residuals):
    centered = residuals - residuals.mean(axis=0)
    white = np.linalg.solve(chols, centered[..., None])[..., 0]
    return (white @ white.T) / 3


def _collect_stage_units(gen, train_tables, structure, stages=STAGES_MIN, tol_min=FRAME_TOL_MIN):
    traj = train_tables.trajectories
    frames = select_eval_frames(traj, stages=stages, tol_min=tol_min)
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
    result = {stage: [] for stage in stages}
    fallback_count = gen.n_unseen_fallbacks
    for embryo, stage, time in frames[["embryo", "stage_min", "t_min"]].itertuples(index=False, name=None):
        references, directions, chols, residuals = [], [], [], []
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
                if structure == "linear":
                    norm = np.linalg.norm(mu)
                    if norm < DIRECTION_MIN_NORM:
                        continue
                    directions.append(mu / norm)
                references.append(gen.cell_mu[cell][5])
                chols.append(chol)
                residuals.append(np.array([row.ap, row.lr, row.dv]) - mu)
        chol = np.asarray(chols).reshape(-1, 3, 3)
        reference = np.asarray(references).reshape(-1, 3)
        empirical = _empirical_moments(chol, np.asarray(residuals)) if len(chol) >= 3 else None
        result[stage].append(_StageUnit(
            chol, cdist(reference, reference), np.array(directions) if structure == "linear" else None, empirical,
        ))
    assert gen.n_unseen_fallbacks == fallback_count
    return result


def _project_moments(chols, covariance):
    """Trace the blocks of D⁻¹ (H⊗I) D (C⊗I) Dᵀ (H⊗I) D⁻ᵀ."""
    n = len(chols)
    blocks = chols[:, None] @ chols[None, :].swapaxes(-1, -2)
    blocks *= covariance[..., None, None]
    blocks -= blocks.mean(axis=0, keepdims=True)
    blocks -= blocks.mean(axis=1, keepdims=True)

    def solve_left(values):
        # Each L has one factorization and a 3×(3n) right-hand side.
        rhs = values.swapaxes(1, 2).reshape(n, 3, 3 * n)
        return np.linalg.solve(chols, rhs).reshape(n, 3, n, 3).swapaxes(1, 2)

    left = solve_left(blocks)
    both = solve_left(left.transpose(1, 0, 3, 2)).transpose(1, 0, 3, 2)
    return np.trace(both, axis1=2, axis2=3) / 3


def _stage_scale(moments):
    return sum(float(np.trace(matrix)) for matrix in moments) / sum(len(matrix) for matrix in moments)


def _fit_stage(units, empirical_scale, structure, lengths, force_zero):
    model_zero = [_project_moments(u.chols, np.eye(len(u.chols))) for u in units]
    scale_zero = _stage_scale(model_zero)
    indices = [np.triu_indices(len(u.chols), k=1) for u in units]
    near = np.concatenate([u.distances[idx] < 8.0 for u, idx in zip(units, indices, strict=True)])
    observed = np.concatenate([u.empirical[idx] for u, idx in zip(units, indices, strict=True)]) / empirical_scale
    zero = np.concatenate([matrix[idx] for matrix, idx in zip(model_zero, indices, strict=True)])
    near_count = int(near.sum())
    empirical_near = float(observed[near].mean()) if near_count else None
    residual_zero = observed * scale_zero - zero
    squared_zero = np.einsum("i,i->", residual_zero, residual_zero)
    fitted = {}
    for ell in lengths:
        if force_zero:
            fitted[ell] = (
                0.0, 0.0, {"empirical": empirical_near, "model": float(zero[near].mean() / scale_zero),
                           "n_pairs": near_count} if near_count else None,
            )
            continue
        endpoints = []
        for unit in units:
            if structure == "kernel":
                covariance = (_kernel(unit.distances, ell) + KERNEL_JITTER * np.eye(len(unit.chols)))
                covariance /= 1.0 + KERNEL_JITTER
            else:
                covariance = unit.directions @ unit.directions.T
            endpoints.append(_project_moments(unit.chols, covariance))
        scale_step = _stage_scale(endpoints) - scale_zero
        step = np.concatenate([m[idx] for m, idx in zip(endpoints, indices, strict=True)]) - zero
        scales = scale_zero + SHARE_GRID * scale_step
        residual_step = observed * scale_step - step
        # Expand the per-pair squared error after multiplying by w(a).
        # This evaluates the same normalized objective for all 91 shares
        # without allocating a grid-by-pairs array.
        cross = np.einsum("i,i->", residual_zero, residual_step)
        squared_step = np.einsum("i,i->", residual_step, residual_step)
        losses = (squared_zero + 2 * SHARE_GRID * cross + SHARE_GRID**2 * squared_step) / scales**2
        best = int(np.argmin(losses))
        share = float(SHARE_GRID[best])
        residual = observed - (zero + share * step) / scales[best]
        diagnostics = None
        if near_count:
            diagnostics = {
                "empirical": empirical_near,
                "model": float((zero[near] + share * step[near]).mean() / scales[best]),
                "n_pairs": near_count,
            }
        fitted[ell] = (share, float(np.mean(residual**2)), diagnostics)
    return fitted


def estimate_corr_params(gen, train_tables, structure, stages=STAGES_MIN, tol_min=FRAME_TOL_MIN):
    """Estimate shares (and the kernel length) using only the supplied training split."""
    lengths = LENGTH_GRID if structure == "kernel" else (None,)
    stage_units = _collect_stage_units(gen, train_tables, structure, stages=stages, tol_min=tol_min)
    stages_by_length = {ell: {} for ell in lengths}
    loss_by_length = dict.fromkeys(lengths, 0.0)
    reasons, pairs, counts = {}, {}, {}
    for stage, units in stage_units.items():
        eligible = [unit for unit in units if unit.empirical is not None]
        counts[stage] = len(eligible)
        pairs[stage] = sum(len(u.chols) * (len(u.chols) - 1) // 2 for u in eligible)
        if not pairs[stage]:
            reasons[stage] = "no eligible pairs"
            continue
        scale = _stage_scale([unit.empirical for unit in eligible])
        if not np.isfinite(scale) or scale == 0.0:
            reasons[stage] = "zero or nonfinite empirical scale"
            continue
        force_zero = structure == "linear" and min(len(unit.chols) for unit in units) < 12
        if force_zero:
            reasons[stage] = "minimum eligible cell count < 12"
        for ell, (share, loss, near) in _fit_stage(eligible, scale, structure, lengths, force_zero).items():
            stages_by_length[ell][stage] = (share, near)
            if not force_zero:
                loss_by_length[ell] += loss

    ell = min(lengths, key=loss_by_length.__getitem__)
    selected = stages_by_length[ell]
    share = {s: selected.get(s, (0.0, None))[0] for s in stages}
    diagnostics = {
        "share_by_stage": share,
        "zero_reason_by_stage": reasons,
        "n_pairs_by_stage": pairs,
        "n_units_by_stage": counts,
        "share_at_bound": [s for s, value in share.items() if value in (0.0, 0.9)],
        "ell_at_bound": ell in (LENGTH_GRID[0], LENGTH_GRID[-1]),
        "near_fit_by_stage": {s: selected.get(s, (0.0, None))[1] for s in stages},
    }
    if structure == "kernel":
        diagnostics["loss_by_ell"] = loss_by_length
    return {"share": share, "ell": float(ell) if ell is not None else None}, diagnostics
