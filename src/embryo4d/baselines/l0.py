"""T5 #1 & #6: L0 Lookup baseline (centered & fixed) and L0_mean deterministic negative control."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from embryo4d.audit.km import compute_training_km_cycles
from embryo4d.baselines.base import B2TestInputs, BaseGenerator, SAMPLE_COLUMNS, TestInputs, TrainTables
from embryo4d.events.lineage import parse_cell_name

PHI_GRID: np.ndarray = np.linspace(0.0, 1.0, 11)  # 0.0, 0.1, ..., 1.0
MIN_SAMPLES_FULL_COV: int = 5


def resolve_phase(
    t_min: float | np.ndarray,
    birth_t: float,
    div_t: float,
    cell: str,
    founder: str,
    generation: int,
    cell_km: dict[str, float],
    fg_km: dict[tuple[str, int], float],
    cell_obs_dur: dict[str, float],
    gen_obs_dur: dict[int, float],
    dt_min: float = 1.390,
) -> float | np.ndarray:
    """Compute cell-cycle phase `phi = clip((t - birth) / (div - birth), 0, 1)` per T5 #1.

    - If both `birth_t` and `div_t` are observed (finite, div_t > birth_t): use exact `div_t - birth_t`.
    - If `div_t` is unobserved: estimate duration from training KM median cycle (`cell_km` -> `fg_km` ->
      `cell_obs_dur` -> `gen_obs_dur` -> 30.0 min).
    - If `birth_t` is unobserved (initial 4-cell founders starting at frame 1) while `div_t` is known:
      estimate `birth_t = div_t - duration_est`.
    - Clip `phi` to `[0.0, 1.0]` (`phi > 1` -> `1.0`).
    """
    has_b = np.isfinite(birth_t)
    has_d = np.isfinite(div_t)

    if has_b and has_d and (div_t > birth_t + 1e-9):
        b_eff = float(birth_t)
        dur = float(div_t - birth_t)
    else:
        dur = float(
            cell_km.get(cell)
            or fg_km.get((founder, generation))
            or cell_obs_dur.get(cell)
            or gen_obs_dur.get(generation)
            or 30.0
        )
        dur = max(dur, float(dt_min))
        if has_b:
            b_eff = float(birth_t)
        elif has_d:
            b_eff = float(div_t) - dur
        else:
            b_eff = 0.0

    phi = (np.asarray(t_min, dtype=np.float64) - b_eff) / dur
    clipped = np.clip(phi, 0.0, 1.0)
    if np.ndim(t_min) == 0:
        return float(clipped)
    return clipped


def _safe_cholesky_3x3(cov: np.ndarray) -> np.ndarray:
    """Compute lower-triangular Cholesky factor of a 3x3 symmetric PSD matrix with minimal jitter if needed."""
    c = 0.5 * (cov + cov.T)
    evals, evecs = np.linalg.eigh(c)
    min_ev = float(np.min(evals))
    if min_ev < 1e-8:
        evals = np.maximum(evals, 1e-8)
        c = evecs @ np.diag(evals) @ evecs.T
        c = 0.5 * (c + c.T)
    return np.linalg.cholesky(c)


class L0Generator(BaseGenerator):
    """L0 phase-resampled lookup Gaussian baseline (B2), and L0_mean negative control (`deterministic_mean=True`)."""

    def __init__(self, deterministic_mean: bool = False) -> None:
        self.deterministic_mean = bool(deterministic_mean)
        self.name = "L0_mean" if self.deterministic_mean else "L0"
        self.mode: str = "B2"
        self.frame: str = "centered"
        self.dt_min: float = 1.390

        self.cell_km: dict[str, float] = {}
        self.fg_km: dict[tuple[str, int], float] = {}
        self.cell_obs_dur: dict[str, float] = {}
        self.gen_obs_dur: dict[int, float] = {}

        # Per-cell tables: cell -> (mu[11, 3], chol[11, 3, 3], n_train_embryos)
        self.cell_mu: dict[str, np.ndarray] = {}
        self.cell_chol: dict[str, np.ndarray] = {}
        self.cell_n: dict[str, int] = {}

        # Pooled isotropic variance fallback per (founder, generation) and per generation
        self.fg_iso_std: dict[tuple[str, int], float] = {}
        self.gen_iso_std: dict[int, float] = {}
        self.global_iso_std: float = 1.5

        # Fallback mean birth offset for rare n=0 unseen cells
        self.fg_letter_birth_offset: dict[tuple[str, int, str], np.ndarray] = {}
        self.gen_birth_offset: dict[int, np.ndarray] = {}
        self.n_unseen_fallbacks: int = 0

    def fit(
        self,
        train_tables: TrainTables,
        registration: dict[str, Any],
        mode: str,
        frame: str,
    ) -> None:
        self.mode = mode
        self.frame = frame
        self.dt_min = float(train_tables.dt_min)
        self.n_unseen_fallbacks = 0

        self.cell_km, self.fg_km, self.cell_obs_dur, self.gen_obs_dur = compute_training_km_cycles(
            cells_df=train_tables.cells,
            events_df=train_tables.events,
            last_frames=train_tables.last_frames,
            dt_min=self.dt_min,
            dt_by_embryo=train_tables.dt_by_embryo,
        )

        # Identify late_unconfirmed divisions so they are treated as censored in training phase calculation
        late_set = set(
            zip(
                train_tables.events.loc[train_tables.events["late_unconfirmed_2f"], "embryo"].astype(str),
                train_tables.events.loc[train_tables.events["late_unconfirmed_2f"], "mother"].astype(str),
            )
        )

        # Index cell metadata per (embryo, cell)
        cell_meta: dict[tuple[str, str], tuple[str, int, float, float]] = {}
        for r in train_tables.cells.itertuples(index=False):
            emb = str(r.embryo)
            c = str(r.cell)
            founder = str(r.founder) if pd.notna(r.founder) else ""
            gen = int(r.generation)
            bt = float(r.birth_t_min) if pd.notna(r.birth_t_min) else float("nan")
            dt = float(r.div_t_min) if (pd.notna(r.div_t_min) and (emb, c) not in late_set) else float("nan")
            cell_meta[(emb, c)] = (founder, gen, bt, dt)

        # Resample each training (embryo, cell) trajectory onto PHI_GRID = [0, 0.1, ..., 1.0]
        resampled_by_cell: dict[str, list[np.ndarray]] = {}
        cell_fg_info: dict[str, tuple[str, int]] = {}

        t_sorted = train_tables.trajectories.sort_values(["embryo", "cell", "frame"], kind="mergesort")
        for (emb, cell), grp in t_sorted.groupby(["embryo", "cell"], sort=False):
            key = (str(emb), str(cell))
            if key not in cell_meta:
                continue
            founder, gen, bt, dt = cell_meta[key]
            cell_fg_info[str(cell)] = (founder, gen)
            times = grp["t_min"].to_numpy(dtype=np.float64)
            xyz = grp[["ap", "lr", "dv"]].to_numpy(dtype=np.float64)
            phis = np.asarray(
                resolve_phase(
                    times, bt, dt, str(cell), founder, gen,
                    self.cell_km, self.fg_km, self.cell_obs_dur, self.gen_obs_dur, self.dt_min,
                ),
                dtype=np.float64,
            )
            # Handle duplicate phis (e.g. clamped at 1.0) by keeping sorted order for np.interp
            grid_xyz = np.empty((len(PHI_GRID), 3), dtype=np.float64)
            for ax in range(3):
                grid_xyz[:, ax] = np.interp(PHI_GRID, phis, xyz[:, ax])
            resampled_by_cell.setdefault(str(cell), []).append(grid_xyz)

        # First pass: compute per-cell means and accumulate squared residuals for pooled (founder, gen) isotropic variance
        fg_sq_res: dict[tuple[str, int], list[float]] = {}
        gen_sq_res: dict[int, list[float]] = {}
        all_sq_res: list[float] = []

        self.cell_mu = {}
        self.cell_n = {}
        stacked_by_cell: dict[str, np.ndarray] = {}
        for cell, arrs in resampled_by_cell.items():
            stack = np.stack(arrs, axis=0)  # (n_emb, 11, 3)
            stacked_by_cell[cell] = stack
            n_e = int(stack.shape[0])
            mu = stack.mean(axis=0)  # (11, 3)
            self.cell_mu[cell] = mu
            self.cell_n[cell] = n_e
            if n_e >= 2:
                # Per-axis unbiased variance pooled over phases
                res = stack - mu[None, :, :]  # (n_emb, 11, 3)
                # Sum of squared deviations normalized by (n_e - 1) * 3 * 11 -> single-axis variance
                var_1d = float(np.sum(res ** 2) / ((n_e - 1) * res.shape[1] * 3))
                fg = cell_fg_info[cell]
                fg_sq_res.setdefault(fg, []).append(var_1d)
                gen_sq_res.setdefault(fg[1], []).append(var_1d)
                all_sq_res.append(var_1d)

        self.fg_iso_std = {
            fg: float(np.sqrt(max(np.mean(vs), 1e-6))) for fg, vs in fg_sq_res.items()
        }
        self.gen_iso_std = {
            g: float(np.sqrt(max(np.mean(vs), 1e-6))) for g, vs in gen_sq_res.items()
        }
        self.global_iso_std = float(np.sqrt(max(np.mean(all_sq_res), 1e-6))) if all_sq_res else 1.5

        # Second pass: compute Cholesky factors (full 3x3 cov if n >= 5, else pooled isotropic variance)
        self.cell_chol = {}
        for cell, stack in stacked_by_cell.items():
            n_e = stack.shape[0]
            chols = np.empty((len(PHI_GRID), 3, 3), dtype=np.float64)
            if n_e >= MIN_SAMPLES_FULL_COV:
                for k in range(len(PHI_GRID)):
                    cov = np.cov(stack[:, k, :], rowvar=False, ddof=1)
                    chols[k] = _safe_cholesky_3x3(cov)
            else:
                fg = cell_fg_info[cell]
                std_iso = self.fg_iso_std.get(fg, self.gen_iso_std.get(fg[1], self.global_iso_std))
                eye_std = np.eye(3, dtype=np.float64) * std_iso
                for k in range(len(PHI_GRID)):
                    chols[k] = eye_std
            self.cell_chol[cell] = chols

        # Precompute fallback birth offsets for rare n=0 unseen cells
        self.fg_letter_birth_offset = {}
        self.gen_birth_offset = {}
        ev_ok = train_tables.events[~train_tables.events["late_unconfirmed_2f"]]
        off_by_fgl: dict[tuple[str, int, str], list[np.ndarray]] = {}
        off_by_g: dict[int, list[np.ndarray]] = {}
        for r in ev_ok.itertuples(index=False):
            m_pos = np.array([r.mother_end_ap, r.mother_end_lr, r.mother_end_dv], dtype=np.float64)
            for d_name, d_pos in (
                (str(r.daughter_1), np.array([r.d1_birth_ap, r.d1_birth_lr, r.d1_birth_dv], dtype=np.float64)),
                (str(r.daughter_2), np.array([r.d2_birth_ap, r.d2_birth_lr, r.d2_birth_dv], dtype=np.float64)),
            ):
                try:
                    info = parse_cell_name(d_name)
                    last_ch = d_name[-1] if info.birth_axis != "none" else "none"
                    off = d_pos - m_pos
                    off_by_fgl.setdefault((info.founder, info.generation, last_ch), []).append(off)
                    off_by_g.setdefault(info.generation, []).append(off)
                except ValueError:
                    pass
        self.fg_letter_birth_offset = {k: np.mean(v, axis=0) for k, v in off_by_fgl.items()}
        self.gen_birth_offset = {k: np.mean(v, axis=0) for k, v in off_by_g.items()}

    def _lookup_mu_chol_at_phi(self, cell: str, phi: float, founder: str, generation: int) -> tuple[np.ndarray, np.ndarray]:
        if cell in self.cell_mu:
            mu_grid = self.cell_mu[cell]
            chol_grid = self.cell_chol[cell]
            pos = float(np.clip(phi, 0.0, 1.0)) * (len(PHI_GRID) - 1)
            lo = int(np.floor(pos))
            hi = min(lo + 1, len(PHI_GRID) - 1)
            w = pos - lo
            mu = (1.0 - w) * mu_grid[lo] + w * mu_grid[hi]
            chol = (1.0 - w) * chol_grid[lo] + w * chol_grid[hi]
            return mu, chol

        # Rare n=0 fallback: walk up to nearest known ancestor in training + birth offset
        self.n_unseen_fallbacks += 1
        cur = cell
        offset_accum = np.zeros(3, dtype=np.float64)
        while cur and cur not in self.cell_mu:
            try:
                info = parse_cell_name(cur)
            except ValueError:
                break
            last_ch = cur[-1] if info.birth_axis != "none" else "none"
            off = self.fg_letter_birth_offset.get(
                (info.founder, info.generation, last_ch),
                self.gen_birth_offset.get(info.generation, np.zeros(3, dtype=np.float64)),
            )
            offset_accum = offset_accum + off
            cur = info.inferred_mother
        base_mu = self.cell_mu[cur][-1] if cur in self.cell_mu else np.zeros(3, dtype=np.float64)
        std_iso = self.fg_iso_std.get((founder, generation), self.gen_iso_std.get(generation, self.global_iso_std))
        return base_mu + offset_accum, np.eye(3, dtype=np.float64) * std_iso

    def sample_cell_at_phase(
        self,
        cell: str,
        phi: float,
        founder: str,
        generation: int,
        z: np.ndarray,
    ) -> np.ndarray:
        """Helper exposed for AncestorExtrapolationGenerator to sample non-holdout / root cells."""
        mu, chol = self._lookup_mu_chol_at_phi(cell, phi, founder, generation)
        if self.deterministic_mean:
            return mu.copy()
        return mu + chol @ z

    def start_b1(self, t0_state, t0_generations, M, seeds):
        raise TypeError("L0Generator is a B2 generator and has no causal B1 handler")

    def sample(
        self,
        test_inputs: TestInputs,
        M: int,
        seeds: list[int],
    ) -> pd.DataFrame:
        if not isinstance(test_inputs, B2TestInputs):
            raise TypeError("L0Generator requires B2TestInputs (mode='B2')")
        if len(seeds) != int(M):
            raise ValueError(f"Expected {M} seeds, got {len(seeds)}")

        # Collect all cells that appear in eval_schedule
        all_eval_cells = sorted({c for _, _, _, active in test_inputs.eval_schedule for c in active})

        # Precompute (mu, chol) at every (t_eval, cell) once across all M samples
        cached_params: dict[tuple[float, str], tuple[np.ndarray, np.ndarray]] = {}
        for _, _, t_eval, active in test_inputs.eval_schedule:
            for c in active:
                ls = test_inputs.cell_lifespans[c]
                phi = float(
                    resolve_phase(
                        t_eval,
                        ls["birth_t_min"],
                        ls["div_t_min"],
                        c,
                        ls["founder"],
                        ls["generation"],
                        self.cell_km,
                        self.fg_km,
                        self.cell_obs_dur,
                        self.gen_obs_dur,
                        self.dt_min,
                    )
                )
                cached_params[(t_eval, c)] = self._lookup_mu_chol_at_phi(
                    c, phi, ls["founder"], ls["generation"]
                )

        rows: list[tuple[int, str, float, float, float, float]] = []
        for m in range(int(M)):
            rng = np.random.default_rng(int(seeds[m]))
            # One z ~ N(0, I_3) per cell per sample, shared across all phases of that cell
            z_map = {
                c: (np.zeros(3, dtype=np.float64) if self.deterministic_mean else rng.standard_normal(3))
                for c in all_eval_cells
            }
            for _, _, t_eval, active in test_inputs.eval_schedule:
                for c in active:
                    mu, chol = cached_params[(t_eval, c)]
                    pos = mu if self.deterministic_mean else (mu + chol @ z_map[c])
                    rows.append((m, c, float(t_eval), float(pos[0]), float(pos[1]), float(pos[2])))

        return pd.DataFrame(rows, columns=list(SAMPLE_COLUMNS))
