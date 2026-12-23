"""T5 #4: Ancestor extrapolation baseline (P2 control, B2)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from embryo4d.baselines.base import B2TestInputs, BaseGenerator, SAMPLE_COLUMNS, TestInputs, TrainTables
from embryo4d.baselines.l0 import L0Generator, _safe_cholesky_3x3, resolve_phase
from embryo4d.events.lineage import parse_cell_name


class AncestorExtrapolationGenerator(BaseGenerator):
    """P2 control baseline (B2).

    Spec v1.0 T5 #4:
      - Non-holdout cells (including each holdout root's end position at `t_div`) are sampled from L0.
      - Each holdout descendant cell's birth position = mother's end position + training mean birth
        displacement across non-holdout training cells sharing `(founder, generation, direction_letter)`.
      - Interphase migration uses the training mean velocity across non-holdout cells sharing
        `(founder, generation)`.
      - Adds Gaussian noise whose 3x3 covariance is estimated from the residuals of this exact rule on
        all non-holdout training cells.
    """

    def __init__(self) -> None:
        self.name = "ancestor"
        self.mode: str = "B2"
        self.frame: str = "centered"
        self.holdout_descendants: frozenset[str] = frozenset()

        self.l0 = L0Generator(deterministic_mean=False)
        self.fgl_birth_disp: dict[tuple[str, int, str], np.ndarray] = {}
        self.fl_birth_disp: dict[tuple[str, str], np.ndarray] = {}
        self.gl_birth_disp: dict[tuple[int, str], np.ndarray] = {}
        self.l_birth_disp: dict[str, np.ndarray] = {}

        self.fg_vel: dict[tuple[str, int], np.ndarray] = {}
        self.gen_vel: dict[int, np.ndarray] = {}
        self.global_vel: np.ndarray = np.zeros(3, dtype=np.float64)

        self.gen_res_chol: dict[int, np.ndarray] = {}
        self.global_res_chol: np.ndarray = np.eye(3, dtype=np.float64)

    def fit(
        self,
        train_tables: TrainTables,
        registration: dict[str, Any],
        mode: str,
        frame: str,
    ) -> None:
        self.mode = mode
        self.frame = frame
        self.holdout_descendants = frozenset(train_tables.holdout_descendants)

        # 1. Fit L0 on the (holdout-stripped) training tables
        self.l0 = L0Generator(deterministic_mean=False)
        self.l0.fit(train_tables, registration, mode=mode, frame=frame)

        # 2. Compute mean birth displacements by (founder, generation, direction_letter) on non-holdout training events
        ev_ok = train_tables.events[
            (~train_tables.events["late_unconfirmed_2f"]) & (train_tables.events["t_div_min"] > 0.0)
        ]
        by_fgl: dict[tuple[str, int, str], list[np.ndarray]] = {}
        by_fl: dict[tuple[str, str], list[np.ndarray]] = {}
        by_gl: dict[tuple[int, str], list[np.ndarray]] = {}
        by_l: dict[str, list[np.ndarray]] = {}

        mother_end_by_emb_cell: dict[tuple[str, str], tuple[np.ndarray, float]] = {}
        for r in ev_ok.itertuples(index=False):
            emb = str(r.embryo)
            m_pos = np.array([r.mother_end_ap, r.mother_end_lr, r.mother_end_dv], dtype=np.float64)
            t_div = float(r.t_div_min)
            for d_name, d_pos in (
                (str(r.daughter_1), np.array([r.d1_birth_ap, r.d1_birth_lr, r.d1_birth_dv], dtype=np.float64)),
                (str(r.daughter_2), np.array([r.d2_birth_ap, r.d2_birth_lr, r.d2_birth_dv], dtype=np.float64)),
            ):
                mother_end_by_emb_cell[(emb, d_name)] = (m_pos, t_div)
                info = parse_cell_name(d_name)
                if info.birth_axis == "none":
                    continue
                letter = d_name[-1]
                disp = d_pos - m_pos
                by_fgl.setdefault((info.founder, info.generation, letter), []).append(disp)
                by_fl.setdefault((info.founder, letter), []).append(disp)
                by_gl.setdefault((info.generation, letter), []).append(disp)
                by_l.setdefault(letter, []).append(disp)

        self.fgl_birth_disp = {k: np.mean(v, axis=0) for k, v in by_fgl.items()}
        self.fl_birth_disp = {k: np.mean(v, axis=0) for k, v in by_fl.items()}
        self.gl_birth_disp = {k: np.mean(v, axis=0) for k, v in by_gl.items()}
        self.l_birth_disp = {k: np.mean(v, axis=0) for k, v in by_l.items()}

        # 3. Mean velocity by (founder, generation)
        t_sorted = train_tables.trajectories.sort_values(["embryo", "cell", "frame"], kind="mergesort")
        grouped = t_sorted.groupby(["embryo", "cell"], sort=False)
        first_df = grouped[["t_min", "ap", "lr", "dv"]].first()
        last_df = grouped[["t_min", "ap", "lr", "dv"]].last()
        dt_arr = (last_df["t_min"] - first_df["t_min"]).to_numpy(dtype=np.float64)
        valid = dt_arr > 1e-9
        vel_xyz = (
            last_df[["ap", "lr", "dv"]].to_numpy(dtype=np.float64)[valid]
            - first_df[["ap", "lr", "dv"]].to_numpy(dtype=np.float64)[valid]
        ) / dt_arr[valid, None]

        fg_v: dict[tuple[str, int], list[np.ndarray]] = {}
        g_v: dict[int, list[np.ndarray]] = {}
        for idx_i, (_, cell) in enumerate(first_df.index[valid]):
            info = parse_cell_name(str(cell))
            fg_v.setdefault((info.founder, info.generation), []).append(vel_xyz[idx_i])
            g_v.setdefault(info.generation, []).append(vel_xyz[idx_i])

        self.fg_vel = {k: np.mean(v, axis=0) for k, v in fg_v.items()}
        self.gen_vel = {k: np.mean(v, axis=0) for k, v in g_v.items()}
        self.global_vel = vel_xyz.mean(axis=0) if len(vel_xyz) > 0 else np.zeros(3, dtype=np.float64)

        # 4. Estimate one-step residual covariance on non-holdout training trajectories
        res_by_gen: dict[int, list[np.ndarray]] = {}
        all_res: list[np.ndarray] = []
        for (emb, cell), grp in grouped:
            key = (str(emb), str(cell))
            if key not in mother_end_by_emb_cell:
                continue
            info = parse_cell_name(str(cell))
            if info.birth_axis == "none":
                continue
            m_pos, bt = mother_end_by_emb_cell[key]
            b_disp = self._get_birth_disp(info.founder, info.generation, str(cell)[-1])
            vel = self._get_vel(info.founder, info.generation)

            times = grp["t_min"].to_numpy(dtype=np.float64)
            xyz = grp[["ap", "lr", "dv"]].to_numpy(dtype=np.float64)
            pred = m_pos[None, :] + b_disp[None, :] + (times - bt)[:, None] * vel[None, :]
            # One cell-level residual vector (mean residual across the cell's frames, matching one eps per cell)
            # Also evaluate trajectory-point residual so variance captures frame-level spread accurately
            res = xyz - pred
            res_by_gen.setdefault(info.generation, []).append(res)
            all_res.append(res)

        all_mat = np.vstack(all_res) if all_res else np.eye(3, dtype=np.float64)
        self.global_res_chol = _safe_cholesky_3x3(np.cov(all_mat, rowvar=False, ddof=1))
        self.gen_res_chol = {}
        for g, chunks in res_by_gen.items():
            mat = np.vstack(chunks)
            if len(mat) >= 10:
                self.gen_res_chol[int(g)] = _safe_cholesky_3x3(np.cov(mat, rowvar=False, ddof=1))
            else:
                self.gen_res_chol[int(g)] = self.global_res_chol

    def _get_birth_disp(self, founder: str, generation: int, letter: str) -> np.ndarray:
        for d, k in (
            (self.fgl_birth_disp, (founder, generation, letter)),
            (self.fl_birth_disp, (founder, letter)),
            (self.gl_birth_disp, (generation, letter)),
            (self.l_birth_disp, letter),
        ):
            if k in d:
                return d[k]
        return np.zeros(3, dtype=np.float64)

    def _get_vel(self, founder: str, generation: int) -> np.ndarray:
        if (founder, generation) in self.fg_vel:
            return self.fg_vel[(founder, generation)]
        if generation in self.gen_vel:
            return self.gen_vel[generation]
        return self.global_vel

    def _get_res_chol(self, generation: int) -> np.ndarray:
        return self.gen_res_chol.get(generation, self.global_res_chol)

    def start_b1(self, t0_state, t0_generations, M, seeds):
        raise TypeError("AncestorExtrapolationGenerator is a B2 generator and has no causal B1 handler")

    def sample(
        self,
        test_inputs: TestInputs,
        M: int,
        seeds: list[int],
    ) -> pd.DataFrame:
        if not isinstance(test_inputs, B2TestInputs):
            raise TypeError("AncestorExtrapolationGenerator requires B2TestInputs (mode='B2')")
        if len(seeds) != int(M):
            raise ValueError(f"Expected {M} seeds, got {len(seeds)}")

        max_eval_t = max((t for _, _, t, _ in test_inputs.eval_schedule), default=0.0)
        # Identify all cells in holdout_descendants that appear in test_inputs
        ho_desc = self.holdout_descendants
        all_eval_cells = sorted({c for _, _, _, active in test_inputs.eval_schedule for c in active})
        non_ho_cells = sorted(
            {c for c in all_eval_cells if c not in ho_desc}
            | {
                m_name
                for _, m_name, d1, d2, _ in test_inputs.lineage_events
                if (m_name not in ho_desc) and (d1 in ho_desc or d2 in ho_desc)
            }
        )

        # Precompute L0 (mu, chol) at eval times for non-holdout cells and at phi=1.0 for holdout roots
        eval_l0_params: dict[tuple[float, str], tuple[np.ndarray, np.ndarray]] = {}
        for _, _, t_eval, active in test_inputs.eval_schedule:
            for c in active:
                if c in ho_desc:
                    continue
                ls = test_inputs.cell_lifespans[c]
                phi = float(
                    resolve_phase(
                        t_eval, ls["birth_t_min"], ls["div_t_min"], c, ls["founder"], ls["generation"],
                        self.l0.cell_km, self.l0.fg_km, self.l0.cell_obs_dur, self.l0.gen_obs_dur, self.l0.dt_min,
                    )
                )
                eval_l0_params[(t_eval, c)] = self.l0._lookup_mu_chol_at_phi(c, phi, ls["founder"], ls["generation"])

        root_end_params: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for _, m_name, d1, d2, _ in test_inputs.lineage_events:
            if (m_name not in ho_desc) and (d1 in ho_desc or d2 in ho_desc):
                ls = test_inputs.cell_lifespans[m_name]
                root_end_params[m_name] = self.l0._lookup_mu_chol_at_phi(m_name, 1.0, ls["founder"], ls["generation"])

        # Pre-order holdout division events chronologically
        ho_events = [
            ev for ev in test_inputs.lineage_events
            if (ev[0] <= max_eval_t + 1e-9) and (ev[2] in ho_desc or ev[3] in ho_desc)
        ]

        rows: list[tuple[int, str, float, float, float, float]] = []
        for m in range(int(M)):
            rng = np.random.default_rng(int(seeds[m]))
            # Non-holdout cell z vectors for L0
            z_non_ho = {c: rng.standard_normal(3) for c in non_ho_cells}

            # Propagate holdout subtrees chronologically down from L0-sampled root end positions
            # ho_state[cell] = (birth_pos_with_eps, birth_t, vel)
            ho_state: dict[str, tuple[np.ndarray, float, np.ndarray]] = {}
            for t_div, mom, d1, d2, _ in ho_events:
                if mom not in ho_desc:
                    mu_r, chol_r = root_end_params[mom]
                    p_m_end = mu_r + chol_r @ z_non_ho[mom]
                else:
                    bpos_m, bt_m, vel_m = ho_state[mom]
                    p_m_end = bpos_m + vel_m * (t_div - bt_m)

                for d_name in (d1, d2):
                    if d_name not in ho_desc:
                        continue
                    info = parse_cell_name(d_name)
                    letter = d_name[-1] if info.birth_axis != "none" else "none"
                    b_disp = self._get_birth_disp(info.founder, info.generation, letter)
                    vel = self._get_vel(info.founder, info.generation)
                    eps = self._get_res_chol(info.generation) @ rng.standard_normal(3)
                    ho_state[d_name] = (p_m_end + b_disp + eps, float(t_div), vel)

            for _, _, t_eval, active in test_inputs.eval_schedule:
                for c in active:
                    if c in ho_desc:
                        bpos, bt, vel = ho_state[c]
                        pos = bpos + vel * (t_eval - bt)
                    else:
                        mu, chol = eval_l0_params[(t_eval, c)]
                        pos = mu + chol @ z_non_ho[c]
                    rows.append((m, c, float(t_eval), float(pos[0]), float(pos[1]), float(pos[2])))

        return pd.DataFrame(rows, columns=list(SAMPLE_COLUMNS))
