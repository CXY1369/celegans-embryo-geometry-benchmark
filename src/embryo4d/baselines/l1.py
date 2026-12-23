"""T5 #2 [审查新增]: L1 author's original setup (B1, no cell identity, generation-stratified k=10 kNN)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from embryo4d.baselines.base import BaseGenerator, SAMPLE_COLUMNS, TestInputs, TrainTables
from embryo4d.eval.anonymize import (
    CausalEvent,
    CausalDisappearEvent,
    CausalDivisionEvent,
    CausalEvalQuery,
)
from embryo4d.eval.constants import L1_KNN_K


class _L1B1Handler:
    """Push-driven causal rollout state for all L1 samples."""

    def __init__(
        self,
        generator: "L1Generator",
        t0_state: dict[str, np.ndarray],
        t0_generations: dict[str, int],
        M: int,
        seeds: list[int],
    ) -> None:
        if len(seeds) != int(M):
            raise ValueError(f"Expected {M} seeds, got {len(seeds)}")
        self._generator = generator
        self._rngs = [np.random.default_rng(int(seed)) for seed in seeds]
        self._alive: list[dict[str, tuple[np.ndarray, float, np.ndarray, np.ndarray]]] = [
            {} for _ in range(int(M))
        ]
        self._t0_generations = {str(k): int(v) for k, v in t0_generations.items()}
        self._last_t = 0.0
        self._n_samples = int(M)
        for m in range(int(M)):
            for key, pos in t0_state.items():
                rt, rd = generator._pick_interphase_traj(
                    np.asarray(pos, dtype=np.float64),
                    0.0,
                    self._t0_generations.get(str(key), 2),
                    self._rngs[m],
                    is_t0=True,
                )
                self._alive[m][str(key)] = (np.asarray(pos, dtype=np.float64).copy(), 0.0, rt, rd)

    def on_event(self, ev: CausalEvent) -> pd.DataFrame | None:
        if float(ev.t_min) < self._last_t - 1e-12:
            raise RuntimeError(f"Non-monotonic causal event stream: {ev.t_min} < {self._last_t}")
        self._last_t = float(ev.t_min)

        if isinstance(ev, CausalDivisionEvent):
            for m in range(self._n_samples):
                alive = self._alive[m]
                bpos, bt, rt, rd = alive[ev.mother_key]
                p_m = self._generator._eval_interphase_pos(bpos, bt, rt, rd, ev.t_min)
                g_use, nbr_local, nbr_ev_idx = self._generator.query_division_neighbors_raw(
                    p_m, ev.t_min, ev.mother_generation
                )
                if m == 0:
                    self._generator.last_rollout_query_records.append(
                        {
                            "sample_id": m,
                            "mother_anon_key": ev.mother_key,
                            "mother_generation": ev.mother_generation,
                            "pool_gen_used": g_use,
                            "neighbor_train_event_indices": nbr_ev_idx.tolist(),
                        }
                    )
                pool = self._generator.div_pools[g_use]
                rng = self._rngs[m]
                pick_local = int(nbr_local[int(rng.integers(0, len(nbr_local)))])
                p_d_a = p_m + pool["delta_1"][pick_local]
                p_d_b = p_m + pool["delta_2"][pick_local]
                d0, d1 = ev.daughter_keys
                if bool(rng.integers(0, 2)):
                    p0_d, p1_d = p_d_b, p_d_a
                else:
                    p0_d, p1_d = p_d_a, p_d_b
                del alive[ev.mother_key]
                rt0, rd0 = self._generator._pick_interphase_traj(p0_d, ev.t_min, ev.daughter_generation, rng)
                rt1, rd1 = self._generator._pick_interphase_traj(p1_d, ev.t_min, ev.daughter_generation, rng)
                alive[d0] = (p0_d, ev.t_min, rt0, rd0)
                alive[d1] = (p1_d, ev.t_min, rt1, rd1)
            return None

        if isinstance(ev, CausalDisappearEvent):
            for alive in self._alive:
                alive.pop(ev.cell_key, None)
            return None

        if isinstance(ev, CausalEvalQuery):
            rows: list[tuple[int, str, float, float, float, float]] = []
            for m, alive in enumerate(self._alive):
                for key in ev.active_keys:
                    bpos, bt, rt, rd = alive[key]
                    pos = self._generator._eval_interphase_pos(bpos, bt, rt, rd, ev.t_min)
                    rows.append((m, key, float(ev.t_min), float(pos[0]), float(pos[1]), float(pos[2])))
            return pd.DataFrame(rows, columns=list(SAMPLE_COLUMNS))

        raise TypeError(f"Unknown causal event type: {type(ev).__name__}")


class L1Generator(BaseGenerator):
    """L1 baseline (B1, no cell identity).

    Spec v1.0 T5 #2 `[审查新增：细则]`:
      - Division: find `k_eff = min(10, n_train_in_gen)` nearest training divisions in the SAME generation
        using `dist = ||pos - pos_train|| / sigma_pos(g) + |t_div - t_train| / sigma_t(g)`.
        Both sigmas estimated strictly from training divisions of generation `g`.
        If a generation has 0 training divisions, fall back to `g - 1`.
        Uniformly sample one of the `k_eff` neighbors, apply its mother -> (d1, d2) displacements to the
        GENERATED mother position, and randomly (50/50) assign the two daughters to `(c0, c1)`.
      - Interphase: find `k_eff = min(10, n_cells_in_gen)` nearest training cells by `(birth_pos, birth_t, gen)`,
        uniformly pick one, and apply its displacement trajectory `Delta x(t - birth_t)` relative to birth.
      - Diagnostic: records opaque training event row indices queried at each division so the evaluator
        can compute the exact per-generation same-name fraction without L1 ever seeing cell names.
    """

    def __init__(self, k: int = L1_KNN_K) -> None:
        self.name = "L1"
        self.k = int(k)
        self.mode: str = "B1"
        self.frame: str = "centered"
        self.dt_min: float = 1.390

        # Division pools keyed by mother generation
        self.div_pools: dict[int, dict[str, np.ndarray]] = {}
        self.div_sigmas: dict[int, dict[str, float]] = {}

        # Interphase pools keyed by cell generation (plus special "t0" pool for t0 founders)
        self.inter_pools: dict[int, dict[str, Any]] = {}
        self.inter_sigmas: dict[int, dict[str, float]] = {}
        self.t0_pool: dict[str, Any] = {}
        self.t0_sigma_pos: float = 1.0

        # Opaque training-event metadata (only indices into train_tables.events, NO names!)
        self.last_rollout_query_records: list[dict[str, Any]] = []

    def fit(
        self,
        train_tables: TrainTables,
        registration: dict[str, Any],
        mode: str,
        frame: str,
    ) -> None:
        if mode != "B1":
            raise ValueError(f"L1Generator is strictly a B1 (identity-free) baseline, got mode={mode!r}")
        self.mode = mode
        self.frame = frame
        self.dt_min = float(train_tables.dt_min)
        self.last_rollout_query_records = []

        # Map (embryo, cell) -> generation strictly from cells table (never uses cell names/founder!)
        gen_map = {
            (str(r.embryo), str(r.cell)): int(r.generation)
            for r in train_tables.cells[["embryo", "cell", "generation"]].itertuples(index=False)
        }
        birth_t_map = {
            (str(r.embryo), str(r.cell)): float(r.birth_t_min) if pd.notna(r.birth_t_min) else float("nan")
            for r in train_tables.cells[["embryo", "cell", "birth_t_min"]].itertuples(index=False)
        }

        # 1. Build per-generation division pools (excluding late_unconfirmed_2f, t_div > 0)
        ev = train_tables.events.reset_index(drop=True)
        ev_valid_mask = (~ev["late_unconfirmed_2f"].to_numpy(dtype=bool)) & (ev["t_div_min"].to_numpy(dtype=np.float64) > 0.0)

        by_gen_div: dict[int, list[tuple[int, np.ndarray, float, np.ndarray, np.ndarray]]] = {}
        for row_idx, r in enumerate(ev.itertuples(index=False)):
            if not ev_valid_mask[row_idx]:
                continue
            key = (str(r.embryo), str(r.mother))
            if key not in gen_map:
                continue
            g = gen_map[key]
            m_pos = np.array([r.mother_end_ap, r.mother_end_lr, r.mother_end_dv], dtype=np.float64)
            d1_pos = np.array([r.d1_birth_ap, r.d1_birth_lr, r.d1_birth_dv], dtype=np.float64)
            d2_pos = np.array([r.d2_birth_ap, r.d2_birth_lr, r.d2_birth_dv], dtype=np.float64)
            by_gen_div.setdefault(g, []).append(
                (row_idx, m_pos, float(r.t_div_min), d1_pos - m_pos, d2_pos - m_pos)
            )

        self.div_pools = {}
        self.div_sigmas = {}
        for g in sorted(by_gen_div.keys()):
            items = by_gen_div[g]
            row_idxs = np.array([x[0] for x in items], dtype=np.int64)
            pos_arr = np.stack([x[1] for x in items], axis=0)
            t_arr = np.array([x[2] for x in items], dtype=np.float64)
            dd1_arr = np.stack([x[3] for x in items], axis=0)
            dd2_arr = np.stack([x[4] for x in items], axis=0)

            n = len(items)
            if n >= 2:
                pos_sd = float(np.sqrt(np.mean(np.sum((pos_arr - pos_arr.mean(axis=0)) ** 2, axis=1))))
                t_sd = float(np.std(t_arr, ddof=1))
            else:
                pos_sd = 1.0
                t_sd = self.dt_min

            sigma_pos = max(pos_sd, 1e-3)
            sigma_t = max(t_sd, self.dt_min * 0.5) if t_sd < 1e-3 else t_sd

            self.div_pools[g] = {
                "event_idx": row_idxs,
                "pos": pos_arr,
                "t_div": t_arr,
                "delta_1": dd1_arr,
                "delta_2": dd2_arr,
            }
            self.div_sigmas[g] = {
                "n_train_divisions": int(n),
                "sigma_pos_um": float(sigma_pos),
                "sigma_t_min": float(sigma_t),
            }

        # 2. Build per-generation interphase displacement pools + t0 pool
        t_sorted = train_tables.trajectories.sort_values(["embryo", "cell", "frame"], kind="mergesort")
        by_gen_inter: dict[int, list[tuple[np.ndarray, float, np.ndarray, np.ndarray]]] = {}
        t0_items: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []

        for (emb, cell), grp in t_sorted.groupby(["embryo", "cell"], sort=False):
            key = (str(emb), str(cell))
            if key not in gen_map:
                continue
            g = gen_map[key]
            times = grp["t_min"].to_numpy(dtype=np.float64)
            xyz = grp[["ap", "lr", "dv"]].to_numpy(dtype=np.float64)

            # Check if present at t_min == 0.0 (t0 founder trajectories)
            t0_mask = np.isclose(times, 0.0, atol=1e-9)
            if np.any(t0_mask):
                idx0 = int(np.where(t0_mask)[0][0])
                p0 = xyz[idx0]
                rel_t = times[idx0:] - times[idx0]
                rel_d = xyz[idx0:] - p0[None, :]
                t0_items.append((p0, rel_t, rel_d))

            bt = birth_t_map.get(key, float("nan"))
            if np.isfinite(bt) and bt > 0.0:
                p_birth = xyz[0]
                # Prepend (tau=0, disp=0) at exact birth_t so interpolation from birth_t works smoothly
                rel_t = np.concatenate(([0.0], np.maximum(times - bt, 0.0)))
                rel_d = np.vstack((np.zeros((1, 3), dtype=np.float64), xyz - p_birth[None, :]))
                by_gen_inter.setdefault(g, []).append((p_birth, bt, rel_t, rel_d))

        self.inter_pools = {}
        self.inter_sigmas = {}
        for g in sorted(by_gen_inter.keys()):
            items = by_gen_inter[g]
            bpos = np.stack([x[0] for x in items], axis=0)
            bt_arr = np.array([x[1] for x in items], dtype=np.float64)
            n = len(items)
            if n >= 2:
                pos_sd = float(np.sqrt(np.mean(np.sum((bpos - bpos.mean(axis=0)) ** 2, axis=1))))
                t_sd = float(np.std(bt_arr, ddof=1))
            else:
                pos_sd = 1.0
                t_sd = self.dt_min
            sigma_pos = max(pos_sd, 1e-3)
            sigma_t = max(t_sd, self.dt_min * 0.5) if t_sd < 1e-3 else t_sd
            self.inter_pools[g] = {
                "birth_pos": bpos,
                "birth_t": bt_arr,
                "rel_times": [x[2] for x in items],
                "rel_disps": [x[3] for x in items],
            }
            self.inter_sigmas[g] = {
                "n_train_cells": int(n),
                "sigma_pos_um": float(sigma_pos),
                "sigma_t_min": float(sigma_t),
            }

        if t0_items:
            t0_pos = np.stack([x[0] for x in t0_items], axis=0)
            self.t0_sigma_pos = max(
                float(np.sqrt(np.mean(np.sum((t0_pos - t0_pos.mean(axis=0)) ** 2, axis=1)))), 1e-3
            )
            self.t0_pool = {
                "pos": t0_pos,
                "rel_times": [x[1] for x in t0_items],
                "rel_disps": [x[2] for x in t0_items],
            }

    def get_registered_sigmas(self) -> dict[str, Any]:
        """Return per-generation sigma_pos and sigma_t for `m1_registration.yaml`."""
        return {
            "k": self.k,
            "division_by_generation": {int(g): dict(v) for g, v in sorted(self.div_sigmas.items())},
            "interphase_by_generation": {int(g): dict(v) for g, v in sorted(self.inter_sigmas.items())},
        }

    def _resolve_pool_gen(self, target_gen: int, pools: dict[int, Any]) -> int:
        g = int(target_gen)
        while g >= 0:
            if g in pools:
                return g
            g -= 1
        return min(pools.keys())

    @staticmethod
    def _top_k_stable_indices(dists: np.ndarray, k_eff: int) -> np.ndarray:
        """Exact O(N) equivalent of `np.argsort(dists, kind='mergesort')[:k_eff]`."""
        n = len(dists)
        if k_eff >= n:
            return np.argsort(dists, kind="mergesort")
        part = np.argpartition(dists, k_eff - 1)
        thresh = dists[part[k_eff - 1]]
        cand = np.flatnonzero(dists <= thresh)
        return cand[np.argsort(dists[cand], kind="mergesort")[:k_eff]]

    @staticmethod
    def _eval_interphase_pos(
        birth_pos: np.ndarray,
        birth_t: float,
        rel_t: np.ndarray,
        rel_d: np.ndarray,
        t_now: float,
    ) -> np.ndarray:
        tau = float(t_now) - float(birth_t)
        if tau <= rel_t[0] or len(rel_t) == 1:
            return birth_pos + rel_d[0]
        if tau >= rel_t[-1]:
            return birth_pos + rel_d[-1]
        idx = int(np.searchsorted(rel_t, tau, side="right"))
        t0 = float(rel_t[idx - 1])
        t1 = float(rel_t[idx])
        w = (tau - t0) / (t1 - t0)
        return birth_pos + rel_d[idx - 1] + w * (rel_d[idx] - rel_d[idx - 1])

    def _pick_interphase_traj(
        self,
        birth_pos: np.ndarray,
        birth_t: float,
        gen: int,
        rng: np.random.Generator,
        is_t0: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        if is_t0 and self.t0_pool:
            pos_arr = self.t0_pool["pos"]
            dx = pos_arr[:, 0] - birth_pos[0]
            dy = pos_arr[:, 1] - birth_pos[1]
            dz = pos_arr[:, 2] - birth_pos[2]
            dists = np.sqrt(dx * dx + dy * dy + dz * dz) / self.t0_sigma_pos
            k_eff = min(self.k, len(dists))
            nbrs = self._top_k_stable_indices(dists, k_eff)
            pick = int(nbrs[int(rng.integers(0, k_eff))])
            return self.t0_pool["rel_times"][pick], self.t0_pool["rel_disps"][pick]

        g_use = self._resolve_pool_gen(gen, self.inter_pools)
        pool = self.inter_pools[g_use]
        sig = self.inter_sigmas[g_use]
        pos_arr = pool["birth_pos"]
        dx = pos_arr[:, 0] - birth_pos[0]
        dy = pos_arr[:, 1] - birth_pos[1]
        dz = pos_arr[:, 2] - birth_pos[2]
        dists = (
            np.sqrt(dx * dx + dy * dy + dz * dz) / sig["sigma_pos_um"]
            + np.abs(pool["birth_t"] - float(birth_t)) / sig["sigma_t_min"]
        )
        k_eff = min(self.k, len(dists))
        nbrs = self._top_k_stable_indices(dists, k_eff)
        pick = int(nbrs[int(rng.integers(0, k_eff))])
        return pool["rel_times"][pick], pool["rel_disps"][pick]

    def query_division_neighbors_raw(
        self,
        mother_pos: np.ndarray,
        t_div: float,
        mother_gen: int,
    ) -> tuple[int, np.ndarray, np.ndarray]:
        """Return `(pool_gen_used, neighbor_pool_indices, neighbor_train_event_row_indices)`."""
        g_use = self._resolve_pool_gen(mother_gen, self.div_pools)
        pool = self.div_pools[g_use]
        sig = self.div_sigmas[g_use]
        pos_arr = pool["pos"]
        dx = pos_arr[:, 0] - mother_pos[0]
        dy = pos_arr[:, 1] - mother_pos[1]
        dz = pos_arr[:, 2] - mother_pos[2]
        dists = (
            np.sqrt(dx * dx + dy * dy + dz * dz) / sig["sigma_pos_um"]
            + np.abs(pool["t_div"] - float(t_div)) / sig["sigma_t_min"]
        )
        k_eff = min(self.k, len(dists))
        nbr_local = self._top_k_stable_indices(dists, k_eff)
        nbr_ev_idx = pool["event_idx"][nbr_local]
        return g_use, nbr_local, nbr_ev_idx

    def start_b1(
        self,
        t0_state: dict[str, np.ndarray],
        t0_generations: dict[str, int],
        M: int,
        seeds: list[int],
    ) -> _L1B1Handler:
        self.last_rollout_query_records = []
        return _L1B1Handler(self, t0_state, t0_generations, M, seeds)

    def sample(self, test_inputs: TestInputs, M: int, seeds: list[int]) -> pd.DataFrame:
        raise TypeError("L1Generator uses start_b1(...).on_event(...) for causal B1 evaluation")
