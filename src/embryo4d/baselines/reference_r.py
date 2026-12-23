"""T5 #5: Real sample reference R (M = 16 independent training embryos, NO duplication, L0 phase mapping)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from embryo4d.audit.km import compute_training_km_cycles
from embryo4d.baselines.base import B2TestInputs, BaseGenerator, SAMPLE_COLUMNS, TestInputs, TrainTables
from embryo4d.baselines.l0 import resolve_phase
from embryo4d.events.lineage import parse_cell_name


class ReferenceRGenerator(BaseGenerator):
    """Real sample reference R (M = 16, no circular duplication).

    Spec v1.0 T5 #5:
      - For test embryo e, the samples are the other 16 real training embryos (M = 16, NO duplication).
      - Mapped onto the test embryo's evaluation timestamps using L0's exact phase rule.
      - Each source embryo contributes exactly once (sample_id = 0..15 in sorted embryo order).
    """

    def __init__(self) -> None:
        self.name = "R"
        self.mode: str = "B2"
        self.frame: str = "centered"
        self.dt_min: float = 1.390

        self.train_embryos: list[str] = []
        self.cell_km: dict[str, float] = {}
        self.fg_km: dict[tuple[str, int], float] = {}
        self.cell_obs_dur: dict[str, float] = {}
        self.gen_obs_dur: dict[int, float] = {}

        # source_embryo -> cell -> (phis_sorted, xyz_sorted)
        self.source_trajs: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
        self.n_queries: int = 0
        self.n_ancestor_fallbacks: int = 0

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
        self.train_embryos = sorted(train_tables.trajectories["embryo"].astype(str).unique().tolist())
        self.n_queries = 0
        self.n_ancestor_fallbacks = 0

        self.cell_km, self.fg_km, self.cell_obs_dur, self.gen_obs_dur = compute_training_km_cycles(
            cells_df=train_tables.cells,
            events_df=train_tables.events,
            last_frames=train_tables.last_frames,
            dt_min=self.dt_min,
        )

        late_set = set(
            zip(
                train_tables.events.loc[train_tables.events["late_unconfirmed_2f"], "embryo"].astype(str),
                train_tables.events.loc[train_tables.events["late_unconfirmed_2f"], "mother"].astype(str),
            )
        )
        cell_meta: dict[tuple[str, str], tuple[str, int, float, float]] = {}
        for r in train_tables.cells.itertuples(index=False):
            emb = str(r.embryo)
            c = str(r.cell)
            founder = str(r.founder) if pd.notna(r.founder) else ""
            gen = int(r.generation)
            bt = float(r.birth_t_min) if pd.notna(r.birth_t_min) else float("nan")
            dt = float(r.div_t_min) if (pd.notna(r.div_t_min) and (emb, c) not in late_set) else float("nan")
            cell_meta[(emb, c)] = (founder, gen, bt, dt)

        self.source_trajs = {e: {} for e in self.train_embryos}
        t_sorted = train_tables.trajectories.sort_values(["embryo", "cell", "frame"], kind="mergesort")
        for (emb, cell), grp in t_sorted.groupby(["embryo", "cell"], sort=False):
            key = (str(emb), str(cell))
            if key not in cell_meta:
                continue
            founder, gen, bt, dt = cell_meta[key]
            times = grp["t_min"].to_numpy(dtype=np.float64)
            xyz = grp[["ap", "lr", "dv"]].to_numpy(dtype=np.float64)
            phis = np.asarray(
                resolve_phase(
                    times, bt, dt, str(cell), founder, gen,
                    self.cell_km, self.fg_km, self.cell_obs_dur, self.gen_obs_dur, self.dt_min,
                ),
                dtype=np.float64,
            )
            self.source_trajs[str(emb)][str(cell)] = (phis, xyz)

    def _lookup_source_pos(self, src_emb: str, cell: str, phi: float) -> np.ndarray:
        self.n_queries += 1
        cmap = self.source_trajs[src_emb]
        if cell in cmap:
            phis, xyz = cmap[cell]
            return np.array([np.interp(phi, phis, xyz[:, ax]) for ax in range(3)], dtype=np.float64)

        # Fallback if a rare late cell did not occur in `src_emb`: nearest present ancestor's last position
        self.n_ancestor_fallbacks += 1
        cur = cell
        while cur:
            try:
                cur = parse_cell_name(cur).inferred_mother
            except ValueError:
                break
            if cur in cmap:
                return cmap[cur][1][-1].copy()
        return np.zeros(3, dtype=np.float64)

    def start_b1(self, t0_state, t0_generations, M, seeds):
        raise TypeError("ReferenceRGenerator is a B2 generator and has no causal B1 handler")

    def sample(
        self,
        test_inputs: TestInputs,
        M: int,
        seeds: list[int],
    ) -> pd.DataFrame:
        if not isinstance(test_inputs, B2TestInputs):
            raise TypeError("ReferenceRGenerator requires B2TestInputs")
        if test_inputs.embryo in self.train_embryos:
            raise ValueError(
                f"Data leakage: test embryo {test_inputs.embryo!r} must NOT appear in Reference R training sources"
            )
        if int(M) != len(self.train_embryos):
            raise ValueError(
                f"Reference R MUST use M = {len(self.train_embryos)} (no circular duplication), got M={M}"
            )

        # Precompute test phases once per (t_eval, cell)
        test_phis: dict[tuple[float, str], float] = {}
        for _, _, t_eval, active in test_inputs.eval_schedule:
            for c in active:
                ls = test_inputs.cell_lifespans[c]
                test_phis[(t_eval, c)] = float(
                    resolve_phase(
                        t_eval, ls["birth_t_min"], ls["div_t_min"], c, ls["founder"], ls["generation"],
                        self.cell_km, self.fg_km, self.cell_obs_dur, self.gen_obs_dur, self.dt_min,
                    )
                )

        rows: list[tuple[int, str, float, float, float, float]] = []
        for m, src_emb in enumerate(self.train_embryos):
            for _, _, t_eval, active in test_inputs.eval_schedule:
                for c in active:
                    pos = self._lookup_source_pos(src_emb, c, test_phis[(t_eval, c)])
                    rows.append((m, c, float(t_eval), float(pos[0]), float(pos[1]), float(pos[2])))

        return pd.DataFrame(rows, columns=list(SAMPLE_COLUMNS))
