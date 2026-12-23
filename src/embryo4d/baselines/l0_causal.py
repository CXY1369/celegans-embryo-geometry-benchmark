"""Causal-phase L0 lookup for the M2 descriptive diagnostic."""

from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd

from embryo4d.baselines.base import B2TestInputs, TrainTables
from embryo4d.baselines.l0 import L0Generator
from embryo4d.models.anchor import fit_t0_birth_table


class L0CausalGenerator(L0Generator):
    def __init__(self, deterministic_mean: bool = False, audit: list | None = None) -> None:
        super().__init__(deterministic_mean=deterministic_mean)
        self.audit = audit

    def fit(self, train_tables: TrainTables, registration: dict[str, Any], mode: str, frame: str) -> None:
        super().fit(train_tables, registration, mode, frame)
        self.t0_birth, self.t0_birth_info = fit_t0_birth_table(train_tables, self)
        if self.audit is not None:
            self.audit.append({
                "event": "fit",
                "train_embryos": sorted(train_tables.trajectories["embryo"].astype(str).unique()),
                "t0_birth": dict(self.t0_birth),
                "t0_birth_info": self.t0_birth_info,
            })

    def causal_inputs(self, test_inputs: B2TestInputs) -> B2TestInputs:
        queried = sorted({c for _, _, _, active in test_inputs.eval_schedule for c in active})
        lifespans = dict(test_inputs.cell_lifespans)
        for cell in queried:
            ls = test_inputs.cell_lifespans[cell]
            if cell in test_inputs.t0_state:
                birth = float(self.t0_birth.get(cell, 0.0))
            else:
                birth = float(ls["birth_t_min"])
                if not np.isfinite(birth):
                    raise ValueError(f"queried non-t0 cell has non-finite birth_t_min: {cell}")
            lifespans[cell] = {**ls, "birth_t_min": birth, "div_t_min": float("nan")}
        return replace(test_inputs, cell_lifespans=lifespans)

    def sample(self, test_inputs: B2TestInputs, M: int, seeds: list[int]) -> pd.DataFrame:
        if self.audit is not None:
            self.audit.append({
                "event": "sample",
                "embryo": test_inputs.embryo,
                "n_queries": sum(len(active) for _, _, _, active in test_inputs.eval_schedule),
                "n_t0_queries": sum(
                    cell in test_inputs.t0_state for _, _, _, active in test_inputs.eval_schedule for cell in active
                ),
            })
        return super().sample(self.causal_inputs(test_inputs), M=M, seeds=seeds)
