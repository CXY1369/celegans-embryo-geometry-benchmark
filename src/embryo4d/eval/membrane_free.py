"""Sample fitted B2 generators and rescore their draws without membrane data.

Task B must check both P3 per-stage dictionaries for finiteness because
aggregate_across_stages silently skips non-finite stages.
compute_local_knn_p3_stage skips edges missing truth endpoints or fewer than
two valid draws. n_edges_by_stage counts the supplied edges before these checks.
For the three protocol section 5.6 counts, compare the active cell names with
the model's cell_mu keys and the training-mean keys for that stage.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from embryo4d.baselines.base import B2TestInputs, BaseGenerator
from embryo4d.eval.constants import P3_KNN_K, STAGES_MIN, select_eval_frames
from embryo4d.eval.cv_inner import CV_I0
from embryo4d.eval.metrics import (
    aggregate_across_stages,
    build_training_knn_graph,
    compute_coverage_and_width_stage,
    compute_full_vector_p3_stage,
    compute_local_knn_p3_stage,
    compute_overlap_rate,
    compute_stage_rmse_sample_vs_sample,
)
from embryo4d.eval.runner import (
    _expected_b2_output_times,
    _safe_nanmean,
    _samples_df_to_stage_dicts,
    _validate_sample_output_completeness,
    compute_p1_delta,
)

REPO_ROOT = Path(__file__).resolve().parents[3]


@dataclass(frozen=True)
class SourceTables:
    traj_df: pd.DataFrame
    cells_df: pd.DataFrame
    events_df: pd.DataFrame
    eval_frames_df: pd.DataFrame
    rs_map: dict[int, float]
    input_paths: list[Path]


def load_source_tables() -> SourceTables:
    derived = REPO_ROOT / "data/derived"
    input_paths = [derived / f"{table}.csv" for table in ("trajectories", "cells", "events")]
    tables = []
    for path in input_paths:
        data = pd.read_csv(path)
        data = data.loc[data.embryo.isin(CV_I0)].reset_index(drop=True)
        if set(data.embryo) != set(CV_I0):
            raise ValueError(f"{path.name}: filtered embryos differ from CV_I0")
        tables.append(data)
    traj, cells, events = tables
    eval_frames = select_eval_frames(traj, stages=STAGES_MIN)
    registration = REPO_ROOT / "configs/registration/m1_registration.yaml"
    values = yaml.safe_load(registration.read_text(encoding="utf-8"))["stages"]["r_s_centered_um"]
    if set(values) != set(STAGES_MIN):
        raise ValueError("Registered r_s_centered_um stage keys differ from STAGES_MIN")
    rs_map = {s: float(values[s]) for s in STAGES_MIN}
    return SourceTables(traj, cells, events, eval_frames, rs_map, [*input_paths, registration])


@dataclass(frozen=True)
class Arm:
    name: str
    generator: BaseGenerator
    M: int


def sample_arms(
    arms, test_inputs: B2TestInputs, seeds_by_arm: dict[str, list[int]], t_to_stage: dict[float, int],
) -> dict[str, dict[int, list[dict[str, np.ndarray]]]]:
    expected = _expected_b2_output_times(test_inputs)
    rounded_stages = {round(float(t), 6): s for t, s in t_to_stage.items()}
    samples = {}
    for arm in arms:
        data = arm.generator.sample(test_inputs, M=arm.M, seeds=seeds_by_arm[arm.name])
        if not data.empty:
            finite = np.isfinite(data[["ap", "lr", "dv"]].to_numpy(dtype=np.float64)).all(axis=1)
            if not finite.all():
                time = float(data.loc[~finite, "t_min"].iloc[0])
                stage = rounded_stages.get(round(time, 6), f"unknown (t_min={time:g})")
                raise ValueError(f"{arm.name}: embryo={test_inputs.embryo}, stage={stage}: non-finite coordinates")
        _validate_sample_output_completeness(
            data, expected, generator=arm.name, embryo=test_inputs.embryo,
            frame="centered", mode="B2", n_samples=arm.M,
        )
        samples[arm.name] = _samples_df_to_stage_dicts(data, t_to_stage, arm.M)
    return samples


def stage_edges(graph_means_by_stage, true_by_stage, stages=STAGES_MIN) -> dict[int, list]:
    return {
        s: build_training_knn_graph(graph_means_by_stage[s], list(true_by_stage[s]), k=P3_KNN_K)
        for s in stages
    }


def score_samples(
    samples_by_arm, true_by_stage, edges_by_stage, rs_map, real_nn_p01, n_cells_by_stage,
    *, embryo: str, r_name: str | None = "R", stages=STAGES_MIN,
) -> list[dict]:
    counts = {s: n_cells_by_stage[s] for s in stages}
    edge_counts = {s: len(edges_by_stage[s]) for s in stages}
    rows = []
    for name, by_stage in samples_by_arm.items():
        rmse, local, full, coverage, width, overlap_2um, overlap_p01 = {}, {}, {}, {}, {}, {}, {}
        for s in stages:
            samples, truth, rs = by_stage[s], true_by_stage[s], float(rs_map[s])
            rmse[s], _ = compute_stage_rmse_sample_vs_sample(samples, truth, frame="centered")
            local[s] = compute_local_knn_p3_stage(samples, truth, edges_by_stage[s], rs)
            full[s] = compute_full_vector_p3_stage(samples, truth, rs, frame="centered")
            coverage[s], width[s] = compute_coverage_and_width_stage(samples, truth, frame="centered")
            coords = [np.array(list(draw.values())) for draw in samples if len(draw) >= 2]
            overlap_2um[s] = float(np.mean([compute_overlap_rate(x, 2.0) for x in coords])) if coords else float("nan")
            overlap_p01[s] = (
                float(np.mean([compute_overlap_rate(x, real_nn_p01[s]) for x in coords]))
                if coords else float("nan")
            )
        rows.append({
            "embryo": embryo,
            "generator": name,
            "p3_local_by_stage": local,
            "p3_local_macro": aggregate_across_stages(local, counts, stages)["macro"],
            "p3_full_by_stage": full,
            "p3_full_macro": aggregate_across_stages(full, counts, stages)["macro"],
            "rmse_by_stage": rmse,
            "rmse_norm_by_stage": {s: rmse[s] / float(rs_map[s]) for s in stages},
            "coverage_90_macro": _safe_nanmean(coverage),
            "width_90_um_macro": _safe_nanmean(width),
            "overlap_lt_2um_macro": _safe_nanmean(overlap_2um),
            "overlap_lt_p01_real_macro": _safe_nanmean(overlap_p01),
            "overlap_by_stage": overlap_p01,
            "n_cells_by_stage": counts.copy(),
            "n_edges_by_stage": edge_counts.copy(),
        })
    reference = next((row["rmse_by_stage"] for row in rows if r_name is not None and row["generator"] == r_name), None)
    for row in rows:
        delta = (compute_p1_delta(row["rmse_by_stage"], reference, rs_map, counts, stages)
                 if reference is not None else {"macro": None, "by_stage": None})
        row["p1_delta_vs_R_macro"] = delta["macro"]
        row["p1_delta_vs_R_by_stage"] = delta["by_stage"]
    return rows
