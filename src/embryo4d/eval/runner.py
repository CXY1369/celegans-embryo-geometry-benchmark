"""T4 & T5: Unified 17-fold LOOCV evaluation runner, B1/B2 orchestration, secondary endpoints,
L1 same-name diagnostic, held-out frames smoke test, and the 5 feasibility checks."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import os
from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from embryo4d.audit.flags import compute_embryo_last_frames, flag_division_events
from embryo4d.audit.stereotypy import directed_sister_vectors_all
from embryo4d.baselines.ancestor import AncestorExtrapolationGenerator
from embryo4d.baselines.base import (
    B2TestInputs,
    BaseGenerator,
    build_b2_test_inputs,
    center_trajectories_and_events,
    prepare_train_tables,
)
from embryo4d.baselines.l0 import L0Generator
from embryo4d.baselines.l1 import L1Generator
from embryo4d.baselines.l2 import L2Generator
from embryo4d.baselines.reference_r import ReferenceRGenerator
from embryo4d.eval.anonymize import (
    CausalEvalQuery,
    EmbryoAnonymization,
    anonymize_embryo,
    anonymize_training_tables,
    build_b1_causal_stream,
)
from embryo4d.eval.constants import (
    B1_UNMATCHED_PREFIX,
    B1_COVERAGE_THRESHOLD,
    CONTACT_THRESHOLD_PRIMARY_UM2,
    CONTACT_THRESHOLD_SENSITIVITY_UM2,
    DEFAULT_SEEDS,
    DELTA_PRIMARY,
    DELTA_SENSITIVITY,
    GUARDRAIL_MAX_STAGE_MEDIAN_EXCESS,
    M_DEFAULT,
    M_REFERENCE_R,
    P3_KNN_K,
    STAGES_MIN,
    build_loocv_folds,
    make_sample_seeds,
)
from embryo4d.eval.matching import B1MatchResult, solve_b1_tree_dp
from embryo4d.eval.metrics import (
    aggregate_across_stages,
    build_training_knn_graph,
    calibrate_db_for_fold,
    compute_centroid_error_stage,
    compute_chirality_pass_rate,
    compute_coverage_and_width_stage,
    compute_envelope_oob_rate,
    compute_full_vector_p3_stage,
    compute_local_knn_p3_stage,
    compute_overlap_rate,
    compute_pairwise_distance_rms_stage,
    compute_stage_rmse_sample_vs_sample,
    compute_variance_rank_corr_stage,
    contact_f1_jaccard,
    delaunay_contact_edges,
    evaluate_heldout_frames,
    precompute_true_delaunay_for_stages,
)
from embryo4d.eval.stats import (
    embryo_bootstrap_ci,
    exact_sign_test,
    exact_wilcoxon_signed_rank,
    holm_bonferroni,
)


def _extract_true_stage_positions(
    traj_df: pd.DataFrame,
    eval_frames_df: pd.DataFrame,
    stages: tuple[int, ...] = STAGES_MIN,
) -> dict[tuple[str, int], dict[str, np.ndarray]]:
    """Return `{(embryo, stage_min): {cell: body_xyz_fixed}}`."""
    ef_map = {
        (str(r.embryo), int(r.stage_min)): int(r.frame)
        for r in eval_frames_df.itertuples(index=False)
    }
    out: dict[tuple[str, int], dict[str, np.ndarray]] = {}
    for emb, grp in traj_df.groupby("embryo", sort=True):
        emb_s = str(emb)
        need = {ef_map[(emb_s, s)] for s in stages if (emb_s, s) in ef_map}
        sub = grp[grp["frame"].isin(need)]
        by_f: dict[int, dict[str, np.ndarray]] = {}
        for f, fgrp in sub.groupby("frame", sort=False):
            arr = fgrp[["ap", "lr", "dv"]].to_numpy(dtype=np.float64)
            by_f[int(f)] = dict(zip(fgrp["cell"].astype(str).tolist(), arr))
        for s in stages:
            if (emb_s, s) in ef_map:
                out[(emb_s, s)] = by_f[ef_map[(emb_s, s)]]
    return out


def _compute_train_stage_means_and_vars(
    train_embryos: list[str],
    true_stage_pos: dict[tuple[str, int], dict[str, np.ndarray]],
    frame: str,
    stages: tuple[int, ...] = STAGES_MIN,
) -> tuple[dict[int, dict[str, np.ndarray]], dict[int, dict[str, float]]]:
    """Compute per-stage training mean coordinates (for P3 k-NN graph) and training cell variances (for Spearman rho)."""
    means_by_s: dict[int, dict[str, np.ndarray]] = {}
    vars_by_s: dict[int, dict[str, float]] = {}

    for s in stages:
        per_cell: dict[str, list[np.ndarray]] = {}
        for emb in train_embryos:
            pmap = true_stage_pos[(emb, int(s))]
            if frame == "centered" and pmap:
                cent = np.mean(list(pmap.values()), axis=0)
                for c, p in pmap.items():
                    per_cell.setdefault(c, []).append(p - cent)
            else:
                for c, p in pmap.items():
                    per_cell.setdefault(c, []).append(p)
        means_by_s[int(s)] = {c: np.mean(vs, axis=0) for c, vs in per_cell.items()}
        vars_by_s[int(s)] = {
            c: float(np.sum(np.var(np.stack(vs, axis=0), axis=0, ddof=1)))
            for c, vs in per_cell.items()
            if len(vs) >= 10
        }
    return means_by_s, vars_by_s


def _samples_df_to_stage_dicts(
    samples_df: pd.DataFrame,
    t_to_stage: dict[float, int],
    n_samples: int,
) -> dict[int, list[dict[str, np.ndarray]]]:
    """Convert `sample_id, cell_key, t_min, ap, lr, dv` DataFrame into `{stage: [sample_0_dict, ..., sample_{M-1}_dict]}`."""
    stages = sorted(set(t_to_stage.values()))
    out: dict[int, list[dict[str, np.ndarray]]] = {s: [{} for _ in range(n_samples)] for s in stages}
    if samples_df.empty:
        return out

    # Round t_min to 6 decimals for robust float lookup
    rounded_map = {round(float(tv), 6): int(s) for tv, s in t_to_stage.items()}
    sids = samples_df["sample_id"].to_numpy(dtype=np.int64)
    keys = samples_df["cell_key"].astype(str).tolist()
    ts = samples_df["t_min"].to_numpy(dtype=np.float64)
    xyz = samples_df[["ap", "lr", "dv"]].to_numpy(dtype=np.float64)

    for i in range(len(samples_df)):
        st = rounded_map.get(round(float(ts[i]), 6))
        if st is not None:
            sid = int(sids[i])
            if sid < 0 or sid >= n_samples:
                raise ValueError(f"sample_id {sid} outside 0..{n_samples - 1}")
            out[st][sid][keys[i]] = xyz[i]
    return out


def _validate_sample_output_completeness(
    samples_df: pd.DataFrame,
    expected_by_time: dict[float, tuple[str, ...] | set[str]],
    *,
    generator: str,
    embryo: str,
    frame: str,
    mode: str,
    n_samples: int | None = None,
) -> None:
    """Reject raw generator output whose per-sample cell set is not exactly the expected set."""
    expected = {round(float(t), 6): set(map(str, cells)) for t, cells in expected_by_time.items()}
    sample_ids = set(range(int(n_samples))) if n_samples is not None else set()
    if not samples_df.empty:
        sample_ids.update(samples_df["sample_id"].astype(int).unique().tolist())
    if not sample_ids and n_samples is None:
        sample_ids = {0}

    if not samples_df.empty:
        coords = samples_df[["ap", "lr", "dv"]].to_numpy(dtype=np.float64)
        if not np.isfinite(coords).all():
            raise ValueError(
                f"Output completeness violation: generator={generator}, embryo={embryo}, mode={mode}, "
                f"frame={frame}, sample=all, time=all, missing=[], extra=[non_finite_coordinates]"
            )
        sid_raw = samples_df["sample_id"].to_numpy()
        sid_int = sid_raw.astype(np.int64)
        if not np.array_equal(sid_raw.astype(np.float64), sid_int.astype(np.float64)):
            raise ValueError(
                f"Output completeness violation: generator={generator}, embryo={embryo}, mode={mode}, "
                f"frame={frame}, sample=all, time=all, missing=[], extra=[non_integer_sample_id]"
            )
        if n_samples is not None:
            bad_ids = sorted(set(sid_int.tolist()) - set(range(int(n_samples))))
            if bad_ids:
                raise ValueError(
                    f"Output completeness violation: generator={generator}, embryo={embryo}, mode={mode}, "
                    f"frame={frame}, sample={bad_ids}, time=all, missing=[], extra=[sample_id_out_of_range]"
                )

    grouped: dict[tuple[int, float], list[str]] = {}
    if not samples_df.empty:
        for (sample_id, t_min), grp in samples_df.groupby(["sample_id", "t_min"], sort=False):
            grouped.setdefault((int(sample_id), round(float(t_min), 6)), []).extend(
                grp["cell_key"].astype(str).tolist()
            )

    observed_times = {t for _, t in grouped}
    unknown_times = sorted(observed_times - set(expected))
    if unknown_times:
        raise ValueError(
            f"Output completeness violation: generator={generator}, embryo={embryo}, mode={mode}, "
            f"frame={frame}, sample=all, time={unknown_times}, missing=[], extra=[unexpected_time]"
        )

    for sample_id in sorted(sample_ids):
        for t_min, expected_cells in sorted(expected.items()):
            observed = grouped.get((int(sample_id), t_min), [])
            observed_set = set(observed)
            missing = sorted(expected_cells - observed_set)
            extra = sorted(observed_set - expected_cells)
            if len(observed) != len(observed_set):
                extra.append("<duplicate_cell>")
            if missing or extra:
                raise ValueError(
                    f"Output completeness violation: generator={generator}, embryo={embryo}, mode={mode}, "
                    f"frame={frame}, sample={sample_id}, time={t_min:g}, missing={missing}, extra={extra}"
                )


def _expected_b2_output_times(test_inputs: B2TestInputs) -> dict[float, tuple[str, ...]]:
    return {float(t_min): tuple(active_cells) for _, _, t_min, active_cells in test_inputs.eval_schedule}


def _expected_b1_output_times(events: tuple[Any, ...]) -> dict[float, tuple[str, ...]]:
    return {
        float(ev.t_min): tuple(ev.active_keys)
        for ev in events
        if isinstance(ev, CausalEvalQuery)
    }


P2_B1_GENERATORS = ("L2_pooled_B1",)


def _run_b1_push_generator(
    generator: BaseGenerator,
    t0_state: dict[str, np.ndarray],
    t0_generations: dict[str, int],
    events: tuple[Any, ...],
    M: int,
    seeds: list[int],
) -> pd.DataFrame:
    """Run a causal generator while keeping the complete event stream evaluator-side."""
    t0_state = {str(k): np.array(v, dtype=np.float64, copy=True) for k, v in t0_state.items()}
    t0_generations = dict(t0_generations)
    handler = generator.start_b1(t0_state, t0_generations, M, seeds)
    outputs: list[pd.DataFrame] = []
    for ev in events:
        out = handler.on_event(ev)
        if out is not None:
            outputs.append(out)
    if not outputs:
        return pd.DataFrame(columns=["sample_id", "cell_key", "t_min", "ap", "lr", "dv"])
    return pd.concat(outputs, ignore_index=True)


def _apply_b1_matching_to_samples(
    raw_stage_dicts: dict[int, list[dict[str, np.ndarray]]],
    true_by_stage: dict[int, dict[str, np.ndarray]],
    anon_map: EmbryoAnonymization,
    stages: tuple[int, ...] = STAGES_MIN,
    rs_by_stage: dict[int, float] | None = None,
) -> tuple[dict[int, list[dict[str, np.ndarray]]], list[B1MatchResult]]:
    """Run bottom-up tree DP ONCE per sample (centered frame across S) and remap all stages with that single pi."""
    n_samples = len(raw_stage_dicts[stages[0]])
    mapped: dict[int, list[dict[str, np.ndarray]]] = {int(s): [{} for _ in range(n_samples)] for s in stages}
    match_results: list[B1MatchResult] = []

    for m in range(n_samples):
        sample_m_by_s = {int(s): raw_stage_dicts[int(s)][m] for s in stages}
        res = solve_b1_tree_dp(
            sample_by_stage=sample_m_by_s,
            true_by_stage=true_by_stage,
            anon_children=anon_map.anon_children,
            true_children=anon_map.true_children,
            swappable_true_mothers=anon_map.swappable_true_mothers,
            anon_to_true_orig=anon_map.anon_to_true,
            stages=stages,
            rs_by_stage=rs_by_stage,
        )
        match_results.append(res)
        pi = res.anon_to_true
        for s in stages:
            s_i = int(s)
            mapped[s_i][m] = _map_b1_sample_stage(sample_m_by_s[s_i], pi)
    return mapped, match_results


def _map_b1_sample_stage(sample_stage: dict[str, np.ndarray], pi: dict[str, str]) -> dict[str, np.ndarray]:
    """Rename matched anonymous keys to true names; keep unmatched generated cells under a sentinel key (v1.0.3)."""
    out: dict[str, np.ndarray] = {}
    for ak, pos in sample_stage.items():
        out[pi[ak] if ak in pi else f"{B1_UNMATCHED_PREFIX}{ak}"] = pos
    return out


def _compute_real_stage_nn_p01(
    true_stage_pos: dict[tuple[str, int], dict[str, np.ndarray]],
    embryos: list[str],
    stages: tuple[int, ...] = STAGES_MIN,
) -> dict[int, float]:
    """Compute data-driven 1st percentile of real inter-nuclear NN distance per stage for overlap rate reference."""
    out: dict[int, float] = {}
    for s in stages:
        dists_all: list[float] = []
        for e in embryos:
            pts = np.array(list(true_stage_pos[(e, int(s))].values()), dtype=np.float64)
            if len(pts) >= 2:
                d, _ = cKDTree(pts).query(pts, k=2)
                dists_all.extend(d[:, 1].tolist())
        out[int(s)] = float(np.percentile(dists_all, 1)) if dists_all else 2.0
    return out


def _evaluate_single_step_division_axes(
    generator: BaseGenerator,
    mode: str,
    frame: str,
    test_emb: str,
    et: pd.DataFrame,
    ec: pd.DataFrame,
    ee: pd.DataFrame,
    last_frame: int,
    seeds: list[int],
    M: int,
    anon_map: EmbryoAnonymization | None = None,
    pi_list: list[dict[str, str]] | None = None,
    exclude_fate_conflict: bool = False,
    fate_h_map: dict[str, str] | None = None,
    last_n_frames: int = 2,
) -> dict[str, Any]:
    """Evaluate single-step division axis angular error (B1 unsigned 0-90 deg, B2 directed 0-180 deg)
    plus strongly oblique division subset (> 45 deg unsigned angle to named letter_axis)."""
    flagged = flag_division_events(ee, {test_emb: last_frame}, fate_h_map=fate_h_map, last_n_frames=last_n_frames)
    keep = (~flagged["late_unconfirmed"].to_numpy(dtype=bool)) & (flagged["t_div_min"].to_numpy(dtype=np.float64) > 0.0)
    if exclude_fate_conflict:
        keep = keep & (~flagged["fate_conflict"].to_numpy(dtype=bool))
    ev = flagged.loc[keep].reset_index(drop=True)
    if ev.empty:
        return {"n_divisions": 0, "mean_angle_deg": float("nan"), "oblique_mean_angle_deg": float("nan")}

    # True directed sister unit vectors (in body axes; centering cancels out on d2 - d1!)
    true_vecs = directed_sister_vectors_all(ev)
    true_units = true_vecs / np.linalg.norm(true_vecs, axis=1, keepdims=True)
    axis_to_idx = {"ap": 0, "lr": 1, "dv": 2}
    is_oblique = np.zeros(len(ev), dtype=bool)
    for i, r in enumerate(ev.itertuples(index=False)):
        ax = str(r.letter_axis)
        if ax in axis_to_idx:
            ang = float(np.degrees(np.arccos(np.clip(abs(true_units[i, axis_to_idx[ax]]), 0.0, 1.0))))
            is_oblique[i] = ang > 45.0

    # Unique birth frames where divisions occur (up to 200 min or all confirmed divisions)
    frame_t_map = et.groupby("frame")["t_min"].first().to_dict()
    birth_frames = sorted(ev["birth_frame"].astype(int).unique().tolist())
    eval_frames = [(None, fr, float(frame_t_map[fr])) for fr in birth_frames]

    if mode == "B1":
        assert anon_map is not None
        t0_state, t0_generations, events = build_b1_causal_stream(
            test_emb, et, ec, ee, eval_frames, anon_map, frame=frame
        )
        pred_df = _run_b1_push_generator(generator, t0_state, t0_generations, events, M, seeds)
        _validate_sample_output_completeness(
            pred_df,
            _expected_b1_output_times(events),
            generator=generator.name,
            embryo=test_emb,
            frame=frame,
            mode=mode,
            n_samples=M,
        )
    else:
        b2_in = build_b2_test_inputs(test_emb, et, ec, ee, eval_frames, frame=frame)
        pred_df = generator.sample(b2_in, M=M, seeds=seeds)
        _validate_sample_output_completeness(
            pred_df,
            _expected_b2_output_times(b2_in),
            generator=generator.name,
            embryo=test_emb,
            frame=frame,
            mode=mode,
            n_samples=M,
        )

    # Index generated positions by (round(t_min, 6), sample_id) -> {cell_key: xyz}
    by_t_m: dict[tuple[float, int], dict[str, np.ndarray]] = {}
    for (tv, sid), grp in pred_df.groupby(["t_min", "sample_id"], sort=False):
        tk = round(float(tv), 6)
        coords = grp[["ap", "lr", "dv"]].to_numpy(dtype=np.float64)
        by_t_m[(tk, int(sid))] = dict(zip(grp["cell_key"].astype(str).tolist(), coords))

    from embryo4d.baselines.l2 import _positive_daughter_is_d1

    all_angles: list[float] = []
    oblique_angles: list[float] = []
    for i, r in enumerate(ev.itertuples(index=False)):
        tk = round(float(frame_t_map[int(r.birth_frame)]), 6)
        d1, d2 = str(r.daughter_1), str(r.daughter_2)
        l_axis = str(r.letter_axis)
        pos_is_d1 = _positive_daughter_is_d1(d1, d2, l_axis)
        u_true = true_units[i]

        ev_angles: list[float] = []
        for m in range(int(M)):
            pmap = by_t_m.get((tk, m), {})
            if mode == "B1" and pi_list is not None:
                pmap_true = {pi_list[m][ak]: p for ak, p in pmap.items() if ak in pi_list[m]}
            else:
                pmap_true = pmap
            if d1 not in pmap_true or d2 not in pmap_true:
                continue
            p_vec = (pmap_true[d1] - pmap_true[d2]) if pos_is_d1 else (pmap_true[d2] - pmap_true[d1])
            nrm = float(np.linalg.norm(p_vec))
            if nrm <= 1e-12:
                continue
            u_pred = p_vec / nrm
            dot = float(np.dot(u_pred, u_true))
            if mode == "B1":
                ang = float(np.degrees(np.arccos(np.clip(abs(dot), 0.0, 1.0))))
            else:
                ang = float(np.degrees(np.arccos(np.clip(dot, -1.0, 1.0))))
            ev_angles.append(ang)

        if ev_angles:
            mean_ev_ang = float(np.mean(ev_angles))
            all_angles.append(mean_ev_ang)
            if is_oblique[i]:
                oblique_angles.append(mean_ev_ang)

    return {
        "n_divisions": int(len(all_angles)),
        "n_oblique": int(len(oblique_angles)),
        "mean_angle_deg": float(np.mean(all_angles)) if all_angles else float("nan"),
        "median_angle_deg": float(np.median(all_angles)) if all_angles else float("nan"),
        "oblique_mean_angle_deg": float(np.mean(oblique_angles)) if oblique_angles else float("nan"),
        "oblique_median_angle_deg": float(np.median(oblique_angles)) if oblique_angles else float("nan"),
    }


_WORKER_CTX: dict[str, Any] = {}


def _init_fold_worker(ctx: dict[str, Any]) -> None:
    """Initialize read-only per-process context once per worker for macOS spawn safety."""
    global _WORKER_CTX
    _WORKER_CTX = ctx


def _safe_nanmean(d_vals: dict[Any, float]) -> float:
    arr = [v for v in d_vals.values() if np.isfinite(v)]
    return float(np.mean(arr)) if arr else float("nan")


def compute_p1_delta(
    sample_rmse_by_stage: dict[int, float],
    reference_rmse_by_stage: dict[int, float],
    rs_by_stage: dict[int, float],
    n_cells_by_stage: dict[int, int],
    stages: tuple[int, ...] = STAGES_MIN,
) -> dict[str, Any]:
    """Compute P1's normalized per-stage excess and its time/stage aggregates."""
    stage_set = set(int(s) for s in stages)
    available = set(sample_rmse_by_stage) & set(reference_rmse_by_stage) & set(rs_by_stage)
    missing = sorted(stage_set - available)
    if missing:
        raise ValueError(f"P1 delta inputs are missing evaluation stages: {missing}")
    delta_by_stage = {
        int(s): (float(sample_rmse_by_stage[int(s)]) - float(reference_rmse_by_stage[int(s)]))
        / float(rs_by_stage[int(s)])
        for s in stages
    }
    aggregate = aggregate_across_stages(delta_by_stage, n_cells_by_stage, stages)
    return {"by_stage": delta_by_stage, **aggregate}


def _run_single_fold_frame(task: tuple[str, dict[str, Any]]) -> dict[str, Any]:
    """Execute one independent `(frame, fold)` evaluation unit and return deterministic fold results."""
    frame, fold = task
    ctx = _WORKER_CTX
    traj_df: pd.DataFrame = ctx["traj_df"]
    cells_df: pd.DataFrame = ctx["cells_df"]
    events_df: pd.DataFrame = ctx["events_df"]
    traj_by_emb: dict[str, pd.DataFrame] = ctx["traj_by_emb"]
    cells_by_emb: dict[str, pd.DataFrame] = ctx["cells_by_emb"]
    events_by_emb: dict[str, pd.DataFrame] = ctx["events_by_emb"]
    ef_by_emb: dict[str, pd.DataFrame] = ctx["ef_by_emb"]
    true_stage_pos: dict[tuple[str, int], dict[str, np.ndarray]] = ctx["true_stage_pos"]
    real_nn_p01: dict[int, float] = ctx["real_nn_p01"]
    p4_cache: dict[tuple[str, int], dict[str, Any]] = ctx["p4_cache"]
    p4_calib_by_fold: dict[str, dict[str, Any]] = ctx["p4_calib_by_fold"]
    p4_thresholds: tuple[float, ...] = ctx["p4_thresholds"]
    rs_tables: dict[str, Any] = ctx["rs_tables"]
    selected_roots: list[str] = ctx["selected_roots"]
    subtree_desc: dict[str, set[str]] = ctx["subtree_desc"]
    all_holdout_desc: set[str] = ctx["all_holdout_desc"]
    root_div_t: dict[tuple[str, str], float] = ctx["root_div_t"]
    test_anon_maps: dict[str, EmbryoAnonymization] = ctx["test_anon_maps"]
    envelopes_by_embryo: dict[str, dict[str, Any]] = ctx["envelopes_by_embryo"]
    fate_h_map: dict[str, str] = ctx["fate_h_map"]
    last_frames_all: dict[str, int] = ctx["last_frames_all"]
    reg: dict[str, Any] = ctx["reg"]
    used_seeds: dict[str, int] = ctx["used_seeds"]
    stages: tuple[int, ...] = ctx["stages"]
    compute_secondary_for: tuple[str, ...] = ctx["compute_secondary_for"]
    gen_seed_idx: dict[str, int] = ctx["gen_seed_idx"]

    rs_map = rs_tables["r_s_centered_um"] if frame == "centered" else rs_tables["r_s_fixed_um"]
    gen_names = ("R", "L0", "L0_mean", "L1", "L2", "L2_B1")

    fold_id = int(fold["fold_id"])
    test_e = fold["test_embryo"]
    train_es = fold["train_embryos"]

    et = traj_by_emb[test_e]
    ec = cells_by_emb[test_e]
    ee = events_by_emb[test_e]
    ef_e = ef_by_emb[test_e]
    eval_frames_list = [
        (int(r.stage_min), int(r.frame), float(r.t_min)) for r in ef_e.itertuples(index=False)
    ]
    t_to_stage = {float(r.t_min): int(r.stage_min) for r in ef_e.itertuples(index=False)}
    n_cells_by_s = {int(r.stage_min): int(r.n_cells) for r in ef_e.itertuples(index=False)}
    stage_t_eval = {int(r.stage_min): float(r.t_min) for r in ef_e.itertuples(index=False)}
    true_by_s = {int(s): true_stage_pos[(test_e, int(s))] for s in stages}

    # Training mean coords & variances for P3 k-NN graph & Spearman rho
    train_means_by_s, train_vars_by_s = _compute_train_stage_means_and_vars(
        train_es, true_stage_pos, frame=frame, stages=stages
    )
    p3_knn_edges_by_s = {
        int(s): build_training_knn_graph(train_means_by_s[int(s)], list(true_by_s[int(s)].keys()), k=P3_KNN_K)
        for s in stages
    }

    # Prepare B2 training tables & test inputs
    train_b2 = prepare_train_tables(
        traj_df, cells_df, events_df, train_es, frame=frame, mode="B2"
    )
    b2_test = build_b2_test_inputs(test_e, et, ec, ee, eval_frames_list, frame=frame)

    # Prepare B1 anonymized training tables & evaluator-owned causal reveal stream
    b1_traj, b1_cells, b1_events, _ = anonymize_training_tables(
        train_b2.trajectories,
        train_b2.cells,
        train_b2.events,
        base_seed=used_seeds["b1_anonymization_base"] + 1000 + fold_id,
    )
    b1_events = flag_division_events(b1_events, train_b2.last_frames, last_n_frames=2)
    # Keep true mother names parallel to b1_events strictly inside evaluator for L1 same-name diagnostic!
    true_train_mothers_parallel: list[str] = []
    for emb_tr in sorted(train_b2.trajectories["embryo"].astype(str).unique().tolist()):
        ee_tr = train_b2.events[train_b2.events["embryo"] == emb_tr]
        ee_tr_post = ee_tr[ee_tr["t_div_min"] > 0.0]
        true_train_mothers_parallel.extend(ee_tr_post["mother"].astype(str).tolist())

    train_b1 = prepare_train_tables(
        b1_traj, b1_cells, b1_events, train_es, frame="fixed", mode="B1"
    )
    if len(true_train_mothers_parallel) != len(train_b1.events):
        raise RuntimeError(
            f"B1 event alignment mismatch: {len(true_train_mothers_parallel)} vs {len(train_b1.events)}"
        )
    train_b1.frame = frame
    b1_t0_state, b1_t0_generations, b1_events = build_b1_causal_stream(
        test_e, et, ec, ee, eval_frames_list, test_anon_maps[test_e], frame=frame
    )

    samples_by_gen: dict[str, dict[int, list[dict[str, np.ndarray]]]] = {}
    b1_match_meta: dict[str, list[B1MatchResult]] = {}
    fitted_gens: dict[str, BaseGenerator] = {}

    # 1) R (M=16)
    gen_r = ReferenceRGenerator()
    gen_r.fit(train_b2, reg, mode="B2", frame=frame)
    seeds_r = make_sample_seeds(used_seeds["sampling_base"], fold_id, gen_seed_idx["R"], M_REFERENCE_R)
    df_r = gen_r.sample(b2_test, M=M_REFERENCE_R, seeds=seeds_r)
    _validate_sample_output_completeness(
        df_r, _expected_b2_output_times(b2_test), generator="R", embryo=test_e,
        frame=frame, mode="B2", n_samples=M_REFERENCE_R
    )
    samples_by_gen["R"] = _samples_df_to_stage_dicts(df_r, t_to_stage, M_REFERENCE_R)
    fitted_gens["R"] = gen_r

    # 2) L0 (M=32)
    gen_l0 = L0Generator(deterministic_mean=False)
    gen_l0.fit(train_b2, reg, mode="B2", frame=frame)
    seeds_l0 = make_sample_seeds(used_seeds["sampling_base"], fold_id, gen_seed_idx["L0"], M_DEFAULT)
    df_l0 = gen_l0.sample(b2_test, M=M_DEFAULT, seeds=seeds_l0)
    _validate_sample_output_completeness(
        df_l0, _expected_b2_output_times(b2_test), generator="L0", embryo=test_e,
        frame=frame, mode="B2", n_samples=M_DEFAULT
    )
    samples_by_gen["L0"] = _samples_df_to_stage_dicts(df_l0, t_to_stage, M_DEFAULT)
    fitted_gens["L0"] = gen_l0

    # 3) L0_mean (M=32)
    gen_l0m = L0Generator(deterministic_mean=True)
    gen_l0m.fit(train_b2, reg, mode="B2", frame=frame)
    seeds_l0m = make_sample_seeds(used_seeds["sampling_base"], fold_id, gen_seed_idx["L0_mean"], M_DEFAULT)
    df_l0m = gen_l0m.sample(b2_test, M=M_DEFAULT, seeds=seeds_l0m)
    _validate_sample_output_completeness(
        df_l0m, _expected_b2_output_times(b2_test), generator="L0_mean", embryo=test_e,
        frame=frame, mode="B2", n_samples=M_DEFAULT
    )
    samples_by_gen["L0_mean"] = _samples_df_to_stage_dicts(df_l0m, t_to_stage, M_DEFAULT)
    fitted_gens["L0_mean"] = gen_l0m

    # 4) L1 (B1, M=32)
    gen_l1 = L1Generator()
    gen_l1.fit(train_b1, reg, mode="B1", frame=frame)
    l1_sigmas_fold = gen_l1.get_registered_sigmas()
    seeds_l1 = make_sample_seeds(used_seeds["sampling_base"], fold_id, gen_seed_idx["L1"], M_DEFAULT)
    df_l1 = _run_b1_push_generator(
        gen_l1, b1_t0_state, b1_t0_generations, b1_events, M_DEFAULT, seeds_l1
    )
    _validate_sample_output_completeness(
        df_l1, _expected_b1_output_times(b1_events), generator="L1", embryo=test_e,
        frame=frame, mode="B1", n_samples=M_DEFAULT
    )
    raw_l1 = _samples_df_to_stage_dicts(df_l1, t_to_stage, M_DEFAULT)
    mapped_l1, match_l1 = _apply_b1_matching_to_samples(
        raw_l1, true_by_s, test_anon_maps[test_e], stages=stages, rs_by_stage=rs_tables["r_s_centered_um"]
    )
    samples_by_gen["L1"] = mapped_l1
    b1_match_meta["L1"] = match_l1
    fitted_gens["L1"] = gen_l1

    # L1 required same-name neighbor diagnostic
    fold_l1_rollout_same: dict[int, list[float]] = {}
    fold_l1_truepos_same: dict[int, list[float]] = {}
    a2t_test = test_anon_maps[test_e].anon_to_true
    for rec in gen_l1.last_rollout_query_records:
        true_m = a2t_test.get(rec["mother_anon_key"], "")
        nbr_names = [true_train_mothers_parallel[i] for i in rec["neighbor_train_event_indices"]]
        frac_same = float(np.mean([nm == true_m for nm in nbr_names])) if nbr_names else float("nan")
        fold_l1_rollout_same.setdefault(int(rec["mother_generation"]), []).append(frac_same)

    et_f, ee_f = (center_trajectories_and_events(et, ee) if frame == "centered" else (et, ee))
    ee_f_fl = flag_division_events(ee_f, {test_e: last_frames_all[test_e]}, last_n_frames=2)
    ec_gen_map = {str(r.cell): int(r.generation) for r in ec[["cell", "generation"]].itertuples(index=False)}
    for r in ee_f_fl[(~ee_f_fl["late_unconfirmed_2f"]) & (ee_f_fl["t_div_min"] > 0.0)].itertuples(index=False):
        m_true = str(r.mother)
        m_gen = ec_gen_map[m_true]
        m_pos = np.array([r.mother_end_ap, r.mother_end_lr, r.mother_end_dv], dtype=np.float64)
        _, _, nbr_ev_idx = gen_l1.query_division_neighbors_raw(m_pos, float(r.t_div_min), m_gen)
        nbr_names = [true_train_mothers_parallel[int(i)] for i in nbr_ev_idx]
        frac_same = float(np.mean([nm == m_true for nm in nbr_names])) if nbr_names else float("nan")
        fold_l1_truepos_same.setdefault(m_gen, []).append(frac_same)

    # 5) L2 (B2, M=32) and L2_B1
    gen_l2 = L2Generator()
    gen_l2.fit(train_b2, reg, mode="B2", frame=frame)
    seeds_l2 = make_sample_seeds(used_seeds["sampling_base"], fold_id, gen_seed_idx["L2"], M_DEFAULT)
    df_l2 = gen_l2.sample(b2_test, M=M_DEFAULT, seeds=seeds_l2)
    _validate_sample_output_completeness(
        df_l2, _expected_b2_output_times(b2_test), generator="L2", embryo=test_e,
        frame=frame, mode="B2", n_samples=M_DEFAULT
    )
    samples_by_gen["L2"] = _samples_df_to_stage_dicts(df_l2, t_to_stage, M_DEFAULT)
    fitted_gens["L2"] = gen_l2

    t2a_test = test_anon_maps[test_e].true_to_anon
    df_l2_anon = df_l2.copy()
    df_l2_anon["cell_key"] = df_l2_anon["cell_key"].map(t2a_test)
    _validate_sample_output_completeness(
        df_l2_anon, _expected_b1_output_times(b1_events), generator="L2_B1", embryo=test_e,
        frame=frame, mode="B1", n_samples=M_DEFAULT
    )
    raw_l2_b1 = _samples_df_to_stage_dicts(df_l2_anon, t_to_stage, M_DEFAULT)
    mapped_l2_b1, match_l2_b1 = _apply_b1_matching_to_samples(
        raw_l2_b1, true_by_s, test_anon_maps[test_e], stages=stages, rs_by_stage=rs_tables["r_s_centered_um"]
    )
    samples_by_gen["L2_B1"] = mapped_l2_b1
    b1_match_meta["L2_B1"] = match_l2_b1

    # Score P1, P3, P4, and secondary endpoints
    from embryo4d.eval.metrics import delaunay_edge_lengths_all

    fold_per_gen: dict[str, dict[str, Any]] = {}
    for g_name in gen_names:
        s_dicts_by_s = samples_by_gen[g_name]
        rmse_s: dict[int, float] = {}
        mvm_s: dict[int, float] = {}
        p3_loc_s: dict[int, float] = {}
        p3_full_s: dict[int, float] = {}
        p3_pair_s: dict[int, float] = {}
        p3_coverage_s: dict[int, float] = {}
        p3_common_n_s: dict[int, int] = {}
        p3_true_n_s: dict[int, int] = {}
        p4_f1_by_thr: dict[str, dict[int, float]] = {f"{t:.1f}": {} for t in p4_thresholds}
        p4_jac_by_thr: dict[str, dict[int, float]] = {f"{t:.1f}": {} for t in p4_thresholds}

        cov90_s: dict[int, float] = {}
        wid90_s: dict[int, float] = {}
        vrho_s: dict[int, float] = {}
        ov2_s: dict[int, float] = {}
        ovp01_s: dict[int, float] = {}
        oob_s: dict[int, float] = {}
        cent_err_s: dict[int, float] = {}

        do_sec = g_name in compute_secondary_for
        is_b1 = g_name in b1_match_meta

        for s in stages:
            s_i = int(s)
            sd_list = s_dicts_by_s[s_i]
            td = true_by_s[s_i]
            rs_val = float(rs_map[s_i])

            rmse_val, mvm_val = compute_stage_rmse_sample_vs_sample(
                sd_list,
                td,
                frame=frame,
                missing_penalty_r_s=rs_val if is_b1 else None,
                center_each_side_on_all_cells=is_b1,
            )
            rmse_s[s_i] = rmse_val
            mvm_s[s_i] = mvm_val

            common_p3 = set(td.keys())
            for sd in sd_list:
                common_p3 &= set(sd.keys())
            p3_coverage_s[s_i] = float(len(common_p3) / len(td)) if td else 1.0
            p3_common_n_s[s_i] = len(common_p3)
            p3_true_n_s[s_i] = len(td)

            p3_loc_s[s_i] = compute_local_knn_p3_stage(sd_list, td, p3_knn_edges_by_s[s_i], rs_val)
            p3_full_s[s_i] = compute_full_vector_p3_stage(
                sd_list, td, rs_val, frame=frame, center_each_side_on_all_cells=is_b1
            )
            p3_pair_s[s_i] = compute_pairwise_distance_rms_stage(sd_list, td)

            ent = p4_cache[(test_e, s_i)]
            v_eval = ent["v_eval"]
            c_bin = ent["cell_bin"]
            sample_veval_edges: list[dict[tuple[str, str], float]] = []
            if g_name == "L0_mean" and sd_list:
                sd0 = sd_list[0]
                if len(sd0) < 2:
                    ve0: dict[tuple[str, str], float] = {}
                else:
                    names_all = list(sd0.keys())
                    coords_all = np.array([sd0[k] for k in names_all], dtype=np.float64)
                    elens = delaunay_edge_lengths_all(coords_all, names_all)
                    ve0 = {e: d for e, d in elens.items() if (e[0] in v_eval and e[1] in v_eval)}
                sample_veval_edges = [ve0]
            else:
                for sd in sd_list:
                    if len(sd) < 2:
                        sample_veval_edges.append({})
                        continue
                    names_all = list(sd.keys())
                    coords_all = np.array([sd[k] for k in names_all], dtype=np.float64)
                    elens = delaunay_edge_lengths_all(coords_all, names_all)
                    sample_veval_edges.append(
                        {e: d for e, d in elens.items() if (e[0] in v_eval and e[1] in v_eval)}
                    )

            for thr in p4_thresholds:
                thr_k = f"{thr:.1f}"
                db = p4_calib_by_fold[test_e][thr_k]["db_by_bin"][c_bin]
                ref_e = ent["ref_edges_by_thr"][float(thr)]
                f1s = []
                jacs = []
                for velens in sample_veval_edges:
                    pred_e = {e for e, d in velens.items() if d <= db}
                    f1_v, jac_v, _, _, _ = contact_f1_jaccard(pred_e, ref_e)
                    f1s.append(f1_v)
                    jacs.append(jac_v)
                p4_f1_by_thr[thr_k][s_i] = float(np.mean(f1s))
                p4_jac_by_thr[thr_k][s_i] = float(np.mean(jacs))

            if do_sec:
                c90, w90 = compute_coverage_and_width_stage(
                    sd_list, td, frame=frame, center_each_side_on_all_cells=is_b1
                )
                cov90_s[s_i] = c90
                wid90_s[s_i] = w90
                vrho_s[s_i] = compute_variance_rank_corr_stage(
                    sd_list, train_vars_by_s[s_i], frame=frame, center_each_side_on_all_cells=is_b1
                )
                ov2_list = [compute_overlap_rate(np.array(list(sd.values())), 2.0) for sd in sd_list if len(sd) >= 2]
                ovp_list = [compute_overlap_rate(np.array(list(sd.values())), real_nn_p01[s_i]) for sd in sd_list if len(sd) >= 2]
                ov2_s[s_i] = float(np.mean(ov2_list)) if ov2_list else float("nan")
                ovp01_s[s_i] = float(np.mean(ovp_list)) if ovp_list else float("nan")
                if frame == "fixed":
                    oob_list = [
                        compute_envelope_oob_rate(np.array(list(sd.values())), envelopes_by_embryo[test_e])
                        for sd in sd_list if len(sd) > 0
                    ]
                    oob_s[s_i] = float(np.mean(oob_list)) if oob_list else float("nan")
                    cent_err_s[s_i] = compute_centroid_error_stage(
                        sd_list, td, center_each_side_on_all_cells=is_b1
                    )
                else:
                    oob_list = [
                        compute_envelope_oob_rate(np.array(list(sd.values())), envelopes_by_embryo[test_e])
                        for sd in sd_list if len(sd) > 0
                    ]
                    oob_s[s_i] = float(np.mean(oob_list)) if oob_list else float("nan")

        chirality = compute_chirality_pass_rate(s_dicts_by_s[10]) if do_sec else float("nan")

        div_axis_res = None
        if frame == "centered" and g_name in ("R", "L0", "L1", "L2"):
            g_obj = fitted_gens[g_name]
            g_mode = "B1" if g_name == "L1" else "B2"
            g_M = M_REFERENCE_R if g_name == "R" else M_DEFAULT
            g_seeds = make_sample_seeds(used_seeds["sampling_base"], fold_id, gen_seed_idx[g_name], g_M)
            pi_l = [mr.anon_to_true for mr in b1_match_meta["L1"]] if g_name == "L1" else None
            div_axis_res = _evaluate_single_step_division_axes(
                generator=g_obj,
                mode=g_mode,
                frame=frame,
                test_emb=test_e,
                et=et,
                ec=ec,
                ee=ee,
                last_frame=last_frames_all[test_e],
                seeds=g_seeds,
                M=g_M,
                anon_map=test_anon_maps[test_e] if g_name == "L1" else None,
                pi_list=pi_l,
                fate_h_map=fate_h_map,
            )

        rec_out: dict[str, Any] = {
            "rmse_by_stage": rmse_s,
            "rmse_norm_by_stage": {s: rmse_s[s] / float(rs_map[s]) for s in stages},
            "mvm_rmse_by_stage": mvm_s,
            "mvm_rmse_norm_by_stage": {s: mvm_s[s] / float(rs_map[s]) for s in stages},
            "p3_local_by_stage": p3_loc_s,
            "p3_local_agg": aggregate_across_stages(p3_loc_s, n_cells_by_s, stages),
            "p3_full_by_stage": p3_full_s,
            "p3_full_agg": aggregate_across_stages(p3_full_s, n_cells_by_s, stages),
            "p3_pair_rms_by_stage": p3_pair_s,
            "p3_pair_rms_agg": aggregate_across_stages(p3_pair_s, n_cells_by_s, stages),
            "p4_f1_by_thr": {
                tk: {
                    "by_stage": p4_f1_by_thr[tk],
                    "agg": aggregate_across_stages(p4_f1_by_thr[tk], n_cells_by_s, stages),
                }
                for tk in p4_f1_by_thr
            },
            "p4_jaccard_by_thr": {
                tk: {
                    "by_stage": p4_jac_by_thr[tk],
                    "agg": aggregate_across_stages(p4_jac_by_thr[tk], n_cells_by_s, stages),
                }
                for tk in p4_jac_by_thr
            },
            "n_cells_by_stage": n_cells_by_s,
        }
        if g_name in b1_match_meta:
            mrs = b1_match_meta[g_name]
            dp_cov_by_stage = {
                int(s): float(np.mean([mr.dynamic_programming_coverage_by_stage[int(s)] for mr in mrs]))
                for s in stages
            }
            dp_matched_cell_stages_sum = sum(sum(mr.matched_true_cells_by_stage.values()) for mr in mrs)
            dp_true_cell_stages_sum = sum(
                sum(
                    mr.matched_true_cells_by_stage[s] + mr.unmatched_true_cells_by_stage[s]
                    for s in mr.matched_true_cells_by_stage
                )
                for mr in mrs
            )
            dynamic_programming_coverage_pooled = float(
                dp_matched_cell_stages_sum / dp_true_cell_stages_sum
                if dp_true_cell_stages_sum > 0 else 1.0
            )
            p3_common_cells_sum = sum(p3_common_n_s.values())
            p3_true_cells_sum = sum(p3_true_n_s.values())
            p3_coverage_pooled = float(
                p3_common_cells_sum / p3_true_cells_sum
                if p3_true_cells_sum > 0 else 1.0
            )
            dp_cov_stage_macro = float(np.mean(list(dp_cov_by_stage.values())))
            p3_cov_stage_macro = float(np.mean(list(p3_coverage_s.values())))
            rec_out["b1_matching"] = {
                "mean_n_swaps": float(np.mean([x.n_swaps for x in mrs])),
                "mean_matched_fraction": float(np.mean([x.matched_fraction for x in mrs])),
                "min_matched_fraction": float(np.min([x.matched_fraction for x in mrs])),
                "dp_matched_cell_stages_sum": dp_matched_cell_stages_sum,
                "dp_true_cell_stages_sum": dp_true_cell_stages_sum,
                "dynamic_programming_coverage_pooled": dynamic_programming_coverage_pooled,
                "dynamic_programming_coverage_by_stage": dp_cov_by_stage,
                "dynamic_programming_coverage_stage_macro": dp_cov_stage_macro,
                "p3_common_cells_sum": p3_common_cells_sum,
                "p3_true_cells_sum": p3_true_cells_sum,
                "p3_coverage_pooled": p3_coverage_pooled,
                "p3_coverage_by_stage": p3_coverage_s,
                "p3_coverage_stage_macro": p3_cov_stage_macro,
                "coverage_below_0p95": bool(
                    dynamic_programming_coverage_pooled < B1_COVERAGE_THRESHOLD
                    or p3_coverage_pooled < B1_COVERAGE_THRESHOLD
                ),
            }
        if do_sec:
            rec_out["secondary"] = {
                "coverage_90_macro": _safe_nanmean(cov90_s),
                "width_90_um_macro": _safe_nanmean(wid90_s),
                "variance_spearman_macro": _safe_nanmean(vrho_s),
                "overlap_lt_2um_macro": _safe_nanmean(ov2_s),
                "overlap_lt_p01_real_macro": _safe_nanmean(ovp01_s),
                "envelope_oob_macro": _safe_nanmean(oob_s),
                "envelope_oob_by_stage": oob_s,
                "chirality_s10": chirality,
                "centroid_error_um_macro": _safe_nanmean(cent_err_s),
                "centroid_error_by_stage": cent_err_s,
                "division_axis": div_axis_res,
            }
        fold_per_gen[g_name] = rec_out

    # P2 Holdout branches evaluation on this fold
    train_b2_ho = prepare_train_tables(
        traj_df, cells_df, events_df, train_es, frame=frame, mode="B2", drop_descendants=all_holdout_desc
    )
    gen_anc = AncestorExtrapolationGenerator()
    gen_anc.fit(train_b2_ho, reg, mode="B2", frame=frame)
    seeds_anc = make_sample_seeds(used_seeds["sampling_base"], fold_id, gen_seed_idx["ancestor"], M_DEFAULT)
    df_anc = gen_anc.sample(b2_test, M=M_DEFAULT, seeds=seeds_anc)
    _validate_sample_output_completeness(
        df_anc, _expected_b2_output_times(b2_test), generator="ancestor", embryo=test_e,
        frame=frame, mode="B2", n_samples=M_DEFAULT
    )
    samples_anc = _samples_df_to_stage_dicts(df_anc, t_to_stage, M_DEFAULT)

    gen_l2_ho = L2Generator()
    gen_l2_ho.fit(train_b2_ho, reg, mode="B2", frame=frame)
    seeds_l2_ho = make_sample_seeds(used_seeds["sampling_base"], fold_id, gen_seed_idx["L2_pooled"], M_DEFAULT)
    df_l2_ho = gen_l2_ho.sample(b2_test, M=M_DEFAULT, seeds=seeds_l2_ho)
    _validate_sample_output_completeness(
        df_l2_ho, _expected_b2_output_times(b2_test), generator="L2_pooled", embryo=test_e,
        frame=frame, mode="B2", n_samples=M_DEFAULT
    )
    samples_l2_ho = _samples_df_to_stage_dicts(df_l2_ho, t_to_stage, M_DEFAULT)

    df_l2_ho_anon = df_l2_ho.copy()
    df_l2_ho_anon["cell_key"] = df_l2_ho_anon["cell_key"].map(t2a_test)
    _validate_sample_output_completeness(
        df_l2_ho_anon, _expected_b1_output_times(b1_events), generator="L2_pooled_B1", embryo=test_e,
        frame=frame, mode="B1", n_samples=M_DEFAULT
    )
    raw_l2_ho_b1 = _samples_df_to_stage_dicts(df_l2_ho_anon, t_to_stage, M_DEFAULT)
    mapped_l2_ho_b1, match_l2_ho_b1 = _apply_b1_matching_to_samples(
        raw_l2_ho_b1, true_by_s, test_anon_maps[test_e], stages=stages, rs_by_stage=rs_tables["r_s_centered_um"]
    )

    p2_samples_map = {
        "R": samples_by_gen["R"], "ancestor": samples_anc, "L2_pooled": samples_l2_ho,
        "L2_pooled_B1": mapped_l2_ho_b1,
    }
    fold_p2_per_gen: dict[str, dict[str, Any]] = {}
    for p2_g, p2_sdicts in p2_samples_map.items():
        per_root_norm_rmse: dict[str, float] = {}
        per_root_stages: dict[str, list[int]] = {}
        for root in selected_roots:
            t_div_r = root_div_t[(test_e, root)]
            desc = subtree_desc[root]
            st_vals: list[float] = []
            used_s: list[int] = []
            for s in stages:
                s_i = int(s)
                if stage_t_eval[s_i] <= t_div_r:
                    continue
                td = true_by_s[s_i]
                if not (set(td.keys()) & desc):
                    continue
                rmse_r, _ = compute_stage_rmse_sample_vs_sample(
                    p2_sdicts[s_i], td, frame=frame, subset_cells=desc, center_on_all_cells=True,
                    missing_penalty_r_s=float(rs_map[s_i]) if p2_g in P2_B1_GENERATORS else None,
                    center_each_side_on_all_cells=p2_g in P2_B1_GENERATORS,
                )
                if np.isfinite(rmse_r):
                    st_vals.append(rmse_r / float(rs_map[s_i]))
                    used_s.append(s_i)
            per_root_norm_rmse[root] = float(np.mean(st_vals)) if st_vals else float("nan")
            per_root_stages[root] = used_s

        pooled_stage_vals: list[float] = []
        for s in stages:
            s_i = int(s)
            active_ho_desc: set[str] = set()
            for root in selected_roots:
                if stage_t_eval[s_i] > root_div_t[(test_e, root)]:
                    active_ho_desc |= subtree_desc[root]
            td = true_by_s[s_i]
            if not (set(td.keys()) & active_ho_desc):
                continue
            rmse_p, _ = compute_stage_rmse_sample_vs_sample(
                p2_sdicts[s_i], td, frame=frame, subset_cells=active_ho_desc, center_on_all_cells=True,
                missing_penalty_r_s=float(rs_map[s_i]) if p2_g in P2_B1_GENERATORS else None,
                center_each_side_on_all_cells=p2_g in P2_B1_GENERATORS,
            )
            if np.isfinite(rmse_p):
                pooled_stage_vals.append(rmse_p / float(rs_map[s_i]))

        fold_p2_per_gen[p2_g] = {
            "per_root_norm_rmse": per_root_norm_rmse,
            "equal_weight_8_roots_norm_rmse": float(np.mean(list(per_root_norm_rmse.values()))),
            "cell_pooled_norm_rmse": float(np.mean(pooled_stage_vals)) if pooled_stage_vals else float("nan"),
            "per_root_stages": per_root_stages,
        }
        if p2_g == "L2_pooled_B1":
            fold_p2_per_gen["L2_pooled_B1"]["b1_matching"] = {
                "mean_n_swaps": float(np.mean([x.n_swaps for x in match_l2_ho_b1])),
                "dp_matched_cell_stages_sum": int(sum(sum(x.matched_true_cells_by_stage.values()) for x in match_l2_ho_b1)),
                "dp_true_cell_stages_sum": int(sum(
                    sum(x.matched_true_cells_by_stage[s] + x.unmatched_true_cells_by_stage[s] for s in x.matched_true_cells_by_stage)
                    for x in match_l2_ho_b1
                )),
            }

    return {
        "frame": frame,
        "test_e": test_e,
        "l1_sigmas": l1_sigmas_fold,
        "per_gen": fold_per_gen,
        "p2_per_gen": fold_p2_per_gen,
        "l1_rollout_same": fold_l1_rollout_same,
        "l1_truepos_same": fold_l1_truepos_same,
        "r_queries": int(gen_r.n_queries),
        "r_fallbacks": int(gen_r.n_ancestor_fallbacks),
        "l0_unseen": int(gen_l0.n_unseen_fallbacks),
    }


def compute_raw_loo_rmse_over_rs(
    true_stage_pos: dict[tuple[str, int], dict[str, np.ndarray]],
    rs_tables: dict[str, Any],
    embryos: list[str],
    stages: tuple[int, ...] = STAGES_MIN,
) -> dict[str, Any]:
    """Compute wall-clock unaligned (NO phase mapping) leave-one-out ratio per stage for Check 1b-i (v1.0.1).

    For each frame in (`centered`, `fixed`) and each stage `s in stages`:
      ratio(e, s) = mean_{j != e} RMSE(Y_j(s), Y_e(s)) / R_s
    where `RMSE(Y_j(s), Y_e(s))` is computed on pairwise shared cells `set(Y_j(s)) & set(Y_e(s))`
    using the exact same centering rule as `compute_rs_tables` (re-centering each embryo's shared cells
    in `centered` mode; raw fixed coordinates in `fixed` mode).
    """
    out: dict[str, Any] = {}
    embs = sorted(str(e) for e in embryos)
    for frame in ("centered", "fixed"):
        rs_map = rs_tables["r_s_centered_um"] if frame == "centered" else rs_tables["r_s_fixed_um"]
        stage_med: dict[int, float] = {}
        per_emb_by_s: dict[int, dict[str, float]] = {}
        for s in stages:
            s_i = int(s)
            rs_val = float(rs_map[str(s_i)] if str(s_i) in rs_map else rs_map[s_i])
            ratios_e: dict[str, float] = {}
            for i, ei in enumerate(embs):
                di = true_stage_pos[(ei, s_i)]
                rmses_i: list[float] = []
                for j, ej in enumerate(embs):
                    if i == j:
                        continue
                    dj = true_stage_pos[(ej, s_i)]
                    common = sorted(set(di.keys()) & set(dj.keys()))
                    if not common:
                        continue
                    pi = np.array([di[c] for c in common], dtype=np.float64)
                    pj = np.array([dj[c] for c in common], dtype=np.float64)
                    if frame == "centered":
                        pi = pi - pi.mean(axis=0, keepdims=True)
                        pj = pj - pj.mean(axis=0, keepdims=True)
                    rmses_i.append(float(np.sqrt(np.mean(np.sum((pi - pj) ** 2, axis=1)))))
                ratios_e[ei] = float(np.mean(rmses_i) / rs_val) if rmses_i else float("nan")
            vals = [v for v in ratios_e.values() if np.isfinite(v)]
            stage_med[s_i] = float(np.median(vals)) if vals else float("nan")
            per_emb_by_s[s_i] = ratios_e
        med_vals = [v for v in stage_med.values() if np.isfinite(v)]
        out[frame] = {
            "stage_median": stage_med,
            "per_embryo": per_emb_by_s,
            "min_stage_median": float(min(med_vals)) if med_vals else float("nan"),
            "max_stage_median": float(max(med_vals)) if med_vals else float("nan"),
        }
    return out


def evaluate_feasibility_checks_v101(
    results_by_frame: dict[str, Any],
    p4_oracle_by_fold: dict[str, dict[str, Any]],
    raw_loo_rmse_over_rs: dict[str, Any],
    eval_embryos: list[str],
    power_out: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate all 5 T5 feasibility checks strictly per M1 Spec v1.0.1 and ruling
    `docs/reviews/2026-11-24-M1-feasibility-1b-merge-claude.md`.

    Check 1 (v1.0.1):
      - 1a: L0 (same-frame centered) P1 Wilcoxon p < 0.0125 (Delta < 0.25).
      - 1b-i: Primary frame (`centered`) unaligned wall-clock LOO median RMSE/R_s in [0.95, 1.10]
              at every stage (`fixed` frame reported for diagnostics only, not gated).
      - 1b-ii: Both `centered` and `fixed` phase-mapped median RMSE_R/R_s in [0.85, 1.10] at every stage
               (0.85 lower bound set post-hoc after inspecting M1 data solely as a gross-error guard).
    """
    cent = results_by_frame["centered"]
    fix = results_by_frame["fixed"]

    # Check 1a
    p1_l0_p = float(cent["P1"]["L0"]["delta_vs_R_wilcoxon_by_delta"]["0.25"]["p_value"])
    check_1a_pass = p1_l0_p < 0.0125

    # Check 1b-i (centered gated in [0.95, 1.10]; fixed reported only)
    raw_cent_min = float(raw_loo_rmse_over_rs["centered"]["min_stage_median"])
    raw_cent_max = float(raw_loo_rmse_over_rs["centered"]["max_stage_median"])
    raw_fix_min = float(raw_loo_rmse_over_rs["fixed"]["min_stage_median"])
    raw_fix_max = float(raw_loo_rmse_over_rs["fixed"]["max_stage_median"])
    check_1b_i_pass = (0.95 <= raw_cent_min) and (raw_cent_max <= 1.10)

    # Check 1b-ii (both centered and fixed phase-mapped R in [0.85, 1.10])
    r_cent_meds = cent["P1"]["R"]["stage_median_rmse_over_rs"]
    r_fix_meds = fix["P1"]["R"]["stage_median_rmse_over_rs"]
    r_cent_min = float(min(float(v) for v in r_cent_meds.values()))
    r_cent_max = float(max(float(v) for v in r_cent_meds.values()))
    r_fix_min = float(min(float(v) for v in r_fix_meds.values()))
    r_fix_max = float(max(float(v) for v in r_fix_meds.values()))
    check_1b_ii_centered_pass = (0.85 <= r_cent_min) and (r_cent_max <= 1.10)
    check_1b_ii_fixed_pass = (0.85 <= r_fix_min) and (r_fix_max <= 1.10)
    check_1b_ii_pass = check_1b_ii_centered_pass and check_1b_ii_fixed_pass

    check1_pass = check_1a_pass and check_1b_i_pass and check_1b_ii_pass

    # Check 2: P3 (local) & P4 discriminative
    p3_loc_r_p = float(cent["P3"]["R"]["local_wilcoxon_less_vs_L0"]["p_value"])
    p3_full_r_p = float(cent["P3"]["R"]["full_wilcoxon_less_vs_L0"]["p_value"])
    p4_r_p = float(cent["P4"]["R"]["1.0"]["f1_wilcoxon_greater_vs_L0"]["p_value"])
    check2_local_pass = (p3_loc_r_p < 0.0125) and (p4_r_p < 0.0125)
    p3_fallback_triggered = (p3_loc_r_p >= 0.0125) and (p3_full_r_p < 0.0125)

    # Check 3: P2 discriminative
    p2_r_p = float(cent["P2"]["R"]["wilcoxon_less_vs_ancestor"]["p_value"])
    p2_r_mean_diff = float(cent["P2"]["R"]["diff_vs_ancestor_ci"]["mean"])
    check3_pass = (p2_r_p < 0.0125) and (p2_r_mean_diff < 0.0)

    # Check 4: P3 blocks mean collapse
    p3_l0m_p = float(cent["P3"]["L0_mean"]["local_wilcoxon_greater_vs_L0"]["p_value"])
    p3_l0m_full_p = float(cent["P3"]["L0_mean"]["full_wilcoxon_greater_vs_L0"]["p_value"])
    check4_pass = p3_l0m_p < 0.0125

    # Check 5: P4 headroom
    oracle_f1_mean = float(np.mean([p4_oracle_by_fold[e]["1.0"]["oracle_f1_macro"] for e in eval_embryos]))
    r_minus_l0_f1 = float(cent["P4"]["R"]["1.0"]["f1_diff_vs_L0_ci"]["mean"])
    check5_pass = (oracle_f1_mean >= 0.80) and (r_minus_l0_f1 >= 0.05)

    check2_dict: dict[str, Any] = {
        "passed": bool(check2_local_pass),
        "p3_local_R_vs_L0_p": p3_loc_r_p,
        "p3_local_R_vs_L0_diff_mean": float(cent["P3"]["R"]["local_diff_vs_L0_ci"]["mean"]),
        "p3_local_R_vs_L0_cohen_d": float(cent["P3"]["R"]["local_cohen_d_vs_L0"]),
        "p3_full_R_vs_L0_p": p3_full_r_p,
        "p3_full_R_vs_L0_cohen_d": float(cent["P3"]["R"]["full_cohen_d_vs_L0"]),
        "p3_fallback_to_full_triggered": bool(p3_fallback_triggered),
        "p4_R_vs_L0_p": p4_r_p,
        "p4_R_vs_L0_diff_mean": r_minus_l0_f1,
        "criterion": "R beats same-frame L0 on P3 (local) AND P4 with one-sided exact Wilcoxon p < 0.0125",
    }
    if power_out is not None and "mde_intervals" in power_out:
        mde_p3 = power_out["mde_intervals"]["P3"]
        mde_p4 = power_out["mde_intervals"]["P4"]
        p3_abs = abs(check2_dict["p3_local_R_vs_L0_diff_mean"])
        check2_dict.update(
            {
                "p3_r_vs_l0_abs_diff": float(p3_abs),
                "p3_t6_80pct_shift_conservative_r_scale": float(mde_p3["r_scale_mde_80pct_conservative"]),
                "p3_t6_80pct_shift_conservative_l2_scale": float(mde_p3["l2_scale_mde_80pct_conservative"]),
                "p3_t6_80pct_shift_joint_alt_r_scale": float(mde_p3["r_scale_mde_80pct_joint_alt"]),
                "p3_t6_80pct_shift_joint_alt_l2_scale": float(mde_p3["l2_scale_mde_80pct_joint_alt"]),
                "p3_reaches_t6_80pct_r_scale_conservative": bool(p3_abs >= float(mde_p3["r_scale_mde_80pct_conservative"])),
                "p3_reaches_t6_80pct_l2_scale_conservative": bool(p3_abs >= float(mde_p3["l2_scale_mde_80pct_conservative"])),
                "p4_t6_80pct_shift_conservative_r_scale": float(mde_p4["r_scale_mde_80pct_conservative"]),
                "p4_t6_80pct_shift_conservative_l2_scale": float(mde_p4["l2_scale_mde_80pct_conservative"]),
                "p4_t6_80pct_shift_joint_alt_r_scale": float(mde_p4["r_scale_mde_80pct_joint_alt"]),
                "p4_t6_80pct_shift_joint_alt_l2_scale": float(mde_p4["l2_scale_mde_80pct_joint_alt"]),
                "p4_reaches_t6_80pct_r_scale_conservative": bool(r_minus_l0_f1 >= float(mde_p4["r_scale_mde_80pct_conservative"])),
                "p4_reaches_t6_80pct_l2_scale_conservative": bool(r_minus_l0_f1 >= float(mde_p4["l2_scale_mde_80pct_conservative"])),
            }
        )

    return {
        "spec_version": "v1.0.1",
        "check_1_p1_baseline_and_R_sanity": {
            "passed": bool(check1_pass),
            "check_1a_l0_p1_passed": bool(check_1a_pass),
            "l0_p1_delta_mean": float(cent["P1"]["L0"]["delta_vs_R_ci"]["mean"]),
            "l0_p1_wilcoxon_p": p1_l0_p,
            "check_1b_i_raw_loo_centered_passed": bool(check_1b_i_pass),
            "raw_loo_centered_min": raw_cent_min,
            "raw_loo_centered_max": raw_cent_max,
            "raw_loo_fixed_min_report_only": raw_fix_min,
            "raw_loo_fixed_max_report_only": raw_fix_max,
            "check_1b_ii_r_phase_passed": bool(check_1b_ii_pass),
            "check_1b_ii_r_phase_centered_passed": bool(check_1b_ii_centered_pass),
            "check_1b_ii_r_phase_fixed_passed": bool(check_1b_ii_fixed_pass),
            "r_phase_centered_min": r_cent_min,
            "r_phase_centered_max": r_cent_max,
            "r_phase_fixed_min": r_fix_min,
            "r_phase_fixed_max": r_fix_max,
            "post_hoc_note_1b_ii": (
                "The 0.85 lower bound in 1b-ii was set post-hoc after inspecting M1 data per "
                "docs/reviews/2026-11-24-M1-feasibility-1b-merge-claude.md (v1.0.1) solely as a "
                "gross-error guard; it does not affect any primary endpoint hypothesis test."
            ),
            "criterion": (
                "1a: L0 P1 Wilcoxon p < 0.0125 (Delta < 0.25); "
                "1b-i: centered raw wall-clock LOO median RMSE/R_s in [0.95, 1.10] at all stages (fixed reported only); "
                "1b-ii: both centered and fixed phase-mapped median RMSE_R/R_s in [0.85, 1.10] at all stages"
            ),
        },
        "check_2_p3_p4_discriminative": check2_dict,
        "check_3_p2_discriminative": {
            "passed": bool(check3_pass),
            "p2_R_vs_ancestor_diff_mean": p2_r_mean_diff,
            "p2_R_vs_ancestor_p": p2_r_p,
            "p2_R_vs_ancestor_cohen_d": float(cent["P2"]["R"]["cohen_d_vs_ancestor"]),
            "criterion": "R outperforms ancestor extrapolation on holdout subtrees (p < 0.0125)",
        },
        "check_4_p3_blocks_mean_collapse": {
            "passed": bool(check4_pass),
            "p3_local_L0_mean_vs_L0_diff_mean": float(cent["P3"]["L0_mean"]["local_diff_vs_L0_ci"]["mean"]),
            "p3_local_L0_mean_worse_p": p3_l0m_p,
            "p3_full_L0_mean_worse_p": p3_l0m_full_p,
            "criterion": "L0_mean significantly worse than L0 on P3 (one-sided p < 0.0125)",
        },
        "check_5_p4_headroom": {
            "passed": bool(check5_pass),
            "oracle_f1_mean": oracle_f1_mean,
            "r_minus_l0_f1_mean": r_minus_l0_f1,
            "margin_above_0p05": float(r_minus_l0_f1 - 0.05),
            "criterion": "Real-nuclei oracle F1 >= 0.80 AND R - L0 >= 0.05 at 1.0 um^2 threshold",
        },
        "all_5_passed": bool(check1_pass and check2_local_pass and check3_pass and check4_pass and check5_pass),
        "stop_for_author_decision": bool(
            (not (check1_pass and check2_local_pass and check3_pass and check4_pass and check5_pass))
            or p3_fallback_triggered
        ),
    }


def evaluate_all_baselines_m1(
    traj_df: pd.DataFrame,
    cells_df: pd.DataFrame,
    events_df: pd.DataFrame,
    eval_frames_df: pd.DataFrame,
    rs_tables: dict[str, Any],
    holdout_info: dict[str, Any],
    stat_by_embryo: dict[str, pd.DataFrame],
    envelopes_by_embryo: dict[str, dict[str, Any]],
    fate_h_map: dict[str, str],
    transforms_by_embryo: dict[str, dict[str, Any]],
    registration_stub: dict[str, Any] | None = None,
    seeds: dict[str, int] | None = None,
    stages: tuple[int, ...] = STAGES_MIN,
    compute_secondary_for: tuple[str, ...] = ("R", "L0", "L0_mean", "L1", "L2", "L2_B1"),
    subset_folds: list[str] | None = None,
    max_workers: int | None = None,
) -> dict[str, Any]:
    """Run all 6 M1 baselines across 17 LOOCV folds in BOTH `centered` (primary) and `fixed` (sensitivity) frames.

    Also computes:
      - P1, P2 (including L2_pooled vs ancestor and R vs ancestor), P3 (local k-NN + full-vector + pairwise RMS),
        P4 (thresholds 1.0, 0.5, 2.0 um^2 + Jaccard + oracle F1 + sign test);
      - L1 same-name neighbor fraction diagnostic (both rollout and true-position queries);
      - All secondary endpoints with 10,000-resample embryo bootstrap 95% CIs;
      - Held-out frames smoke test on L0 and R;
      - All 5 T5 feasibility checks.
    """
    used_seeds = dict(DEFAULT_SEEDS if seeds is None else seeds)
    reg = registration_stub or {}
    embryos = sorted(traj_df["embryo"].astype(str).unique().tolist())
    all_folds = build_loocv_folds(embryos)
    if subset_folds is not None:
        sub_set = set(subset_folds)
        folds = [f for f in all_folds if f["test_embryo"] in sub_set]
        if not folds:
            raise ValueError(f"subset_folds {subset_folds!r} matched none of {embryos}")
        eval_embryos = [f["test_embryo"] for f in folds]
    else:
        folds = all_folds
        eval_embryos = embryos
    last_frames_all = compute_embryo_last_frames(traj_df)

    true_stage_pos = _extract_true_stage_positions(traj_df, eval_frames_df, stages=stages)
    real_nn_p01 = _compute_real_stage_nn_p01(true_stage_pos, embryos, stages=stages)

    p4_thresholds = (CONTACT_THRESHOLD_PRIMARY_UM2, *CONTACT_THRESHOLD_SENSITIVITY_UM2)
    p4_cache = precompute_true_delaunay_for_stages(
        traj_df=traj_df,
        eval_frames_df=eval_frames_df,
        stat_by_embryo=stat_by_embryo,
        thresholds=p4_thresholds,
    )

    # Holdout branch metadata for P2
    selected_roots: list[str] = list(holdout_info["selected_roots"])
    subtree_desc: dict[str, set[str]] = {
        r: set(holdout_info["subtree_stats"][r]["descendants"]) for r in selected_roots
    }
    all_holdout_desc: set[str] = set(holdout_info["all_holdout_descendants"])

    # Root division times per (embryo, root) so P2 scores strictly AFTER root division
    root_div_t: dict[tuple[str, str], float] = {}
    for r in events_df[events_df["mother"].isin(selected_roots)].itertuples(index=False):
        root_div_t[(str(r.embryo), str(r.mother))] = float(r.t_div_min)

    # Pre-group M0 tables by embryo for speed
    traj_by_emb = {e: g.copy() for e, g in traj_df.groupby("embryo", sort=True)}
    cells_by_emb = {e: g.copy() for e, g in cells_df.groupby("embryo", sort=True)}
    events_by_emb = {e: g.copy() for e, g in events_df.groupby("embryo", sort=True)}
    ef_by_emb = {e: g.sort_values("stage_min").copy() for e, g in eval_frames_df.groupby("embryo", sort=True)}

    # Precompute B1 anonymizations per test embryo (seeded deterministically)
    test_anon_maps: dict[str, EmbryoAnonymization] = {
        e: anonymize_embryo(e, events_by_emb[e], base_seed=used_seeds["b1_anonymization_base"])
        for e in embryos
    }

    # P4 calibration per fold & threshold (independent of centered vs fixed, since Delaunay & distances are translation-invariant!)
    p4_calib_by_fold: dict[str, dict[str, Any]] = {}
    p4_oracle_by_fold: dict[str, dict[str, Any]] = {}
    for fold in folds:
        test_e = fold["test_embryo"]
        train_es = fold["train_embryos"]
        p4_calib_by_fold[test_e] = {}
        p4_oracle_by_fold[test_e] = {}
        for thr in p4_thresholds:
            thr_k = f"{thr:.1f}"
            cal = calibrate_db_for_fold(train_es, p4_cache, threshold_um2=thr, stages=stages)
            p4_calib_by_fold[test_e][thr_k] = cal
            # Evaluate oracle F1 / Jaccard / positive rate on test embryo real nuclei using training-calibrated d_b
            stage_or_f1: dict[int, float] = {}
            stage_or_jac: dict[int, float] = {}
            stage_pos_rate: dict[int, float] = {}
            stage_nv: dict[int, int] = {}
            stage_ne: dict[int, int] = {}
            for s in stages:
                ent = p4_cache[(test_e, int(s))]
                db = cal["db_by_bin"][ent["cell_bin"]]
                pred_e = {e for e, d in ent["true_delaunay_veval_edge_lengths"].items() if d <= db}
                ref_e = ent["ref_edges_by_thr"][float(thr)]
                f1, jac, _, _, _ = contact_f1_jaccard(pred_e, ref_e)
                stage_or_f1[int(s)] = f1
                stage_or_jac[int(s)] = jac
                stage_nv[int(s)] = int(ent["n_v_eval"])
                stage_ne[int(s)] = len(ref_e)
                stage_pos_rate[int(s)] = float(len(ref_e) / ent["max_pairs"]) if ent["max_pairs"] > 0 else float("nan")
            p4_oracle_by_fold[test_e][thr_k] = {
                "oracle_f1_macro": float(np.mean(list(stage_or_f1.values()))),
                "oracle_jaccard_macro": float(np.mean(list(stage_or_jac.values()))),
                "ref_positive_rate_macro": float(np.mean(list(stage_pos_rate.values()))),
                "mean_v_eval_nodes": float(np.mean(list(stage_nv.values()))),
                "mean_ref_edges": float(np.mean(list(stage_ne.values()))),
                "stage_oracle_f1": stage_or_f1,
                "stage_v_eval_nodes": stage_nv,
                "stage_ref_edges": stage_ne,
            }

    # Generator registry index for reproducible sample seeds
    gen_seed_idx = {"L0": 0, "L1": 1, "L2": 2, "ancestor": 3, "R": 4, "L0_mean": 5, "L2_pooled": 6}

    # Dispatch all independent (frame, fold) tasks (in parallel across CPU cores when max_workers > 1)
    shared_ctx: dict[str, Any] = {
        "traj_df": traj_df,
        "cells_df": cells_df,
        "events_df": events_df,
        "traj_by_emb": traj_by_emb,
        "cells_by_emb": cells_by_emb,
        "events_by_emb": events_by_emb,
        "ef_by_emb": ef_by_emb,
        "true_stage_pos": true_stage_pos,
        "real_nn_p01": real_nn_p01,
        "p4_cache": p4_cache,
        "p4_calib_by_fold": p4_calib_by_fold,
        "p4_thresholds": p4_thresholds,
        "rs_tables": rs_tables,
        "selected_roots": selected_roots,
        "subtree_desc": subtree_desc,
        "all_holdout_desc": all_holdout_desc,
        "root_div_t": root_div_t,
        "test_anon_maps": test_anon_maps,
        "envelopes_by_embryo": envelopes_by_embryo,
        "fate_h_map": fate_h_map,
        "last_frames_all": last_frames_all,
        "reg": reg,
        "used_seeds": used_seeds,
        "stages": stages,
        "compute_secondary_for": compute_secondary_for,
        "gen_seed_idx": gen_seed_idx,
    }
    tasks: list[tuple[str, dict[str, Any]]] = [
        (frame, fold) for frame in ("centered", "fixed") for fold in folds
    ]
    n_workers = (
        min(8, os.cpu_count() or 1, len(tasks))
        if max_workers is None
        else max(1, min(int(max_workers), len(tasks)))
    )
    fold_outputs: dict[tuple[str, str], dict[str, Any]] = {}
    if n_workers <= 1:
        _init_fold_worker(shared_ctx)
        for t in tasks:
            res_f = _run_single_fold_frame(t)
            fold_outputs[(res_f["frame"], res_f["test_e"])] = res_f
    else:
        with ProcessPoolExecutor(
            max_workers=n_workers,
            initializer=_init_fold_worker,
            initargs=(shared_ctx,),
        ) as ex:
            for res_f in ex.map(_run_single_fold_frame, tasks):
                fold_outputs[(res_f["frame"], res_f["test_e"])] = res_f

    results_by_frame: dict[str, Any] = {}
    l1_sigmas_by_frame: dict[str, dict[str, Any]] = {}
    l1_same_name_diag_by_frame: dict[str, Any] = {}

    for frame in ("centered", "fixed"):
        rs_map = rs_tables["r_s_centered_um"] if frame == "centered" else rs_tables["r_s_fixed_um"]
        l1_sigmas_by_frame[frame] = {}

        # Per-generator per-embryo storage (reassembled strictly in sorted fold order)
        gen_names = ("R", "L0", "L0_mean", "L1", "L2", "L2_B1")
        per_gen_emb: dict[str, dict[str, dict[str, Any]]] = {g: {} for g in gen_names}
        p2_per_gen_emb: dict[str, dict[str, dict[str, Any]]] = {g: {} for g in ("R", "ancestor", "L2_pooled", "L2_pooled_B1")}

        l1_rollout_same_by_gen: dict[int, list[float]] = {}
        l1_truepos_same_by_gen: dict[int, list[float]] = {}
        r_fallback_total = {"queries": 0, "fallbacks": 0}
        l0_unseen_total = 0

        for fold in folds:
            test_e = fold["test_embryo"]
            res_f = fold_outputs[(frame, test_e)]
            l1_sigmas_by_frame[frame][test_e] = res_f["l1_sigmas"]
            for g_name in gen_names:
                per_gen_emb[g_name][test_e] = res_f["per_gen"][g_name]
            for p2_g in ("R", "ancestor", "L2_pooled", "L2_pooled_B1"):
                p2_per_gen_emb[p2_g][test_e] = res_f["p2_per_gen"][p2_g]
            for g_k, vals in res_f["l1_rollout_same"].items():
                l1_rollout_same_by_gen.setdefault(int(g_k), []).extend(vals)
            for g_k, vals in res_f["l1_truepos_same"].items():
                l1_truepos_same_by_gen.setdefault(int(g_k), []).extend(vals)
            r_fallback_total["queries"] += res_f["r_queries"]
            r_fallback_total["fallbacks"] += res_f["r_fallbacks"]
            l0_unseen_total += res_f["l0_unseen"]

        # --- Aggregate across all 17 embryos for this frame ---
        # Compute P1 Delta_R and Delta_L0 for every generator
        p1_summary: dict[str, Any] = {}
        p3_summary: dict[str, Any] = {}
        p4_summary: dict[str, Any] = {}
        secondary_summary: dict[str, Any] = {}

        for g_name in gen_names:
            delta_r_by_emb: dict[str, float] = {}
            delta_r_agg_by_emb: dict[str, dict[str, float]] = {}
            delta_l0_by_emb: dict[str, float] = {}
            mvm_norm_by_emb: dict[str, float] = {}
            stage_excess_vs_r: dict[int, list[float]] = {int(s): [] for s in stages}
            stage_rmse_norm: dict[int, list[float]] = {int(s): [] for s in stages}

            for e in eval_embryos:
                rec = per_gen_emb[g_name][e]
                rec_r = per_gen_emb["R"][e]
                rec_l0 = per_gen_emb["L0"][e]
                nc = rec["n_cells_by_stage"]
                delta_r = compute_p1_delta(rec["rmse_by_stage"], rec_r["rmse_by_stage"], rs_map, nc, stages)
                delta_l0 = compute_p1_delta(rec["rmse_by_stage"], rec_l0["rmse_by_stage"], rs_map, nc, stages)
                ex_r = delta_r["by_stage"]
                delta_r_by_emb[e] = delta_r["macro"]
                delta_r_agg_by_emb[e] = delta_r
                delta_l0_by_emb[e] = delta_l0["macro"]
                mvm_norm_by_emb[e] = float(np.mean(list(rec["mvm_rmse_norm_by_stage"].values())))
                for s in stages:
                    stage_excess_vs_r[int(s)].append(ex_r[int(s)])
                    stage_rmse_norm[int(s)].append(rec["rmse_norm_by_stage"][int(s)])

            dr_arr = np.array([delta_r_by_emb[e] for e in eval_embryos], dtype=np.float64)
            dl0_arr = np.array([delta_l0_by_emb[e] for e in eval_embryos], dtype=np.float64)
            stage_med_excess = {int(s): float(np.median(stage_excess_vs_r[int(s)])) for s in stages}
            stage_med_norm = {int(s): float(np.median(stage_rmse_norm[int(s)])) for s in stages}

            p1_tests_by_delta = {
                f"{d:.2f}": exact_wilcoxon_signed_rank(dr_arr - d, alternative="less").to_dict()
                for d in (DELTA_PRIMARY, *DELTA_SENSITIVITY)
            }
            p1_summary[g_name] = {
                "delta_vs_R_per_embryo": delta_r_by_emb,
                "delta_vs_R_ci": embryo_bootstrap_ci(dr_arr, seed=used_seeds["bootstrap"]).to_dict(),
                "delta_vs_R_wilcoxon_by_delta": p1_tests_by_delta,
                "delta_vs_R_sensitivity_agg": {
                    k: embryo_bootstrap_ci(
                        [delta_r_agg_by_emb[e][k] for e in eval_embryos], seed=used_seeds["bootstrap"]
                    ).to_dict()
                    for k in ("cell_weighted", "early", "mid", "late")
                },
                "delta_vs_L0_per_embryo": delta_l0_by_emb,
                "delta_vs_L0_ci": embryo_bootstrap_ci(dl0_arr, seed=used_seeds["bootstrap"]).to_dict(),
                "mvm_rmse_norm_ci": embryo_bootstrap_ci(
                    [mvm_norm_by_emb[e] for e in eval_embryos], seed=used_seeds["bootstrap"]
                ).to_dict(),
                "stage_median_excess_vs_R": stage_med_excess,
                "guardrail_max_stage_median_excess": float(max(stage_med_excess.values())),
                "guardrail_passed": bool(max(stage_med_excess.values()) <= GUARDRAIL_MAX_STAGE_MEDIAN_EXCESS),
                "stage_median_rmse_over_rs": stage_med_norm,
                "stage_10_20_detail": {
                    "10": {
                        "median_rmse_over_rs": stage_med_norm[10],
                        "median_excess_vs_R": stage_med_excess[10],
                        "mean_rmse_um": float(np.mean([per_gen_emb[g_name][e]["rmse_by_stage"][10] for e in eval_embryos])),
                    },
                    "20": {
                        "median_rmse_over_rs": stage_med_norm[20],
                        "median_excess_vs_R": stage_med_excess[20],
                        "mean_rmse_um": float(np.mean([per_gen_emb[g_name][e]["rmse_by_stage"][20] for e in eval_embryos])),
                    },
                },
            }

            # P3 summary vs L0
            p3_loc_arr = np.array([per_gen_emb[g_name][e]["p3_local_agg"]["macro"] for e in eval_embryos], dtype=np.float64)
            p3_loc_l0 = np.array([per_gen_emb["L0"][e]["p3_local_agg"]["macro"] for e in eval_embryos], dtype=np.float64)
            p3_full_arr = np.array([per_gen_emb[g_name][e]["p3_full_agg"]["macro"] for e in eval_embryos], dtype=np.float64)
            p3_full_l0 = np.array([per_gen_emb["L0"][e]["p3_full_agg"]["macro"] for e in eval_embryos], dtype=np.float64)
            p3_pair_arr = np.array([per_gen_emb[g_name][e]["p3_pair_rms_agg"]["macro"] for e in eval_embryos], dtype=np.float64)

            diff_loc = p3_loc_arr - p3_loc_l0
            diff_full = p3_full_arr - p3_full_l0
            p3_summary[g_name] = {
                "local_per_embryo": {e: float(p3_loc_arr[i]) for i, e in enumerate(eval_embryos)},
                "local_ci": embryo_bootstrap_ci(p3_loc_arr, seed=used_seeds["bootstrap"]).to_dict(),
                "local_diff_vs_L0_per_embryo": {e: float(diff_loc[i]) for i, e in enumerate(eval_embryos)},
                "local_diff_vs_L0_ci": embryo_bootstrap_ci(diff_loc, seed=used_seeds["bootstrap"]).to_dict(),
                "local_wilcoxon_less_vs_L0": exact_wilcoxon_signed_rank(diff_loc, alternative="less").to_dict(),
                "local_wilcoxon_greater_vs_L0": exact_wilcoxon_signed_rank(diff_loc, alternative="greater").to_dict(),
                "local_cohen_d_vs_L0": float(-np.mean(diff_loc) / np.std(diff_loc, ddof=1)) if len(diff_loc) > 1 and np.std(diff_loc, ddof=1) > 0 else float("nan"),
                "local_sensitivity_agg": {
                    k: embryo_bootstrap_ci(
                        [per_gen_emb[g_name][e]["p3_local_agg"][k] for e in eval_embryos], seed=used_seeds["bootstrap"]
                    ).to_dict()
                    for k in ("cell_weighted", "early", "mid", "late")
                },
                "full_per_embryo": {e: float(p3_full_arr[i]) for i, e in enumerate(eval_embryos)},
                "full_ci": embryo_bootstrap_ci(p3_full_arr, seed=used_seeds["bootstrap"]).to_dict(),
                "full_diff_vs_L0_per_embryo": {e: float(diff_full[i]) for i, e in enumerate(eval_embryos)},
                "full_diff_vs_L0_ci": embryo_bootstrap_ci(diff_full, seed=used_seeds["bootstrap"]).to_dict(),
                "full_wilcoxon_less_vs_L0": exact_wilcoxon_signed_rank(diff_full, alternative="less").to_dict(),
                "full_wilcoxon_greater_vs_L0": exact_wilcoxon_signed_rank(diff_full, alternative="greater").to_dict(),
                "full_cohen_d_vs_L0": float(-np.mean(diff_full) / np.std(diff_full, ddof=1)) if len(diff_full) > 1 and np.std(diff_full, ddof=1) > 0 else float("nan"),
                "pairwise_rms_um_ci": embryo_bootstrap_ci(p3_pair_arr, seed=used_seeds["bootstrap"]).to_dict(),
            }

            # P4 summary vs L0 across all 3 thresholds
            p4_g: dict[str, Any] = {}
            for thr in p4_thresholds:
                tk = f"{thr:.1f}"
                f1_arr = np.array([per_gen_emb[g_name][e]["p4_f1_by_thr"][tk]["agg"]["macro"] for e in eval_embryos], dtype=np.float64)
                f1_l0 = np.array([per_gen_emb["L0"][e]["p4_f1_by_thr"][tk]["agg"]["macro"] for e in eval_embryos], dtype=np.float64)
                jac_arr = np.array([per_gen_emb[g_name][e]["p4_jaccard_by_thr"][tk]["agg"]["macro"] for e in eval_embryos], dtype=np.float64)
                df1 = f1_arr - f1_l0
                p4_g[tk] = {
                    "f1_per_embryo": {e: float(f1_arr[i]) for i, e in enumerate(eval_embryos)},
                    "f1_ci": embryo_bootstrap_ci(f1_arr, seed=used_seeds["bootstrap"]).to_dict(),
                    "jaccard_ci": embryo_bootstrap_ci(jac_arr, seed=used_seeds["bootstrap"]).to_dict(),
                    "f1_diff_vs_L0_per_embryo": {e: float(df1[i]) for i, e in enumerate(eval_embryos)},
                    "f1_diff_vs_L0_ci": embryo_bootstrap_ci(df1, seed=used_seeds["bootstrap"]).to_dict(),
                    "f1_wilcoxon_greater_vs_L0": exact_wilcoxon_signed_rank(df1, alternative="greater").to_dict(),
                    "f1_sign_test_greater_vs_L0": exact_sign_test(df1, alternative="greater").to_dict(),
                    "f1_cohen_d_vs_L0": float(np.mean(df1) / np.std(df1, ddof=1)) if len(df1) > 1 and np.std(df1, ddof=1) > 0 else float("nan"),
                    "f1_sensitivity_agg": {
                        k: embryo_bootstrap_ci(
                            [per_gen_emb[g_name][e]["p4_f1_by_thr"][tk]["agg"][k] for e in eval_embryos],
                            seed=used_seeds["bootstrap"],
                        ).to_dict()
                        for k in ("cell_weighted", "early", "mid", "late")
                    },
                }
            p4_summary[g_name] = p4_g

            # Secondary summary
            if g_name in compute_secondary_for:
                sec_list = [per_gen_emb[g_name][e]["secondary"] for e in eval_embryos]
                sec_out: dict[str, Any] = {
                    k: embryo_bootstrap_ci([x[k] for x in sec_list], seed=used_seeds["bootstrap"]).to_dict()
                    for k in (
                        "coverage_90_macro",
                        "width_90_um_macro",
                        "variance_spearman_macro",
                        "overlap_lt_2um_macro",
                        "overlap_lt_p01_real_macro",
                        "envelope_oob_macro",
                        "chirality_s10",
                        "centroid_error_um_macro",
                    )
                }
                sec_out["centroid_error_by_stage_mean"] = (
                    {
                        int(s): float(np.mean([x["centroid_error_by_stage"][int(s)] for x in sec_list]))
                        for s in stages
                    }
                    if frame == "fixed"
                    else {}
                )
                if frame == "centered" and g_name in ("R", "L0", "L1", "L2"):
                    da_all = [x["division_axis"]["mean_angle_deg"] for x in sec_list if x["division_axis"]]
                    da_obl = [x["division_axis"]["oblique_mean_angle_deg"] for x in sec_list if x["division_axis"]]
                    sec_out["division_axis_mean_deg_ci"] = embryo_bootstrap_ci(da_all, seed=used_seeds["bootstrap"]).to_dict()
                    sec_out["division_axis_oblique_deg_ci"] = embryo_bootstrap_ci(da_obl, seed=used_seeds["bootstrap"]).to_dict()
                if "b1_matching" in per_gen_emb[g_name][eval_embryos[0]]:
                    b1_records = [per_gen_emb[g_name][e]["b1_matching"] for e in eval_embryos]
                    dp_cov_by_stage = {
                        int(s): float(np.mean([rec["dynamic_programming_coverage_by_stage"][int(s)] for rec in b1_records]))
                        for s in stages
                    }
                    p3_cov_by_stage = {
                        int(s): float(np.mean([rec["p3_coverage_by_stage"][int(s)] for rec in b1_records]))
                        for s in stages
                    }
                    dp_pooled = float(
                        sum(r["dp_matched_cell_stages_sum"] for r in b1_records)
                        / sum(r["dp_true_cell_stages_sum"] for r in b1_records)
                    )
                    p3_pooled = float(
                        sum(r["p3_common_cells_sum"] for r in b1_records)
                        / sum(r["p3_true_cells_sum"] for r in b1_records)
                    )
                    dp_cov_stage_macro = float(np.mean([rec["dynamic_programming_coverage_stage_macro"] for rec in b1_records]))
                    p3_cov_stage_macro = float(np.mean([rec["p3_coverage_stage_macro"] for rec in b1_records]))
                    sec_out["b1_matching_summary"] = {
                        "mean_n_swaps": float(np.mean([rec["mean_n_swaps"] for rec in b1_records])),
                        "mean_matched_fraction": float(np.mean([rec["mean_matched_fraction"] for rec in b1_records])),
                        "min_matched_fraction": float(np.min([rec["min_matched_fraction"] for rec in b1_records])),
                        "dynamic_programming_coverage_pooled": dp_pooled,
                        "dynamic_programming_coverage_by_stage": dp_cov_by_stage,
                        "dynamic_programming_coverage_min_stage": float(min(dp_cov_by_stage.values())),
                        "dynamic_programming_coverage_stage_macro": dp_cov_stage_macro,
                        "p3_coverage_pooled": p3_pooled,
                        "p3_coverage_by_stage": p3_cov_by_stage,
                        "p3_coverage_min_stage": float(min(p3_cov_by_stage.values())),
                        "p3_coverage_stage_macro": p3_cov_stage_macro,
                        "coverage_below_0p95": bool(
                            dp_pooled < B1_COVERAGE_THRESHOLD
                            or p3_pooled < B1_COVERAGE_THRESHOLD
                        ),
                        "per_embryo": {
                            e: {
                                k: per_gen_emb[g_name][e]["b1_matching"][k]
                                for k in (
                                    "mean_n_swaps",
                                    "dp_matched_cell_stages_sum", "dp_true_cell_stages_sum",
                                    "dynamic_programming_coverage_pooled",
                                    "p3_common_cells_sum", "p3_true_cells_sum", "p3_coverage_pooled",
                                )
                            }
                            for e in eval_embryos
                        },
                    }
                secondary_summary[g_name] = sec_out

        # P2 summary vs ancestor
        p2_summary: dict[str, Any] = {}
        for p2_g in ("R", "ancestor", "L2_pooled", "L2_pooled_B1"):
            eq_arr = np.array([p2_per_gen_emb[p2_g][e]["equal_weight_8_roots_norm_rmse"] for e in eval_embryos], dtype=np.float64)
            anc_arr = np.array([p2_per_gen_emb["ancestor"][e]["equal_weight_8_roots_norm_rmse"] for e in eval_embryos], dtype=np.float64)
            diff_anc = eq_arr - anc_arr
            pool_arr = np.array([p2_per_gen_emb[p2_g][e]["cell_pooled_norm_rmse"] for e in eval_embryos], dtype=np.float64)
            pool_anc = np.array([p2_per_gen_emb["ancestor"][e]["cell_pooled_norm_rmse"] for e in eval_embryos], dtype=np.float64)
            diff_pool = pool_arr - pool_anc

            per_root_summary: dict[str, Any] = {}
            by_founder_vals: dict[str, list[np.ndarray]] = {}
            for root in selected_roots:
                r_arr = np.array([p2_per_gen_emb[p2_g][e]["per_root_norm_rmse"][root] for e in eval_embryos], dtype=np.float64)
                r_anc = np.array([p2_per_gen_emb["ancestor"][e]["per_root_norm_rmse"][root] for e in eval_embryos], dtype=np.float64)
                per_root_summary[root] = {
                    "norm_rmse_ci": embryo_bootstrap_ci(r_arr, seed=used_seeds["bootstrap"]).to_dict(),
                    "diff_vs_ancestor_ci": embryo_bootstrap_ci(r_arr - r_anc, seed=used_seeds["bootstrap"]).to_dict(),
                    "wilcoxon_less_vs_ancestor": exact_wilcoxon_signed_rank(r_arr - r_anc, alternative="less").to_dict(),
                }
                founder = holdout_info["subtree_stats"][root]["founder"]
                by_founder_vals.setdefault(founder, []).append(r_arr - r_anc)

            per_founder_summary = {
                f: embryo_bootstrap_ci(np.mean(arrs, axis=0), seed=used_seeds["bootstrap"]).to_dict()
                for f, arrs in sorted(by_founder_vals.items())
            }
            p2_summary[p2_g] = {
                "equal_weight_norm_rmse_ci": embryo_bootstrap_ci(eq_arr, seed=used_seeds["bootstrap"]).to_dict(),
                "diff_vs_ancestor_per_embryo": {e: float(diff_anc[i]) for i, e in enumerate(eval_embryos)},
                "diff_vs_ancestor_ci": embryo_bootstrap_ci(diff_anc, seed=used_seeds["bootstrap"]).to_dict(),
                "wilcoxon_less_vs_ancestor": exact_wilcoxon_signed_rank(diff_anc, alternative="less").to_dict(),
                "cohen_d_vs_ancestor": float(-np.mean(diff_anc) / np.std(diff_anc, ddof=1)) if len(diff_anc) > 1 and np.std(diff_anc, ddof=1) > 0 else float("nan"),
                "cell_pooled_norm_rmse_ci": embryo_bootstrap_ci(pool_arr, seed=used_seeds["bootstrap"]).to_dict(),
                "cell_pooled_diff_vs_ancestor_ci": embryo_bootstrap_ci(diff_pool, seed=used_seeds["bootstrap"]).to_dict(),
                "cell_pooled_wilcoxon_less": exact_wilcoxon_signed_rank(diff_pool, alternative="less").to_dict(),
                "per_root": per_root_summary,
                "per_founder_diff_vs_ancestor": per_founder_summary,
            }
            if p2_g == "L2_pooled_B1":
                p2_summary[p2_g]["b1_matching_summary"] = {
                    "mean_n_swaps": float(np.mean([p2_per_gen_emb["L2_pooled_B1"][e]["b1_matching"]["mean_n_swaps"] for e in eval_embryos])),
                    "dynamic_programming_coverage_pooled": float(
                        sum(p2_per_gen_emb["L2_pooled_B1"][e]["b1_matching"]["dp_matched_cell_stages_sum"] for e in eval_embryos)
                        / sum(p2_per_gen_emb["L2_pooled_B1"][e]["b1_matching"]["dp_true_cell_stages_sum"] for e in eval_embryos)
                    ),
                }

        l1_same_name_diag_by_frame[frame] = {
            "rollout_generated_mother_pos": {
                int(g): {
                    "n_queries": len(vals),
                    "mean_same_name_frac": float(np.mean(vals)),
                    "median_same_name_frac": float(np.median(vals)),
                }
                for g, vals in sorted(l1_rollout_same_by_gen.items())
            },
            "true_test_mother_pos": {
                int(g): {
                    "n_queries": len(vals),
                    "mean_same_name_frac": float(np.mean(vals)),
                    "median_same_name_frac": float(np.median(vals)),
                }
                for g, vals in sorted(l1_truepos_same_by_gen.items())
            },
        }

        results_by_frame[frame] = {
            "P1": p1_summary,
            "P2": p2_summary,
            "P3": p3_summary,
            "P4": p4_summary,
            "secondary": secondary_summary,
            "diagnostics": {
                "R_ancestor_fallback_rate": (
                    float(r_fallback_total["fallbacks"] / r_fallback_total["queries"])
                    if r_fallback_total["queries"] > 0 else 0.0
                ),
                "R_ancestor_fallbacks": r_fallback_total["fallbacks"],
                "R_total_queries": r_fallback_total["queries"],
                "L0_unseen_cell_fallbacks": l0_unseen_total,
            },
        }

    # --- Held-out frames smoke test on L0 and R (Sample04 fold, centered frame) ---
    ho_smoke: dict[str, Any] = {}
    smoke_emb = embryos[0]
    smoke_train_es = [e for e in embryos if e != smoke_emb]
    smoke_t0 = int(transforms_by_embryo[smoke_emb]["frame_t0"])
    et_smoke = traj_by_emb[smoke_emb]
    ec_smoke = cells_by_emb[smoke_emb]
    ee_smoke = events_by_emb[smoke_emb]
    ho_mask = (et_smoke["frame"].to_numpy(dtype=np.int64) > smoke_t0) & (
        ((et_smoke["frame"].to_numpy(dtype=np.int64) - smoke_t0) % 4) == 2
    )
    ho_frames_unique = sorted(et_smoke.loc[ho_mask, "frame"].astype(int).unique().tolist())
    ft_smoke = et_smoke.groupby("frame")["t_min"].first().to_dict()
    ho_eval_frames = [(None, fr, float(ft_smoke[fr])) for fr in ho_frames_unique]

    # Strip held-out frames from training embryos too (both trajectories AND events referencing held-out frames!)
    all_t0_map = {e: int(transforms_by_embryo[e]["frame_t0"]) for e in embryos}
    traj_t0 = traj_df["embryo"].map(all_t0_map).to_numpy(dtype=np.int64)
    traj_fr = traj_df["frame"].to_numpy(dtype=np.int64)
    ho_train_mask = (traj_fr > traj_t0) & (((traj_fr - traj_t0) % 4) == 2)
    ev_t0 = events_df["embryo"].map(all_t0_map).to_numpy(dtype=np.int64)
    ev_mf = events_df["mother_end_frame"].to_numpy(dtype=np.int64)
    ev_bf = events_df["birth_frame"].to_numpy(dtype=np.int64)
    ho_ev_mask = (
        ((ev_mf > ev_t0) & (((ev_mf - ev_t0) % 4) == 2))
        | ((ev_bf > ev_t0) & (((ev_bf - ev_t0) % 4) == 2))
    )
    train_ho_b2 = prepare_train_tables(
        traj_df.loc[~ho_train_mask], cells_df, events_df.loc[~ho_ev_mask], smoke_train_es, frame="centered", mode="B2"
    )
    b2_ho_test = build_b2_test_inputs(smoke_emb, et_smoke, ec_smoke, ee_smoke, ho_eval_frames, frame="centered")
    for name_s, gen_s, m_s in (("L0", L0Generator(), M_DEFAULT), ("R", ReferenceRGenerator(), M_REFERENCE_R)):
        gen_s.fit(train_ho_b2, reg, mode="B2", frame="centered")
        seeds_s = make_sample_seeds(used_seeds["sampling_base"], 0, gen_seed_idx[name_s], m_s)
        df_pred_ho = gen_s.sample(b2_ho_test, M=m_s, seeds=seeds_s)
        _validate_sample_output_completeness(
            df_pred_ho, _expected_b2_output_times(b2_ho_test), generator=name_s, embryo=smoke_emb,
            frame="centered", mode="B2", n_samples=m_s
        )
        ho_smoke[name_s] = evaluate_heldout_frames(et_smoke, smoke_t0, df_pred_ho, frame="centered")

    # --- Real nuclei reference for overlap rate & envelope OOB rate ---
    real_ref_sec: dict[str, Any] = {}
    ov2_real = []
    ovp_real = []
    oob_real_by_emb = {}
    oob_real_by_stage: dict[int, list[float]] = {int(s): [] for s in stages}
    for e in embryos:
        e_ov2, e_ovp, e_oob = [], [], []
        for s in stages:
            pts = np.array(list(true_stage_pos[(e, int(s))].values()), dtype=np.float64)
            e_ov2.append(compute_overlap_rate(pts, 2.0))
            e_ovp.append(compute_overlap_rate(pts, real_nn_p01[int(s)]))
            oob_v = compute_envelope_oob_rate(pts, envelopes_by_embryo[e])
            e_oob.append(oob_v)
            oob_real_by_stage[int(s)].append(oob_v)
        ov2_real.append(float(np.mean(e_ov2)))
        ovp_real.append(float(np.mean(e_ovp)))
        oob_real_by_emb[e] = float(np.mean(e_oob))
    real_ref_sec = {
        "real_nn_p01_by_stage_um": real_nn_p01,
        "real_overlap_lt_2um_ci": embryo_bootstrap_ci(ov2_real, seed=used_seeds["bootstrap"]).to_dict(),
        "real_overlap_lt_p01_ci": embryo_bootstrap_ci(ovp_real, seed=used_seeds["bootstrap"]).to_dict(),
        "real_envelope_oob_by_embryo": oob_real_by_emb,
        "real_envelope_oob_by_stage_mean": {s: float(np.mean(v)) for s, v in oob_real_by_stage.items()},
        "real_envelope_oob_ci": embryo_bootstrap_ci(list(oob_real_by_emb.values()), seed=used_seeds["bootstrap"]).to_dict(),
    }

    # --- T5 Feasibility Checks (v1.0.1) ---
    raw_loo_rmse_over_rs = compute_raw_loo_rmse_over_rs(
        true_stage_pos=true_stage_pos,
        rs_tables=rs_tables,
        embryos=embryos,
        stages=stages,
    )
    feasibility_checks = evaluate_feasibility_checks_v101(
        results_by_frame=results_by_frame,
        p4_oracle_by_fold=p4_oracle_by_fold,
        raw_loo_rmse_over_rs=raw_loo_rmse_over_rs,
        eval_embryos=eval_embryos,
    )

    return {
        "frames": results_by_frame,
        "p4_calibration_by_fold": p4_calib_by_fold,
        "p4_oracle_by_fold": p4_oracle_by_fold,
        "l1_sigmas_by_frame": l1_sigmas_by_frame,
        "l1_same_name_diagnostic": l1_same_name_diag_by_frame,
        "heldout_frames_smoke": {"test_embryo": smoke_emb, "results": ho_smoke},
        "real_nuclei_reference": real_ref_sec,
        "raw_loo_rmse_over_rs": raw_loo_rmse_over_rs,
        "feasibility_checks": feasibility_checks,
    }
