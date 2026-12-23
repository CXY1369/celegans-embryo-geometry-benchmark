"""M2 Level 1 evaluation harness with a test-fold guard.

The M1 scoring path in this module is a parameterized copy of the frozen
runner path.  The copied sections retain their source order and conditions so
that the M1 regression gate compares the harness to the registered run.
"""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import yaml

from embryo4d.audit.flags import compute_embryo_last_frames, flag_division_events
from embryo4d.baselines.base import (
    BaseGenerator,
    build_b2_test_inputs,
    prepare_train_tables,
    TrainTables,
)
from embryo4d.baselines.l0 import L0Generator
from embryo4d.baselines.l1 import L1Generator
from embryo4d.baselines.l2 import L2Generator
from embryo4d.baselines.reference_r import ReferenceRGenerator
from embryo4d.eval.anonymize import (
    EmbryoAnonymization,
    anonymize_embryo,
    anonymize_training_tables,
    build_b1_causal_stream,
)
from embryo4d.eval.constants import (
    B1_COVERAGE_THRESHOLD,
    CONTACT_THRESHOLD_PRIMARY_UM2,
    CONTACT_THRESHOLD_SENSITIVITY_UM2,
    DEFAULT_SEEDS,
    DELTA_PRIMARY,
    DELTA_SENSITIVITY,
    GUARDRAIL_MAX_STAGE_MEDIAN_EXCESS,
    M_DEFAULT,
    P3_KNN_K,
    STAGES_MIN,
    build_loocv_folds,
    compute_rs_tables,
    make_sample_seeds,
    select_eval_frames,
)
from embryo4d.eval.cv_inner import validate_cv_units
from embryo4d.eval.matching import B1MatchResult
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
    delaunay_edge_lengths_all,
    precompute_true_delaunay_for_stages,
)
from embryo4d.eval.runner import (
    _apply_b1_matching_to_samples,
    _compute_real_stage_nn_p01,
    _compute_train_stage_means_and_vars,
    _evaluate_single_step_division_axes,
    _expected_b1_output_times,
    _expected_b2_output_times,
    _extract_true_stage_positions,
    _run_b1_push_generator,
    _safe_nanmean,
    _samples_df_to_stage_dicts,
    _validate_sample_output_completeness,
    compute_p1_delta,
)
from embryo4d.eval.stats import embryo_bootstrap_ci, exact_sign_test, exact_wilcoxon_signed_rank
from embryo4d.io.cshaper import read_stat_csv
from embryo4d.manifest import sha256_file
from embryo4d.config import load_config


DEFAULT_SUPPLEMENT_PATH = Path("configs/m2/m2_supplement.yaml")
M2_INNER_SPLIT_SEED = 20261129

M1_BASELINE_CLASSES: frozenset[str] = frozenset({
    "embryo4d.baselines.reference_r.ReferenceRGenerator",
    "embryo4d.baselines.l0.L0Generator",
    "embryo4d.baselines.l1.L1Generator",
    "embryo4d.baselines.l2.L2Generator",
})
M1_BASELINE_NAMES: tuple[str, ...] = ("R", "L0", "L0_mean", "L1", "L2", "L2_B1")


class HarnessGuardError(RuntimeError):
    """Raised when the test-fold guard refuses a request."""


def class_id(cls: type) -> str:
    return f"{cls.__module__}.{cls.__qualname__}"


@dataclass(frozen=True)
class GeneratorSpec:
    name: str
    cls: type
    kwargs: dict = field(default_factory=dict)
    fit_mode: str = "B2"
    scoring: str = "B2"
    seed_index: int = 0
    M: int | None = M_DEFAULT
    derived_b1_from: str | None = None


def m1_baseline_specs() -> list[GeneratorSpec]:
    """The six M1 baselines, copied from frozen runner.py registry settings."""
    return [
        GeneratorSpec("R", ReferenceRGenerator, {}, "B2", "B2", 4, None),
        GeneratorSpec("L0", L0Generator, {"deterministic_mean": False}, "B2", "B2", 0, M_DEFAULT),
        GeneratorSpec("L0_mean", L0Generator, {"deterministic_mean": True}, "B2", "B2", 5, M_DEFAULT),
        GeneratorSpec("L1", L1Generator, {}, "B1", "B1", 1, M_DEFAULT),
        GeneratorSpec("L2", L2Generator, {}, "B2", "B2", 2, M_DEFAULT),
        GeneratorSpec("L2_B1", L2Generator, {}, "B2", "B1", 2, M_DEFAULT, derived_b1_from="L2"),
    ]


def build_inner_split(fold_id: int, embryos: list[str]) -> tuple[list[str], list[str], list[str]]:
    """Return (T_e, I_e, V_e) for outer fold `fold_id`; all three sorted."""
    fold = build_loocv_folds(embryos)[int(fold_id)]
    t_e = sorted(fold["train_embryos"])
    v_e = sorted(
        np.random.default_rng(M2_INNER_SPLIT_SEED + int(fold_id)).choice(t_e, size=3, replace=False).tolist()
    )
    i_e = [e for e in t_e if e not in set(v_e)]
    return t_e, i_e, v_e


@dataclass
class HarnessData:
    embryos: list[str]
    traj_df: pd.DataFrame
    cells_df: pd.DataFrame
    events_df: pd.DataFrame
    eval_frames_df: pd.DataFrame
    rs_tables: dict[str, Any]
    stat_by_embryo: dict[str, pd.DataFrame]
    envelopes_by_embryo: dict[str, dict[str, Any]]
    fate_h_map: dict[str, str]
    seeds: dict[str, int]
    input_paths: list[Path]


def load_harness_data(
    config_path: str | None = None, allowed_embryos: Sequence[str] | None = None,
) -> HarnessData:
    """Load the M2 inputs, using registered R_s directly for a restricted split."""
    cfg = load_config(config_path)
    derived = cfg.derived_dir
    traj_csv = derived / "trajectories.csv"
    cells_csv = derived / "cells.csv"
    events_csv = derived / "events.csv"
    fate_json = derived / "sample04_fate_h.json"
    traj_df = pd.read_csv(traj_csv)
    cells_df = pd.read_csv(cells_csv)
    events_df = pd.read_csv(events_csv)
    input_paths: list[Path] = [cfg.config_path, traj_csv, cells_csv, events_csv]
    if allowed_embryos is None:
        fate_h_map = json.loads(fate_json.read_text(encoding="utf-8"))["cell_to_fate_name"]
        input_paths.append(fate_json)
        embryos_to_open = cfg.embryos
    else:
        allowed = set(allowed_embryos)

        def restrict(table: pd.DataFrame) -> pd.DataFrame:
            return table.loc[table["embryo"].astype(str).isin(allowed)].reset_index(drop=True)

        traj_df, cells_df, events_df = map(restrict, (traj_df, cells_df, events_df))
        if set(traj_df["embryo"].astype(str)) != allowed or not allowed.issubset(cfg.embryos):
            raise ValueError("filtered embryos do not match allowed_embryos in trajectories and config")
        fate_h_map = {}
        embryos_to_open = [embryo for embryo in cfg.embryos if embryo in allowed]

    stat_by_embryo: dict[str, pd.DataFrame] = {}
    envelopes_by_embryo: dict[str, dict[str, Any]] = {}
    for emb in embryos_to_open:
        stat_path = cfg.dataset_g_dir / emb / f"{emb}_Stat.csv"
        stat_by_embryo[str(emb)] = read_stat_csv(stat_path)
        input_paths.append(stat_path)
        env_path = derived / "m1" / "embryo_envelope" / f"{emb}.json"
        if not env_path.is_file():
            raise FileNotFoundError(f"Missing T2 embryo envelope {env_path}; run scripts/run_m1_envelope.py first.")
        envelopes_by_embryo[str(emb)] = json.loads(env_path.read_text(encoding="utf-8"))
        input_paths.append(env_path)

    eval_frames_df = select_eval_frames(traj_df, stages=STAGES_MIN)
    if allowed_embryos is None:
        rs_tables = compute_rs_tables(traj_df, eval_frames_df, stages=STAGES_MIN)
    registration_path = cfg.repo_root / "configs/registration/m1_registration.yaml"
    registered = yaml.safe_load(registration_path.read_text(encoding="utf-8"))
    input_paths.append(registration_path)
    rs_keys = ("r_s_centered_um", "r_s_fixed_um")
    if allowed_embryos is not None:
        rs_tables = {
            key: {int(stage): float(value) for stage, value in registered["stages"][key].items()}
            for key in rs_keys
        }
    else:
        for key in rs_keys:
            registered_table = registered["stages"][key]
            if set(registered_table) != set(STAGES_MIN):
                raise RuntimeError(
                    f"registered {key} stage keys do not equal STAGES_MIN: "
                    f"{sorted(registered_table)} != {sorted(STAGES_MIN)}"
                )
            for stage in STAGES_MIN:
                actual = float(rs_tables[key][int(stage)])
                expected = float(registered_table[int(stage)])
                if abs(actual - expected) > 1e-12:
                    raise RuntimeError(f"R_s verification failed for {key}[{stage}]: {actual!r} != {expected!r}")

    return HarnessData(
        embryos=sorted(traj_df["embryo"].astype(str).unique().tolist()),
        traj_df=traj_df,
        cells_df=cells_df,
        events_df=events_df,
        eval_frames_df=eval_frames_df,
        rs_tables=rs_tables,
        stat_by_embryo=stat_by_embryo,
        envelopes_by_embryo=envelopes_by_embryo,
        fate_h_map=fate_h_map,
        seeds=dict(DEFAULT_SEEDS),
        input_paths=input_paths,
    )


def check_guard(
    specs: list[GeneratorSpec],
    split_kind: str,
    frame: str,
    confirmatory: bool = False,
    lock_path: str | Path | None = None,
    supplement_path: str | Path = DEFAULT_SUPPLEMENT_PATH,
) -> str:
    """Return the allow reason, or raise HarnessGuardError. Never touches data."""
    if split_kind not in {"inner", "outer", "cv_inner"}:
        raise ValueError(f"invalid split_kind: {split_kind!r}")
    if frame not in {"centered", "fixed"}:
        raise ValueError(f"invalid frame: {frame!r}")
    if split_kind == "cv_inner" and frame != "centered":
        raise ValueError("cv_inner requires frame='centered'")
    if not specs:
        raise HarnessGuardError("empty spec list")
    all_m1 = all(class_id(s.cls) in M1_BASELINE_CLASSES for s in specs)
    if frame == "fixed" and not all_m1:
        raise HarnessGuardError("fixed frame is only allowed for the M1 regression gate")
    if split_kind == "inner":
        return "inner split: outer test embryos are never scored"
    if split_kind == "cv_inner":
        return "cv_inner: I_0 only, held-out H_s never trained on"
    if not confirmatory and all_m1:
        return "outer: all specs are M1 baseline classes"
    if not confirmatory:
        first_non_m1 = next(s for s in specs if class_id(s.cls) not in M1_BASELINE_CLASSES)
        raise HarnessGuardError(
            f"outer split with non-M1 class {class_id(first_non_m1.cls)}: not an M1 baseline class; "
            "requires confirmatory=True and a matching lock"
        )
    supplement = Path(supplement_path)
    if not supplement.is_file():
        raise HarnessGuardError(f"supplement file does not exist: {supplement}")
    supplement_obj = yaml.safe_load(supplement.read_text(encoding="utf-8")) or {}
    lock_sha = supplement_obj.get("lock_sha256")
    if lock_sha is None or lock_sha == "":
        raise HarnessGuardError("lock_sha256 is null or empty")
    if lock_path is None or not Path(lock_path).is_file():
        raise HarnessGuardError("lock_path is missing or does not exist")
    if sha256_file(lock_path) != str(lock_sha):
        raise HarnessGuardError("lock sha256 mismatch")
    return "confirmatory: lock sha256 matched"


def _build_context(
    data: HarnessData,
    units: list[dict[str, Any]],
    frame: str,
    specs: list[GeneratorSpec],
    split_kind: str,
) -> dict[str, Any]:
    """Build the fold-shared context, copied from frozen runner.py context setup."""
    embryos = data.embryos
    traj_by_emb = {e: g.copy() for e, g in data.traj_df.groupby("embryo", sort=True)}
    cells_by_emb = {e: g.copy() for e, g in data.cells_df.groupby("embryo", sort=True)}
    events_by_emb = {e: g.copy() for e, g in data.events_df.groupby("embryo", sort=True)}
    ef_by_emb = {e: g.sort_values("stage_min").copy() for e, g in data.eval_frames_df.groupby("embryo", sort=True)}
    last_frames_all = compute_embryo_last_frames(data.traj_df)
    true_stage_pos = _extract_true_stage_positions(data.traj_df, data.eval_frames_df, stages=STAGES_MIN)
    if split_kind == "cv_inner":
        overlap_context = {
            "real_nn_p01_by_unit": {
                unit["fold_id"]: _compute_real_stage_nn_p01(true_stage_pos, unit["train_embryos"], stages=STAGES_MIN)
                for unit in units
            },
        }
    else:
        overlap_context = {"real_nn_p01": _compute_real_stage_nn_p01(true_stage_pos, embryos, stages=STAGES_MIN)}
    p4_thresholds = (CONTACT_THRESHOLD_PRIMARY_UM2, *CONTACT_THRESHOLD_SENSITIVITY_UM2)
    p4_cache = precompute_true_delaunay_for_stages(
        traj_df=data.traj_df,
        eval_frames_df=data.eval_frames_df,
        stat_by_embryo=data.stat_by_embryo,
        thresholds=p4_thresholds,
    )
    p4_calib_by_unit: dict[int, dict[str, Any]] = {}
    p4_train_embryos_by_unit: dict[int, list[str]] = {}
    for unit in units:
        fold_id = int(unit["fold_id"])
        p4_calib_by_unit[fold_id] = {}

        def _calibrate_db(train_embryos: list[str], threshold: float) -> dict[str, Any]:
            p4_train_embryos_by_unit[fold_id] = sorted(train_embryos)
            return calibrate_db_for_fold(train_embryos, p4_cache, threshold_um2=threshold, stages=STAGES_MIN)

        for thr in p4_thresholds:
            thr_k = f"{thr:.1f}"
            p4_calib_by_unit[fold_id][thr_k] = _calibrate_db(unit["train_embryos"], thr)
    test_anon_maps = {
        e: anonymize_embryo(e, events_by_emb[e], base_seed=data.seeds["b1_anonymization_base"])
        for e in embryos
    }
    return {
        "traj_df": data.traj_df,
        "cells_df": data.cells_df,
        "events_df": data.events_df,
        "traj_by_emb": traj_by_emb,
        "cells_by_emb": cells_by_emb,
        "events_by_emb": events_by_emb,
        "ef_by_emb": ef_by_emb,
        "true_stage_pos": true_stage_pos,
        **overlap_context,
        "p4_cache": p4_cache,
        "p4_calib_by_unit": p4_calib_by_unit,
        "p4_train_embryos_by_unit": p4_train_embryos_by_unit,
        "p4_thresholds": p4_thresholds,
        "rs_tables": data.rs_tables,
        "test_anon_maps": test_anon_maps,
        "envelopes_by_embryo": data.envelopes_by_embryo,
        "fate_h_map": data.fate_h_map,
        "last_frames_all": last_frames_all,
        "reg": {},
        "used_seeds": data.seeds,
        "stages": STAGES_MIN,
        "specs": specs,
        "split_kind": split_kind,
        "frame": frame,
        "units": units,
        "embryos": embryos,
    }


_WORKER_CTX: dict[str, Any] = {}


def _init_worker(ctx: dict[str, Any]) -> None:
    global _WORKER_CTX
    _WORKER_CTX = ctx


def build_unit_train_tables(
    traj_df: pd.DataFrame,
    cells_df: pd.DataFrame,
    events_df: pd.DataFrame,
    embryos: list[str] | tuple[str, ...],
    fold_id: int,
    frame: str,
    b1_anonymization_base: int,
) -> tuple[TrainTables, TrainTables]:
    """Build the B2 and anonymized B1 tables for one evaluation unit."""
    train_es = sorted(embryos)
    train_b2 = prepare_train_tables(traj_df, cells_df, events_df, train_es, frame=frame, mode="B2")
    b1_traj, b1_cells, b1_events, _ = anonymize_training_tables(
        train_b2.trajectories,
        train_b2.cells,
        train_b2.events,
        base_seed=b1_anonymization_base + 1000 + fold_id,
    )
    b1_events = flag_division_events(b1_events, train_b2.last_frames, last_n_frames=2)
    train_b1 = prepare_train_tables(
        b1_traj, b1_cells, b1_events, train_es, frame="fixed", mode="B1"
    )
    train_b1.frame = frame
    return train_b2, train_b1


def _run_unit(task: tuple[str, dict[str, Any]]) -> dict[str, Any]:
    """Run one parameterized M1/M2 evaluation unit."""
    frame, unit = task
    ctx = _WORKER_CTX
    traj_df: pd.DataFrame = ctx["traj_df"]
    cells_df: pd.DataFrame = ctx["cells_df"]
    events_df: pd.DataFrame = ctx["events_df"]
    traj_by_emb: dict[str, pd.DataFrame] = ctx["traj_by_emb"]
    cells_by_emb: dict[str, pd.DataFrame] = ctx["cells_by_emb"]
    events_by_emb: dict[str, pd.DataFrame] = ctx["events_by_emb"]
    ef_by_emb: dict[str, pd.DataFrame] = ctx["ef_by_emb"]
    true_stage_pos: dict[tuple[str, int], dict[str, np.ndarray]] = ctx["true_stage_pos"]
    p4_cache: dict[tuple[str, int], dict[str, Any]] = ctx["p4_cache"]
    p4_calib_by_unit: dict[int, dict[str, Any]] = ctx["p4_calib_by_unit"]
    p4_thresholds: tuple[float, ...] = ctx["p4_thresholds"]
    rs_tables: dict[str, Any] = ctx["rs_tables"]
    test_anon_maps: dict[str, EmbryoAnonymization] = ctx["test_anon_maps"]
    envelopes_by_embryo: dict[str, dict[str, Any]] = ctx["envelopes_by_embryo"]
    fate_h_map: dict[str, str] = ctx["fate_h_map"]
    last_frames_all: dict[str, int] = ctx["last_frames_all"]
    reg: dict[str, Any] = ctx["reg"]
    used_seeds: dict[str, int] = ctx["used_seeds"]
    stages: tuple[int, ...] = ctx["stages"]
    specs: list[GeneratorSpec] = ctx["specs"]
    split_kind: str = ctx["split_kind"]

    rs_map = rs_tables["r_s_centered_um"] if frame == "centered" else rs_tables["r_s_fixed_um"]
    fold_id = int(unit["fold_id"])
    train_es = sorted(unit["train_embryos"])
    real_nn_p01: dict[int, float] = (
        ctx["real_nn_p01_by_unit"][fold_id] if split_kind == "cv_inner" else ctx["real_nn_p01"]
    )
    if "sampling_base" in unit:
        sampling_base, sampling_fold = unit["sampling_base"], 0
    else:
        sampling_base, sampling_fold = used_seeds["sampling_base"], fold_id

    # copied from runner.py L520, L523-L525, L549-L551, L555-L561, L569-L571, L576 (frozen 4e190d3)
    train_means_by_s, train_vars_by_s = _compute_train_stage_means_and_vars(
        train_es, true_stage_pos, frame=frame, stages=stages
    )
    train_b2, train_b1 = build_unit_train_tables(
        traj_df,
        cells_df,
        events_df,
        train_es,
        fold_id,
        frame,
        used_seeds["b1_anonymization_base"],
    )

    fitted: dict[str, BaseGenerator] = {}
    spec_by_name = {spec.name: spec for spec in specs}
    # M1 baseline registration is the frozen empty stub; M2 receives only its train split and envelopes.
    for spec in specs:
        if spec.derived_b1_from is not None:
            continue
        gen = spec.cls(**spec.kwargs)
        reg_for_spec = reg if class_id(spec.cls) in M1_BASELINE_CLASSES else {
            "train_embryos": sorted(train_es),
            "train_envelopes": {e: envelopes_by_embryo[e] for e in sorted(train_es)},
        }
        gen.fit(
            train_b1 if spec.fit_mode == "B1" else train_b2,
            reg_for_spec,
            mode=spec.fit_mode,
            frame=frame,
        )
        fitted[spec.name] = gen

    per_embryo: dict[str, dict[str, Any]] = {}
    for test_e in unit["eval_embryos"]:
        et = traj_by_emb[test_e]
        ec = cells_by_emb[test_e]
        ee = events_by_emb[test_e]
        ef_e = ef_by_emb[test_e]
        eval_frames_list = [
            (int(r.stage_min), int(r.frame), float(r.t_min)) for r in ef_e.itertuples(index=False)
        ]
        t_to_stage = {float(r.t_min): int(r.stage_min) for r in ef_e.itertuples(index=False)}
        n_cells_by_s = {int(r.stage_min): int(r.n_cells) for r in ef_e.itertuples(index=False)}
        true_by_s = {int(s): true_stage_pos[(test_e, int(s))] for s in stages}
        p3_knn_edges_by_s = {
            int(s): build_training_knn_graph(
                train_means_by_s[int(s)], list(true_by_s[int(s)].keys()), k=P3_KNN_K
            )
            for s in stages
        }
        b2_test = build_b2_test_inputs(test_e, et, ec, ee, eval_frames_list, frame=frame)
        b1_t0_state, b1_t0_generations, b1_events_test = build_b1_causal_stream(
            test_e,
            et,
            ec,
            ee,
            eval_frames_list,
            test_anon_maps[test_e],
            frame=frame,
        )

        samples_by_gen: dict[str, dict[int, list[dict[str, np.ndarray]]]] = {}
        b2_frames_by_gen: dict[str, pd.DataFrame] = {}
        b1_match_meta: dict[str, list[B1MatchResult]] = {}
        m_by_gen: dict[str, int] = {}

        # copied from runner.py L589-L594, L626-L638, L675-L687 (frozen 4e190d3), generalized by GeneratorSpec
        for spec in specs:
            m_eff = len(train_es) if spec.M is None else int(spec.M)
            m_by_gen[spec.name] = m_eff
            seeds = make_sample_seeds(sampling_base, sampling_fold, spec.seed_index, m_eff)
            if spec.derived_b1_from is not None:
                source_df = b2_frames_by_gen[spec.derived_b1_from].copy()
                source_df["cell_key"] = source_df["cell_key"].map(test_anon_maps[test_e].true_to_anon)
                _validate_sample_output_completeness(
                    source_df,
                    _expected_b1_output_times(b1_events_test),
                    generator=spec.name,
                    embryo=test_e,
                    frame=frame,
                    mode="B1",
                    n_samples=m_eff,
                )
                raw_stage_dicts = _samples_df_to_stage_dicts(source_df, t_to_stage, m_eff)
                mapped, match = _apply_b1_matching_to_samples(
                    raw_stage_dicts,
                    true_by_s,
                    test_anon_maps[test_e],
                    stages=stages,
                    rs_by_stage=rs_tables["r_s_centered_um"],
                )
                samples_by_gen[spec.name] = mapped
                b1_match_meta[spec.name] = match
                continue
            gen = fitted[spec.name]
            if spec.fit_mode == "B2":
                df = gen.sample(b2_test, M=m_eff, seeds=seeds)
                _validate_sample_output_completeness(
                    df,
                    _expected_b2_output_times(b2_test),
                    generator=spec.name,
                    embryo=test_e,
                    frame=frame,
                    mode="B2",
                    n_samples=m_eff,
                )
                b2_frames_by_gen[spec.name] = df
                samples_by_gen[spec.name] = _samples_df_to_stage_dicts(df, t_to_stage, m_eff)
            else:
                df = _run_b1_push_generator(
                    gen, b1_t0_state, b1_t0_generations, b1_events_test, m_eff, seeds
                )
                _validate_sample_output_completeness(
                    df,
                    _expected_b1_output_times(b1_events_test),
                    generator=spec.name,
                    embryo=test_e,
                    frame=frame,
                    mode="B1",
                    n_samples=m_eff,
                )
                raw_stage_dicts = _samples_df_to_stage_dicts(df, t_to_stage, m_eff)
                mapped, match = _apply_b1_matching_to_samples(
                    raw_stage_dicts,
                    true_by_s,
                    test_anon_maps[test_e],
                    stages=stages,
                    rs_by_stage=rs_tables["r_s_centered_um"],
                )
                samples_by_gen[spec.name] = mapped
                b1_match_meta[spec.name] = match

        fold_per_gen: dict[str, dict[str, Any]] = {}
        gen_names = [spec.name for spec in specs]
        # copied from runner.py L692-L926 (frozen 4e190d3); generalized routing is by spec.scoring/match result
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
            do_sec = True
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
                        ve0 = {e: d for e, d in elens.items() if e[0] in v_eval and e[1] in v_eval}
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
                            {e: d for e, d in elens.items() if e[0] in v_eval and e[1] in v_eval}
                        )

                for thr in p4_thresholds:
                    thr_k = f"{thr:.1f}"
                    db = p4_calib_by_unit[fold_id][thr_k]["db_by_bin"][c_bin]
                    ref_e = ent["ref_edges_by_thr"][float(thr)]
                    f1s: list[float] = []
                    jacs: list[float] = []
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
                        sd_list, train_vars_by_s[s_i],
                        frame=frame,
                        center_each_side_on_all_cells=is_b1,
                    )
                    ov2_list = [compute_overlap_rate(np.array(list(sd.values())), 2.0) for sd in sd_list if len(sd) >= 2]
                    ovp_list = [compute_overlap_rate(np.array(list(sd.values())), real_nn_p01[s_i]) for sd in sd_list if len(sd) >= 2]
                    ov2_s[s_i] = float(np.mean(ov2_list)) if ov2_list else float("nan")
                    ovp01_s[s_i] = float(np.mean(ovp_list)) if ovp_list else float("nan")
                    oob_list = [
                        compute_envelope_oob_rate(np.array(list(sd.values())), envelopes_by_embryo[test_e])
                        for sd in sd_list if len(sd) > 0
                    ]
                    oob_s[s_i] = float(np.mean(oob_list)) if oob_list else float("nan")
                    if frame == "fixed":
                        cent_err_s[s_i] = compute_centroid_error_stage(
                            sd_list, td, center_each_side_on_all_cells=is_b1
                        )

            chirality = compute_chirality_pass_rate(s_dicts_by_s[10]) if do_sec else float("nan")
            div_axis_res = None
            spec = spec_by_name[g_name]
            if (
                split_kind == "outer"
                and frame == "centered"
                and class_id(spec.cls) in M1_BASELINE_CLASSES
                and g_name in ("R", "L0", "L1", "L2")
            ):
                g_obj = fitted[g_name]
                g_mode = spec.fit_mode
                g_m = m_by_gen[g_name]
                g_seeds = make_sample_seeds(sampling_base, sampling_fold, spec.seed_index, g_m)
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
                    M=g_m,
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
                    sum(mr.matched_true_cells_by_stage[s] + mr.unmatched_true_cells_by_stage[s] for s in mr.matched_true_cells_by_stage)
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
                if split_kind == "cv_inner":
                    rec_out["secondary"]["overlap_by_stage"] = ovp01_s
            fold_per_gen[g_name] = rec_out
        per_embryo[test_e] = fold_per_gen

    r_gen = fitted["R"]
    l0_gen = fitted.get("L0")
    return {
        "frame": frame,
        "fold_id": fold_id,
        "train_embryos": sorted(train_es),
        "eval_embryos": list(unit["eval_embryos"]),
        "per_embryo": per_embryo,
        "m_by_gen": m_by_gen,
        "r_queries": int(getattr(r_gen, "n_queries", 0)),
        "r_fallbacks": int(getattr(r_gen, "n_ancestor_fallbacks", 0)),
        "l0_unseen": int(getattr(l0_gen, "n_unseen_fallbacks", 0)) if l0_gen is not None else 0,
        "audit": {
            "b2_train_table_embryos": sorted(train_b2.trajectories["embryo"].astype(str).unique().tolist()),
            "b1_train_table_embryos": sorted(train_b1.trajectories["embryo"].astype(str).unique().tolist()),
            "db_train_embryos": sorted(ctx["p4_train_embryos_by_unit"][fold_id]),
            "p3_mean_train_embryos": sorted(train_es),
            "R_source_embryos": list(getattr(r_gen, "train_embryos", train_es)),
            "real_nn_p01_embryos": train_es if split_kind == "cv_inner" else sorted(ctx["embryos"]),
            "outer_test_embryo": unit.get("outer_test_embryo", unit["eval_embryos"][0]),
            **({"real_nn_p01": real_nn_p01} if split_kind == "cv_inner" else {}),
        },
    }


def _aggregate_outer(
    units: list[dict[str, Any]],
    specs: list[GeneratorSpec],
    frame: str,
    rs_tables: dict[str, Any],
    used_seeds: dict[str, int],
    stages: tuple[int, ...] = STAGES_MIN,
) -> dict[str, Any]:
    """Aggregate the one-口径 M1 subtree copied from runner.py L1434-L1758."""
    rs_map = rs_tables["r_s_centered_um"] if frame == "centered" else rs_tables["r_s_fixed_um"]
    gen_names = [spec.name for spec in specs]
    eval_embryos = sorted(e for unit in units for e in unit["eval_embryos"])
    per_gen_emb: dict[str, dict[str, dict[str, Any]]] = {g: {} for g in gen_names}
    r_fallback_total = {"queries": 0, "fallbacks": 0}
    l0_unseen_total = 0
    for unit in sorted(units, key=lambda x: int(x["fold_id"])):
        for e in unit["eval_embryos"]:
            for g_name in gen_names:
                per_gen_emb[g_name][e] = unit["per_embryo"][e][g_name]
        r_fallback_total["queries"] += int(unit["r_queries"])
        r_fallback_total["fallbacks"] += int(unit["r_fallbacks"])
        l0_unseen_total += int(unit["l0_unseen"])

    p1_summary: dict[str, Any] = {}
    p3_summary: dict[str, Any] = {}
    p4_summary: dict[str, Any] = {}
    secondary_summary: dict[str, Any] = {}
    spec_by_name = {spec.name: spec for spec in specs}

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
            delta_r_by_emb[e] = delta_r["macro"]
            delta_r_agg_by_emb[e] = delta_r
            delta_l0_by_emb[e] = delta_l0["macro"]
            mvm_norm_by_emb[e] = float(np.mean(list(rec["mvm_rmse_norm_by_stage"].values())))
            for s in stages:
                stage_excess_vs_r[int(s)].append(delta_r["by_stage"][int(s)])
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

        p4_g: dict[str, Any] = {}
        for thr in (CONTACT_THRESHOLD_PRIMARY_UM2, *CONTACT_THRESHOLD_SENSITIVITY_UM2):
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

        sec_list = [per_gen_emb[g_name][e]["secondary"] for e in eval_embryos]
        sec_out: dict[str, Any] = {
            k: embryo_bootstrap_ci([x[k] for x in sec_list], seed=used_seeds["bootstrap"]).to_dict()
            for k in (
                "coverage_90_macro", "width_90_um_macro", "variance_spearman_macro",
                "overlap_lt_2um_macro", "overlap_lt_p01_real_macro", "envelope_oob_macro",
                "chirality_s10", "centroid_error_um_macro",
            )
        }
        sec_out["centroid_error_by_stage_mean"] = (
            {
                int(s): float(np.mean([x["centroid_error_by_stage"][int(s)] for x in sec_list]))
                for s in stages
            }
            if frame == "fixed" else {}
        )
        spec = spec_by_name[g_name]
        if (
            frame == "centered"
            and class_id(spec.cls) in M1_BASELINE_CLASSES
            and g_name in ("R", "L0", "L1", "L2")
        ):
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
                    dp_pooled < B1_COVERAGE_THRESHOLD or p3_pooled < B1_COVERAGE_THRESHOLD
                ),
                "per_embryo": {
                    e: {
                        k: per_gen_emb[g_name][e]["b1_matching"][k]
                        for k in (
                            "mean_n_swaps", "dp_matched_cell_stages_sum", "dp_true_cell_stages_sum",
                            "dynamic_programming_coverage_pooled", "p3_common_cells_sum", "p3_true_cells_sum",
                            "p3_coverage_pooled",
                        )
                    }
                    for e in eval_embryos
                },
            }
        secondary_summary[g_name] = sec_out

    return {
        "P1": p1_summary,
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


def _aggregate_inner(
    units: list[dict[str, Any]],
    specs: list[GeneratorSpec],
    rs_tables: dict[str, Any],
    stages: tuple[int, ...] = STAGES_MIN,
) -> dict[str, Any]:
    """Return per-(fold, validation embryo, generator) rows without inference."""
    rs_map = rs_tables["r_s_centered_um"]
    gen_names = [spec.name for spec in specs]
    rows: list[dict[str, Any]] = []
    for unit in sorted(units, key=lambda x: int(x["fold_id"])):
        for embryo in sorted(unit["eval_embryos"]):
            for generator in gen_names:
                rec = unit["per_embryo"][embryo][generator]
                rec_r = unit["per_embryo"][embryo]["R"]
                d_r = compute_p1_delta(
                    rec["rmse_by_stage"],
                    rec_r["rmse_by_stage"],
                    rs_map,
                    rec["n_cells_by_stage"],
                    stages,
                )
                rows.append({
                    "fold_id": unit["fold_id"],
                    "embryo": embryo,
                    "generator": generator,
                    "p1_delta_vs_R_macro": d_r["macro"],
                    "p1_delta_vs_R_by_stage": d_r["by_stage"],
                    "p3_local_macro": rec["p3_local_agg"]["macro"],
                    "p4_f1_1p0_macro": rec["p4_f1_by_thr"]["1.0"]["agg"]["macro"],
                    "overlap_lt_2um_macro": rec["secondary"]["overlap_lt_2um_macro"],
                    "overlap_lt_p01_real_macro": rec["secondary"]["overlap_lt_p01_real_macro"],
                    "envelope_oob_macro": rec["secondary"]["envelope_oob_macro"],
                    "b1_counts": None if "b1_matching" not in rec else {
                        k: rec["b1_matching"][k]
                        for k in (
                            "dp_matched_cell_stages_sum", "dp_true_cell_stages_sum",
                            "p3_common_cells_sum", "p3_true_cells_sum",
                        )
                    },
                    "p3_full_macro": rec["p3_full_agg"]["macro"],
                    "coverage_90_macro": rec["secondary"]["coverage_90_macro"],
                    "width_90_um_macro": rec["secondary"]["width_90_um_macro"],
                })
    rows.sort(key=lambda row: (int(row["fold_id"]), str(row["embryo"]), gen_names.index(row["generator"])))
    return {"rows": rows}


def _validate_specs(specs: list[GeneratorSpec], split_kind: str) -> None:
    names = [spec.name for spec in specs]
    if len(names) != len(set(names)):
        raise ValueError("generator names must be unique")
    for spec in specs:
        is_m1 = class_id(spec.cls) in M1_BASELINE_CLASSES
        if not is_m1 and spec.name in M1_BASELINE_NAMES:
            raise ValueError(f"non-M1 generator cannot use baseline name {spec.name!r}")
        if spec.seed_index == 6:
            raise ValueError("seed_index 6 is reserved")
        if spec.fit_mode not in {"B1", "B2"}:
            raise ValueError(f"invalid fit_mode for {spec.name}: {spec.fit_mode!r}")
        if spec.scoring not in {"B1", "B2"}:
            raise ValueError(f"invalid scoring for {spec.name}: {spec.scoring!r}")
    by_name = {spec.name: spec for spec in specs}
    for spec in specs:
        if spec.derived_b1_from is not None:
            if spec.derived_b1_from not in by_name:
                raise ValueError(f"derived_b1_from target does not exist: {spec.derived_b1_from!r}")
            source = by_name[spec.derived_b1_from]
            if source.fit_mode != "B2" or spec.scoring != "B1":
                raise ValueError("derived B1 spec requires a B2 source and B1 scoring")
        elif spec.scoring == "B1" and spec.fit_mode != "B1":
            raise ValueError("scoring B1 requires fit_mode B1 unless derived_b1_from is set")
    if split_kind == "outer" and not any("L0" in spec.name for spec in specs):
        raise ValueError("outer split requires an L0 reference spec")


def _aggregate_cv_inner(
    units: list[dict[str, Any]], specs: list[GeneratorSpec], rs_tables: dict[str, Any],
    stages: tuple[int, ...] = STAGES_MIN,
) -> dict[str, Any]:
    nan = float("nan")
    records = {unit["fold_id"]: unit["per_embryo"] for unit in units}
    # A missing CV stage contributes no P1 value, and is excluded from its macro mean.
    complete_units = [
        {**unit, "per_embryo": {
            embryo: {
                name: {**rec, "rmse_by_stage": {**dict.fromkeys(stages, nan), **rec["rmse_by_stage"]}}
                for name, rec in by_name.items()
            }
            for embryo, by_name in unit["per_embryo"].items()
        }}
        for unit in units
    ]
    result = _aggregate_inner(complete_units, specs, rs_tables, stages)
    for row in result["rows"]:
        rec = records[row["fold_id"]][row["embryo"]][row["generator"]]
        for key, source in (
            ("p3_local_by_stage", rec),
            ("overlap_by_stage", rec["secondary"]),
            ("envelope_oob_by_stage", rec["secondary"]),
        ):
            values = source.get(key, {})
            row[key] = {stage: values.get(stage, nan) for stage in stages}
    return result


def evaluate(
    specs: list[GeneratorSpec],
    split_kind: str,
    frame: str,
    data: HarnessData | None,
    folds: list[int] | None = None,
    confirmatory: bool = False,
    lock_path: str | Path | None = None,
    supplement_path: str | Path = DEFAULT_SUPPLEMENT_PATH,
    max_workers: int = 1,
    units: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Evaluate a parameterized generator list under the M2 split guard."""
    if split_kind == "cv_inner":
        if units is None or folds is not None:
            raise ValueError("cv_inner requires units and does not accept folds")
        if not any(spec.name == "L0" for spec in specs):
            raise ValueError("cv_inner requires an L0 reference spec named 'L0'")
        if any(spec.name == "R" for spec in specs):
            raise ValueError("cv_inner injects R automatically")
        if any(spec.M != 16 for spec in specs):
            raise ValueError("cv_inner requires M=16 for every supplied spec")
    elif units is not None:
        raise ValueError("units are only supported for cv_inner")
    reason = check_guard(specs, split_kind, frame, confirmatory, lock_path, supplement_path)
    if data is None:
        raise ValueError("data is required")
    _validate_specs(specs, split_kind)
    spec_list = list(specs)
    if not any(spec.name == "R" for spec in spec_list):
        spec_list.insert(0, m1_baseline_specs()[0])

    if units is not None:
        validate_cv_units(units, data)
    else:
        all_folds = build_loocv_folds(data.embryos)
        fold_ids = list(range(len(all_folds))) if folds is None else [int(fold_id) for fold_id in folds]
        units = []
        for fold_id in fold_ids:
            fold = all_folds[fold_id]
            if split_kind == "outer":
                units.append({
                    "fold_id": int(fold_id),
                    "train_embryos": sorted(fold["train_embryos"]),
                    "eval_embryos": [str(fold["test_embryo"])],
                    "outer_test_embryo": str(fold["test_embryo"]),
                })
            else:
                t_e, i_e, v_e = build_inner_split(fold_id, data.embryos)
                units.append({
                    "fold_id": int(fold_id),
                    "train_embryos": i_e,
                    "eval_embryos": v_e,
                    "outer_test_embryo": str(fold["test_embryo"]),
                })
    ctx = _build_context(data, units, frame, spec_list, split_kind)
    tasks = [(frame, unit) for unit in units]
    if max_workers <= 1:
        _init_worker(ctx)
        unit_results = [_run_unit(task) for task in tasks]
    else:
        with ProcessPoolExecutor(
            max_workers=int(max_workers),
            initializer=_init_worker,
            initargs=(ctx,),
        ) as executor:
            unit_results = list(executor.map(_run_unit, tasks))
    unit_results.sort(key=lambda result: int(result["fold_id"]))
    guard = {
        "allowed": True,
        "reason": reason,
        "spec_classes": {spec.name: class_id(spec.cls) for spec in spec_list},
    }
    out: dict[str, Any] = {
        "split_kind": split_kind,
        "frame": frame,
        "m1_compatibility_only": frame == "fixed",
        "guard": guard,
        "spec_names": [spec.name for spec in spec_list],
        "units": unit_results,
    }
    if split_kind == "outer":
        out["frames"] = {frame: _aggregate_outer(unit_results, spec_list, frame, data.rs_tables, data.seeds)}
    elif split_kind == "cv_inner":
        out["cv_inner"] = _aggregate_cv_inner(unit_results, spec_list, data.rs_tables)
    else:
        out["inner"] = _aggregate_inner(unit_results, spec_list, data.rs_tables)
    return out


def dump_json(obj: Any, path: Path) -> None:
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
