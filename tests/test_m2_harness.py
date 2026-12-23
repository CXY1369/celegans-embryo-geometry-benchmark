"""T2 tests for the parameterized M2 evaluation harness."""

from __future__ import annotations

import hashlib
import importlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml

from embryo4d.baselines.base import BaseGenerator, TrainTables
from embryo4d.eval.anonymize import (
    CausalDivisionEvent,
    CausalDisappearEvent,
    CausalEvalQuery,
)
from embryo4d.eval.constants import STAGES_MIN
from embryo4d.eval.harness_m2 import (
    DEFAULT_SUPPLEMENT_PATH,
    HarnessData,
    HarnessGuardError,
    GeneratorSpec,
    M1_BASELINE_NAMES,
    M2_INNER_SPLIT_SEED,
    build_inner_split,
    check_guard,
    evaluate,
    load_harness_data,
    m1_baseline_specs,
    _aggregate_inner,
)


class RecordingGenerator(BaseGenerator):
    """Test double: every cell stays at its t0 founder position; records inputs."""

    name = "recording"
    calls: list[tuple[str, Any]] = []

    def fit(self, train_tables, registration, mode, frame):
        RecordingGenerator.calls.append(("fit", {
            "mode": mode,
            "frame": frame,
            "embryos": sorted(train_tables.trajectories["embryo"].astype(str).unique().tolist()),
            "registration_keys": sorted(registration),
            "train_envelopes": sorted(registration.get("train_envelopes", {})),
        }))

    @staticmethod
    def _founder_position(cell_key: str, t0_state: dict[str, np.ndarray], lifespans: dict[str, dict[str, Any]]) -> np.ndarray:
        key = str(cell_key)
        while key not in t0_state:
            key = str(lifespans[key]["mother"])
        return np.asarray(t0_state[key], dtype=np.float64).copy()

    def sample(self, test_inputs, M, seeds):
        RecordingGenerator.calls.append(("sample", test_inputs.embryo))
        rows: list[tuple[int, str, float, float, float, float]] = []
        for sample_id in range(int(M)):
            for _, _, t_min, active_cells in test_inputs.eval_schedule:
                for cell_key in active_cells:
                    pos = self._founder_position(cell_key, test_inputs.t0_state, test_inputs.cell_lifespans)
                    rows.append((sample_id, cell_key, float(t_min), float(pos[0]), float(pos[1]), float(pos[2])))
        return pd.DataFrame(rows, columns=["sample_id", "cell_key", "t_min", "ap", "lr", "dv"])

    def start_b1(self, t0_state, t0_generations, M, seeds):
        RecordingGenerator.calls.append(("start_b1", None))
        state = {str(k): np.asarray(v, dtype=np.float64).copy() for k, v in t0_state.items()}

        class Handler:
            def on_event(self, event):
                if isinstance(event, CausalDivisionEvent):
                    mother_pos = state.pop(event.mother_key)
                    state[event.daughter_keys[0]] = mother_pos.copy()
                    state[event.daughter_keys[1]] = mother_pos.copy()
                    return None
                if isinstance(event, CausalDisappearEvent):
                    state.pop(event.cell_key, None)
                    return None
                if isinstance(event, CausalEvalQuery):
                    rows: list[tuple[int, str, float, float, float, float]] = []
                    for sample_id in range(int(M)):
                        for cell_key in event.active_keys:
                            pos = state[str(cell_key)]
                            rows.append((sample_id, cell_key, float(event.t_min), float(pos[0]), float(pos[1]), float(pos[2])))
                    return pd.DataFrame(rows, columns=["sample_id", "cell_key", "t_min", "ap", "lr", "dv"])
                raise TypeError(type(event).__name__)

        return Handler()


def _recording_spec(name: str = "REC") -> GeneratorSpec:
    return GeneratorSpec(name, RecordingGenerator, {}, "B2", "B2", 98, 2)


def _empty_data() -> HarnessData:
    return HarnessData(*(None,) * 11)


def test_m2_harness_01_closed_import_set() -> None:
    expected = {
        "embryo4d.audit.flags": ("compute_embryo_last_frames", "flag_division_events"),
        "embryo4d.baselines.base": ("BaseGenerator", "TrainTables", "build_b2_test_inputs", "center_trajectories_and_events", "prepare_train_tables"),
        "embryo4d.baselines.l0": ("L0Generator",),
        "embryo4d.baselines.l1": ("L1Generator",),
        "embryo4d.baselines.l2": ("L2Generator",),
        "embryo4d.baselines.reference_r": ("ReferenceRGenerator",),
        "embryo4d.eval.anonymize": ("EmbryoAnonymization", "anonymize_embryo", "anonymize_training_tables", "build_b1_causal_stream"),
        "embryo4d.eval.constants": ("B1_COVERAGE_THRESHOLD", "CONTACT_THRESHOLD_PRIMARY_UM2", "CONTACT_THRESHOLD_SENSITIVITY_UM2", "DEFAULT_SEEDS", "DELTA_PRIMARY", "DELTA_SENSITIVITY", "GUARDRAIL_MAX_STAGE_MEDIAN_EXCESS", "M_DEFAULT", "P3_KNN_K", "STAGES_MIN", "build_loocv_folds", "compute_rs_tables", "make_sample_seeds", "select_eval_frames"),
        "embryo4d.eval.matching": ("B1MatchResult",),
        "embryo4d.eval.metrics": ("aggregate_across_stages", "build_training_knn_graph", "calibrate_db_for_fold", "compute_centroid_error_stage", "compute_chirality_pass_rate", "compute_coverage_and_width_stage", "compute_envelope_oob_rate", "compute_full_vector_p3_stage", "compute_local_knn_p3_stage", "compute_overlap_rate", "compute_pairwise_distance_rms_stage", "compute_stage_rmse_sample_vs_sample", "compute_variance_rank_corr_stage", "contact_f1_jaccard", "delaunay_edge_lengths_all", "precompute_true_delaunay_for_stages"),
        "embryo4d.eval.runner": ("_apply_b1_matching_to_samples", "_compute_real_stage_nn_p01", "_compute_train_stage_means_and_vars", "_evaluate_single_step_division_axes", "_expected_b1_output_times", "_expected_b2_output_times", "_extract_true_stage_positions", "_run_b1_push_generator", "_safe_nanmean", "_samples_df_to_stage_dicts", "_validate_sample_output_completeness", "compute_p1_delta"),
        "embryo4d.eval.stats": ("embryo_bootstrap_ci", "exact_sign_test", "exact_wilcoxon_signed_rank"),
        "embryo4d.manifest": ("sha256_file",),
    }
    for module_name, names in expected.items():
        module = importlib.import_module(module_name)
        for name in names:
            assert getattr(module, name)


def test_m2_harness_02_inner_split_formula() -> None:
    embryos = [f"Sample{i:02d}" for i in range(4, 21)]
    expected = {
        0: ["Sample08", "Sample18", "Sample20"], 1: ["Sample12", "Sample14", "Sample16"],
        2: ["Sample05", "Sample16", "Sample20"], 3: ["Sample04", "Sample10", "Sample17"],
        4: ["Sample13", "Sample16", "Sample20"], 5: ["Sample07", "Sample10", "Sample11"],
        6: ["Sample09", "Sample18", "Sample20"], 7: ["Sample05", "Sample06", "Sample17"],
        8: ["Sample10", "Sample17", "Sample20"], 9: ["Sample04", "Sample17", "Sample19"],
        10: ["Sample04", "Sample17", "Sample18"], 11: ["Sample10", "Sample12", "Sample16"],
        12: ["Sample09", "Sample18", "Sample19"], 13: ["Sample06", "Sample15", "Sample19"],
        14: ["Sample08", "Sample14", "Sample17"], 15: ["Sample05", "Sample13", "Sample18"],
        16: ["Sample11", "Sample14", "Sample16"],
    }
    for fold_id, expected_v in expected.items():
        t_e, i_e, v_e = build_inner_split(fold_id, embryos)
        outer_test = embryos[fold_id]
        assert v_e == expected_v
        assert len(i_e) == 13
        assert sorted(i_e + v_e) == t_e
        assert set(i_e).isdisjoint(v_e)
        assert outer_test not in t_e


def test_m2_harness_03_guard_m2_outer_without_lock() -> None:
    with pytest.raises(HarnessGuardError):
        evaluate([_recording_spec()], "outer", "centered", data=None)


def test_m2_harness_04_guard_lock_hash_mismatch(tmp_path: Path) -> None:
    supplement = tmp_path / "supplement.yaml"
    lock = tmp_path / "lock.yaml"
    supplement.write_text("lock_sha256: " + "0" * 64 + "\n", encoding="utf-8")
    lock.write_text("anything\n", encoding="utf-8")
    with pytest.raises(HarnessGuardError, match="lock sha256 mismatch"):
        check_guard([_recording_spec()], "outer", "centered", confirmatory=True, lock_path=lock, supplement_path=supplement)


def test_m2_harness_05_guard_confirmatory_requires_lock(tmp_path: Path) -> None:
    supplement = tmp_path / "supplement.yaml"
    supplement.write_text("lock_sha256: null\n", encoding="utf-8")
    with pytest.raises(HarnessGuardError, match="lock_sha256 is null"):
        check_guard([_recording_spec()], "outer", "centered", confirmatory=True, lock_path=None, supplement_path=supplement)
    supplement.write_text("lock_sha256: " + "0" * 64 + "\n", encoding="utf-8")
    with pytest.raises(HarnessGuardError, match="lock_path"):
        check_guard([_recording_spec()], "outer", "centered", confirmatory=True, lock_path=None, supplement_path=supplement)


def test_m2_harness_06_guard_uses_class_not_name() -> None:
    with pytest.raises(HarnessGuardError, match="not an M1 baseline class"):
        check_guard([GeneratorSpec("L0", RecordingGenerator, {}, "B2", "B2", 98, 2)], "outer", "centered")


def test_m2_harness_07_guard_empty_and_mixed_specs() -> None:
    with pytest.raises(HarnessGuardError, match="empty spec list"):
        check_guard([], "outer", "centered")
    with pytest.raises(HarnessGuardError):
        check_guard(m1_baseline_specs() + [_recording_spec()], "outer", "centered")


def test_m2_harness_08_guard_all_m1_baselines() -> None:
    assert check_guard(m1_baseline_specs(), "outer", "centered") == "outer: all specs are M1 baseline classes"
    assert check_guard(m1_baseline_specs(), "outer", "fixed") == "outer: all specs are M1 baseline classes"


def test_m2_harness_09_guard_confirmatory_hash_match(tmp_path: Path) -> None:
    lock = tmp_path / "lock.yaml"
    lock.write_text("locked\n", encoding="utf-8")
    digest = hashlib.sha256(lock.read_bytes()).hexdigest()
    supplement = tmp_path / "supplement.yaml"
    supplement.write_text(f"lock_sha256: {digest}\n", encoding="utf-8")
    assert check_guard([_recording_spec()], "outer", "centered", confirmatory=True, lock_path=lock, supplement_path=supplement) == "confirmatory: lock sha256 matched"


def test_m2_harness_10_fixed_frame_rejects_m2() -> None:
    with pytest.raises(HarnessGuardError, match="fixed frame"):
        check_guard([_recording_spec()], "inner", "fixed")


def test_m2_harness_11_spec_validation_before_data() -> None:
    empty = _empty_data()
    with pytest.raises(ValueError, match="unique"):
        evaluate([_recording_spec("same"), _recording_spec("same")], "inner", "centered", empty)
    with pytest.raises(ValueError, match="seed_index"):
        evaluate([GeneratorSpec("bad_seed", RecordingGenerator, {}, "B2", "B2", 6, 2)], "inner", "centered", empty)
    with pytest.raises(ValueError, match="fit_mode"):
        evaluate([GeneratorSpec("bad_route", RecordingGenerator, {}, "B2", "B1", 98, 2)], "inner", "centered", empty)


def test_m2_harness_12_m1_specs_match_runner() -> None:
    specs = m1_baseline_specs()
    assert [s.name for s in specs] == list(M1_BASELINE_NAMES)
    assert {s.name: s.seed_index for s in specs} == {"R": 4, "L0": 0, "L0_mean": 5, "L1": 1, "L2": 2, "L2_B1": 2}
    assert next(s for s in specs if s.name == "L0_mean").kwargs["deterministic_mean"] is True
    assert next(s for s in specs if s.name == "R").M is None
    assert next(s for s in specs if s.name == "L2_B1").derived_b1_from == "L2"


def test_m2_harness_13_extract_and_compare(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    source = repo_root / "runs/run_m1_baselines/20261125_120540/m1_baselines_and_power.json"
    extract_script = repo_root / "scripts/extract_eval_frames.py"
    compare_script = repo_root / "scripts/compare_m1_runs.py"
    a = tmp_path / "a.json"
    b = tmp_path / "b.json"
    for target in (a, b):
        result = subprocess.run([sys.executable, str(extract_script), str(source), str(target)], cwd=repo_root)
        assert result.returncode == 0
    result = subprocess.run([sys.executable, str(compare_script), str(a), str(b), "--b1-generators", "__none__"], cwd=repo_root)
    assert result.returncode == 0
    payload = json.loads(a.read_text(encoding="utf-8"))
    assert set(payload["eval_results"]["frames"]) == {"centered", "fixed"}
    for frame in payload["eval_results"]["frames"].values():
        assert "P2" not in frame


@pytest.fixture(scope="module")
def real_eval_bundle():
    data = load_harness_data()
    rec_b1 = GeneratorSpec("REC_B1", RecordingGenerator, {}, "B1", "B1", 98, 2)
    rec_b2 = GeneratorSpec("REC_B2", RecordingGenerator, {}, "B2", "B2", 99, 2)
    RecordingGenerator.calls.clear()
    out_b1 = evaluate([rec_b1], "inner", "centered", data, folds=[0])
    calls_b1 = list(RecordingGenerator.calls)
    RecordingGenerator.calls.clear()
    out_b2 = evaluate([rec_b2], "inner", "centered", data, folds=[0])
    calls_b2 = list(RecordingGenerator.calls)
    return data, out_b1, calls_b1, out_b2, calls_b2


def test_m2_harness_14_routing(real_eval_bundle) -> None:
    _, out_b1, calls_b1, out_b2, calls_b2 = real_eval_bundle
    assert any(kind == "start_b1" for kind, _ in calls_b1)
    assert not any(kind == "sample" for kind, _ in calls_b1)
    assert any(kind == "sample" for kind, _ in calls_b2)
    assert not any(kind == "start_b1" for kind, _ in calls_b2)
    assert [p["mode"] for kind, p in calls_b1 if kind == "fit"] == ["B1"]
    assert [p["mode"] for kind, p in calls_b2 if kind == "fit"] == ["B2"]
    assert out_b1["spec_names"] == ["R", "REC_B1"]


def test_m2_harness_15_inner_training_lists_do_not_leak(real_eval_bundle) -> None:
    data, out_b1, calls_b1, out_b2, calls_b2 = real_eval_bundle
    t_e, i_e, v_e = build_inner_split(0, data.embryos)
    assert t_e == sorted(set(i_e + v_e))
    for out in (out_b1, out_b2):
        unit = out["units"][0]
        audit = unit["audit"]
        for key in ("b2_train_table_embryos", "b1_train_table_embryos", "db_train_embryos", "p3_mean_train_embryos", "R_source_embryos"):
            assert audit[key] == i_e
            assert "Sample04" not in audit[key]
        assert audit["real_nn_p01_embryos"] == data.embryos
        assert unit["eval_embryos"] == v_e
    for calls in (calls_b1, calls_b2):
        fit_calls = [payload for kind, payload in calls if kind == "fit"]
        assert fit_calls and all(payload["embryos"] == i_e for payload in fit_calls)
        assert any(payload["train_envelopes"] == i_e for payload in fit_calls)


def test_m2_harness_16_reference_r_is_bitwise_same(real_eval_bundle) -> None:
    _, out_b1, _, out_b2, _ = real_eval_bundle
    rows_b1 = [row for row in out_b1["inner"]["rows"] if row["generator"] == "R"]
    rows_b2 = [row for row in out_b2["inner"]["rows"] if row["generator"] == "R"]
    assert rows_b1 == rows_b2
    assert all(row["p1_delta_vs_R_macro"] == 0 for row in rows_b1)


def test_m2_harness_17_inner_row_appends_new_fields_without_changing_old_values() -> None:
    rec = {
        "rmse_by_stage": {0: 2.0},
        "n_cells_by_stage": {0: 1},
        "p3_local_agg": {"macro": 1.0},
        "p3_full_agg": {"macro": 3.0},
        "p4_f1_by_thr": {"1.0": {"agg": {"macro": 4.0}}},
        "secondary": {
            "overlap_lt_2um_macro": 5.0,
            "overlap_lt_p01_real_macro": 6.0,
            "envelope_oob_macro": 7.0,
            "coverage_90_macro": 8.0,
            "width_90_um_macro": 9.0,
        },
    }
    unit = {
        "fold_id": 0,
        "eval_embryos": ["E"],
        "per_embryo": {"E": {"G": rec, "R": {**rec, "rmse_by_stage": {0: 1.0}}}},
    }
    out = _aggregate_inner(
        [unit],
        [GeneratorSpec("G", RecordingGenerator, {}, "B2", "B2", 98, 2)],
        {"r_s_centered_um": {0: 1.0}},
        stages=(0,),
    )
    row = out["rows"][0]
    assert row["p1_delta_vs_R_macro"] == 1.0
    assert row["p3_local_macro"] == 1.0
    assert row["p3_full_macro"] == 3.0
    assert row["coverage_90_macro"] == 8.0
    assert row["width_90_um_macro"] == 9.0


def test_m2_harness_18_run_unit_m_by_gen_preserves_rows_and_reports_m(real_eval_bundle) -> None:
    _, _, _, out_b2, _ = real_eval_bundle
    unit = out_b2["units"][0]
    assert unit["m_by_gen"]["R"] == 13
    assert unit["m_by_gen"]["REC_B2"] == 2
    assert all("p1_delta_vs_R_macro" in row for row in out_b2["inner"]["rows"])
