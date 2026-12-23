"""Scientific stops and timing projections for the M2 CV driver."""

import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from embryo4d.models import division, migration


@pytest.fixture
def driver(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from scripts import run_m2_cv

    return run_m2_cv


def test_r5_training_records_typed_data_stop_with_new_message(driver, tmp_path, monkeypatch):
    message = "the registered minimum supervision was not reached"

    def stop(*args):
        raise driver.CVDataStop(message)

    monkeypatch.setattr(driver, "_train_component", stop)
    fatal_stop, arm_stop = tmp_path / "fatal", tmp_path / "T2"
    result = driver._training_job(None, "T2", driver.ARMS["T2"], "mig", fatal_stop, arm_stop)
    assert result["failure"] == message
    assert "CVDataStop" in result["traceback"]
    assert arm_stop.exists()
    assert not fatal_stop.exists()
    with pytest.raises(driver.CVStop, match=message) as exc:
        driver._training_job(None, "C_t0", driver.C_T0, "mig", fatal_stop, tmp_path / "C_t0")
    assert exc.value.status == "baseline_failed"


def test_r5_plain_value_error_with_old_message_still_propagates(driver, tmp_path, monkeypatch):
    error = ValueError("migration training set is empty")

    def stop(*args):
        raise error

    monkeypatch.setattr(driver, "_train_component", stop)
    arm_stop = tmp_path / "N1"
    with pytest.raises(ValueError) as exc:
        driver._training_job(None, "N1", driver.ARMS["N1"], "mig", tmp_path / "fatal", arm_stop)
    assert exc.value is error
    assert not arm_stop.exists()


@pytest.mark.parametrize("source", ["migration", "time_windows", "batch", "division"])
def test_r5_model_supervision_stops_raise_shared_type(driver, source):
    train = SimpleNamespace(mode="B2", migration=SimpleNamespace(frame_idx=np.array([], dtype=int), delta=[]),
                            division=SimpleNamespace(frame_idx=[]), frames=[])
    zero = torch.empty((0, 3))
    anchors = division.DivisionAnchorSet(np.empty((0, 3)), np.empty((0, 3)), np.empty(0, dtype=bool), 0)
    with pytest.raises(driver.CVDataStop):
        if source == "migration":
            migration.MigrationOperator("C2").fit(train, 0.0, 1, 1)
        elif source == "time_windows":
            migration.time_window_weights(train)
        elif source == "batch":
            migration._migration_loss(zero, zero, zero, torch.empty(0, dtype=torch.long), "frame")
        else:
            division.DivisionOperator("C2").fit(train, 0.0, 1, 1, anchor_set=anchors)


@pytest.fixture
def timing_measurements(driver):
    measurements = {
        f"train_{arm}": {"wall_seconds": 3, "result": {"epoch_seconds": [2]}}
        for arm in (*driver.INITIAL_MIGRATION, "division")
    }
    measurements.update({
        "calibration": {"wall_seconds": 1},
        "evaluation": {"result": [
            {"cache": "cold", "wall_seconds": 85, "m2_sample_seconds": 40},
            {"cache": "hot", "wall_seconds": 80, "m2_sample_seconds": 40},
            {"cache": "hot_references", "wall_seconds": 20, "m2_sample_seconds": 0},
        ]},
        "sample_rollouts": {"result": [
            {"arm": arm, "samples": 2, "sample_wall_seconds": 1.25} for arm in ("N1", "N2")
        ]},
        "sample_N0": {"result": {"arm": "N0", "samples": 2, "sample_wall_seconds": 1.25}},
    })
    for name in ("fingerprints", "fingerprints_N0", "fingerprints_N1", "fingerprints_N2", "iv_curvature",
                 "division_screen_one_step", "multistep_one_embryo"):
        measurements[name] = {"wall_seconds": 10, "result": {"fit_seconds": 2, "diagnostic_seconds": 3}}
    measurements["division_screen_one_step"]["result"]["audit"] = {
        "division_screen_seconds": 3,
        "available_division_count": 5,
    }
    return measurements


def _project_timing(driver, measurements):
    return driver._extrapolation(measurements, {1: SimpleNamespace(epochs_div=5)}, 4, 2)


def test_r3_measured_iv_curvature_cost_tracks_separate_cv_passes(driver, timing_measurements):
    base = _project_timing(driver, timing_measurements)
    slower = deepcopy(timing_measurements)
    slower["iv_curvature"]["wall_seconds"] += 4
    slower["iv_curvature"]["result"]["diagnostic_seconds"] += 4
    projected = _project_timing(driver, slower)

    # Four initial curvature arms plus one separately rerun control IV per fold.
    n_folds = len(driver.CV_HOLDOUT)
    scale = sum(map(len, driver.CV_HOLDOUT.values())) / (n_folds * 4)
    baseline = base["baseline"]["task_seconds"]
    slower_baseline = projected["baseline"]["task_seconds"]
    assert slower_baseline["initial_diagnostics"] - baseline["initial_diagnostics"] == pytest.approx(4 * n_folds * 4 * scale)
    assert slower_baseline["control_iv"] - baseline["control_iv"] == pytest.approx(4 * n_folds * scale)

    additions = base["worst_case_additions"]["task_seconds"]
    slower_additions = projected["worst_case_additions"]["task_seconds"]
    # Two T arm IV passes, two distinct entry IV passes, three final curvature passes.
    for stage, passes in (("reversion_T1_T2", 2), ("entry_division_and_reversion", 2), ("final_chain_diagnostics", 3)):
        assert slower_additions[stage] - additions[stage] == pytest.approx(4 * n_folds * passes * scale)


@pytest.mark.parametrize("arm", ["N0", "N1", "N2"])
def test_r3_initial_diagnostics_use_each_measured_network_fingerprint(driver, timing_measurements, arm):
    base = _project_timing(driver, timing_measurements)["baseline"]["task_seconds"]
    fingerprint = timing_measurements[f"fingerprints_{arm}"]
    fingerprint["wall_seconds"] += 4
    fingerprint["result"]["diagnostic_seconds"] += 4
    slower = _project_timing(driver, timing_measurements)["baseline"]["task_seconds"]
    assert slower["initial_diagnostics"] - base["initial_diagnostics"] == pytest.approx(4 * len(driver.CV_HOLDOUT))


def test_r3_initial_scoring_uses_measured_projection_rollout_once(driver, timing_measurements):
    key = "evaluate_R_L0_C_t0_N0_N1_N2"
    base = _project_timing(driver, timing_measurements)["baseline"]["task_seconds"][key]
    timing_measurements["sample_N0"]["result"]["sample_wall_seconds"] += 4
    slower = _project_timing(driver, timing_measurements)["baseline"]["task_seconds"][key]
    assert slower - base == pytest.approx(4 / 2 * driver.M * sum(map(len, driver.CV_HOLDOUT.values())))


def test_r3_scoring_charges_shared_references_once_per_stage(driver, timing_measurements):
    base = _project_timing(driver, timing_measurements)
    for item in timing_measurements["evaluation"]["result"]:
        item["wall_seconds"] += 4
    slower = _project_timing(driver, timing_measurements)
    # Four initial arms share the same two references, as do the two T arms.
    full_cv_delta = 4 * sum(map(len, driver.CV_HOLDOUT.values())) / 4
    for part, stage in (("baseline", "evaluate_R_L0_C_t0_N0_N1_N2"),
                        ("worst_case_additions", "reversion_T1_T2")):
        assert slower[part]["task_seconds"][stage] - base[part]["task_seconds"][stage] == pytest.approx(full_cv_delta)


def test_r3_timing_measures_new_workloads_and_stops_over_budget(driver, tmp_path, monkeypatch, timing_measurements):
    reference = tmp_path / "registered_division.json"
    reference.write_text("{}", encoding="utf-8")
    args = driver._parser().parse_args([
        "timing", "--fold", "1", "--output-dir", str(tmp_path / "timing"),
        "--weights-dir", str(tmp_path / "shared_weights"), "--division-reference", str(reference), "--workers", "2",
    ])
    fold = driver.FoldInputs(None, driver.cv_unit(1), args.output_dir, args.output_dir / "weights", "head",
                             driver.MIGRATION_EPOCHS, 5, "fixture", {}, {"path": str(reference)}, None, {})
    diagnostics = {}
    timing_measurements["iv_curvature"]["wall_seconds"] = 100_000
    timing_measurements["iv_curvature"]["result"]["diagnostic_seconds"] = 99_993

    def measured(fn, tasks, workers):
        results = {}
        for label, task in tasks.items():
            if fn is driver._timed_diagnostics:
                _, arm, _, kinds, rules = task
                assert rules == driver.load_cv_rules()
                diagnostics[label] = (arm, kinds)
            if fn is driver._prepare_fold:
                results[label] = (fold, {"wall_seconds": timing_measurements[label]["wall_seconds"]})
            elif isinstance(label, int):
                sample = next(item for item in timing_measurements["sample_rollouts"]["result"] if item["arm"] == task[1])
                results[label] = (sample, {"wall_seconds": 1})
            else:
                item = timing_measurements[label]
                results[label] = (item["result"], {"wall_seconds": item.get("wall_seconds", 1)})
        return results

    monkeypatch.setattr(driver, "_cv_data", lambda _: None)
    monkeypatch.setattr(driver, "_file_roles", lambda _: [])
    monkeypatch.setattr(driver, "_registered_division_epochs", lambda _: 5)
    monkeypatch.setattr(driver, "_parallel", measured)
    journal = driver._Journal(args)
    journal.record["git"] = {"commit": "head", "dirty": False}
    with pytest.raises(driver.CVStop) as exc:
        driver._execute_timing(args, journal)

    assert exc.value.status == "timing_over_budget"
    report = json.loads((args.output_dir / "timing.json").read_text(encoding="utf-8"))
    assert report["budget_seconds"] == 6 * 3600
    assert report["over_budget"] and report["extrapolation"]["estimated_total_seconds"] > report["budget_seconds"]
    assert report["measurements"]["sample_N0"]["result"]["arm"] == "N0"
    assert diagnostics["iv_curvature"] == ("C_t0", ("iv", "curvature"))
    for arm in ("N0", "N1", "N2"):
        assert diagnostics[f"fingerprints_{arm}"] == (arm, ("fingerprints",))
    assert not args.weights_dir.exists()
