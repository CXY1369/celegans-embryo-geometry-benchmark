"""Split, data-boundary, scoring, and decision checks for M2 cross-validation."""

from dataclasses import replace
import builtins
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from embryo4d.eval import harness_m2 as harness
from embryo4d.eval import cv_inner as decision
from embryo4d.eval.constants import DEFAULT_SEEDS, STAGES_MIN, make_sample_seeds, select_eval_frames


def _small_data(embryos, scales=None):
    stages = (0, *STAGES_MIN)
    keys_t0 = ("ABa", "ABp", "EMS", "P2")
    keys_post = ("ABal", "ABp", "EMS", "P2", "ABar")
    base_pos = np.array([[0.0, 0, 0], [2, 0, 0], [0, 3, 0], [0, 0, 4], [1, 1, 1]])
    scale_by_embryo = scales or {embryo: 1.0 + i for i, embryo in enumerate(embryos)}
    trajectories = pd.DataFrame([
        (embryo, cell, frame, time, *pos, True)
        for embryo in embryos
        for frame, time in enumerate(stages, 1)
        for cell, pos in zip(keys_t0 if time == 0 else keys_post, base_pos * scale_by_embryo[embryo])
    ], columns=["embryo", "cell", "frame", "t_min", "ap", "lr", "dv", "in_seg"])
    cells = pd.DataFrame([
        (embryo, cell, mother, "AB", 3 if mother else 2, "fixed", birth, div, birth_frame, end_frame, end, cycle)
        for embryo in embryos for cell, mother, birth, div, birth_frame, end_frame, end, cycle in (
            ("ABa", "", -2.0, 5.0, 1, 1, "divided", 7.0),
            *((cell, "ABa", 5.0, np.nan, 2, len(stages), "recording_end", np.nan) for cell in ("ABal", "ABar")),
            *((cell, "", -2.0, np.nan, 1, len(stages), "recording_end", np.nan) for cell in ("ABp", "EMS", "P2")),
        )
    ], columns=[
        "embryo", "cell", "mother", "founder", "generation", "birth_axis", "birth_t_min", "div_t_min",
        "birth_frame", "end_frame", "end_reason", "cycle_min",
    ])
    events = pd.DataFrame([
        (embryo, "ABa", "ABal", "ABar", "lr", 1, 2, 5.0, *([0.0] * 9))
        for embryo in embryos
    ], columns=[
        "embryo", "mother", "daughter_1", "daughter_2", "letter_axis", "mother_end_frame", "birth_frame", "t_div_min",
        *(f"{p}_{a}" for p in ("mother_end", "d1_birth", "d2_birth") for a in ("ap", "lr", "dv")),
    ])
    return harness.HarnessData(
        list(embryos), trajectories, cells, events, select_eval_frames(trajectories),
        {key: dict.fromkeys(STAGES_MIN, 1.0) for key in ("r_s_centered_um", "r_s_fixed_um")},
        {embryo: pd.DataFrame({"cell1": ["ABal"], "cell2": ["ABp"], **{
            str(frame): [2.0] for frame in range(2, len(stages) + 1)
        }}) for embryo in embryos},
        {embryo: {"semi_axes_um": [100.0] * 3, "center_body_um": [0.0] * 3, "axes_body": np.eye(3).tolist()}
         for embryo in embryos},
        {}, dict(DEFAULT_SEEDS), [],
    )


def test_cv01_derived_permutation_detects_missing_swap(monkeypatch):
    from embryo4d.eval import cv_inner

    # The 17 derived inputs are Sample04 through Sample20 inclusive.
    all_embryos = [f"Sample{i:02d}" for i in range(4, 21)]
    cv_inner.derived_permutation_check(all_embryos)
    monkeypatch.setitem(cv_inner.CV_HOLDOUT, 1, ("Sample06", "Sample07", "Sample15", "Sample19"))
    with pytest.raises(ValueError, match="permutation"):
        cv_inner.derived_permutation_check(all_embryos)


def test_cv02_validates_single_and_complete_units_and_rejects_leaks():
    from embryo4d.eval.cv_inner import CV_I0, cv_units, validate_cv_report, validate_cv_units

    data = _small_data(CV_I0)
    units = cv_units()
    first = units[0]
    validate_cv_units(units, data)
    validate_cv_units([first], data)
    bad_emb = "Sample08"
    for invalid_units, invalid_data in (
        ([{**first, "train_embryos": sorted(first["train_embryos"] + first["eval_embryos"])}], data),
        ([first, first], data),
        ([first], replace(data, embryos=[*data.embryos, bad_emb])),
        ([first], replace(data, traj_df=pd.concat([data.traj_df, data.traj_df.iloc[[0]].assign(embryo=bad_emb)]))),
        ([first], replace(data, cells_df=pd.concat([data.cells_df, data.cells_df.iloc[[0]].assign(embryo=bad_emb)]))),
        ([first], replace(data, events_df=pd.concat([data.events_df, data.events_df.iloc[[0]].assign(embryo=bad_emb)]))),
        ([first], replace(data, eval_frames_df=data.eval_frames_df.assign(embryo=bad_emb))),
        ([first], replace(data, stat_by_embryo={**data.stat_by_embryo, bad_emb: pd.DataFrame()})),
        ([first], replace(data, envelopes_by_embryo={**data.envelopes_by_embryo, bad_emb: {}})),
        ([{**first, "sampling_base": first["sampling_base"] + 1}], data),
    ):
        with pytest.raises(ValueError):
            validate_cv_units(invalid_units, invalid_data)

    validate_cv_report(units)
    with pytest.raises(ValueError, match="three|1, 2, 3"):
        validate_cv_report(units[:2])
    with pytest.raises(ValueError, match="three|1, 2, 3"):
        validate_cv_report([first, first, units[2]])


def test_cv03_seeds_are_distinct_across_folds_and_streams():
    from embryo4d.eval.cv_inner import cv_seed

    streams = ("migration_train", "division_train", "sampling", "diagnostics", "bootstrap")
    assert cv_seed(2, "sampling") == 20261202 + 2003
    assert len({cv_seed(s, stream) for s, stream in itertools.product(range(1, 4), streams)}) == 15


def test_cv04_cv_evaluate_requires_exact_references_and_sample_count():
    from embryo4d.eval.cv_inner import CV_I0, cv_unit

    data = _small_data(CV_I0)
    r, l0 = harness.m1_baseline_specs()[:2]
    l0 = replace(l0, M=16)
    unit = cv_unit(1)
    assert harness.check_guard([l0], "cv_inner", "centered") == "cv_inner: I_0 only, held-out H_s never trained on"
    assert harness.check_guard([r, l0], "outer", "centered") == "outer: all specs are M1 baseline classes"
    cases = (
        ([l0], "inner", "centered", {"units": [unit]}, "units.*cv_inner"),
        ([l0], "cv_inner", "centered", {}, "units"),
        ([l0], "cv_inner", "centered", {"units": [unit], "folds": [0]}, "folds"),
        ([l0], "cv_inner", "fixed", {"units": [unit]}, "centered"),
        ([], "cv_inner", "centered", {"units": [unit]}, "L0"),
        ([replace(l0, name="L0_cv")], "cv_inner", "centered", {"units": [unit]}, "L0"),
        ([l0, replace(l0, name="other", M=8)], "cv_inner", "centered", {"units": [unit]}, "M.*16"),
        ([r, l0], "cv_inner", "centered", {"units": [unit]}, "R"),
    )
    for specs, kind, frame, kwargs, message in cases:
        with pytest.raises(ValueError, match=message):
            harness.evaluate(specs, kind, frame, data, **kwargs)


def test_cv05_restricted_loader_does_not_open_excluded_inputs(tmp_path, monkeypatch):
    from types import SimpleNamespace

    data = _small_data(["E1", "E2", "E3"])
    derived = tmp_path / "derived"
    envelopes = derived / "m1" / "embryo_envelope"
    envelopes.mkdir(parents=True)
    stats = tmp_path / "stats"
    config = tmp_path / "paths.yaml"
    config.write_text("fixture", encoding="utf-8")
    registration = tmp_path / "configs/registration/m1_registration.yaml"
    registration.parent.mkdir(parents=True)
    registration.write_text(yaml.safe_dump({"stages": data.rs_tables}), encoding="utf-8")
    for tag, table in (("trajectories", data.traj_df), ("cells", data.cells_df), ("events", data.events_df)):
        table.to_csv(derived / f"{tag}.csv", index=False)
    fate = derived / "sample04_fate_h.json"
    fate.write_text("unparseable", encoding="utf-8")
    for embryo in data.embryos:
        folder = stats / embryo
        folder.mkdir(parents=True)
        stat = folder / f"{embryo}_Stat.csv"
        env = envelopes / f"{embryo}.json"
        if embryo == "E3":
            stat.write_text("unparseable", encoding="utf-8")
            env.write_text("unparseable", encoding="utf-8")
        else:
            data.stat_by_embryo[embryo].to_csv(stat, index=False)
            env.write_text("{}", encoding="utf-8")
    # Keep the real data-file readers and registered-file parsing under test.
    cfg = SimpleNamespace(
        repo_root=tmp_path, config_path=config, derived_dir=derived, dataset_g_dir=stats, embryos=data.embryos,
    )
    monkeypatch.setattr(harness, "load_config", lambda _: cfg)
    forbidden = {fate, stats / "E3" / "E3_Stat.csv", envelopes / "E3.json"}
    opened = []
    calls = []

    def track(function):
        def wrapped(path, *args, **kwargs):
            if isinstance(path, (str, Path)):
                opened.append(Path(path))
            return function(path, *args, **kwargs)
        return wrapped

    def check_frames(traj, **kwargs):
        assert set(traj["embryo"]) == {"E1", "E2"}
        return select_eval_frames(traj, **kwargs)

    compute_rs_tables = harness.compute_rs_tables

    def record_recomputation(*args, **kwargs):
        calls.append("compute_rs_tables")
        return compute_rs_tables(*args, **kwargs)

    monkeypatch.setattr(builtins, "open", track(builtins.open))
    monkeypatch.setattr(Path, "read_text", track(Path.read_text))
    monkeypatch.setattr(pd, "read_csv", track(pd.read_csv))
    monkeypatch.setattr(harness, "select_eval_frames", check_frames)
    monkeypatch.setattr(harness, "compute_rs_tables", record_recomputation)
    try:
        loaded = harness.load_harness_data(allowed_embryos=["E1", "E2"])
    finally:
        assert not forbidden.intersection(opened)
        assert calls == []
    assert loaded.embryos == ["E1", "E2"]
    assert loaded.fate_h_map == {}
    assert not forbidden.intersection(loaded.input_paths)
    for table in loaded.traj_df, loaded.cells_df, loaded.events_df:
        assert set(table["embryo"]) == {"E1", "E2"}
        assert table.index.equals(pd.RangeIndex(len(table)))
    with pytest.raises((json.JSONDecodeError, ValueError)):
        harness.load_harness_data()
    assert fate in opened


@pytest.fixture(scope="module")
def cv_data():
    from embryo4d.eval.cv_inner import CV_I0

    return harness.load_harness_data(allowed_embryos=CV_I0)


@pytest.mark.slow
def test_cv06_only_reads_registered_rs(monkeypatch):
    from embryo4d.eval.cv_inner import CV_I0

    calls = []
    original = harness.compute_rs_tables

    def wrapped(*args, **kwargs):
        calls.append(True)
        return original(*args, **kwargs)

    monkeypatch.setattr(harness, "compute_rs_tables", wrapped)
    data = harness.load_harness_data(allowed_embryos=CV_I0)
    assert calls == []
    reg_path = next(path for path in data.input_paths if path.name == "m1_registration.yaml")
    expected = yaml.safe_load(reg_path.read_text(encoding="utf-8"))["stages"]
    for name in ("r_s_centered_um", "r_s_fixed_um"):
        assert data.rs_tables[name].keys() == set(STAGES_MIN)
        assert all(type(stage) is int for stage in data.rs_tables[name])
        assert all(data.rs_tables[name][stage].hex() == float(expected[name][stage]).hex() for stage in STAGES_MIN)


def test_cv07_context_p01_and_calibration_are_training_unit_local():
    data = _small_data(["E1", "E2", "E3", "E4"], {"E1": 2.0, "E2": 3.0, "E3": 0.25, "E4": 4.0})
    units = [
        {"fold_id": 1, "train_embryos": ["E1", "E2"], "eval_embryos": ["E3"]},
        {"fold_id": 2, "train_embryos": ["E3", "E4"], "eval_embryos": ["E1"]},
    ]
    ctx = harness._build_context(data, units, "centered", [], "cv_inner")
    assert "real_nn_p01" not in ctx
    distances = []
    for embryo in ("E1", "E2"):
        frame = data.traj_df.query("embryo == @embryo and t_min == 10")
        points = frame[["ap", "lr", "dv"]].to_numpy()
        distance = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=-1)
        np.fill_diagonal(distance, np.inf)
        distances.extend(distance.min(axis=1))
    assert ctx["real_nn_p01_by_unit"][1][10] == np.percentile(distances, 1)
    traj = data.traj_df.copy()
    xyz = ["ap", "lr", "dv"]
    traj.loc[traj["embryo"] == "E3", xyz] *= 10
    events = data.events_df.copy()
    events.loc[events["embryo"] == "E3", ["d1_birth_ap", "d2_birth_ap"]] += 1000.0
    poisoned = replace(
        data, traj_df=traj, events_df=events,
        envelopes_by_embryo={**data.envelopes_by_embryo, "E3": {
            **data.envelopes_by_embryo["E3"], "semi_axes_um": [1000.0] * 3,
        }},
    )
    rerun = harness._build_context(poisoned, units, "centered", [], "cv_inner")
    assert rerun["real_nn_p01_by_unit"][1] == ctx["real_nn_p01_by_unit"][1]
    assert rerun["real_nn_p01_by_unit"][2] != ctx["real_nn_p01_by_unit"][2]
    assert rerun["p4_train_embryos_by_unit"][1] == units[0]["train_embryos"]
    assert json.dumps(rerun["p4_calib_by_unit"][1], sort_keys=True) == json.dumps(ctx["p4_calib_by_unit"][1], sort_keys=True)
    original_means, original_vars = harness._compute_train_stage_means_and_vars(
        units[0]["train_embryos"], ctx["true_stage_pos"], frame="centered",
    )
    poisoned_means, poisoned_vars = harness._compute_train_stage_means_and_vars(
        units[0]["train_embryos"], rerun["true_stage_pos"], frame="centered",
    )
    for stage, means in original_means.items():
        for cell, mean in means.items():
            np.testing.assert_array_equal(poisoned_means[stage][cell], mean)
    assert poisoned_vars == original_vars
    for embryo in units[0]["train_embryos"]:
        pd.testing.assert_frame_equal(rerun["events_by_emb"][embryo], ctx["events_by_emb"][embryo])
        assert rerun["envelopes_by_embryo"][embryo] == ctx["envelopes_by_embryo"][embryo]


@pytest.mark.slow
def test_cv08_real_per_unit_p01_matches_reference(cv_data):
    from embryo4d.eval.cv_inner import cv_units

    ctx = harness._build_context(cv_data, cv_units(), "centered", [], "cv_inner")
    expected = {
        101: {10: 6.632, 150: 2.365, 200: 1.757},
        102: {10: 5.000, 150: 2.487, 200: 1.801},
        103: {10: 5.000, 150: 2.541, 200: 1.905},
    }
    for fold_id, thresholds in expected.items():
        for stage, value in thresholds.items():
            assert ctx["real_nn_p01_by_unit"][fold_id][stage] == pytest.approx(value, abs=1e-3)


def test_cv09_unit_sampling_seed_is_shared_and_fits_exclude_holdout(monkeypatch):
    from embryo4d.eval.cv_inner import CV_I0, cv_unit

    calls = []

    class RecordingGenerator:
        def fit(self, train_tables, registration, mode, frame):
            calls.append(("fit", sorted(train_tables.trajectories["embryo"].unique())))

        def sample(self, test_inputs, M, seeds):
            calls.append(("sample", list(seeds)))
            return pd.DataFrame([
                (index, cell, time, *test_inputs.t0_state[cell if cell in test_inputs.t0_state else "ABa"])
                for index in range(M) for _, _, time, keys in test_inputs.eval_schedule for cell in keys
            ], columns=["sample_id", "cell_key", "t_min", "ap", "lr", "dv"])

    unit = cv_unit(1)
    embryos = [*unit["train_embryos"], unit["eval_embryos"][0]]
    data = _small_data(sorted(embryos), dict.fromkeys(CV_I0, 1.0))
    unit["eval_embryos"] = [unit["eval_embryos"][0]]
    r = harness.m1_baseline_specs()[0]
    specs = [r, harness.GeneratorSpec("A", RecordingGenerator, M=16, seed_index=1),
             harness.GeneratorSpec("B", RecordingGenerator, M=16, seed_index=1)]
    ctx = harness._build_context(data, [unit], "centered", specs, "cv_inner")
    monkeypatch.setattr(harness, "_WORKER_CTX", ctx)
    cv = harness._run_unit(("centered", unit))
    assert [value for kind, value in calls if kind == "fit"] == [unit["train_embryos"]] * 2
    expected = make_sample_seeds(unit["sampling_base"], 0, 1, 16)
    assert [value for kind, value in calls if kind == "sample"] == [expected, expected]
    assert cv["audit"]["real_nn_p01_embryos"] == unit["train_embryos"]
    assert cv["audit"]["real_nn_p01"] == ctx["real_nn_p01_by_unit"][unit["fold_id"]]
    assert cv["m_by_gen"]["R"] == len(unit["train_embryos"])
    assert set(cv["per_embryo"][unit["eval_embryos"][0]]["A"]["secondary"]["overlap_by_stage"]) == set(STAGES_MIN)
    calls.clear()
    legacy_unit = {key: value for key, value in unit.items() if key != "sampling_base"}
    legacy_ctx = harness._build_context(data, [legacy_unit], "centered", specs, "inner")
    monkeypatch.setattr(harness, "_WORKER_CTX", legacy_ctx)
    old = harness._run_unit(("centered", legacy_unit))
    legacy = make_sample_seeds(data.seeds["sampling_base"], unit["fold_id"], 1, 16)
    assert legacy != expected
    assert [value for kind, value in calls if kind == "sample"] == [legacy, legacy]
    assert "real_nn_p01" not in old["audit"]
    assert "overlap_by_stage" not in old["per_embryo"][unit["eval_embryos"][0]]["A"]["secondary"]

    full_unit = cv_unit(1)
    full_data = _small_data(CV_I0, dict.fromkeys(CV_I0, 1.0))
    l0 = replace(harness.m1_baseline_specs()[1], M=16)
    result = harness.evaluate([l0, *specs[1:]], "cv_inner", "centered", full_data, units=[full_unit])
    assert list(result["spec_names"]) == ["R", "L0", "A", "B"]
    assert len(result["cv_inner"]["rows"]) == 4 * len(full_unit["eval_embryos"])
    assert result["units"][0]["audit"]["R_source_embryos"] == full_unit["train_embryos"]


def test_cv10_aggregation_adds_stage_metrics_and_preserves_inner_rows():
    record = {
        "rmse_by_stage": {10: 3.0, 20: 8.0, 30: 4.0}, "n_cells_by_stage": {10: 4, 20: 4, 30: 4},
        "p3_local_by_stage": {10: 0.1, 20: 0.2}, "p3_local_agg": {"macro": 0.15},
        "p3_full_agg": {"macro": 0.3}, "p4_f1_by_thr": {"1.0": {"agg": {"macro": 0.4}}},
        "secondary": {
            "overlap_lt_2um_macro": 0.5, "overlap_lt_p01_real_macro": 0.6, "envelope_oob_macro": 0.7,
            "coverage_90_macro": 0.8, "width_90_um_macro": 0.9,
            "overlap_by_stage": {10: 0.3, 20: 0.4}, "envelope_oob_by_stage": {10: 0.5, 20: 0.6},
        },
    }
    unit = {
        "fold_id": 101, "eval_embryos": ["E"],
        "per_embryo": {"E": {"G": record, "R": {**record, "rmse_by_stage": {10: 1.0, 20: 4.0, 30: 0.0}}}},
    }
    spec = harness.GeneratorSpec("G", object)
    rs = {"r_s_centered_um": {10: 2.0, 20: 4.0, 30: 4.0}}
    legacy = {
        "fold_id": 101, "embryo": "E", "generator": "G", "p1_delta_vs_R_macro": 1.0,
        "p1_delta_vs_R_by_stage": {10: 1.0, 20: 1.0, 30: 1.0},
        "p3_local_macro": 0.15, "p4_f1_1p0_macro": 0.4, "overlap_lt_2um_macro": 0.5,
        "overlap_lt_p01_real_macro": 0.6, "envelope_oob_macro": 0.7, "b1_counts": None,
        "p3_full_macro": 0.3, "coverage_90_macro": 0.8, "width_90_um_macro": 0.9,
    }
    assert harness._aggregate_inner([unit], [spec], rs, stages=(10, 20, 30)) == {"rows": [legacy]}
    row, = harness._aggregate_cv_inner([unit], [spec], rs, stages=(10, 20, 30))["rows"]
    assert {key: row[key] for key in legacy} == legacy
    for name, values in (("p3_local_by_stage", (0.1, 0.2)), ("overlap_by_stage", (0.3, 0.4)),
                         ("envelope_oob_by_stage", (0.5, 0.6))):
        assert (row[name][10], row[name][20]) == values
        assert np.isnan(row[name][30])
    del record["rmse_by_stage"][30]
    row, = harness._aggregate_cv_inner([unit], [spec], rs, stages=(10, 20, 30))["rows"]
    assert np.isnan(row["p1_delta_vs_R_by_stage"][30])
    assert row["p1_delta_vs_R_macro"] == 1.0


@pytest.mark.slow
def test_cv11_production_fold_fits_ignore_poisoned_holdout_and_forbidden_files(tmp_path, monkeypatch):
    from embryo4d.config import load_config
    from embryo4d.eval.cv_inner import CV_I0, cv_unit
    from embryo4d.manifest import sha256_file
    from scripts import run_m2_cv as driver

    cfg = load_config()
    unit = cv_unit(3)
    holdout = unit["eval_embryos"][0]
    expected = set(unit["train_embryos"])
    _, _, validation = harness.build_inner_split(0, cfg.embryos)
    real_envelopes = cfg.derived_dir / "m1" / "embryo_envelope"
    data_tables = {name: pd.read_csv(cfg.derived_dir / f"{name}.csv") for name in ("trajectories", "events")}
    forbidden = set()
    opened = set()
    fits = []

    def track(function):
        def wrapped(path, *args, **kwargs):
            if isinstance(path, (str, Path)):
                opened.add(Path(path))
            return function(path, *args, **kwargs)
        return wrapped

    original_fit_inputs = driver.fit_inputs
    original_fit = driver.M2Generator.fit

    def check_fit_inputs(training, anchors, events):
        assert {frame.embryo for frame in training.frames} == expected, "U14 must fit on J_3"
        assert set(anchors) == set(events["embryo"]) == expected
        return original_fit_inputs(training, anchors, events)

    def check_m2_fit(gen, tables, registration, *args, **kwargs):
        operator, = kwargs["fit_operators"]
        assert set(tables.events["embryo"]) == expected, f"{operator} events must come from J_3"
        assert set(tables.trajectories["embryo"]) == set(tables.cells["embryo"]) == expected
        assert set(registration["train_envelopes"]) == expected
        fits.append((operator, gen.division_base, gen.noise_prior, gen.reversion, gen.pi))
        return original_fit(gen, tables, registration, *args, **kwargs)

    monkeypatch.setattr(driver, "fit_inputs", check_fit_inputs)
    monkeypatch.setattr(driver.M2Generator, "fit", check_m2_fit)
    monkeypatch.setattr(builtins, "open", track(builtins.open))
    monkeypatch.setattr(Path, "read_text", track(Path.read_text))
    monkeypatch.setattr(pd, "read_csv", track(pd.read_csv))

    def run(phase, poison):
        folder = tmp_path / phase
        derived = folder / "derived"
        envelopes = derived / "m1" / "embryo_envelope"
        envelopes.mkdir(parents=True)
        stats = folder / "stat"
        for embryo in (*CV_I0, *validation, "Sample04"):
            (stats / embryo).mkdir(parents=True)
            stat = stats / embryo / f"{embryo}_Stat.csv"
            envelope = envelopes / f"{embryo}.json"
            if embryo not in CV_I0:
                forbidden.update((stat, envelope))
            if embryo not in CV_I0 and poison:
                stat.write_text("invalid Stat", encoding="utf-8")
                envelope.write_text("{invalid JSON", encoding="utf-8")
            else:
                stat.symlink_to(cfg.dataset_g_dir / embryo / stat.name)
                if embryo == holdout and poison:
                    payload = json.loads((real_envelopes / envelope.name).read_text())
                    t0 = payload["t0"]
                    t0["semi_axes_um"] = [10 * value for value in t0["semi_axes_um"]]
                    t0["mean_semi_axis_um"] *= 10
                    envelope.write_text(json.dumps(payload), encoding="utf-8")
                else:
                    envelope.symlink_to(real_envelopes / envelope.name)
        fate = derived / "sample04_fate_h.json"
        forbidden.add(fate)
        if poison:
            fate.write_text("{invalid fate", encoding="utf-8")
        else:
            fate.symlink_to(cfg.derived_dir / fate.name)
        (derived / "cells.csv").symlink_to(cfg.derived_dir / "cells.csv")
        for name, table in data_tables.items():
            if poison:
                columns = ("ap", "lr", "dv") if name == "trajectories" else tuple(
                    f"d{i}_birth_{axis}" for i in (1, 2) for axis in ("ap", "lr", "dv")
                )
                table = table.copy()
                table.loc[table["embryo"] == holdout, list(columns)] += 1000
            table.to_csv(derived / f"{name}.csv", index=False)
        config = folder / "paths.yaml"
        settings = yaml.safe_load(cfg.config_path.read_text())
        settings["paths"].update(derived_dir=str(derived), dataset_g_dir=str(stats))
        config.write_text(yaml.safe_dump(settings), encoding="utf-8")
        return driver.run_cv_fold_fits(
            3, str(config), folder / "fit", epochs_mig=1, epochs_div=1,
            arms=("C_t0", "N0", "N1", "T1", "D2"),
        )

    try:
        original = run("original", False)
        poisoned = run("poisoned", True)
    finally:
        assert forbidden.isdisjoint(opened), "CV opened an outer-validation or Sample04 file"

    assert len(fits) == 12  # Each checkout fits four migration components and two division components.
    assert len(set(fits)) == 6
    for item in (original, poisoned):
        assert set(item["fit_audit"]["R_source_embryos"]) == expected
        assert set(item["fit_audit"]["L0_source_embryos"]) == expected
        assert set(item["fit_audit"]["p4_train_embryos"]) == expected
        assert item["fit_audit"]["sisters_by_frame_count"] > 0
        assert item["weights"]["N1"]["mig"]["metadata"]["noise_prior"]["lambda_curve"]
    for key in ("table_hashes", "training_input_sha256", "repulsion_fit", "kappa", "fit_audit"):
        assert original[key] == poisoned[key], key
    for key in ("repulsion_fit_path", "kappa_path"):
        assert sha256_file(original[key]) == sha256_file(poisoned[key]), key
    for arm, operators in original["weights"].items():
        for op, checkpoint in operators.items():
            match = poisoned["weights"][arm][op]
            assert checkpoint["metadata"] == match["metadata"], (arm, op)
            assert checkpoint["sha256"] == match["sha256"], (arm, op)


@pytest.fixture(scope="module")
def cv_rules():
    path = Path(__file__).resolve().parents[1] / "configs/m2/cv_rules_v107.yaml"
    with path.open() as handle:
        return yaml.safe_load(handle)


def _rule_metrics(arm, **overrides):
    defaults = {
        "g1": 0.0, "overlap": 0.03, "oob": 0.0, "coverage": 0.5,
        "p3_10_40": 0.1, "p3_50_90": 0.1, "p3_100_200": 0.0, "p3_all": np.nan,
    }
    defaults.update(overrides)
    return [
        decision.ArmMetrics(arm, fold, embryo, **{
            metric: value[fold] if isinstance(value, dict) else value
            for metric, value in defaults.items()
        })
        for fold, embryos in decision.CV_HOLDOUT.items()
        for embryo in embryos
    ]


def _rule_fingerprints(arm, ratio=0.5, perp=0.4):
    return [decision.NetFingerprint(arm, fold, 0.3, perp, ratio) for fold in decision.CV_HOLDOUT]


def _rule_network(**arms):
    defaults = {"C_t0": (0.03, 0.5), "N0": (0.010, 0.5)}
    defaults.update(arms)
    results = {
        arm: {"metrics": _rule_metrics(arm, overlap=overlap),
              "fingerprints": _rule_fingerprints(arm, ratio)}
        for arm, (overlap, ratio) in defaults.items()
    }
    results["truth"] = {"fingerprints": _rule_fingerprints("truth", ratio=0.8)}
    return results


def test_ru01_relative_change_masks_paired_missing_and_handles_zero_control():
    assert decision.rel_change([0.07] * 13, [0.1] * 13) == pytest.approx(-0.30)
    assert np.isnan(decision.rel_change([0.07] * 13, [0.0] * 13))
    assert decision.rel_change([0.07, np.nan, 0.9], [0.1, 0.2, np.nan]) == pytest.approx(-0.30)


def test_ru02_fold_direction_excludes_zero_and_pairs_by_key():
    control = _rule_metrics("C_t0", overlap=0.1)
    arm = _rule_metrics("N1", overlap={1: 0.07, 2: 0.1, 3: 0.08})
    assert decision.folds_same_sign(arm, control[::-1], "overlap", -1) == 2
    with pytest.raises(ValueError, match="keys"):
        decision.folds_same_sign(arm[:-1], control, "overlap", -1)


@pytest.mark.parametrize(("metric", "boundary", "outside"), [
    ("g1", 0.005, np.inf), ("p3_100_200", 0.005, np.inf),
    ("oob", 0.01, np.inf), ("coverage", 0.47, -np.inf),
])
def test_ru03_guardrails_include_boundaries_and_exclude_next_float(cv_rules, metric, boundary, outside):
    control = _rule_metrics("C_t0")
    arm = _rule_metrics("N0", **{metric: boundary})
    assert decision.guardrails(arm, control, cv_rules)["pass"]
    arm = _rule_metrics("N0", **{metric: np.nextafter(boundary, outside)})
    verdict = decision.guardrails(arm, control, cv_rules)
    assert not verdict["pass"]
    assert {key for key, passed in verdict["checks"].items() if not passed} == {metric}


def test_ru03_guardrails_required_fields_and_unique_keys(cv_rules):
    control = _rule_metrics("C_t0")
    improved = _rule_metrics("N0", coverage=0.6)
    assert decision.guardrails(improved, control, cv_rules)["pass"]
    for coverage in (0.469, np.nan):
        arm = _rule_metrics("N0", coverage=coverage)
        assert not decision.guardrails(arm, control, cv_rules)["pass"]
    for rows, ctrls in ((improved + improved[:1], control), (improved, control + control[:1])):
        with pytest.raises(ValueError, match="duplicate"):
            decision.guardrails(rows, ctrls, cv_rules)


@pytest.mark.parametrize("bad_side", ["arm", "control"])
@pytest.mark.parametrize(("field", "bad_value"), [("ratio", np.nan), ("eta_perp", np.inf)])
def test_ru03_guardrails_reject_nonfinite_fingerprints(cv_rules, bad_side, field, bad_value):
    arm, control = _rule_metrics("N1"), _rule_metrics("C_t0")
    fp = {"arm": _rule_fingerprints("N1"), "control": _rule_fingerprints("C_t0")}
    assert decision.guardrails(arm, control, cv_rules, fp_arm=fp["arm"], fp_ctrl=fp["control"])["pass"]
    fp[bad_side][1] = replace(fp[bad_side][1], **{field: bad_value})
    verdict = decision.guardrails(arm, control, cv_rules, fp_arm=fp["arm"], fp_ctrl=fp["control"])
    assert not verdict["pass"]
    assert {name for name, passed in verdict["checks"].items() if not passed} == {field}


@pytest.mark.parametrize(("name", "overlap", "ratio", "perp", "expected"), [
    ("N0", 0.068, 0.3, 0.4, "strong"),
    ("N1", 0.068, 0.56, 0.4, "strong"),
    ("N1", 0.070, 0.56, 0.4, "strong"),
    ("N1", 0.080, 0.56, 0.4, "weak"),
    ("N1", 0.068, 0.54, 0.4, "none"),
    ("N1", 0.068, 0.56, 0.46, "none"),
    ("N1", {1: 0.1105, 2: 0.1105, 3: 0.0}, 0.56, 0.4, "none"),
])
def test_ru04_network_qualification(cv_rules, name, overlap, ratio, perp, expected):
    arm = _rule_metrics(name, overlap=overlap)
    ctrl = _rule_metrics("C_t0", overlap=0.1)
    assert decision.network_qualification(
        arm, ctrl, _rule_fingerprints(name, ratio, perp), _rule_fingerprints("C_t0"),
        _rule_fingerprints("truth", 0.8), cv_rules, is_pi_only=name == "N0",
    ) == expected


@pytest.mark.parametrize(("arms", "states", "winner", "branch", "requested"), [
    ({"N0": (0.028, 0.5), "N1": (0.019, 0.6)}, {}, "N1", "replace", []),
    ({"N1": (0.019, 0.6)}, {}, "N1", "replace", []),
    ({"N1": (0.0205, 0.6)}, {}, None, "coexist", ["N1+Pi"]),
    ({"N1": (0.0205, 0.6), "N1+Pi": (0.010, 0.6)}, {"N1+Pi": "done"}, "N1+Pi", "coexist", []),
    ({"N1": (0.0205, 0.6), "N1+Pi": (0.012, 0.6)}, {"N1+Pi": "done"}, "N0", "coexist", []),
    ({"N1": (0.0205, 0.6), "N1+Pi": (0.010, 0.53)}, {"N1+Pi": "done"}, "N0", "coexist", []),
    ({"N1": (0.0205, 0.6)}, {"N1+Pi": "failed"}, "N0", "coexist", []),
    ({}, {}, "N0", "retain", []),
    ({"N0": (0.028, 0.5)}, {}, None, "vacant", []),
    ({"N0": (0.028, 0.5), "N1": (0.023, 0.6)}, {}, None, "vacant", []),
])
def test_ru05_network_ordered_branches(cv_rules, arms, states, winner, branch, requested):
    results = _rule_network(**arms)
    verdict = decision.choose_network(results, states, cv_rules)
    assert (verdict["c58"], verdict["branch"], verdict["need_arms"]) == (winner, branch, requested)
    assert verdict["trace"]
    if states.get("N1+Pi") == "failed":
        assert decision.choose_network(results, states, cv_rules)["need_arms"] == []


@pytest.mark.parametrize(("arms", "n_star", "branch"), [
    ({"N1": (0.019, 0.6), "N2": (0.0185, 0.6), "N3": (0.018, 0.6)}, "N1", "replace"),
    ({"N1": (0.023, 0.5), "N2": (0.019, 0.6), "N3": (0.018, 0.6)}, "N2", "replace"),
    ({"N1": (0.0215, 0.6), "N2": (0.0205, 0.6), "N3": (0.025, 0.5)}, "N1", "coexist"),
    ({"N1": (0.0, 0.6), "N2": (0.0, 0.6), "N3": (0.025, 0.5)}, "N1", "replace"),
    ({"N1": (0.0001, 0.6), "N2": (0.0, 0.6), "N3": (0.025, 0.5)}, "N2", "replace"),
])
def test_ru05_network_ties_prefer_simpler_arm_even_if_weak(cv_rules, arms, n_star, branch):
    verdict = decision.choose_network(_rule_network(**arms), {"N3": "done"}, cv_rules)
    assert (verdict["n_star"], verdict["branch"]) == (n_star, branch)


def test_ru06_n3_requested_once_before_coexistence(cv_rules):
    results = _rule_network(N1=(0.022, 0.6), N2=(0.023, 0.6))
    assert decision.choose_network(results, {}, cv_rules)["need_arms"] == ["N3"]
    assert decision.choose_network(_rule_network(N1=(0.023, 0.6)), {}, cv_rules)["need_arms"] == ["N1+Pi"]
    for state in ("failed", "disabled"):
        verdict = decision.choose_network(results, {"N3": state}, cv_rules)
        assert (verdict["n_star"], verdict["need_arms"]) == ("N1", ["N1+Pi"])
    states = {}
    needs = []
    for _ in range(3):
        verdict = decision.choose_network(results, states, cv_rules)
        needs.append(verdict["need_arms"])
        states.update(dict.fromkeys(verdict["need_arms"], "failed"))
        if not verdict["need_arms"]:
            break
    assert needs == [["N3"], ["N1+Pi"], []]
    assert verdict["c58"] == "N0"


def _rule_screen(arm, early=(1.0, 1.0, 0.10), screen=(1.0, 1.0, 0.10), late=(1.0, 1.0, 0.10)):
    return {
        window: [
            decision.DivisionScreenMetrics(arm, row.fold, row.embryo, *values)
            for row in _rule_metrics(arm)
        ]
        for window, values in (((0, 10), early), ((10, 40), screen), ((100, 200), late))
    }


@pytest.mark.parametrize(("screen", "late", "early", "expected"), [
    ((0.85, 1.03, 0.10), (1.0, 1.0, 0.10), (1.0, 1.0, 0.10), None),
    ((0.94, 0.95, 0.10), (1.0, 1.0, 0.10), (1.0, 1.0, 0.10), "D1"),
    ((0.87, 1.02, 0.10), (1.0, 1.0, 0.10), (1.0, 1.0, 0.10), "D1"),
    ((0.94, 0.95, 0.10), (1.0, 1.025, 0.10), (1.0, 1.0, 0.10), None),
    ((0.94, 0.95, 0.10), (1.0, 1.0, 0.10), (1.0, 1.06, 0.10), None),
    ((0.94, 0.95, 0.10), (1.0, 1.0, 0.10), (1.0, 1.0, 0.12), None),
])
def test_ru07_division_screen_checks_both_errors_in_each_window(cv_rules, screen, late, early, expected):
    rows = {"C_t0": _rule_screen("C_t0"), "D1": _rule_screen("D1", early, screen, late)}
    assert decision.division_screen_winner(rows, cv_rules)["winner"] == expected


def test_ru07_division_screen_uses_absolute_improvement_score_tie(cv_rules):
    rows = {
        "C_t0": _rule_screen("C_t0"), "D1": _rule_screen("D1", screen=(0.945, 0.945, 0.1)),
        "D2": _rule_screen("D2", screen=(0.93, 0.93, 0.1)),
    }
    assert decision.division_screen_winner(rows, cv_rules)["winner"] == "D1"
    rows["D2"] = _rule_screen("D2", screen=(0.92, 0.92, 0.1))
    assert decision.division_screen_winner(rows, cv_rules)["winner"] == "D2"


def _rule_iv(beta, weak=False):
    return {"beta": beta, "strength": 0.2 if weak else 0.5, "n": 300, "weak": weak}


@pytest.mark.parametrize(("truth", "model", "weak", "p3_l0", "expected"), [
    ((-0.10, -0.10, -0.10), (+0.08, -0.09, -0.09), (), 0.09, False),
    ((+0.10, +0.10, +0.10), (+0.18, +0.18, +0.18), (), 0.09, False),
    ((-0.10, -0.10, -0.10), (+0.08, +0.08, -0.09), (2,), 0.09, False),
    ((-0.10, -0.10, -0.10), (+0.08, +0.08, -0.09), (), 0.10, False),
    ((-0.10, -0.10, -0.10), (+0.08, +0.08, -0.09), (), 0.09, True),
])
def test_ru08_reversion_trigger_needs_signed_gap_two_strong_folds_and_worse_p3(
    cv_rules, truth, model, weak, p3_l0, expected,
):
    table = {(0, 20): {
        fold: {"beta_true": _rule_iv(t, fold in weak), "beta_model": _rule_iv(m, fold in weak)}
        for fold, (t, m) in enumerate(zip(truth, model), 1)
    }}
    verdict = decision.reversion_trigger(
        table, _rule_metrics("C_t0"), _rule_metrics("L0", p3_10_40=p3_l0), cv_rules,
    )
    assert verdict["trigger"] is expected
    assert verdict["window"] == ((0, 20) if expected else None)


def test_ru09_entry_checks_direct_parent_and_reversion_beta(cv_rules):
    child = _rule_metrics("N0+D1", p3_10_40=0.09)
    parent = _rule_metrics("N0", p3_10_40=0.091)
    control = _rule_metrics("C_t0", p3_10_40=0.10)
    assert decision.division_closed_loop_pass(child, control, cv_rules)
    assert not decision.entry_validation_pass(child, parent, "division", cv_rules)["pass"]
    child = _rule_metrics("N0+T1", p3_10_40=0.08)
    beta = {
        "window": (0, 20), "beta_true": dict.fromkeys(range(1, 4), -0.1),
        "beta_parent": dict.fromkeys(range(1, 4), 0.0),
        "beta_child": dict.fromkeys(range(1, 4), -0.04),
    }
    verdict = decision.entry_validation_pass(child, parent, "reversion", cv_rules, beta=beta)
    assert not verdict["pass"]
    beta["beta_child"] = dict.fromkeys(range(1, 4), -0.06)
    assert decision.entry_validation_pass(child, parent, "reversion", cv_rules, beta=beta)["pass"]
    with pytest.raises(ValueError, match="beta"):
        decision.entry_validation_pass(child, parent, "reversion", cv_rules)


def test_ru09_reversion_winner_uses_absolute_p3_tie_and_guardrails(cv_rules):
    results = {
        "C_t0": {"metrics": _rule_metrics("C_t0")},
        "T1": {"metrics": _rule_metrics("T1", p3_10_40=0.080)},
        "T2": {"metrics": _rule_metrics("T2", p3_10_40=0.082)},
    }
    slopes = {
        "window": (0, 20), "beta_true": dict.fromkeys(range(1, 4), -0.1),
        "beta_parent": dict.fromkeys(range(1, 4), 0.0),
        "beta_child": {arm: dict.fromkeys(range(1, 4), -0.06) for arm in ("T1", "T2")},
    }
    assert decision.reversion_winner(results, slopes, cv_rules)["winner"] == "T2"
    results["T2"]["metrics"] = _rule_metrics("T2", p3_10_40=0.082, coverage=0.4)
    assert decision.reversion_winner(results, slopes, cv_rules)["winner"] == "T1"


@pytest.mark.parametrize(("child_beta", "distance", "expected"), [
    ((-0.4, -0.4, -0.4), 0.30, False),
    ((-0.14, -0.14, -0.14), 0.04, True),
    ((-0.22, 0.02, -0.10), 0.08, False),
])
def test_ru09_reversion_gap_uses_per_fold_magnitude(cv_rules, child_beta, distance, expected):
    child = _rule_metrics("T1", p3_10_40=0.08)
    parent = _rule_metrics("C_t0")
    folds = (1, 2, 3)
    beta_gap = {"window": (0, 20), "beta_true": dict.fromkeys(folds, -0.1),
                "beta_parent": dict.fromkeys(folds, 0.0), "beta_child": dict(zip(folds, child_beta, strict=True))}
    verdict = decision.entry_validation_pass(child, parent, "reversion", cv_rules, beta=beta_gap)
    assert verdict["pass"] is expected
    assert verdict["details"]["beta_gap_child"] == pytest.approx(distance)
    results = {"C_t0": {"metrics": parent}, "T1": {"metrics": child}}
    slopes = {**beta_gap, "beta_child": {"T1": beta_gap["beta_child"]}}
    assert decision.reversion_winner(results, slopes, cv_rules)["winner"] == ("T1" if expected else None)


def _diagnostic_state(pos, frame=0, t_min=0.0, embryo="E"):
    from embryo4d.models.features import CellAttrs, FrameState

    values = np.asarray(pos, dtype=np.float64)
    n = len(values)
    attrs = CellAttrs(tuple(f"cell{i}" for i in range(n)), np.ones(n, dtype=int), np.zeros(n), np.zeros(n, dtype=bool))
    return FrameState(embryo, frame, t_min, attrs, values)


def _isotropic_diagnostic_fixture():
    rng = np.random.default_rng(20261202)
    states = [_diagnostic_state(rng.normal(size=(50, 3)), frame) for frame in range(400)]
    displacements = list(rng.normal(size=(400, 50, 3)))
    return states, displacements, [np.arange(50)] * 400


def test_DG01_eta_separates_radial_transverse_and_isotropic_noise():
    from embryo4d.eval.cv_diagnostics import eta_fingerprint

    state = _diagnostic_state([[-0.5, 0.0, 0.0], [0.5, 0.0, 0.0]])
    radial = np.array([[1.0, 0, 0], [-1.0, 0, 0]])
    tangent = np.array([[0.0, 1.0, 0], [0.0, -1.0, 0]])
    moving = [np.array([0, 1])] * 2
    rs = eta_fingerprint([state, state], [radial, -radial], moving)
    ts = eta_fingerprint([state, state], [tangent, -tangent], moving)
    assert rs["eta_par"] > 0.0 and rs["eta_perp"] == 0.0
    assert ts["eta_perp"] > 0.0 and ts["eta_par"] == 0.0

    states, dd, moving = _isotropic_diagnostic_fixture()
    iso = eta_fingerprint(states, dd, moving)
    assert iso["n_states"] == 400
    assert iso["n_pairs"] > 1000
    assert iso["eta_par"] == pytest.approx(1.0, abs=0.05)
    assert iso["eta_perp"] == pytest.approx(1.0, abs=0.05)


def test_DG02_eta_uses_per_axis_variance_and_whitens_only_displacement():
    from embryo4d.eval.cv_diagnostics import eta_fingerprint

    state = _diagnostic_state([[-0.5, 0.0, 0.0], [0.5, 0.0, 0.0]])
    dd = [np.array([[1., 2., 3.], [-1., -2., -3.]]), np.array([[-2., 1., 0.], [2., -1., 0.]])]
    result = eta_fingerprint([state, state], dd, [np.array([0, 1])] * 2)
    # Var(-2, 4) = 9 and mean(v_f) = (14/3 + 5/3) / 2.
    assert result["eta_par"] == pytest.approx(27.0 / 19.0)
    assert result["eta_perp"] == pytest.approx(42.0 / 19.0)

    states, dd, moving = _isotropic_diagnostic_fixture()
    shifted = eta_fingerprint(states, [part + [10., -10., 0.] for part in dd], moving)
    assert shifted["eta_par"] == pytest.approx(1.0, abs=0.05)
    assert shifted["eta_perp"] == pytest.approx(1.0, abs=0.05)
    white = eta_fingerprint(states, dd, moving, whiten=True)
    distorted = eta_fingerprint(states, [part * [1., 1., 3.] for part in dd], moving, whiten=True)
    assert distorted["n_pairs"] == white["n_pairs"]
    assert distorted["ratio"] == pytest.approx(white["ratio"], abs=0.02)


def test_DG03_multistep_matches_truth_by_embryo_and_original_frame_number():
    from dataclasses import replace

    from embryo4d.eval.cv_diagnostics import multistep
    from embryo4d.models.features import DT_MIN

    start = _diagnostic_state([[-1, 0, 0], [1, 0, 0]], frame=80, t_min=60 * DT_MIN)
    actual_h3 = replace(start, frame=83, t_min=63 * DT_MIN, pos=2 * start.pos)
    perm = [1, 0]
    shuffled_h3 = replace(
        actual_h3, pos=actual_h3.pos[perm],
        attrs=replace(
            start.attrs, keys=tuple(start.attrs.keys[i] for i in perm),
            generation=start.attrs.generation[perm], birth_t_min=start.attrs.birth_t_min[perm],
            is_t0=start.attrs.is_t0[perm],
        ),
    )
    unrelated = replace(start, embryo="other", frame=81)
    later = replace(start, frame=85, t_min=65 * DT_MIN, pos=4 * start.pos)
    seen = []

    class FixedRollout:
        def rollout_from(self, state, inputs, n_steps, seed, sampling_mode=None):
            seen.append((n_steps, seed, sampling_mode))
            return [
                replace(state, frame=60 + h, t_min=(60 + h) * DT_MIN, pos=(1 + h) * start.pos)
                for h in range(n_steps + 1)
            ]

    horizons = (0, 1, 3, 5)
    thresholds = {"p01": 1.0, "p10": 3.0}
    actual = multistep(FixedRollout(), [start, unrelated, actual_h3, later], start, horizons, (17, 18), thresholds)
    shuffled = multistep(FixedRollout(), [start, unrelated, shuffled_h3, later], start, horizons, (17, 18), thresholds)
    assert seen == [(5, 17, "full"), (5, 18, "full"), (5, 17, "all_mean")] * 2
    assert actual[1]["truth_missing"] and actual[1]["truth"] is None
    assert actual[0]["truth"] == actual[0]["samples"][0] == actual[0]["deterministic"]
    assert actual[3]["truth"]["all"]["nn_mean"] == pytest.approx(4.0)
    assert actual[5]["truth"]["all"]["nn_mean"] == pytest.approx(8.0)
    assert actual == shuffled
    for h in horizons:
        assert actual[h]["t_min"] == pytest.approx(start.t_min + h * DT_MIN)


def test_DG04_curvature_free_iv_recovers_synthetic_local_reversion(cv_rules):
    from embryo4d.eval.cv_diagnostics import curvature_free_beta
    from embryo4d.models.reversion import iv_beta

    rng = np.random.default_rng(20261202)
    n_frames, n_cells = 1200, 8
    keys = [f"cell-{i}" for i in range(n_cells)]
    innovation = rng.normal(scale=0.3, size=(n_frames, n_cells, 3))
    latent = np.zeros_like(innovation)
    for k in range(1, n_frames):
        latent[k] = 0.9 * latent[k - 1] + innovation[k]
    shared_walk = np.cumsum(rng.normal(scale=0.3, size=(n_frames, 1, 3)), axis=0)
    residual = shared_walk + latent + rng.normal(scale=0.2, size=latent.shape)
    rows = [
        {
            "embryo": "syn", "frame": k, "key": key, "d_prev": residual[k - 1, i],
            "d_curr": residual[k, i], "d_next": residual[k + 1, i],
        }
        for k in range(1, n_frames - 1) for i, key in enumerate(keys)
    ]
    neighbors = {
        ("syn", k): {key: tuple(other for other in keys if other != key)[:6] for key in keys}
        for k in range(1, n_frames - 1)
    }
    limits = {name: cv_rules["reversion"][name] for name in ("min_strength", "min_samples")}
    assert iv_beta(rows, **limits)["beta"] > -0.03
    actual = curvature_free_beta(rows, neighbors, **limits)
    assert actual["beta"] == pytest.approx(-0.1, abs=0.02)
    assert actual["n"] == (n_frames - 2) * n_cells and not actual["weak"]


def test_DG05_division_screen_detects_order_and_joint_midpoint_errors():
    from embryo4d.eval.cv_diagnostics import TruthDivision, division_screen
    from embryo4d.models.features import DivisionRecord

    state = _diagnostic_state([[-3, 0, 0], [3, 0, 0], [0, 0, 0]], frame=12, t_min=11.12)
    truth = np.array([[-1, 0, 0], [1, 0, 0]], dtype=np.float64)
    case = TruthDivision(
        state=state, divisions=(DivisionRecord(11.5, "cell2", ("d1", "d2")),),
        daughter_idx=0, observed=truth, other=state.pos[:2],
        cutoffs={"p01": 0.5, "p10": 1.0, "sister_p05": 0.8},
    )

    class FixedDivision:
        def __init__(self, positions):
            self.positions = positions
            self.calls = []

        def sample_divisions_from_state(self, state, divisions, seed, *, mean=False, disappear=()):
            self.calls.append((len(divisions), seed, mean))
            return self.positions[:1], self.positions[1:]

    exact, reversed_, shifted = (FixedDivision(pos) for pos in (truth, truth[::-1], truth + [0, 1, 0]))
    result = division_screen(
        {"exact": exact, "swapped": reversed_, "offset": shifted}, [case], ((10.0, 40.0),), seed=123,
    )
    exact_row = result["exact"][0]
    assert exact_row["midpoint_error"] == exact_row["separation_error"] == exact_row["energy_score"] == 0.0
    assert exact_row["spacing_lower_tail"] == 0.0
    assert result["swapped"][0]["separation_error"] == pytest.approx(4.0)
    assert result["swapped"][0]["direction_error_deg"] == pytest.approx(180.0)
    assert result["offset"][0]["midpoint_error"] == pytest.approx(1.0)
    assert result["offset"][0]["mean_midpoint_error"] == pytest.approx(1.0)
    assert len(exact.calls) == 17 and exact.calls == reversed_.calls == shifted.calls


def test_DG03_fold_diagnostics_score_holdout_and_calibrate_on_training_only(cv_rules):
    from embryo4d.eval.cv_diagnostics import fold_diagnostics
    from embryo4d.models.features import DT_MIN, apply_lineage_step

    data = _small_data(["J", "H", "unused"], {"J": 2.0, "H": 1.0, "unused": 0.01})
    data.traj_df["t_min"] = (data.traj_df["frame"] - 1) * DT_MIN
    data.cells_df.loc[data.cells_df["birth_frame"] == 2, "birth_t_min"] = DT_MIN / 2
    data.events_df.loc[:, "t_div_min"] = DT_MIN / 2
    positions = data.traj_df.set_index(["embryo", "frame", "cell"])
    for i, event in data.events_df.iterrows():
        for prefix, frame, cell in (
            ("mother_end", 1, "ABa"), ("d1_birth", 2, "ABal"), ("d2_birth", 2, "ABar"),
        ):
            columns = [f"{prefix}_{axis}" for axis in ("ap", "lr", "dv")]
            data.events_df.loc[i, columns] = positions.loc[
                (event["embryo"], frame, cell), ["ap", "lr", "dv"],
            ].to_numpy(dtype=np.float64)

    class ZeroAnchor:
        def raw(self, state):
            assert state.embryo == "H"
            return np.zeros_like(state.pos), np.ones(len(state.pos), dtype=bool)

    class ContractGenerator:
        anchor = ZeroAnchor()
        sampling_mode = "full"

        def _make_rngs(self, seed):
            return np.random.default_rng(seed)

        def _step(self, state, divisions, disappear, rng, test_inputs, trace):
            assert state.embryo == test_inputs.embryo == "H"
            attrs, kept = apply_lineage_step(state.attrs, divisions, disappear)
            dd = -0.1 * state.pos[kept]
            pos = np.concatenate((state.pos[kept] + dd, np.zeros((len(divisions) * 2, 3))))
            pos -= pos.mean(axis=0)
            trace.update(kept_idx=kept, kept_new_idx=np.arange(len(kept)), delta_a=np.zeros_like(dd),
                         dd_flow=dd, dd_det=np.zeros_like(dd), z=np.zeros_like(dd),
                         pos_pre_pi=pos, pos_post_pi=pos, edge_miss=np.nan)
            return replace(state, frame=state.frame + 1, t_min=state.t_min + DT_MIN, attrs=attrs, pos=pos)

        def rollout_from(self, state, inputs, n_steps, seed, sampling_mode):
            assert state.embryo == inputs.embryo == "H"
            return [replace(state, frame=h, t_min=state.t_min + h * DT_MIN) for h in range(n_steps + 1)]

        def sample_divisions_from_state(self, state, divisions, seed, *, mean=False, disappear=()):
            assert state.embryo == "H" and len(divisions) == 1
            return np.array([[0., 0., 0.]]), np.array([[1., 0., 0.]])

    expected_seeds = np.random.default_rng(312 + 100).integers(0, 2**31, size=4).tolist()
    unit = {"train_embryos": ["J"], "eval_embryos": ["H"], "cv_fold": 3}
    rules = {**cv_rules,
             "division": {**cv_rules["division"], "early_window": [0, 2], "screen_window": [2, 40]},
             "reversion": {**cv_rules["reversion"], "min_samples": 1, "min_strength": 0.01}}
    result = fold_diagnostics(
        data, unit, {"C_t0": ContractGenerator()}, diagnostics_seed=312,
        kinds=("multistep", "division", "iv", "curvature"), rules=rules, division_limit=1,
    )
    audit = result["audit"]
    assert audit["training_embryos"] == ["J"] and audit["eval_embryos"] == ["H"]
    assert audit["multistep_seeds"] == expected_seeds
    assert audit["available_division_count"] == audit["n_division_events"] == 1
    # The closest pair in every J reference frame is 2 * sqrt(3) apart.
    for thresholds in audit["nearest_neighbor_cutoffs"].values():
        assert thresholds["p01"] == pytest.approx(2 * np.sqrt(3))
    assert result["division"]["C_t0"][0]["n_divisions"] == 1
    assert result["division"]["C_t0"][0]["window"] == "0-2"
    assert result["division"]["C_t0"][0]["fold"] == 3
    assert result["multistep"]["C_t0"]["H"][1]["truth_missing"]
    assert result["iv"]["0-20"]["all"]["beta_by_arm"]["C_t0"]["beta"] == pytest.approx(-0.1)
    assert not result["iv"]["0-20"]["all"]["beta_by_arm"]["C_t0"]["weak"]


def test_r4_driver_beta_table_uses_registered_trigger_windows(cv_rules, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from scripts import run_m2_cv as driver

    rules = {**cv_rules, "reversion": {**cv_rules["reversion"], "trigger_windows": [[20, 40]]}}
    truth, model = _rule_iv(-0.10), _rule_iv(-0.02)
    scores = {"all": {"beta_true": truth, "beta_by_arm": {"C_t0": model}}}
    diagnostics = {3: {"iv": {"0-20": scores, "20-40": scores}}}
    assert driver._beta_table(diagnostics, rules) == {(20, 40): {3: {"beta_true": truth, "beta_model": model}}}


def test_CV12_driver_reuses_cache_and_invalidates_changed_fit_inputs(tmp_path, monkeypatch):
    import torch

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from scripts import run_m2_cv as driver

    calls = []

    def train(fold, arm, kind, request, cache_dir, cancel_file, *, data):
        calls.append((arm, request))
        metadata = {field: request[field] for field in ("seed", "train_embryos", "epochs")}
        return driver._save_weight(
            cache_dir, kind, request, metadata, {"weight": torch.ones(3)},
            [0.1] * request["epochs"], {},
        )

    monkeypatch.setattr(driver, "_fit_component", train)
    # Equal seeds isolate the explicit fold portion of the key from the seed stream.
    monkeypatch.setattr(driver, "cv_seed", lambda s, stream: 123)
    unit = driver.cv_unit(1)
    fold = driver.FoldInputs(None, unit, tmp_path, tmp_path / "cache", "head", 1, 1, "train-sha",
                             {}, {"path": "repulsion.json", "sha256": "repulsion-sha"}, None, {})
    first = driver._train_component(fold, "C_t0", driver.ARMS["C_t0"], "mig")
    repeat = driver._train_component(fold, "C_t0", driver.ARMS["C_t0"], "mig")
    division_arm = driver._train_component(fold, "D2", driver.ARMS["D2"], "mig")
    assert not first["reused"] and repeat["reused"] and division_arm["reused"]
    assert first["key"] == repeat["key"] == division_arm["key"]
    assert first["sha256"] == repeat["sha256"] == division_arm["sha256"]
    assert len(calls) == 1

    changes = (
        replace(fold, unit={**unit, "cv_fold": 2}),
        replace(fold, epochs_mig=2),
        replace(fold, unit={**unit, "train_embryos": unit["train_embryos"][:-1]}),
        replace(fold, input_sha256="changed-train-sha"),
    )
    keys = {first["key"]}
    for changed in changes:
        result = driver._train_component(changed, "C_t0", driver.ARMS["C_t0"], "mig")
        assert not result["reused"]
        assert result["key"] not in keys
        keys.add(result["key"])
    assert len(calls) == 5


@pytest.mark.parametrize("component", ["seed", "recipe", "commit", "repulsion_fit_sha256", "kappa_sha256"])
def test_CV12_driver_isolates_each_recipe_and_provenance_key(tmp_path, monkeypatch, component):
    import torch

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from scripts import run_m2_cv as driver

    unit = driver.cv_unit(1)
    fold = driver.FoldInputs(None, unit, tmp_path, tmp_path / "cache", "head", 1, 1, "table-sha", {},
                             {"path": "repulsion.json", "sha256": "repulsion-sha"},
                             {"path": "kappa.json", "sha256": "kappa-sha"}, {})
    recipe = driver.ARMS["T1"]
    first_request = driver._weight_request(fold, "mig", recipe)
    changed_fold, changed_recipe = fold, recipe
    if component == "seed":
        monkeypatch.setattr(driver, "cv_seed", lambda *_: 123)
    elif component == "recipe":
        changed_recipe = recipe | driver.DYNAMIC
    elif component == "commit":
        changed_fold = replace(fold, commit="another-head")
    elif component == "repulsion_fit_sha256":
        changed_fold = replace(fold, repulsion={**fold.repulsion, "sha256": "changed-repulsion"})
    elif component == "kappa_sha256":
        changed_fold = replace(fold, kappa={**fold.kappa, "sha256": "changed-kappa"})
    changed_request = driver._weight_request(changed_fold, "mig", changed_recipe)
    assert {key for key in first_request.keys() | changed_request.keys()
            if first_request.get(key) != changed_request.get(key)} == {component}
    assert driver._weight_key(first_request, {}) != driver._weight_key(changed_request, {})

    calls = []

    def train(_fold, _arm, kind, request, cache_dir, _cancel_file, *, data):
        calls.append(request)
        metadata = {field: request[field] for field in ("seed", "train_embryos", "epochs")}
        return driver._save_weight(cache_dir, kind, request, metadata, {"weight": torch.ones(3)}, [0.1], {})

    monkeypatch.setattr(driver, "_fit_component", train)
    # Publish the first artifact before resolving the changed component, including the seed case.
    driver._save_weight(fold.weights_dir / "cv/s1", "mig", first_request,
                        {field: first_request[field] for field in ("seed", "train_embryos", "epochs")},
                        {"weight": torch.ones(3)}, [0.1], {})
    new = driver._train_component(changed_fold, "T1", changed_recipe, "mig")
    assert not new["reused"] and calls == [changed_request]
    same = driver._train_component(changed_fold, "T1", changed_recipe, "mig")
    assert same["reused"] and same["key"] == new["key"] and calls == [changed_request]


def test_RU09_driver_reparents_reversion_after_division_entry_fails(cv_rules, monkeypatch):
    from types import SimpleNamespace

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from scripts import run_m2_cv as driver

    folds = {s: SimpleNamespace(unit=driver.cv_unit(s)) for s in decision.CV_HOLDOUT}
    run = driver._CVRun(SimpleNamespace(), SimpleNamespace(start=0), folds, cv_rules)
    for arm, p3 in (("C_t0", .10), ("L0", .08), ("N0", .07), ("D1", .075),
                    ("T1", .075), ("T2", .099), ("c59", .08), ("c60", .052)):
        metrics = _rule_metrics(arm, overlap=.01 if arm == "N0" else .03, p3_10_40=p3)
        run.metrics[arm] = {(row.fold, row.embryo): row for row in metrics}
        run.fingerprints[arm] = {row.fold: row for row in _rule_fingerprints(arm)}
    for arm in ("truth", "N1", "N2"):
        run.metrics[arm] = {(row.fold, row.embryo): row for row in _rule_metrics(arm)}
        run.fingerprints[arm] = {row.fold: row for row in _rule_fingerprints(arm)}

    slopes = {"C_t0": .04, "T1": -.06, "T2": .02, "N0": -.02, "c59": -.05, "c60": -.09}

    def diagnostics(_stage, arms, kinds):
        results = {s: {} for s in folds}
        if "iv" in kinds:
            model = {arm: _rule_iv(slopes[arm]) for arm in arms}
            for result in results.values():
                result["iv"] = {
                    window: {"all": {"beta_true": _rule_iv(-.12), "beta_by_arm": model}}
                    for window in ("0-20", "20-40")
                }
        if "division" in kinds:
            for s, result in results.items():
                result["division"] = {
                    arm: [
                        {"embryo": embryo, "window": window, "midpoint_error": error,
                         "separation_error": error, "spacing_lower_tail": .1}
                        for embryo in folds[s].unit["eval_embryos"]
                        for window, error in (("0-10", 1.), ("10-40", .9 if arm == "D1" else 1.), ("100-200", 1.))
                    ]
                    for arm in arms
                }
        return results

    assessed_against = []

    def assess(child, parent, axis, rules, beta=None, **kwargs):
        assessed_against.append((axis, parent[0].arm, beta))
        return decision.entry_validation_pass(child, parent, axis, rules, beta, **kwargs)

    monkeypatch.setattr(run, "train", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(run, "score", lambda *_args: None)
    monkeypatch.setattr(run, "diagnose", diagnostics)
    monkeypatch.setattr(driver, "entry_validation_pass", assess)
    chain = run.run()
    assert [(entry["configuration"], entry["parent"]) for entry in chain] == [
        ("c57", None), ("c58", "c57"), ("c60", "c58"),
    ]
    assert assessed_against == [
        ("division", "N0", None),
        ("reversion", "N0", {
            "window": (0, 20), "beta_true": dict.fromkeys(folds, -.12),
            "beta_parent": dict.fromkeys(folds, -.02), "beta_child": dict.fromkeys(folds, -.09),
        }),
    ]
    assert chain[-1]["recipe"] == driver.ARMS["N0"] | driver.ARM_CHANGES["T1"]
