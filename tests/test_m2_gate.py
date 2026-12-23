"""Checks for the registered c60 internal-validation gate."""

from collections import Counter
from copy import deepcopy
from dataclasses import replace
from datetime import datetime, timezone
from functools import partial
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from embryo4d.baselines.base import TrainTables
from embryo4d.eval import harness_m2 as harness
from embryo4d.eval.harness_m2 import build_inner_split, m1_baseline_specs

EMBRYOS = [f"Sample{n:02}" for n in range(4, 21)]


@pytest.fixture
def gate():
    from scripts import run_m2_gate

    return run_m2_gate


def test_gt01_registered_splits(gate):
    units = [gate._gate_unit(EMBRYOS, k) for k in range(17)]
    assert [u["fold_id"] for u in units if "Sample04" in u["eval_embryos"]] == [3, 9, 10]
    assert [u["fold_id"] for u in units if "Sample04" in u["train_embryos"]] == [
        1, 2, 4, 5, 6, 7, 8, 11, 12, 13, 14, 15, 16
    ]
    counts = [3, 3, 2, 1, 2, 2, 4, 2, 2, 2, 3, 1, 5, 6, 5, 3, 5]
    assert Counter(e for u in units for e in u["eval_embryos"]) == dict(zip(EMBRYOS, counts))
    for k, unit in enumerate(units):
        t, i, v = build_inner_split(k, EMBRYOS)
        assert unit["train_embryos"] == i
        assert unit["eval_embryos"] == v
        assert unit["outer_test_embryo"] == EMBRYOS[k]
        assert set(i).isdisjoint(v)
        assert EMBRYOS[k] not in t


def _tables(embryos):
    table = pd.DataFrame({"embryo": embryos})
    return TrainTables(table.copy(), table.copy(), table.copy(), dict.fromkeys(embryos, 100))


def _data():
    return SimpleNamespace(embryos=EMBRYOS, envelopes_by_embryo=dict.fromkeys(EMBRYOS, {}))


def _fold(gate, k):
    return SimpleNamespace(unit=gate._gate_unit(EMBRYOS, k), embryos=EMBRYOS, epochs_mig=20,
                           epochs_div=60, repulsion={"path": "u14.json", "sha256": "fit"},
                           config_sha256="config", input_sha256="tables", commit="test")


def test_gt02_registered_generator_seeds_and_fit_validation(gate):
    seeds = []
    for k in range(17):
        fold = _fold(gate, k)
        kwargs = gate._gate_generator_kwargs(fold, gate.RECIPE)
        assert kwargs["fold_id"] == k
        assert kwargs["all_embryos"] == EMBRYOS
        assert kwargs.get("expected_train_embryos") is None
        assert "cv_seed_base" not in kwargs
        mig, div = (gate._gate_weight_request(fold, kind, gate.RECIPE)["seed"] for kind in ("mig", "div"))
        assert (mig, div) == (20371187 + 100 * k, 20371180 + 100 * k)
        seeds.extend((mig, div))
    assert len(set(seeds)) == 34
    t, i, _ = build_inner_split(3, EMBRYOS)
    generator = gate.M2Generator(**gate._gate_generator_kwargs(_fold(gate, 3), gate.RECIPE))
    for names in (i, t, build_inner_split(0, EMBRYOS)[1]):
        registration = gate._registration(_data(), names)
        if names == i:
            assert generator._validate_fit(_tables(names), registration, "B2", "centered")[0] == i
        else:
            with pytest.raises(ValueError, match="training embryo sets do not match"):
                generator._validate_fit(_tables(names), registration, "B2", "centered")


@pytest.mark.parametrize("source", ["cells", "events", "last_frames"])
def test_gt02_gate_rejects_extra_training_embryo(gate, monkeypatch, source):
    unit = gate._gate_unit(EMBRYOS, 3)
    extra = unit["eval_embryos"][0]

    def poison(tables):
        bad = getattr(tables, source)
        if source == "last_frames":
            return replace(tables, last_frames=bad | {extra: 100})
        return replace(tables, **{source: pd.concat([bad, pd.DataFrame({"embryo": [extra]})])})

    monkeypatch.setattr(gate, "_train_tables", lambda data, u: poison(_tables(u["train_embryos"])))
    with pytest.raises(ValueError, match=f"training embryo sets do not match: {source}"):
        gate._checked_training(_data(), unit)


def test_gt02_gate_checks_the_training_table_boundary(gate, monkeypatch):
    monkeypatch.setattr(gate, "_train_tables", lambda data, u: _tables(u["train_embryos"]))
    unit = gate._gate_unit(EMBRYOS, 3)
    tables, _ = gate._checked_training(_data(), unit)
    assert sorted(tables.trajectories["embryo"]) == unit["train_embryos"]


def _row(generator, fold, block, embryo, **changes):
    return {
        "generator": generator, "fold_id": fold, "seed_block": block, "embryo": embryo,
        "p1_delta_vs_R_macro": 0.2, "p3_local_macro": 0.2, "p3_full_macro": 0.3,
        "envelope_oob_macro": 0.03, "overlap_lt_p01_real_macro": 0.03,
        "coverage_90_macro": 0.8, "width_90_um_macro": 10.0, **changes,
    }


def _rows(units):
    return [
        _row(g, u["fold_id"], b, e, p3_local_macro=0.20 if g != "L0" else 0.22 + u["fold_id"] / 100)
        for u in units for b in (1, 2) for e in u["eval_embryos"] for g in ("R", "L0", "c60")
    ]


def _threshold():
    return {"g2_thr": {"envelope_oob_macro": 0.04, "overlap_lt_p01_real_macro": 0.045},
            "thr_cov90": 0.77}


def test_gt05_pairs_within_fold_and_seed_block(gate):
    # The same embryo has different reference values in the two folds.
    units = [{"fold_id": k, "eval_embryos": ["A", "B", "C"]} for k in (0, 1)]
    rows = _rows(units)
    pairs = gate._paired_differences(rows, units)
    assert len(pairs) == 6
    for pair in pairs:
        assert pair["difference"] == pytest.approx(0.20 - (0.22 + pair["fold_id"] / 100))


@pytest.mark.parametrize("defect", ["pair", "block", "duplicate", "extra"])
def test_gt05_rejects_incomplete_or_duplicate_keys(gate, defect):
    units = [{"fold_id": k, "eval_embryos": ["A", "B", "C"]} for k in (0, 1)]
    rows = _rows(units)
    if defect in {"pair", "block"}:
        rows = [r for r in rows if not (r["fold_id"] == 0 and r["embryo"] == "A"
                                       and (defect == "pair" or r["seed_block"] == 1))]
    else:
        rows.append(rows[-1] if defect == "duplicate" else {**rows[-1], "embryo": "D"})
    with pytest.raises(ValueError, match="gate row keys"):
        gate._check_row_keys(rows, units)


@pytest.mark.parametrize(("field", "boundary", "bad", "check"), [
    ("p1_delta_vs_R_macro", 0.25, 0.2501, "G1"),
    ("envelope_oob_macro", 0.04, 0.0401, "G2_oob"),
    ("overlap_lt_p01_real_macro", 0.045, 0.0451, "G2_overlap"),
    ("p3_local_macro", 0.22, 0.2201, "G3"),
    ("coverage_90_macro", 0.77, 0.7699, "coverage"),
])
def test_gt05_overall_gate_boundaries(gate, field, boundary, bad, check):
    for result, value in ((True, boundary), (False, bad)):
        rows = [_row("L0", 0, 1, "A", p3_local_macro=0.22),
                _row("c60", 0, 1, "A", **{field: value})]
        assert gate._gate_metrics(rows, _threshold())[check]["passed"] is result


def test_gt06_fold_selection_checks_finiteness_and_equal_threshold(gate):
    for changes, expected in (
        ({"p1_delta_vs_R_macro": 0.2501}, ("failed_gate", ["p1_gate"])),
        ({"coverage_90_macro": 0.77 - 1e-6}, ("failed_gate", ["coverage90_gate"])),
        ({"coverage_90_macro": 0.77}, ("ok", [])),
        ({"p3_full_macro": np.nan}, ("all_failed", [])),
    ):
        result = gate._fold_selection([_row("c60", 0, 1, "A", **changes)], 0.77)
        assert (result["status"], result["reasons"]) == expected


def test_gt06_conclusion_includes_failed_fold_and_uncomputable(gate):
    units = [gate._gate_unit(EMBRYOS, k) for k in range(17)]
    rows = _rows(units)
    for row in rows:
        if row["generator"] == "c60" and row["fold_id"] == 1:
            row["coverage_90_macro"] = 0.76999
    folds = [{"unit": u, "status": "completed", "rows": [r for r in rows if r["fold_id"] == u["fold_id"]]}
             for u in units]
    summary = gate._summarize(folds, _threshold())
    markdown = gate._summary_markdown(summary)
    assert markdown.splitlines()[0] == "C2 满足 T7 的 G1–G3。"
    assert "17 折中有 1 折选择失败" in markdown
    assert "覆盖率不足 1 折" in markdown
    assert "干净通过" not in markdown
    for noise, tie in ((0.001, False), (0.1, True)):
        summary["noise"]["p3_local_macro"]["pooled_sigma"] = noise
        assert ("应读作与 L0 打平" in gate._summary_markdown(summary)) is tie
    folds[1]["status"] = "science_stop"
    assert "不可计算" in gate._summary_markdown(gate._summarize(folds, _threshold()))


def test_gt07_reference_values_thresholds_and_identical_blocks(gate):
    rows = _rows([{"fold_id": 0, "eval_embryos": ["A", "B", "C"]}])
    threshold = {"g2_thr": {"envelope_oob_macro": 0.03, "overlap_lt_p01_real_macro": 0.03},
                 "values": [{"fold_id": 0, "embryo": e, "coverage_90_macro": 0.8} for e in "ABC"],
                 "g2_values": [{"fold_id": 0, "embryo": e, "envelope_oob_macro": 0.03,
                                "overlap_lt_p01_real_macro": 0.03} for e in "ABC"],
                 "raw": 0.8, "offset": 0.054, "thr_cov90": 0.8 + 0.054}
    gate._check_reference_consistency(rows, threshold)
    bad = deepcopy(rows)
    for row in bad:
        if row["generator"] == "R":
            row["coverage_90_macro"] += 1e-9
    with pytest.raises(ValueError, match="R reference value"):
        gate._check_reference_consistency(bad, threshold)
    with pytest.raises(ValueError, match="thr_cov90"):
        gate._check_reference_consistency(rows, threshold | {"thr_cov90": 0.9})
    bad = deepcopy(rows)
    next(r for r in bad if r["generator"] == "L0")["width_90_um_macro"] += 1
    with pytest.raises(ValueError, match="reference blocks differ"):
        gate._check_reference_consistency(bad, threshold)
    bad = deepcopy(rows)
    next(r for r in bad if r["generator"] == "R")["width_90_um_macro"] += 1
    with pytest.raises(ValueError, match="reference blocks differ"):
        gate._check_reference_consistency(bad, threshold)


def test_gt09_exact_scoring_specs(gate):
    fold = _fold(gate, 2)
    weights = {kind: {"path": f"{kind}.pt"} for kind in ("mig", "div")}
    for block, seed_index in ((1, 13), (2, 16)):
        specs = gate._gate_specs(fold, gate.RECIPE, weights, block)
        assert [spec.name for spec in specs] == ["L0", "c60"]
        assert specs[0] == next(spec for spec in m1_baseline_specs() if spec.name == "L0")
        assert specs[1].seed_index == seed_index
        assert specs[1].M == specs[0].M == 32


def test_gt10_bootstrap_weights_repeated_clusters_and_uses_linear_quantiles(gate):
    pairs = [{"embryo": e, "difference": d} for e, ds in [("A", [1.0]), ("B", [2.0, 3.0]),
             ("C", [4.0, 5.0, 6.0])] for d in ds]
    totals, counts = np.array([1.0, 5.0, 15.0]), np.array([1, 2, 3])
    assert gate._cluster_mean(totals, counts, np.array([0, 0, 2])) == (1 + 1 + 15) / (1 + 1 + 3)
    draws = np.random.default_rng(20261290).integers(0, 3, size=(10000, 3))
    expected = np.percentile(totals[draws].sum(axis=1) / counts[draws].sum(axis=1), [2.5, 97.5],
                             method="linear")
    assert np.array_equal(gate._cluster_interval(pairs), expected)
    assert np.array_equal(gate._cluster_interval(list(reversed(pairs))), expected)


WINDOW_END = "2026-12-05T05:00:00-08:00"


def test_gt11a_run_deadline_is_json_serializable(gate, tmp_path):
    parser = gate._parser()
    command = ["run", "--output-dir", str(tmp_path), "--a2a-rows", str(tmp_path / "a2a.json"),
               "--window-end"]
    args = parser.parse_args([*command, WINDOW_END])
    params = json.loads(json.dumps(gate.cv._jsonable(vars(args)), allow_nan=False))
    assert params["window_end"] == WINDOW_END
    with pytest.raises(SystemExit) as error:
        parser.parse_args([*command, "2026-12-05T05:00:00"])
    assert error.value.code == 2
    deadline = gate._deadline(args)
    assert isinstance(deadline, datetime) and deadline.tzinfo is not None
    assert deadline == datetime(2026, 12, 5, 13, 0, tzinfo=timezone.utc)
    timing = parser.parse_args(["timing", "--output-dir", str(tmp_path)])
    assert gate._deadline(timing) is None
    assert gate._deadline(SimpleNamespace(window_end=None)) is None


@pytest.fixture
def gate_run_setup(gate, tmp_path, monkeypatch):
    units = [gate._gate_unit(EMBRYOS, k) for k in range(17)]
    rows = _rows(units)
    threshold = _threshold()
    raw = threshold["thr_cov90"] - 0.054
    g2_values, coverage_values = [], []
    for row in rows:
        if row["generator"] != "R":
            continue
        row.update(threshold["g2_thr"], coverage_90_macro=raw)
        if row["seed_block"] == 1:
            identity = {key: row[key] for key in ("fold_id", "embryo")}
            g2_values.append({**identity, **threshold["g2_thr"]})
            coverage_values.append({**identity, "coverage_90_macro": raw})
    threshold.update(raw=raw, offset=0.054, g2_values=g2_values, values=coverage_values)
    folds = [{"unit": u, "status": "completed", "rows": [r for r in rows if r["fold_id"] == u["fold_id"]]}
             for u in units]
    a2a = tmp_path / "a2a.json"
    a2a.write_text(json.dumps({"rows": [r for r in folds[0]["rows"] if r["generator"] == "c60"]}),
                   encoding="utf-8")
    output = tmp_path / "run"
    command = ["run", "--output-dir", str(output), "--window-end", WINDOW_END, "--a2a-rows", str(a2a)]
    monkeypatch.setattr(gate, "GATE_ROOT", tmp_path)
    # The production function's default root was bound when it was defined.
    monkeypatch.setattr(gate, "_reserve_gate", partial(gate._reserve_gate, gate_root=tmp_path))
    monkeypatch.setattr(gate, "_frozen_inputs", lambda *args: (gate.RECIPE, threshold, {}))
    monkeypatch.setattr(gate, "_gate_data", lambda config: SimpleNamespace(input_paths=[]))
    return SimpleNamespace(command=command, output=output, folds=folds)


def test_gt11b_run_writes_manifest_and_gate_summaries(gate, gate_run_setup, monkeypatch):
    setup = gate_run_setup

    def fake_timed_folds(args, journal, recipe, *, previous):
        assert previous is None
        # Keep the first manifest write that happens before any real fold dispatch.
        with journal.phase("training"):
            return setup.folds

    monkeypatch.setattr(gate, "_timed_folds", fake_timed_folds)
    assert gate.main(setup.command) == 0
    manifest = gate.cv._read(setup.output / "manifest.json")
    assert manifest["status"] == "completed"
    assert manifest["params"]["window_end"] == WINDOW_END
    assert manifest["phases"]["training"]["status"] == "completed"
    assert gate.cv._read(setup.output / "gate_summary.json")["status"] == "completed"
    assert (setup.output / "gate_summary.md").is_file()
    assert (setup.output / "gate_started.json").is_file()


def test_gt11c_run_resumes_after_infrastructure_failure(gate, gate_run_setup, monkeypatch):
    setup = gate_run_setup

    def interrupted(args, journal, recipe, *, previous):
        assert previous is None
        with journal.phase("training"):
            journal.output("fold_0.json", setup.folds[0])
            (setup.output / "cancel_gate").touch()
            raise OSError("simulated infrastructure failure")

    monkeypatch.setattr(gate, "_timed_folds", interrupted)
    assert gate.main(setup.command) == 1
    manifest_path = setup.output / "manifest.json"
    manifest = gate.cv._read(manifest_path)
    assert manifest["status"] == "infrastructure_error"
    assert manifest["error"] == "simulated infrastructure failure"
    start_marker = setup.output / "gate_started.json"
    marker_before_resume = start_marker.read_bytes()

    def resumed(args, journal, recipe, *, previous):
        assert previous == setup.folds[:1]
        assert not (setup.output / "cancel_gate").exists()
        return previous + setup.folds[1:]

    monkeypatch.setattr(gate, "_timed_folds", resumed)
    assert gate.main([*setup.command, "--resume", str(setup.output)]) == 0
    assert gate.cv._read(manifest_path)["status"] == "completed"
    assert start_marker.read_bytes() == marker_before_resume


@pytest.fixture
def frozen_setup(gate, tmp_path, monkeypatch):
    import json

    directory = tmp_path / "cv"
    directory.mkdir()
    rules = tmp_path / "rules.yaml"
    rules.write_bytes(gate.RULES.read_bytes())
    threshold = tmp_path / "threshold.json"
    threshold.write_bytes(gate.THRESHOLD.read_bytes())
    decisions = directory / "cv_decisions.json"
    decisions.write_bytes((gate.CV_DIR / decisions.name).read_bytes())
    (directory / "manifest.json").write_bytes((gate.CV_DIR / "manifest.json").read_bytes())
    monkeypatch.setattr(gate, "get_git_info", lambda root: {"dirty": False, "commit": "test"})

    def check(sha=None):
        return gate._frozen_inputs(directory, sha if sha is not None else gate.sha256_file(decisions),
                                   threshold_path=threshold, rules_path=rules)

    def update_chain(change):
        payload = json.loads(decisions.read_text())
        change(payload["chain"])
        decisions.write_text(json.dumps(payload))
    return SimpleNamespace(check=check, update_chain=update_chain, rules=rules, threshold=threshold)


@pytest.mark.parametrize("defect", ["decisions", "rules", "threshold", "dirty", "no_c60", "T2"])
def test_gt04_freeze_rejects_mismatched_inputs(gate, frozen_setup, monkeypatch, defect):
    setup = frozen_setup
    assert setup.check()[0] == gate.RECIPE
    sha, expected = None, None
    if defect == "decisions":
        sha, expected = "0" * 64, "decisions SHA-256"
    elif defect == "rules":
        setup.rules.write_bytes(setup.rules.read_bytes() + b"\n")
        expected = "rules SHA-256"
    elif defect == "threshold":
        setup.threshold.write_bytes(setup.threshold.read_bytes() + b"\n")
        expected = "registered Phase E threshold"
    elif defect == "dirty":
        monkeypatch.setattr(gate, "get_git_info", lambda root: {"dirty": True})
        expected = "clean working tree"
    elif defect == "no_c60":
        setup.update_chain(lambda chain: chain.pop())
        expected = "chain has no c60"
    elif defect == "T2":
        setup.update_chain(lambda chain: chain[-1].update(
            component="T2", result_arm="T2", recipe=chain[-2]["recipe"] | gate.cv.ARM_CHANGES["T2"]))
        expected = gate.RECIPE_ERROR
    import re
    with pytest.raises(ValueError, match=re.escape(expected)):
        setup.check(sha)


def test_gt04_gate_start_marker_is_unique(gate, tmp_path):
    path = tmp_path / "gate" / "first"
    gate._reserve_gate(path, {"test": "marker"}, gate_root=path.parent)
    with pytest.raises(FileExistsError):
        gate._reserve_gate(path, {"test": "marker"}, gate_root=path.parent)
    with pytest.raises(ValueError, match="already started elsewhere"):
        gate._reserve_gate(path.parent / "other", {"test": "marker"}, gate_root=path.parent)
    assert gate._reserve_gate(path, {"test": "marker"}, gate_root=path.parent, resume=True).is_file()


@pytest.mark.parametrize("failure", ["u14", "nonfinite", "arm_stop"])
def test_gt08_scientific_failures_do_not_stop_other_folds(gate, tmp_path, monkeypatch, failure):
    monkeypatch.setattr(gate, "_gate_data", lambda config: _data())
    monkeypatch.setattr(gate, "_gate_prepare_fold", lambda *a, **k: _fold(gate, 3))
    if failure == "u14":
        def bad_prepare(*args, **kwargs):
            raise gate.RepulsionStop("registered U14 stop_reasons")
        monkeypatch.setattr(gate, "_gate_prepare_fold", bad_prepare)
    elif failure == "nonfinite":
        def bad_fit(*args, **kwargs):
            raise FloatingPointError("non-finite parameter")
        monkeypatch.setattr(gate, "_gate_fit_component", bad_fit)
    else:
        def bad_score(*args, **kwargs):
            raise gate.cv.ArmScienceStop("c60", "scientific scoring failure")
        monkeypatch.setattr(gate, "evaluate", bad_score)
        rows, _, stop = gate._gate_score_fold(_data(), _fold(gate, 3), gate.RECIPE,
                                              {"mig": {"path": "m"}, "div": {"path": "d"}})
        assert not rows and "scientific scoring failure" in stop
        record = {"unit": gate._gate_unit(EMBRYOS, 3), "status": "science_stop", "rows": rows}
    if failure != "arm_stop":
        _, record = gate._train_job(None, 3, tmp_path, tmp_path / "weights", "test", gate.RECIPE,
                                    tmp_path / "cancel")
    survivor = {"unit": gate._gate_unit(EMBRYOS, 1), "status": "completed", "rows": []}
    survivor["rows"] = _rows([survivor["unit"]])
    assert record["status"] == "science_stop"
    assert not (tmp_path / "cancel").exists()
    assert gate._summarize([record, survivor], _threshold())["status"] == "not_computable"


@pytest.mark.parametrize("failure", ["runtime", "io", "L0", "R"])
def test_gt08_infrastructure_and_reference_errors_stop_dispatch(gate, tmp_path, monkeypatch, failure):
    from concurrent.futures import ThreadPoolExecutor

    exceptions = {"runtime": RuntimeError("runtime failure"), "io": OSError("I/O failure"),
                  "L0": gate.cv.ArmScienceStop("L0", "reference error"),
                  "R": gate.cv.ArmScienceStop("R", "reference error")}
    issued = []
    def bad_score(*args, **kwargs):
        raise exceptions[failure]
    monkeypatch.setattr(gate, "evaluate", bad_score)
    def job(k):
        issued.append(k)
        return gate._gate_score_fold(_data(), _fold(gate, k), gate.RECIPE,
                                     {"mig": {"path": "m"}, "div": {"path": "d"}})
    stop = tmp_path / "cancel"
    with ThreadPoolExecutor(1) as pool, pytest.raises(type(exceptions[failure])):
        gate._advance(pool, job, [(k,) for k in range(1, 5)], 1, stop)
    assert issued == [1]
    assert stop.is_file()


def test_gt08_diagnostic_frame_shortage_retains_scores(gate):
    def no_frames():
        raise ValueError("U27.1 requires 40 eligible truth frames, found 39")
    assert gate._record_diagnostics(no_frames) == {
        "status": "not_estimable", "reason": "U27.1 requires 40 eligible truth frames, found 39"
    }


def _poison(data, embryos):
    rng = np.random.default_rng(1924)
    result = replace(data, traj_df=data.traj_df.copy(), events_df=data.events_df.copy(),
                     envelopes_by_embryo=deepcopy(data.envelopes_by_embryo))
    xyz = ["ap", "lr", "dv"]
    offsets = {}
    for (embryo, frame), group in result.traj_df.loc[result.traj_df["embryo"].isin(embryos)].groupby(
        ["embryo", "frame"], sort=True
    ):
        values = group[xyz].to_numpy()
        delta = 0.5 * (values - values.mean(axis=0)) + rng.normal(0, 5, size=values.shape)
        result.traj_df.loc[group.index, xyz] = values + delta
        offsets.update({(embryo, frame, cell): noise for cell, noise in zip(group["cell"], delta, strict=True)})
    for prefix, frame_field, cell_field in (
        ("mother_end", "mother_end_frame", "mother"),
        ("d1_birth", "birth_frame", "daughter_1"),
        ("d2_birth", "birth_frame", "daughter_2"),
    ):
        cols = [f"{prefix}_{axis}" for axis in xyz]
        affected = result.events_df.loc[result.events_df["embryo"].isin(embryos)]
        for row in affected.itertuples():
            key = (row.embryo, getattr(row, frame_field), getattr(row, cell_field))
            if key in offsets:
                result.events_df.loc[row.Index, cols] += offsets[key]
    for embryo in embryos:
        envelope = result.envelopes_by_embryo[embryo]
        for value in [envelope, *envelope.values()]:
            if isinstance(value, dict) and "semi_axes_um" in value:
                value["semi_axes_um"] = [10 * x for x in value["semi_axes_um"]]
                if "mean_semi_axis_um" in value:
                    value["mean_semi_axis_um"] *= 10
    return result


@pytest.mark.slow
def test_gt03_fold3_training_ignores_poisoned_validation_and_outer_test(gate, tmp_path, monkeypatch):
    from embryo4d.eval import cv_diagnostics
    from embryo4d.models import generator

    data = gate.load_harness_data(None)
    unit = gate._gate_unit(data.embryos, 3)
    expected = set(unit["train_embryos"])
    capture = {}

    def track(module, name, callback):
        original = getattr(module, name)
        def wrapped(*args, **kwargs):
            result = original(*args, **kwargs)
            callback(args, result)
            return result
        monkeypatch.setattr(module, name, wrapped)

    def u14(args, result):
        training, anchors, events = args
        assert {f.embryo for f in training.frames} == set(anchors) == set(events["embryo"]) == expected, (
            "U14 input embryos must be I_3"
        )

    def anchor_payload(anchor):
        return vars(anchor) | {"l0": vars(anchor.l0)}

    def model_fit(args, result):
        gen, tables, registration = args[:3]
        assert set(tables.trajectories["embryo"]) == set(tables.cells["embryo"]) == expected
        assert set(tables.events["embryo"]) == set(tables.last_frames) == expected
        assert set(registration["train_envelopes"]) == expected
        if gen.anchor is not None:
            capture["anchor"] = gate.cv._hash(anchor_payload(gen.anchor))
            capture["pi"] = gate.cv._hash(gen.pi_params)
            capture["kappa"] = gate.cv._hash(gen.kappa_fit_result)

    track(gate, "fit_inputs", u14)
    track(gate.M2Generator, "fit", model_fit)
    track(generator, "loo_causal_anchors", lambda args, res: capture.update(
        loo=gate.cv._hash({e: anchor_payload(a) for e, a in res.items()})))
    track(generator, "reversion_residual", lambda args, res: capture.update(residual=gate.cv._hash(res)))
    track(harness, "_compute_train_stage_means_and_vars",
          lambda args, res: capture.update(p3=gate.cv._hash(res)))
    track(cv_diagnostics, "_calibration_cutoffs",
          lambda args, res: capture.update(diagnostic_cutoffs=gate.cv._hash(res)))
    def scored_context(args, ctx):
        capture["p01"] = gate.cv._hash(ctx["real_nn_p01"])
        capture["p4"] = gate.cv._hash(ctx["p4_calib_by_unit"])
    track(harness, "_build_context", scored_context)
    for spec in m1_baseline_specs()[:2]:
        def reference_fit(args, res, name=spec.name):
            if getattr(args[0], "deterministic_mean", False):
                return  # Those fits are the anchor and its LOO variants, checked above.
            tables = args[1]
            assert set(tables.events["embryo"]) == set(tables.cells["embryo"]) == set(tables.last_frames) == expected
            assert set(tables.trajectories["embryo"]) == expected
            capture[name] = gate.cv._hash(gate.cv._training_hashes(tables, args[2]))
        track(spec.cls, "fit", reference_fit)

    def run(case, current):
        capture.clear()
        out = tmp_path / case
        fold = gate._gate_prepare_fold(current, 3, out, out / "weights", "test", gate.RECIPE,
                                      epochs_mig=1, epochs_div=1)
        weights = {kind: gate._gate_fit_component(fold, kind, gate.RECIPE, data=current) for kind in ("mig", "div")}
        rows, blocks, stop = gate._gate_score_fold(current, fold, gate.RECIPE, weights, sample_count=2)
        assert stop is None
        diagnostics = gate._record_diagnostics(lambda: gate._gate_diagnostics(current, fold, gate.RECIPE, weights))
        assert set(capture) == {"anchor", "pi", "kappa", "loo", "residual", "p3", "diagnostic_cutoffs", "p01", "p4", "R", "L0"}
        assert all(set(audit["real_nn_p01_embryos"]) == set(EMBRYOS) for audit in blocks.values())
        assert diagnostics["status"] in {"computed", "not_estimable"}
        return SimpleNamespace(rows=[r for r in rows if r["generator"] == "c60"],
                               repulsion=gate.cv._read(gate.Path(fold.repulsion["path"])),
                               weights=weights, captured=capture.copy())

    original = run("original", data)
    validation = run("validation", _poison(data, unit["eval_embryos"]))
    outer = run("outer_test", _poison(data, [unit["outer_test_embryo"]]))
    assert gate.cv._canonical(original.rows) != gate.cv._canonical(validation.rows)
    assert original.captured["p01"] != outer.captured["p01"], "formal p01 must use all 17 embryos"
    for result in (validation, outer):
        assert original.repulsion == result.repulsion
        assert {k: v for k, v in original.captured.items() if k != "p01"} == {
            k: v for k, v in result.captured.items() if k != "p01"
        }
        for kind, weight in original.weights.items():
            match = result.weights[kind]
            assert weight["metadata"] == match["metadata"]
            assert weight["key"] == match["key"]
            assert weight["loss_curve"] == match["loss_curve"]
            left, right = [torch.load(p, weights_only=True) for p in (weight["path"], match["path"])]
            assert left.keys() == right.keys()
            assert all(torch.equal(left[key], right[key]) for key in left)
