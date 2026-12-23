"""Tests for the fixed transition-area audit, using synthetic inputs only."""

from hashlib import sha256
from importlib import import_module, util
from inspect import signature
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/run_transition_area.py"
SCHEMAS = {
    "rows": (
        "embryo mother daughter_1 daughter_2 j birth_frame recorded_outcome device_outcome "
        "device_states a_pre_1 a_pre_2 a_post_1 a_post_2 area bin2 bin4"
    ),
    "bins": "recorded_outcome n q25 q50 q75 area_min area_max",
    "by_bin": (
        "recorded_outcome scheme bin n n_embryos area_min area_max n_hit n_miss n_dev_gain n_dev_loss "
        "n_dev_same_yes n_dev_same_no n_dev_unstable hit_rate share_of_rows share_of_misses"
    ),
    "by_embryo": "recorded_outcome embryo bin n n_hit",
    "embryo_summary": "recorded_outcome n_high_better n_low_better n_tie_or_empty",
}


def facts():
    name = "embryo4d.audit.transition_area"
    assert util.find_spec(name) is not None, "transition_area has not been implemented"
    return import_module(name)


def load_runner():
    assert SCRIPT.is_file(), "run_transition_area has not been implemented"
    spec = util.spec_from_file_location("run_transition_area", SCRIPT)
    module = util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_frame_area_filters_and_sums_unordered_pairs():
    fn = facts().frame_area
    pairs = {("A", "J"): 5.0, ("B", "J"): 0.0, ("C", "J"): np.nan, ("I", "J"): np.inf}
    assert fn(pairs, "J", ["A"]) == 5.0
    assert fn(pairs, "J", ["A", "B"]) == 5.0
    assert fn(pairs, "J", ["B", "C", "I"]) == 0.0
    assert fn(pairs, "J", ["Z"]) == 0.0
    assert fn({("J", "A"): 5.0}, "J", ["A"]) == 5.0
    assert fn({("A", "J"): 5.0, ("J", "A"): 5.0}, "J", ["A", "A"]) == 5.0
    assert fn({("A", "J"): 5.0, ("B", "J"): 2.5}, "J", ["A", "B"]) == 7.5


@pytest.mark.parametrize(("recorded", "pre", "post", "expected"), [
    ("gain", [0, 0], [4, 6], 4),
    ("loss", [3, 9], [0, 0], 3),
    ("same_yes", [5, 7], [2, 8], 2),
    ("same_no", [0, 0], [0, 0], None),
    ("unstable", [0, 2], [0, 0], None),
])
def test_row_area(recorded, pre, post, expected):
    assert facts().row_area(recorded, pre, post) == expected


def test_check_row_enforces_only_the_stable_area_rules():
    fn = facts().check_row
    assert fn("gain", [0, 0], [4, 6]) is None
    assert fn("loss", [3, 9], [0, 0]) is None
    assert fn("same_yes", [5, 7], [2, 8]) is None
    assert fn("gain", [1, 0], [4, 6])
    assert fn("gain", [0, 0], [0, 6])
    assert fn("loss", [3, 9], [0, 2])
    assert fn("same_yes", [5, 0], [2, 8])
    assert fn("same_no", [0, 0], [0, 0]) is None
    assert fn("unstable", [0, 2], [0, 0]) is None


def test_bin_edges_use_only_area_and_linear_quantiles():
    fn = facts().bin_edges
    assert len(signature(fn).parameters) == 1
    assert fn([1, 2, 3, 4, 5, 6, 7, 8]) == {"q25": 2.75, "q50": 4.5, "q75": 6.25}
    assert fn([1, 1, 1, 5]) == {"q25": 1, "q50": 1, "q75": 2}


@pytest.mark.parametrize(("area", "two", "four"), [
    (list(range(1, 9)), ["low"] * 4 + ["high"] * 4, ["Q1", "Q1", "Q2", "Q2", "Q3", "Q3", "Q4", "Q4"]),
    ([1, 1, 1, 5], ["low", "low", "low", "high"], ["Q1", "Q1", "Q1", "Q4"]),
    ([2, 2, 2], ["low"] * 3, ["Q1"] * 3),
])
def test_assign_bins_puts_ties_on_the_lower_side(area, two, four):
    m = facts()
    assert m.assign_bins(area, m.bin_edges(area)) == (two, four)


def test_bin_table_counts_outcomes_hits_and_miss_shares():
    m = facts()
    area = list(range(1, 9))
    device = ["same_no", "same_no", "unstable", "gain", "gain", "gain", "same_yes", "gain"]
    args = (device, area, ["E1"] * 8, m.bin_edges(area), "gain")
    table = m.bin_table(*args, four=True).set_index(["scheme", "bin"])
    assert len(table) == 7
    row = table.loc[("all", "all")]
    assert row[["n", "n_embryos", "n_hit", "n_miss", "area_min", "area_max"]].tolist() == [8, 1, 4, 4, 1, 8]
    assert row[["n_dev_gain", "n_dev_loss", "n_dev_same_yes", "n_dev_same_no", "n_dev_unstable"]].tolist() == [4, 0, 1, 2, 1]
    cols = ["n_hit", "hit_rate", "share_of_rows", "share_of_misses"]
    assert table.loc[("two", "low"), cols].tolist() == [1, 0.25, 0.5, 0.75]
    assert table.loc[("two", "high"), cols].tolist() == [3, 0.75, 0.5, 0.25]
    assert table.loc["four", "n_hit"].to_dict() == {"Q1": 0, "Q2": 1, "Q3": 2, "Q4": 1}
    assert len(m.bin_table(*args, four=False)) == 3


def test_bin_table_retains_empty_bins_and_undefined_ratios():
    m = facts()
    table = m.bin_table(["gain"] * 3, [2] * 3, ["E1"] * 3, m.bin_edges([2] * 3), "gain", True)
    high = table.set_index(["scheme", "bin"]).loc[("two", "high")]
    assert high[["n", "n_embryos", "n_hit", "n_miss"]].eq(0).all()
    assert high.filter(like="n_dev_").eq(0).all()
    assert high[["area_min", "area_max", "hit_rate", "share_of_rows", "share_of_misses"]].isna().all()
    assert table["share_of_misses"].isna().all()


@pytest.mark.parametrize(("rates", "empty", "expected"), [
    ([0.2, 0.7, 0.1, 0.6], None, "small_concentrated"),
    ([0.2, 0.5, 0.1, 0.5], None, "small_concentrated"),
    ([0.05, 0.48, 0.1, 0.3], None, "small_higher_large_below"),
    ([0.2, 0.7, 0.1, 0.3], None, "small_higher_large_below"),
    ([0.4, 0.4, 0.5, 0.3], None, "large_not_higher"),
    ([0.2, 0.7, 0.5, 0.3], None, "mixed"),
    ([0.8, 0.6, 0.1, 0.6], None, "mixed"),
    ([0.2, 0.7, 0.1, 0.6], 3, "not_comparable"),
])
def test_reading_uses_only_the_two_transition_classes(rates, empty, expected):
    table = pd.DataFrame({
        "recorded_outcome": ["gain", "gain", "loss", "loss", "same_yes", "same_yes"],
        "scheme": ["two"] * 6, "bin": ["low", "high"] * 3,
        "n": [100] * 4 + [0, 100], "hit_rate": [*rates, np.nan, 0],
    })
    if empty is not None:
        table.loc[empty, ["n", "hit_rate"]] = [0, np.nan]
    assert facts().reading(table) == expected


def test_embryo_table_includes_missing_embryos_and_uses_global_median():
    m = facts()
    area = [1, 1, 2, 3, 1, 1]
    device = ["same_no", "same_no", "gain", "gain", "gain", "same_no"]
    result = m.embryo_table(device, area, ["E1"] * 4 + ["E2"] * 2, m.bin_edges(area), "gain", ["E1", "E2", "E3"])
    assert len(result) == 6
    assert result.set_index(["embryo", "bin"])[["n", "n_hit"]].to_dict("index") == {
        ("E1", "low"): {"n": 2, "n_hit": 0}, ("E1", "high"): {"n": 2, "n_hit": 2},
        ("E2", "low"): {"n": 2, "n_hit": 1}, ("E2", "high"): {"n": 0, "n_hit": 0},
        ("E3", "low"): {"n": 0, "n_hit": 0}, ("E3", "high"): {"n": 0, "n_hit": 0},
    }
    assert m.embryo_summary(result).iloc[0].tolist() == ["gain", 1, 0, 2]


def test_embryo_summary_counts_nonempty_equal_rates_as_ties():
    table = pd.DataFrame([
        ("gain", "E1", "low", 2, 1), ("gain", "E1", "high", 4, 2),
        ("gain", "E2", "low", 2, 2), ("gain", "E2", "high", 4, 2),
    ], columns=SCHEMAS["by_embryo"].split())
    assert facts().embryo_summary(table).iloc[0].tolist() == ["gain", 0, 1, 1]


@pytest.mark.parametrize("arg", ["--help", "--out", "unexpected"])
def test_cli_rejects_arguments(arg, tmp_path):
    load_runner()
    result = subprocess.run([sys.executable, SCRIPT, arg], cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode != 0 and "参数" in result.stderr
    assert not (tmp_path / "runs").exists()


def test_cli_refuses_existing_output(tmp_path):
    load_runner()
    out = tmp_path / "runs/transition_area"
    out.mkdir(parents=True)
    result = subprocess.run([sys.executable, SCRIPT], cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode != 0 and "输出目录已存在" in result.stderr
    assert not list(out.iterdir())


def test_cli_checks_input_hash_before_creating_output(tmp_path, monkeypatch):
    m = load_runner()
    monkeypatch.chdir(tmp_path)
    source = tmp_path / "runs/transition_facts/device_events.csv"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"wrong contents\n")
    monkeypatch.setattr(m, "load_config", lambda: SimpleNamespace(repo_root=tmp_path))
    monkeypatch.setattr(m, "DEVICE_SHA256", sha256(b"correct contents\n").hexdigest())
    with pytest.raises(SystemExit, match=r"device_events\.csv.*SHA-256"):
        m.main([])
    assert not (tmp_path / "runs/transition_area").exists()


@pytest.fixture
def synthetic(tmp_path):
    rows = [
        ("E1", "M", "D1", "D2", "J", "gain", "same_no"),
        ("E1", "L", "L1", "L2", "K", "loss", "loss"),
        ("E2", "Y", "Y1", "Y2", "J", "same_yes", "same_yes"),
        ("E2", "N", "N1", "N2", "J", "same_no", "same_no"),
        ("E2", "U", "U1", "U2", "J", "unstable", "unstable"),
    ]
    events = pd.DataFrame(rows, columns="embryo mother daughter_1 daughter_2 j recorded_outcome device_outcome".split())
    events = events.assign(birth_frame=3, post_window="B", stage="24–49", in_f50p3=True, device_states="yes,yes|no,no")
    events = pd.concat([
        events,
        events.iloc[[0]].assign(post_window="A", birth_frame=40),
        events.iloc[[0]].assign(stage="50–99", birth_frame=40),
        events.iloc[[0]].assign(in_f50p3=False, birth_frame=40),
        events.iloc[[0]].assign(recorded_outcome="not_observable", birth_frame=40),
    ], ignore_index=True)
    columns = ["cell1", "cell2", "1", "2", "5", "6"]
    tables = {
        "E1": pd.DataFrame([
            ("M", "J", 0, 0, 0, 0), ("D1", "J", 0, 0, 5, 0), ("D2", "J", 0, 0, 2.5, 6),
            ("J", "D1", 0, 0, 2, 0), ("L", "K", 3, 9, 0, 0),
        ], columns=columns),
        "E2": pd.DataFrame([("Y", "J", 5, 7, 0, 0), ("Y2", "J", 0, 0, 2, 8)], columns=columns),
    }
    paths = {embryo: tmp_path / f"{embryo}_Stat.csv" for embryo in tables}
    for embryo, frame in tables.items():
        frame.to_csv(paths[embryo], index=False)
    confusion = {"gain": (0, 0, 0, 1, 0), "loss": (0, 1, 0, 0, 0), "same_yes": (0, 0, 1, 0, 0)}
    return events, paths, tables, confusion


def test_end_to_end_with_two_embryos_and_all_window_checks(tmp_path, synthetic):
    m = load_runner()
    events, paths, _, confusion = synthetic
    out = tmp_path / "result"
    m._run(events, paths, out, 5, confusion)
    expected_lengths = {"rows": 3, "bins": 3, "by_bin": 17, "by_embryo": 12, "embryo_summary": 3}
    for name, count in expected_lengths.items():
        data = pd.read_csv(out / f"{name}.csv")
        assert len(data) == count
        assert list(data.columns) == SCHEMAS[name].split()
    rows = pd.read_csv(out / "rows.csv", keep_default_na=False).set_index("recorded_outcome")
    assert rows["area"].to_dict() == {"gain": 6, "loss": 3, "same_yes": 2}
    assert rows.loc["gain", ["a_pre_1", "a_pre_2", "a_post_1", "a_post_2"]].tolist() == [0, 0, 7.5, 6]
    assert rows.loc["loss", "bin4"] == ""
    assert rows.loc["gain", "device_states"] == "yes,yes|no,no"


def test_inconsistent_gain_reports_its_event_and_reason(tmp_path, synthetic):
    m = load_runner()
    events, paths, tables, confusion = synthetic
    tables["E1"].loc[0, "1"] = 1
    tables["E1"].to_csv(paths["E1"], index=False)
    out = tmp_path / "bad_gain"
    with pytest.raises(m.AuditStop, match=r"4\.2.*E1.*\bM\b.*\b3\b.*\bB\b.*\bJ\b.*gain.*前窗"):
        m._run(events, paths, out, 5, confusion)
    assert not out.exists()


def test_frame_check_covers_rows_without_areas_before_checking_areas(tmp_path, synthetic):
    m = load_runner()
    events, paths, tables, confusion = synthetic
    events.loc[events["recorded_outcome"].eq("unstable"), "birth_frame"] = 4
    tables["E1"].loc[0, "1"] = 1
    tables["E1"].to_csv(paths["E1"], index=False)
    out = tmp_path / "missing_frame"
    with pytest.raises(m.AuditStop, match=r"4\.0.*E2.*\bU\b.*缺帧"):
        m._run(events, paths, out, 5, confusion)
    assert not out.exists()


def test_missing_contact_table_is_a_stopping_condition(tmp_path, synthetic):
    m = load_runner()
    events, paths, _, confusion = synthetic
    paths["E2"].unlink()
    out = tmp_path / "missing_table"
    with pytest.raises(FileNotFoundError, match=r"E2_Stat\.csv"):
        m._run(events, paths, out, 5, confusion)
    assert not out.exists()


@pytest.mark.parametrize("expected_rows", [4, 5])
def test_old_table_is_reconciled_before_contact_tables(tmp_path, synthetic, expected_rows):
    m = load_runner()
    events, paths, _, confusion = synthetic
    confusion["gain"] = (1, 0, 0, 0, 0)
    paths["E2"].unlink()
    out = tmp_path / "bad_confusion"
    message = "行数" if expected_rows == 4 else "混淆"
    with pytest.raises(m.AuditStop, match=rf"第 2 节.*{message}"):
        m._run(events, paths, out, expected_rows, confusion)
    assert not out.exists()
