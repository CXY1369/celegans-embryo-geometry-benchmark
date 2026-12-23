import numpy as np
import pandas as pd
import pytest

from embryo4d.audit import seg_facts as facts


def test_coverage_partitions_labels_and_nucleus_names():
    labels = {1: 5, 2: 7, 3: 11, 4: 13, 5: 2, 6: 3}
    names = {1: "A", 2: "B", 3: "D", 4: "E", 5: "F"}
    nuclei = ["A", "B1", "B2", "E1", "C"]
    events = {"B": ("B1", "B2"), "E": ("E1", "E2"), "F": ("F1", "F2")}
    result = facts.coverage(labels, names, nuclei, events).metrics
    expected = {
        "n_seg": 6, "n_common": 1, "n_nuc_only": 4, "n_seg_only": 4,
        "n_nuc_only_mother_in_seg": 3,
        "n_lag_two_daughters": 1, "n_lag_one_daughter": 1,
        "n_other_no_event": 1, "n_other_event_no_daughter": 1,
        "fg_lag_voxels": 20, "fg_other_voxels": 13,
        "fg_unnamed_voxels": 3, "fg_common_voxels": 5, "sets_equal": False,
    }
    assert {key: result[key] for key in expected} == expected
    assert result["excluded_fg_frac"] == pytest.approx(36 / 41)


def test_coverage_common_mother_and_missing_daughter():
    result = facts.coverage(
        {1: 4}, {1: "M"}, ["M", "M1"], {"M": ("M1", "M2")}
    ).metrics
    assert result["fg_common_voxels"] == 4
    assert result["fg_lag_voxels"] == 0
    assert result["n_nuc_only_mother_in_seg"] == 1
    assert result["n_nuc_only_mother_also_in_nuc"] == 1


def test_coverage_name_equality_allows_unnamed_label():
    result = facts.coverage({1: 4, 2: 3}, {1: "A"}, ["A"], {}).metrics
    assert result["sets_equal"]
    assert not result["strict_equal"]


def test_coverage_reports_duplicates_without_inventing_reverse_mapping():
    result = facts.coverage({1: 4, 2: 3}, {1: "A", 2: "A"}, ["A", "A"], {})
    assert result.metrics["n_nuc"] == 1
    assert result.metrics["n_nuc_rows"] == 2
    assert result.metrics["n_seg"] == 2
    assert result.metrics["n_common"] == 1
    assert result.metrics["fg_common_voxels"] == 7
    assert result.labels_by_name is None
    assert set(result.anomalies) == {"duplicate_nucleus_names", "duplicate_label_names"}


@pytest.mark.parametrize(
    "fg, common, nuclei, matched, pass_10, pass_05",
    [
        (100, 90, 10, 9, True, False), (100, 89, 10, 9, False, False),
        (100, 90, 10, 8, False, False), (100, 95, 20, 19, True, True),
        (100, 94, 20, 19, True, False), (100, 95, 20, 18, True, False),
        (0, 0, 10, 0, False, False), (100, 0, 0, 0, False, False),
        (0, 0, 0, 0, False, False),
    ],
)
def test_coverage_thresholds(fg, common, nuclei, matched, pass_10, pass_05):
    result = facts.coverage_thresholds(fg, common, nuclei, matched)
    assert result["pass_10"] is pass_10
    assert result["pass_05"] is pass_05
    if fg == 0:
        assert np.isnan(result["excluded_fg_frac"])
    if nuclei == 0:
        assert np.isnan(result["nuc_with_seg_frac"])


def test_coverage_middle_frames():
    rows = pd.DataFrame({
        "frame": [20, 5, 12, 9, 7, 10, 30],
        "pass_10": [True, True, True, True, False, False, False],
    })
    result = facts.middle_frames(rows)
    assert result == {"mid_pass_frame": 9, "mid_frame": 10, "mid_frame_pass_10": False}
    rows["pass_10"] = rows["frame"] == 7
    assert facts.middle_frames(rows)["mid_pass_frame"] == 7
    rows["pass_10"] = False
    assert facts.middle_frames(rows)["mid_pass_frame"] is None


def test_adjacency_faces_count_once_and_are_nested():
    labels = np.zeros((5, 5, 5), dtype=np.int32)
    labels[1, 1:3, 1] = 1
    labels[2, 1:3, 1] = 2
    counts = facts.neighbor_pairs(labels)
    assert counts["adj6"] == {(1, 2): 2}
    assert counts["adj18"][(1, 2)] >= 2
    assert counts["adj26"][(1, 2)] >= 2


@pytest.mark.parametrize(
    "location, expected", [((2, 2, 1), (0, 1, 1)), ((2, 2, 2), (0, 0, 1))]
)
def test_adjacency_edges_and_corners(location, expected):
    labels = np.zeros((5, 5, 5), dtype=np.int32)
    labels[1, 1, 1] = 1
    labels[location] = 2
    counts = facts.neighbor_pairs(labels)
    assert tuple(counts[key].get((1, 2), 0) for key in ("adj6", "adj18", "adj26")) == expected


def test_gap1_axis_counts_all_three_axes():
    labels = np.zeros((9, 9, 9), dtype=np.int32)
    labels[1, 1, 1] = labels[1, 5, 5] = labels[5, 1, 5] = 1
    labels[3, 1, 1] = labels[1, 7, 5] = labels[5, 1, 7] = 2
    assert facts.neighbor_pairs(labels)["gap1_axis"] == {(1, 2): 3}


def test_two_zero_gap_does_not_yield_pair():
    labels = np.array([1, 0, 0, 2]).reshape(4, 1, 1)
    assert not facts.neighbor_pairs(labels)["gap1_axis"]
    assert not facts.zero_neighbors(labels).shared_pairs


def test_shared_zero_sees_diagonals_and_excludes_three_labels():
    labels = np.zeros((3, 3, 1), dtype=np.int32)
    labels[0, 0, 0], labels[2, 2, 0] = 1, 2
    assert not facts.neighbor_pairs(labels)["gap1_axis"]
    assert facts.zero_neighbors(labels).shared_pairs == {(1, 2): 1}
    labels[0, 2, 0] = 3
    result = facts.zero_neighbors(labels)
    assert result.n_zero_multi == 1
    assert (1, 2) not in result.shared_pairs


def test_shared_zero_counts_center_once_across_axes():
    labels = np.array([[1, 1, 1], [1, 0, 2], [2, 2, 2]])[:, :, None]
    assert facts.neighbor_pairs(labels)["gap1_axis"] == {(1, 2): 2}
    assert facts.zero_neighbors(labels).shared_pairs == {(1, 2): 1}


def test_zero_connectivity_does_not_cross_corners():
    labels = np.zeros((9, 9, 9), dtype=np.int32)
    labels[1:8, 1:8, 1:8] = 1
    labels[3:6, 3:6, 3:6] = 0
    expected = ((0, 386, 0), (1, 26, 0))
    assert facts.zero_classes(labels, facts.zero_neighbors(labels)) == expected
    labels[1, 1, 1] = labels[2, 2, 2] = 0
    # The corner (0, 0, 0) loses its only positive neighbor.
    expected = ((1, 386, 0), (1, 27, 0))
    assert facts.zero_classes(labels, facts.zero_neighbors(labels)) == expected


def test_zero_between_candidate_can_be_boundary_connected():
    labels = np.ones((7, 7, 7), dtype=np.int32)
    labels[4, 3, 3], labels[3, 3, 3] = 2, 0
    assert facts.zero_classes(labels, facts.zero_neighbors(labels)) == ((0, 0, 0), (0, 0, 1))
    labels[:3, 3, 3] = 0
    assert facts.zero_classes(labels, facts.zero_neighbors(labels)) == ((0, 3, 1), (0, 0, 0))


def test_ellipsoid_outside_axes_uses_normalized_coordinates():
    cos, sin = np.cos(np.pi / 6), np.sin(np.pi / 6)
    axes = np.array([[cos, -sin, 0], [sin, cos, 0], [0, 0, 1]])
    center = np.array([1, -2, 0.5])
    t0 = {"center_body_um": center, "axes_body": axes, "semi_axes_um": [3, 2, 1]}
    axis_points = np.array([
        [4, 0, 0], [-4, 0, 0], [5, 0, 0], [0, 3, 0],
        [0, 0, 2], [2.5, 0, 1.2], [0, 0, 1],
    ])
    body = center + axis_points @ axes.T
    np.testing.assert_allclose(body[0], [1 + 4 * cos, -2 + 4 * sin, 0.5])
    np.testing.assert_array_equal(facts.outside_axes(body, t0), [3, 1, 2])


def test_grid_ratios_and_tolerance():
    u = facts.GRID_STEP_UM2
    for multiples, expected_fraction, expected_min in [
        ([3, 4, 5], 1.0, 3), ([4, 5], 1.0, 4), ([3, 4.25], 0.5, 3),
    ]:
        result = facts.grid_stats(np.array(multiples) * u)
        assert result["grid_frac"] == expected_fraction
        assert result["min_positive_over_u"] == pytest.approx(expected_min)
    np.testing.assert_array_equal(facts.on_grid(u * np.array([4.0009, 4.0011])), [True, False])


def test_stat_pair_states_comparison_and_missing_frame():
    stat = pd.DataFrame({
        "cell1": ["a", "b", "a", "b"], "cell2": ["b", "a", "c", "c"],
        "1": [1.0, 1.0, 0.0, np.nan],
    })
    common = set("abcd")
    table = facts.StatPairs(stat)
    assert table.n_duplicate_pairs == 1
    counts = table.record_states(1, common)
    assert counts == {
        "n_common_pairs": 6, "n_pair_positive": 1, "n_pair_zero": 1,
        "n_pair_nan": 1, "n_pair_absent": 3, "n_decidable": 2,
    }
    comparison = facts.compare_pairs(
        {("a", "b"): 1, ("a", "c"): 1, ("b", "c"): 1, ("a", "d"): 1},
        table.named_pairs(1, common),
        "adj6",
    )
    assert comparison["jaccard"] == pytest.approx(1 / 4)
    assert tuple(comparison[f"only_candidate_{key}"] for key in ("zero", "nan", "absent")) == (1, 1, 1)
    missing = table.record_states(2, common)
    assert all(np.isnan(missing[key]) for key in counts if key != "n_common_pairs")


def test_stat_duplicates_prioritize_values_and_audit_conflicts():
    stat = pd.DataFrame({
        "cell1": ["a", "b", "a", "a", "a", "c", "a"],
        "cell2": ["b", "a", "b", "c", "c", "a", "a"],
        "1": [3.0, 0.0, np.nan, np.nan, np.nan, 2.0, 100.0],
    })
    table = facts.StatPairs(stat)
    assert table.n_self_rows == 1
    assert table.n_duplicate_pairs == 2
    assert table.named_pairs(1, {"a", "b", "c"}) == {("a", "b"): 3.0, ("a", "c"): 2.0}
    assert [(frame, pair) for frame, pair, _ in table.conflicts] == [(1, ("a", "b"))]


def _import_runner():
    from importlib.util import module_from_spec, spec_from_file_location
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "scripts" / "run_r2_facts.py"
    spec = spec_from_file_location("run_r2_facts", path)
    runner = module_from_spec(spec)
    spec.loader.exec_module(runner)
    return runner


def test_existing_output_exits_before_any_input_read(tmp_path, monkeypatch, capsys):
    runner = _import_runner()
    sentinel = tmp_path / "sentinel"
    sentinel.write_bytes(b"preserve\x00this\xff")

    def unexpected_read(*args, **kwargs):
        pytest.fail("Existing output must fail before reading inputs")

    for name in (
        "load_config", "read_name_dictionary", "list_segcell_files", "read_segcell_labels",
        "read_stat_csv", "read_json",
    ):
        monkeypatch.setattr(runner, name, unexpected_read)
    monkeypatch.setattr(runner.pd, "read_csv", unexpected_read)
    with pytest.raises(SystemExit) as exit_status:
        runner.main(["--out", str(tmp_path)])
    assert exit_status.value.code != 0
    assert "已存在" in capsys.readouterr().err
    assert sentinel.read_bytes() == b"preserve\x00this\xff"
    assert list(tmp_path.iterdir()) == [sentinel]


def test_script_writes_all_outputs_for_two_fixed_frames(tmp_path, monkeypatch):
    from pathlib import Path
    from types import SimpleNamespace
    import json

    runner = _import_runner()
    cfg = SimpleNamespace(
        embryos=["Sample04", "Sample11"], repo_root=Path(__file__).resolve().parents[1],
        dataset_g_dir=tmp_path / "g", derived_dir=tmp_path / "derived",
    )
    monkeypatch.setattr(runner, "load_config", lambda: cfg)
    monkeypatch.setattr(runner, "read_name_dictionary", lambda path: {1: "a", 2: "b", 3: "c", 4: "d"})

    def fake_seg_files(dataset_g_dir, embryo):
        assert embryo == "Sample04"
        return {26: "first", 75: "second"}

    labels = np.array([1, 0, 2, 3, 4]).reshape(5, 1, 1)
    monkeypatch.setattr(runner, "list_segcell_files", fake_seg_files)
    monkeypatch.setattr(
        runner, "read_segcell_labels", lambda path: labels if path == "first" else labels[::-1]
    )
    contacts = pd.DataFrame({"cell1": ["a"], "cell2": ["b"], "26": [1.0], "75": [np.nan]})
    monkeypatch.setattr(runner, "read_stat_csv", lambda path: contacts)
    transform = {"rotation_seg_to_body": np.eye(3).tolist(), "origin_um": [0, 0, 0]}
    t0 = {
        "center_body_um": [0, 0, 0], "axes_body": np.eye(3).tolist(),
        "semi_axes_um": [3, 2, 1], "ellipsoid_volume_um3": 8 * np.pi,
    }
    monkeypatch.setattr(
        runner, "read_json",
        lambda path: transform if path.parent.name == "transforms" else {"t0": t0},
    )
    names = ["a", "b", "c", "d"] * 2
    trajectories = pd.DataFrame({
        "embryo": ["Sample04"] * 8, "frame": [26] * 4 + [75] * 4,
        "cell": names, "ap": 0.0, "lr": 0.0, "dv": 0.0,
    })
    events = pd.DataFrame(columns=["embryo", "mother", "daughter_1", "daughter_2"])
    read_csv = pd.read_csv
    monkeypatch.setattr(
        runner.pd, "read_csv",
        lambda path, **kwargs: trajectories if path.name == "trajectories.csv" else events,
    )
    out = tmp_path / "out"
    runner.main(["--out", str(out), "--embryos", "Sample04"])
    expected = (
        "coverage", "coverage_by_stage", "adjacency", "adjacency_vs_stat", "zero_classes",
        "nuclei_envelope", "nuclei_envelope_by_stage", "foreground_envelope",
        "stat_table", "stat_pairs", "stat_grid", "anomalies",
    )
    assert {p.name for p in out.iterdir()} == {
        *(f"{name}.csv" for name in expected), "summary.md", "manifest.json",
    }
    coverage = read_csv(out / "coverage.csv")
    assert coverage.loc[coverage["frame"] == 26, "n_common"].item() == 4
    assert set(read_csv(out / "adjacency.csv")["frame"]) == {26, 75}
    assert len(read_csv(out / "zero_classes.csv")) == 12
    manifest = json.loads((out / "manifest.json").read_text())
    assert set(manifest["code_sha256"]) == {
        "scripts/run_r2_facts.py", "src/embryo4d/audit/seg_facts.py",
    }
