"""Synthetic checks for the fixed boundary and volume audit."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from embryo4d.audit import boundary_audit as audit
from scripts import run_boundary_audit as runner


def cube_corners():
    mask = np.zeros((5, 5, 5), dtype=bool)
    mask[1:4:2, 1:4:2, 1:4:2] = True
    return mask


@pytest.mark.parametrize(("distance", "points"), [(0, 1), (0.5, 7), (1.0, 33)])
def test_dilate(distance, points):
    mask = np.zeros((5, 5, 5), dtype=bool)
    mask[2, 2, 2] = True
    assert audit.dilate(mask, distance).sum() == points


def test_convex_hull_fills_cube_and_rejects_coplanar_points():
    mask = cube_corners()
    expected = np.zeros_like(mask)
    expected[1:4, 1:4, 1:4] = True
    np.testing.assert_array_equal(audit.convex_hull_mask(mask), expected)
    mask[1] = False
    with pytest.raises(ValueError):
        audit.convex_hull_mask(mask)


def test_build_shells_order_and_nesting():
    f0 = cube_corners()
    ellipsoid = np.zeros_like(f0)
    ellipsoid[0] = True
    shells = audit.build_shells(f0, ellipsoid)
    assert tuple(shells) == audit.SHELLS
    for small, large in [("F0", "F1"), ("F1", "F2"), ("F2", "F4"), ("F0", "CH0"), ("CH0", "CH2")]:
        assert np.all(shells[large][shells[small]])
    np.testing.assert_array_equal(shells["EF2"], ellipsoid | shells["F2"])
    with pytest.raises(ValueError):
        audit.build_shells(f0, ellipsoid[1:])
    with pytest.raises(ValueError):
        audit.build_shells(f0.astype(int), ellipsoid)


def test_touches_border():
    mask = cube_corners()
    assert audit.touches_border(mask) is False
    mask[4, 2, 2] = True
    assert audit.touches_border(mask) is True


@pytest.mark.parametrize(("frame", "rel"), [(7, "before"), (8, "same"), (9, "after")])
def test_relation(frame, rel):
    assert audit.relation(frame, 8) == rel


def test_frame_counts_distinguishes_foreground_and_filled_capacity():
    grid = np.array([3] * 4 + [7] * 6 + [0] * 6).reshape(2, 2, 4)
    a1 = (np.arange(grid.size) < 12).reshape(grid.shape)
    shell = ((np.arange(grid.size) < 8) | (np.arange(grid.size) >= 13)).reshape(grid.shape)
    counts = audit.frame_counts(grid, a1, shell)
    assert counts == {
        "fg_points": 10, "a1_points": 12, "shell_points": 11,
        "inside_frac": 0.8, "fill_fg": 10 / 11, "fill_a1": 12 / 11,
        "capacity_fg": True, "capacity_a1": False,
    }
    assert counts["capacity_fg"] is True
    assert counts["capacity_a1"] is False
    with pytest.raises(ValueError):
        audit.frame_counts(grid * 0, a1, shell)


def test_outside_centroid_uses_body_coordinates():
    grid = np.array([1, 2, 3, 0]).reshape(1, 2, 2)
    shell = np.array([True, False, False, False]).reshape(grid.shape)
    body = np.array([[0, 0, 0], [2, 4, -6], [4, 8, 2], [100, 100, 100]])
    assert audit.outside_centroid(grid, shell, body) == (3.0, 6.0, -2.0)
    assert np.isnan(audit.outside_centroid(grid, grid > 0, body)).all()


def test_recenter_shift_converts_body_to_signed_grid_offsets():
    rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    shift = audit.recenter_shift(np.array([0, 0.5, 0]), np.zeros(3), rotation)
    np.testing.assert_array_equal(shift, [1, 0, 0])
    assert np.issubdtype(shift.dtype, np.signedinteger)


def test_recentered_fraction_keeps_denominator_and_rejects_wraparound():
    grid = np.array([0, 1, 1, 0]).reshape(4, 1, 1)
    shell = np.array([False, False, True, True]).reshape(grid.shape)
    assert audit.recentered_inside_frac(grid, shell, np.array([1, 0, 0])) == 1.0
    assert audit.recentered_inside_frac(grid, shell, np.array([2, 0, 0])) == 0.5
    assert audit.recentered_inside_frac(grid, shell, np.array([-2, 0, 0])) == 0.0


def test_cell_containment_keeps_highest_label_when_entirely_outside():
    grid = np.array([3] * 4 + [7] * 6 + [9, 0]).reshape(2, 2, 3)
    shell = (np.arange(grid.size) < 7).reshape(grid.shape)
    assert audit.cell_containment(grid, shell).to_dict("records") == [
        {"label": 3, "n_true": 4, "n_inside": 4, "cell_in": 1.0},
        {"label": 7, "n_true": 6, "n_inside": 3, "cell_in": 0.5},
        {"label": 9, "n_true": 1, "n_inside": 0, "cell_in": 0.0},
    ]
    grid[1, 1, 2] = -1
    with pytest.raises(ValueError):
        audit.cell_containment(grid, shell)


def test_frame_summary_percentiles_and_empty_case():
    def summarize(values):
        return audit.frame_summary(pd.DataFrame({"cell_in": values}))

    assert summarize([1.0, 0.9, 0.5, 0.7]) == pytest.approx({
        "n_cells": 4, "cell_in_med": 0.8, "cell_in_p10": 0.56, "n_cells_below_080": 2,
    })
    assert summarize([0.80])["n_cells_below_080"] == 0
    empty = summarize([])
    assert empty["n_cells"] == empty["n_cells_below_080"] == 0
    assert np.isnan([empty["cell_in_med"], empty["cell_in_p10"]]).all()


@pytest.mark.parametrize(("capacity", "med", "p10", "passes"), [
    (True, 0.90, 0.80, True),
    (False, 0.90, 0.80, False),
    (True, 0.89, 0.80, False),
    (True, 0.90, 0.79, False),
    (True, np.nan, 0.80, False),
    (True, 0.90, np.nan, False),
])
def test_frame_passes_inclusive_thresholds(capacity, med, p10, passes):
    assert audit.frame_passes(
        {"capacity_fg": capacity, "capacity_a1": False},
        {"cell_in_med": med, "cell_in_p10": p10},
    ) is passes


def test_shell_verdicts_and_recommendation():
    rows = []
    for shell in ("E", "F0", "F1"):
        for stage, count in zip(audit.JUDGED_STAGES, (10, 17, 17), strict=True):
            failures = 2 if shell == "F0" and stage == "4–11" else 1
            rows.extend((shell, stage, "after", i >= failures) for i in range(count))
            rows.extend((shell, stage, rel, False) for rel in ("same", "before"))
        rows.append((shell, "50–99", "after", False))
    verdict = audit.shell_verdicts(pd.DataFrame(rows, columns=["shell", "stage", "rel", "passes"]))
    indexed = verdict.set_index("shell")
    assert indexed.loc["E", "n_judged"].tolist() == [10, 17, 17]
    assert indexed.loc["E", "n_pass"].tolist() == [9, 16, 16]
    assert indexed.loc["E", "shell_passes"].all()
    assert not indexed.loc["F0", "shell_passes"].any()
    assert not indexed.loc["F2", "stage_passes"].any()

    sizes = pd.DataFrame({"shell": ["E", "E", "E", "F1", "F1", "F1", "F0"],
                          "shell_points": [12, 12, 1, 4, 10, 500, 5]})
    assert audit.recommended_shell(verdict, sizes) == ("F1", [])
    sizes.loc[sizes["shell"] == "F1", "shell_points"] = 12
    assert audit.recommended_shell(verdict, sizes) == ("E", ["E", "F1"])
    assert audit.recommended_shell(verdict.assign(shell_passes=False), sizes) == (None, [])


def test_extent_matches_mean_and_axis_percentiles():
    points = np.array([[0, 1, 2], [4, 5, 6], [8, -2, 0]])
    result = audit.extent(points)
    np.testing.assert_allclose([result[f"c_{axis}"] for axis in ("ap", "lr", "dv")], points.mean(axis=0))
    np.testing.assert_allclose(
        [[result[f"{axis}_{bound}"] for axis in ("ap", "lr", "dv")] for bound in ("lo", "hi")],
        np.percentile(points, [0.5, 99.5], axis=0),
    )


VOL_COLS = ["embryo", "frame", "cell", "n_voxels"]
EVENT_COLS = ["embryo", "mother", "daughter_1", "daughter_2", "mother_end_frame", "birth_frame"]


def test_total_volume_sums_cells_within_embryo_and_frame():
    vol = pd.DataFrame([("A", 1, "m", 10), ("A", 1, "d", 11), ("B", 1, "m", 6)], columns=VOL_COLS)
    totals = audit.total_volume(vol).set_index(["embryo", "frame"])["v_tot_vox"]
    assert totals.to_dict() == {("A", 1): 21, ("B", 1): 6}


def test_division_table_uses_mother_tail_and_shared_sister_window():
    rows = [("A", frame, "m", v) for frame, v in enumerate([100, 100, 100, 90, 80], 1)]
    rows += [("A", frame, "d1", v) for frame, v in enumerate([3, 3, 3, 50, 70, 3], 8)]
    rows += [("A", 11, "d2", 30), ("A", 12, "d2", 50), ("A", 20, "d2", 1)]
    vol = pd.DataFrame(rows, columns=VOL_COLS)
    events = pd.DataFrame([
        ("A", "m", "d1", "d2", 5, 8),
        ("A", "unseen", "d1", "d2", 5, 8),
        ("A", "d1", "d2", "absent", 12, 14),
    ], columns=EVENT_COLS)
    divisions = audit.division_table(vol, events).set_index("mother")
    mother = divisions.loc["m"]
    assert mother[["n_m", "gap_m", "v_m_vox", "n_common", "v_d1_vox", "v_d2_vox"]].tolist() == [
        3, 0, 90, 2, 60, 40,
    ]
    assert mother["s"] == 0.6
    assert mother["r"] == pytest.approx(100 / 90)
    assert mother["status"] == "ok"
    assert divisions.loc["unseen", "status"] == "no_mother"
    assert divisions.loc["unseen", "s"] == 0.6
    assert np.isnan(divisions.loc["unseen", "r"])
    assert divisions.loc["d1", "status"] == "no_sisters"
    assert divisions.loc["d1", ["s", "r"]].isna().all()
    assert audit.division_table(vol, events.assign(mother_end_frame=7)).iloc[0]["gap_m"] == 2

    with pytest.raises(ValueError):
        audit.division_table(pd.concat([vol, vol.iloc[:1]]), events)
    with pytest.raises(ValueError):
        audit.division_table(vol, pd.concat([events, events.iloc[:1]]))


def test_loo_split_excludes_heldout_and_covers_its_missing_events():
    div = pd.DataFrame(
        [(e, "m", s) for e, s in zip("ABCDE", [0.1, 0.2, 0.4, 0.9, 0.9], strict=True)]
        + [(e, "missing_event", s) for e, s in zip("ABCD", [0.1, 0.2, 0.4, 0.9], strict=True)]
        + [("A", "few", 0.3), ("B", "few", 0.4), ("E", "few", 0.5)]
        + [("A", "missing_s", 0.3), ("B", "missing_s", 0.4), ("C", "missing_s", 0.5), ("E", "missing_s", np.nan)],
        columns=["embryo", "mother", "s"],
    )
    by_mother = audit.loo_split(div).query("embryo == 'E'").set_index("mother")
    assert by_mother.loc["m", ["s_pred", "n_ref"]].tolist() == pytest.approx([0.3, 4])
    assert by_mother.loc["few", "n_ref"] == 2
    assert np.isnan(by_mother.loc["few", "s_pred"])
    assert by_mother.loc["missing_s", ["s_pred", "n_ref"]].tolist() == pytest.approx([0.4, 3])
    predictions = audit.split_prediction(div, "E")
    assert predictions["missing_event"] == pytest.approx((0.3, 4))


def test_daughters_map_validates_pair_consistency():
    events = pd.DataFrame([("A", "m", "a", "b", 5, 6), ("B", "m", "a", "b", 6, 7)], columns=EVENT_COLS)
    assert audit.daughters_map(events) == {"m": ("a", "b")}
    events.loc[1, "daughter_2"] = "c"
    with pytest.raises(ValueError):
        audit.daughters_map(events)


def test_propagate_uses_predicted_mother_and_propagates_missingness():
    daughters = {"A": ("B", "C"), "B": ("D", "E"), "D": ("F", "G"), "X": ("Y", "Z")}
    v0 = {"A": 100}
    assert audit.propagate(v0, daughters, {"A": 0.6, "B": 0.5, "D": 0.5}) == {
        "A": 100, "B": 60, "C": 40, "D": 30, "E": 30, "F": 15, "G": 15,
    }
    missing = audit.propagate(v0, daughters, {"A": 0.6, "D": 0.5})
    assert np.isnan([missing[cell] for cell in "DEFG"]).all()
    assert not {"X", "Y", "Z"}.intersection(missing)


def test_stage_multiplier_uses_only_finite_after_reference_frames():
    ratios = pd.DataFrame({
        "embryo": list("ABCDE") + ["A", "B", "F"],
        "stage": ["4–11"] * 8,
        "rel": ["after"] * 5 + ["same", "before", "after"],
        "v_tot_over_t0": [1, 2, 4, 9, 12, 200, 400, np.inf],
    })
    assert audit.stage_multiplier(ratios, "E")["4–11"] == (3, 4)
    ratios.loc[4, "v_tot_over_t0"] = 1_000
    assert audit.stage_multiplier(ratios, "E")["4–11"] == (3, 4)
    value, count = audit.stage_multiplier(ratios.iloc[[0, 1, 4]], "E")["4–11"]
    assert np.isnan(value) and count == 2


def test_driver_volume_propagation_ignores_heldout_mothers_measurement(tmp_path):
    embryos = ["Sample04", "Sample05", "Sample06", "Sample07"]
    frames = pd.DataFrame([(embryo, 7, "4–11") for embryo in embryos], columns=["embryo", "frame", "stage"])
    t0 = dict.fromkeys(embryos, 1)
    vol, events = [], []
    for embryo in embryos:
        vol.extend((embryo, 1, cell, 100) for cell in ["ABa", "ABp", "EMS", "P2"])
        vol.extend((embryo, 4, cell, v) for cell, v in [("ABal", 60), ("ABar", 40)])
        vol.extend((embryo, 7, cell, 30) for cell in ["ABala", "ABalp"])
        events.append((embryo, "ABa", "ABal", "ABar", 1, 2))
        if embryo != "Sample04":
            events.append((embryo, "ABal", "ABala", "ABalp", 4, 5))
    vol = pd.DataFrame(vol, columns=VOL_COLS)
    events = pd.DataFrame(events, columns=EVENT_COLS)

    def execute(path):
        path.mkdir()
        vol.to_csv(tmp_path / "vol.csv", index=False)
        events.to_csv(tmp_path / "events.csv", index=False)
        runner.run_volume(path, tmp_path / "vol.csv", tmp_path / "events.csv", frames, t0, development=True)
        return pd.read_csv(path / "volume_pred.csv").set_index("cell")

    first = execute(tmp_path / "first")
    vol.loc[vol["embryo"].eq("Sample04") & vol["cell"].eq("ABal"), "n_voxels"] = 90
    second = execute(tmp_path / "second")
    assert first["embryo"].unique().tolist() == ["Sample04"]
    assert first.loc["ABala", "v_pred_vox"] == pytest.approx(30)
    pd.testing.assert_series_equal(first["v_pred_vox"], second["v_pred_vox"])


@pytest.fixture
def mock_preflight(tmp_path, monkeypatch):
    (tmp_path / "runs").mkdir()
    monkeypatch.setattr(runner, "find_repo_root", lambda: tmp_path)
    monkeypatch.setattr(runner, "load_config", lambda: SimpleNamespace(seg_voxel_um=0.25))
    return tmp_path


def test_driver_rejects_existing_output_directory(mock_preflight):
    out = mock_preflight / "runs/boundary_audit"
    out.mkdir()
    with pytest.raises(FileExistsError):
        runner.main(["formal"])
    assert not list(out.iterdir())


def test_driver_hash_mismatch_precedes_output_creation(mock_preflight, monkeypatch):
    monkeypatch.setattr(runner, "sha256_file", lambda path: "bad hash")
    with pytest.raises(ValueError, match="SHA-256"):
        runner.main(["formal"])
    assert not (mock_preflight / "runs/boundary_audit").exists()


def test_driver_rejects_formal_input_without_102_unique_frames(mock_preflight, monkeypatch):
    paths = [mock_preflight / path for path in runner.INPUT_SHA256]
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("embryo,frame,stage\nSample04,8,4–11\n", encoding="utf-8")
    monkeypatch.setattr(runner, "INPUT_SHA256", {
        path: runner.sha256_file(mock_preflight / path) for path in runner.INPUT_SHA256
    })
    with pytest.raises(ValueError, match="102"):
        runner.main(["formal"])
    assert not (mock_preflight / "runs/boundary_audit").exists()


def test_development_summary_has_no_conclusion(tmp_path):
    summary = tmp_path / "summary.md"
    runner.write_summary(summary, [
        "## 边界判定", "建议采用 E。", "这八个候选在指定帧上均未达标。",
    ], a_description=["边界描述"], b_description=["Sample04 体积描述"], development=True)
    content = summary.read_text(encoding="utf-8")
    assert content.splitlines()[0] == "开发运行，不出结论"
    assert "建议采用" not in content
    assert "未达标" not in content
    assert "Sample04 体积描述" in content
