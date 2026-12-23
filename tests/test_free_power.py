"""Synthetic tests for the static free-boundary task."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from embryo4d.geometry import free_power as free, power
from scripts import run_static_free_boundary as runner


def test_one_site_can_leave_points_empty():
    np.testing.assert_array_equal(
        free.assign_free([[0.5, 0, 0], [1.5, 0, 0]], [[0, 0, 0]], [1]), [0, -1]
    )


def test_positive_cost_cannot_win_a_tie_across_zero():
    assert free.assign_free([[0, 0, 0]], [[1, 0, 0], [-1, 0, 0]], [1 - 4e-10, 1 + 4e-10])[0] == 1


def test_exact_zero_belongs_to_a_site():
    assert free.assign_free([[1, 0, 0]], [[0, 0, 0]], [1])[0] == 0


def test_first_label_wins_near_tie_of_two_negative_costs():
    assert free.assign_free([[0, 0, 0]], [[1, 0, 0], [-1, 0, 0]], [2, 2 + 5e-10])[0] == 0


def test_tie_can_require_a_site_outside_both_tree_candidates():
    assert free.assign_free([[0, 0, 0]], [[1, 0, 0], [-1, 0, 0], [0, 1, 0]], [2, 2 + 4e-10, 2 + 8e-10])[0] == 0


def test_without_empty_points_agrees_with_power_assign():
    rng = np.random.default_rng(44)
    points, sites = rng.normal(size=(500, 3)), rng.normal(size=(5, 3))
    weights = 150 + rng.uniform(size=5)
    np.testing.assert_array_equal(free.assign_free(points, sites, weights), power.assign(points, sites, weights))


@pytest.fixture
def box():
    return 0.5 * (np.indices((25, 13, 13)).reshape(3, -1).T - (12, 6, 6))


def test_free_power_converges_with_offgrid_sites(box):
    sites = np.array([[-3, 0, 0], [3, 0, 0]]) + (0.11, 0.17, 0.23)
    w, assigned, diag = free.free_power(box, sites, [100, 100], 0.125)
    assert diag["status"] == "converged" and diag["iterations"] == 3
    assert np.all((np.bincount(assigned[assigned >= 0]) >= 99) & (np.bincount(assigned[assigned >= 0]) <= 101))
    assert (assigned == -1).any() and (w > 0).all()


def test_free_power_grid_discontinuity_can_block_convergence(box):
    _, assigned, diag = free.free_power(box, [[-3, 0, 0], [3, 0, 0]], [100, 100], 0.125)
    assert diag["status"] == "not_converged" and diag["iterations"] == 300
    np.testing.assert_array_equal(np.bincount(assigned[assigned >= 0]), [93, 93])


def test_infeasible_has_no_weights_or_assignment():
    w, assigned, diag = free.free_power([[0, 0, 0]], [[0, 0, 0]], [2], 0.125)
    assert w is None and assigned is None and diag["status"] == "infeasible"
    assert all(np.isnan(value) for key, value in diag.items() if key != "status")


def test_free_power_rejects_invalid_inputs():
    points, sites = [[0, 0, 0], [1, 0, 0]], [[0, 0, 0], [1, 0, 0]]
    for target in ([1.2, 1], [0, 1], [np.nan, 1]):
        with pytest.raises(ValueError):
            free.free_power(points, sites, target, 0.125)
    with pytest.raises(ValueError):
        free.free_power(points, [[0, 0, 0]] * 2, [1, 1], 0.125)
    with pytest.raises(ValueError):
        free.free_power(points, sites, [1, 1], 0.125, w0=[1])
    with pytest.raises(ValueError):
        free.free_power(points, sites, [1, 1], 0.125, w0=[1, np.nan])


@pytest.fixture
def axial():
    return np.vstack((np.zeros((1, 3)), np.eye(3) * 0.5, -np.eye(3) * 0.5))


def test_axial_example_returns_consistent_terminal_assignment(axial):
    w, assigned, diag = free.free_power(axial, [[0, 0, 0]], [2], 0.125)
    assert diag["status"] == "not_converged" and diag["iterations"] == 300
    np.testing.assert_array_equal(assigned, free.assign_free(axial, [[0, 0, 0]], w))
    assert np.count_nonzero(assigned == 0) in (0, 1, 7)


def test_one_iteration_returns_initial_weights_without_an_update(axial):
    w, _, diag = free.free_power(axial, [[0, 0, 0]], [2], 0.125, max_iter=1)
    assert w[0] == pytest.approx(np.cbrt(3 * 2 * 0.125 / (4 * np.pi)) ** 2)
    assert diag["iterations"] == 1
    start = np.array([0.13])
    free.free_power(axial, [[0, 0, 0]], [2], 0.125, max_iter=3, w0=start)
    np.testing.assert_array_equal(start, [0.13])


def test_never_substitutes_the_best_iteration_for_the_terminal_one(axial):
    _, assigned, diag = free.free_power(axial, [[0, 0, 0]], [2], 0.125, max_iter=299)
    assert np.count_nonzero(assigned == 0) == 7
    assert diag["err_last"] == 2.5 and diag["err_min"] == 0.5


def test_recursive_targets_round_half_up_with_a_minimum_of_one():
    plan = SimpleNamespace(cell_names=tuple("ABCD"), mother=(None,) * 4)
    np.testing.assert_array_equal(
        free.recursive_targets(plan, dict(zip("ABCD", [803.9, 804, 4, 3], strict=True))), [100, 101, 1, 1]
    )


def test_recursive_targets_split_the_mother_by_child_name_in_plan_order():
    plan = SimpleNamespace(cell_names=("Mb", "Ma"), mother=("M", "M"))
    np.testing.assert_array_equal(free.recursive_targets(plan, {"M": 72}), [4, 5])
    np.testing.assert_array_equal(free.recursive_targets(plan, {"M": 8}), [1, 1])


def test_recursive_targets_give_a_single_surviving_child_the_whole_target():
    plan = SimpleNamespace(cell_names=("Ma",), mother=("M",))
    np.testing.assert_array_equal(free.recursive_targets(plan, {"M": 56, "absent": 400}), [7])


def test_recursive_targets_reject_missing_or_nonfinite_required_names():
    plan = SimpleNamespace(cell_names=("A", "Ma"), mother=(None, "M"))
    for prediction in ({"A": 10, "Ma": 20}, {"M": 18}, {"A": 10, "M": np.nan}):
        with pytest.raises(ValueError):
            free.recursive_targets(plan, prediction)


def test_frame_scores_use_full_grid_and_score_only_two_child_mothers():
    grid = np.zeros((6, 6, 6), dtype=int)
    pred = np.zeros_like(grid)
    shell = np.ones_like(grid, dtype=bool)
    grid[1, 1, 0:3] = 3
    grid[2, 1, 0:3] = 11
    grid[3, 1, 0:2] = 19
    grid[4, 1, 0] = 9
    shell[1, 1, 2] = False
    pred[1, 1, 0:2] = 3
    pred[1, 2, 0] = 3
    pred[2, 1, 0] = 21
    pred[2, 1, 1] = 22
    pred[2, 2, 0] = 22
    pred[3, 1, 0] = 23
    pred[4, 1, 0] = 9
    plan = SimpleNamespace(
        labels=np.array([3, 9, 21, 22, 23]), cell_names=("A", "B", "Ma", "Mb", "Na"),
        is_common=np.array([True, True, False, False, False]), mother=(None, None, "M", "M", "N"),
        targets=np.ones(5, dtype=int),
    )
    n_empty = int(shell.sum() - np.count_nonzero(pred))
    summary, cells, lag = free.frame_scores(grid, pred, shell, plan, [3, 1, 2, 2, 1], {"M": 11, "N": 19}, n_empty)
    cells = cells.set_index("cell")
    assert cells.loc["A", "dice"] == pytest.approx(4 / 6)
    assert cells.loc["B", "dice"] == 1
    assert cells.loc["A", "target"] == 3
    assert summary["over_frac"] == pytest.approx(2 / 8)
    assert summary["miss_frac"] == 3 / 9
    assert summary["miss_outside"] + summary["miss_inside"] == pytest.approx(summary["miss_frac"])
    assert summary["empty_frac"] == n_empty / shell.sum()
    assert cells.loc[["Ma", "Mb", "Na"], ["dice", "true_points"]].isna().all().all()
    assert cells.loc[["Ma", "Mb", "Na"], "frag"].notna().all()
    assert [row["mother"] for row in lag] == ["M"]
    assert lag[0]["dice"] == pytest.approx(4 / 6)


def test_fragment_fraction_uses_six_neighbors_and_handles_empty_regions():
    pred = np.zeros((5, 5, 5), dtype=int)
    pred[1, 1, :3] = 4
    pred[4, 4, 4] = 4
    assert free.fragment_fraction(pred, 4) == 0.25
    assert np.isnan(free.fragment_fraction(pred, 3))
    pred[0, 0, 0] = pred[1, 1, 1] = 2
    assert free.fragment_fraction(pred, 2) == 0.5


def test_verdict_uses_the_fixed_denominators_and_only_converged_scores():
    frames = pd.DataFrame(
        [("c1", stage, "converged", score) for stage, count, score in
         zip(free.JUDGED, (10, 17, 17), (0.86, 0.90, 0.85), strict=True) for _ in range(count)],
        columns=["condition", "stage", "status", "dice_med"],
    )
    assert free.verdict(frames)["go"]
    mixed = frames.copy()
    mixed.loc[:9, "dice_med"] = [0.85] * 5 + [0.89] * 4 + [0.99]
    mixed.loc[9, "status"] = "not_converged"
    result = free.verdict(mixed)
    assert result["stage_dice"][free.JUDGED[0]] == 0.85
    assert not result["go"] and not result["converged_all"] and result["dice_ok"]
    assert result["failure_counts"]["not_converged"] == 1
    assert not free.verdict(frames.assign(dice_med=0.849))["go"]
    frames.loc[0, "status"] = "infeasible"
    assert free.verdict(frames)["failure_counts"]["infeasible"] == 1
    assert not free.verdict(frames)["go"]
    frames.loc[frames["stage"].eq(free.JUDGED[0]), "status"] = "invalid_input"
    assert not free.verdict(frames)["dice_ok"]
    with pytest.raises(ValueError):
        free.verdict(frames.iloc[1:])


def test_time_band_uses_the_higher_percentile_band_and_requires_all_times():
    for seconds, band in [
        ([5.0] * 17, 1), ([5.0] * 14 + [5.01] * 3, 2), ([30.] * 17, 2),
        ([30.01] * 17, 3), ([4] * 14 + [31] * 3, 3),
    ]:
        assert free.time_band(seconds)["band"] == band
    missing = free.time_band([1.] * 16 + [np.nan])
    assert np.isnan(missing["band"]) and missing["n_missing"] == 1 and missing["n_valid"] == 16


def test_warm_init_inherits_scales_only_births_and_resets_missing_sites():
    names, targets = ["A", "B", "C"], [100, 50, 50]
    prev = {"A": (21, 100), "M": (16, 100)}
    w, stats = free.warm_init(prev, names, targets, {"B": "M", "C": "M"}, {"B"})
    assert w[0] == 21 and w[1] == pytest.approx(16 * 0.5 ** (2 / 3))
    cold, cstats = free.warm_init(None, names, targets, {}, set())
    np.testing.assert_allclose(cold, np.cbrt(3 * np.array(targets) * 0.125 / (4 * np.pi)) ** 2)
    assert w[2] == cold[2]
    assert stats == {"cold_start": False, "n_inherited": 1, "n_scaled": 1, "n_reset": 1}
    assert cstats == {"cold_start": True, "n_inherited": 0, "n_scaled": 0, "n_reset": 0}


def test_paired_differences_exclude_failed_and_diagnostic_rows():
    rows = []
    for i, (s1, s2, d2, score) in enumerate([
        ("converged", "converged", False, .9), ("converged", "converged", False, .8),
        ("converged", "converged", False, .7), ("converged", "not_converged", True, .9),
        ("converged", "converged", True, .9), ("invalid_input", "converged", False, .9),
    ]):
        for c, status, diag, value in [("c1", s1, False, .8), ("c2", s2, d2, score),
                                        ("c3", "infeasible", False, np.nan)]:
            rows.append(("Sample04", i, free.JUDGED[0], c, status, diag, value))
    frames = pd.DataFrame(rows, columns=["embryo", "frame", "stage", "condition", "status", "diag_only", "dice_med"])
    pairs = free.paired_differences(frames).set_index("condition")
    assert pairs.loc["c2", ["n_expected", "n_valid", "n_failed", "diff_med", "n_pos", "n_zero", "n_neg"]].tolist() == [
        6, 3, 3, 0, 1, 1, 1,
    ]
    assert pairs.loc["c3", "n_valid"] == 0 and np.isnan(pairs.loc["c3", "diff_med"])


def test_heat_cold_pairs_require_inheritance_and_two_successes():
    main = pd.DataFrame([
        ("A", 1, "c1", "converged", 8), ("A", 2, "c1", "converged", 2),
        ("A", 3, "c1", "invalid_input", np.nan), ("A", 4, "c1", "converged", 2),
        ("A", 5, "c2", "converged", 2),
    ], columns=["embryo", "frame", "condition", "status", "seconds"])
    replay = pd.DataFrame([
        ("A", 1, "converged", 2, 1, 1), ("A", 2, "converged", 1, 0, 1),
        ("A", 3, "converged", 1, 1, 0), ("A", 4, "not_converged", 1, 1, 0),
        ("A", 5, "converged", 1, 1, 0),
    ], columns=["embryo", "frame", "status", "seconds", "n_inherited", "n_scaled"])
    ratios = runner.heat_cold_pairs(main, replay)
    assert ratios[["frame", "ratio"]].values.tolist() == [[1, 0.25]]


@pytest.fixture
def preflight(tmp_path, monkeypatch):
    (tmp_path / "runs").mkdir()
    monkeypatch.setattr(runner, "find_repo_root", lambda: tmp_path)
    for name in runner.THREAD_ENV:
        monkeypatch.setenv(name, "1")
    return tmp_path


def test_dev_driver_runs_six_conditions_and_isolates_frame_failures(preflight, monkeypatch):
    root = preflight
    monkeypatch.setattr(runner, "verify_inputs", lambda _: dict(runner.INPUT_SHA256))
    monkeypatch.setattr(runner, "run_identity", lambda _: ("synthetic", {}))
    monkeypatch.setattr(runner, "load_config", lambda: SimpleNamespace(seg_voxel_um=.25, dataset_g_dir=root))
    transform = {"frame_t0": 1, "rotation_seg_to_body": np.eye(3), "origin_um": np.zeros(3)}
    monkeypatch.setattr(runner, "load_transforms", lambda _: {"Sample04": transform})
    stages = [*free.JUDGED, "50–99", "100–199", "200–350"]
    fixed = pd.DataFrame([("Sample04", f, s) for f, s in zip(range(2, 8), stages, strict=True)],
                         columns=["embryo", "frame", "stage"])
    monkeypatch.setattr(runner, "read_fixed_frames", lambda *_: fixed)
    monkeypatch.setattr(runner, "read_replay_frames", lambda *_: {"Sample04": list(range(1, 11))})
    grid = np.zeros((6, 6, 6), dtype=np.int32)
    grid[1:3, 1:5, 1:5] = 3
    grid[3:5, 1:5, 1:5] = 9
    raw = grid.repeat(2, 0).repeat(2, 1).repeat(2, 2)
    masks = runner.build_shells(raw)
    (root / runner.SHELL_PATH).parent.mkdir()
    pd.DataFrame([("Sample04", k, int(v.sum())) for k, v in masks.items()],
                 columns=["embryo", "shell", "shell_points"]).to_csv(root / runner.SHELL_PATH, index=False)
    monkeypatch.setattr(runner, "list_segcell_files", lambda *_: dict.fromkeys(range(1, 11), "synthetic"))
    monkeypatch.setattr(runner, "read_segcell_labels", lambda _: raw)
    monkeypatch.setattr(runner, "read_name_dictionary", lambda _: {3: "A", 9: "B"})
    positions = []
    for frame in range(1, 11):
        for name, x in (("A", .67), ("B", 1.62)):
            positions.append(("Sample04", frame, name, x, 1.21, 1.33))
    cols = ["embryo", "frame", "cell", "ap", "lr", "dv"]
    nuclei = pd.DataFrame(positions, columns=cols)
    centroids = nuclei.copy()
    centroids.loc[centroids.frame.eq(3), "ap"] = 1
    (root / "data/derived").mkdir(parents=True)
    nuclei.loc[nuclei.frame.ne(4)].to_csv(root / runner.TRAJECTORY_PATH, index=False)
    centroids.to_csv(root / runner.CENTROID_PATH, index=False)
    pd.DataFrame([("Sample04", "AbsentParent", "Left", "Right", 6)],
                 columns=["embryo", "mother", "daughter_1", "daughter_2", "birth_frame"]).to_csv(
                     root / runner.EVENT_PATH, index=False
                 )
    pd.DataFrame([(e, f, n, 264 if n == "A" else 248) for e, f, n, *_ in positions
                  if not (f == 5 and n == "B")],
                 columns=["embryo", "frame", "cell", "v_pred_vox"]).to_csv(root / runner.PRED_PATH, index=False)

    runner.main(["dev"])
    out = root / "runs/l2b_static_dev"
    frames = pd.read_csv(out / "frames.csv").set_index(["frame", "condition"])
    cells = pd.read_csv(out / "cells.csv")
    replay = pd.read_csv(out / "replay.csv").set_index("frame")
    assert len(frames) == 36 and len(replay) == 10
    assert np.isnan(frames.loc[(2, "c6"), "err_min"]) and frames.loc[(2, "c6"), "n_empty_points"] == 0
    assert np.isfinite(frames.loc[(2, "c6"), "scale"])
    assert frames.loc[(2, ["c1", "c2", "c3", "c4", "c5"]), "scale"].isna().all()
    assert cells.set_index(["frame", "condition", "cell"]).loc[(2, "c1", "A"), "target"] == 32
    assert cells.set_index(["frame", "condition", "cell"]).loc[(2, "c3", "A"), "target"] == 33
    by_condition = cells.groupby(["frame", "condition"]).target.sum()
    for key, total in by_condition.items():
        assert total == frames.loc[key, "target_sum"]
    for condition in ("c1", "c3", "c5", "c6"):
        assert frames.loc[(3, condition), "status"] == "invalid_input"
        assert np.isnan(frames.loc[(3, condition), "seconds"])
    assert np.isfinite(frames.loc[(3, "c2"), "seconds"])
    assert frames.loc[4, "status"].eq("no_common_cells").all() and frames.loc[4, "seconds"].isna().all()
    assert frames.loc[5].status.eq("invalid_input").to_dict() == {
        c: c in ("c3", "c4") for c in free.CONDITIONS
    }
    assert replay.loc[6, "is_birth"]
    small_shell = np.ones((3, 1, 1), dtype=bool)
    np.testing.assert_array_equal(runner.prediction_grid(small_shell, [3, 9], [-1, 1, 0]).ravel(), [0, 9, 3])
    contents = (out / "summary.md").read_text(encoding="utf-8")
    assert contents.splitlines()[0] == "开发运行，不出结论"
    assert "进入动力学设计" not in contents and "不定档" not in contents and "属第" not in contents


def test_driver_guards_outputs_hashes_threads_and_shell_counts(preflight, monkeypatch):
    root = preflight
    out = root / "runs/l2b_static"
    out.mkdir()
    with pytest.raises(FileExistsError):
        runner.main(["formal"])
    assert not list(out.iterdir())
    out.rmdir()
    monkeypatch.setattr(runner, "sha256_file", lambda _: "wrong")
    with pytest.raises(ValueError, match="SHA-256"):
        runner.main(["formal"])
    assert not out.exists()
    monkeypatch.setenv(runner.THREAD_ENV[0], "2")
    with pytest.raises(ValueError, match=runner.THREAD_ENV[0]):
        runner.main(["formal"])
    assert not out.exists()
    raw = np.ones((6, 6, 6), dtype=np.int32)
    masks = runner.build_shells(raw)
    with pytest.raises(ValueError, match="F2"):
        runner.check_shell_counts("Sample04", masks, {("Sample04", "F2"): -1, ("Sample04", "CH2"): 27})
