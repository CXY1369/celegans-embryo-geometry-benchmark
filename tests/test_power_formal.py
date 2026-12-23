"""Test the fixed formal protocol with synthetic inputs only."""

from importlib import import_module
from itertools import combinations
from pathlib import Path
import runpy

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_array_equal

from embryo4d.geometry import power

ROOT = Path(__file__).resolve().parents[1]
H = 0.5


@pytest.fixture
def formal():
    return import_module("embryo4d.geometry.power_formal")


@pytest.fixture
def runner():
    return runpy.run_path(str(ROOT / "scripts/run_l2a_formal.py"))


@pytest.mark.parametrize(("counts", "total", "expected"), [
    ([3, 3, 4], 20, [6, 6, 8]),
    ([1, 1, 100], 3, [1, 1, 1]),
    ([1, 1, 100], 5, [1, 1, 3]),
    ([1, 1, 1], 4, [2, 1, 1]),
    ([1, 1, 4, 4], 5, [1, 1, 1, 2]),
])
def test_scaled_targets_exact_and_ties(formal, counts, total, expected):
    assert_array_equal(formal.scaled_targets(counts, total), expected)


@pytest.mark.parametrize(("counts", "total"), [([], 1), ([1, 2], 1)])
def test_scaled_targets_rejects_infeasible_input(formal, counts, total):
    with pytest.raises(ValueError):
        formal.scaled_targets(counts, total)


def test_scaled_targets_conserves_points(formal):
    rng = np.random.default_rng(20261214)
    for size in range(1, 30):
        for _ in range(10):
            total = int(rng.integers(size, 10_000))
            counts = rng.integers(1, 10_000, size=size)
            scaled = formal.scaled_targets(counts, total)
            assert np.issubdtype(scaled.dtype, np.integer)
            assert scaled.sum() == total
            assert (scaled >= 1).all()


def test_site_plan_orders_labels_and_splits_mother(formal):
    names = {4: "A", 2: "B", 7: "M", 9: "unused"}
    nuclei = {name: np.array([i, 0, 0]) for i, name in enumerate(("A", "B", "Ma", "Mp", "X"))}
    plan = formal.site_plan({4: 10, 2: 8, 7: 7}, names, nuclei, nuclei, {"M": ("Mp", "Ma")}, 12)
    assert list(plan.labels) == [2, 4, 12, 13]
    assert list(plan.cell_names) == ["B", "A", "Ma", "Mp"]
    assert list(plan.is_common) == [True, True, False, False]
    assert list(plan.mother) == [None, None, "M", "M"]
    assert list(plan.targets) == [8, 10, 4, 3]
    assert list(plan.dropped) == ["X"]
    assert len(plan.absent) == 0


@pytest.mark.parametrize(("mother_count", "absent_labels"), [
    (7, [4]), (1, [4, 13]), (0, [4, 12, 13]),
])
def test_site_plan_records_stride_absences(formal, mother_count, absent_labels):
    nuclei = {name: np.zeros(3) for name in ("A", "B", "Ma", "Mp")}
    plan = formal.site_plan(
        {4: 0, 2: 8, 7: mother_count}, {4: "A", 2: "B", 7: "M"}, nuclei, nuclei,
        {"M": ("Mp", "Ma")}, 12,
    )
    assert [row["label"] for row in plan.absent] == absent_labels
    assert all(row["reason"] == "absent_after_stride" for row in plan.absent)
    assert np.all(plan.targets > 0)


@pytest.mark.parametrize(("names", "daughters"), [
    ({1: "A", 2: "M"}, {"M": ("A", "Ma")}),
    ({2: "M"}, {"M": ("Ma", "Ma")}),
    ({2: "M", 3: "Q"}, {"M": ("Ma", "Mp"), "Q": ("Ma", "X")}),
])
def test_site_plan_rejects_conflicting_children(formal, names, daughters):
    nuclei = {name: np.zeros(3) for name in ("A", "Ma", "Mp", "X")}
    with pytest.raises(ValueError):
        formal.site_plan(dict.fromkeys(names, 7), names, nuclei, nuclei, daughters, 5)


def test_filled_domain_includes_outer_ring_of_gap(formal):
    grid = np.zeros((14, 10, 10), dtype=np.int32)
    grid[2:6, 3:7, 3:7] = 1
    grid[7:11, 3:7, 3:7] = 2
    domain = formal.filled_domain(grid)
    expected = grid > 0
    expected[6, 2:8, 2:8] = True
    assert domain.dtype == bool
    assert_array_equal(domain, expected)
    assert domain.sum() == 164
    assert (domain & (grid == 0)).sum() == 36
    assert not domain[1, 3, 3]


def ball():
    xyz = np.moveaxis(np.indices((41, 41, 41)) - 20, 0, -1) * H
    return xyz, np.sum(xyz ** 2, axis=-1) <= 81


def plane(normal, offset, clip=False):
    xyz, mask = ball()
    if clip:
        mask &= xyz[..., 1] > 0
    grid = np.where(mask, 1 + (xyz @ normal > offset), 0)
    sites = {1: (offset - 1) * normal, 2: (offset + 1) * normal}
    return grid, sites


def axis_links(grid):
    return [
        np.count_nonzero((a[:-1] == 1) & (a[1:] == 2))
        for a in (np.moveaxis(grid, axis, 0) for axis in range(3))
    ]


def test_planar_contact_full_oblique_and_axis_aligned(formal):
    grid, sites = plane(np.ones(3) / np.sqrt(3), 2.3)
    links, area = formal.planar_contact_areas(grid, sites, np.eye(3), [1, 2], H)[1, 2]
    continuous = np.pi * (81 - 2.3 ** 2)
    assert axis_links(grid) == [534, 534, 534]
    assert links == 1602
    assert 0.95 <= area / continuous <= 1
    assert links * H ** 2 / continuous > 1.6
    grid, sites = plane(np.array([1, 0, 0]), 2.3)
    links, area = formal.planar_contact_areas(grid, sites, np.eye(3), [1, 2], H)[1, 2]
    assert area == links * H ** 2


def rotation_z():
    a = np.pi / 6
    return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])


@pytest.mark.parametrize(("normal", "denominator"), [([1, 0, 0], 1), ([.6, .8, 0], 1.4)])
def test_planar_contact_transforms_body_to_grid(formal, normal, denominator):
    grid, sites = plane(np.asarray(normal), 2.3)
    rotation = rotation_z()
    body = {label: pos @ rotation.T for label, pos in sites.items()}
    links, area = formal.planar_contact_areas(grid, body, rotation, [1, 2], H)[1, 2]
    assert area == pytest.approx(links * H ** 2 / denominator)


def test_planar_contact_clipped_strict_positive_y(formal):
    grid, sites = plane(np.array([1, 0, 0]), 0, clip=True)
    links, area = formal.planar_contact_areas(grid, sites, np.eye(3), [1, 2], H)[1, 2]
    assert axis_links(grid) == [485, 0, 0]
    assert links == 485
    assert area == 121.25


def test_planar_contact_three_wedges_counts_each_axis_and_pair(formal):
    x, y = np.indices((5, 5)) - 2
    wedge = np.where((x >= 0) & (abs(y) <= np.sqrt(3) * x), 1, np.where(y >= 0, 2, 3))
    grid = np.repeat(wedge[:, :, None], 2, axis=2)
    sites = {1: [1, 0, 0], 2: [-.5, np.sqrt(3) / 2, 0], 3: [-.5, -np.sqrt(3) / 2, 0]}
    expected = [{(1, 2): 6, (1, 3): 4}, {(1, 2): 4, (1, 3): 4, (2, 3): 4}, {}]
    for axis, counts in enumerate(expected):
        lines = np.moveaxis(grid, axis, 0)
        actual = dict.fromkeys(combinations(sites, 2), 0)
        for a, b in zip(lines[:-1].flat, lines[1:].flat, strict=True):
            pair_grid = np.array([a, b]).reshape((2, 1, 1))
            for pair, (links, _) in formal.planar_contact_areas(pair_grid, sites, np.eye(3), sites, H).items():
                actual[pair] += links
        assert {pair: n for pair, n in actual.items() if n} == counts
    actual = formal.planar_contact_areas(grid, sites, np.eye(3), sites, H)
    assert {pair: n for pair, (n, _) in actual.items()} == {(1, 2): 10, (1, 3): 8, (2, 3): 4}


def test_planar_contact_records_known_alias_across_thin_middle_cell(formal):
    sites = np.array([[0, 0, 0], [H / 2, 0, 0], [H, 0, 0]])
    labels = power.assign(sites[[0, 2]], sites, np.zeros(3)).reshape(2, 1, 1) + 1
    contacts = formal.planar_contact_areas(labels, dict(enumerate(sites, 1)), np.eye(3), [1, 2, 3], H)
    assert contacts == {(1, 3): (1, H ** 2)}


def test_planar_contact_half_grid_translation(formal):
    normal = np.ones(3) / np.sqrt(3)
    grid, sites = plane(normal, 2.55)
    links, area = formal.planar_contact_areas(grid, sites, np.eye(3), [1, 2], H)[1, 2]
    baseline, base_sites = plane(normal, 2.3)
    base_area = formal.planar_contact_areas(baseline, base_sites, np.eye(3), [1, 2], H)[1, 2][1]
    assert axis_links(grid) == [530, 530, 530]
    assert links == 1590
    assert abs(area / (np.pi * (81 - 2.55 ** 2)) - base_area / (np.pi * (81 - 2.3 ** 2))) < .03


def test_grid_coordinate_inverse_rounding_and_bounds(formal):
    indices = np.array([[1, 2, 3], [0, 0, 0]])
    for h in (.25, .5):
        origin, rotation = np.array([3, 4, 5]), rotation_z()
        points = formal.grid_points_body(indices, rotation, origin, h)
        assert all(formal.site_grid_index(site, rotation, origin, (5, 5, 5), h) == tuple(idx)
                   for idx, site in zip(indices, points, strict=True))
        tie, outside = formal.grid_points_body(np.array([[2.5, 1, 1], [4.1, 0, 0]]), rotation, origin, h)
        assert formal.site_grid_index(tie, rotation, origin, (5, 5, 5), h) == (2, 1, 1)
        assert formal.site_grid_index(outside, rotation, origin, (5, 5, 5), h) is None


def test_restricted_dice_ignores_predictions_outside_evaluation_mask(formal):
    true = np.array([[[1, 1, 2, 0]]])
    predicted = true.copy()
    mask = true > 0
    assert formal.restricted_dice(true, predicted, [1], mask).dice.iloc[0] == 1
    predicted[0, 0, 3] = 1
    assert formal.restricted_dice(true, predicted, [1], mask).dice.iloc[0] == 1
    predicted[0, 0, 2] = 1
    assert formal.restricted_dice(true, predicted, [1], mask).dice.iloc[0] == pytest.approx(.8)


def test_shape_scalars(formal, record_property):
    volume, area, psi = formal.shape_scalars(np.ones((1, 1, 1), dtype=bool), H)
    assert volume == H ** 3
    assert area == pytest.approx(np.sqrt(3) * H ** 2)
    assert psi > 1
    assert formal.shape_scalars(np.ones((32, 16, 16)), H)[2] < formal.shape_scalars(np.ones((16, 16, 16)), H)[2]
    volume, area, psi = formal.shape_scalars(np.zeros((2, 2, 2)), H)
    assert volume == area == 0
    assert np.isnan(psi)
    xyz, _ = ball()
    record_property("radius_8_um_sphericity", formal.shape_scalars(np.sum(xyz ** 2, axis=-1) <= 64, H)[2])


def test_pair_set_scores_missing_and_zero_denominators(formal):
    true, pred = {("a", "b"), ("a", "c")}, {("a", "b"), ("b", "c")}
    score = formal.pair_set_scores(true, pred)
    assert score == dict(precision=.5, recall=.5, f1=.5, jaccard=1/3, n_true=2, n_pred=2, n_shared=1)
    empty = formal.pair_set_scores(set(), set())
    assert all(np.isnan(empty[key]) for key in ("precision", "recall", "f1", "jaccard"))
    assert [empty[key] for key in ("n_true", "n_pred", "n_shared")] == [0, 0, 0]
    for a, b in [(true, set()), (set(), pred)]:
        score = formal.pair_set_scores(a, b)
        assert score["f1"] == score["jaccard"] == 0


def test_summary_and_pairing_isolate_domains_and_stride(runner):
    frames, cells = [], []
    for domain in ("A0", "A1"):
        for stride in (2, 1):
            for i, condition in enumerate(power.CONDITIONS):
                valid = not (domain == "A0" and stride == 2 and condition == "cen_pow")
                keys = dict(embryo="Test", frame=4, stage="4–11", n_dropped=0, domain=domain,
                            stride=stride, condition=condition)
                score = .1 * (stride + i * (2 if domain == "A1" else 1))
                frames.append(dict(**keys, converged=valid, f1=score, dice_med=score))
                cells.append(dict(**keys, label=1, dice=score))
    cells, frames = pd.DataFrame(cells), pd.DataFrame(frames)
    paired = runner["pair_conditions"](cells, frames).set_index("domain")
    assert list(paired.index) == ["A0", "A1"]
    assert np.isnan(paired.loc["A0", "dice_Y"])
    assert np.isnan(paired.loc["A0", "f1_D"])
    assert paired.loc["A0", "dice_X"] == pytest.approx(.1)
    assert paired.loc["A0", "f1_W"] == pytest.approx(.2)
    assert paired.loc["A1", "dice_Y"] == pytest.approx(.2)
    summary = runner["stage_conditions"](frames, ["dice_med"])
    all_frames = summary[(summary.group == "全部") & (summary.condition == "cen_pow")].set_index("domain")
    assert all_frames.loc["A0", "dice_med"] == "NA (0/1)"
    assert all_frames.loc["A1", "dice_med"].endswith("(1/1)")


def test_coverage_hash_mismatch_exits(runner, tmp_path):
    coverage = tmp_path / "coverage.csv"
    coverage.write_text("embryo,frame,stage,pass_10\nSample04,8,4–11,True\n")
    with pytest.raises(SystemExit, match="SHA-256"):
        runner["validate_coverage"](coverage)


def test_coverage_table_mismatch_exits_after_the_hash_check(runner, tmp_path, monkeypatch):
    from hashlib import sha256

    coverage = tmp_path / "coverage.csv"
    coverage.write_text("embryo,frame,stage,pass_10\nSample04,9,4–11,True\n")
    validate = runner["validate_coverage"]
    monkeypatch.setitem(validate.__globals__, "COVERAGE_SHA256", sha256(coverage.read_bytes()).hexdigest())
    with pytest.raises(SystemExit, match="帧表"):
        validate(coverage)


@pytest.mark.parametrize(("argv", "message"), [
    (["--out", "runs/l2a_formal", "--frames", "Sample04:26,Sample04:118"], "正式"),
    (["--out", "runs/l2a_formal_dev", "--frames", "Sample04:26"], "开发"),
    (["--out", "runs/l2a_formal_dev"], "开发"),
    (["--out", "runs/l2a_formal"], "已存在"),
    (["--out", "runs/l2a_formal_dev", "--frames", "Sample04:26,Sample04:118"], "已存在"),
])
def test_cli_rejects_frames_and_existing_directory(runner, tmp_path, capsys, argv, message):
    (tmp_path / argv[1]).mkdir(parents=True)
    with pytest.raises(SystemExit) as exc:
        runner["parse_run"](argv, tmp_path)
    assert exc.value.code == 2
    assert message in capsys.readouterr().err


def test_contact_reference_stage_keeps_peer_selection_and_drop_group(runner):
    refs = pd.DataFrame([{
        "stage": "4–11", "group": group, "n_dropped": 0, "excluded_fg_frac": 0,
        "n_common": 6, "j_pred_med": value,
    } for group, value in [("all_16", .5), ("closest_3", .8)]])
    result = runner["stage_contact_reference"](refs, ["j_pred_med"])
    assert set(result.group) == {"全部", "无丢弃核"}
    assert set(result.reference_group) == {"all_16", "closest_3"}
    assert len(result) == 4


def test_synthetic_frame_writes_all_three_domains_and_sensitivity(runner, formal, tmp_path):
    from zipfile import ZipFile
    from embryo4d.audit.seg_facts import StatPairs, neighbor_pairs

    grid = np.ones((8, 6, 6), dtype=np.int32)
    grid[3] = 0
    grid[4:] = 2
    names = {1: "A", 2: "B"}
    nuclei = {"A": np.array([.25, .5, .5]), "B": np.array([1.25, .5, .5])}
    stat = StatPairs(pd.DataFrame({"cell1": ["A"], "cell2": ["B"], "26": [.5]}))
    key = dict(embryo="Synthetic", frame=26, stage="4–11")
    ellipsoid = dict(center_body_um=[1, 1, 1], axes_body=np.eye(3), semi_axes_um=[4, 4, 4])
    transform = dict(rotation_seg_to_body=np.eye(3), origin_um=np.zeros(3))
    args = (key, (nuclei, nuclei), names, {}, stat, neighbor_pairs(grid)["adj18"], transform, ellipsoid)
    filled = formal.filled_domain(grid)
    coarse, c, coarse_truth = runner["measure_grid"](grid, filled, 2, *args)
    fine, f, fine_truth = runner["measure_grid"](grid, filled, 1, *args)
    assert len(coarse["frames"]) == 12
    assert all(row["metrics_complete"] for row in coarse["frames"] + fine["frames"])
    assert len(coarse["cells"]) == 24
    assert len(fine["cells"]) == 2
    assert all(row["f1"] == 1 for row in coarse["frames"])
    assert runner["stride_metrics"](coarse_truth, fine_truth, c, f)["n_common_both"] == 2
    columns = runner["COLUMNS"]
    for name, schema in columns.items():
        pd.DataFrame(columns=schema).to_csv(tmp_path / f"{name}.csv", index=False)
    batch = {name: coarse[name] + fine[name] for name in columns}
    runner["write_batch"](tmp_path, batch)
    with ZipFile(tmp_path / "weights.npz", mode="x") as archive:
        runner["write_weights"](archive, c, "Synthetic", 26, 2)
        runner["write_weights"](archive, f, "Synthetic", 26, 1)
    with np.load(tmp_path / "weights.npz", allow_pickle=False) as archive:
        assert len(archive.files) == 52
        assert_array_equal(archive["Synthetic_026_A1_nuc_pow_s1_names"], ["A", "B"])
    assert len(pd.read_csv(tmp_path / "contact_pairs.csv")) == 13


def test_error_conditions_still_count_in_contact_stage_denominator(runner, formal):
    from embryo4d.audit.seg_facts import StatPairs, neighbor_pairs

    grid = np.ones((8, 6, 6), dtype=np.int32)
    grid[4:] = 2
    names = {1: "A", 2: "B"}
    centroids = {"A": np.array([.25, .5, .5]), "B": np.array([1.25, .5, .5])}
    nuclei = dict.fromkeys(centroids, centroids["A"])
    stat = StatPairs(pd.DataFrame({"cell1": ["A"], "cell2": ["B"], "26": [.5]}))
    key = dict(embryo="Synthetic", frame=26, stage="4–11")
    ellipsoid = dict(center_body_um=[1, 1, 1], axes_body=np.eye(3), semi_axes_um=[4, 4, 4])
    transform = dict(rotation_seg_to_body=np.eye(3), origin_um=np.zeros(3))
    batch, _, _ = runner["measure_grid"](grid, formal.filled_domain(grid), 2, key, (nuclei, centroids),
                                          names, {}, stat, neighbor_pairs(grid)["adj18"], transform, ellipsoid)
    assert len(batch["frames"]) == 12
    assert len(batch["contacts"]) == 60
    stages = runner["stage_values"](pd.DataFrame(batch["contacts"]), ["domain", "condition", "line"],
                                    ["f1"], "converged")
    error = stages.loc[(stages.domain == "A0") & (stages.condition == "nuc_pow") & (stages.line == "a")]
    assert set(error.f1) == {"NA (0/1)"}
    rows = pd.DataFrame(batch["contact_pairs"])
    error_pairs = rows.loc[(rows.domain == "A0") & (rows.condition == "nuc_pow")]
    assert len(error_pairs) == 1
    assert error_pairs.links.isna().all()


def test_read_positions_with_trajectory_column_order(runner, tmp_path):
    path = tmp_path / "trajectories.csv"
    path.write_text(
        "embryo,cell,frame,t_min,ap,lr,dv,cd_x\n"
        "Sample04,ABa,26,23.5,1.25,-2.5,3.75,11\n"
        "Sample04,ABp,27,24.9,4.5,-5.25,6.75,12\n",
        encoding="utf-8",
    )

    positions = runner["read_positions"](path, {"Sample04": (26,)})

    assert set(positions) == {("Sample04", 26)}
    assert set(positions["Sample04", 26]) == {"ABa"}
    assert_array_equal(positions["Sample04", 26]["ABa"], [1.25, -2.5, 3.75])
