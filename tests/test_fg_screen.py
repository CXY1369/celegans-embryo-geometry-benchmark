"""Synthetic regression tests for the foreground screen and its input gates."""

from hashlib import sha256
import json
from math import exp, pi, sqrt
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest


from embryo4d.geometry import fg_screen as fg
from scripts import run_fg_screen as runner


def test_site_radii():
    expected = (3 * 100 * 0.125 / (4 * pi)) ** (1 / 3)
    radii = fg.site_radii([100, 800])
    assert radii[0] == pytest.approx(expected, rel=1e-12)
    assert radii[1] == pytest.approx(2 * expected, rel=1e-12)


def test_gaussian_single_site():
    sigma = (3 * 100 * 0.125 / (4 * pi)) ** (1 / 3) / sqrt(5)
    score = fg.gaussian_score([[0, 0, 0], [sigma, 0, 0]], [[0, 0, 0]], [100])
    assert score[0] == 1.0
    assert score[1] == pytest.approx(exp(-0.5))


def test_gaussian_two_sites():
    points = np.array([[1, 1, 0], [2, 0, 1], [4, 1, 0]])
    sites = [[0, 0, 0], [3, 0, 1]]
    expected = [
        sum(exp(-sum((x - z) ** 2 for x, z in zip(point, site)) / (2 * sigma**2))
            for site, sigma in zip(sites, [(3 * t * 0.125 / (4 * pi)) ** (1/3) / sqrt(5)
                                          for t in (100, 800)]))
        for point in points
    ]
    actual = fg.gaussian_score(points, sites, [100, 800])
    assert actual.dtype == np.float64
    np.testing.assert_allclose(actual, expected, rtol=1e-14, atol=0)


def test_select_top_k_ties_use_flat_index():
    for k, expected in [(1, [3]), (2, [3, 7]), (3, [3, 7, 10])]:
        np.testing.assert_array_equal(fg.select_top_k([1, 2, 2, 0], [10, 7, 3, 1], k), expected)


def test_select_top_k_distinguishes_adjacent_floats():
    np.testing.assert_array_equal(fg.select_top_k([2., np.nextafter(2., 0.)], [9, 1], 1), [9])


def test_select_top_k_limits():
    with pytest.raises(ValueError):
        fg.select_top_k([1], [9], 2)
    assert fg.select_top_k([1], [9], 0).size == 0


def test_fg_dice():
    assert fg.fg_dice(8, 9, 10) == 16 / 19
    assert np.isnan(fg.fg_dice(0, 0, 0))


def test_capacity():
    assert fg.capacity(9, 10, 8, 12) == {"g_minus_k": 1, "u_k": 16 / 19, "a_over_g": 0.8}
    assert np.isnan(fg.capacity(13, 10, 8, 12)["u_k"])
    assert np.isnan(fg.capacity(9, 0, 0, 12)["a_over_g"])


def test_check_capacity():
    with pytest.raises(RuntimeError, match="实现错误"):
        fg.check_capacity(9, 9, 8)
    fg.check_capacity(8, 9, 8)


@pytest.fixture
def distance_masks():
    f0 = np.zeros((5, 5, 5), dtype=bool)
    f0[1:4, 1:4, 1:4] = True
    return f0, np.ones_like(f0)


def test_signed_distance_fill(distance_masks):
    f0, f2 = distance_masks
    flats = np.flatnonzero(f0)
    np.testing.assert_array_equal(fg.signed_distance_fill(f0, f2, 27), flats)
    np.testing.assert_array_equal(fg.signed_distance_fill(f0, f2, 28), np.r_[6, flats])
    f2[0, 1, 1] = False
    np.testing.assert_array_equal(fg.signed_distance_fill(f0, f2, 28), np.r_[7, flats])


def test_signed_distance_fill_does_not_crop_f0(distance_masks):
    f0, f2 = distance_masks
    f2[3, 2, 2] = False
    np.testing.assert_array_equal(fg.signed_distance_fill(f0, f2, 1), [62])


def test_cell_coverage():
    grid = np.array([1] * 4 + [2] * 6 + [3]).reshape(11, 1, 1)
    mask = np.array([True] * 7 + [False] * 3 + [True]).reshape(grid.shape)
    assert fg.cell_coverage(grid, mask, [1, 2, 99]) == pytest.approx(
        {"cov_med": .75, "cov_p10": .55, "cov_min": .5}
    )


def test_component_stats_uses_six_neighbors():
    for other in [(0, 1, 1), (1, 1, 1)]:
        mask = np.zeros((3, 3, 3), dtype=bool)
        mask[0, 0, 0] = mask[other] = True
        assert fg.component_stats(mask) == {"n_components": 2, "largest_frac": .5}
    mask.fill(False)
    mask[:, 0, 0] = True
    assert fg.component_stats(mask) == {"n_components": 1, "largest_frac": 1.0}


def test_sites_outside_includes_lag_and_out_of_grid():
    mask = np.zeros((3, 3, 3), dtype=bool)
    mask[2, 0, 1] = True
    origin = np.array([.5, 0, 0])
    sites = [[.5, 0, .5], [0, .5, 0], [2, 0, 0]]
    assert fg.sites_outside(sites, np.eye(3), origin, mask.shape, mask) == 2


def test_frame_status_single_error():
    plan = SimpleNamespace(is_common=np.array([True]))
    no_common = SimpleNamespace(is_common=np.array([False]))
    site = [[0, 0, 0]]
    cases = [
        (None, site, [1], 1, 1, 2, "invalid_input"),
        (no_common, site, [1], 1, 1, 2, "no_common_cells"),
        (plan, [None], [1], 1, 1, 2, "invalid_input"),
        (plan, [[0, np.nan, 0]], [1], 1, 1, 2, "invalid_input"),
        (plan, site, [0], 1, 0, 2, "invalid_input"),
        (plan, site, [1], 0, 1, 2, "invalid_input"),
        (plan, site, [3], 1, 3, 2, "infeasible"),
        (plan, site, [1], 1, 1, 2, None),
    ]
    for *args, expected in cases:
        assert fg.frame_status(*args) == expected


def test_frame_status_precedence():
    plan = SimpleNamespace(is_common=np.array([True]))
    no_common = SimpleNamespace(is_common=np.array([False]))
    assert fg.frame_status(plan, [None], [3], 1, 3, 2) == "invalid_input"
    assert fg.frame_status(no_common, [[0, 0, 0]], [3], 1, 3, 2) == "no_common_cells"


@pytest.fixture
def measure():
    grid = np.array([1, 1, 2, 0]).reshape(4, 1, 1)
    # Keep a genuine 3-D grid for the distance transform and cell diagnostics.
    f2 = np.ones_like(grid, dtype=bool)
    f0 = grid == 1
    idx = np.argwhere(f2)
    rotation, origin = np.eye(3), np.zeros(3)
    plan = SimpleNamespace(
        labels=np.array([1]), cell_names=("A",), is_common=np.array([True]),
        targets=np.array([2]), centroid_sites=([0, 0, 0],),
    )

    def run(current_plan=plan):
        return runner.measure_frame(grid, current_plan, f0, f2, np.flatnonzero(f2), idx * .5,
                                    rotation, origin)
    return run, plan


def test_frame_nan_score_continues_and_k_is_not_backfilled(measure, monkeypatch):
    run, _ = measure
    with monkeypatch.context() as patch:
        patch.setattr(fg, "gaussian_score", lambda *args: np.array([np.nan] * 4))
        failed, _, selection = run()
        assert failed["status"] == "invalid_input" and selection is None
    row, _, selection = run()
    assert row["status"] == "valid"
    assert row["g"] == 3 and row["K"] == len(selection) == 2
    assert row["n_inter"] <= 2


def test_seen_frames_deduplicates_each_table_and_union():
    a = pd.DataFrame({"embryo": ["Sample04"] * 3, "frame": [1, 1, 2], "unused": range(3)})
    b = pd.DataFrame({"embryo": ["Sample04", "Sample05", "Sample05"], "frame": [2, 2, 2]})
    assert fg.seen_frames([a, b]) == {("Sample04", 1), ("Sample04", 2), ("Sample05", 2)}


def test_build_frame_list_filters_and_selects_lower_median():
    stage = "4–11"
    coverage = pd.DataFrame({
        "embryo": ["Sample04"] * 6, "frame": [4, 5, 6, 9, 12, 13],
        "stage": [stage, stage, "50+", stage, stage, stage], "pass_10": [True, False] + [True] * 4,
    })
    for start in (2, 6):
        selected, counts = fg.build_frame_list(
            coverage, {"Sample04": start, "Sample05": 2}, {("Sample04", 15), ("Sample05", 10)}
        )
        assert selected.to_dict("records") == [
            dict(embryo="Sample04", stage=stage, frame=9, n_candidates=2),
        ]
        assert counts == {"4–11": 2, "12–23": 0, "24–49": 0}


def roster(counts):
    return pd.DataFrame(
        [(f"Sample{i + 4:02}", stage, j + 10) for j, (stage, count) in enumerate(
            zip(("4–11", "12–23", "24–49"), counts)
        ) for i in range(count)], columns=["embryo", "stage", "frame"]
    )


def test_list_status_minimum_embryos_by_stage():
    assert fg.list_status(roster((9, 16, 16))) == "停：4–11 只有 9 胚"
    assert fg.list_status(roster((10, 16, 16))) is None
    assert fg.list_status(roster((10, 15, 16))) == "停：12–23 只有 15 胚"
    assert fg.list_status(roster((10, 16, 15))) == "停：24–49 只有 15 胚"


def test_same_list_checks_unique_triples():
    expected = roster((2, 2, 2))
    assert fg.same_list(expected, expected.iloc[::-1])
    assert not fg.same_list(expected, pd.concat([expected, expected.iloc[[0]]]))
    changed = expected.copy()
    changed.loc[0, "frame"] += 1
    assert not fg.same_list(expected, changed)


def test_verdict_uses_all_frames_and_unrounded_medians():
    expected = roster((17, 17, 17))
    frames = expected.assign(status="valid", d_fg=.95)
    frames.loc[0, "d_fg"] = .10
    result = fg.verdict(frames, expected)
    assert result["passed"] and result["stage_dfg"]["4–11"] == .95
    stage = frames["stage"].eq("12–23")
    frames.loc[stage, "d_fg"] = .940
    assert fg.verdict(frames, expected)["passed"]
    frames.loc[stage, "d_fg"] = .9399999999
    assert not fg.verdict(frames, expected)["passed"]
    frames.loc[stage, "d_fg"] = .95
    frames.loc[0, ["status", "d_fg"]] = ["invalid_input", np.nan]
    result = fg.verdict(frames, expected)
    assert not result["passed"] and result["failure_counts"] == {"invalid_input": 1}
    frames.loc[stage, ["status", "d_fg"]] = ["infeasible", np.nan]
    result = fg.verdict(frames, expected)
    assert not result["passed"] and np.isnan(result["stage_dfg"]["12–23"])
    with pytest.raises(ValueError):
        fg.verdict(pd.concat([frames.iloc[[1]], frames.iloc[1:]]), expected)
    frames.loc[1, "d_fg"] = np.nan
    with pytest.raises(ValueError):
        fg.verdict(frames, expected)


def test_paired_differences_filters_and_takes_median_of_differences():
    frames = roster((5, 0, 0)).assign(
        status=["valid"] * 4 + ["invalid_input"],
        d_fg=[.25, .5, .875, .75, np.nan],
        r1_status=["converged"] * 3 + ["not_converged", "converged"],
        d_r1=[.25, .125, 1, .5, .2],
        r2_status="valid", d_r2=.5, f0_status="valid", d_f0=.5,
    )
    pairs = fg.paired_differences(frames).set_index(["stage", "ref"])
    r1, r2, f0 = (pairs.loc[("4–11", ref)] for ref in ("R1", "R2", "F0"))
    assert r1["n_list"] == 5 and r1["n_pairs"] == 3 and r1["n_ref_failed"] == 1
    assert r1["diff_med"] == 0
    assert tuple(r1[["n_pos", "n_zero", "n_neg"]]) == (1, 1, 1)
    assert r2["n_pairs"] == f0["n_pairs"] == 4
    assert np.isnan(pairs.loc[("12–23", "R1"), "diff_med"])


def test_references_survive_main_failures(measure):
    run, plan = measure
    row, _, _ = run(SimpleNamespace(**(vars(plan) | {"centroid_sites": (None,)})))
    assert row["status"] == "invalid_input" and row["r1_status"] == "no_input"
    assert row["r2_status"] == "valid" and np.isfinite(row["d_r2"])
    row, _, _ = run(None)
    assert row["r2_status"] == "no_k" and row["f0_status"] == "valid"
    row, _, _ = run(SimpleNamespace(**(vars(plan) | {"targets": np.array([5])})))
    assert row["r1_status"] == row["r2_status"] == "infeasible"
    assert np.isnan(row["u_k"])


def test_handoff_round_trip_keys_dtypes_and_hash(tmp_path):
    plan = SimpleNamespace(
        labels=[2, 10, 11, 12], cell_names=("AB", "Z1", "Z2", "A1"),
        mother=(None, "Z", "Z", "A"), is_common=[True, False, False, False], targets=[2, 1, 1, 1],
    )
    sites = [[0., 0., 0.], [1., 1., 0.], [1., 2., 1.], [3., 1., 2.]]
    path = tmp_path / "handoff.npz"
    digest = fg.save_handoff(path, [0, 1, 2, 4, 6], (3, 3, 3), plan, {"Z": 5, "A": 9}, sites)
    expected = {
        "flat_idx": np.array([0, 1, 2, 4, 6], dtype=np.int64),
        "grid_shape": np.array([3, 3, 3], dtype=np.int64),
        "labels": np.array([2, 10, 11, 12], dtype=np.int64),
        "cell_names": np.array(["AB", "Z1", "Z2", "A1"], dtype=np.str_),
        "mother": np.array(["", "Z", "Z", "A"], dtype=np.str_),
        "is_common": np.array([1, 0, 0, 0], dtype=bool),
        "targets": np.array([2, 1, 1, 1], dtype=np.int64),
        "site_um": np.array([[0, 0, 0], [1, 1, 0], [1, 2, 1], [3, 1, 2]], dtype=np.float64),
        "lag_mother": np.array(["A", "Z"], dtype=np.str_),
        "lag_label": np.array([9, 5], dtype=np.int64),
        "K": np.array(5, dtype=np.int64),
    }
    assert digest == sha256(path.read_bytes()).hexdigest()
    with np.load(path, allow_pickle=False) as arrays:
        assert set(arrays.files) == expected.keys()
        for key, value in expected.items():
            assert arrays[key].dtype == value.dtype
            np.testing.assert_array_equal(arrays[key], value)
    assert fg.load_handoff(path)["K"] == 5

    common = SimpleNamespace(labels=[2], cell_names=("AB",), mother=(None,), is_common=[True], targets=[2])
    empty_lag = tmp_path / "empty_lag.npz"
    fg.save_handoff(empty_lag, [0, 1], (3, 3, 3), common, {}, [sites[0]])
    arrays = fg.load_handoff(empty_lag)
    for key, dtype in [("lag_mother", np.dtype("U1")), ("lag_label", np.dtype(np.int64))]:
        assert arrays[key].shape == (0,) and arrays[key].dtype == dtype


@pytest.fixture
def fake_run(tmp_path, monkeypatch):
    expected = roster((17, 17, 17))
    dev_frames = [("Sample04", f) for f in (8, 18, 34, 63, 94, 117)] + [("Sample06", 71)]
    embryos = expected["embryo"].unique()
    root, dataset = tmp_path / "repo", tmp_path / "dataset"
    manifest_path = root / "configs/fg_screen_inputs_sha256.csv"
    coverage_path = root / "runs/r2_facts/coverage.csv"
    manifest_rows = []
    trace = []
    path_objects = {}
    segments = {}
    list_paths = set()
    mode = None

    def add(role, relative, contents, embryo="", frame="", stage="", *, base=root):
        path = base / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(contents, encoding="utf-8")
        manifest_rows.append(dict(role=role, embryo=embryo, frame=frame, stage=stage, path=relative,
                                  sha256=sha256(path.read_bytes()).hexdigest()))
        return path

    def write_manifest():
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(manifest_rows).to_csv(manifest_path, index=False)
        monkeypatch.setattr(runner, "INPUT_TABLE_SHA256", sha256(manifest_path.read_bytes()).hexdigest())

    add("table", "runs/boundary_audit/shells.csv",
        pd.DataFrame({"embryo": embryos, "shell": "F2", "shell_points": 27}).to_csv(index=False))
    coverage = pd.concat([
        expected.assign(pass_10=True),
        pd.DataFrame(dev_frames, columns=["embryo", "frame"]).assign(stage="4–11", pass_10=False),
    ], ignore_index=True)
    add("table", "runs/r2_facts/coverage.csv", coverage.to_csv(index=False))
    for i, folder in enumerate(("l2a_trial", "l2a_trial_dev", "l2a_formal", "l2a_formal_dev",
                                "l2b_static", "l2b_static_dev")):
        frames = [("Sample04", 200 + j) for j in range(i * 20, min((i + 1) * 20, 115))]
        add("table", f"runs/{folder}/frames.csv",
            pd.DataFrame(frames + frames[:1], columns=["embryo", "frame"]).to_csv(index=False))
    requests = list(expected[["embryo", "frame"]].itertuples(index=False, name=None)) + dev_frames
    positions = pd.DataFrame(
        [(embryo, frame, "A", .5, .5, .5) for embryo, frame in requests
         if (embryo, frame) not in {("Sample04", 8), ("Sample04", 10)}],
        columns=["embryo", "frame", "cell", "ap", "lr", "dv"],
    )
    for path in ("data/derived/trajectories.csv", "data/derived/seg_centroids.csv"):
        add("table", path, positions.to_csv(index=False))
    add("table", "data/derived/events.csv", "embryo,mother,daughter_1,daughter_2,birth_frame\n")
    names = add("dict", "name_dictionary.csv", "1,A\n2,B\n", base=dataset)
    for embryo in embryos:
        transform = dict(frame_t0=1, rotation_seg_to_body=np.eye(3).tolist(), origin_um=[0, 0, 0])
        add("transform", f"data/derived/transforms/{embryo}.json", json.dumps(transform), embryo)

    def segment(role, embryo, frame, stage=""):
        relative = f"{embryo}/SegCell/{embryo}_{frame:03d}_segCell.nii.gz"
        path = add(role, relative, f"synthetic {role}", embryo, frame, stage, base=dataset)
        raw = np.zeros((5, 5, 5), dtype=np.int32)
        raw[2, 2, 2] = 1
        if role != "start":
            raw[0, 0, 0] = 2
        segments[path] = raw
        if role == "list":
            list_paths.add(path)

    for embryo in embryos:
        segment("start", embryo, 1)
    for row in expected.itertuples(index=False):
        segment("list", row.embryo, row.frame, row.stage)
    for embryo, frame in dev_frames:
        segment("dev", embryo, frame)
    write_manifest()

    def log(event, path):
        if mode == "dev" and path in list_paths:
            pytest.fail(f"dev {event} accessed a role=list path: {path}")
        trace.append((event, path))

    def checked_hash(path):
        log("hash", path)
        path_objects[path] = path
        return sha256(path.read_bytes()).hexdigest()

    def decode(path):
        log("decode", path)
        assert path_objects.get(path) is path
        return segments[path]

    def read_names(path):
        log("names", path)
        assert path_objects.get(path) is path
        return {1: "A", 2: "B"}

    def run(run_mode):
        nonlocal mode
        mode = run_mode
        trace.clear()
        path_objects.clear()
        return runner.main([run_mode])

    monkeypatch.setattr(runner, "find_repo_root", lambda: root)
    monkeypatch.setattr(runner, "load_config", lambda: SimpleNamespace(dataset_g_dir=dataset, seg_voxel_um=.25))
    monkeypatch.setattr(runner, "sha256_file", checked_hash)
    monkeypatch.setattr(runner, "read_segcell_labels", decode)
    monkeypatch.setattr(runner, "read_name_dictionary", read_names)
    monkeypatch.setattr(runner, "run_identity", lambda _: ("synthetic", {}))
    monkeypatch.setattr(runner, "EXPECTED_CANDIDATES", {"4–11": 17, "12–23": 17, "24–49": 17})
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        monkeypatch.setenv(name, "1")
    return SimpleNamespace(run=run, trace=trace, segments=segments, expected=expected,
                           root=root, manifest=manifest_path, coverage=coverage_path,
                           rows=manifest_rows, write_manifest=write_manifest, names=names,
                           formal=root / "runs/fg_screen", dev=root / "runs/fg_screen_dev")


def segment_events(fixture):
    return [(event, path) for event, path in fixture.trace if path in fixture.segments]


def test_dev_gate_and_output_stay_off_role_list(fake_run, monkeypatch):
    f = fake_run
    with monkeypatch.context() as patch:
        patch.delenv("VECLIB_MAXIMUM_THREADS")
        assert f.run("dev") == 2 and not f.dev.exists()
        assert not f.trace
    names = f.names.read_bytes()
    f.names.write_bytes(b"wrong")
    assert f.run("dev") == 2 and not f.dev.exists()
    assert not segment_events(f)
    f.names.write_bytes(names)

    assert f.run("dev") == 0
    assert (f.dev / "handoff/manifest.csv").is_file()
    summary = (f.dev / "summary.md").read_text(encoding="utf-8")
    assert summary.splitlines()[0] == "开发运行，不出结论"
    assert "可以做第二步" not in summary and "不过，转方向 D，原因" not in summary
    frames = pd.read_csv(f.dev / "frames.csv")
    assert len(frames) == 7
    assert frames.loc[frames["frame"].eq(8), "status"].item() == "no_common_cells"
    assert len([path for event, path in segment_events(f) if event == "decode"]) == 9


def test_formal_preflight_exit_codes(fake_run):
    f = fake_run
    f.formal.mkdir()
    assert f.run("formal") == 2 and not f.trace
    f.formal.rmdir()

    contents = f.manifest.read_bytes()
    f.manifest.write_bytes(contents + b"\n")
    assert f.run("formal") == 2 and not f.formal.exists()
    assert f.trace == [("hash", f.manifest)]
    f.manifest.write_bytes(contents)

    contents = f.coverage.read_bytes()
    f.coverage.write_bytes(contents + b"\n")
    assert f.run("formal") == 2 and not f.formal.exists() and not segment_events(f)
    coverage = pd.read_csv(f.coverage)
    coverage_row = next(row for row in f.rows if row["path"].endswith("/coverage.csv"))
    coverage.loc[coverage["stage"].eq("4–11"), "pass_10"] = False
    coverage.to_csv(f.coverage, index=False)
    coverage_row["sha256"] = sha256(f.coverage.read_bytes()).hexdigest()
    f.write_manifest()
    assert f.run("formal") == 3 and not f.formal.exists() and not segment_events(f)

    f.coverage.write_bytes(contents)
    coverage_row["sha256"] = sha256(contents).hexdigest()
    list_row = next(row for row in f.rows if row["role"] == "list")
    list_row["frame"] += 1
    f.write_manifest()
    assert f.run("formal") == 4 and not f.formal.exists() and not segment_events(f)

    list_row["frame"] -= 1
    list_row["sha256"] = "0" * 64
    f.write_manifest()
    assert f.run("formal") == 5 and not f.formal.exists()
    accesses = segment_events(f)
    assert accesses and all(event == "hash" for event, _ in accesses)


def test_formal_writes_and_rechecks_roster_before_decode(fake_run, monkeypatch):
    f = fake_run
    mkdir, write_csv, read_csv = Path.mkdir, pd.DataFrame.to_csv, pd.read_csv
    roster_path = f.formal / "frames_list.csv"
    corrupt = True

    def tracked_mkdir(path, *args, **kwargs):
        if path == f.formal:
            f.trace.append(("mkdir", path))
        return mkdir(path, *args, **kwargs)

    def tracked_write(frame, path=None, *args, **kwargs):
        result = write_csv(frame, path, *args, **kwargs)
        if path == roster_path:
            f.trace.append(("write_roster", path))
            if corrupt:
                tampered = frame.copy()
                tampered.loc[tampered.index[0], "frame"] = 999
                write_csv(tampered, path, index=False)
        return result

    def tracked_read(path, *args, **kwargs):
        if path == roster_path:
            f.trace.append(("read_roster", path))
        return read_csv(path, *args, **kwargs)

    monkeypatch.setattr(Path, "mkdir", tracked_mkdir)
    monkeypatch.setattr(pd.DataFrame, "to_csv", tracked_write)
    monkeypatch.setattr(pd, "read_csv", tracked_read)
    assert f.run("formal") == 6
    assert not any(event == "decode" for event, _ in f.trace)
    assert not (f.formal / "summary.md").exists()

    # The retry uses a fresh synthetic destination.
    f.formal.rename(f.root / "runs/failed-fixture")
    corrupt = False
    assert f.run("formal") == 0
    events = [event for event, _ in f.trace]
    assert max(i for i, (event, path) in enumerate(f.trace) if event == "hash" and path in f.segments) < (
        events.index("mkdir")
    )
    assert events.index("mkdir") < events.index("write_roster") < events.index("read_roster") < events.index("decode")
    written = pd.read_csv(roster_path)
    assert fg.same_list(written, f.expected)
    frames = pd.read_csv(f.formal / "frames.csv")
    assert len(frames) == len(written) and fg.same_list(frames, written)
    failed = frames.loc[frames["status"].ne("valid")]
    assert len(failed) == 1 and failed["d_f0"].notna().all()
    handoffs = pd.read_csv(f.formal / "handoff/manifest.csv")
    assert len(handoffs) == frames["status"].eq("valid").sum()
    for row in handoffs.itertuples(index=False):
        path = f.formal / "handoff" / Path(row.file).name
        assert sha256(path.read_bytes()).hexdigest() == row.sha256
