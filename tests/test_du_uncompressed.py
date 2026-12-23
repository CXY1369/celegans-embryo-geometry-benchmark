from hashlib import sha256
from pathlib import Path
import json

import numpy as np
import pandas as pd
import pytest

from embryo4d.eval.constants import STAGES_MIN, make_sample_seeds
from embryo4d.external import du_uncompressed as u


def write_track(root, embryo, rows):
    path = root / "extracted" / f"{embryo}.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(("\t".join(u.HEADER) + "\r\n" + "".join(
        "\t".join(map(str, row)) + "\r\n" for row in rows
    )).encode())


def test_u1_sealed_root_and_token(tmp_path, monkeypatch):
    a, b = tmp_path / "a", tmp_path / "b"
    embryo = u.EVAL[0]
    write_track(a, embryo, [(1, "ABa", 1, 2, 3)])
    with pytest.raises(u.SealedDataError):
        u.read_coordinates(embryo, root=a)
    with pytest.raises(u.SealedDataError):
        u.read_coordinates(embryo, root=a, access=u.Access(a, a / "marker"))
    token = u.open_once("digest", marker_path=a / "marker", root=a)
    assert len(u.read_coordinates(embryo, root=a, access=token)[0]) == 1
    with pytest.raises(u.SealedDataError):
        u.read_coordinates(embryo, root=b, access=token)
    monkeypatch.setattr(u, "RAW_DIR", b)
    with pytest.raises(u.SealedDataError):
        u.open_once("digest", marker_path=tmp_path / "elsewhere", root=b)


def test_u2_names_ignore_nonnumeric_coordinates(tmp_path):
    write_track(tmp_path, u.EVAL[0], [(1, "ABa", "opaque", "bad", "bad")])
    assert u.read_names(u.EVAL[0], root=tmp_path).iloc[0].tolist() == [u.EVAL[0], 1, "ABa"]


def test_u3_marker_is_exclusive(tmp_path):
    marker = tmp_path / "marker"
    u.open_once("first", marker_path=marker, root=tmp_path)
    with pytest.raises(FileExistsError):
        u.open_once("second", marker_path=marker, root=tmp_path)
    assert json.loads(marker.read_text())["lock_sha256"] == "first"


def test_u4_raw_layer_integer_and_scaled_coordinates(tmp_path):
    e = u.OPEN[0]
    write_track(tmp_path, e, [(1, "ABa", 2, 3, 30), (2, "ABp", 5, 6, 22)])
    data, z = u.read_coordinates(e, root=tmp_path)
    assert list(z.itertuples(index=False, name=None)) == [(e, 1, "ABa", 30), (e, 2, "ABp", 22)]
    assert pd.api.types.is_integer_dtype(z.raw_z)
    np.testing.assert_allclose(data[["seg_x", "seg_y", "seg_z"]], np.array([[2, 3, 30], [5, 6, 22]]) * u.VOXEL_UM)


def raise_error(error):
    def fail(*args, **kwargs):
        raise error
    return fail


@pytest.mark.parametrize("failure,expected", [
    ("none", "合格"), ("axis", "无法定轴"), ("chirality", "手性不合格"),
    ("stage", "阶段覆盖不合格"), ("file", "技术异常"), ("unexpected_step", "技术异常"),
])
def test_u5_eligibility_classification(tmp_path, monkeypatch, failure, expected):
    embryo = u.OPEN[0]
    write_track(tmp_path, embryo, [(1, "ABa", "bad" if failure == "file" else 1, 2, 3)])
    axes = u.DuAxes(embryo, 1, [1], np.eye(3), pd.DataFrame())
    missing = ValueError("stage 200: nearest frame exceeds tolerance")
    monkeypatch.setattr(u, "axes_from_coordinates", {
        "axis": raise_error(u.AxisGeometryError("zero_norm")),
        "unexpected_step": raise_error(missing),
    }.get(failure, lambda *_: axes))
    monkeypatch.setattr(u, "chirality_pairs", lambda _: {
        "passed": failure != "chirality", "aba_frame": 2, "aba_diff": 1.,
        "abp_frame": 2, "abp_diff": 2.,
    })
    monkeypatch.setattr(u, "select_eval_frames", raise_error(missing) if failure == "stage" else lambda _: None)
    row, actual, z = u.check_eligibility(embryo, root=tmp_path, access=None)
    assert row["result"] == expected
    assert (actual is axes) == (failure == "none")
    if actual is not None:
        assert z.raw_z.tolist() == [3]


def test_u10_registered_seed_table():
    table = u.seed_table()
    expected = [
        (e, b, i, s)
        for nn, e in enumerate(u.EVAL, 3)
        for b in (10, 11, 12, 13)
        for i, s in enumerate(make_sample_seeds(20261212, nn, b, 16))
    ]
    assert list(table.itertuples(index=False, name=None)) == expected
    assert table.seed.nunique() == len(table) == 512


def score_rows():
    for i, e in enumerate(u.EVAL):
        for b in u.BLOCKS:
            for arm in u.ARMS:
                increment = (i + (b - 10) * 2) / 1024
                local = {s: (increment + s // 10 / 1024) * (arm == u.ARMS[1]) for s in STAGES_MIN}
                yield {"embryo": e, "block": b, "generator": arm, "p3_local_by_stage": local,
                       "p3_full_by_stage": {s: 2*v for s, v in local.items()}}


def test_u11_summary_estimates():
    from scipy.stats import t

    summary = u.summarize(list(score_rows()))
    local = summary["local"]
    expected = np.arange(8) / 1024 + 13.5 / 1024
    assert list(local["by_embryo"].values()) == pytest.approx(expected)
    assert list(local["block_means"].values()) == pytest.approx(np.array([14., 16., 18., 20.]) / 1024)
    assert local["mean_diff"] == pytest.approx(17 / 1024)
    assert summary["full"]["mean_diff"] == pytest.approx(34 / 1024)
    assert local["sign_flip_fraction"] == 1.
    assert local["t_upper"] == pytest.approx(expected.mean() + t.ppf(.95, 7) * expected.std(ddof=1) / np.sqrt(8))
    assert list(local["windows"].values()) == pytest.approx(np.array([9., 13.5, 21.5]) / 1024)


@pytest.mark.parametrize("mean,n_lower,blocks,status", [
    (0., 7, [-1, -1, -1, 3], "不过"), (-.002, 7, [-1, -1, -1, 0], "过关"),
    (-.0019, 7, [-1, -1, -1, 0], "中间"), (-.002, 6, [-1, -1, -1, 0], "中间"),
    (-.002, 7, [-1, -1, 0, 1], "中间"),
])
def test_u12_decide(mean, n_lower, blocks, status):
    assert u.decide(mean, n_lower, blocks) == status


@pytest.fixture
def invocation(tmp_path, monkeypatch):
    root = tmp_path / "data"
    base = tmp_path / "confirmation"
    base.mkdir()
    monkeypatch.setattr(u, "verify_lock", lambda *a, **k: {})
    monkeypatch.setattr(u, "check_eligibility", lambda embryo, **k: (
        {"embryo": embryo, "result": "合格"}, object(), None
    ))
    return dict(lock_path=tmp_path / "lock.json", lock_sha256="digest",
                run_dir=tmp_path / "run", root=root, base_dir=base)


def test_u13_eligibility_priority(monkeypatch, invocation):
    for technical in [True, False]:
        inv = {**invocation, "base_dir": invocation["base_dir"] / str(technical),
               "run_dir": invocation["run_dir"] / str(technical)}
        inv["base_dir"].mkdir()
        inv["run_dir"].parent.mkdir(exist_ok=True)

        def eligibility(embryo, **kwargs):
            result = "合格"
            if embryo == u.EVAL[-1]:
                result = "技术异常" if technical else "无法定轴"
            if embryo == u.EVAL[-2]:
                result = "无法定轴"
            return {"embryo": embryo, "result": result}, object(), None

        monkeypatch.setattr(u, "check_eligibility", eligibility)
        monkeypatch.setattr(u, "run_fold", lambda *a, **k: pytest.fail("fit before eligibility"))
        status = "不可计算" if technical else "不完整（n < 7）"
        assert u.execute(**inv)["status"] == status
        assert not (inv["run_dir"] / "summary.json").exists()


@pytest.mark.parametrize("failure", ["template", "held_angle"])
def test_u14_second_layer_stops_after_failure(monkeypatch, invocation, failure):
    calls = []

    def fail(embryo, *args, **kwargs):
        calls.append(embryo)
        raise u.FoldFailure(failure, 20, "inestimable")

    monkeypatch.setattr(u, "run_fold", fail)
    assert u.execute(**invocation)["status"] == "不可计算"
    out = invocation["run_dir"]
    eligible = out / "eligibility.json"
    summary = json.loads((out / "summary.json").read_text())
    assert summary["n"] == 8
    assert summary["eligibility_sha256"] == sha256(eligible.read_bytes()).hexdigest()
    assert summary["folds"] == {}
    assert "local" not in summary and failure in str(summary["failure"])
    assert json.loads(eligible.read_text())["eligible"] == list(u.EVAL)
    assert calls == [u.EVAL[0]] and not (out / "report_only").exists()


def test_u15_existing_marker_never_reads_evaluation(monkeypatch, invocation):
    (invocation["base_dir"] / "UNSEALED.json").touch()
    monkeypatch.setattr(u, "check_eligibility", lambda e, **kw: (
        {"embryo": e, "result": "合格" if e in u.OPEN else pytest.fail("opened evaluation")},
        object(), None,
    ))
    with pytest.raises(FileExistsError):
        u.execute(**invocation)
    assert not invocation["run_dir"].exists()


def test_u16_open_preflight_failure(monkeypatch, invocation):
    monkeypatch.setattr(u, "check_eligibility", lambda e, **kw: (
        {"embryo": e, "result": "无法定轴"}, None, None,
    ))
    with pytest.raises(u.StartupFailure):
        u.execute(**invocation)
    assert not invocation["run_dir"].exists()
    assert not (invocation["base_dir"] / "UNSEALED.json").exists()


@pytest.mark.parametrize("exception,commits", [(ValueError("broken"), True), (KeyboardInterrupt(), False)])
def test_u18_interruption_before_summary(monkeypatch, invocation, exception, commits):
    monkeypatch.setattr(u, "run_fold", raise_error(exception))
    if commits:
        u.execute(**invocation)
    else:
        with pytest.raises(KeyboardInterrupt):
            u.execute(**invocation)
    out = invocation["run_dir"]
    assert (out / "summary.json").exists() == commits
    result = u.committed_status(out)
    assert result["status"] == "不可计算"
    assert result["source"] == ("summary" if commits else "none")


def tiny_structure():
    cells = ("ABa", "ABp", "EMS", "P2")
    return {k: pd.DataFrame([(1, 1, c) for c in cells], columns=["frame_t0", "frame", "cell"])
            for k in range(1, 11)}


def test_u21_rng_order():
    from embryo4d.external import du_uncompressed_synth as syn

    structure = tiny_structure()
    base = syn.BaseTable({c: [(0., np.zeros(3))] for c in structure[1].cell}, "")
    got = syn.make_dataset(91, base, structure)
    rng = np.random.default_rng(91)
    b = rng.normal(0, 2, (10, 4, 3))
    j, d = rng.uniform(-90, 90, 10), rng.uniform(-20, 20, 10)
    eps = rng.normal(0, .3, (10, 4, 3))
    np.testing.assert_array_equal(got.J, j)
    np.testing.assert_array_equal(got.D, d)
    for k, e in enumerate(u.ALL):
        expected = pd.DataFrame(b[k] + eps[k], index=sorted(structure[1].cell))
        actual = got.axes[e].traj_df.set_index("cell")[u.AXES_COLUMNS]
        np.testing.assert_array_equal(actual.to_numpy(), expected.to_numpy())
    noiseless = syn.make_dataset(91, base, structure, noise=False)
    np.testing.assert_array_equal(noiseless.J, j)
    np.testing.assert_array_equal(noiseless.D, d)


def test_u22_ancestral_base_fallback():
    from embryo4d.external import du_uncompressed_synth as syn

    ref = syn.BaseTable({c: [(0, np.array([x, 0., 0.]))] for c, x in
                         (("ABa", 1), ("ABp", 3), ("EMS", 20), ("P2", 40))}, "")
    assert ref.position("AB", 1)[0] == 2
    assert ref.position("P1", 1)[0] == 30
    assert ref.position("P0", 1)[0] == 16
    assert ref.position("ABal", 1)[0] == 1
    assert ref.counters == {"AB": 1, "P1": 1, "P0": 1, "mother": 1, "unrecognized": 0}


def test_u23_symmetric_kernel_square_root(monkeypatch):
    from scipy.linalg import sqrtm
    from embryo4d.external import du_uncompressed_synth as syn

    kernel = np.array([[1., .45], [.45, 1.]])
    z = np.array([1., 2.])
    expected = 2 * sqrtm(kernel) @ z
    np.testing.assert_allclose(syn.correlated_effect(kernel, z), expected)
    values, vectors = np.linalg.eigh(kernel)
    vectors[:, 1] *= -1
    monkeypatch.setattr(np.linalg, "eigh", lambda _: (values, vectors))
    np.testing.assert_allclose(syn.correlated_effect(kernel, z), expected)


def test_u24_cli_rejects_wrong_seed_and_timing_hides_scores(tmp_path, monkeypatch, capsys):
    from scripts import run_du_uncompressed as cli
    from embryo4d.external import du_uncompressed_synth as syn
    import re

    for args in (["check", "null", "--seed", "20269901"], ["timing", "--seed", str(u.NULL_SEEDS[0])]):
        with pytest.raises(SystemExit) as error:
            cli.main(args)
        assert error.value.code == 2
    monkeypatch.setattr(syn, "TIMING_PATH", tmp_path / "timing.json")
    monkeypatch.setattr(syn, "build_base_table", lambda **kw: None)
    monkeypatch.setattr(syn, "read_structure", lambda **kw: None)
    monkeypatch.setattr(syn, "make_dataset", lambda *a, **kw: None)
    monkeypatch.setattr(syn, "run_dataset", lambda *a, **kw: {
        "status": "中间", "statistics": {"local": {"mean_diff": -.1}}, "elapsed": {"score": 1.75},
    })
    assert cli.main(["timing", "--seed", "20269901"]) == 0
    record = json.loads(syn.TIMING_PATH.read_text())
    assert set(record) == {"elapsed_seconds", "steps", "estimated_status", "known_status", "error"}
    assert "statistics" not in str(record)
    allowed = r"(timing|通过|中间|[^\s]+\.json|[0-9]+\.[0-9]{2}s|[a-f0-9]{64})"
    assert all(re.fullmatch(allowed, line) for line in capsys.readouterr().out.splitlines())


def _null_records(tmp_path, *, mutation=None):
    folder = tmp_path / "null"
    folder.mkdir()
    metadata = {"commit": "fixture", "dirty": False, "base_sha256": "base", "input_sha256": {}}
    u._write_json(tmp_path / "base_table.json", metadata)
    for i, seed in enumerate(u.NULL_SEEDS):
        record = {**metadata, "seed": seed, "estimated_status": "中间", "known_status": "中间",
                  "delta_est": 0., "delta_known": 0., "elapsed_seconds": 1., "error": None}
        if mutation and mutation(folder, i, seed, record) is False:
            continue
        u._write_json(folder / f"{seed}.json", record)


@pytest.mark.parametrize("case", ["base", "missing", "extra", "state", "beta", "delta", "se", "passes",
                                  "commit", "dirty", "incomplete_started"])
def test_u26_null_gate(tmp_path, monkeypatch, case):
    from embryo4d.external import du_uncompressed_synth as syn

    def mutate(folder, i, seed, record):
        if case == "beta":
            record.update(delta_est=0., delta_known=.003)
        if case == "delta":
            record.update(delta_est=-.003, delta_known=-.003)
        if case == "se":
            # A positive mean keeps criterion 1 satisfied while beta is noisy.
            record.update(delta_known=-(.02 if i % 2 else .004))
        if case == "passes" and i < 3:
            record["estimated_status"] = "过关"
        if i == 0:
            if case == "extra":
                u._write_json(folder / "100.json", {**record, "seed": 100})
            if case == "state":
                record["known_status"] = "不可计算"
            if case == "commit":
                record["commit"] = "wrong"
            if case == "dirty":
                record["dirty"] = True
            if case == "incomplete_started":
                u._write_json(folder / f"{seed}.started.json", {})
            if case in {"missing", "incomplete_started"}:
                return False
        return True

    monkeypatch.setattr(syn, "get_git_info", lambda _: {"commit": "fixture", "dirty": False})
    _null_records(tmp_path, mutation=mutate)
    if case in {"missing", "extra", "commit", "dirty", "incomplete_started"}:
        with pytest.raises(ValueError):
            syn.summarize_null(checks_dir=tmp_path)
        return
    path = syn.summarize_null(checks_dir=tmp_path)
    result = u.read_json(path)
    assert result["passed"] == (case == "base")
    if case == "state":
        assert result["criteria"] == {"1": None, "2": None, "3": None, "4": None, "5": False}
    elif case != "base":
        assert not result["criteria"][{"beta": "1", "delta": "2", "se": "3", "passes": "4"}[case]]


def test_u28_null_exclusive_even_after_failure(tmp_path, monkeypatch):
    from embryo4d.external import du_uncompressed_synth as syn

    seed = 77
    monkeypatch.setattr(syn, "NULL_SEEDS", (seed,))
    monkeypatch.setattr(syn, "get_git_info", lambda _: {"commit": "fixture", "dirty": False})
    monkeypatch.setattr(syn, "build_base_table", lambda **kwargs: syn.BaseTable({}, "base"))
    monkeypatch.setattr(syn, "read_structure", raise_error(ValueError("synthetic failure")))
    monkeypatch.setattr(syn, "_input_hashes", lambda *a: {})
    u._write_json(tmp_path / "base_table.json", {"commit": "fixture", "dirty": False, "base_sha256": "base",
                                               "input_sha256": {}})
    path = syn.run_null_dataset(seed, checks_dir=tmp_path)
    assert u.read_json(path)["estimated_status"] == "不可计算"
    assert "synthetic failure" in u.read_json(path)["error"]
    assert (path.parent / f"{seed}.started.json").is_file()
    with pytest.raises(FileExistsError):
        syn.run_null_dataset(seed, checks_dir=tmp_path)


def tiny_axes(embryo, donor=0.):
    points = {
        "ABa": (0., -1., 1.), "ABp": (2., 1., 0.), "EMS": (-2., 0., 2.), "P2": (2., 1., -2.),
        "ABal": (-1., -2., 1.), "ABar": (1., -.5, 2.),
        "ABpl": (1., 1., 0.), "ABpr": (3., 2., 0.),
    }
    rows = []
    for frame in range(1, 163):
        founders = ("ABa", "ABp") if frame < 5 else ("ABal", "ABar", "ABpl", "ABpr")
        for i, cell in enumerate(sorted((*founders, "EMS", "P2"))):
            x, y, z = points[cell]
            rows.append((embryo, cell, frame, (frame - 1) * 1.25,
                         x + i * donor, y + i*i * donor, z + (i % 2) * donor))
    trajectory = pd.DataFrame(rows, columns=["embryo", "cell", "frame", "t_min", *u.AXES_COLUMNS])
    return u.DuAxes(embryo, 1, [1, 2, 3], np.eye(3), trajectory)


def recorder_class():
    from embryo4d.external.du_confirm import DummyGenerator

    class Recorder(DummyGenerator):
        def __init__(self, scale):
            super().__init__(scale)
            self.received = []
            self.direct = []
            self.corr_params = {"ell": 12, "share": dict.fromkeys(STAGES_MIN, 0.)}
            self.cell_n = {"EMS": 9}

        def sample(self, inputs, M, seeds):
            self.received.append(list(seeds))
            data = super().sample(inputs, M, seeds)
            self.direct.append(data.copy())
            return data

    return Recorder


@pytest.fixture(scope="module")
def geometry_folds():
    from dataclasses import replace
    from embryo4d.external.du_roll import rotate

    held = tiny_axes(u.EVAL[0])
    trajectory = held.traj_df.copy()
    at_stage = trajectory.t_min >= 10
    trajectory.loc[at_stage, u.AXES_COLUMNS] = rotate(trajectory.loc[at_stage, u.AXES_COLUMNS], 35.)
    trajectory.loc[at_stage & (trajectory.cell == "P2"), "ap"] += 3
    shifted = replace(held, traj_df=trajectory)
    donors = {e: tiny_axes(e, (i + 1) / 12) for i, e in enumerate((*u.OPEN, *u.EVAL[1:]))}

    def score():
        recorder = recorder_class()
        return recorder(.4), recorder(.6)

    seeds = u.fold_seeds(held.embryo, u.seed_table())
    first = u.run_fold(held.embryo, donors, held, arm_factory=score, seeds_by_block=seeds)
    second = u.run_fold(held.embryo, donors, shifted, arm_factory=score, seeds_by_block=seeds)
    return first, second, donors, held, score, seeds


def test_u6_rebuild_events_from_rotated_training(monkeypatch):
    first = tiny_axes(u.OPEN[0])
    second = tiny_axes(u.OPEN[1], .1)
    hold = tiny_axes(u.EVAL[0])
    angles = u.FoldAngles({e: dict.fromkeys(STAGES_MIN, 90.) for e in u.OPEN},
                          dict.fromkeys(STAGES_MIN, 0.), None, None)
    original = u.tables_from_axes(first)
    captured = {}
    real_build = u.tables_from_axes

    def capture(axes):
        result = real_build(axes)
        captured[axes.embryo] = result
        return result

    monkeypatch.setattr(u, "tables_from_axes", capture)
    recorder = recorder_class()
    u.run_fold(hold.embryo, {a.embryo: a for a in (first, second)}, hold,
               arm_factory=lambda: (recorder(.4), recorder(.6)),
               seeds_by_block=u.fold_seeds(hold.embryo, u.seed_table()), angles=angles)
    corrected = captured[first.embryo]
    pd.testing.assert_frame_equal(original.cells_df, corrected.cells_df)
    event = original.events_df.loc[original.events_df.mother == "ABa"].iloc[0]
    got = corrected.events_df.loc[corrected.events_df.mother == "ABa"].iloc[0]
    for prefix, time in (("mother_end", 3 * 1.25), ("d1_birth", 4 * 1.25), ("d2_birth", 4 * 1.25)):
        angle = np.radians(90 * time / 10.)
        lr, dv = event[f"{prefix}_lr"], event[f"{prefix}_dv"]
        assert got[f"{prefix}_lr"] == pytest.approx(lr * np.cos(angle) - dv * np.sin(angle))
        assert got[f"{prefix}_dv"] == pytest.approx(lr * np.sin(angle) + dv * np.cos(angle))
        assert got[f"{prefix}_lr"] != event[f"{prefix}_lr"]


def _equal_positions(a, b):
    assert a.keys() == b.keys()
    for c in a:
        np.testing.assert_array_equal(a[c], b[c])


def test_u7_held_truth_cannot_change_training(geometry_folds):
    a, b, *_ = geometry_folds
    assert a.angles.held != b.angles.held
    assert not np.array_equal(a.query.truth[10]["P2"], b.query.truth[10]["P2"])
    assert a.angles.donor_nodes == b.angles.donor_nodes
    for s in STAGES_MIN:
        _equal_positions(a.angles.templates[s], b.angles.templates[s])
    for name in ("trajectories", "events", "cells"):
        pd.testing.assert_frame_equal(getattr(a.train, name), getattr(b.train, name), check_exact=True)
    assert a.context.rs_map == b.context.rs_map


def test_u8_b2_input_has_no_post_t0_coordinates(geometry_folds):
    a, b, *_ = geometry_folds
    lhs, rhs = a.query.inputs, b.query.inputs
    assert lhs.eval_schedule == rhs.eval_schedule
    assert lhs.lineage_events == rhs.lineage_events
    _equal_positions(lhs.t0_state, rhs.t0_state)
    pd.testing.assert_frame_equal(pd.DataFrame(lhs.cell_lifespans), pd.DataFrame(rhs.cell_lifespans))
    for block in u.BLOCKS:
        for arm in u.ARMS:
            for stage in STAGES_MIN:
                for x, y in zip(a.samples[block][arm][stage], b.samples[block][arm][stage], strict=True):
                    _equal_positions(x, y)


def test_u9_only_truth_is_rotated(geometry_folds):
    first, _, _, held, *_ = geometry_folds
    for stage in STAGES_MIN:
        frame = held.frame_t0 + stage / 1.25
        pre = held.traj_df.loc[held.traj_df.frame == frame].set_index("cell")
        angle = np.radians(first.angles.held[stage])
        for c, point in first.query.truth[stage].items():
            x, y, z = pre.loc[c, u.AXES_COLUMNS]
            np.testing.assert_allclose(point, [x, y*np.cos(angle) - z*np.sin(angle), y*np.sin(angle) + z*np.cos(angle)])
    for arm in (first.context.control, first.context.test):
        for block, direct in zip(u.BLOCKS, arm.generator.direct, strict=True):
            for stage in STAGES_MIN:
                expected = direct.loc[(direct.t_min == stage) & (direct.sample_id == 0)].set_index("cell_key")
                for c, point in first.samples[block][arm.name][stage][0].items():
                    np.testing.assert_array_equal(point, expected.loc[c, u.AXES_COLUMNS])


def test_u10_fold_receives_registered_seeds(geometry_folds):
    fold = geometry_folds[0]
    expected = [make_sample_seeds(20261212, 3, b, 16) for b in (10, 11, 12, 13)]
    assert fold.context.control.generator.received == fold.context.test.generator.received == expected


def test_u20a_full_roster_known_angles():
    from embryo4d.external import du_uncompressed_synth as syn

    trajectories = tiny_axes(u.OPEN[0]).traj_df
    table = trajectories[["frame", "cell"]].assign(frame_t0=1)
    base = syn.BaseTable({
        c: [(row.t_min, np.array([row.ap, row.lr, row.dv])) for row in v.itertuples()]
        for c, v in trajectories.groupby("cell")
    }, "")
    ds = syn.make_dataset(59, base, dict.fromkeys(range(1, 11), table), noise=False)
    stats = syn._recovery_details(ds)
    assert stats["passed"]
    assert len(stats["errors"]) == 8 * 10 * 20


def test_u20b_injected_and_estimated_angles_share_scoring(geometry_folds, monkeypatch):
    first, _, donors, held, factory, seeds = geometry_folds
    monkeypatch.setattr(u, "fold_angles", lambda *a, **k: pytest.fail("prescribed angles must bypass estimation"))
    prescribed = u.run_fold(held.embryo, donors, held, arm_factory=factory, seeds_by_block=seeds, angles=first.angles)
    assert prescribed.rows == first.rows
    assert u._record_fold(prescribed) == u._record_fold(first)
    unrotated = u.run_fold(held.embryo, donors, held, arm_factory=factory, seeds_by_block=seeds, deroll=False)
    assert unrotated.angles is None


def test_u27_top_layer_mask_keeps_other_stages(geometry_folds):
    first, _, _, held, *_ = geometry_folds
    frames = held.traj_df[["frame", "cell", "t_min"]].copy()
    frames["raw_z"] = np.where((frames.t_min == 10) | ((frames.t_min == 20) & (frames.cell == "P2")), 30, 29)
    got = u.mask_top_layer(first, held, frames)
    assert got["max_raw_z"] == 30
    assert got["n_top_by_stage"][10] == len(first.query.truth[10])
    assert got["n_top_by_stage"][20] == 1
    assert got["n_edges_by_stage"][10] == 0
    assert got["n_edges_by_stage"][20] == sum("P2" not in edge for edge in first.query.edges[20])
    selected = got["p3_local"][u.BLOCKS[0]][u.ARMS[0]]
    assert selected[10] == "不可用" and np.isfinite(selected[20])


def committed_files(folder, *, n=8):
    folder.mkdir(parents=True, exist_ok=True)
    rows = [{"embryo": e, "result": "合格" if i < n else "无法定轴"} for i, e in enumerate(u.EVAL)]
    csv = folder / "eligibility.csv"
    csv.write_text(pd.DataFrame(rows).to_csv(index=False))
    eligibility = {**u._eligibility_payload(rows), "csv_sha256": sha256(csv.read_bytes()).hexdigest()}
    eligible = folder / "eligibility.json"
    u._write_json(eligible, eligibility)
    folds = {}
    for e in eligibility["eligible"]:
        path = folder / f"fold_{e}.json"
        u._write_json(path, {"embryo": e})
        folds[path.name] = sha256(path.read_bytes()).hexdigest()
    summary = {"status": "不过", "n": n, "eligibility_sha256": sha256(eligible.read_bytes()).hexdigest(),
               "folds": folds, **u.summarize([r for r in score_rows() if r["embryo"] in eligibility["eligible"]])}
    return eligibility, json.loads(u._canonical_json(summary))


@pytest.mark.parametrize("fault,reason", [
    ("hash", "eligibility hash"), ("n", "n mismatch"), ("missing_fold", "No such file"),
    ("fold_hash", "fold hash"), ("missing_stat", "missing summary statistics"),
    ("null", "non-finite"), ("nan", "Invalid JSON constant"),
    ("disagreement", "disagrees"), ("noncomputable_extra", "omit statistics"),
    ("incomplete_status", "invalid summary status"), ("eligibility_terminal", "nonterminal"),
    ("csv_hash", "CSV hash"), ("csv_n", "eligible list mismatch"), ("csv_names", "eligible list mismatch"),
])
def test_u17_valid_commits_and_damage(tmp_path, fault, reason):
    n = 6 if fault == "eligibility_terminal" else 8
    elig, summary = committed_files(tmp_path, n=n)
    assert u.committed_status(tmp_path)["source"] == ("eligibility" if n == 6 else "none")
    path = tmp_path / "summary.json"
    u._write_json(path, summary)
    if n == 8:
        assert u.committed_status(tmp_path)["source"] == "summary"
    if fault == "hash":
        summary["eligibility_sha256"] = "0" * 64
    elif fault == "n":
        summary["n"] -= 1
    elif fault in {"missing_fold", "fold_hash"}:
        fold = tmp_path / next(iter(summary["folds"]))
        if fault == "missing_fold":
            fold.unlink()
        else:
            fold.write_text("{}")
    elif fault == "missing_stat":
        del summary["local"]["mean_diff"]
    elif fault == "null":
        summary["local"]["mean_diff"] = None
    elif fault == "nan":
        summary["local"]["mean_diff"] = float("nan")
    elif fault == "disagreement":
        summary["status"] = "过关"
    elif fault == "noncomputable_extra":
        summary.update(status="不可计算", failure="synthetic")
    elif fault == "incomplete_status":
        summary["status"] = "不完整（n < 7）"
    elif fault == "csv_hash":
        (tmp_path / "eligibility.csv").write_text("wrong")
    elif fault in {"csv_n", "csv_names"}:
        if fault == "csv_n":
            elig["n"] = 6
        else:
            elig["eligible"] = elig["eligible"][1:]
        u._write_json(tmp_path / "eligibility.json", elig)
    path.write_text(json.dumps(summary, ensure_ascii=False))
    result = u.committed_status(tmp_path)
    assert result["source"] == ("eligibility" if n == 6 else "none")
    assert any(reason in message for message in result["invalid"])


@pytest.fixture
def synthetic_lock(tmp_path, monkeypatch):
    from test_du_confirm import synthetic_du_file
    import subprocess

    root, base = tmp_path / "raw", tmp_path / "confirmation"
    checks = base / "checks"
    checks.mkdir(parents=True)
    for i, embryo in enumerate(u.ALL, 1):
        synthetic_du_file(root, f"EMB{i:02}")
        old = root / "extracted" / f"WT-EMB{i:02}.txt"
        old.rename(u.track_path(embryo, root))
    archive = root / "WT-uncompressed.7z"
    subprocess.run(["/usr/bin/bsdtar", "-cf", str(archive), *[f"{e}.txt" for e in u.ALL]],
                   cwd=root / "extracted", check=True)
    protocol = tmp_path / "protocol.md"
    protocol.write_text("synthetic protocol\n")
    reference = tmp_path / "reference.txt"
    reference.touch()
    original = {"commit": "synthetic-commit", "dirty": False}
    monkeypatch.setattr(u, "get_git_info", lambda _: original)
    monkeypatch.setattr(u, "ARCHIVE_SHA256", sha256(archive.read_bytes()).hexdigest())
    monkeypatch.setattr(u, "PROTOCOL_SHA256", sha256(protocol.read_bytes()).hexdigest())
    monkeypatch.setattr(u, "REFERENCE_PATH", reference)
    monkeypatch.setattr(u, "REFERENCE_SHA256", sha256(reference.read_bytes()).hexdigest())
    input_sha256 = {e: sha256(u.track_path(e, root).read_bytes()).hexdigest() for e in u.ALL}
    meta = {**original, "base_sha256": "base", "input_sha256": input_sha256}
    for name in ("base_table", "names", "open_pair", "recovery", "tests"):
        record = {**meta, "passed": True}
        if name == "open_pair":
            record["input_sha256"] = {**{e: input_sha256[e] for e in u.OPEN}, "reference": u.REFERENCE_SHA256}
        if name == "tests":
            record["input_sha256"] = {"source_commit": original["commit"]}
        u._write_json(checks / f"{name}.json", record)
    for series, ids in (("null", u.NULL_SEEDS), ("alt", u.ALT_SEEDS)):
        out = checks / series
        out.mkdir()
        digests = {}
        for seed in ids:
            path = out / f"{seed}.json"
            u._write_json(path, {**meta, "seed": seed})
            digests[str(seed)] = sha256(path.read_bytes()).hexdigest()
        u._write_json(checks / f"{series}_summary.json", {**meta, "dataset_sha256": digests,
                                                        **({"passed": True} if series == "null" else {})})
    return protocol, root, base, original


def _build_lock(tmp_path, synthetic_lock):
    protocol, root, base, _ = synthetic_lock
    kwargs = dict(checks_dir=base / "checks", root=root)
    lock = u.build_lock(protocol, **kwargs)
    path = tmp_path / "lock.json"
    return path, u.write_lock(lock, path), kwargs


def test_u18_interrupt_after_summary(tmp_path, monkeypatch, synthetic_lock):
    path, digest, kwargs = _build_lock(tmp_path, synthetic_lock)
    _, root, base, _ = synthetic_lock
    monkeypatch.setattr(u, "_report_only", raise_error(KeyboardInterrupt()))
    recorder = recorder_class()
    with pytest.raises(KeyboardInterrupt):
        u.execute(lock_path=path, lock_sha256=digest, run_dir=tmp_path / "run", base_dir=base,
                  root=root, arm_factory=lambda: (recorder(.4), recorder(.6)))
    assert u.committed_status(tmp_path / "run")["source"] == "summary"


def test_u19_old_entrypoints_unreferenced_and_unused(tmp_path, monkeypatch, synthetic_lock):
    import ast
    from embryo4d.external import du2019, du_confirm

    forbidden = {"read_du_coordinates", "build_du_tables", "embryo_number", "block_seeds", "verdict",
                 "summarize_main", "_INCOMPLETE", "THRESHOLD_BY_N", "MARKER_PATH", "FROZEN_DIR",
                 "_sample_main", "_check_coordinate_access", "_track_path",
                 "main_rows", "fold_cv", "_reference_draws"}
    directory = Path(u.__file__).parent
    for filename in (directory / "du_roll.py", directory / "du_uncompressed.py",
                     directory / "du_uncompressed_synth.py", u.REPO_ROOT / "scripts/run_du_uncompressed.py"):
        for node in ast.walk(ast.parse(filename.read_text())):
            if isinstance(node, ast.ImportFrom):
                assert not {alias.name for alias in node.names} & forbidden
            elif isinstance(node, ast.Attribute):
                assert node.attr not in forbidden
    for module in (du2019, du_confirm):
        for name in forbidden:
            if callable(getattr(module, name, None)):
                monkeypatch.setattr(module, name, raise_error(AssertionError(f"legacy call: {name}")))
    lock_path, digest, kwargs = _build_lock(tmp_path, synthetic_lock)
    assert u.verify_lock(lock_path, digest, **kwargs)["commit"] == "synthetic-commit"
    _, root, base, _ = synthetic_lock
    recorder = recorder_class()
    run = tmp_path / "run"
    result = u.execute(lock_path=lock_path, lock_sha256=digest, run_dir=run, base_dir=base, root=root,
                       arm_factory=lambda: (recorder(.4), recorder(.6)))
    assert result["source"] == "summary" and result["status"] in u.STATUSES[:3]
    assert len(list(run.glob("fold*.json"))) == 8
    assert set(p.stem for p in (run / "report_only").glob("*.json")) == set(u.REPORT_ITEMS)


@pytest.mark.parametrize("fault,reason", [
    ("tests.json", "No such file"), ("alt_summary.json", "No such file"), ("null_member", "No such file"),
    ("bad_commit", "provenance"), ("dirty", "clean working tree"), ("seeds", "duplicate"),
    ("archive", "Archive digest"), ("bsdtar", "returned non-zero"),
])
def test_u25_lock_refuses_bad_inputs(tmp_path, monkeypatch, synthetic_lock, fault, reason):
    import subprocess

    protocol, root, base, git = synthetic_lock
    checks = base / "checks"
    if fault in {"tests.json", "alt_summary.json", "null_member"}:
        target = checks / (f"null/{u.NULL_SEEDS[0]}.json" if fault == "null_member" else fault)
        target.unlink()
    elif fault == "bad_commit":
        path = checks / "names.json"
        u._write_json(path, {**u.read_json(path), "commit": "old"})
    elif fault == "dirty":
        git["dirty"] = True
    elif fault == "seeds":
        table = u.seed_table()
        table.loc[1, "seed"] = table.loc[0, "seed"]
        monkeypatch.setattr(u, "seed_table", lambda: table)
    elif fault == "archive":
        monkeypatch.setattr(u, "ARCHIVE_SHA256", "wrong")
    elif fault == "bsdtar":
        monkeypatch.setattr(u.subprocess, "run", raise_error(subprocess.CalledProcessError(1, "bsdtar")))
    with pytest.raises((ValueError, OSError, subprocess.CalledProcessError), match=reason):
        u.build_lock(protocol, root=root, checks_dir=checks)


@pytest.mark.parametrize("fault,reason", [("seed", "sampling|seed_sha"), ("delta", "verdict"),
                                         ("member", "Extracted member")])
def test_u25_verify_rebuilds_bindings(tmp_path, monkeypatch, synthetic_lock, fault, reason):
    path, digest, kwargs = _build_lock(tmp_path, synthetic_lock)
    if fault == "seed":
        monkeypatch.setattr(u, "SEED_BASE", u.SEED_BASE + 1)
    elif fault == "delta":
        monkeypatch.setattr(u, "PASS_DELTA", -.003)
    else:
        member = u.track_path(u.EVAL[-1], kwargs["root"])
        with member.open("ab") as stream:
            stream.write(b"x")
    with pytest.raises(ValueError, match=reason):
        u.verify_lock(path, digest, **kwargs)


def test_u25_lock_cannot_write_single_use_marker(tmp_path, monkeypatch):
    marker = tmp_path / "UNSEALED.json"
    monkeypatch.setattr(u, "MARKER_PATH", marker)
    with pytest.raises(ValueError, match="marker"):
        u.write_lock({}, marker)
    assert not marker.exists()


def test_u25_lock_refuses_check_with_unmatched_input_hash(tmp_path, synthetic_lock):
    protocol, root, base, _ = synthetic_lock
    checks = base / "checks"
    names = checks / "names.json"
    u._write_json(names, {**u.read_json(names), "input_sha256": {u.EVAL[0]: "unmatched"}})
    with pytest.raises(ValueError, match="input.*digest"):
        u.build_lock(protocol, root=root, checks_dir=checks)


def test_u25_check_cannot_touch_old_directory(tmp_path, monkeypatch):
    from embryo4d.external import du_uncompressed_synth as syn

    old = tmp_path / "runs" / "du_confirmation"
    monkeypatch.setattr(u, "REPO_ROOT", tmp_path)
    with pytest.raises(ValueError, match="protected"):
        syn.check_names(checks_dir=old)
    assert not old.exists()


def test_u1_alias_cannot_relabel_sealed_member_as_open(tmp_path, monkeypatch):
    real = tmp_path / "registered"
    fake = tmp_path / "synthetic"
    monkeypatch.setattr(u, "RAW_DIR", real)
    sealed, open_ = u.EVAL[0], u.OPEN[0]
    write_track(real, sealed, [(1, "ABa", 1, 2, 3)])
    (fake / "extracted").mkdir(parents=True)
    u.track_path(open_, fake).symlink_to(u.track_path(sealed, real))
    with pytest.raises(u.SealedDataError):
        u.read_coordinates(open_, root=fake)


def test_u17_uncomputable_rejects_flat_main_statistic(tmp_path):
    _, summary = committed_files(tmp_path)
    summary.pop("local")
    summary.pop("full")
    summary.update(status="不可计算", failure="synthetic", mean_diff=0.1)
    u._write_json(tmp_path / "summary.json", summary)
    result = u.committed_status(tmp_path)
    assert result["source"] == "none"
    assert any("statistics" in error for error in result["invalid"])
