"""Contract tests for the Du 2019 adapter and membrane-free scoring."""
from copy import deepcopy
import importlib
import inspect
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from embryo4d.baselines.base import B2TestInputs, prepare_train_tables
from embryo4d.eval.constants import STAGES_MIN, select_eval_frames
from embryo4d.eval.cv_inner import CV_I0
from embryo4d.registration.body_axes import FOUR_CELLS, compute_body_axis_transform

HEADER = "time\tcell_name\tX\tY\tZ\n"
CELLS = (
    "embryo,cell,mother,founder,generation,birth_axis,birth_frame,end_frame,"
    "birth_t_min,div_t_min,cycle_min,end_reason"
).split(",")
EVENTS = (
    "embryo,mother,daughter_1,daughter_2,letter_axis,mother_end_frame,birth_frame,"
    "t_div_min,mother_end_ap,mother_end_lr,mother_end_dv,d1_birth_ap,d1_birth_lr,"
    "d1_birth_dv,d2_birth_ap,d2_birth_lr,d2_birth_dv"
).split(",")


@pytest.fixture
def du():
    return importlib.import_module("embryo4d.external.du2019")


@pytest.fixture
def mf():
    return importlib.import_module("embryo4d.eval.membrane_free")


@pytest.fixture
def driver():
    return importlib.import_module("scripts.check_du_adapter")


@pytest.fixture
def raw(tmp_path, monkeypatch, du):
    monkeypatch.setattr(du, "RAW_DIR", tmp_path)
    extracted = tmp_path / "extracted"
    extracted.mkdir()
    return extracted


def write_du(raw, embryo, rows):
    (raw / f"WT-{embryo}.txt").write_text(HEADER + rows, encoding="utf-8")


@pytest.mark.parametrize("contents", [
    "wrong header\n1\tABa\t0\t0\t0\n",
    HEADER + "1\tABa\t0\t0\t0\n3\tABa\t0\t0\t0\n",
    HEADER + "1\t\t0\t0\t0\n",
    HEADER + "1\tABa\t0\t0\t0\n1\tABa\t0\t0\t0\n",
    HEADER + "1.0\tABa\t0\t0\t0\n",
])
def test_invalid_names(du, raw, contents):
    (raw / "WT-EMB07.txt").write_text(contents, encoding="utf-8")
    with pytest.raises(ValueError, match=r"^EMB07: line \d+$"):
        du.read_du_names("EMB07")


def test_names_discard_opaque_suffix(du, raw, monkeypatch, tmp_path):
    with pytest.raises(ValueError):
        du.read_du_names("EMB99")
    write_du(raw, "EMB07", "1\tABa\t1\t2\t3\n2\tABp\t3\t4\t5\n")
    first = du.read_du_names("EMB07")
    other = tmp_path / "opaque"
    (other / "extracted").mkdir(parents=True)
    (other / "extracted/WT-EMB07.txt").write_bytes(
        HEADER.encode() + b"1\tABa\t\xff\x00\r\t?\n2\tABp\tgarbage\n"
    )
    monkeypatch.setattr(du, "RAW_DIR", other)
    pd.testing.assert_frame_equal(first, du.read_du_names("EMB07"))
    assert first.columns.tolist() == ["embryo", "frame", "cell"]
    assert first.to_records(index=False).tolist() == [("EMB07", 1, "ABa"), ("EMB07", 2, "ABp")]


@pytest.fixture
def no_file_reads(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("The coordinate guard must run before any file is opened")

    monkeypatch.setattr(Path, "open", unexpected)
    monkeypatch.setattr("builtins.open", unexpected)
    monkeypatch.setattr(pd, "read_csv", unexpected)


@pytest.mark.parametrize("embryo", [*(f"EMB{i:02}" for i in range(7, 29)), "EMB99", "Sample05"])
def test_coordinate_guard(du, embryo, no_file_reads):
    with pytest.raises(du.SealedDataError):
        du.read_du_coordinates(embryo)
    with pytest.raises(du.SealedDataError):
        du.build_du_embryo(embryo)


def test_mixed_batch_guard(du, no_file_reads):
    with pytest.raises(du.SealedDataError):
        du.build_du_tables(["EMB01", "EMB07"])


def test_no_coordinate_bypass(du):
    for func in (du.read_du_coordinates, du.build_du_embryo, du.build_du_tables):
        target, unsealed = inspect.signature(func).parameters.values()
        assert target.name in {"embryo", "embryos"}
        assert unsealed.name == "unsealed"
        assert unsealed.kind is inspect.Parameter.KEYWORD_ONLY
        assert unsealed.default is None
    assert tuple(inspect.signature(du.read_du_names).parameters) == ("embryo",)
    source = inspect.getsource(du)
    assert not any(token in source for token in ("environ", "getenv", "argparse", "sys.argv"))


def test_fabricated_permission_does_not_open_file(du, raw, monkeypatch, tmp_path):
    marker = tmp_path / "UNSEALED.json"
    marker.write_text(json.dumps({"lock_sha256": "synthetic"}), encoding="utf-8")
    write_du(raw, "EMB07", "1\tABa\t100\t200\t30\n")
    permission = du.Unsealed("synthetic", marker)

    def unexpected(*args, **kwargs):
        pytest.fail("The fabricated permission must fail before opening any file")

    monkeypatch.setattr(Path, "open", unexpected)
    monkeypatch.setattr("builtins.open", unexpected)
    monkeypatch.setattr(pd, "read_csv", unexpected)
    with pytest.raises(du.SealedDataError):
        du.read_du_coordinates("EMB07", unsealed=permission)
    with pytest.raises(du.SealedDataError):
        du.build_du_embryo("EMB07", unsealed=permission)
    with pytest.raises(du.SealedDataError):
        du.build_du_tables(["EMB01", "EMB07"], unsealed=permission)


@pytest.mark.parametrize("existing", [b"", b"{broken", b'{"lock_sha256": "synthetic"}'])
def test_existing_marker_is_never_replaced(du, tmp_path, existing):
    marker = tmp_path / "UNSEALED.json"
    marker.write_bytes(existing)
    issued = set(du._ISSUED)
    with pytest.raises(FileExistsError, match="已经开封过"):
        du.issue_unsealed("synthetic", marker)
    assert marker.read_bytes() == existing
    assert du._ISSUED == issued


def test_issued_permission_opens_only_a_known_embryo(du, raw, tmp_path):
    marker = tmp_path / "confirmed" / "UNSEALED.json"
    write_du(raw, "EMB07", "1\tABa\t100\t200\t30\n")
    permission = du.issue_unsealed("synthetic", marker)
    record = json.loads(marker.read_text(encoding="utf-8"))
    assert record["lock_sha256"] == "synthetic"
    assert record["pid"] == du.os.getpid()
    assert record["started_utc"].endswith("+00:00")
    coords = du.read_du_coordinates("EMB07", unsealed=permission)
    assert coords.to_records(index=False).tolist() == [("EMB07", "ABa", 1, 22.0, 44.0, 30.0)]
    with pytest.raises(du.SealedDataError):
        du.read_du_coordinates("EMB99", unsealed=permission)


def test_marker_has_one_successful_issuing_attempt(du, tmp_path):
    marker = tmp_path / "UNSEALED.json"
    first = du.issue_unsealed("synthetic", marker)
    marker_bytes = marker.read_bytes()
    issued = set(du._ISSUED)
    assert any(token is first for token in issued)
    with pytest.raises(FileExistsError, match="已经开封过"):
        du.issue_unsealed("different", marker)
    assert du._ISSUED == issued
    assert marker.read_bytes() == marker_bytes


@pytest.mark.parametrize("failed_sync", [1, 2])
def test_sync_failure_consumes_attempt_without_issuing(du, monkeypatch, tmp_path, failed_sync):
    marker = tmp_path / "UNSEALED.json"
    issued = set(du._ISSUED)
    syncs = []

    def fail_sync(fd):
        syncs.append(fd)
        if len(syncs) == failed_sync:
            raise OSError("injected fsync failure")

    monkeypatch.setattr(du.os, "fsync", fail_sync)
    with pytest.raises(OSError, match="injected fsync failure"):
        du.issue_unsealed("synthetic", marker)
    assert marker.is_file()
    assert du._ISSUED == issued
    with pytest.raises(FileExistsError, match="已经开封过"):
        du.issue_unsealed("synthetic", marker)
    assert len(syncs) == failed_sync
    assert du._ISSUED == issued


@pytest.mark.parametrize(("operation", "error", "reason"), [
    ("find_t0_and_axis_frames", ValueError("No frame contains all four founder cells {ABa}"), "no_four_cell_frame"),
    ("find_t0_and_axis_frames", ValueError("frame_t0=3 disagrees with min(ABa_end=5, ABp_end=6)"), "t0_mismatch"),
    ("compute_body_axis_transform", ValueError("Zero-norm vector encountered"), "zero_norm"),
    ("compute_body_axis_transform", RuntimeError("EMB01: body-axis rotation failed SO(3) check"), "not_so3"),
    ("compute_body_axis_transform", ValueError("EMB01: expected 1 foreground row for frame_t0=1"), "t0_foreground_rows"),
    ("find_t0_and_axis_frames", ValueError("unrecognized t0 failure"), None),
    ("compute_body_axis_transform", ValueError("unrecognized rotation failure"), None),
    ("compute_body_axis_transform", ValueError("EMB01: body-axis rotation failed SO(3) check"), None),
])
def test_only_registered_axis_exceptions_are_geometric(du, monkeypatch, operation, error, reason):
    data = pd.DataFrame({
        "cell": list(FOUR_CELLS), "frame": 1,
        "seg_x": [0.0, 1.0, -1.0, 0.0], "seg_y": [-1.0, 0.0, 0.0, 1.0],
        "seg_z": 0.0,
    })

    def reject(*args):
        raise error

    monkeypatch.setattr(du, operation, reject)
    if reason is None:
        with pytest.raises(ValueError) as exc:
            du.axes_from_coordinates("EMB01", data)
        assert exc.value is error
    else:
        with pytest.raises(du.AxisGeometryError) as exc:
            du.axes_from_coordinates("EMB01", data)
        assert exc.value.reason == reason


def test_du_axis_and_tables_match_task_a_golden(du, raw, monkeypatch):
    write_du(raw, "EMB01", """1\tP2\t50\t150\t30
1\tEMS\t-50\t50\t30
1\tABp\t150\t50\t30
1\tABa\t50\t-50\t30
2\tP2\t50\t200\t30
2\tEMS\t-50\t100\t30
2\tABp\t150\t100\t30
2\tABa\t50\t0\t30
3\tP2\t50\t200\t30
3\tEMS\t-50\t100\t30
3\tABp\t150\t100\t30
3\tABar\t100\t150\t33
3\tABal\t0\t50\t29
""")
    transform = du.compute_body_axis_transform
    origins = []

    def record_origin(*args):
        result = transform(*args)
        origins.append(result.origin_um.tolist())
        return result

    monkeypatch.setattr(du, "compute_body_axis_transform", record_origin)
    got = du.build_du_embryo("EMB01")
    assert got.frame_t0 == 2
    assert got.axis_frames == [1, 2]
    assert origins == [[11.0, 22.0, 30.0]]
    np.testing.assert_array_equal(got.rotation_3x3, [[0, 1, 0], [0, 0, 1], [1, 0, 0]])
    # Captured from the task A implementation at 5f45601 before the refactor.
    traj = pd.DataFrame([
        ("EMB01", "ABa", 1, -1.25, -33.0, 0.0, 0.0),
        ("EMB01", "ABp", 1, -1.25, -11.0, 0.0, 22.0),
        ("EMB01", "EMS", 1, -1.25, -11.0, 0.0, -22.0),
        ("EMB01", "P2", 1, -1.25, 11.0, 0.0, 0.0),
        ("EMB01", "ABa", 2, 0.0, -22.0, 0.0, 0.0),
        ("EMB01", "ABp", 2, 0.0, 0.0, 0.0, 22.0),
        ("EMB01", "EMS", 2, 0.0, 0.0, 0.0, -22.0),
        ("EMB01", "P2", 2, 0.0, 22.0, 0.0, 0.0),
        ("EMB01", "ABal", 3, 1.25, -11.0, -1.0, -11.0),
        ("EMB01", "ABar", 3, 1.25, 11.0, 3.0, 11.0),
        ("EMB01", "ABp", 3, 1.25, 0.0, 0.0, 22.0),
        ("EMB01", "EMS", 3, 1.25, 0.0, 0.0, -22.0),
        ("EMB01", "P2", 3, 1.25, 22.0, 0.0, 0.0),
    ], columns=["embryo", "cell", "frame", "t_min", "ap", "lr", "dv"])
    cells = pd.DataFrame([
        ("EMB01", "ABa", "", "AB", 2, "ap", 1, 2, np.nan, 0.625, np.nan, "divided"),
        ("EMB01", "ABal", "ABa", "AB", 3, "lr", 3, 3, 0.625, np.nan, np.nan, "recording_end"),
        ("EMB01", "ABar", "ABa", "AB", 3, "lr", 3, 3, 0.625, np.nan, np.nan, "recording_end"),
        ("EMB01", "ABp", "", "AB", 2, "ap", 1, 3, np.nan, np.nan, np.nan, "recording_end"),
        ("EMB01", "EMS", "", "", 2, "none", 1, 3, np.nan, np.nan, np.nan, "recording_end"),
        ("EMB01", "P2", "", "", 2, "none", 1, 3, np.nan, np.nan, np.nan, "recording_end"),
    ], columns=CELLS)
    events = pd.DataFrame([
        ("EMB01", "ABa", "ABal", "ABar", "lr", 2, 3, 0.625,
         -22.0, 0.0, 0.0, -11.0, -1.0, -11.0, 11.0, 3.0, 11.0),
    ], columns=EVENTS)
    pd.testing.assert_frame_equal(got.traj_df, traj, check_exact=True)
    pd.testing.assert_frame_equal(got.cells_df, cells, check_exact=True)
    pd.testing.assert_frame_equal(got.events_df, events, check_exact=True)


def test_integer_coordinates_and_voxel_scaling(du, raw):
    write_du(raw, "EMB01", "1\tABa\t100\t200\t30\n1\tABp\t100\t200\t-30\n")
    xyz = du.read_du_coordinates("EMB01")[["seg_x", "seg_y", "seg_z"]]
    assert xyz.to_numpy().tolist() == [[22.0, 44.0, 30.0], [22.0, 44.0, -30.0]]
    write_du(raw, "EMB01", "1\tABa\t100\t200\t30.0\n")
    with pytest.raises(ValueError):
        du.read_du_coordinates("EMB01")


@pytest.fixture
def synthetic_embryo(du, raw):
    # e_ap is +Y, e_dv is +X, and e_lr is +Z.
    founders = {"ABa": (0, -100, 0), "ABp": (100, 0, 0), "EMS": (-100, 0, 0), "P2": (0, 100, 0)}
    rows = []
    for frame in range(1, 12):
        points = dict(founders)
        if frame > 1:
            points.pop("ABa")
            points.update(ABal=(10, -10, -1), ABar=(10, -10, 1))
        if frame >= 10:
            points.pop("ABal")
            points.update(ABala=(1, 2, 3), ABalp=(3, 2, 1))
        rows.extend(f"{frame}\t{cell}\t{x}\t{y}\t{z}\n" for cell, (x, y, z) in points.items())
    write_du(raw, "EMB01", "".join(rows))
    return du.build_du_embryo("EMB01")


def test_du_time_axis_and_lineage(du, synthetic_embryo):
    embryo = synthetic_embryo
    traj = embryo.traj_df
    assert (traj.t_min == (traj.frame - embryo.frame_t0) * 1.25).all()
    t0 = traj[traj.frame == embryo.frame_t0]
    assert (t0.t_min == 0.0).all()
    assert select_eval_frames(traj, stages=(10,)).frame.item() == embryo.frame_t0 + 8
    assert traj[["frame", "cell"]].to_records(index=False).tolist() == sorted(
        traj[["frame", "cell"]].to_records(index=False).tolist()
    )
    direct = compute_body_axis_transform(
        "EMB01", du.read_du_coordinates("EMB01"),
        pd.DataFrame([dict(frame=1, fg_n_voxels=0, fg_x=0, fg_y=0, fg_z=0)]),
    )
    np.testing.assert_array_equal(embryo.rotation_3x3, direct.rotation_3x3)
    xyz = ["ap", "lr", "dv"]
    np.testing.assert_allclose(t0.loc[t0.cell.isin(FOUR_CELLS), xyz].mean(), 0, atol=1e-12)
    np.testing.assert_allclose(traj.loc[traj.cell == "ABalp", xyz].iloc[0], [0.44, 1, 0.66])
    assert embryo.cells_df.columns.tolist() == CELLS
    assert embryo.events_df.columns.tolist() == EVENTS
    assert embryo.events_df.loc[embryo.events_df.mother == "ABal", "t_div_min"].item() == 10.625
    tables = du.build_du_tables(["EMB01"])
    assert du.du_train_tables(tables, ["EMB01"]).dt_min == 1.25
    assert prepare_train_tables(tables.traj_df, tables.cells_df, tables.events_df, ["EMB01"]).dt_min == 1.390


@pytest.mark.parametrize("right, expected", [(1.0, True), (0.0, False), (-1.0, False),
                                            (np.nan, False), (np.inf, False), (None, False)])
def test_chirality_uses_first_named_frame(du, right, expected):
    rows = [(1, "ABal", 0.0), (2, "ABpl", 0.0), (2, "ABpr", 2.0)]
    if right is not None:
        rows += [(1, "ABar", right), (3, "ABal", 0.0), (3, "ABar", 1.0)]
    result = du.chirality_pairs(pd.DataFrame(rows, columns=["frame", "cell", "lr"]))
    assert result["passed"] is expected
    assert result["aba_frame"] == (None if right is None else 1)
    assert result["abp_frame"] == 2
    if right is None:
        assert result["aba_diff"] is None


def test_du_folds(du):
    expected = {"A": (7, 10, 13, 16, 19, 22, 26), "B": (8, 11, 14, 17, 20, 23, 27),
                "C": (9, 12, 15, 18, 21, 24, 28)}
    assert du.DU_FOLDS == {k: tuple(f"EMB{n:02}" for n in ns) for k, ns in expected.items()}
    members = [e for fold in du.DU_FOLDS.values() for e in fold]
    assert len(du.DU_EVAL) == len(members) == len(set(members)) == 21
    assert set(members) == set(du.DU_EVAL)
    assert "EMB25" not in du.DU_EVAL


def test_lr_uses_population_sd_and_stage_median(du):
    def table(embryo, values, scales):
        return pd.DataFrame([
            (embryo, stage, float(stage), str(i), scale * value)
            for stage, scale in zip(STAGES_MIN, scales, strict=True)
            for i, value in enumerate(values)
        ], columns=["embryo", "frame", "t_min", "cell", "lr"])

    scales = [2] * 9 + [4] * 10 + [50]
    result = du.stage_lr_ratio(table("EMB01", [-1, -1, 1, 1], scales),
                               table("Sample05", [-2] * 4 + [2] * 4, [1] * 20))
    assert result["by_stage"] == dict(zip(STAGES_MIN, [s / 2 for s in scales], strict=True))
    assert result["m"] == 2.0
    assert result["c"] == 1 / result["m"]


class RecordingGenerator:
    def __init__(self, output):
        self.output = output
        self.calls = []

    def sample(self, test_inputs, *, M, seeds):
        self.calls.append((test_inputs, M, seeds))
        return self.output.copy()


@pytest.fixture
def sampling_case():
    inputs = B2TestInputs("test-embryo", {}, ((10, 1, 10.0, ("a", "b")), (20, 2, 20.0, ("a", "b"))), (), {})
    output = pd.DataFrame(
        [(i, cell, float(t), 0.0, 0.0, 0.0) for i in range(2) for t in (10, 20) for cell in ("a", "b")],
        columns=["sample_id", "cell_key", "t_min", "ap", "lr", "dv"],
    )
    return inputs, output, {10.0: 10, 20.0: 20}


def test_sample_uses_supplied_seeds(mf, sampling_case):
    inputs, output, stage_map = sampling_case
    a, b = (mf.Arm(name, RecordingGenerator(output), 2) for name in ("a", "b"))
    seeds = [15, 93]
    samples = mf.sample_arms([a, b], inputs, {"a": seeds, "b": seeds}, stage_map)
    assert a.generator.calls == b.generator.calls == [(inputs, 2, seeds)]
    assert list(samples) == ["a", "b"]
    assert set(samples["a"][10][0]) == {"a", "b"}


@pytest.mark.parametrize("fault", ["cell", "few_samples", "many_samples", "extra_time", "missing_time",
                                  np.nan, np.inf, -np.inf])
def test_sample_rejects_incomplete_or_nonfinite(mf, sampling_case, fault):
    inputs, output, stage_map = sampling_case
    match = "completeness"
    if fault == "cell":
        output = output.iloc[1:]
    elif fault == "few_samples":
        output = output.loc[output.sample_id == 0]
    elif fault == "many_samples":
        output = pd.concat([output, output.loc[output.sample_id == 0].assign(sample_id=2)])
    elif fault == "extra_time":
        output = pd.concat([output, output.assign(t_min=30.0)])
    elif fault == "missing_time":
        output = output.loc[output.t_min == 10.0]
    else:
        output.loc[0, "lr"] = fault
        match = r"arm-x.*test-embryo.*10"
    arm = mf.Arm("arm-x", RecordingGenerator(output), 2)
    with pytest.raises(ValueError, match=match):
        mf.sample_arms([arm], inputs, {"arm-x": [15, 93]}, stage_map)


def test_scoring_reuses_samples_and_uses_stagewise_arithmetic(mf):
    def points(values):
        return {cell: np.array([value, 0, 0]) for cell, value in zip("abc", values)}

    truth = {s: points([0, 0] if s == 10 else [0, 0, 0]) for s in STAGES_MIN}
    predictions = {s: points([0, 2] if s == 10 else [0, 3, 6]) for s in STAGES_MIN}
    schedule = tuple((s, i, float(s), tuple(truth[s])) for i, s in enumerate(STAGES_MIN, 1))
    inputs = B2TestInputs("e", {}, schedule, (), {})

    def arm(name, by_stage):
        rows = [(i, cell, float(s), *xyz) for i in range(2) for s, cells in by_stage.items()
                for cell, xyz in cells.items()]
        return mf.Arm(name, RecordingGenerator(pd.DataFrame(
            rows, columns=["sample_id", "cell_key", "t_min", "ap", "lr", "dv"],
        )), 2)

    arms = [arm("g", predictions), arm("R", truth)]
    samples = mf.sample_arms(arms, inputs, {a.name: [1, 2] for a in arms},
                             {float(s): s for s in STAGES_MIN})
    snapshot = deepcopy(samples)
    counts = {s: len(cells) for s, cells in truth.items()}
    edges = {s: [("a", "b")] if s == 10 else [("a", "b"), ("a", "c")] for s in STAGES_MIN}
    rs = {s: 2.0 if s == 10 else 3.0 for s in STAGES_MIN}

    first, reference = mf.score_samples(samples, truth, edges, rs, rs, counts, embryo="e")
    assert first["p3_local_by_stage"][10] == 1.0
    assert first["p3_local_by_stage"][20] == 1.5
    assert first["p3_local_macro"] == (1 + 19 * 1.5) / 20
    assert first["n_edges_by_stage"] == {s: len(v) for s, v in edges.items()}
    assert first["rmse_by_stage"][10] == 1.0
    assert first["rmse_by_stage"][20] == np.sqrt(6.0)
    assert first["p1_delta_vs_R_by_stage"][10] == 0.5
    assert first["p1_delta_vs_R_by_stage"][20] == np.sqrt(6.0) / 3
    assert first["p1_delta_vs_R_macro"] == pytest.approx((0.5 + 19 * np.sqrt(6.0) / 3) / 20)
    assert reference["p1_delta_vs_R_macro"] == 0
    assert "b1_counts" not in first
    assert not any(k.startswith(("p4_", "envelope_")) for k in first)

    fewer_edges = {**edges, 20: [("a", "c")]}
    second, = mf.score_samples({"g": samples["g"]}, truth, fewer_edges, rs, rs, counts, embryo="e")
    assert second["p3_local_macro"] == (1 + 2 + 18 * 1.5) / 20
    assert second["p1_delta_vs_R_macro"] is second["p1_delta_vs_R_by_stage"] is None

    double_rs = {s: 2 * value for s, value in rs.items()}
    third, _ = mf.score_samples(samples, truth, edges, double_rs, rs, counts, embryo="e",
                                stages=STAGES_MIN[:-1])
    assert third["p3_local_macro"] == (0.5 + 18 * 0.75) / 19
    assert third["p1_delta_vs_R_macro"] == pytest.approx((0.25 + 18 * np.sqrt(6.0) / 6) / 19)
    assert 200 not in third["p3_local_by_stage"]
    assert all(len(a.generator.calls) == 1 for a in arms)
    for name, by_stage in snapshot.items():
        assert samples[name].keys() == by_stage.keys()
        for stage, draws in by_stage.items():
            for before, after in zip(draws, samples[name][stage], strict=True):
                assert before.keys() == after.keys()
                for cell in before:
                    np.testing.assert_array_equal(before[cell], after[cell])


def test_p1_with_nonzero_reference_error_and_distinct_stage_scales(mf):
    def positions(separation):
        return {"a": np.zeros(3), "b": np.array([separation, 0.0, 0.0])}

    stages = (10, 20)
    truth = {s: positions(0.0) for s in stages}
    samples = {
        "R": {10: [positions(2.0)] * 2, 20: [positions(4.0)] * 2},
        "g": {10: [positions(6.0)] * 2, 20: [positions(10.0)] * 2},
    }
    reference, prediction = mf.score_samples(
        samples, truth, {s: [("a", "b")] for s in stages}, {10: 4.0, 20: 8.0},
        {s: 1.0 for s in stages}, {s: 2 for s in stages}, embryo="synthetic", stages=stages,
    )
    assert reference["rmse_by_stage"] == {10: 1.0, 20: 2.0}
    assert prediction["rmse_by_stage"] == {10: 3.0, 20: 5.0}
    assert prediction["p1_delta_vs_R_by_stage"] == {10: 0.5, 20: 0.375}
    assert prediction["p1_delta_vs_R_macro"] == 0.4375


def test_short_samples_do_not_enter_overlap_average(mf):
    xyz = np.zeros(3)
    truth = {10: {"a": xyz, "b": xyz}, 20: {"a": xyz}}
    samples = {"g": {10: [{"a": xyz}, {"a": xyz, "b": xyz}], 20: [{"a": xyz}]}}
    rs = {10: 2.0, 20: 3.0}
    row, = mf.score_samples(samples, truth, {10: [], 20: []}, rs, rs, {10: 2, 20: 1},
                            embryo="e", stages=(10, 20))
    assert row["overlap_by_stage"][10] == row["overlap_lt_p01_real_macro"] == 1
    assert np.isnan(row["overlap_by_stage"][20])


def test_stage_edges_exclude_cells_without_training_means(mf):
    xyz = np.zeros(3)
    assert mf.stage_edges({10: {"a": xyz, "b": xyz}}, {10: dict.fromkeys("abc", xyz)}, (10,)) == {
        10: [("a", "b")]
    }


def test_scoring_module_has_no_membrane_dependencies(mf):
    source = inspect.getsource(mf)
    assert not any(token in source for token in ("read_stat_csv", "envelope", "load_harness_data", "import evaluate"))


def test_source_tables_read_only_registered_inputs(mf, monkeypatch, tmp_path):
    monkeypatch.setattr(mf, "REPO_ROOT", tmp_path)
    derived = tmp_path / "data/derived"
    derived.mkdir(parents=True)
    config = tmp_path / "configs/registration/m1_registration.yaml"
    config.parent.mkdir(parents=True)
    rs = {s: s / 3 for s in STAGES_MIN}
    config.write_text(yaml.safe_dump({"stages": {"r_s_centered_um": rs}}))
    table = pd.DataFrame([(e, s, float(s), "a") for e in (*reversed(CV_I0), "Sample04")
                          for s in reversed(STAGES_MIN)], columns=["embryo", "frame", "t_min", "cell"])
    paths = [derived / f"{name}.csv" for name in ("trajectories", "cells", "events")]
    for path in paths:
        table.to_csv(path, index=False)
    opened = []
    allowed = {*paths, config}

    def track(opener):
        def open_file(file, *args, **kwargs):
            path = Path(file)
            assert path in allowed
            opened.append(path)
            return opener(file, *args, **kwargs)
        return open_file

    monkeypatch.setattr(Path, "open", track(Path.open))
    monkeypatch.setattr("builtins.open", track(open))
    # Keep pandas' CPU-capacity discovery outside the input-file assertion.
    if hasattr(pd.options.mode, "max_threads"):
        with pd.option_context("mode.max_threads", 1):
            source = mf.load_source_tables()
    else:
        source = mf.load_source_tables()
    assert set(opened) == set(source.input_paths) == allowed
    assert len(opened) == 4
    assert source.rs_map == rs
    expected = table[table.embryo.isin(CV_I0)].reset_index(drop=True)
    for observed in (source.traj_df, source.cells_df, source.events_df):
        pd.testing.assert_frame_equal(observed, expected)


@pytest.mark.parametrize("fault, message", [
    (None, None), ("value", "p3_local_macro"), ("field", "missing field"),
    ("missing", "missing"), ("extra", "extra"), ("duplicate", "duplicate"),
    ("finite", "p3_local_by_stage"),
])
def test_archived_row_comparison(driver, fault, message):
    row = dict.fromkeys(driver.COMPARED_FIELDS, 1.0)
    row.update(fold_id=101, embryo="Sample06", generator="R", p3_local_by_stage={10: np.nan})
    old = [{**row, "p3_local_by_stage": {"10": None}}]
    new = [row.copy()]
    if fault == "value":
        new[0]["p3_local_macro"] = 1.01
    elif fault == "field":
        del new[0]["p3_local_macro"]
    elif fault == "missing":
        new.clear()
    elif fault == "extra":
        new.append({**row, "embryo": "Sample12"})
    elif fault == "duplicate":
        new.append(row.copy())
    elif fault == "finite":
        new[0]["p3_local_by_stage"] = {10: 0.0}
    expected = {(101, "Sample06", "R")}
    if message:
        with pytest.raises(ValueError, match=message) as exc:
            driver.compare_archive_rows(old, new, expected)
        if fault in ("value", "field", "finite"):
            assert "(101, 'Sample06', 'R')" in str(exc.value)
    else:
        assert driver.compare_archive_rows(old, new, expected) == 1


def test_names_precheck_flags_graph_and_chirality(driver, du):
    track_names = {}
    for embryo in du.DU_ALL:
        rows = [(1, c) for c in FOUR_CELLS]
        rows += [(2, c) for c in ("ABal", "ABar", "ABpl", "ABpr") if (embryo, c) != ("EMB08", "ABpl")]
        for stage in STAGES_MIN[:-1] if embryo == "EMB25" else STAGES_MIN:
            cells = ("a", "x") if (embryo, stage) == ("EMB07", 20) else ("a", "b")
            rows.extend((1 + stage * 8 // 10, cell) for cell in cells)
        track_names[embryo] = pd.DataFrame(rows, columns=["frame", "cell"]).assign(embryo=embryo)
    rows, failures = driver.check_names(lambda embryo: track_names[embryo],
                                        {s: {"a", "b", "x"} for s in STAGES_MIN})
    assert rows.loc[(rows.embryo == "EMB07") & (rows.stage_min == 20), "fold_nodes"].item() == 1
    assert rows.loc[rows.embryo == "EMB25", "fold_nodes"].isna().all()
    assert len(failures) == 2
    assert any(f["embryo"] == "EMB07" and f["stage_min"] == 20 for f in failures)
    assert any(f["embryo"] == "EMB08" and "ABpl" in f["check"] for f in failures)


def test_real_open_group_and_lr(du, mf):
    paths = [du.RAW_DIR / "extracted" / f"WT-{e}.txt" for e in du.DU_OPEN]
    paths.extend(mf.REPO_ROOT / f"data/derived/{name}.csv" for name in ("trajectories", "cells", "events"))
    paths.append(mf.REPO_ROOT / "configs/registration/m1_registration.yaml")
    if not all(path.is_file() for path in paths):
        pytest.skip("Open Du or source trajectories are unavailable")
    tables = du.build_du_tables(du.DU_OPEN)
    assert all(du.chirality_pairs(e.traj_df)["passed"] for e in tables.embryos.values())
    result = du.stage_lr_ratio(tables.traj_df, mf.load_source_tables().traj_df)
    assert result["c"] == du.LR_COEFFICIENT
