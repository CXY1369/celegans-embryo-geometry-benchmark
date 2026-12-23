import itertools
import json
import math
from pathlib import Path
import subprocess
from types import SimpleNamespace

import nibabel as nib
import numpy as np
import pandas as pd
import pytest

from embryo4d.io.read_gate import GateRefusal, ReadGate
from embryo4d.viz import glb
from scripts import build_demo as demo
from test_three_arm_model import make_fit


ROTATION = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
ORIGIN = [1.25, -2.0, 0.75]
LANDMARK_BODY = [-3.5, 0.25, 1.75]
LANDMARK_REGION = (slice(2, 5), slice(1, 5), slice(3, 8))
PERSISTENT = ["D" + "".join(letters) for letters in list(itertools.product("ap", repeat=6))[:46]] + ["P2"]
NAMES = {1: sorted([*PERSISTENT, "EMS"]), 2: sorted([*PERSISTENT, "E", "MS"]),
         3: sorted([*PERSISTENT, "E", "MS"]), 4: sorted([*PERSISTENT, "E", "MSa", "MSp"])}
INDEX_KEYS = {"dataset", "title", "labels", "voxel_um", "units", "axes", "traj_id", "frames", "nuclei",
              "cells", "trajectory_failure", "provenance"}
FRAME_KEYS = {"frame", "n_nuclei", "status", "iterations", "err_last", "n_zero", "glb"}
FAILURE_KEYS = ("frame", "substep", "where", "reason")


def _write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


def _write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def _event(embryo, mother, d1, d2, frame, axis):
    return dict(embryo=embryo, mother=mother, daughter_1=d1, daughter_2=d2, letter_axis=axis,
                mother_end_frame=frame, birth_frame=frame + 1)


@pytest.fixture
def synthetic_repo(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    dataset = root / "dataset"
    seg = dataset / demo.FOLD / "SegCell"
    seg.mkdir(parents=True)
    (root / "viewer/data").mkdir(parents=True)
    raw = np.zeros((22, 24, 28), dtype=np.int16)
    raw[2:20, 2:22, 2:26] = 1
    for code, (i, j, k) in enumerate(np.argwhere(raw[::2, ::2, ::2] > 0)[:len(NAMES[1])], 1):
        raw[2*i, 2*j, 2*k] = code
    nib.save(nib.Nifti1Image(raw, np.eye(4)), seg / f"{demo.FOLD}_001_segCell.nii.gz")
    dictionary = dataset / "name_dictionary.csv"
    dictionary.write_text(",0\n" + "".join(f"{i},{n}\n" for i, n in enumerate(NAMES[1], 1)))
    f2 = demo.geom.shell_f2(raw)
    for embryo in demo.EMBRYOS:
        _write_json(root / f"data/derived/transforms/{embryo}.json",
                    dict(frame_t0=1, rotation_seg_to_body=ROTATION, origin_um=ORIGIN))
    for embryo in demo.TRAIN:
        _write_json(root / f"data/derived/m1/embryo_envelope/{embryo}.json", dict(t0={"fixture": embryo}))

    def populate(sentinel):
        traj = []
        for fr, names in NAMES.items():
            for i, name in enumerate(names):
                ap, lr, dv = LANDMARK_BODY if name == "P2" else [i / 8, 1, 1]
                if fr != 1:
                    ap = lr = dv = sentinel
                traj.append(dict(embryo=demo.FOLD, frame=fr, cell=name, t_min=fr - 1, ap=ap, lr=lr, dv=dv))
        traj.extend(dict(embryo=e, frame=1, cell="EMS", t_min=0, ap=p, lr=p, dv=p)
                    for e, p in [*((e, 0) for e in demo.TRAIN), ("Sample04", sentinel)])
        events = [_event(demo.FOLD, "EMS", "MS", "E", 1, "none"),
                  _event(demo.FOLD, "MS", "MSa", "MSp", 3, "ap")]
        events.extend(_event(e, "EMS", "MS", "E", 1, "none") for e in demo.TRAIN)
        events.append(_event("Sample04", f"sentinel_{sentinel}", "MS", "E", 1, "none"))
        cells = [dict(embryo=e, cell="EMS", end_frame=1) for e in demo.EMBRYOS]
        cells.append(dict(embryo="Sample04", cell="EMS", end_frame=sentinel))
        volumes = [dict(embryo=e, frame=1, cell="EMS", n_voxels=8) for e in demo.EMBRYOS]
        volumes.append(dict(embryo="Sample04", frame=1, cell="EMS", n_voxels=sentinel))
        shells = [dict(embryo=demo.FOLD, shell="F2", shell_points=int(f2.sum())),
                  dict(embryo="Sample04", shell="F2", shell_points=sentinel)]
        inputs = dict(traj="data/derived/trajectories.csv", cells="data/derived/cells.csv",
                      events="data/derived/events.csv", seg_centroids="data/derived/seg_centroids.csv",
                      shells="runs/boundary_audit/shells.csv", names="dataset/name_dictionary.csv")
        for key, rows in zip(("traj", "cells", "events", "seg_centroids", "shells"),
                             (traj, cells, events, volumes, shells), strict=True):
            _write_csv(root / inputs[key], rows)
        monkeypatch.setattr(demo, "EXPECTED", {key: demo.sha256_file(root / rel) for key, rel in inputs.items()})

    populate(31815679)
    return SimpleNamespace(root=root, cfg=SimpleNamespace(dataset_g_dir=dataset), f2=f2, populate=populate,
                           out=root / "viewer/data/demo_baseline")


@pytest.fixture
def wiring(monkeypatch, synthetic_repo):
    calls = SimpleNamespace(fit=[], props=[], replay=[], gate=[], solve=[])
    original_prop = demo.model.FeedbackPropagator
    partial, replay = demo.replay_partial, demo.model.replay_feedback
    region = np.zeros_like(synthetic_repo.f2)
    region[LANDMARK_REGION] = True

    def fit_shared(tr, ce, ev, train, envelope):
        calls.fit.append(train)
        assert train == list(demo.TRAIN)
        assert all(set(table.embryo) == set(train) for table in (tr, ce, ev))
        assert envelope == {e: {"fixture": e} for e in train}
        return make_fit(demo.three_arm)

    def record_prop(fit, arm, kappa, c_fb, shell):
        calls.props.append((arm, kappa, c_fb, shell))
        return original_prop(fit, arm, kappa, c_fb, shell)

    def replay_partial(prop, sched, traj_id):
        calls.replay.append(("partial", traj_id))
        return partial(prop, sched, traj_id)

    def reference(prop, sched, traj_id):
        calls.replay.append(("reference", traj_id))
        answer = replay(prop, sched, traj_id)
        assert set(answer.positions) == set(NAMES)
        return answer

    class AuditedReadGate(ReadGate):
        def __init__(self, *args, **kwargs):
            assert not list(kwargs["out_root"].iterdir())
            assert kwargs["frame_t0"] is None
            super().__init__(*args, **kwargs)

        def set_frame_t0(self, value):
            calls.gate.append(("t0", value))
            super().set_frame_t0(value)

        def _locate(self, key, kind):
            calls.gate.append((kind, key))
            return super()._locate(key, kind)

        def read_segcell(self, embryo, frame):
            calls.gate.append(("segcell", (embryo, frame)))
            return super().read_segcell(embryo, frame)

        def close(self):
            calls.gate.append(("close", None))
            super().close()

    def solve(points, sites, targets, point_volume):
        assert point_volume == 0.125 and len(sites) == len(targets)
        calls.solve.append(len(sites))
        assigned = np.full(len(points), -1, dtype=int)
        last = region[synthetic_repo.f2]
        assigned[last] = len(sites) - 1  # P2 has the last row in each displayed frame.
        assigned[np.flatnonzero(~last)[:len(sites) - 1]] = np.arange(len(sites) - 1)
        return None, assigned, dict(status="converged", iterations=1, err_last=0.0, n_zero=0)

    monkeypatch.setattr(demo.three_arm, "fit_shared", fit_shared)
    monkeypatch.setattr(demo.model, "FeedbackPropagator", record_prop)
    monkeypatch.setattr(demo.geom, "check_sites", lambda sites: None)
    monkeypatch.setattr(demo, "free_power", solve)
    monkeypatch.setattr(demo, "ReadGate", AuditedReadGate)
    monkeypatch.setattr(demo, "replay_partial", replay_partial)
    monkeypatch.setattr(demo.model, "replay_feedback", reference)
    return calls


def _check_json(value):
    if isinstance(value, dict):
        assert not {"score", "dice", "es", "R", "embryo"} & value.keys()
        for child in value.values():
            _check_json(child)
    elif isinstance(value, list):
        for child in value:
            _check_json(child)
    elif isinstance(value, (int, float)):
        assert math.isfinite(value)


def _published(repo, out=None):
    out = out or repo.out
    assert not out.with_name(out.name + ".tmp").exists()
    index = json.loads((out / "index.json").read_text())
    assert index.keys() == INDEX_KEYS
    assert all(entry.keys() == FRAME_KEYS for entry in index["frames"])
    assert all(cell.keys() == {"mother", "birth_frame", "end_frame", "group"} for cell in index["cells"].values())
    assert index["provenance"].keys() == {"commit", "dirty", "script_sha256", "train", "fold"}
    assert index["provenance"]["train"] == list(demo.TRAIN)
    assert index["provenance"]["fold"] == demo.FOLD
    if index["trajectory_failure"] is not None:
        assert index["trajectory_failure"].keys() == set(FAILURE_KEYS)
    assert {p.name for p in out.iterdir()} == {"index.json"} | {e["glb"] for e in index["frames"] if e["glb"]}
    _check_json(index)
    return index


def _run(repo, out=None):
    return demo.build(out or repo.out, repo_root=repo.root, cfg=repo.cfg)


def test_constants():
    assert demo.FOLD == "Sample05"
    assert demo.TRAIN == tuple(f"Sample{i:02d}" for i in range(6, 21))
    assert demo.EMBRYOS == (demo.FOLD, *demo.TRAIN) and "Sample04" not in demo.EMBRYOS
    assert demo.TRAJ_ID == 32 and demo.TRAJ_ID not in range(demo.three_arm.M_TRAJ)
    assert demo.TITLE == "几何基线 · 无反馈轨迹的静态划分"
    assert demo.LINE1 == "几何基线，非预测验证｜给定真实起点和分裂日程的单次核轨迹示意"
    assert demo.LINE2 == "细胞区域是同一只起始壳内按核位置和递推体积做的逐帧静态划分，不是测得的细胞形状，也不是生长过程"


def test_build_wiring(synthetic_repo, wiring):
    summary = _run(synthetic_repo, "viewer/data/demo_baseline")
    index = _published(synthetic_repo)
    assert index["dataset"] == "demo_baseline" and index["traj_id"] == 32
    assert (index["title"], index["labels"]) == (demo.TITLE, [demo.LINE1, demo.LINE2])
    assert [e["frame"] for e in index["frames"]] == [1, 2, 3]
    assert [e["n_nuclei"] for e in index["frames"]] == [48, 49, 49]
    assert summary["frame_t0"] == 1 and summary["f50"] == 4
    assert summary["missing_shares"] == 2 and summary["comparison"] == "bitwise_equal"
    assert wiring.fit == [list(demo.TRAIN)]
    assert wiring.props == [("N", 0, 0, None)] * 2
    assert wiring.replay == [("partial", 32), ("reference", 32)]
    assert wiring.solve == [48, 49, 49]
    assert wiring.gate == [
        *(("json", f"transform:{e}") for e in demo.EMBRYOS), ("t0", dict.fromkeys(demo.EMBRYOS, 1)),
        *(("csv", table) for table in ("traj", "cells", "events", "traj", "events")),
        *(("json", f"envelope:{e}") for e in demo.TRAIN),
        ("segcell", (demo.FOLD, 1)), ("names", "names"), ("csv", "shells"),
        ("json", f"transform:{demo.FOLD}"), ("csv", "seg_centroids"), ("close", None),
    ]


def test_heldout_and_sample04_sentinels(synthetic_repo, wiring):
    _run(synthetic_repo)
    first = _published(synthetic_repo)
    synthetic_repo.populate(71632849)
    other = synthetic_repo.out.with_name("other")
    _run(synthetic_repo, other)
    second = _published(synthetic_repo, other)
    for index in (first, second):
        index.pop("provenance")
    assert json.dumps(first, allow_nan=False) == json.dumps(second, allow_nan=False)
    for path in synthetic_repo.out.glob("*.glb"):
        assert path.read_bytes() == (other / path.name).read_bytes()
    for directory in (synthetic_repo.out, other):
        for path in directory.iterdir():
            for sentinel in (31815679, 71632849):
                raw = path.read_bytes()
                assert str(sentinel).encode() not in raw
                assert np.array([sentinel], dtype="<f4").tobytes() not in raw
                assert np.array([sentinel], dtype="<f8").tobytes() not in raw


def test_scene_coordinates_and_stable_labels(synthetic_repo, wiring):
    _run(synthetic_repo)
    index = _published(synthetic_repo)
    assert (index["voxel_um"], index["units"], index["axes"]) == (0.5, "um", glb.SCENE_AXES)
    assert index["nuclei"]["1"][-1] == ["P2", -3.5, 1.75, -0.25]
    assert index["cells"]["P2"] == dict(mother=None, birth_frame=1, end_frame=3, group="early")
    assert index["cells"]["E"] == dict(mother="EMS", birth_frame=2, end_frame=3, group="E")
    assert "MSa" not in index["cells"] and "MSp" not in index["cells"]
    identifiers = []
    for fr in (1, 2):
        document, binary = glb.read_glb(synthetic_repo.out / f"frame_{fr:03}.glb")
        assert document["asset"]["extras"] == dict(dataset="demo_baseline", frame=fr, units="um", axes=glb.SCENE_AXES)
        assert ("E" in {node["name"] for node in document["nodes"]}) == (fr == 2)
        node = next(node for node in document["nodes"] if node["name"] == "P2")
        identifiers.append((node["name"], node["extras"]["label"]))
        position = document["meshes"][node["mesh"]]["primitives"][0]["attributes"]["POSITION"]
        accessor = document["accessors"][position]
        offset = document["bufferViews"][accessor["bufferView"]]["byteOffset"]
        vertices = np.frombuffer(binary, dtype="<f4", count=accessor["count"] * 3, offset=offset).reshape(-1, 3)
        # Scene coordinates from padded marching-cubes extents in (i, j, k):
        # (-0.5*j - 2, 0.5*k - 0.75, 1.25 - 0.5*i).
        np.testing.assert_allclose(vertices.min(axis=0), [-4.25, 0.5, -1.0], atol=1e-6)
        np.testing.assert_allclose(vertices.max(axis=0), [-2.25, 3.0, 0.5], atol=1e-6)
    assert identifiers[0] == identifiers[1]


@pytest.fixture
def replay_schedule():
    names = ("ABa", "EMS")
    after = ("ABa", "E", "MS")
    return demo.driver.Schedule(demo.FOLD, 1, 4, names, np.array([[0., -0., 0.], [2., 0., 0.]]),
                                {2: (("EMS", "MS", "E", "none"),)}, {1: names, 2: names, 3: after, 4: after})


def _prop():
    return demo.model.FeedbackPropagator(make_fit(demo.three_arm), "N", 0, 0, None)


def _fail_after_division(prop):
    substeps = prop.substeps

    def injected(state, t_next, n, table):
        if state.newborn:
            substeps(state, t_next, 1, table)
            raise demo.three_arm.Divergence("free", "synthetic second-half failure")
        return substeps(state, t_next, n, table)

    prop.substeps = injected
    return prop


def test_partial_replay_bitwise(replay_schedule):
    expected = demo.model.replay_feedback(_prop(), replay_schedule, demo.TRAJ_ID).positions
    actual, failure = demo.replay_partial(_prop(), replay_schedule, demo.TRAJ_ID)
    assert failure is None and actual.keys() == expected.keys()
    assert all(demo.model.bitwise_equal(actual[fr], expected[fr]) for fr in expected)


def test_partial_replay_failure_prefix(replay_schedule):
    expected = demo.model.replay_feedback(_prop(), replay_schedule, demo.TRAJ_ID).positions
    actual, failure = demo.replay_partial(_fail_after_division(_prop()), replay_schedule, demo.TRAJ_ID)
    with pytest.raises(demo.driver.ReplayDivergence) as caught:
        demo.model.replay_feedback(_fail_after_division(_prop()), replay_schedule, demo.TRAJ_ID)
    assert set(actual) == {1, 2}
    assert all(demo.model.bitwise_equal(actual[fr], expected[fr]) for fr in actual)
    assert failure == {key: getattr(caught.value, key) for key in FAILURE_KEYS}
    assert failure["substep"] == 6


def test_clock_mismatch_is_not_a_replay_failure(replay_schedule, monkeypatch):
    prop = _prop()

    def fail(*args):
        raise demo.driver.ClockMismatch("injected clock mismatch")

    monkeypatch.setattr(prop, "begin_step", fail)
    with pytest.raises(demo.driver.ClockMismatch, match="injected clock mismatch"):
        demo.replay_partial(prop, replay_schedule, demo.TRAJ_ID)


@pytest.mark.parametrize("failure_at", ["start", "last"])
def test_failed_trajectory_is_published(failure_at, synthetic_repo, wiring, monkeypatch):
    original = demo.model.FeedbackPropagator

    def recorder(*args):
        prop = original(*args)
        if failure_at == "last":
            substeps = prop.substeps

            def fail_last(state, t_next, n, table):
                if t_next == 3 * demo.model.DT_MIN and state.newborn:
                    raise demo.three_arm.Divergence("interact", "final advance")
                return substeps(state, t_next, n, table)

            prop.substeps = fail_last
        else:
            def fail_start(*args):
                raise demo.model.TrajectoryFail("init", "start injection")

            prop.start = fail_start
        return prop

    monkeypatch.setattr(demo.model, "FeedbackPropagator", recorder)
    summary = _run(synthetic_repo)
    index = _published(synthetic_repo)
    assert wiring.props == [("N", 0, 0, None)] and wiring.replay == [("partial", 32)]
    assert summary["comparison"] == "not_applicable"
    if failure_at == "start":
        assert index["frames"] == [] and index["nuclei"] == index["cells"] == {}
        assert index["trajectory_failure"] == dict(frame=1, substep=0, where="init", reason="start injection")
        assert wiring.solve == []
    else:
        assert [e["frame"] for e in index["frames"]] == [1, 2, 3]
        assert index["trajectory_failure"] == dict(frame=3, substep=5, where="interact", reason="final advance")


@pytest.mark.parametrize(("status", "zero", "expected_meshes"), [
    ("converged", 1, 47), ("not_converged", 0, 48), ("not_converged", 2, 46),
    ("not_converged", 48, 0), ("infeasible", None, 0), ("bad_sites", None, 0),
])
def test_partition_states(status, zero, expected_meshes, synthetic_repo, wiring, monkeypatch):
    original = demo.free_power

    def injected(points, sites, targets, volume):
        if len(sites) != len(NAMES[1]):
            return original(points, sites, targets, volume)
        assert status != "bad_sites", "bad sites reached the solver"
        if status == "infeasible":
            return None, None, dict(status=status, iterations=np.nan, err_last=np.nan, n_zero=np.nan)
        _, assigned, _ = original(points, sites, targets, volume)
        assigned[(assigned >= 0) & (assigned < zero)] = -1
        return None, assigned, dict(status=status, iterations=12, err_last=.125, n_zero=zero)

    monkeypatch.setattr(demo, "free_power", injected)
    if status == "bad_sites":
        monkeypatch.setattr(demo.geom, "check_sites", lambda sites: "bad_sites" if len(sites) == 48 else None)
    base_mesher = demo.meshes.frame_meshes
    meshed = []

    def record_mesh(*args, **kwargs):
        meshes = base_mesher(*args, **kwargs)
        meshed.append(len(meshes))
        return meshes

    monkeypatch.setattr(demo.meshes, "frame_meshes", record_mesh)
    _run(synthetic_repo)
    index = _published(synthetic_repo)
    entry = index["frames"][0]
    assert entry["status"] == status and entry["n_zero"] == zero
    assert len(index["nuclei"]["1"]) == 48 and entry["n_nuclei"] == 48
    if expected_meshes:
        document, _ = glb.read_glb(synthetic_repo.out / entry["glb"])
        assert len(document["nodes"]) == expected_meshes
        assert meshed == [expected_meshes, 49, 49]
    else:
        assert entry["glb"] is None and meshed == [49, 49]
    assert (entry["iterations"], entry["err_last"]) == ((None, None) if zero is None else (12, .125))


@pytest.mark.parametrize("fault", ["write", "mesh_count", "nonfinite", "clock", "bitwise"])
def test_build_errors_keep_tmp(fault, synthetic_repo, wiring, monkeypatch):
    if fault == "write":
        original = glb.write_glb

        def write(path, meshes, *, extras):
            if extras["frame"] == 2:
                raise OSError("injected write failure")
            original(path, meshes, extras=extras)

        monkeypatch.setattr(glb, "write_glb", write)
        error = OSError
    elif fault == "mesh_count":
        monkeypatch.setattr(demo.meshes, "frame_meshes", lambda *a, **kw: [])
        error = demo.model.InputStop
    elif fault == "nonfinite":
        solver = demo.free_power

        def nonfinite(*args):
            weights, assigned, diag = solver(*args)
            return weights, assigned, {**diag, "err_last": np.inf}

        monkeypatch.setattr(demo, "free_power", nonfinite)
        error = ValueError
    elif fault == "clock":
        monkeypatch.setattr(demo.model, "propagate_counts", lambda *a: ({}, 0))
        error = demo.driver.ClockMismatch
    else:
        monkeypatch.setattr(demo.model, "bitwise_equal", lambda *a: False)
        error = demo.model.InputStop
    with pytest.raises(error):
        _run(synthetic_repo)
    tmp = synthetic_repo.out.with_name(synthetic_repo.out.name + ".tmp")
    assert not synthetic_repo.out.exists() and tmp.is_dir()
    assert (tmp / "frame_001.glb").exists() == (fault in {"write", "nonfinite"})
    assert not (tmp / "index.json").exists()
    assert wiring.gate[-1] == ("close", None)


@pytest.mark.parametrize("case", ["exists", "tmp_exists", "outside", "data_root", "parent_traversal",
                                  "link", "dangling", "link_ancestor", "dangling_tmp"])
def test_output_path_rejected_before_fit(case, synthetic_repo, wiring):
    repo = synthetic_repo
    out = repo.out
    tmp = out.with_name(out.name + ".tmp")
    if case == "exists":
        out.mkdir()
    elif case == "tmp_exists":
        tmp.mkdir()
    elif case == "outside":
        out = repo.root / "elsewhere"
    elif case == "data_root":
        out = out.parent
    elif case == "parent_traversal":
        out = f"{out.parent}/path/../{out.name}"
    elif case == "link":
        out.symlink_to(out.parent)
    elif case == "dangling":
        out.symlink_to(out.parent / "missing")
    elif case == "link_ancestor":
        link = out.parent / "link"
        link.symlink_to(out.parent)
        out = link / out.name
    else:
        tmp.symlink_to(out.parent / "missing")
    with pytest.raises((ValueError, FileExistsError)):
        _run(repo, out)
    assert not wiring.fit and not wiring.gate


def test_gate_refuses_sample04(synthetic_repo):
    repo = synthetic_repo
    gate = ReadGate("advance", demo.FOLD, repo_root=repo.root, out_root=repo.out, cfg=repo.cfg, embryos=demo.EMBRYOS)
    try:
        gate.set_frame_t0(dict.fromkeys(demo.EMBRYOS, 1))
        with pytest.raises(GateRefusal):
            gate.read_json("transform:Sample04")
        with pytest.raises(GateRefusal):
            gate.read_segcell("Sample04", 1)
    finally:
        gate.close()


def test_frozen_modules_unchanged():
    root = Path(__file__).resolve().parents[1]
    result = subprocess.check_output(["git", "diff", "--stat", "357412a", "--",
                                      "src/embryo4d/models", "src/embryo4d/geometry",
                                      "src/embryo4d/eval", "src/embryo4d/io", "src/embryo4d/viz",
                                      "src/embryo4d/config.py", "src/embryo4d/events", "src/embryo4d/manifest.py",
                                      "scripts/run_shape_feedback.py", "scripts/build_viewer_data.py"], cwd=root)
    assert result == b""
