import hashlib
import json
import multiprocessing
from pathlib import Path
from types import SimpleNamespace

import nibabel as nib
import numpy as np
import pandas as pd
import pytest

from embryo4d.eval.three_arm_driver import EVENT_COLUMNS
from embryo4d.io.read_gate import GateRefusal, ReadGate
from embryo4d.models.shape_feedback import InputStop


def _csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


@pytest.fixture
def files(tmp_path):
    runs, data, dataset = (tmp_path / rel for rel in ("runs", "data/derived", "dataset"))
    out = runs / "shape_feedback.tmp"
    cfg = SimpleNamespace(derived_dir=data, runs_dir=runs, dataset_g_dir=dataset)
    embryos = ("A", "B")
    common = dict(repo_root=tmp_path, cfg=cfg, out_root=out, embryos=embryos,
                  frame_t0={"A": 1, "B": 1}, candidate_frames={"A": frozenset({2}), "B": frozenset({2})})
    _csv(data / "trajectories.csv", [dict(embryo=e, frame=f, cell="ABa", t_min=f-1, cd_x=12,
                                         ap=10*f, lr=20*f, dv=30*f) for e in embryos for f in (1, 2, 3)])
    _csv(data / "events.csv", [dict(embryo=e, mother="ABa", daughter_1="ABaa", daughter_2="ABap",
                                    letter_axis="ap", mother_end_frame=2, birth_frame=3,
                                    mother_end_ap=88, t_div_min=2) for e in embryos])
    for name in ("cells", "seg_centroids"):
        _csv(data / f"{name}.csv", [dict(embryo=e, frame=1, cell="ABa", n_voxels=1, ap=45) for e in embryos])
    _csv(runs / "three_arm_eval/by_fold.csv",
         [dict(arm=a, fold=e) for a in ("F", "N", "L0_causal") for e in embryos])
    _csv(runs / "three_arm_eval/trajectories/old.csv", [{"forbidden": 1}])
    _csv(runs / "boundary_audit/shells.csv", [dict(embryo="A", shell="F2", shell_points=1)])
    for kind in ("frames", "edges", "folds"):
        _csv(runs / f"transition_facts/position_{kind}_24_49.csv", [dict(fold="A")])
    for e in embryos:
        for folder in ("transforms", "m1/embryo_envelope"):
            path = data / folder / f"{e}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text('{"frame_t0": 1}')
        _csv(out / f"kappa_cache/{e}_sites.csv", [dict(embryo=e, frame=2)])
        _csv(out / f"advance/{e}/nhat.csv", [dict(embryo=e, frame=2)])
        (out / f"advance/{e}/fit.json").write_text('{"g0": 2}')
        np.savez(out / f"advance/{e}/traj_N.npz", frames=np.array([1, 2]))
        seg = dataset / e / "SegCell"
        seg.mkdir(parents=True)
        for frame in (1, 2, 3):
            nib.save(nib.Nifti1Image(np.full((2, 2, 2), frame, dtype=np.int16), np.eye(4)),
                     seg / f"{e}_{frame:03}_segCell.nii.gz")
    (dataset / "name_dictionary.csv").write_text(",0\n1,ABa\n")
    (runs / "shape_feedback_lock.json").write_text('{"released": true}\n')
    return common


def test_gate_role_whitelists_and_cropping(files):
    cache = ReadGate("cache", None, **files)
    assert cache.read_segcell("B", 2).max() == 2
    assert cache.read_segcell("A", 1).max() == 1
    assert list(cache.read_csv("traj").embryo.unique()) == ["A", "B"]
    assert cache.read_name_dictionary() == {1: "ABa"}
    assert cache.read_json("transform:B") == {"frame_t0": 1}
    with pytest.raises(GateRefusal):
        cache.read_json("envelope:B")
    advance = ReadGate("advance", "A", **files)
    train, cells, events = advance.train_tables()
    assert all(set(table.embryo) == {"B"} for table in (train, cells, events))
    assert train.cd_x.eq(12).all() and events.mother_end_ap.eq(88).all()
    held_traj, held_ev = advance.heldout_schedule_inputs()
    assert held_traj.columns.to_list() == ["embryo", "frame", "cell", "t_min", "ap", "lr", "dv"]
    assert held_ev.columns.to_list() == ["embryo", *EVENT_COLUMNS]
    assert held_traj.loc[held_traj.frame.ne(1), ["ap", "lr", "dv"]].isna().all().all()
    assert held_traj.loc[held_traj.frame.eq(1), "ap"].iloc[0] == 10
    assert advance.read_json("envelope:B") == {"frame_t0": 1}
    assert list(advance.read_csv("seg_centroids")) == ["embryo", "frame", "cell", "n_voxels"]
    assert advance.read_csv("cache_sites:B").embryo[0] == "B"
    assert advance.read_segcell("A", 1).max() == 1
    score = ReadGate("score", "A", **files)
    score.set_landmarks((2, 3))
    assert score.read_segcell("A", 3).max() == 3
    assert score.read_csv("old_by_fold").to_dict("records") == [{"arm": "N", "fold": "A"}]
    assert score.read_csv("advance:nhat").embryo.tolist() == ["A"]
    assert score.read_json("advance:fit") == {"g0": 2}
    assert score.read_npz("advance:traj_N")["frames"].tolist() == [1, 2]
    for key in ("edges", "frames", "scales", "shells", "cells"):
        assert len(score.read_csv(key)) > 0
    control = ReadGate("control", None, **files)
    assert control.sha256("frames") == hashlib.sha256(
        (files["cfg"].runs_dir / "transition_facts/position_frames_24_49.csv").read_bytes()).hexdigest()
    assert control.read_json("lock") == {"released": True}
    for gate in (cache, advance, score, control):
        gate.close()
        with pytest.raises(GateRefusal):
            gate.read_csv("traj")


def test_gate_denies_disallowed_reads_before_open(files, monkeypatch):
    def forbidden(*a, **kw):
        pytest.fail("denied read was opened")
    for name in ("read_csv",):
        monkeypatch.setattr(pd, name, forbidden)
    monkeypatch.setattr(nib, "load", forbidden)
    gates = {end: ReadGate(end, fold, **files) for end, fold in
             (("advance","A"), ("score","A"), ("control",None), ("cache",None))}
    cases = [(gates["advance"].read_segcell, ("A", 2)), (gates["advance"].read_segcell, ("B", 3)),
             (gates["control"].read_segcell, ("A", 1)), (gates["cache"].read_segcell, ("A", 3)),
             (gates["advance"].read_csv, ("cache_sites:A",)), (gates["score"].read_csv, ("cache_sites:B",)),
             (gates["control"].read_csv, ("frames",)), (gates["advance"].read_csv, ("frames",)),
             (gates["advance"].read_csv, ("edges",)), (gates["advance"].read_csv, ("scales",)),
             (gates["advance"].read_csv, ("runs/three_arm_eval/trajectories/old.csv",)),
             (gates["advance"].read_csv, ("../traj",)), (gates["advance"].read_json, ("envelope:A",))]
    for method, args in cases:
        with pytest.raises(GateRefusal):
            method(*args)


def test_gate_rejects_file_directory_and_config_symlinks(files, monkeypatch):
    cfg = files["cfg"]
    frames = cfg.runs_dir / "transition_facts/position_frames_24_49.csv"
    frames.unlink()
    frames.symlink_to(cfg.runs_dir / "three_arm_eval/trajectories/old.csv")
    score = ReadGate("score", "A", **files)
    with pytest.raises(GateRefusal, match="symbolic link"):
        score.read_csv("frames")
    seg = cfg.dataset_g_dir / "A/SegCell"
    seg.rename(seg.with_name("original"))
    seg.symlink_to(seg.with_name("original"), target_is_directory=True)
    with pytest.raises(GateRefusal, match="symbolic link"):
        score.read_segcell("A", 1)
    cfg_path = files["repo_root"] / "config.yaml"
    cfg_path.symlink_to(cfg.runs_dir / "three_arm_eval/trajectories/old.csv")
    monkeypatch.setenv("EMBRYO4D_CONFIG", str(cfg_path))
    bootstrap = ReadGate("cache", None, **{**files, "cfg": None, "frame_t0": None})
    with pytest.raises(GateRefusal, match="symbolic link"):
        bootstrap.load_config()


def test_frozen_hash_before_crop_and_lock_bytes(files):
    advance = ReadGate("advance", "A", **files, expected_hashes={"traj": "0"*64})
    with pytest.raises(InputStop, match="SHA-256 mismatch"):
        advance.heldout_schedule_inputs()
    control = ReadGate("control", None, **files)
    digest = control.sha256("lock")
    assert control.lock_json("lock", digest) == (digest, {"released": True})
    contents = files["cfg"].runs_dir / "shape_feedback_lock.json"
    contents.write_text(json.dumps({"released": True}))
    with pytest.raises(InputStop):
        control.lock_json("lock", digest)


def _child_gate(files, queue):
    try:
        first = ReadGate("advance", "A", **files)
        assert first.read_csv("cache_sites:B").embryo[0] == "B"
        first.close()
        second = ReadGate("advance", "B", **files)
        failures = []
        for call in (lambda: second.read_csv("cache_sites:B"), lambda: second.read_csv("../trajectories"),
                     lambda: ReadGate("control", None, **files)):
            try:
                call()
            except GateRefusal:
                failures.append(1)
        queue.put(sum(failures))
    except BaseException as exc:
        queue.put(repr(exc))


def test_same_worker_changes_fold_and_cannot_create_control(files):
    context = multiprocessing.get_context("spawn")
    queue = context.Queue()
    process = context.Process(target=_child_gate, args=(files, queue))
    process.start()
    outcome = queue.get(timeout=25)
    process.join(timeout=10)
    assert process.exitcode == 0 and outcome == 3
