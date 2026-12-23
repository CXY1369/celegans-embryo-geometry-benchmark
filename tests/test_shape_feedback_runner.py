import builtins
import inspect
import io
import itertools
import json
import multiprocessing
import os
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import pytest
import yaml

from embryo4d.audit.eval_facts import fold_scale
from embryo4d.eval import shape_feedback_score as score
from embryo4d.geometry import shape_feedback_geom as geom
from embryo4d.io.read_gate import GateRefusal, ReadGate
from embryo4d.models import shape_feedback as model
from scripts import run_shape_feedback as runner
from test_three_arm_model import synthetic_tables


@pytest.fixture
def geometry_layout():
    trajectory, cells, events, widths = synthetic_tables(6)
    rename = {e: f"Sample{i+5:02}" for i, e in enumerate(sorted(trajectory.embryo.unique()))}
    for table in (trajectory, cells, events):
        table.embryo = table.embryo.map(rename)
    trajectory.loc[:, runner.XYZ] *= .16
    event_xyz = [name for name in events if name.startswith(("mother_end_", "d1_birth_", "d2_birth_"))
                 and name[-3:] in {"_ap", "_lr", "_dv"}]
    events.loc[:, event_xyz] *= .16
    widths = {rename[key]: value for key, value in widths.items()}
    return trajectory, cells, events, widths


def _json(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(values))


def _build_fixture(root, out, layout, *, change=False):
    traj, cells, events, widths = layout
    traj, events = traj.copy(), events.copy()
    embryos = tuple(sorted(widths))
    dataset, derived, runs = root / "dataset", root / "data/derived", root / "runs"
    derived.mkdir(parents=True)
    (runs / "transition_facts").mkdir(parents=True)
    (runs / "three_arm_eval").mkdir()
    (runs / "boundary_audit").mkdir()
    cfg_file = root / "configs/paths.local.yaml"
    cfg_file.parent.mkdir()
    other = ("cd_dir", "dataset_h_zip", "standard_ds1_dir", "standard_ds1_frame1_mat",
             "standard_ds1_cellname_mat", "supplementary_data_1_xlsx", "supplementary_data_2_xlsx", "reports_dir")
    cfg_file.write_text(yaml.safe_dump({"paths": dict(
        dataset_g_dir=str(dataset), derived_dir=str(derived), runs_dir=str(runs),
        **{key: str(root / "unused") for key in other}),
        "dataset": dict(embryos=list(embryos), dt_min_group1=1.39, seg_voxel_um=.25)}))
    dictionary = {name: i for i, name in enumerate(sorted(traj.cell.unique()), 1)}
    dataset.mkdir()
    (dataset / "name_dictionary.csv").write_text(
        ",0\n" + "".join(f"{label},{name}\n" for name, label in dictionary.items()))
    candidates = model.candidate_steps(traj)
    landmarks, shells, frame_rows, seg_centers = {}, [], [], []
    if change:
        held_future = traj.embryo.eq("Sample05") & traj.t_min.gt(0)
        traj.loc[held_future, runner.XYZ] += [.1, .45, .1]
        event_coordinates = [name for name in events if name.endswith(("_ap", "_lr", "_dv"))]
        events.loc[events.embryo.eq("Sample05"), event_coordinates] *= -40.
    for e in embryos:
        rows = traj.loc[traj.embryo.eq(e)]
        clock, f50 = runner._clock(rows)
        start = int(rows.loc[rows.t_min.eq(0), "frame"].iloc[0])
        landmarks[e] = dict(early=start+4, late=start+9)
        transform = dict(frame_t0=start, origin_um=[1., 1., 1.], rotation_seg_to_body=np.eye(3).tolist())
        _json(derived / f"transforms/{e}.json", transform)
        _json(derived / f"m1/embryo_envelope/{e}.json", {"t0": widths[e]})
        segdir = dataset / e / "SegCell"
        segdir.mkdir(parents=True)
        for fr in sorted({start, *candidates[e], *landmarks[e].values()}):
            raw = np.zeros((10, 10, 10), dtype=np.int16)
            names = sorted(clock[fr])
            if fr == start:
                grid_points = [(2, 2, 2), (2, 2, 4), (2, 4, 2), (4, 2, 2)]
            else:
                grid_points = list(itertools.product((2, 4, 6), repeat=3))[: min(len(names), 6)]
                if change and e == "Sample05":
                    grid_points = [tuple(8-i for i in point) for point in grid_points]
            for name, point in zip(names, grid_points):
                raw[point] = dictionary[name]
                xyz = np.asarray(point) * .25 - 1.
                seg_centers.append(dict(embryo=e, frame=fr, cell=name, n_voxels=1,
                                        ap=xyz[0], lr=xyz[1], dv=xyz[2]))
            if fr == start:
                shells.append(dict(embryo=e, shell="F2", shell_points=int(geom.shell_f2(raw).sum())))
            nib.save(nib.Nifti1Image(raw, np.eye(4)), segdir / f"{e}_{fr:03}_segCell.nii.gz")
        for time, fr in landmarks[e].items():
            frame_rows.append(dict(embryo=e, landmark=time, frame=fr, init_frame=start, f50=f50, f24=start+4,
                                   n_nuc=len(clock[fr]), t_min=(fr-start)*1.39))
    scales, edges, old = [], [], []
    for e, time_frames in landmarks.items():
        for time, fr in time_frames.items():
            groups = {other: runner._positions(traj.loc[traj.embryo.eq(other) & traj.frame.eq(ff[time])])
                      for other, ff in landmarks.items()}
            observed = groups.pop(e)
            potential, name_tab = fold_scale(groups, set(observed), m_min=5)
            filtered = potential.loc[potential.kept & potential.in_heldout]
            for edge in filtered.to_dict("records"):
                edges.append(dict(fold=e, landmark=time, m_min=5, **edge))
            scales.append(dict(fold=e, landmark=time, m_min=5, n_edges_eval=len(filtered),
                               B_eval_um=filtered.B_e_um.mean(),
                               Bcell_eval_um=name_tab.loc[name_tab.in_heldout, "B_c_um"].mean()))
            old.append(dict(arm="N", fold=e, landmark=time, es_um=0., a=0., e=0., n_edges=len(filtered),
                            b_eval_um=filtered.B_e_um.mean()))
    traj.to_csv(derived / "trajectories.csv", index=False)
    cells.to_csv(derived / "cells.csv", index=False)
    events.to_csv(derived / "events.csv", index=False)
    for relative, rows in (
        ("data/derived/seg_centroids.csv", seg_centers), ("runs/boundary_audit/shells.csv", shells),
        ("runs/transition_facts/position_frames_24_49.csv", frame_rows),
        ("runs/transition_facts/position_edges_24_49.csv", edges),
        ("runs/transition_facts/position_folds_24_49.csv", scales), ("runs/three_arm_eval/by_fold.csv", old)
    ):
        pd.DataFrame(rows).to_csv(root / relative, index=False)
    return runner._bootstrap(root, out, {}, clocks=True)


def _csv_equal(first, second, *, exclude=("seconds",)):
    tables = [pd.read_csv(path, float_precision="round_trip").drop(columns=list(exclude), errors="ignore")
              for path in (first, second)]
    pd.testing.assert_frame_equal(*tables, check_exact=True)
    for name in tables[0].select_dtypes("floating"):
        assert model.bitwise_equal(tables[0][name].to_numpy(), tables[1][name].to_numpy())


def _archive_equal(first, second):
    with np.load(first) as left, np.load(second) as right:
        assert left.files == right.files
        assert all(model.bitwise_equal(left[key], right[key]) for key in left.files)


def test_heldout_future_geometry_positions_and_event_coordinates_do_not_leak(tmp_path, geometry_layout):
    stages = [_build_fixture(tmp_path / str(i), tmp_path / f"out{i}", geometry_layout, change=bool(i))
              for i in range(2)]
    held = "Sample05"
    for stage in stages:
        for embryo in stage.embryos:
            runner.cache_task(stage, embryo)
        runner.advance_task(stage, held, m=2)
    a, b = [stage.out_root / "advance" / held for stage in stages]
    assert (a / "fit.json").read_bytes() == (b / "fit.json").read_bytes()
    for key in ("nhat", "train_diag", "kappa_excluded", "steps_F"):
        _csv_equal(a / f"{key}.csv", b / f"{key}.csv")
    for arm in ("F", "N"):
        _archive_equal(a / f"traj_{arm}.npz", b / f"traj_{arm}.npz")
    gates = [ReadGate("advance", held, **stage.gate_args()) for stage in stages]
    for first, second in zip(*(gate.heldout_schedule_inputs() for gate in gates), strict=True):
        pd.testing.assert_frame_equal(first, second, check_exact=True)
        for column in first.select_dtypes("floating"):
            assert model.bitwise_equal(first[column].to_numpy(), second[column].to_numpy())
    for gate in gates:
        gate.close()


def test_one_and_two_workers_produce_bitwise_scientific_outputs(tmp_path, geometry_layout):
    initial = _build_fixture(tmp_path / "repo", tmp_path / "first", geometry_layout)
    from dataclasses import replace
    stages = [initial, replace(initial, out_root=tmp_path / "second")]
    one, two = [runner._stages(stage, workers, m=2) for stage, workers in zip(stages, (1,2), strict=True)]
    for i, fold in enumerate(initial.embryos):
        a, b = [stage.out_root / "advance" / fold for stage in stages]
        for arm in ("F", "N"):
            _archive_equal(a / f"traj_{arm}.npz", b / f"traj_{arm}.npz")
        _csv_equal(a / "train_diag.csv", b / "train_diag.csv")
        _csv_equal(a / "steps_F.csv", b / "steps_F.csv")
        assert (a / "fit.json").read_bytes() == (b / "fit.json").read_bytes()
        for key in one[i]:
            l, r = [pd.DataFrame.from_records(result[i][key]).drop(columns=["seconds"], errors="ignore")
                    for result in (one, two)]
            pd.testing.assert_frame_equal(l, r, check_exact=True)
            for column in l.select_dtypes("floating"):
                assert model.bitwise_equal(l[column].to_numpy(), r[column].to_numpy())


def _intercept_child(stage, queue):
    project, output = stage.repo_root, stage.out_root
    observed = set()

    def intercept(name, original):
        def check(file, *args, **kwargs):
            if isinstance(file, (str, os.PathLike)):
                path = Path(file).absolute()
                in_scope = path.is_relative_to(project) or path.is_relative_to(output)
                mode = kwargs.get("mode", args[0] if name in {"open", "io", "Path"} and args else "r")
                if in_scope and not any(flag in str(mode) for flag in "wax+"):
                    if not any(frame.frame.f_globals.get("__name__") == "embryo4d.io.read_gate"
                               for frame in inspect.stack(context=0)[1:]):
                        raise AssertionError(f"read bypassed the gate: {name} {path}")
                    observed.add(name)
            return original(file, *args, **kwargs)
        return check

    original = [(builtins, "open", "open"), (io, "open", "io"), (Path, "open", "Path"),
                (np, "load", "numpy"), (pd, "read_csv", "pandas"), (nib, "load", "nibabel")]
    try:
        for mod, attr, label in original:
            setattr(mod, attr, intercept(label, getattr(mod, attr)))
        for embryo in stage.embryos:
            runner.cache_task(stage, embryo)
        runner.advance_task(stage, "Sample05", m=2)
        runner.score_task(stage, "Sample05", m=2)
        gate = ReadGate("advance", "Sample05", **stage.gate_args())
        with pytest.raises(GateRefusal):
            gate.read_csv("runs/three_arm_eval/trajectories/old.csv")
        queue.put(sorted(observed))
    except BaseException:
        import traceback
        queue.put(traceback.format_exc())


def test_small_run_intercepts_all_workspace_reads_in_child(tmp_path, geometry_layout):
    stage = _build_fixture(tmp_path / "repo", tmp_path / "out", geometry_layout)
    ctx = multiprocessing.get_context("spawn")
    queue = ctx.Queue()
    process = ctx.Process(target=_intercept_child, args=(stage, queue))
    process.start()
    observed = queue.get(timeout=120)
    process.join(timeout=10)
    assert process.exitcode == 0 and isinstance(observed, list), observed
    assert {"Path", "numpy", "pandas", "nibabel"} <= set(observed)


def test_precheck_and_dev_n_skip_geometry_fitting_and_cache(tmp_path, geometry_layout, monkeypatch):
    stage = _build_fixture(tmp_path / "repo", tmp_path / "out", geometry_layout)
    monkeypatch.delenv("EMBRYO4D_CONFIG", raising=False)
    def forbidden(*args, **kwargs):
        pytest.fail("geometry or cache on N-only path")
    for name in ("solve", "decode", "shell_f2", "shell_points", "build_plan", "cache_step"):
        monkeypatch.setattr(geom, name, forbidden)
    monkeypatch.setattr(model, "fit_kappa", forbidden)
    monkeypatch.setattr(ReadGate, "read_segcell", forbidden)
    original = ReadGate.read_csv
    def read(gate, key, **kwargs):
        if key.startswith("cache_"):
            forbidden()
        return original(gate, key, **kwargs)
    monkeypatch.setattr(ReadGate, "read_csv", read)
    checked = runner._precheck(stage.repo_root, hashes={}, n_folds=len(stage.embryos),
                                n_candidates=sum(map(len, stage.candidates.values())))
    assert checked.candidates == stage.candidates
    (stage.repo_root / "runs/shape_feedback").mkdir()
    with pytest.raises(runner.frozen.Refusal):
        runner._precheck(stage.repo_root, hashes={}, n_folds=len(stage.embryos))
    with pytest.raises(runner.frozen.Refusal):
        runner.dev_n(stage.repo_root, stage.repo_root / "out", hashes={})
    original_repro = score.n_reproduction
    def use_synthetic_archive(rows, old_rows, **kwargs):
        return original_repro(rows, rows, **kwargs)
    monkeypatch.setattr(score, "n_reproduction", use_synthetic_archive)
    result = runner.dev_n(stage.repo_root, tmp_path / "dev", hashes={})
    assert result["trajectories"] == 32 and result["score_match"] and result["bitwise"]


def test_snapshot_includes_correction_and_frozen_code_without_geometry(tmp_path, monkeypatch):
    stage = runner.Stage(tmp_path, None, tmp_path / "unused", ("Sample05",), {}, runner.FROZEN, {})
    digests = {f"code:{len(runner.EXEC_FILES) + i}": value
               for i, value in enumerate(runner.THREE_ARM_DIGESTS)}
    class Control:
        def sha256(self, key):
            return digests.get(key, "0" * 64)

        def close(self):
            pass

    def forbidden(*args, **kwargs):
        pytest.fail("geometry or kappa called while preparing lock snapshot")

    for name in ("solve", "decode", "shell_f2", "shell_points", "build_plan", "cache_step"):
        monkeypatch.setattr(geom, name, forbidden)
    monkeypatch.setattr(model, "fit_kappa", forbidden)
    monkeypatch.setattr(ReadGate, "read_segcell", forbidden)
    monkeypatch.setattr(ReadGate, "read_csv", forbidden)
    monkeypatch.setattr(runner, "_control", lambda stage: Control())
    monkeypatch.setattr(runner, "get_git_info", lambda root: dict(commit="test", branch="test", dirty=False))
    for key in runner.THREAD_ENV:
        monkeypatch.setenv(key, "1")
    snapshot = runner._snapshot(stage)
    assert snapshot["frozen_inputs"]["task_correction1"] == (
        "c9aca1b98ad007447c81bbe5fb01d3c69e217a4e48b37c24ffb4b1eb88779299")
    assert set(snapshot["execution_files"]) == set(runner.EXEC_FILES) | set(runner.frozen.EXEC_FILES)
    assert snapshot["workers"] == 6
    assert snapshot["threads"] == dict.fromkeys(runner.THREAD_ENV, "1")
    digests[f"code:{len(runner.EXEC_FILES)}"] = "0" * 64
    with pytest.raises(runner.frozen.Refusal):
        runner._snapshot(stage)
