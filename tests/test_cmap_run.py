"""CMap B1 contracts. Coordinate fixtures are entirely synthetic."""
from dataclasses import replace
import importlib
import json
import os

import numpy as np
import pandas as pd
import pytest
from scipy.stats import t as student_t

from embryo4d.external import cmap, du_confirm, du_roll
from embryo4d.external.du2019 import DuAxes
from embryo4d.eval.constants import STAGES_MIN, make_sample_seeds
from test_cmap import row, write


@pytest.fixture
def run():
    return importlib.import_module("embryo4d.external.cmap_run")


@pytest.fixture
def synth():
    return importlib.import_module("embryo4d.external.cmap_synth")


def test_open_once(tmp_path):
    root = tmp_path / "fake"
    embryo = cmap.EVAL[0]
    path = write(root, embryo, 1, [row("ABa")])
    marker = tmp_path / "marker.json"
    with pytest.raises(cmap.SealedDataError):
        cmap._read_file(path, coordinates=True)
    access = cmap.open_once(None, "a" * 64, root=root, marker_path=marker)
    assert json.loads(marker.read_text())["lock_sha256"] == "a" * 64
    assert marker.stat().st_mode & 0o777 == 0o600
    assert len(cmap.read_coordinates(embryo, root=root, access=access).kept) == 1
    with pytest.raises(FileExistsError):
        cmap.open_once(None, "a" * 64, root=root, marker_path=marker)
    for invalid in (None, replace(access)):
        with pytest.raises(cmap.SealedDataError):
            cmap.read_coordinates(embryo, root=root, access=invalid)
    with pytest.raises(cmap.SealedDataError):
        cmap.read_coordinates(embryo, root=tmp_path, access=access)
    marker.write_text("{}")
    with pytest.raises(cmap.SealedDataError):
        cmap.read_coordinates(embryo, root=root, access=access)
    marker.unlink()
    with pytest.raises(cmap.SealedDataError):
        cmap.read_coordinates(embryo, root=root, access=access)


def test_open_once_refuses_symlinks_and_real_root(tmp_path, monkeypatch):
    root = tmp_path / "real"
    marker = tmp_path / "registered"
    link = tmp_path / "link"
    monkeypatch.setattr(cmap, "RAW_DIR", root)
    monkeypatch.setattr(cmap, "MARKER_PATH", marker)
    monkeypatch.setattr(cmap, "BASE_DIR", tmp_path / "confirmation")
    link.symlink_to(tmp_path / "missing")
    with pytest.raises((FileExistsError, cmap.StartupFailure)):
        cmap.open_once(None, "a" * 64, root=tmp_path / "fake", marker_path=link)
    link.unlink()
    link.symlink_to(__file__)
    with pytest.raises((FileExistsError, cmap.StartupFailure)):
        cmap.open_once(None, "a" * 64, root=tmp_path / "fake", marker_path=link)
    for candidate in (tmp_path / "wrong", marker):
        with pytest.raises(cmap.StartupFailure):
            cmap.open_once(None, "a" * 64, root=root, marker_path=candidate)
        assert not candidate.exists()


@pytest.mark.skipif(not hasattr(os, "fork"), reason="fork unavailable")
def test_open_once_token_does_not_survive_fork(tmp_path):
    token = cmap.open_once(None, "a" * 64, root=tmp_path / "fake", marker_path=tmp_path / "marker")
    assert token in cmap._ISSUED
    pid = os.fork()
    if pid == 0:
        os._exit(bool(cmap._ISSUED))
    assert os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]) == 0


def test_group_folds(run):
    plans = run.folds(cmap.EVAL)
    assert [len(f.donors) for f in plans] == [5, 6, 7, 7, 7]
    for fold in plans:
        assert set(fold.donors) == set(cmap.EVAL) - set(cmap.GROUPS[fold.group])
        assert fold.scored == cmap.GROUPS[fold.group]
    plans = run.folds(cmap.EVAL[:-1])
    assert len(plans[0].scored) == 2
    assert plans[0].donors == run.folds(cmap.EVAL)[0].donors
    assert len(run.folds(set(cmap.EVAL) - set(cmap.GROUPS["G3"]))) == 4


def test_seed_table(run, monkeypatch):
    seeds = run.seed_table()
    assert len(seeds) == seeds.seed.nunique() == 512
    assert min(seeds.seed) == 23782540
    prior = set(du_confirm.seed_table(sorted((*du_confirm.du.DU_EVAL, *du_confirm.du.DU_EXTRA))).seed)
    prior.update(seed for base, ids in [(20261212, range(3, 11)), (20261401, range(1, 51))]
                 for i in ids for b in range(10, 14) for seed in make_sample_seeds(base, i, b, 16))
    assert not prior.intersection(seeds.seed)
    monkeypatch.setattr(run, "SEED_BASE", 20261401)
    with pytest.raises(ValueError, match="overlap"):
        run.seed_table()


def test_full_prior_seed_overlap(run):
    result = run.check_seed_overlap()
    assert result["n_prior"] == 6438912
    assert result["hits"] == result["plain_hits"] == []


def test_full_prior_seed_overlap_detects_collision(run, monkeypatch):
    monkeypatch.setattr(run, "PRIOR_BASES", (20261501,))
    with pytest.raises(ValueError, match="overlap"):
        run.check_seed_overlap()


def toy_axes(embryo, angle=0, *, shift=0, dt=None, held_cells=None):
    cells = ("ABal", "ABar", "ABpl", "ABpr", "EMS", "P2")
    shape = du_roll.rotate(np.array([[3, 2, 0], [3, -2, 0], [1, 2, 1],
                                     [1, -2, 1], [-4, 0, -2], [-6, 0, 1]]), angle)
    rows = [(embryo, c, 1, 0., *p) for c, p in zip(("ABa", "ABp", "EMS", "P2"), shape[[0, 2, 4, 5]])]
    for frame, stage in enumerate(STAGES_MIN, 2):
        time = frame * dt if dt is not None else stage + (shift if frame == 2 else 0)
        rows.extend((embryo, cell, frame, time, *point) for cell, point in zip(cells, shape)
                    if held_cells is None or cell in held_cells)
    traj = pd.DataFrame(rows, columns=["embryo", "cell", "frame", "t_min", *cmap.BODY])
    return DuAxes(embryo, 1, [1], np.eye(3), traj)


def test_angles_donor_only_and_known_truth(run, monkeypatch):
    names = cmap.EVAL[:5]
    angles = dict(zip(names, (17., -23., 35., -51., 68.)))
    axes = {e: toy_axes(e, a) for e, a in angles.items()}
    donors = {e: axes[e] for e in names[:3]}
    held = {e: axes[e] for e in names[3:]}
    fitted = run.fold_angles(donors, held)
    gauge = du_roll.circular_mean([-angles[e] for e in donors])
    for e, stages in (fitted.donor_nodes | fitted.held).items():
        assert all(abs(du_roll.wrap(angle - (-angles[e] - gauge))) < .1 for angle in stages.values())
    changed = run.fold_angles(donors, {**held, names[3]: toy_axes(names[3], 10.)})
    assert changed.held[names[4]] == fitted.held[names[4]]
    for stage in STAGES_MIN:
        for cell, point in fitted.templates[stage].items():
            np.testing.assert_array_equal(changed.templates[stage][cell], point)
    with pytest.raises(ValueError, match="overlap"):
        run.fold_angles(donors, {names[0]: donors[names[0]]})
    with pytest.raises(run.FoldFailure) as fail:
        run.fold_angles(donors, {names[3]: toy_axes(names[3], held_cells={"EMS", "P2"})})
    assert (fail.value.step, fail.value.stage) == ("held_angle", 10)
    original = du_roll.fit_stage_template
    monkeypatch.setattr(du_roll, "fit_stage_template",
                        lambda values: replace(fit := original(values), angles={e: 42. for e in fit.angles}))
    assert set(run.fold_angles(donors, held).donor_nodes[names[0]].values()) == {42.}


def test_fold_propagates_template_failure(run, monkeypatch):
    fold = run.folds(cmap.EVAL)[0]
    axes = {e: toy_axes(e) for e in cmap.EVAL}

    def fail(values):
        raise du_roll.TemplateFailure("fixture")

    monkeypatch.setattr(du_roll, "fit_stage_template", fail)
    with pytest.raises(run.FoldFailure) as error:
        run.run_fold(fold, axes, seeds=run.seed_table())
    assert (error.value.step, error.value.stage, error.value.reason) == ("template", 10, "fixture")
    assert fold.group in str(error.value)


def test_fold_tolerance_clock_record_and_sampling(run, monkeypatch):
    fold = run.Fold("G3", ("WT_Sample1", "WT_Sample4", "WT_Sample6"), ("WT_Sample2",))
    axes = {e: scaled_axes(e, 1. + idx / 10, angle=15. if e in fold.scored else 0., shift=.72)
            for idx, e in enumerate((*fold.donors, *fold.scored))}
    original_select, original_query, original_draw = run.select_eval_frames, run._prepare_query, run.sample_arms
    original_events, original_train = cmap.build_embryo_cells_and_events, cmap.prepare_train_tables
    calls, draws, clocks, training, event_tracks, queries = [], [], {}, [], {}, []

    def select(*a, **kw):
        calls.append(kw["tol_min"])
        return original_select(*a, **kw)

    def query(*a, **kw):
        calls.append(kw["tol_min"])
        result = original_query(*a, **kw)
        queries.append(result)
        return result

    def events(e, *a, **kw):
        clocks[e] = kw["dt_min"]
        event_tracks[e] = a[0]
        return original_events(e, *a, **kw)

    def train(*a, **kw):
        training.append(kw["dt_by_embryo"])
        return original_train(*a, **kw)

    def sample(arms, inputs, seeds, stage_map):
        draws.append(seeds)
        return original_draw(arms, inputs, seeds, stage_map)

    for name, function in [("select_eval_frames", select), ("_prepare_query", query), ("sample_arms", sample)]:
        monkeypatch.setattr(run, name, function)
    monkeypatch.setattr(cmap, "build_embryo_cells_and_events", events)
    monkeypatch.setattr(cmap, "prepare_train_tables", train)
    seeds = run.seed_table()
    result = run.run_fold(fold, axes, seeds=seeds, describe=True)
    assert set(calls) == {.75}
    assert clocks == {e: cmap.DT[e] for e in axes}
    assert training[-1] == {e: cmap.DT[e] for e in fold.donors}
    assert set(result.reporting) >= {"angles", "context", "train", "queries"}
    assert set(result.record) >= {"templates", "templates_sha256", "angles", "deltas", "fit_diagnostics"}
    e = fold.scored[0]
    pd.testing.assert_frame_equal(event_tracks[e], axes[e].traj_df)
    held_query, _ = result.reporting["queries"][e]
    assert held_query.inputs is queries[0].inputs and held_query.edges is queries[0].edges
    assert not np.array_equal(held_query.truth[10]["ABal"], queries[0].truth[10]["ABal"])
    assert len({r["edges_sha256"] for r in result.record["rows"]}) == 1
    for b, used in zip(run.BLOCKS, draws, strict=True):
        expected = seeds.loc[(seeds.embryo == fold.scored[0]) & (seeds.block == b), "seed"].tolist()
        assert used == dict.fromkeys(run.ARMS, expected)
    radii = result.record["r_s_centered_um"]
    for item, (control, corr) in zip(result.record["deltas"], zip(result.record["rows"][::2], result.record["rows"][1::2])):
        assert item["local_um"] == pytest.approx(np.mean([
            radii[s] * (corr["p3_local_by_stage"][s] - control["p3_local_by_stage"][s]) for s in STAGES_MIN
        ]), abs=1e-12)
    overrides = dict.fromkeys(axes, 1.5)
    known = replace(result.reporting["angles"], donor_nodes={d: dict.fromkeys(STAGES_MIN, 9.) for d in fold.donors})
    run.run_fold(fold, axes, seeds=seeds, dt=overrides, angles=known)
    assert clocks == overrides
    assert training[-1] == dict.fromkeys(fold.donors, 1.5)
    for donor in fold.donors:
        assert not event_tracks[donor][cmap.BODY].equals(axes[donor].traj_df[cmap.BODY])
    monkeypatch.setattr(run, "TOL", .7)
    with pytest.raises(run.FoldFailure, match="tolerance"):
        run.run_fold(fold, axes, seeds=seeds)


def scaled_axes(embryo, scale, **kwargs):
    axes = toy_axes(embryo, **kwargs)
    cols = list(cmap.BODY)
    traj = axes.traj_df.copy()
    traj[cols] *= scale
    return replace(axes, traj_df=traj)


def test_missing_edge_sample_fails(run, monkeypatch):
    fold = run.Fold("G3", ("WT_Sample1", "WT_Sample4"), ("WT_Sample2",))
    axes = {e: scaled_axes(e, 1. + i / 10) for i, e in enumerate((*fold.donors, *fold.scored))}
    original = run.sample_arms

    def broken(*a, **kw):
        draws = original(*a, **kw)
        draws[run.ARMS[1]][10][0].pop("ABal")
        return draws

    monkeypatch.setattr(run, "sample_arms", broken)
    with pytest.raises(run.FoldFailure) as error:
        run.run_fold(fold, axes, seeds=run.seed_table())
    assert (error.value.step, error.value.stage, error.value.reason) == ("score", 10, "missing_edge_sample")


def test_group_summary(run):
    d = {(e, b): v + i for i, b in enumerate(run.BLOCKS) for e, v in [("a", -4), ("b", -3), ("c", -2)]}
    stats = run.summarize(d, {"a": "G1", "b": "G1", "c": "G2"})
    assert stats["mean_diff"] == -1.5
    assert stats["block_means"] == dict(zip(run.BLOCKS, (-3., -2., -1., 0.)))
    assert stats["cluster_se"] == pytest.approx(2 / 3)
    assert stats["upper_95"] == pytest.approx(-1.5 + student_t.ppf(.95, 1) * 2 / 3)
    assert stats["group_flip_fraction"] == .25
    assert run.summarize(d, dict.fromkeys("abc", "G1"))["cluster_se"] is None


@pytest.mark.parametrize(("mean", "lower", "negative", "n", "expected"), [
    (0, 8, 4, 8, "不过"), (-.02, 7, 3, 8, "过关"), (-.02, 6, 3, 8, "中间"),
    (-.03, 7, 2, 8, "中间"), (-.03, 6, 3, 7, "中间"), (-.03, 7, 3, 7, "过关"),
    (-.03, 6, 4, 6, "不完整"),
])
def test_decision_boundaries(run, mean, lower, negative, n, expected):
    blocks = {b: -1. if i < negative else 1. for i, b in enumerate(run.BLOCKS)}
    assert run.status(dict(mean_diff=mean, n_lower=lower, block_means=blocks, n=n)) == expected


def test_aggregate_units_and_duplicate_folds(run):
    records = []
    for fold in run.folds(cmap.EVAL):
        rows = [dict(embryo=e, block=b, generator=a, p3_local_by_stage=dict.fromkeys(STAGES_MIN, value),
                     p3_full_by_stage=dict.fromkeys(STAGES_MIN, value * 2))
                for e in fold.scored for b in run.BLOCKS for a, value in zip(run.ARMS, (.002, .001))]
        records.append(dict(group=fold.group, scored=fold.scored, rows=rows,
                            r_s_centered_um=dict.fromkeys(STAGES_MIN, 30.)))
    stats = run.aggregate(records)
    assert stats["local_um"]["mean_diff"] == pytest.approx(-.03)
    assert stats["local_normalized"]["mean_diff"] == pytest.approx(-.001)
    assert run.status(stats["local_um"]) == "过关"
    assert stats["normalized_comparison_status"] == "中间"
    for other in (records[0], dict(records[0], group="unused")):
        with pytest.raises(ValueError, match="[Dd]uplicate"):
            run.aggregate([*records, other])


def shape_source(synth):
    rows = [(i, c, j, *np.array(point) * (1 + i / 100) + j)
            for i in range(1, 11) for j in (0, 2)
            for c, point in zip(("ABa", "ABp", "EMS", "P2"), [[1, -2, 3], [2, 4, 0], [-2, 0, -1], [-1, -1, -2]])]
    rows.append((1, "ABal", 2, 1., 2., 3.))
    return synth.Source(pd.DataFrame(rows, columns=synth.X_COLUMNS), {"fit": {"global_iso_std": .7}})


def small_skeleton(synth):
    return {
        e: synth.Skeleton(e, i, g, cmap.DT[e], i, {i: ("ABa", "ABp", "EMS", "P2"),
                                                   i + 1: ("ABal", "ABp", "EMS", "P2")})
        for i, e in enumerate(cmap.EVAL, 1) for g, names in cmap.GROUPS.items() if e in names
    }


def test_source_nearest_and_fallback(synth):
    source = shape_source(synth)
    np.testing.assert_array_equal(source.own(1, "ABa", 1.25), np.array([1., -2., 3.]) * 1.01)
    assert source.own(2, "ABal", 1.25) is None
    log = synth._Lookups.empty()
    for cell, children in [("AB", ("ABa", "ABp")), ("P1", ("EMS", "P2")),
                           ("P0", ("ABa", "ABp", "EMS", "P2")), ("ABpl", ("ABp",))]:
        np.testing.assert_allclose(source.base(cell, 0., log=log),
                                   np.mean([source.base(c, 0.) for c in children], axis=0))
    assert log.fallback_counts == {"AB": 1, "P1": 1, "P0": 1, "mother": 1}
    assert len(log.time_distances) == 9 and set(log.time_distances) == {0.}
    with pytest.raises(ValueError):
        source.base("fixture-invalid!", 0.)


def test_null_draw_order_and_recovery_skeleton(synth):
    shape, items = shape_source(synth), small_skeleton(synth)
    no_noise = synth.make_null(784, shape, items, noise=False)
    noisy = synth.make_null(784, shape, items)
    rng = np.random.default_rng(784)
    offsets = {}
    for e, item in items.items():
        roster = sorted(set().union(*item.frames.values()))
        offsets[e] = dict(zip(roster, rng.normal(0, 2, (len(roster), 3))))
    j, d = rng.uniform(-90, 90, 8), rng.uniform(-20, 20, 8)
    for e, item in items.items():
        epsilon = rng.normal(0, .3, (sum(map(len, item.frames.values())), 3))
        rows = noisy.axes[e].traj_df.itertuples()
        for r, eps in zip(rows, epsilon, strict=True):
            expected = shape.base(r.cell, r.t_min) + offsets[e][r.cell] + eps
            np.testing.assert_array_equal([r.ap, r.lr, r.dv], expected)
        assert noisy.theta[e](200) == no_noise.theta[e](200) == j[item.serial - 1] + d[item.serial - 1]
    original_dt = dict(cmap.DT)
    recovery = synth._recovery_skeleton(items)
    first = next(iter(items.values()))
    for e, item in recovery.items():
        assert (item.embryo, item.group, item.serial) == (e, items[e].group, items[e].serial)
        assert (item.dt, item.frame_t0, item.frames) == (first.dt, first.frame_t0, first.frames)
    assert cmap.DT == original_dt
    assert {"fallback_counts", "time_difference_min"} <= noisy.notes.keys()


def test_b_draw_order_uses_own_shape_and_fallback(synth):
    shape, items = shape_source(synth), small_skeleton(synth)
    seed = 713
    ds = synth.make_b(seed, shape, items)
    allocation = np.random.default_rng(np.random.SeedSequence([seed, 0])).permutation(10) + 1
    rng = np.random.default_rng(np.random.SeedSequence([seed, 1]))
    j, d = rng.uniform(-90, 90, 8), rng.uniform(-20, 20, 8)
    for e, item in items.items():
        i = item.serial - 1
        assert ds.theta[e](200) == j[i] + d[i]
        roster = sorted(set().union(*item.frames.values()))
        rng_e = np.random.default_rng(np.random.SeedSequence([seed, 2, item.serial]))
        draws = dict(zip(roster, rng_e.standard_normal((len(roster), 3))))
        for r in ds.axes[e].traj_df.itertuples():
            expected = shape.own(allocation[i], r.cell, r.t_min)
            if expected is None:
                expected = shape.base(r.cell, r.t_min) + .7 * draws[r.cell]
            np.testing.assert_array_equal([r.ap, r.lr, r.dv], expected)
    assert {"fallback_counts", "time_difference_min"} <= ds.notes.keys()


def test_skeleton_rejects_name_check_mismatch(synth, tmp_path, monkeypatch):
    names = tmp_path / "names.json"
    records = {}
    for e in cmap.EVAL:
        for frame in range(1, 151):
            write(tmp_path, e, frame, [row(c, ("sensitive-marker", "z", "y"))
                                      for c in ("ABa" if frame == 1 else "ABal", "ABp", "EMS", "P2")])
        t0, trajectory = cmap.name_frames(e, cmap.read_names(e, root=tmp_path))
        records[e] = {"frame_t0": t0, "stages": cmap.frame_table(e, trajectory)}
    names.write_text(json.dumps({"embryos": records, "passed": True}))

    def forbidden(*a, **kw):
        pytest.fail("coordinate reader called")

    monkeypatch.setattr(cmap, "read_coordinates", forbidden)
    assert set(synth.skeleton(root=tmp_path, names_path=names)) == set(cmap.EVAL)
    records[cmap.EVAL[-1]]["frame_t0"] += 1
    names.write_text(json.dumps({"embryos": records, "passed": True}))
    with pytest.raises(ValueError) as error:
        synth.skeleton(root=tmp_path, names_path=names)
    assert "sensitive-marker" not in str(error.value)


def test_dataset_rejects_incomplete_cohort(run, synth, monkeypatch):
    dataset = synth.Dataset(dict.fromkeys(cmap.EVAL[:-1]), {}, {})
    assert synth.run_dataset(dataset)["status"] == "不可计算"
    original = run.folds
    monkeypatch.setattr(run, "folds", lambda names: original(names)[:-1])
    dataset = replace(dataset, axes=dict.fromkeys(cmap.EVAL))
    assert synth.run_dataset(dataset)["status"] == "不可计算"


def test_build_source_centers_and_freezes(synth, tmp_path, monkeypatch):
    from test_du_confirm import synthetic_du_file

    du = synth.du_uncompressed
    root = tmp_path / "du"
    out = tmp_path / "source"
    train_frames = []
    original_tables = synth.du2019.tables_from_axes

    def capture(axes):
        train_frames.append(axes.traj_df.frame.min() < axes.frame_t0)
        return original_tables(axes)

    monkeypatch.setattr(synth.du2019, "tables_from_axes", capture)
    for embryo in du.ALL[:3]:
        short = embryo.removeprefix("uncompressed-")
        synthetic_du_file(root, short)
        source_file = root / "extracted" / f"WT-{short}.txt"
        lines = source_file.read_text().splitlines(keepends=True)
        founders = [line.replace("1\t", "0\t", 1) for line in lines[1:5]]
        source_file.with_name(f"{embryo}.txt").write_text("".join([lines[0], *founders, *lines[1:]]))
    (tmp_path / "names.json").write_text('{"passed": true}')
    record = synth._read_json(synth.build_source(out_dir=out, root=root, embryos=du.ALL[:3]))
    assert record["passed"], record.get("error")
    source = synth.load_source(out)
    raw = pd.read_csv(out / "X.csv")
    assert train_frames == [True, True, True]
    assert raw.j.min() == 0
    np.testing.assert_allclose(raw.groupby(["source", "j"])[list(cmap.BODY)].mean(), 0, atol=1e-12)
    np.testing.assert_allclose(source.base("ABa", 0), raw.query("j == 0 and cell == 'ABa'")[list(cmap.BODY)].mean())
    assert {"fit", "ell", "share", "all_zero", "loss_by_ell", "pooled_variance_fraction"} <= source.fit.keys()
    assert "global_iso_std" in source.fit["fit"]
    with pytest.raises(FileExistsError):
        synth.build_source(out_dir=out, root=root, embryos=du.ALL[:3])
    csv = out / "X.csv"
    csv.write_bytes(csv.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="digest"):
        synth.load_source(out)


def test_source_rejects_invalid_rows_with_valid_hash(synth, tmp_path):
    path = tmp_path / "X.csv"
    fit = tmp_path / "fit.json"
    fit.write_text("{}")
    for csv in [
        "source,cell,j,ap,lr,dv\n1,ABa,0,1,2,3\n1,ABa,0,1,2,3\n",
        "source,cell,j,ap,lr,dv\n1,ABa,0,1,inf,3\n",
    ]:
        path.write_text(csv)
        (tmp_path / "source.json").write_text(json.dumps({
            "passed": True, "files": {"X.csv": cmap.sha256_file(path), "fit.json": cmap.sha256_file(fit)}
        }))
        with pytest.raises(ValueError):
            synth.load_source(tmp_path)


def test_scenario_a_actual_minute_shares_and_roll(synth, monkeypatch):
    source, items = shape_source(synth), small_skeleton(synth)
    e, item = next(iter(items.items()))
    first = item.frame_t0
    item = replace(item, dt=15., frames={first: item.frames[first],
                                        first + 1: ("ABal", "ABar", "ABp", "EMS", "P2"),
                                         first + 14: ("ABal", "ABar", "ABp", "ABpra", "EMS", "P2")})
    calls = []
    share = {s: .1 if s <= 10 else .3 for s in STAGES_MIN}
    from types import SimpleNamespace
    gen = SimpleNamespace(global_iso_std=.5, cell_mu={"ABp": np.zeros((6, 3))}, t0_birth={},
                          corr_params={"ell": 8., "share": share})
    monkeypatch.setattr(synth, "_thaw", lambda fit: gen)
    monkeypatch.setattr(synth, "_lookup", lambda *args: (np.ones(3), np.eye(3)))
    monkeypatch.setattr(synth.zenodo50_synth, "_thaw", lambda *_: pytest.fail("Zenodo thaw called"))
    original_share = synth.query_share

    def record(shares, stage, time):
        value = original_share(shares, stage, time)
        calls.append((time, value))
        return value

    monkeypatch.setattr(synth, "query_share", record)
    seed = 501
    result = synth.make_a(seed, source, {e: item})
    rng = np.random.default_rng(np.random.SeedSequence([seed, 9, 2]))
    j, d = rng.uniform(-90, 90, 8), rng.uniform(-20, 20, 8)
    assert result.theta[e](200) == j[0] + d[0]
    np.testing.assert_allclose(calls, [(0., .1), (15., .2), (210., .3)])
    assert result.notes["missing_birth_fallbacks"][e] == 1
    assert {"fallback_counts", "time_difference_min"} <= result.notes.keys()


def test_gate_boundaries(synth):
    seeds = range(20)

    def records(n_pass, mean):
        return {seed: {"seed": seed, "passed": True, "status": "过关" if seed < n_pass else "中间",
                       "local_um": {"mean_diff": mean}} for seed in seeds}

    assert synth._null_gate(records(1, -.02), seeds)["passed"]
    assert not synth._null_gate(records(2, -.02), seeds)["passed"]
    assert not synth._null_gate(records(1, -.021), seeds)["passed"]
    assert synth._b_gate(records(16, -.02), seeds)["passed"]
    assert not synth._b_gate(records(15, -.02), seeds)["passed"]
    invalid = records(16, -.01)
    invalid[19]["status"] = "不可计算"
    assert not synth._null_gate(invalid, seeds)["passed"]
    assert not synth._b_gate(invalid, seeds)["passed"]


@pytest.mark.parametrize("all_zero", [False, True])
def test_registered_fake_chain_and_hashes(synth, tmp_path, monkeypatch, all_zero):
    import shutil

    checks = tmp_path / "checks"
    checks.mkdir()
    for filename in ("open.json", "names.json"):
        (checks / filename).write_text('{"passed": true}')
    root = tmp_path / "fake_cmap"
    du_root = tmp_path / "fake_du"
    source = shape_source(synth)
    items = small_skeleton(synth)
    monkeypatch.setattr(synth, "NULL_SEEDS", range(11, 13))
    monkeypatch.setattr(synth, "B_SEEDS", range(21, 23))
    monkeypatch.setattr(synth, "A_SEEDS", range(31, 33))
    dependency = tmp_path / "dependency.py"
    dependency.write_text("frozen")
    monkeypatch.setattr(synth, "DEPENDENCIES", (*synth.DEPENDENCIES, str(dependency)))
    monkeypatch.setattr(synth.cmap_run, "check_seed_overlap", lambda: {"n_prior": 6438912, "hits": [], "plain_hits": []})
    monkeypatch.setattr(synth, "skeleton", lambda **kwargs: items)

    def build(out_dir, **kwargs):
        fit = {"all_zero": all_zero, "fit": {"global_iso_std": .5}}
        out_dir.mkdir(exist_ok=True)
        source.x.to_csv(out_dir / "X.csv", index=False)
        (out_dir / "fit.json").write_text(json.dumps(fit))
        return {"files": {f: cmap.sha256_file(out_dir / f) for f in ("X.csv", "fit.json")}}

    monkeypatch.setattr(synth, "_build_source", build)
    monkeypatch.setattr(synth, "_recover", lambda *a, **kw: {"passed": True})
    monkeypatch.setattr(synth, "make_a", lambda *a: synth.Dataset({}, {}, {}))
    monkeypatch.setattr(synth, "make_b", lambda *a: synth.Dataset({}, {}, {}))
    monkeypatch.setattr(synth, "make_null", lambda *a: synth.Dataset({}, {}, {}))

    def score(dataset):
        s, = state
        if s == "break":
            return {"status": "不可计算", "error": "test failure"}
        return {"status": s, "local_um": {"mean_diff": np.float64(-.01)},
                "local_normalized": {"mean_diff": -.001}, "fold_fit": {"G2": {"share": {10: np.int64(0)}}}}

    monkeypatch.setattr(synth, "run_dataset", score)
    kwargs = dict(checks_dir=checks, root=root)
    with pytest.raises((ValueError, FileNotFoundError)):
        synth.run_b(21, **kwargs)
    synth.run_source(du_root=du_root, embryos=synth.du_uncompressed.ALL[:3], **kwargs)
    dependency.write_text("changed")
    with pytest.raises(ValueError, match="baseline"):
        synth.check_recovery(**kwargs)
    dependency.write_text("frozen")
    synth.check_recovery(**kwargs)
    with pytest.raises((ValueError, FileNotFoundError)):
        synth.run_null(12, **kwargs)
    state = ["中间"]
    first_path = synth.run_null(11, **kwargs)
    first = first_path.read_bytes()
    first_result = json.loads(first)
    assert first_result["projected_seconds"] == first_result["seconds"] * len(synth.NULL_SEEDS)
    first_path.write_text(json.dumps(dict(first_result, projected_seconds=28801.)))
    with pytest.raises(ValueError, match="budget"):
        synth.run_null(12, **kwargs)
    first_path.write_bytes(first)
    second_result = synth._read_json(synth.run_null(12, **kwargs))
    assert second_result["passed"] and second_result["first_null_sha256"] == cmap.sha256_file(first_path)
    with pytest.raises((ValueError, FileExistsError)):
        synth.run_null(11, **kwargs)
    for problem in ("missing", "seed", "hash"):
        broken = tmp_path / f"checks_{problem}"
        shutil.copytree(checks, broken)
        target = broken / "null/12.json"
        if problem == "missing":
            target.unlink()
        else:
            data = json.loads(target.read_bytes())
            if problem == "seed":
                data["seed"] = 13
            else:
                data["prerequisite_sha256"]["names.json"] = "wrong"
            target.write_text(json.dumps(data))
        assert synth._read_json(synth.summarize_null(checks_dir=broken, root=root))["passed"] is False
    assert synth._read_json(synth.summarize_null(**kwargs))["passed"]
    state[:] = ["过关"]
    for seed in synth.B_SEEDS:
        assert synth._read_json(synth.run_b(seed, **kwargs))["passed"]
    assert synth._read_json(synth.summarize_b(**kwargs))["passed"]
    state[:] = ["break"]
    first_a = synth._read_json(synth.run_a(31, **kwargs))
    assert first_a["skipped"] if all_zero else first_a["status"] == "不可用"
    assert first_a["passed"] == all_zero
    state[:] = ["过关"]
    second_a = synth._read_json(synth.run_a(32, **kwargs))
    assert second_a["skipped"] if all_zero else second_a["status"] == "过关"
    summary_a = synth._read_json(synth.summarize_a(**kwargs))
    assert summary_a["passed"] and summary_a["skipped"] == all_zero
    for path in checks.rglob("*.json"):
        synth._read_json(path)


def test_paths_and_exclusive_start(synth, tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    with pytest.raises(ValueError):
        synth.run_null(123, checks_dir=tmp_path, root=tmp_path)
    with pytest.raises(ValueError):
        synth.check_recovery(checks_dir=tmp_path)
    with pytest.raises(ValueError):
        synth.check_recovery(checks_dir=cmap.PROTECTED_RUNS[0], root=tmp_path)
    result = tmp_path / "result.json"

    def start():
        try:
            synth._start(result, 7)
        except FileExistsError:
            return False
        return True

    with ThreadPoolExecutor(max_workers=2) as pool:
        outcome = list(pool.map(lambda _: start(), range(2)))
    assert sorted(outcome) == [False, True]
    assert not start()
    result.write_text("{}")
    assert not start()
