import importlib.util
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
import subprocess
from threading import Barrier, Lock
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from embryo4d.audit.eval_facts import fold_scale
from embryo4d.manifest import sha256_file
from test_three_arm_model import XYZ, synthetic_tables

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts/run_three_arm_eval.py"
LANDMARKS = ("early", "late")
ARMS = ("N", "S", "P", "L0_causal")


def test_score_module_exists():
    assert importlib.util.find_spec("embryo4d.eval.three_arm_score") is not None


def test_cli_exists():
    assert SCRIPT.is_file()


@pytest.fixture
def score():
    from embryo4d.eval import three_arm_score
    return three_arm_score


@pytest.fixture(scope="module")
def cli():
    spec = importlib.util.spec_from_file_location("run_three_arm_eval", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
        yield module
    finally:
        del sys.modules[spec.name]


def test_edge_terms(score):
    samples = np.array([[0., 0., 0.], [0., 4., 0.], [3., 0., 0.]])
    obs = np.array([0., 0., 0.])
    assert_allclose(score.edge_terms(samples, obs), [7/3-2, 4., 7/3])
    assert score.edge_terms(np.zeros((4, 3)), obs)[1] == 0.


@pytest.fixture
def prediction():
    return (np.arange(45, dtype=float).reshape(5, 3, 3)**1.2, ["c", "a", "b"],
            {"a": np.array([1., 2., 3.]), "b": np.array([2., -1., 2.]),
             "c": np.array([.3, -.2, 0.])}, [("a", "b"), ("c", "a")], 2.)


def test_fold_time_uses_oriented_vectors_and_is_translation_invariant(score, prediction, monkeypatch):
    pred, names, obs, edges, b_eval = prediction
    seen = []
    original = score.edge_terms
    def capture(samples, obs):
        seen.append((samples.copy(), obs.copy()))
        return original(samples, obs)
    monkeypatch.setattr(score, "edge_terms", capture)
    result = score.fold_time_terms(*prediction)
    assert result["n_edges"] == 2
    for i, (u, v) in enumerate(edges):
        assert_array_equal(seen[i][0], pred[:, names.index(u)]-pred[:, names.index(v)])
        assert_array_equal(seen[i][1], obs[u]-obs[v])
    translated = score.fold_time_terms(pred + [10., -.2, 4.], names, obs, edges, b_eval)
    assert_allclose(list(result.values()), list(translated.values()), atol=1e-14)


@pytest.mark.parametrize("fault", ["no_obs", "no_pred", "duplicate_edge", "duplicate_name", "bad_n", "nan", "b"])
def test_fold_time_rejects_bad_inputs(score, prediction, fault):
    pred, names, obs, edges, b_eval = prediction
    error = ValueError
    if fault == "no_obs":
        del obs["c"]
        error = KeyError
    elif fault == "no_pred":
        names[0] = "d"
        error = KeyError
    elif fault == "duplicate_edge":
        edges *= 2
    elif fault == "duplicate_name":
        names[0] = "a"
    elif fault == "bad_n":
        names.pop()
    elif fault == "nan":
        pred[0, 0, 0] = np.nan
    else:
        b_eval = 0.
    with pytest.raises(error):
        score.fold_time_terms(pred, names, obs, edges, b_eval)


def main_fixture():
    return pd.DataFrame([dict(arm=arm, fold=f"Fake{i:02d}", landmark=t,
                              es_um=(1.2 if arm == "P" else 1.1) + j/3.,
                              b_eval_um=3. + i/7, a=(i+1)/(i+3), e=(2+i)/(3+i)/2)
                         for i in range(17) for j, t in enumerate(LANDMARKS) for arm in ("P", "S")])


def test_main_quantity_uses_subtract_then_divide(score):
    tab = main_fixture().sample(frac=1., random_state=11)
    d, by_time, overall = score.main_quantity(tab)
    expected = np.array([[(a-b)/(3.+i/7) for a, b in [(1.2, 1.1), (1.2+1/3, 1.1+1/3)]]
                         for i in range(17)])
    assert (1.2-1.1)/3 != 1.2/3-1.1/3
    assert_array_equal(by_time.d.to_numpy().reshape(17, 2), expected)
    assert_array_equal(d, expected.mean(axis=1))
    assert d.index.tolist() == sorted(tab.fold.unique())
    assert overall == expected.mean(axis=1).mean()
    assert score.main_quantity(tab, "S", "P")[2] == -overall


@pytest.mark.parametrize("fault", ["missing", "duplicate", "scale", "nonfinite"])
def test_main_quantity_fails_on_bad_key_or_scale(score, fault):
    tab = main_fixture()
    if fault == "missing":
        tab = tab.iloc[1:]
    elif fault == "duplicate":
        tab.loc[0, ["fold", "landmark"]] = tab.loc[2, ["fold", "landmark"]]
    elif fault == "scale":
        tab.loc[0, "b_eval_um"] = 5.
    else:
        tab.loc[0, "es_um"] = np.inf
    with pytest.raises(ValueError):
        score.main_quantity(tab)


def test_upper_bound_uses_frozen_resampling(score, monkeypatch):
    d = np.arange(17, dtype=float)**1.2 - 13.
    rng = np.random.Generator(np.random.PCG64(20261214))
    chosen = rng.integers(0, 17, size=(10000, 17))
    first_two = [[15, 9, 9, 15, 8, 7, 2, 3, 8, 9, 3, 7, 3, 12, 0, 4, 9],
                 [0, 9, 11, 16, 2, 12, 4, 5, 1, 16, 14, 16, 5, 6, 7, 13, 15]]
    assert_array_equal(chosen[:2], first_two)
    original = np.quantile
    means = d[chosen].mean(axis=1)
    seen = []
    def capture(actual, prob, *, method):
        seen.append(actual.copy())
        assert (prob, method) == (.95, "linear")
        return original(actual, prob, method=method)
    monkeypatch.setattr(score.np, "quantile", capture)
    assert score.upper_bound(d) == original(means, .95, method="linear")
    assert_array_equal(seen[0][:2], [np.mean(d[i]) for i in first_two])
    assert score.upper_bound(np.zeros(17)) == 0.
    for bad in (np.ones(16), np.full(17, np.nan), np.full(17, np.finfo(float).max)):
        with np.errstate(over="ignore"), pytest.raises(ValueError):
            score.upper_bound(bad)


@pytest.mark.parametrize("ok,rs,rp,u,outcome", [
    (True, .49, .49, -.2, "undecidable"), (True, .5, .5, -.2, "supported"),
    (True, .5, .49, -.2, "rejected"), (True, .5, .6, -.2, "supported"),
    (True, .5, .6, 0., "no_gain"), (True, .5, .6, .2, "no_gain"),
    (False, .6, .6, -.2, "undecidable"), (True, .7, np.nan, -.2, "undecidable"),
    (True, .7, .3, None, "undecidable"),
])
def test_decide_order(score, ok, rs, rp, u, outcome):
    assert score.decide(ok, rs, rp, u)[0] == outcome


def test_ratio_table_weights_ties_and_missing_keys(score):
    tab = main_fixture()
    mask = tab.fold.isin(["Fake01", "Fake02"])
    tab.loc[mask, "a"] = .1*tab.loc[mask, "e"]
    p = tab[tab.arm == "P"]
    out = score.ratio_table(tab, "P")
    assert out["total"] == pytest.approx(p.a.mean()/p.e.mean())
    assert out["by_landmark"]["early"] == pytest.approx(p[p.landmark.eq("early")].a.mean() /
                                                        p[p.landmark.eq("early")].e.mean())
    assert out["min_embryo_R"] == pytest.approx(.1)
    assert out["min_embryos"] == ("Fake01", "Fake02")
    assert out["n_valid_embryos"] == 17
    assert out["b_metric"] == pytest.approx(p.a.mean()/2)
    assert np.isnan(score.ratio_table(tab.iloc[1:], "P")["total"])
    tab.loc[tab.fold.eq("Fake01"), "e"] = 0.
    out = score.ratio_table(tab, "P")
    assert np.isnan(out["by_embryo"]["Fake01"]) and out["n_valid"]["Fake01"] == 0


def test_parallel_quantities(score):
    pts = np.array([[[0., 0., 0.], [2., 0., 0.]], [[2., 0., 0.], [4., 0., 0.]]])
    assert score.centroid_gap(pts, np.array([[0., 0., 0.], [2., 0., 0.]])) == 1.
    oob = score.oob_frame(pts, np.array([2., 3., 4.]))
    assert (oob["frac_out"], oob["mean_excess"]) == (.25, .25)
    assert score.leave_one_out(np.array([-3., 0., 4., 5.])) == (1/3, 3.)
    assert score.sign_counts(np.array([-3., 0., 4., 5.])) == (1, 2, 1)


def test_centered_cell_score_recomputes_frozen_scale(score):
    train = {str(i): {"a": np.array([i, 1., 1.]), "b": np.array([3.*i+1., 1., 1.])}
             for i in range(6)}
    obs = {"a": np.array([11., 1., 1.]), "b": np.array([13., 1., 1.])}
    pred = np.array([[[1., 1., 1.], [1., 1., 1.]], [[4., 1., 1.], [8., 1., 1.]]])
    _, name_tab = fold_scale(train, set(obs), m_min=5)
    b = name_tab.B_c_um.mean()
    assert score.centered_cell_score(pred, list(obs), obs, train, set(obs), b) == pytest.approx(0.)
    pred[1, 1, 0] = 5.
    assert score.centered_cell_score(pred, list(obs), obs, train, set(obs), b) == pytest.approx(.5/b)
    with pytest.raises(ValueError):
        score.centered_cell_score(pred, list(obs), obs, train, set(obs), b*1.01)


@pytest.fixture(scope="module")
def serialized_synthetic(cli):
    traj, cells, events, widths = synthetic_tables(17)
    by_name = {}
    frames = []
    for embryo, group in traj.groupby("embryo"):
        counts = group.groupby("frame").size()
        init, f24, f50 = counts.index[0], counts[counts.ge(24)].index[0], counts[counts.ge(50)].index[0]
        early = counts.loc[f24:f50-1].index[(f50-f24-1)//2]
        late = counts[counts.ge(44)].index[0]
        by_name[embryo] = {}
        for label, fr in zip(LANDMARKS, [early, late], strict=True):
            at = group[group.frame.eq(fr)]
            by_name[embryo][label] = dict(zip(at.cell, at[XYZ].to_numpy(), strict=True))
            frames.append(dict(embryo=embryo, init_frame=init, f24=f24, f50=f50,
                               landmark=label, frame=fr, n_nuc=len(at), t_min=at.t_min.iloc[0]))
    edges, scales = [], []
    for embryo in sorted(by_name):
        for label in LANDMARKS:
            train = {e: points[label] for e, points in by_name.items() if e != embryo}
            ed, nm = fold_scale(train, set(by_name[embryo][label]), 5)
            edges.append(ed.assign(fold=embryo, landmark=label, m_min=5))
            kept = ed[ed.kept & ed.in_heldout]
            scales.append(dict(fold=embryo, landmark=label, m_min=5, B_eval_um=kept.B_e_um.mean(),
                               Bcell_eval_um=nm[nm.in_heldout].B_c_um.mean(), n_edges_eval=len(kept)))
    edges = pd.concat(edges, ignore_index=True)
    frames, scales = pd.DataFrame(frames), pd.DataFrame(scales)
    inputs = dict(zip(("traj", "cells", "events", "frames", "edges", "scales"),
                      [x.to_csv(index=False) for x in (traj, cells, events, frames, edges, scales)], strict=True))
    return inputs, widths, frames, int((edges.kept & edges.in_heldout).sum())


@pytest.fixture
def ctx(cli, serialized_synthetic, tmp_path, monkeypatch):
    inputs, widths, frames, n_edges = serialized_synthetic
    cfg = SimpleNamespace(repo_root=tmp_path, derived_dir=tmp_path/"data/derived", runs_dir=tmp_path/"runs",
                          config_path=tmp_path/"test_config.yaml", embryos=tuple(sorted(widths)))
    cfg.config_path.write_text("synthetic: true\n")
    paths = cli.input_paths(cfg)
    for key, path in paths.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(inputs.get(key, f"synthetic frozen {key}\n"))
    for embryo, envelope in widths.items():
        transform, envelope_path = cli.embryo_paths(cfg, embryo)
        transform.parent.mkdir(parents=True, exist_ok=True)
        envelope_path.parent.mkdir(parents=True, exist_ok=True)
        transform.write_text(json.dumps({"frame_t0": int(frames.loc[frames.embryo.eq(embryo), "init_frame"].iloc[0])}))
        envelope_path.write_text(json.dumps({"t0": envelope}))
    for name in cli.EXEC_FILES:
        path = cfg.repo_root/name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"# synthetic fingerprint for {name}\n")
    monkeypatch.setattr(cli, "get_git_info", lambda _: dict(commit="1"*40, branch="synthetic", dirty=False))
    return cli.Context(cfg, {key: sha256_file(path) for key, path in paths.items()}, n_edges)


def approved(cli, ctx):
    return cli.lock(ctx)


def tripwire(*args, **kwargs):
    pytest.fail("forbidden model or score entry point was called")


def test_precheck_and_lock_are_metadata_only(cli, ctx, monkeypatch):
    original_read = cli.pd.read_csv
    def read(path, *a, **kw):
        if Path(path).name == "trajectories.csv":
            assert set(kw["usecols"]) == {"embryo", "frame", "cell", "t_min"}
        if Path(path).name == "events.csv":
            assert set(kw["usecols"]) == {"embryo", *cli.EVENT_COLUMNS}
        return original_read(path, *a, **kw)
    monkeypatch.setattr(cli.pd, "read_csv", read)
    from embryo4d.models import three_arm
    from embryo4d.eval import three_arm_driver, three_arm_score
    from embryo4d.baselines.l0_causal import L0CausalGenerator
    for module, funcs in [(three_arm, ["fit_shared", "Propagator"]),
                          (three_arm_driver, ["build_schedule", "replay"]),
                          (three_arm_score, ["fold_time_terms", "centered_cell_score", "main_quantity", "upper_bound"])]:
        for func in funcs:
            monkeypatch.setattr(module, func, tripwire)
    monkeypatch.setattr(L0CausalGenerator, "fit", tripwire)
    monkeypatch.setattr(L0CausalGenerator, "sample", tripwire)
    cli.precheck(ctx)
    assert not (ctx.cfg.runs_dir/"three_arm_eval_lock.json").exists()
    assert len(approved(cli, ctx)) == 64


def test_fresh_process_precheck_has_no_plotting_cache(cli, ctx):
    source = """
import importlib.util
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

script, root, expected, n_edges, names = sys.argv[1:]
root = Path(root)
cache = root / "unexpected_plotting_cache"
os.environ["MPLCONFIGDIR"] = str(cache)
spec = importlib.util.spec_from_file_location("three_arm_precheck_only", script)
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)
cfg = SimpleNamespace(repo_root=root, derived_dir=root/"data/derived", runs_dir=root/"runs",
                      embryos=json.loads(names))
mod.precheck(mod.Context(cfg, json.loads(expected), int(n_edges)))
assert not cache.exists(), "precheck initialized a plotting cache"
assert "matplotlib" not in sys.modules, "precheck imported plotting code"
"""
    result = subprocess.run([sys.executable, "-B", "-c", source, str(SCRIPT), str(ctx.cfg.repo_root),
                             json.dumps(ctx.expected_hashes), str(ctx.n_edges), json.dumps(ctx.cfg.embryos)],
                            capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("bad_git", [{"dirty": True}, {"commit": None}, None])
def test_lock_rejects_bad_git_status(cli, ctx, monkeypatch, bad_git):
    monkeypatch.setattr(cli, "get_git_info", lambda _: None if bad_git is None else
                        {**dict(commit="1"*40, branch="syn", dirty=False), **bad_git})
    with pytest.raises(cli.Refusal):
        cli.lock(ctx)


def test_lock_is_exclusive(cli, ctx):
    approved(cli, ctx)
    with pytest.raises(cli.Refusal):
        cli.lock(ctx)


@pytest.mark.parametrize("inhibit", ["no_lock", "unconfirmed", "no_digest", "wrong_digest",
                                     "output", "partial", "empty_marker", "broken_marker"])
def test_run_rejects_without_release_or_when_execution_paths_exist(cli, ctx, inhibit):
    digest = approved(cli, ctx) if inhibit != "no_lock" else "a"*64
    base = ctx.cfg.runs_dir
    if inhibit == "output":
        (base/"three_arm_eval").mkdir()
    if inhibit == "partial":
        (base/"three_arm_eval.tmp").mkdir()
    if inhibit in ("empty_marker", "broken_marker"):
        (base/"three_arm_eval_started.json").write_text("" if inhibit == "empty_marker" else "{")
    if inhibit in ("no_digest", "wrong_digest"):
        ctx = replace(ctx, lock_sha256=None if inhibit == "no_digest" else "f"*64)
    else:
        ctx = replace(ctx, lock_sha256=digest)
    with pytest.raises(cli.Refusal):
        cli.run(ctx, inhibit != "unconfirmed")


@pytest.mark.parametrize("changed", ["registration", "design", "trajectories", "events", "cells",
                                     "frames", "edges", "scales", "amendment", "transform", "envelope",
                                     "code", "config", "version", "lock"])
def test_run_rechecks_locked_dependencies(cli, ctx, changed, monkeypatch):
    ctx = replace(ctx, lock_sha256=approved(cli, ctx))
    paths = cli.input_paths(ctx.cfg)
    transform, envelope = cli.embryo_paths(ctx.cfg, ctx.cfg.embryos[0])
    variants = {**paths, "trajectories": paths["traj"], "transform": transform, "envelope": envelope,
                "code": ctx.cfg.repo_root/cli.EXEC_FILES[0], "config": ctx.cfg.config_path,
                "lock": ctx.cfg.runs_dir/"three_arm_eval_lock.json"}
    if changed == "version":
        monkeypatch.setattr(cli.np, "__version__", "synthetic-other-version")
    else:
        path = variants[changed]
        path.write_text(path.read_text() + "\n")
    with pytest.raises(cli.Refusal):
        cli.run(ctx, True)
    assert not (ctx.cfg.runs_dir/"three_arm_eval_started.json").exists()


def result_dir(ctx):
    return ctx.cfg.runs_dir/"three_arm_eval"


def read_csv(ctx, name):
    return pd.read_csv(result_dir(ctx)/f"{name}.csv")


@pytest.fixture
def released(cli, ctx, capsys):
    digest = approved(cli, ctx)
    capsys.readouterr()
    return replace(ctx, lock_sha256=digest)


def test_run_real_implementations_on_synthetic_data(cli, released, capsys, monkeypatch):
    written = []
    original = cli._write_manifest
    def observe(directory, *args):
        written.extend(sorted(p.relative_to(directory).as_posix() for p in directory.rglob("*") if p.is_file()))
        return original(directory, *args)
    monkeypatch.setattr(cli, "_write_manifest", observe)
    decision = cli.run(released, True)
    path = result_dir(released)
    assert {p.name for p in path.iterdir()} == {
        "by_fold.csv", "main.csv", "r_by_embryo.csv", "oob_by_frame.csv", "summary.csv", "stiffness.csv",
        "fallbacks.csv", "completeness.csv", "trajectories", "summary.md", "manifest.json",
    }
    manifest = json.loads((path/"manifest.json").read_text())
    assert set(written) == set(manifest["files"])
    assert all(sha256_file(path/name) == digest for name, digest in manifest["files"].items())
    assert manifest["decision"] == decision
    assert (released.cfg.runs_dir/"three_arm_eval_started.json").is_file()
    assert len(read_csv(released, "by_fold")) == 136
    assert len(read_csv(released, "main")) == 17
    assert len(read_csv(released, "r_by_embryo")) == 51
    assert read_csv(released, "completeness").complete.all()
    assert len(list((path/"trajectories").glob("*.npz"))) == 68
    for file in (path/"trajectories").glob("*.npz"):
        with np.load(file, allow_pickle=False) as pack:
            assert_array_equal(pack["traj_ids"], np.arange(32))
            for fr in pack["frames"]:
                names = pack[f"names_{fr}"]
                assert names.dtype.kind == "U" and names.tolist() == sorted(names)
                assert pack[f"pos_{fr}"].shape == (32, len(names), 3)
    assert capsys.readouterr().out.splitlines() == [decision, str(path/"summary.md")]


def test_concurrent_run_allows_only_one_to_enter_fit(cli, released, monkeypatch):
    gate, mutex, entrants = Barrier(2, timeout=30), Lock(), []
    original = cli._start
    from embryo4d.models import three_arm
    def simultaneous(*args):
        gate.wait()
        return original(*args)
    def observe_fit(*args):
        with mutex:
            entrants.append(1)
        raise RuntimeError("after first fit entry")
    monkeypatch.setattr(cli, "_start", simultaneous)
    monkeypatch.setattr(three_arm, "fit_shared", observe_fit)
    def invoke():
        try:
            cli.run(released, True)
        except (RuntimeError, cli.Refusal) as error:
            return type(error)
    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(lambda _: invoke(), range(2)))
    assert set(results) == {cli.Refusal, RuntimeError}
    assert entrants == [1]


def test_technical_failure_keeps_started_without_manifest(cli, released, monkeypatch):
    from embryo4d.models import three_arm
    def fail_fit(*args):
        raise RuntimeError("synthetic technical interruption")
    monkeypatch.setattr(three_arm, "fit_shared", fail_fit)
    with pytest.raises(RuntimeError, match="synthetic technical interruption"):
        cli.run(released, True)
    assert not result_dir(released).exists()
    assert not (released.cfg.runs_dir/"three_arm_eval.tmp/manifest.json").exists()
    assert (released.cfg.runs_dir/"three_arm_eval_started.json").is_file()
    with pytest.raises(cli.Refusal):
        cli.run(released, True)


@pytest.fixture
def fast_run(cli, released, monkeypatch):
    # Keep the lock, score and publication logic real. Replace replay with varied
    # synthetic samples and preserve its per-trajectory API for fault injection.
    from embryo4d.models import three_arm
    from embryo4d.eval import three_arm_driver
    from test_three_arm_model import make_fit
    fit = make_fit(three_arm)
    fit.stiffness.update({**three_arm.solve_stiffness(np.eye(2), np.zeros(2)), "n_steps": 1})
    def fitted(*_):
        return fit
    def sampled(prop, sched, traj_id):
        out = {}
        rng = np.random.default_rng(traj_id)
        amp = {"N": .8, "S": 2.0, "P": 1.8}[prop.arm]
        for fr, names in sched.names_by_frame.items():
            # Centroids and relative vectors vary without depending on observed coordinates.
            out[fr] = rng.normal(0., amp, (len(names), 3)) + np.linspace(-1., 1., len(names))[:, None]
        return out
    monkeypatch.setattr(three_arm, "fit_shared", fitted)
    monkeypatch.setattr(three_arm_driver, "replay", sampled)
    return released, sampled


def test_failed_rename_leaves_unpublished_manifest_and_run_consumed(cli, fast_run, monkeypatch):
    ctx, _ = fast_run
    def fail(src, dst):
        assert (src/"manifest.json").exists() and not dst.exists()
        raise OSError("synthetic rename failure")
    monkeypatch.setattr(cli.os, "rename", fail)
    with pytest.raises(OSError, match="synthetic rename failure"):
        cli.run(ctx, True)
    assert not result_dir(ctx).exists()
    assert (ctx.cfg.runs_dir/"three_arm_eval_started.json").is_file()
    with pytest.raises(cli.Refusal):
        cli.run(ctx, True)


def test_existing_empty_destination_at_publication_is_not_replaced(cli, fast_run, monkeypatch):
    ctx, _ = fast_run
    original = cli._write_manifest
    def race(*args):
        original(*args)
        result_dir(ctx).mkdir()
    monkeypatch.setattr(cli, "_write_manifest", race)
    with pytest.raises(cli.Refusal):
        cli.run(ctx, True)
    assert list(result_dir(ctx).iterdir()) == []


@pytest.mark.parametrize("arm", ["P", "N"])
def test_divergence_only_marks_affected_arm_fold(cli, fast_run, monkeypatch, arm):
    from embryo4d.eval import three_arm_driver, three_arm_score
    ctx, sampled = fast_run
    first = ctx.cfg.embryos[0]
    called = []
    def diverge(prop, sched, traj_id):
        if prop.arm == arm and sched.embryo == first:
            called.append(traj_id)
            if traj_id == 2:
                raise three_arm_driver.ReplayDivergence(arm, first, traj_id, sched.frame_t0, 1, "free", "shell")
        return sampled(prop, sched, traj_id)
    monkeypatch.setattr(three_arm_driver, "replay", diverge)
    if arm == "P":
        monkeypatch.setattr(three_arm_score, "main_quantity", tripwire)
        monkeypatch.setattr(three_arm_score, "upper_bound", tripwire)
    result = cli.run(ctx, True)
    assert (result == "undecidable") == (arm == "P")
    assert called == [0, 1, 2]
    rows = read_csv(ctx, "by_fold").query("arm == @arm and fold == @first")
    assert len(rows) == 2 and rows.es_um.isna().all()
    assert not (result_dir(ctx)/f"trajectories/{first}_{arm}.npz").exists()


def test_clock_error_in_n_stops_remaining_folds(cli, fast_run, monkeypatch):
    from embryo4d.eval import three_arm_driver
    ctx, _ = fast_run
    def broken(prop, sched, traj_id):
        raise three_arm_driver.ClockMismatch("synthetic incorrect clock")
    monkeypatch.setattr(three_arm_driver, "replay", broken)
    assert cli.run(ctx, True) == "undecidable"
    rows = read_csv(ctx, "completeness")
    assert len(rows) == 68 and rows.reason.str.contains("未运行").any()
    last = ctx.cfg.embryos[-1]
    assert read_csv(ctx, "r_by_embryo").query("fold == @last").n_valid.isna().all()


@pytest.mark.parametrize("defect,reason", [("sample", "missing_output_key"), ("name", "missing_output_key"),
                                            ("duplicate", "duplicate_output_key"), ("time", "unexpected_output_time")])
def test_l0_output_key_failures_have_a_location(cli, defect, reason):
    from embryo4d.eval import three_arm_driver
    from embryo4d.models import three_arm
    from test_three_arm_model import make_fit
    frame_rows = pd.DataFrame({"frame": [8, 9], "t_min": [2.78, 4.17]})
    sched = SimpleNamespace(embryo="Fake00", names_by_frame={8: ("ABa",), 9: ("ABp",)})
    samples = pd.DataFrame([(row.t_min, traj_id, sched.names_by_frame[row.frame][0], 0., 0., 0.)
                            for row in frame_rows.itertuples() for traj_id in range(32)],
                           columns=["t_min", "sample_id", "cell_key", *XYZ])
    if defect == "sample":
        samples = samples.drop(index=0)
    elif defect == "name":
        samples.loc[0, "cell_key"] = "EMS"
    elif defect == "duplicate":
        samples = pd.concat([samples, samples.iloc[[0]]], ignore_index=True)
    else:
        samples = pd.concat([samples, samples.iloc[[0]].assign(t_min=12.34)], ignore_index=True)
    gen = SimpleNamespace(sample=lambda *_: samples)
    with pytest.raises(three_arm_driver.ReplayDivergence) as error:
        cli._l0_prediction(gen, None, sched, frame_rows, make_fit(three_arm), three_arm, three_arm_driver)
    assert error.value.traj_id == 0 and error.value.reason.startswith(reason)
    if defect == "time":
        assert "12.34" in error.value.reason
    else:
        assert error.value.frame == 8


@pytest.mark.parametrize("arm,outcome", [("S", "undecidable"), ("P", "rejected")])
def test_dispersion_veto_order(cli, fast_run, monkeypatch, arm, outcome):
    from embryo4d.eval import three_arm_driver, three_arm_score
    ctx, sampled = fast_run
    def collapse(prop, sched, traj_id):
        return sampled(prop, sched, 0 if prop.arm == arm else traj_id)
    monkeypatch.setattr(three_arm_driver, "replay", collapse)
    if arm == "S":
        monkeypatch.setattr(three_arm_score, "upper_bound", tripwire)
    assert cli.run(ctx, True) == outcome
    summary = read_csv(ctx, "summary")
    assert summary.query("metric == 'R' and scope == 'total' and arm == @arm").value.iloc[0] == 0.
    assert np.isfinite(summary.query("metric in ['D', 'U']").iloc[:2].value).all() == (arm == "P")
    if arm == "S":
        assert "主对照未达到预定的离散度要求" in (result_dir(ctx)/"summary.md").read_text()


def test_nonfinite_p_ratio_never_starts_main_quantity(cli, fast_run, monkeypatch):
    from embryo4d.eval import three_arm_score
    ctx, _ = fast_run
    original = three_arm_score.ratio_table
    def ratio(by_fold, arm):
        out = original(by_fold, arm)
        if arm == "P":
            out["total"] = np.nan
        return out
    monkeypatch.setattr(three_arm_score, "ratio_table", ratio)
    monkeypatch.setattr(three_arm_score, "main_quantity", tripwire)
    monkeypatch.setattr(three_arm_score, "upper_bound", tripwire)
    assert cli.run(ctx, True) == "undecidable"


def test_nonfinite_upper_bound_input_publishes_undecidable(cli, fast_run, monkeypatch):
    from embryo4d.eval import three_arm_score
    ctx, _ = fast_run
    original = three_arm_score.main_quantity
    def bad(table, *args):
        d, by_time, total = original(table, *args)
        d.iloc[1] = np.nan
        return d, by_time, total
    monkeypatch.setattr(three_arm_score, "main_quantity", bad)
    assert cli.run(ctx, True) == "undecidable"
    assert read_csv(ctx, "by_fold").complete.all()
    assert (result_dir(ctx)/"manifest.json").is_file()


def test_same_count_changed_scoring_edges_is_common_failure(cli, fast_run, monkeypatch):
    ctx, _ = fast_run
    original = cli._scoring_edges
    def tamper(edges, key):
        pairs = original(edges, key)
        replacement = (pairs[0][1], pairs[0][0])
        assert replacement not in pairs
        return (replacement, *pairs[1:])
    monkeypatch.setattr(cli, "_scoring_edges", tamper)
    assert cli.run(ctx, True) == "undecidable"
    assert "评分边" in (result_dir(ctx)/"summary.md").read_text()


def test_l0_shell_failure_does_not_invalidate_other_arms(cli, fast_run, monkeypatch):
    from embryo4d.baselines.l0_causal import L0CausalGenerator
    ctx, _ = fast_run
    original = L0CausalGenerator.sample
    def outlier(self, inputs, m, seeds):
        df = original(self, inputs, m, seeds)
        if inputs.embryo == ctx.cfg.embryos[0]:
            df.loc[df.index[0], "ap"] = 1e5
        return df
    monkeypatch.setattr(L0CausalGenerator, "sample", outlier)
    assert cli.run(ctx, True) != "undecidable"
    rows = read_csv(ctx, "completeness")
    assert rows.loc[~rows.complete, ["arm", "reason"]].to_records(index=False).tolist() == [("L0_causal", "shell")]


def test_two_halves_score_their_own_sample_pairs(cli, fast_run, monkeypatch):
    from embryo4d.eval import three_arm_score
    ctx, _ = fast_run
    original = three_arm_score.fold_time_terms
    half_rows = [[], []]
    current = []
    def observe(pred, names, obs, edges, scale):
        value = original(pred, names, obs, edges, scale)
        if len(pred) == 16:
            current.append((value["es_um"], scale, pred.copy(), names, obs, edges))
        return value
    monkeypatch.setattr(three_arm_score, "fold_time_terms", observe)
    assert cli.run(ctx, True) != "undecidable"
    full = read_csv(ctx, "by_fold")
    for j, (fold, landmark) in enumerate(full.query("arm == 'P'")[["fold", "landmark"]].itertuples(index=False)):
        for h in range(2):
            a, b = current[j*4+h*2:j*4+h*2+2]
            vals = [original(item[2], item[3], item[4], item[5], item[1])["es_um"] for item in (a, b)]
            half_rows[h].append((vals[0]-vals[1])/a[1])
    assert len(current) == 34*4
    summary = read_csv(ctx, "summary").query("metric == 'D_half'").set_index("key")
    for h, key in enumerate(("0–15", "16–31")):
        assert summary.loc[key, "value"] == pytest.approx(np.mean(half_rows[h]))
