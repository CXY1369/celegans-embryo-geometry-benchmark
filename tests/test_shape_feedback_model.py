import numpy as np
import pandas as pd
import pytest

from embryo4d.eval import three_arm_driver as driver
from embryo4d.geometry import shape_feedback_geom as geom
from embryo4d.models import shape_feedback as sf, three_arm
from test_three_arm_model import make_fit


@pytest.fixture
def schedule():
    names = ("ABa", "ABp", "EMS")
    daughters = ("ABa", "ABpa", "ABpp", "EMS")
    return driver.Schedule("Fake", 1, 3, names, np.array([[0., -0., 0.], [1., 0., 0.], [2., 0., 0.]]),
                           {1: (("ABp", "ABpa", "ABpp", "ap"),)}, {1: names, 2: daughters, 3: daughters})


def _fit(velocity):
    fit = make_fit(three_arm)
    fit.gen.global_vel = np.asarray(velocity, dtype=np.float64)
    return fit


def _targets(schedule):
    return {fr: dict.fromkeys(names, 4.0) for fr, names in schedule.names_by_frame.items()}


@pytest.mark.parametrize("kappa,c_fb", [(0., 1.), (.1, 0.)])
def test_feedback_switch_traces_are_bitwise(kappa, c_fb, schedule, monkeypatch):
    fit = _fit([.03, .01, -.02])
    points = np.array([[i + .25, 1., 2.] for i in range(4)])
    calls = []

    def solve(points, sites, targets):
        calls.append(len(sites))
        return geom.Solved("not_converged", np.where(np.arange(len(points)) < len(sites),
                                                     np.arange(len(points)), -1), 12, .2, 0.)

    monkeypatch.setattr(geom, "solve", solve)
    traces = {}

    def capture(arm):
        trace = traces.setdefault(arm, [])

        def record(pos, widths, where):
            three_arm.check_state(pos, widths, where)
            trace.append((where, pos.copy()))
        return record

    paths = {}
    for arm, coefficient, multiplier in [("N", 0., 0.), ("F", kappa, c_fb)]:
        monkeypatch.setattr(sf, "check_state", capture(arm))
        prop = sf.FeedbackPropagator(fit, arm, coefficient, multiplier, points)
        divide = prop.divide

        def recorded_divide(state, *args):
            divide(state, *args)
            traces[arm].append(("divide", state.pos.copy()))

        prop.divide = recorded_divide
        begin = prop.begin_step

        def recorded_begin(state, counts):
            info = begin(state, counts)
            assert bool(np.any(info.table.vector(state.names))) is (arm == "F" and coefficient != 0.)
            return info

        prop.begin_step = recorded_begin
        paths[arm] = sf.replay_feedback(prop, schedule, 3, _targets(schedule)).positions
    assert calls == [3, 4]
    assert len(traces["N"]) == 33
    for (where_f, f), (where_n, n) in zip(traces["F"], traces["N"], strict=True):
        assert where_f == where_n
        assert sf.bitwise_equal(f, n)
    original = driver.replay(three_arm.Propagator(fit, "N"), schedule, 3)
    for fr in original:
        assert sf.bitwise_equal(paths["F"][fr], original[fr])
        assert sf.bitwise_equal(paths["N"][fr], original[fr])


@pytest.mark.parametrize("kappa", [.1, sf.KAPPA_MAX])
def test_single_site_analytic_step(kappa):
    fit = _fit([0., 0., 0.])
    s = driver.Schedule("Fake", 1, 2, ("ABa",), np.zeros((1, 3)), {}, {1: ("ABa",), 2: ("ABa",)})
    center = np.array([[.25, .125, -.25]])
    prop = sf.FeedbackPropagator(fit, "F", kappa, 1., center)
    output = sf.replay_feedback(prop, s, 0, {1: {"ABa": 1.}})
    np.testing.assert_allclose(output.positions[2], sf.DT_MIN * kappa * center, rtol=1e-14)
    if kappa == sf.KAPPA_MAX:
        np.testing.assert_allclose(center - output.positions[2], center / 2)


def test_division_feedback_is_held_by_name(schedule, monkeypatch):
    fit = _fit([.2, -.1, .3])
    centers = np.array([[.5, 0., 0.], [2.5, 0., 0.], [4.5, 0., 0.], [6.5, 0., 0.]])
    calls, observed, divisions = [], [], []
    prop = sf.FeedbackPropagator(fit, "F", .2, 1., centers)
    started = prop.begin_step
    substeps = prop.substeps
    after_divide = sf.FeedbackTable.after_divide

    def begin(state, targets):
        steps = started(state, targets)
        observed.append((state.names.copy(), state.pos.copy()))
        return steps

    def solve(points, sites, targets):
        calls.append(sites.copy())
        return geom.Solved("converged", np.where(np.arange(len(points)) < len(sites),
                                                 np.arange(len(points)), -1), 1, 0., 0.)

    def sub(state, frame, count, table):
        b = table.vector(state.names)
        before = state.pos.copy()
        result = substeps(state, frame, count, table)
        expected = before + count * prop.base.h * (fit.gen.global_vel + b)
        np.testing.assert_allclose(state.pos, expected, atol=2e-15)
        observed.append(dict(zip(state.names, b.copy(), strict=True)))
        return result

    def divide(table, batch):
        divisions.append(batch)
        return after_divide(table, batch)

    prop.begin_step = begin
    prop.substeps = sub
    monkeypatch.setattr(geom, "solve", solve)
    monkeypatch.setattr(sf.FeedbackTable, "after_divide", divide)
    result = sf.replay_feedback(prop, schedule, 0, _targets(schedule))
    assert len(calls) == 2 and len(divisions) == 1
    for name in ("ABa", "EMS"):
        np.testing.assert_array_equal(observed[1][name], observed[2][name])
    assert np.any(observed[1]["ABp"]) and "ABp" not in observed[2]
    assert list(observed[2]) == ["ABa", "ABpa", "ABpp", "EMS"]
    for name in ("ABpa", "ABpp"):
        assert np.all(observed[2][name] == 0) and np.any(observed[4][name])
    expected = sf.DT_MIN / 2 * (np.mean(list(observed[1].values()), axis=0)
                               + np.mean(list(observed[2].values()), axis=0))
    np.testing.assert_allclose([result.steps[0][f"applied_{axis}"] for axis in ("ap", "lr", "dv")], expected)


def test_feedback_rejects_missing_bystander_and_duplicate_names(schedule, monkeypatch):
    prop = sf.FeedbackPropagator(_fit([0., 0., 0.]), "N", 0., 0., None)
    after_divide = sf.FeedbackTable.after_divide

    def damaged(table, batch):
        after_divide(table, batch)
        del table._values["EMS"]

    monkeypatch.setattr(sf.FeedbackTable, "after_divide", damaged)
    with pytest.raises(sf.FeedbackKeyError):
        sf.replay_feedback(prop, schedule, 0)
    with pytest.raises(sf.FeedbackKeyError):
        sf.FeedbackTable(["ABa", "ABa"], np.zeros((2, 3)))
    with pytest.raises(sf.FeedbackKeyError):
        sf.FeedbackTable(["ABa"], np.zeros((1, 3))).after_divide([("ABa", "ABap", "ABap", "ap")])


def test_counts_use_unrounded_volume_training_median_and_fallback():
    events = pd.DataFrame([dict(embryo=e, mother="m", daughter_1="z", daughter_2="a",
                                mother_end_frame=1, birth_frame=2) for e in ("a", "b", "c", "held")])
    volumes = pd.DataFrame([(e, t, cell, val) for e, z in zip(events.embryo, [2, 4, 8, 100], strict=True)
                            for t, cell, val in [(1, "m", 99), (4, "z", z), (4, "a", 4)]],
                           columns=["embryo", "frame", "cell", "n_voxels"])
    truth = {"m": 7.1}
    batches = {1: (("m", "z", "a", "none"),), 3: (("z", "zx", "zy", "none"),)}
    before = sf.share_table(volumes[volumes.embryo.ne("held")], events[events.embryo.ne("held")], "held")
    volumes.loc[volumes.embryo.eq("held") & volumes.cell.eq("m"), "n_voxels"] = 999
    after = sf.share_table(volumes[volumes.embryo.ne("held")], events[events.embryo.ne("held")], "held")
    assert before == after == {"m": (.5, 3)}
    path, missing = sf.propagate_counts(truth, batches, 1, 4, before)
    assert path[2] == path[3] == {"z": 3.55, "a": 3.55}
    assert path[4] == {"a": 3.55, "zx": 1.775, "zy": 1.775}
    assert missing == 1 and sf.solver_targets(path[4], ["zx", "a"]).tolist() == [2, 4]
    with pytest.raises(sf.InputStop):
        sf.start_counts(np.array([[[1]]]), {1: "a"}, ["z"])


def _kappa_fixture(factor):
    names = ["a", "b", "c", *[f"extra{i}" for i in range(47)]]
    traj, sites, steps = [], [], []
    for embryo in ("A", "B"):
        for fr in range(6):
            for i, name in enumerate(names if fr == 5 else names[:3]):
                traj.append((embryo, fr, name, fr * sf.DT_MIN, i * fr * factor + 5 * fr, 0, 0))
        for fr, status in enumerate(("converged", "not_converged", "invalid_input", "infeasible")):
            steps.append((embryo, fr, status))
            indices = range(2) if fr == 0 or embryo == "A" else range(3)
            for i in indices:
                sites.append((embryo, fr, names[i], i * fr * factor + 5 * fr + i / sf.DT_MIN, 0, 0, 1, i == 0))
    return (pd.DataFrame(sites, columns=["embryo", "frame", "cell", "c_ap", "c_lr", "c_dv", "n_points", "adj_bg"]),
            pd.DataFrame(steps, columns=["embryo", "frame", "status"]),
            pd.DataFrame(traj, columns=["embryo", "frame", "cell", "t_min", "ap", "lr", "dv"]))


@pytest.mark.parametrize("factor", [-.15, .15, .9, 0.])
def test_kappa_weighted_centered_closed_form(factor, monkeypatch):
    monkeypatch.setattr(sf, "velocity", lambda fit, name: np.zeros(3))
    inputs = _kappa_fixture(factor)
    result, diag, excluded = sf.fit_kappa(*inputs, None, ("B", "A"))
    assert result["kappa_raw"] == pytest.approx(factor, abs=1e-14)
    assert result["kappa"] == pytest.approx(np.clip(factor, 0, sf.KAPPA_MAX), abs=1e-14)
    if factor:
        assert result["rss_ratio"] == pytest.approx((factor-result["kappa"])**2 / factor**2, abs=1e-13)
    else:
        assert np.isnan(result["rss_ratio"])
    assert diag.w.to_list() == [1/8]*6 + [1/12]*3
    np.testing.assert_allclose(diag.groupby(["embryo", "frame"])[["a_ap", "y_ap"]].mean(), 0, atol=1e-14)
    assert (excluded[["infeasible", "invalid_input"]].to_numpy() == 1).all()
    assert result["n_rows"] == 27 and result["S_e"] == {"A": 2, "B": 2}


@pytest.mark.parametrize("case", ["zero_a", "nonfinite_a", "nonfinite_y", "no_valid"])
def test_kappa_degenerate_inputs(case, monkeypatch):
    monkeypatch.setattr(sf, "velocity", lambda fit, name: np.zeros(3))
    sites, steps, traj = _kappa_fixture(.125)
    if case == "zero_a":
        sites.c_ap = [traj.loc[traj.embryo.eq(e) & traj.frame.eq(fr) & traj.cell.eq(c), "ap"].iloc[0]
                      for e, fr, c in sites[["embryo", "frame", "cell"]].itertuples(index=False, name=None)]
        values, *_ = sf.fit_kappa(sites, steps, traj, None, ("A", "B"))
        assert np.isnan(values["kappa_raw"]) and values["kappa"] == 0
        return
    if case == "nonfinite_a":
        sites.loc[0, "c_ap"] = np.nan
    elif case == "nonfinite_y":
        traj.loc[0, "ap"] = np.nan
    else:
        sites.loc[sites.embryo.eq("A"), "n_points"] = 0
    with pytest.raises(sf.InputStop):
        sf.fit_kappa(sites, steps, traj, None, ("A", "B"))


def test_bytewise_comparison_detects_signed_zero():
    assert not sf.bitwise_equal(np.array([-0.]), np.array([0.]))
