from types import SimpleNamespace

import numpy as np
import pytest

from embryo4d.geometry import shape_feedback_geom as geom
from embryo4d.geometry.free_power import recursive_targets
from embryo4d.models import shape_feedback as sf


def _sites():
    raw = np.zeros((6, 4, 4), dtype=np.int32)
    raw[0, 0, 0] = 1
    raw[2, 0, 0] = 2
    sites = dict(a=np.array([0., 0., 0.]), b=np.array([.5, 0., 0.]))
    names = {1: "a", 2: "b"}
    return raw, names, sites, np.array([[0., 0., 0.], [.5, 0., 0.], [1., 0., 0.]])


@pytest.mark.parametrize("conflict", ["duplicate", "daughter", "wrong_arity", "empty"])
def test_build_plan_classifies_only_frozen_conflicts(conflict):
    raw, names, sites, _ = _sites()
    daughters = {}
    if conflict == "duplicate":
        names[2] = "a"
        sites = {}
    elif conflict == "daughter":
        names[2] = "mother"
        daughters["mother"] = ("a", "b")
    elif conflict == "wrong_arity":
        names[2] = "mother"
        daughters["mother"] = ("a",)
        with pytest.raises(ValueError, match="not enough values"):
            geom.build_plan(raw, names, sites, sites, daughters)
        return
    else:
        sites = {}
    status, plan = geom.build_plan(raw, names, sites, {}, daughters)
    assert status == ("empty_plan" if conflict == "empty" else "invalid_input")
    assert plan is None and geom.classify_plan(status, plan, which_sites="nuclear",
                                               targets_from="nhat", nhat_fr={}).status == status


@pytest.mark.parametrize("which", ["cache", "advance", "decode", "reference"])
@pytest.mark.parametrize("status", ["converged", "not_converged", "infeasible", "raises"])
def test_solver_results_and_errors_propagate_at_four_call_sites(which, status, monkeypatch):
    raw, names, sites, points = _sites()
    called = []

    def solver(points, sites, targets, volume):
        called.append(targets.copy())
        if status == "raises":
            raise ValueError("target array length")
        assigned = None if status == "infeasible" else np.array([0, -1, 0])
        return None, assigned, dict(status=status, iterations=11, err_last=.2)

    monkeypatch.setattr(geom, "free_power", solver)
    prop = sf.FeedbackPropagator(None, "F", .2, 0., points)
    state = SimpleNamespace(names=list(sites), pos=np.stack(list(sites.values())))

    def call():
        if which == "cache":
            return geom.cache_step(raw, names, sites, sites, {}, points)
        if which == "advance":
            return prop.begin_step(state, {"a": 1., "b": 1.})
        if which == "decode":
            return geom.decode(points, state.pos, [1, 1])
        plan_status, plan = geom.build_plan(raw, names, sites, sites, {})
        plan = geom.classify_plan(plan_status, plan, which_sites="centroid", targets_from="plan", nhat_fr=None)
        return geom.decode(points, plan.sites, plan.targets)

    if status == "raises":
        with pytest.raises(ValueError, match="target array length"):
            call()
    elif which == "advance" and status == "infeasible":
        with pytest.raises(sf.TrajectoryFail, match="infeasible"):
            call()
    else:
        result = call()
        if which == "cache":
            rows, step = result
            assert step["status"] == status
            if status != "infeasible":
                assert rows[0]["c_ap"] == .5 and rows[1]["n_points"] == 0
                assert rows[0]["adj_bg"] is True
            else:
                assert rows == []
        else:
            assert result.status == status
            if which == "advance":
                assert result.n_empty == 1 and result.table.vector(["a", "b"])[1].sum() == 0.
                assert result.table.vector(["a", "b"])[0, 0] == pytest.approx(.1)
    assert len(called) == 1


@pytest.mark.parametrize("kind", ["empty", "nonfinite", "coincident"])
def test_bad_sites_advancement_and_decoding_never_call_solver(kind, monkeypatch):
    sites = {"empty": np.empty((0, 3)), "nonfinite": np.array([[np.nan, 0., 0.]]),
             "coincident": np.zeros((2, 3))}[kind]
    names = [str(i) for i in range(len(sites))]
    monkeypatch.setattr(geom, "free_power", lambda *a: pytest.fail("solver called"))
    prop = sf.FeedbackPropagator(None, "F", .2, 1., np.zeros((4, 3)))
    with pytest.raises(sf.TrajectoryFail, match="bad_sites"):
        prop.begin_step(SimpleNamespace(names=names, pos=sites), dict.fromkeys(names, 1.))
    assert geom.decode(None, sites, []).status == "bad_sites"


@pytest.mark.parametrize("kind", ["nonfinite", "coincident"])
def test_bad_sites_cache_never_calls_solver(kind, monkeypatch):
    raw, names, sites, points = _sites()
    sites["b"] = np.array([np.inf, 0., 0.]) if kind == "nonfinite" else sites["a"]
    monkeypatch.setattr(geom, "free_power", lambda *a: pytest.fail("solver called"))
    rows, info = geom.cache_step(raw, names, sites, sites, {}, points)
    assert not rows and info["status"] == "bad_sites"


@pytest.mark.parametrize("kind", ["none", "coincident"])
def test_reference_validation_order_and_direct_targets(kind, monkeypatch):
    raw, names, sites, _ = _sites()
    centroids = {"a": sites["a"]}
    if kind == "coincident":
        centroids["b"] = sites["a"]
    monkeypatch.setattr(geom, "free_power", lambda *a: pytest.fail("solver called"))
    ok, plan = geom.build_plan(raw, names, sites, centroids, {})
    assert geom.classify_plan(ok, plan, which_sites="centroid", targets_from="nhat",
                              nhat_fr={"a": 2.}).status == "missing_target"
    assert geom.classify_plan(ok, plan, which_sites="centroid", targets_from="plan",
                              nhat_fr=None).status == "bad_sites"
    assert geom.classify_plan(ok, plan, which_sites="centroid", targets_from="nhat",
                              nhat_fr={"a": 2., "b": 5.}).status == "bad_sites"
    selected = geom.classify_plan(ok, plan, which_sites="nuclear", targets_from="nhat",
                                  nhat_fr={"a": 2., "b": 5.})
    assert selected.status == "ok"
    assert selected.targets.tolist() == [2, 5]
    assert recursive_targets(plan, {"a": 2., "b": 5.}).tolist() != [2, 5]


def test_site_dimensions_are_code_errors():
    with pytest.raises(ValueError):
        geom.check_sites(np.empty((0, 2)))
    with pytest.raises(ValueError):
        geom.check_sites([None, np.zeros(2)])
    with pytest.raises(TypeError):
        geom.check_sites(3)


def test_shared_label_mapping_one_hot_and_energy_score():
    raw = np.zeros((6, 2, 2), dtype=np.int32)
    raw[0, 0, 0], raw[4, 0, 0] = 1, 2
    grid = raw[::2, ::2, ::2]
    f2 = np.array([True, True, False]).reshape(grid.shape)
    nuclei = {"d1": np.zeros(3), "d2": np.ones(3)}
    status, plan = geom.build_plan(raw, {1: "m", 2: "obs_only"}, nuclei, {}, {"m": ("d1", "d2")})
    assert status == "ok" and plan.cell_names == ("d1",)
    names = {"d1", "d2", "pred_only"}
    mapped = geom.mapping({"m", "obs_only"}, names, {"m": ("d1", "d2")})
    assert mapped["d1"] == mapped["d2"] == "m"
    codes = geom.label_codes({"m", "obs_only"}, {mapped[name] for name in names})
    obs = geom.obs_label_grid(raw, {1: "m", 2: "obs_only"}, mapped, codes)
    s1 = geom.pred_label_grid(grid.shape, f2, np.array([0, -1]), ["d2"], mapped, codes)
    s2 = geom.pred_label_grid(grid.shape, f2, np.array([0, 1]), ["d1", "pred_only"], mapped, codes)
    swap = geom.pred_label_grid(grid.shape, f2, np.array([0, -1]), ["d1"], mapped, codes)
    assert geom.occupancy_distance(s1, swap) == 0
    assert geom.occupancy_distance(s1, obs) == np.sqrt(2)
    assert geom.occupancy_distance(s2, obs) == 2
    onehot = np.eye(len(codes)+1)
    assert geom.occupancy_distance(s2, obs) == np.linalg.norm(onehot[s2] - onehot[obs])
    expected = ((np.sqrt(2) + 2.) / 2 - np.sqrt(2) / 2) / np.sqrt(4)
    assert geom.occupancy_es([s1, s2], obs, 2) == pytest.approx(expected)
    assert np.isnan(geom.occupancy_es([s1, None], obs, 2))
    assert geom.obs_label_grid(raw, {1: "m"}, mapped, codes) is None
