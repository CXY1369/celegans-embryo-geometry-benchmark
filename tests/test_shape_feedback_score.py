import ast
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from embryo4d.eval import shape_feedback_score as sf
from embryo4d.eval.three_arm_driver import Schedule
from embryo4d.geometry import shape_feedback_geom as geom
from scripts import run_shape_feedback as runner
from test_three_arm_model import make_fit


def score_tables():
    folds = tuple(f"Fake{i:02}" for i in range(17))
    rows = [dict(arm=arm, fold=fold, landmark=t, complete=True, es_um=1. if arm == "F" else 2.,
                 a=3., e=4., b_eval_um=5., n_edges=1) for arm in ("F", "N") for fold in folds
            for t in ("early", "late")]
    new = pd.DataFrame(rows)
    old = new.loc[new.arm.eq("N")].copy()
    complete = new[["arm", "fold", "complete"]].drop_duplicates()
    return folds, new, old, complete


@pytest.mark.parametrize("defect", [None, "missing", "duplicate", "es_um", "a", "e", "b_eval_um", "n_edges"])
def test_n_reproduction_checks_all_34_keys_and_fields(defect):
    folds, new, old, _ = score_tables()
    if defect == "missing":
        old = old.iloc[1:]
    elif defect == "duplicate":
        old = pd.concat([old, old.iloc[:1]], ignore_index=True)
    elif defect:
        old.loc[old.index[0], defect] += 1 if defect == "n_edges" else 1e-5
    repro = sf.n_reproduction(new, old, folds=folds)
    assert len(repro) == 34
    assert bool(repro.passed.all()) is (defect is None)


@pytest.mark.parametrize("inputs,repro,rf,rn,d,u,decision", [
    (False, True, .6, .6, -.1, -.01, "undecidable"),
    (True, False, .6, .6, -.1, -.01, "undecidable"),
    (True, True, None, .6, -.1, -.01, "undecidable"),
    (True, True, .6, np.nan, -.1, -.01, "undecidable"),
    (True, True, .49, .49, -.1, -.01, "undecidable"),
    (True, True, .6, .6, np.nan, -.01, "undecidable"),
    (True, True, .6, .6, -.1, np.inf, "undecidable"),
    (True, True, .49, .5, -.1, -.01, "rejected"),
    (True, True, .5, .5, -.1, -.01, "supported"),
    (True, True, .5, .6, -.1, 0., "no_gain"),
    (True, True, .6, .6, .01, .01, "no_gain"),
])
def test_decision_order_and_boundaries(inputs, repro, rf, rn, d, u, decision):
    actual, sentence = sf.decide_feedback(inputs, repro, rf, rn, d, u)
    assert actual == decision and "P" not in sentence and "S" not in sentence
    assert ("方向偏向 N" in sentence) is (actual == "no_gain" and d > 0)


def _result(new, old, complete):
    occ = new[["arm", "fold", "landmark"]].assign(es=np.nan, reason="infeasible", n_expected=32, n_decoded=0)
    return dict(by_fold=new.to_dict("records"), occupancy=occ.to_dict("records"), secondary=[],
                diag7=[], references=[], solver_diag=[], kappa_by_fold=[], old_n=old.to_dict("records"),
                completeness=complete.to_dict("records"))


@pytest.mark.parametrize("condition", ["failed_trajectory", "overflow", "decode_only"])
def test_failures_and_overflow_reach_summary(condition, tmp_path, monkeypatch):
    folds, new, old, complete = score_tables()
    result = "supported" if condition == "decode_only" else "undecidable"
    if condition != "decode_only":
        monkeypatch.setattr(sf.base, "main_quantity", lambda *a: pytest.fail("main quantity called"))
    if condition == "failed_trajectory":
        fit = make_fit(runner.three_arm)
        fit.gen.global_vel = np.zeros(3)
        schedule = Schedule(folds[0], 1, 2, ("ABa",), np.zeros((1, 3)), {}, {1: ("ABa",), 2: ("ABa",)})
        prediction, steps, failures = runner._replay_arm(
            fit, schedule, 1, "F", kappa=.2, points=np.zeros((1, 3)), nhat={1: {"ABa": 2.}})
        assert prediction is None and steps[0]["status"] == "infeasible"
        assert failures == [dict(traj_id=0, frame=1, substep=0, where="begin_step", reason="infeasible")]
        complete.loc[complete.index[0], "complete"] = False
        for key, value in failures[0].items():
            complete.loc[complete.index[0], key] = value
        new.loc[0, "complete"] = False
        new.loc[0, "es_um"] = np.nan
    if condition == "overflow":
        terms = sf.edge_score(np.zeros((32, 2, 3)), ("a", "b"),
                              {"a": np.array([1e200, 0., 0.]), "b": np.zeros(3)}, [("a", "b")], 5.)
        assert np.isnan(terms["es_um"]) and np.isnan(terms["a"]) and np.isnan(terms["e"])
        for key, value in terms.items():
            new.loc[0, key] = value
    stage = SimpleNamespace(out_root=tmp_path, embryos=folds, hashes={})
    main = runner._aggregate(stage, [_result(new, old, complete)])
    summary = (tmp_path / "summary.md").read_text()
    assert main["decision"] == result
    assert main["message"] in summary and sf.BOTTOM_LINE in summary


def test_edge_invalid_inputs_and_unknown_valueerrors_abort(monkeypatch):
    names = ("a", "b")
    obs = {"a": np.ones(3), "b": np.zeros(3)}
    pred = np.zeros((32, 2, 3))
    edges = [("a", "b")]
    for args in [(pred[:-1], names, obs, edges, 1.), (pred, ("a", "a"), obs, edges, 1.),
                 (pred, names, {"a": [np.nan]*3, "b": np.zeros(3)}, edges, 1.),
                 (pred, names, obs, edges, np.nan), (pred, names, obs, [], 1.),
                 (pred, names, obs, edges*2, 1.)]:
        with pytest.raises(ValueError):
            sf.edge_score(*args)
    def wrong(*args):
        raise ValueError("unexpected endpoint failure")
    monkeypatch.setattr(sf.base, "fold_time_terms", wrong)
    with pytest.raises(ValueError, match="unexpected endpoint failure"):
        sf.edge_score(pred, names, obs, edges, 1.)


def test_reference_plan_once_and_arm_specific_failures(monkeypatch):
    raw = np.zeros((4, 2, 2), dtype=np.int32)
    raw[0, 0, 0] = 1
    raw[2, 0, 0] = 2
    points = np.array([[0., 0., 0.], [.5, 0., 0.]])
    sites = dict(a=points[0], b=points[1])
    labels = {1: "a", 2: "b"}
    mapping = {"a": "a", "b": "b"}
    codes = {"a": 1, "b": 2}
    f2 = np.ones((2, 1, 1), dtype=bool)
    obs = geom.obs_label_grid(raw, labels, mapping, codes)
    calls = []
    build = geom.power_formal.site_plan

    def counted(*args):
        calls.append(True)
        return build(*args)

    monkeypatch.setattr(geom.power_formal, "site_plan", counted)
    missing, _ = sf.references(raw, labels, sites, sites, {}, {"a": 1.}, points, f2, obs, mapping, codes, 2)
    assert [row["status"] for row in missing] == ["converged", "missing_target", "missing_target"]
    centroids, _ = sf.references(raw, labels, sites, {"a": sites["a"]}, {}, {"a": 1., "b": 1.},
                                 points, f2, obs, mapping, codes, 2)
    assert [row["status"] for row in centroids] == ["bad_sites", "bad_sites", "converged"]
    unknown, _ = sf.references(raw, labels, sites, sites, {}, {"a": 1., "b": 1.},
                               points, f2, None, mapping, codes, 2)
    assert [row["status"] for row in unknown] == ["unknown_label"] * 3
    assert all(np.isnan(row["distance"]) for row in unknown)
    assert len(calls) == 3


def test_occupancy_summary_only_uses_complete_fold_pairs():
    table = pd.DataFrame([dict(arm=arm, fold=e, landmark=t, es=(np.nan if (arm,e,t) == ("F","B","early")
                                 else 2. if arm == "F" else .5), reason="fixture", n_expected=32, n_decoded=32)
                          for arm in ("F", "N") for e in ("A", "B") for t in ("early", "late")])
    result, missing = sf.occupancy_summary(table)
    assert result.overall_F_minus_N.unique().tolist() == [1.5]
    assert result.groupby("arm").overall_es.first().to_dict() == {"F": 2., "N": .5}
    assert result.loc[result.fold.eq("B"), "fold_mean_F_minus_N"].isna().all()
    assert missing[["fold", "n_paired_folds", "n_total_folds"]].iloc[0].to_list() == ["B", 1, 2]


def test_no_call_to_frozen_decide():
    tree = ast.parse(Path(sf.__file__).read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            assert not (isinstance(node.func, ast.Attribute) and node.func.attr == "decide")
