"""Donor count contracts using synthetic trajectories and records."""

import json
from collections import Counter
from itertools import combinations

import pytest

from embryo4d.baselines.l0_corr import LENGTH_GRID, L0CorrGenerator
from embryo4d.eval.constants import STAGES_MIN
from embryo4d.external import du_uncompressed as u
from test_du_uncompressed import tiny_axes


@pytest.fixture
def diagnostic():
    from embryo4d.external import du_donor_count

    return du_donor_count


@pytest.fixture
def axes():
    return {name: tiny_axes(name, (i + 1) / 12) for i, name in enumerate("ABCD")}


def test_subsets(diagnostic):
    items = diagnostic.subsets()
    counts = dict(zip(range(4, 11), (210, 252, 210, 120, 45, 10, 1)))
    assert len(items) == len(set(items)) == 848
    assert Counter(map(len, items)) == counts
    assert items == [c for k in counts for c in combinations(diagnostic.EMBRYOS, k)]
    assert diagnostic.subsets_sha256(items) == diagnostic.subsets_sha256(diagnostic.subsets())


def test_fit_subset(diagnostic, axes, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("called a held-out or sampling function")

    for name in ("sample_arms", "_score_main", "_prepare_query"):
        monkeypatch.setattr(u, name, forbidden)
    generators = []

    class RecordingGenerator(L0CorrGenerator):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            generators.append(self)

    monkeypatch.setattr(diagnostic, "L0CorrGenerator", RecordingGenerator)
    fit = diagnostic.fit_subset(axes)
    assert fit["ok"] is True
    assert fit["donors"] == list(axes)
    assert fit["k"] == 4
    assert fit["share"].keys() == set(STAGES_MIN)
    assert all(0 <= share <= .9 for share in fit["share"].values())
    assert fit["ell"] in LENGTH_GRID
    assert "L0CausalGenerator" not in vars(diagnostic)
    generator, = generators
    event, = [entry for entry in generator.audit if entry["event"] == "corr_fit"]
    for key in ("n_pairs_by_stage", "zero_reason_by_stage", "loss_by_ell"):
        assert fit[key] == event["diagnostics"][key]
    assert fit["pooled_variance_fraction"] == 1
    assert fit["template_n_iter"].keys() == set(STAGES_MIN)


def test_template_failure(diagnostic, axes, monkeypatch):
    def fail(_):
        raise diagnostic.du_roll.TemplateFailure("x")

    monkeypatch.setattr(diagnostic.du_roll, "fit_stage_template", fail)
    fit = diagnostic.fit_subset(axes)
    assert fit.pop("seconds") >= 0
    assert fit == {"ok": False, "reason": "template", "detail": "x", "stage": STAGES_MIN[0],
                   "donors": list(axes), "k": 4}


def _successful(donors, share, *, ell=12, pooled=1):
    return {"ok": True, "donors": list(donors), "k": len(donors), "ell": ell,
            "share": dict.fromkeys(STAGES_MIN, share), "zero_reason_by_stage": {},
            "pooled_variance_fraction": pooled}


def _failed(donors, reason):
    return {"ok": False, "donors": list(donors), "k": len(donors), "reason": reason}


def test_summarize(diagnostic):
    first, second = STAGES_MIN[:2]
    low = _successful("ABCD", .4)
    low["share"].update({first: 0, second: 0})
    low["zero_reason_by_stage"][first] = "fixture"
    fits = [low, _successful("ABCE", .6, ell=16), _failed("ABCF", "template"),
            _successful("ABCDE", .9, pooled=.5), _failed("ABCDEF", "error")]
    summary = diagnostic.summarize(fits)
    by_k = summary["by_k"]
    assert by_k[4] == {
        "n_attempted": 3, "n_ok": 2, "n_failed": 1, "failure_counts": {"template": 1},
        "min": pytest.approx(.36), "q1": pytest.approx(.42), "median": pytest.approx(.48),
        "q3": pytest.approx(.54), "max": pytest.approx(.6), "mean": pytest.approx(.48),
        "frac_stage_zero": .05, "frac_stage_zero_unestimable": .025, "frac_stage_zero_fitted": .025,
        "frac_stage_at_cap": 0, "ell_counts": {12: 1, 16: 1}, "pooled_variance_fraction": 1,
    }
    assert by_k[5] == {
        "n_attempted": 1, "n_ok": 1, "n_failed": 0, "failure_counts": {},
        **dict.fromkeys(("min", "q1", "median", "q3", "max", "mean"), pytest.approx(.9)),
        "frac_stage_zero": 0, "frac_stage_zero_unestimable": 0, "frac_stage_zero_fitted": 0,
        "frac_stage_at_cap": 1, "ell_counts": {12: 1}, "pooled_variance_fraction": .5,
    }
    assert by_k[6] == {
        "n_attempted": 1, "n_ok": 0, "n_failed": 1, "failure_counts": {"error": 1},
        **dict.fromkeys(("min", "q1", "median", "q3", "max", "mean", "frac_stage_zero",
                         "frac_stage_zero_unestimable", "frac_stage_zero_fitted",
                         "frac_stage_at_cap", "pooled_variance_fraction")),
        "ell_counts": {},
    }
    assert summary["by_k_stage"][4] == {
        s: {"mean": .3, "frac_zero": .5} if s in (first, second) else {"mean": .5, "frac_zero": 0}
        for s in STAGES_MIN
    }
    assert summary["by_k_stage"][6] == dict.fromkeys(STAGES_MIN, {"mean": None, "frac_zero": None})
    assert summary["by_k_embryo"][4]["A"] == {
        "n_in": 2, "mean_in": pytest.approx(.48), "n_out": 0, "mean_out": None, "difference": None,
    }
    assert summary["by_k_embryo"][4]["D"] == {
        "n_in": 1, "mean_in": pytest.approx(.36), "n_out": 1,
        "mean_out": pytest.approx(.6), "difference": pytest.approx(-.24),
    }
    assert summary["by_k_embryo"][4]["F"] == {
        "n_in": 0, "mean_in": None, "n_out": 2, "mean_out": pytest.approx(.48), "difference": None,
    }
    assert summary["by_k_embryo"][6]["D"] == dict.fromkeys(("mean_in", "mean_out", "difference")) | {
        "n_in": 0, "n_out": 0,
    }
    assert summary["nested"][4] == {
        "n_possible": 2, "n_pairs": 2, "mean": pytest.approx(.42), "median": pytest.approx(.42),
        "q1": pytest.approx(.36), "q3": pytest.approx(.48), "frac_positive": 1,
    }
    assert summary["nested"][5] == {
        "n_possible": 1, "n_pairs": 0,
        **dict.fromkeys(("mean", "median", "q1", "q3", "frac_positive")),
    }
    assert summary["nested_by_added"][4] == {
        **dict.fromkeys("ABCF", {"n_pairs": 0, "mean": None, "frac_positive": None}),
        "D": {"n_pairs": 1, "mean": pytest.approx(.3), "frac_positive": 1},
        "E": {"n_pairs": 1, "mean": pytest.approx(.54), "frac_positive": 1},
    }
    assert summary["note"] == "子集高度重叠，不独立；不报告标准误和 p 值。"


def test_run(diagnostic, tmp_path, monkeypatch):
    # The temp tree stands in for the development output root and data root.
    out = tmp_path / "output"
    root = tmp_path / "raw"
    monkeypatch.setattr(diagnostic, "DEV_DIR", tmp_path)
    monkeypatch.setattr(u, "RAW_DIR", root)
    monkeypatch.setattr(diagnostic, "EMBRYOS", tuple("ABC"))
    loaded = []

    def load(name, path):
        assert path == root
        loaded.append(name)
        return object()

    monkeypatch.setattr(diagnostic, "load_axes", load)
    monkeypatch.setattr(diagnostic, "fit_subset", lambda axes: _successful(axes, .25))
    kwargs = {"out_dir": out, "root": root, "embryos": tuple("ABC"), "sizes": (2, 3)}
    path = diagnostic.run(**kwargs)
    items = diagnostic.subsets(tuple("ABC"), (2, 3))
    digest = diagnostic.subsets_sha256(items)
    assert loaded == list("ABC")
    assert path == out / "fits.json"
    assert {p.name for p in out.iterdir()} == {"started.json", "fits.json", "summary.json"}
    marker = json.loads((out / "started.json").read_text())
    assert marker["subsets_sha256"] == digest
    fits = json.loads(path.read_text())
    assert fits["subsets_sha256"] == digest
    assert fits["n"] == len(items)
    assert [tuple(fit["donors"]) for fit in fits["fits"]] == items
    summary = json.loads((out / "summary.json").read_text())
    assert [summary["by_k"][str(k)]["n_ok"] for k in (2, 3)] == [3, 1]

    with pytest.raises(FileExistsError):
        diagnostic.run(**kwargs)
    with pytest.raises(ValueError):
        diagnostic.run(out_dir=diagnostic.OUT_DIR, root=tmp_path / "fake")
    with pytest.raises(ValueError):
        diagnostic.run(out_dir=u.REPO_ROOT / "runs/cmap_confirmation")
    alias = tmp_path / "alias"
    alias.symlink_to(u.REPO_ROOT / "runs/cmap_confirmation", target_is_directory=True)
    with pytest.raises(ValueError):
        diagnostic.run(**(kwargs | {"out_dir": alias}))
    for limit in (0, 12):
        with pytest.raises(ValueError):
            diagnostic.run(**(kwargs | {"limit": limit}))
    assert loaded == list("ABC")
