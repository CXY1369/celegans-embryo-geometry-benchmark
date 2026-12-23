"""Synthetic contracts for the fixed share-collapse check."""

from collections import Counter
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from embryo4d.eval.constants import STAGES_MIN
from embryo4d.external import du_uncompressed as u


@pytest.fixture
def synth():
    from embryo4d.external import share_collapse_synth
    return share_collapse_synth


def test_random_inputs_and_shared_truths(synth):
    first = synth.stage_draws(3)
    again = synth.stage_draws(3)
    for name in ("x", "covariance", "e", "g", "d", "distances", "chols", "correlated"):
        np.testing.assert_array_equal(getattr(first, name), getattr(again, name))
    null, delta = synth.stage_residuals(first, 0.)
    alt, alt_delta = synth.stage_residuals(first, .7)
    assert null.shape == alt.shape == (18, 48, 3)
    np.testing.assert_array_equal(delta, alt_delta)
    white_null = np.linalg.solve(first.chols, null[..., None])[..., 0]
    white_alt = np.linalg.solve(first.chols, alt[..., None])[..., 0]
    rng = np.random.default_rng([20269721, 3])
    x = rng.uniform(-25, 25, (48, 3))
    x[:, 1:] *= .6
    a = rng.standard_normal((48, 3, 3))
    np.testing.assert_array_equal(first.x, x)
    np.testing.assert_array_equal(first.covariance, a @ a.swapaxes(1, 2) / 3 + .5 * np.eye(3))
    np.testing.assert_array_equal(first.e, rng.standard_normal((18, 48, 3)))
    np.testing.assert_array_equal(first.g, rng.standard_normal((18, 48, 3)))
    np.testing.assert_array_equal(first.d, .3 * rng.standard_normal((9, 48, 3)))
    kernel = (synth._kernel(first.distances, 12.) + synth.KERNEL_JITTER * np.eye(48))
    kernel /= 1 + synth.KERNEL_JITTER
    correlated = np.linalg.cholesky(kernel) @ first.g
    np.testing.assert_allclose(white_null, first.e, atol=1e-12)
    np.testing.assert_allclose(white_alt, np.sqrt(.3) * first.e + np.sqrt(.7) * correlated, atol=1e-12)


def test_factors_and_centering(synth):
    draws = synth.stage_draws(7)
    r, delta = synth.stage_residuals(draws, .7)
    chols = synth.stage_factors(r, draws.chols, 5)
    np.testing.assert_array_equal(chols["T"], draws.chols)
    for c, l in enumerate(chols["S"]):
        np.testing.assert_allclose(l @ l.T, np.cov(r[:5, c], rowvar=False, ddof=1),
                                   rtol=0, atol=1e-10)
    changed = r.copy()
    changed[:9] *= 3
    np.testing.assert_array_equal(chols["I"], synth.stage_factors(changed, draws.chols, 5)["I"])
    changed = r.copy()
    changed[14:] *= 3
    np.testing.assert_array_equal(chols["I"], synth.stage_factors(changed, draws.chols, 5)["I"])

    pool = sum(np.sum((r[:5, c] - r[:5, c].mean(axis=0)) ** 2) / 12 for c in range(48)) / 48
    np.testing.assert_allclose(chols["P"], np.broadcast_to(np.sqrt(pool) * np.eye(3), (48, 3, 3)))
    zeros = synth.stage_factors(np.zeros_like(r), draws.chols, 4)
    np.testing.assert_array_equal(zeros["P"], np.broadcast_to(.001 * np.eye(3), (48, 3, 3)))
    rank_deficient = r.copy()
    rank_deficient[:5, 0] = [[0, 0, 0], [0, 0, 0], [1, 2, 3], [3, 2, 1], [4, 4, 4]]
    cov = np.cov(rank_deficient[:5, 0], rowvar=False, ddof=1)
    eigenvalues, vectors = np.linalg.eigh(cov)
    expected = (vectors * np.maximum(eigenvalues, 1e-8)) @ vectors.T
    l = synth.stage_factors(rank_deficient, draws.chols, 5)["S"][0]
    np.testing.assert_allclose(l @ l.T, expected, rtol=0, atol=1e-10)
    r0, r1 = synth.centered_residuals(r, delta, 5)
    for centered in (r0, r1):
        np.testing.assert_allclose(centered.mean(axis=0), 0, atol=1e-12)
    np.testing.assert_allclose(r1 - r0, delta[:5] - delta[:5].mean(axis=0), atol=1e-12)


def test_fixed_factors_across_perturbations_and_pooled_identity(synth, monkeypatch):
    original = synth.fit_stage
    calls = []

    def observe(chols, distances, residuals):
        calls.append(chols.copy())
        return original(chols, distances, residuals) if len(residuals) == 4 else {
            "share_at_12": 0., "share_best": 0., "ell_best": 12, "scale": 1.}

    monkeypatch.setattr(synth, "fit_stage", observe)
    records = synth.step2_rep(7)
    assert len(records) == 80
    factors = {(r["a"], r["k"], r["source"], r["perturbed"]): l
               for r, l in zip(records, calls, strict=True)}
    for a, k, source in product((0., .7), (4, 5, 6, 7, 9), "SIP"):
        np.testing.assert_array_equal(factors[a, k, source, False], factors[a, k, source, True])
    for a, perturbed in product((0., .7), (False, True)):
        np.testing.assert_array_equal(factors[a, 4, "S", perturbed], factors[a, 4, "P", perturbed])
        shares = [r["share_at_12"] for r in records if r["k"] == 4 and r["a"] == a
                  and r["perturbed"] == perturbed and r["source"] in "SIP"]
        assert len(shares) == 3
        np.testing.assert_allclose(shares, shares[0], atol=1e-12)


def test_large_sample_true_factors(synth):
    rng = np.random.default_rng(180)
    draws = synth.stage_draws(4)
    kernel = (synth._kernel(draws.distances, 12.) + synth.KERNEL_JITTER * np.eye(48))
    kernel /= 1 + synth.KERNEL_JITTER
    e, g, d = rng.standard_normal((3, 200, 48, 3))
    correlated = np.linalg.cholesky(kernel) @ g
    delta = draws.chols @ (.3 * d)[..., None]
    for a, lo, hi in ((0., 0., .05), (.7, .6, .8)):
        r = (draws.chols @ (np.sqrt(1-a) * e + np.sqrt(a) * correlated)[..., None])[..., 0]
        r0, r1 = synth.centered_residuals(r, delta[..., 0], 200)
        assert lo <= synth.fit_stage(draws.chols, draws.distances, r0)["share_at_12"] <= hi
        if a:
            assert .55 <= synth.fit_stage(draws.chols, draws.distances, r1)["share_at_12"] <= .75


def test_step1_schedule(synth, monkeypatch):
    base = object()
    structures = {True: object(), False: object()}
    reads, generated, fits = [], [], []

    def build_base_table():
        reads.append("base")
        return base

    def read_structure(**kwargs):
        reads.append(kwargs)
        return structures[kwargs.get("complete", False)]

    def make_dataset(seed, b, structure, *, correlated):
        complete = structure is structures[True]
        assert b is base and structure is structures[complete]
        generated.append((complete, seed, correlated))
        axes = {name: (complete, seed, correlated, name) for name in u.ALL}
        return SimpleNamespace(axes=axes)

    def fit_subset(axes):
        fits.append(tuple(axes.values()))
        return {"ok": True, "extra": "preserved"}

    for fn in (build_base_table, read_structure, make_dataset):
        monkeypatch.setattr(synth.du_uncompressed_synth, fn.__name__, fn)
    monkeypatch.setattr(synth.du_donor_count, "fit_subset", fit_subset)
    records = synth.step1_records()
    assert reads == ["base", {"complete": True}, {}]
    assert len(records) == len(fits) == 420
    assert set(generated) == {(complete, seed, corr)
                              for complete, seeds in ((True, range(20269701, 20269721)),
                                                      (False, range(20269731, 20269741)))
                              for seed, corr in product(seeds, (True, False))}
    assert len(generated) == 60
    balance = Counter()
    for row, fit in zip(records, fits, strict=True):
        is_u, seed, corr, _ = fit[0]
        assert (row["arm"], row["seed"], row["truth"], row["extra"]) == (
            "U" if is_u else "H", seed, "alt" if corr else "null", "preserved")
        j = 0 if is_u else seed - 20269731
        expected = tuple(sorted((u.ALL[j:] + u.ALL[:j])[:row["k"]]))
        assert tuple(row["donors"]) == expected
        assert fit == tuple((is_u, seed, corr, donor) for donor in expected)
        if not is_u:
            balance.update((row["truth"], row["k"], donor) for donor in expected)
    assert len(balance) == 140
    assert all(count == k for (_, k, _), count in balance.items())


@pytest.mark.parametrize(("d54", "d57", "f54", "f57", "label"), [
    (-.15, -.15, .9, .9, "A 有低谷"),
    (-.149, -.15, .9, .9, "C 其他"),
    (-.15, -.149, .9, .9, "C 其他"),
    (-.15, -.15, .899, .9, "C 其他"),
    (-.15, -.15, .9, .899, "C 其他"),
    (-.15, .049, 1, 1, "D 降而不回"),
    (-.15, -.049, 1, 1, "D 降而不回"),
    (-.15, .05, 1, 1, "C 其他"),
    (-.15, -.05, 1, 1, "C 其他"),
    (-.149, 0, 1, 1, "C 其他"),
    (.049, -.049, 1, 1, "B 无明显差异"),
    (.05, 0, 1, 1, "C 其他"),
    (0, -.05, 1, 1, "C 其他"),
])
def test_step1_labels(synth, d54, d57, f54, f57, label):
    d = {"d54": {"mean": d54, "frac_negative": f54, "n_pairs": 8},
         "d57": {"mean": d57, "frac_negative": f57, "n_pairs": 8}}
    assert synth.step1_label(d, 10) == label
    d["d57"]["n_pairs"] = 7
    assert synth.step1_label(d, 10) is None


def test_step1_summary_and_missing_pairs(synth):
    rows = []
    for seed, k in product(range(5), (4, 5, 6, 7)):
        share = {4: .9, 5: 0., 6: .25, 7: .5}[k]
        rows.append({"arm": "U", "truth": "alt", "k": k, "seed": seed,
                     "ok": (seed, k) not in {(0, 4), (1, 7), (2, 6)}, "ell": 12,
                     "share": dict.fromkeys(STAGES_MIN, share), "pooled_variance_fraction": .25})
    report = synth.summarize_step1(rows, {"U": range(5)})
    by_k = {r["k"]: r for r in report["groups"]}
    assert by_k[4] == {"arm": "U", "truth": "alt", "k": 4, "n_ok": 4, "n_failed": 1,
                      **dict.fromkeys(("min", "q1", "median", "q3", "max", "mean"), .9),
                      "frac_stage_at_cap": 1., "frac_stage_zero": 0., "ell_counts": {12: 4},
                      "pooled_variance_fraction": .25}
    assert by_k[5]["frac_stage_zero"] == 1.
    pair, = report["paired"]
    assert pair["d54"] == {"n_pairs": 3, "mean": -.9, "median": -.9, "frac_negative": 1}
    assert pair["d57"] == {"n_pairs": 3, "mean": -.5, "median": -.5, "frac_negative": 1}
    assert pair["d67"] == {"n_pairs": 2, "mean": -.25, "median": -.25, "frac_negative": 1}
    assert report["labels"]["U"] is None


def _stage_records(overrides):
    return [{"rep": rep, "a": .7, "k": k, "source": source, "perturbed": disturbed,
             "share_at_12": share, "share_best": share + .01, "scale": 1 + .25 * disturbed,
             "ell_best": 12 + 4 * rep}
            for rep, k, source, disturbed in product(range(2), (4, 5, 6, 7, 9), "TSIP", (False, True))
            for share in [overrides.get((disturbed, k, source), .75)]]


@pytest.mark.parametrize(("overrides", "low", "recovery", "disturbance", "valleys", "pool"), [
    ({}, "都不低", None, "都不低", [], "P 接近 T"),
    ({(False, 5, "S"): .60}, "仅 S 低", "到 7 恢复", "无扰动已低", ["S 有低谷"], "P 接近 T"),
    ({(False, 5, "S"): .50, (False, 7, "S"): .65}, "仅 S 低", "到 7 仍低", "无扰动已低",
     ["S 有低谷"], "P 接近 T"),
    ({(False, 5, "I"): .60, (True, 5, "S"): .50}, "仅 I 低", None, "仅在有扰动时低",
     ["I 有低谷"], "P 接近 T"),
    ({(False, 5, "I"): .50, (False, 5, "S"): .50, (False, 6, "P"): .65},
     "两者都低", None, "无扰动已低", ["S 有低谷", "I 有低谷"], None),
])
def test_step2_labels_and_summary(synth, overrides, low, recovery, disturbance, valleys, pool):
    report = synth.summarize_step2(_stage_records(overrides))
    label = report["labels"][0]
    assert (label["low_at_5"], label["recovery"], report["perturbation_label"], label["valleys"],
            label["pooled_label"]) == (low, recovery, disturbance, valleys, pool)
    groups = {(r["k"], r["source"], r["perturbed"]): r for r in report["groups"]}
    assert groups[5, "T", False]["share_at_12"] == {
        **dict.fromkeys(("mean", "median", "q1", "q3"), .75), "frac_zero": 0}
    assert groups[5, "T", False]["ell_best_counts"] == {12: 1, 16: 1}
    assert groups[5, "T", False]["share_best"]["mean"] == .76
    assert groups[5, "T", True]["scale"]["mean"] == 1.25
    assert len(report["paired"]) == 82
    assert all(r["mean"] == .25 for r in report["paired"] if r["contrast"] == "scale 有 − 无")


@pytest.mark.parametrize("state", ("nonempty", "protected", "protected_link", "started"))
def test_output_guard(synth, tmp_path, monkeypatch, state):
    allowed = tmp_path / "formal"
    protected = tmp_path / "protected"
    protected.mkdir()
    dev = tmp_path / "dev"
    dev.mkdir()
    monkeypatch.setattr(synth, "FORMAL_DIRS", {"step1": allowed})
    monkeypatch.setattr(synth, "DEV_DIR", dev)
    monkeypatch.setattr(synth, "PROTECTED", (protected,))
    path = allowed
    if state == "protected":
        path = protected
    elif state == "protected_link":
        path = dev / "alias"
        path.symlink_to(protected, target_is_directory=True)
    else:
        path.mkdir()
        (path / ("started.json" if state == "started" else "other")).touch()
    with pytest.raises(ValueError if state.startswith("protected") else FileExistsError):
        synth.prepare_output(path)


def test_module_does_not_reference_forbidden_functions(synth):
    source = Path(synth.__file__).read_text()
    for name in ("load_axes", "sample_arms", "_score_main"):
        assert name not in source
