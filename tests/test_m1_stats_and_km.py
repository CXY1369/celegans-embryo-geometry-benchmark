"""Known-answer unit tests for M1 exact statistics (Wilcoxon sign-flip, sign test, Holm, bootstrap) and KM median."""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest
from scipy.stats import rankdata

from embryo4d.audit.km import kaplan_meier_median
from embryo4d.eval.stats import (
    embryo_bootstrap_ci,
    exact_sign_test,
    exact_wilcoxon_signed_rank,
    holm_bonferroni,
)


def _bruteforce_sign_flip_wilcoxon(diffs: list[float], alternative: str) -> float:
    """Explicit 2^n enumeration reference for exact sign-flip Wilcoxon with average ranks."""
    nz = [d for d in diffs if d != 0.0]
    n = len(nz)
    if n == 0:
        return 1.0
    ranks = rankdata([abs(d) for d in nz], method="average")
    w_obs = sum(r for d, r in zip(nz, ranks) if d > 0.0)
    less_cnt = 0
    greater_cnt = 0
    for signs in itertools.product((-1, 1), repeat=n):
        w = sum(r for s, r in zip(signs, ranks) if s > 0)
        if w <= w_obs + 1e-12:
            less_cnt += 1
        if w >= w_obs - 1e-12:
            greater_cnt += 1
    denom = float(2 ** n)
    p_l = less_cnt / denom
    p_g = greater_cnt / denom
    if alternative == "less":
        return p_l
    if alternative == "greater":
        return p_g
    return min(1.0, 2.0 * min(p_l, p_g))


def test_exact_wilcoxon_matches_bruteforce_with_ties_and_zeros() -> None:
    """T4 unit test #4: exact sign-flip Wilcoxon matches explicit 2^n enumeration with ties and zeros."""
    cases = [
        [-3.0, -2.0, -1.0, -4.0, -5.0],
        [-2.0, -2.0, 1.0, 0.0, -1.0, -2.0, 0.0],  # ties + zeros
        [1.5, -1.5, 1.5, 3.0, -0.5, 3.0, 0.0],    # opposite-sign ties + zeros
        [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8],
        [0.0, 0.0, 0.0],
    ]
    for diffs in cases:
        for alt in ("less", "greater", "two-sided"):
            res = exact_wilcoxon_signed_rank(diffs, alternative=alt)
            ref = _bruteforce_sign_flip_wilcoxon(diffs, alternative=alt)
            assert res.p_value == pytest.approx(ref, abs=1e-14)
            assert res.n_zeros == sum(d == 0.0 for d in diffs)
            assert res.n_nonzero + res.n_zeros == len(diffs)


def test_exact_wilcoxon_n17_all_negative_hand_check() -> None:
    """When all n=17 diffs are strictly negative, one-sided exact p = 1 / 2^17."""
    diffs = [-float(i + 1) for i in range(17)]
    res = exact_wilcoxon_signed_rank(diffs, alternative="less")
    assert res.w_plus == 0.0
    assert res.w_minus == 153.0
    assert res.p_value == pytest.approx(1.0 / (2 ** 17), abs=1e-15)
    assert res.n_zeros == 0
    assert res.n_neg == 17


def test_exact_sign_test_hand_check() -> None:
    """Hand-checked exact binomial sign test with dropped zeros."""
    # 5 positive, 1 negative, 2 zeros -> n=6, P(X >= 5) = (C(6,5)+C(6,6))/64 = 7/64
    res = exact_sign_test([1.0, 2.0, 3.0, 4.0, 5.0, -1.0, 0.0, 0.0], alternative="greater")
    assert res.n_total == 8
    assert res.n_zeros == 2
    assert res.n_nonzero == 6
    assert res.n_pos == 5
    assert res.p_value == pytest.approx(7.0 / 64.0, abs=1e-15)


def test_holm_bonferroni_hand_check() -> None:
    """T4 unit test #4: hand-checked Holm-Bonferroni step-down with monotonicity enforcement."""
    # Raw p: P1=0.010, P2=0.015, P3=0.020, P4=0.040
    # Sorted multipliers: 4*0.010=0.040, 3*0.015=0.045, 2*0.020=0.040 -> max -> 0.045, 1*0.040 -> max -> 0.045
    res = holm_bonferroni({"P1": 0.010, "P2": 0.015, "P3": 0.020, "P4": 0.040}, alpha=0.05)
    assert res["adjusted_p"]["P1"] == pytest.approx(0.040)
    assert res["adjusted_p"]["P2"] == pytest.approx(0.045)
    assert res["adjusted_p"]["P3"] == pytest.approx(0.045)  # enforced monotonic >= 0.045
    assert res["adjusted_p"]["P4"] == pytest.approx(0.045)
    assert all(res["rejected"].values())

    # Case where first fails 0.0125 -> none rejected
    res2 = holm_bonferroni({"P1": 0.013, "P2": 0.020, "P3": 0.024, "P4": 0.049}, alpha=0.05)
    assert res2["adjusted_p"]["P1"] == pytest.approx(0.052)
    assert not any(res2["rejected"].values())


def test_kaplan_meier_median_hand_checks() -> None:
    """T4 unit test #4: hand-checked Kaplan-Meier median with and without right censoring."""
    # 1. Uncensored odd & even -> exact match to np.median
    km_odd = kaplan_meier_median([10.0, 20.0, 30.0, 40.0, 50.0], [1, 1, 1, 1, 1])
    assert km_odd.median == pytest.approx(30.0)
    km_even = kaplan_meier_median([10.0, 20.0, 30.0, 40.0], [1, 1, 1, 1])
    assert km_even.median == pytest.approx(25.0)

    # 2. Right censoring before median shifts KM median upward relative to naive event median
    # Durations: events at 10, 20, 40; censored at 25, 35, 50 (n=6)
    # t=10: n=6, d=1 -> S=5/6=0.8333
    # t=20: n=5, d=1 -> S=(5/6)*(4/5)=2/3=0.6667
    # t=40: n=2 (40 and 50), d=1 -> S=(2/3)*(1/2)=1/3 < 0.5 -> median = 40.0 (naive median of [10,20,40] is 20.0!)
    km_cens = kaplan_meier_median([10.0, 20.0, 25.0, 35.0, 40.0, 50.0], [1, 1, 0, 0, 1, 0])
    assert km_cens.median == pytest.approx(40.0)
    assert km_cens.min_survival == pytest.approx(1.0 / 3.0)

    # 3. Heavy censoring: S never reaches <= 0.5 -> NaN
    km_unreached = kaplan_meier_median([10.0, 20.0, 30.0, 40.0], [1, 0, 0, 0])
    assert math.isnan(km_unreached.median)
    assert km_unreached.min_survival == pytest.approx(0.75)

    # 4. Regression test: floating-point near-duplicate durations (like div_t - birth_t in cells.csv)
    # Must NOT double-count tied events; uncensored KM median must match np.median identically!
    vals_jitter = [
        13.899999999999999,
        13.9,
        13.900000000000002,
        13.9,
        13.9,
        15.29,
        15.290000000000001,
        15.289999999999999,
        15.29,
        15.29,
        15.29,
        15.29,
        15.29,
        16.68,
        16.68,
        16.68,
        16.68,
    ]
    km_jit = kaplan_meier_median(vals_jitter, [1] * len(vals_jitter))
    assert km_jit.median == pytest.approx(float(np.median(vals_jitter)), abs=1e-12)
    assert km_jit.min_survival == pytest.approx(0.0, abs=1e-12)


def test_bootstrap_ci_deterministic() -> None:
    vals = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
    b1 = embryo_bootstrap_ci(vals, n_resamples=2000, seed=12345)
    b2 = embryo_bootstrap_ci(vals, n_resamples=2000, seed=12345)
    assert b1 == b2
    assert b1.mean_ci_low < b1.mean < b1.mean_ci_high
