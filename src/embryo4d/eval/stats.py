"""T4 [审查新增]: Exact sign-flip Wilcoxon signed-rank test, exact sign test, Holm correction, and embryo bootstrap CI."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.stats import rankdata


@dataclass(frozen=True)
class WilcoxonResult:
    """Exact sign-flip Wilcoxon signed-rank test output."""

    w_plus: float
    w_minus: float
    p_value: float
    alternative: str
    n_total: int
    n_nonzero: int
    n_zeros: int
    n_pos: int
    n_neg: int
    has_ties: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "w_plus": self.w_plus,
            "w_minus": self.w_minus,
            "p_value": self.p_value,
            "alternative": self.alternative,
            "n_total": self.n_total,
            "n_nonzero": self.n_nonzero,
            "n_zeros": self.n_zeros,
            "n_pos": self.n_pos,
            "n_neg": self.n_neg,
            "has_ties": self.has_ties,
        }


def exact_wilcoxon_signed_rank(
    diffs: np.ndarray | list[float],
    alternative: str = "less",
    zero_tol: float = 0.0,
) -> WilcoxonResult:
    """Exact sign-flip Wilcoxon signed-rank test handling arbitrary ties via exact integer DP.

    Per M1 spec v1.0 T4 `[审查新增：细则]`:
      - Zero differences (`|d| <= zero_tol`) are dropped and their count reported (`zero_method='wilcox'`).
      - Tied absolute differences receive average ranks (`rankdata(..., method='average')`).
      - Since average ranks are exact multiples of 0.5, `ranks_2 = int(round(2 * ranks))` are exact integers
        summing to `n * (n + 1)`.
      - The 1D subset-sum DP over `ranks_2` computes the EXACT count of all 2^n sign-flip configurations
        with `W+ <= W+_obs` (or `>= W+_obs`), identical bit-for-bit to explicit 2^n enumeration.
    """
    if alternative not in ("less", "greater", "two-sided"):
        raise ValueError(f"Invalid alternative: {alternative!r}")

    arr = np.asarray(diffs, dtype=np.float64).ravel()
    if not np.all(np.isfinite(arr)):
        raise ValueError("Non-finite values passed to exact_wilcoxon_signed_rank")

    n_total = int(arr.size)
    nz_mask = np.abs(arr) > float(zero_tol)
    nz = arr[nz_mask]
    n_nonzero = int(nz.size)
    n_zeros = n_total - n_nonzero

    if n_nonzero == 0:
        return WilcoxonResult(
            w_plus=0.0,
            w_minus=0.0,
            p_value=1.0,
            alternative=alternative,
            n_total=n_total,
            n_nonzero=0,
            n_zeros=n_zeros,
            n_pos=0,
            n_neg=0,
            has_ties=False,
        )

    abs_nz = np.abs(nz)
    ranks = rankdata(abs_nz, method="average")
    has_ties = bool(len(np.unique(abs_nz)) < n_nonzero)

    pos_mask = nz > 0.0
    n_pos = int(np.sum(pos_mask))
    n_neg = n_nonzero - n_pos

    # Multiply average ranks by 2 -> exact integers (sum = n*(n+1))
    ranks_2 = np.rint(2.0 * ranks).astype(np.int64)
    total_sum_2 = int(np.sum(ranks_2))
    w_plus_obs_2 = int(np.sum(ranks_2[pos_mask]))
    w_minus_obs_2 = total_sum_2 - w_plus_obs_2

    # Exact distribution of sum_{i in S} ranks_2[i] over all 2^n subsets S (equivalent to all 2^n sign flips)
    counts = np.zeros(total_sum_2 + 1, dtype=np.int64)
    counts[0] = 1
    running_max = 0
    for w in ranks_2:
        wi = int(w)
        counts[wi : running_max + wi + 1] += counts[: running_max + 1]
        running_max += wi

    denom = float(1 << n_nonzero)
    p_less = float(np.sum(counts[: w_plus_obs_2 + 1]) / denom)
    p_greater = float(np.sum(counts[w_plus_obs_2:]) / denom)

    if alternative == "less":
        p_val = p_less
    elif alternative == "greater":
        p_val = p_greater
    else:
        p_val = min(1.0, 2.0 * min(p_less, p_greater))

    return WilcoxonResult(
        w_plus=float(w_plus_obs_2 / 2.0),
        w_minus=float(w_minus_obs_2 / 2.0),
        p_value=float(p_val),
        alternative=alternative,
        n_total=n_total,
        n_nonzero=n_nonzero,
        n_zeros=n_zeros,
        n_pos=n_pos,
        n_neg=n_neg,
        has_ties=has_ties,
    )


@dataclass(frozen=True)
class SignTestResult:
    """Exact binomial sign test output."""

    n_total: int
    n_nonzero: int
    n_zeros: int
    n_pos: int
    n_neg: int
    p_value: float
    alternative: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_total": self.n_total,
            "n_nonzero": self.n_nonzero,
            "n_zeros": self.n_zeros,
            "n_pos": self.n_pos,
            "n_neg": self.n_neg,
            "p_value": self.p_value,
            "alternative": self.alternative,
        }


def exact_sign_test(
    diffs: np.ndarray | list[float],
    alternative: str = "greater",
    zero_tol: float = 0.0,
) -> SignTestResult:
    """Exact one- or two-sided sign test dropping exact zeros."""
    if alternative not in ("less", "greater", "two-sided"):
        raise ValueError(f"Invalid alternative: {alternative!r}")
    arr = np.asarray(diffs, dtype=np.float64).ravel()
    nz = arr[np.abs(arr) > float(zero_tol)]
    n_total = int(arr.size)
    n_nonzero = int(nz.size)
    n_zeros = n_total - n_nonzero
    n_pos = int(np.sum(nz > 0.0))
    n_neg = n_nonzero - n_pos

    if n_nonzero == 0:
        return SignTestResult(n_total, 0, n_zeros, 0, 0, 1.0, alternative)

    denom = float(1 << n_nonzero)
    if alternative == "greater":
        p_val = sum(math.comb(n_nonzero, k) for k in range(n_pos, n_nonzero + 1)) / denom
    elif alternative == "less":
        p_val = sum(math.comb(n_nonzero, k) for k in range(0, n_pos + 1)) / denom
    else:
        tail = min(n_pos, n_neg)
        p_one = sum(math.comb(n_nonzero, k) for k in range(0, tail + 1)) / denom
        p_val = min(1.0, 2.0 * p_one)

    return SignTestResult(
        n_total=n_total,
        n_nonzero=n_nonzero,
        n_zeros=n_zeros,
        n_pos=n_pos,
        n_neg=n_neg,
        p_value=float(p_val),
        alternative=alternative,
    )


def holm_bonferroni(
    p_values: dict[str, float] | list[float],
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Apply Holm-Bonferroni step-down multiple-testing correction at family-wise level `alpha`."""
    if isinstance(p_values, dict):
        names = list(p_values.keys())
        pvals = [float(p_values[k]) for k in names]
    else:
        names = [str(i) for i in range(len(p_values))]
        pvals = [float(p) for p in p_values]

    m = len(pvals)
    order = sorted(range(m), key=lambda i: (pvals[i], names[i]))
    adj = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        mult = m - rank
        val = min(1.0, mult * pvals[idx])
        running_max = max(running_max, val)
        adj[idx] = running_max

    rejected = [bool(a <= alpha) for a in adj]
    return {
        "alpha": float(alpha),
        "raw_p": {names[i]: pvals[i] for i in range(m)},
        "adjusted_p": {names[i]: adj[i] for i in range(m)},
        "rejected": {names[i]: rejected[i] for i in range(m)},
        "order": [names[i] for i in order],
    }


@dataclass(frozen=True)
class BootstrapCI:
    """Embryo-level bootstrap confidence interval summary."""

    n: int
    n_resamples: int
    seed: int
    mean: float
    median: float
    sd: float
    mean_ci_low: float
    mean_ci_high: float
    median_ci_low: float
    median_ci_high: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "n": self.n,
            "n_resamples": self.n_resamples,
            "seed": self.seed,
            "mean": self.mean,
            "median": self.median,
            "sd": self.sd,
            "mean_ci95": [self.mean_ci_low, self.mean_ci_high],
            "median_ci95": [self.median_ci_low, self.median_ci_high],
        }


def embryo_bootstrap_ci(
    values: np.ndarray | list[float],
    n_resamples: int = 10000,
    seed: int = 20261127,
    alpha: float = 0.05,
) -> BootstrapCI:
    """Embryo-level nonparametric percentile bootstrap 95% CI (default 10,000 resamples)."""
    arr = np.asarray(values, dtype=np.float64).ravel()
    arr = arr[np.isfinite(arr)]
    n = int(arr.size)
    if n == 0:
        nan = float("nan")
        return BootstrapCI(0, n_resamples, seed, nan, nan, nan, nan, nan, nan, nan)

    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n, size=(int(n_resamples), n))
    boot = arr[idx]
    boot_means = np.mean(boot, axis=1)
    boot_meds = np.median(boot, axis=1)

    lo_q = 100.0 * (alpha / 2.0)
    hi_q = 100.0 * (1.0 - alpha / 2.0)
    m_lo, m_hi = np.percentile(boot_means, [lo_q, hi_q])
    md_lo, md_hi = np.percentile(boot_meds, [lo_q, hi_q])

    return BootstrapCI(
        n=n,
        n_resamples=int(n_resamples),
        seed=int(seed),
        mean=float(np.mean(arr)),
        median=float(np.median(arr)),
        sd=float(np.std(arr, ddof=1)) if n > 1 else 0.0,
        mean_ci_low=float(m_lo),
        mean_ci_high=float(m_hi),
        median_ci_low=float(md_lo),
        median_ci_high=float(md_hi),
    )
