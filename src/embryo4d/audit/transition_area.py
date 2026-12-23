"""Recorded contact area and recognition summaries for the fixed transition cut."""

import numpy as np
import pandas as pd

from embryo4d.audit.eval_facts import positive_stat


AREA_OUTCOMES = ("gain", "loss", "same_yes")
OUTCOMES = (*AREA_OUTCOMES, "same_no", "unstable")
TWO_BINS = ("low", "high")
FOUR_BINS = ("Q1", "Q2", "Q3", "Q4")


def frame_area(pairs: dict, a: str, others: list[str]) -> float:
    total = 0.0
    for other in dict.fromkeys(others):
        values = (pairs.get((a, other)), pairs.get((other, a)))
        total += max((float(value) for value in values if positive_stat(value)), default=0.0)
    return total


def row_area(recorded: str, pre: list[float], post: list[float]) -> float | None:
    if recorded == "gain":
        return min(post)
    if recorded == "loss":
        return min(pre)
    if recorded == "same_yes":
        return min(*pre, *post)
    return None


def check_row(recorded: str, pre: list[float], post: list[float]) -> str | None:
    area = row_area(recorded, pre, post)
    if area is None:
        return None
    if not area > 0:
        return f"{recorded} 的面积必须 > 0，实际为 {area}"
    if recorded == "gain" and any(value != 0 for value in pre):
        return f"gain 的前窗两帧面积必须为 0，实际为 {pre}"
    if recorded == "loss" and any(value != 0 for value in post):
        return f"loss 的后窗两帧面积必须为 0，实际为 {post}"
    return None


def bin_edges(area) -> dict:
    quantiles = np.quantile(area, [0.25, 0.5, 0.75], method="linear")
    return dict(zip(("q25", "q50", "q75"), quantiles.tolist(), strict=True))


def assign_bins(area, edges) -> tuple[list[str], list[str]]:
    values = np.asarray(area)
    two = np.where(values <= edges["q50"], *TWO_BINS)
    thresholds = [edges[key] for key in ("q25", "q50", "q75")]
    four = np.asarray(FOUR_BINS)[np.searchsorted(thresholds, values, side="left")]
    return two.tolist(), four.tolist()


def bin_table(device, area, embryo, edges, recorded: str, four: bool) -> pd.DataFrame:
    device, area, embryo = map(np.asarray, (device, area, embryo))
    two_labels, four_labels = assign_bins(area, edges)
    groups = {
        "all": {"all": np.ones(len(area), dtype=bool)},
        "two": {label: np.asarray(two_labels) == label for label in TWO_BINS},
    }
    if four:
        groups["four"] = {label: np.asarray(four_labels) == label for label in FOUR_BINS}

    total_misses = int((device != recorded).sum())
    rows = []
    for scheme, bins in groups.items():
        for label, mask in bins.items():
            n = int(mask.sum())
            areas = area[mask]
            counts = {outcome: int((device[mask] == outcome).sum()) for outcome in OUTCOMES}
            hits = counts[recorded]
            misses = n - hits
            rows.append(dict(
                recorded_outcome=recorded, scheme=scheme, bin=label, n=n,
                n_embryos=len(set(embryo[mask])),
                area_min=areas.min() if n else np.nan, area_max=areas.max() if n else np.nan,
                n_hit=hits, n_miss=misses,
                **{f"n_dev_{outcome}": count for outcome, count in counts.items()},
                hit_rate=hits / n if n else np.nan,
                share_of_rows=n / len(area) if n else np.nan,
                share_of_misses=misses / total_misses if n and total_misses else np.nan,
            ))
    return pd.DataFrame(rows)


def embryo_table(device, area, embryo, edges, recorded: str, embryos: list[str]) -> pd.DataFrame:
    two = assign_bins(area, edges)[0]
    rows = pd.DataFrame({"embryo": embryo, "bin": two, "hit": np.asarray(device) == recorded})
    grid = pd.MultiIndex.from_product([embryos, TWO_BINS], names=["embryo", "bin"])
    counts = rows.groupby(["embryo", "bin"])["hit"].agg(n="size", n_hit="sum")
    return counts.reindex(grid, fill_value=0).reset_index().assign(recorded_outcome=recorded)[
        ["recorded_outcome", "embryo", "bin", "n", "n_hit"]
    ]


def embryo_summary(by_embryo: pd.DataFrame) -> pd.DataFrame:
    grouped = by_embryo.pivot(index=["recorded_outcome", "embryo"], columns="bin", values=["n", "n_hit"])
    rows = []
    for recorded, group in grouped.groupby(level="recorded_outcome", sort=False):
        low, high = group["n"]["low"], group["n"]["high"]
        comparable = (low > 0) & (high > 0)
        difference = group["n_hit"]["high"] * low - group["n_hit"]["low"] * high
        high_better = int((comparable & (difference > 0)).sum())
        low_better = int((comparable & (difference < 0)).sum())
        rows.append(dict(
            recorded_outcome=recorded, n_high_better=high_better, n_low_better=low_better,
            n_tie_or_empty=len(group) - high_better - low_better,
        ))
    return pd.DataFrame(rows)


def reading(two_bin_rows: pd.DataFrame) -> str:
    transitions = two_bin_rows.loc[two_bin_rows["recorded_outcome"].isin(("gain", "loss"))]
    if transitions["n"].eq(0).any():
        return "not_comparable"
    rates = transitions.pivot(index="recorded_outcome", columns="bin", values="hit_rate")
    high_better = rates["high"] > rates["low"]
    if high_better.all():
        return "small_concentrated" if rates["high"].ge(0.5).all() else "small_higher_large_below"
    if not high_better.any():
        return "large_not_higher"
    return "mixed"
