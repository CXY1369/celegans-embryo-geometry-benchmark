"""Pure scoring and decision rules for the frozen three-arm evaluation."""

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist

from embryo4d.audit.dispersion_ref import THRESHOLD, ratio, total_ratio
from embryo4d.audit.eval_facts import fold_scale, normalized_radius, oob_stats
from embryo4d.eval.metrics import fair_energy_score

LANDMARKS = ("early", "late")
N_FOLDS = 17
_KEYS = ["fold", "landmark"]


def edge_terms(samples: np.ndarray, obs: np.ndarray) -> tuple[float, float, float]:
    return (fair_energy_score(samples, obs), float(pdist(samples).mean()),
            float(np.linalg.norm(samples - obs, axis=1).mean()))


def fold_time_terms(pred, names, obs, edges, b_eval) -> dict:
    index = {name: i for i, name in enumerate(names)}
    if (len(index) != len(names) or pred.ndim != 3 or pred.shape[1:] != (len(names), 3)
            or not np.isfinite(pred).all()):
        raise ValueError("prediction must contain finite (M, n, 3) positions for unique names")
    if not np.isfinite(b_eval) or b_eval <= 0:
        raise ValueError("B_eval must be finite and positive")
    if not len(edges) or len(set(edges)) != len(edges):
        raise ValueError("scoring edges must be nonempty and unique")
    terms = [edge_terms(pred[:, index[u]] - pred[:, index[v]], obs[u] - obs[v]) for u, v in edges]
    es_um, pair_mean, obs_mean = np.mean(terms, axis=0)
    if not np.isfinite([es_um, pair_mean, obs_mean]).all():
        raise ValueError("nonfinite edge score inputs or results")
    return dict(es_um=float(es_um), a=float(pair_mean / b_eval), e=float(obs_mean / b_eval), n_edges=len(edges))


def _complete_keys(table: pd.DataFrame) -> bool:
    if len(table) != N_FOLDS * len(LANDMARKS) or table[_KEYS].isna().any().any():
        return False
    folds = sorted(table.fold.unique())
    return (len(folds) == N_FOLDS
            and set(table[_KEYS].itertuples(index=False, name=None)) == {(f, t) for f in folds for t in LANDMARKS})


def main_quantity(table: pd.DataFrame, arm_a: str = "P",
                  arm_b: str = "S") -> tuple[pd.Series, pd.DataFrame, float]:
    cols = ["es_um", "b_eval_um"]
    a, b = (table[table.arm.eq(arm)].set_index(_KEYS).sort_index() for arm in (arm_a, arm_b))
    if not (_complete_keys(a.reset_index()) and _complete_keys(b.reset_index()) and a.index.equals(b.index)):
        raise ValueError("main quantity requires matching complete 34-key tables")
    if (not np.isfinite(a[cols]).all().all() or not np.isfinite(b[cols]).all().all()
            or not a.b_eval_um.equals(b.b_eval_um) or np.any(a.b_eval_um <= 0)):
        raise ValueError("invalid score or mismatched B_eval for main quantity")
    with np.errstate(over="ignore", invalid="ignore"):
        delta_um = a.es_um - b.es_um
        point = (delta_um / a.b_eval_um).rename("d")
        d = point.unstack("landmark")[list(LANDMARKS)].mean(axis=1, skipna=False)
        D = float(d.mean(skipna=False))
    if not (np.isfinite(point).all() and np.isfinite(d).all() and np.isfinite(D)):
        raise ValueError("nonfinite main difference")
    by_time = pd.DataFrame(dict(d=point, d_um=delta_um)).reset_index()
    return d.rename("d"), by_time, D


def upper_bound(d: np.ndarray) -> float:
    d = np.asarray(d)
    if d.shape != (N_FOLDS,) or not np.isfinite(d).all():
        raise ValueError("upper bound requires 17 finite fold differences")
    idx = np.random.Generator(np.random.PCG64(20261214)).integers(0, 17, size=(10000, 17))
    means = d[idx].mean(axis=1)
    if not np.isfinite(means).all():
        raise ValueError("nonfinite bootstrap means")
    U = float(np.quantile(means, 0.95, method="linear"))
    if not np.isfinite(U):
        raise ValueError("nonfinite bootstrap quantile")
    return U


def ratio_table(by_fold: pd.DataFrame, arm: str) -> dict:
    table = by_fold[by_fold.arm.eq(arm)].sort_values(_KEYS)
    complete = _complete_keys(table)
    by_landmark = {t: ratio(group.a, group.e) for t, group in table.groupby("landmark", sort=True)}
    by_embryo, n_valid = {}, {}
    for embryo, group in table.groupby("fold", sort=True):
        by_embryo[embryo] = ratio(group.a, group.e)
        n_valid[embryo] = int((np.isfinite(group.a) & np.isfinite(group.e) & group.e.ne(0)).sum())

    valid = {e: value for e, value in by_embryo.items() if np.isfinite(value)}
    minimum = min(valid.values(), default=float("nan"))
    ties = tuple(e for e, value in valid.items() if value == minimum)
    return dict(total=total_ratio(table) if complete else float("nan"), by_landmark=by_landmark,
                by_embryo=by_embryo, n_valid=n_valid, n_valid_embryos=len(valid), min_embryo_R=minimum,
                min_embryos=ties, b_metric=float((table.a / 2).mean(skipna=False)) if complete else float("nan"))


def decide(inputs_ok: bool, r_s: float, r_p: float, u: float | None) -> tuple[str, str]:
    if not inputs_ok:
        return "undecidable", "共同输入或主比较臂完整性核验失败"
    if not (np.isfinite(r_s) and np.isfinite(r_p)):
        return "undecidable", "主比较臂的离散度比值无法计算"
    if r_s < THRESHOLD:
        return "undecidable", "主对照未达到预定的离散度要求"
    if u is None or not np.isfinite(u):
        return "undecidable", "主量或区间核验失败"
    if r_p < THRESHOLD:
        return "rejected", "P 未达到预定的离散度要求"
    if u < 0:
        return "supported", "本次内部比较中，允许推开和短程拉力的 P，相对现有的一步投影 S，改善了两个预定截面平均的局部核相对位置预测。"
    return "no_gain", "未显示增益"


def centroid_gap(pred, obs_points) -> float:
    return float(np.linalg.norm(pred.mean(axis=1) - np.mean(obs_points, axis=0), axis=1).mean())


def oob_frame(pred, half_widths) -> dict:
    stats = oob_stats(normalized_radius(pred.reshape(-1, 3), half_widths))
    return {key: stats[key] for key in ("frac_out", "mean_excess")}


def centered_cell_score(pred, names, obs, train_positions, heldout_names, bcell_frozen) -> float:
    _, name_tab = fold_scale(train_positions, heldout_names, m_min=5)
    selected = name_tab[name_tab.in_heldout]
    bcell = float(selected.B_c_um.mean())
    if bcell <= 0 or not np.isfinite(bcell) or not np.isclose(bcell, bcell_frozen, rtol=1e-9, atol=0.0):
        raise ValueError("recomputed Bcell_eval does not match frozen scale")
    index = {name: i for i, name in enumerate(names)}
    centered_pred = pred - pred.mean(axis=1, keepdims=True)
    obs_center = np.mean(list(obs.values()), axis=0)
    terms = [fair_energy_score(centered_pred[:, index[name]], obs[name] - obs_center) for name in selected.cell]
    return float(np.mean(terms) / bcell)


def leave_one_out(d) -> tuple[float, float]:
    d = np.asarray(d)
    means = [np.delete(d, i).mean() for i in range(len(d))]
    return float(min(means)), float(max(means))


def sign_counts(d) -> tuple[int, int, int]:
    d = np.asarray(d)
    return int((d < 0).sum()), int((d > 0).sum()), int((d == 0).sum())
