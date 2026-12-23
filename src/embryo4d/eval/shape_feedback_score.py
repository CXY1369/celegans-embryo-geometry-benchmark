"""Frozen F/N scoring, comparison, and secondary measurements."""

import numpy as np
import pandas as pd

from embryo4d.eval import three_arm_score as base
from embryo4d.geometry import shape_feedback_geom as geom
from embryo4d.geometry.power_formal import restricted_dice
from embryo4d.models.three_arm import M_TRAJ

BOTTOM_LINE = (
    "所用划分算子在已知当帧真形心和真体积时，逐胞 Dice 约 0.83（三档 0.8330 / 0.8320 / 0.8310），"
    "未达预定的 0.85；在既有静态比较中，位点换成核时为 0.77–0.81。前景筛查也未通过。"
    "上述静态数字不代表滚动精度；本次仅在两个预定截面评估模拟核解码的形状，缺失按第 6.4 节报告。"
)
SUPPORTED = (
    "本次内部比较中，在上述未达预定精度的允许留空划分上，让核位置受其所分区域形心的反馈，"
    "相对不反馈，改善了两个预定截面平均的局部核相对位置预测。可归因的是开放这条反馈通路的总效果。"
)
MAIN_FIELDS = ("es_um", "a", "e", "b_eval_um")
KEY = ["fold", "landmark"]
_NF_ERRORS = {
    "invalid score or mismatched B_eval for main quantity",
    "nonfinite main difference",
    "upper bound requires 17 finite fold differences",
    "nonfinite bootstrap means",
    "nonfinite bootstrap quantile",
}


def edge_score(pred, names, obs, edges, b_eval, *, m=M_TRAJ):
    if (pred.shape != (m, len(names), 3) or not np.isfinite(pred).all()
            or len(set(names)) != len(names)):
        raise ValueError("invalid prediction shape, values, or names")
    observed = np.asarray(list(obs.values()), dtype=np.float64)
    if (set(obs) != set(names) or observed.shape != (len(names), 3)
            or not np.isfinite(observed).all()):
        raise ValueError("observation names or coordinates are invalid")
    if not np.isfinite(b_eval) or b_eval <= 0 or not edges or len(set(edges)) != len(edges):
        raise ValueError("invalid evaluation scale or edge list")
    try:
        with np.errstate(over="ignore", invalid="ignore"):
            return base.fold_time_terms(pred, names, obs, edges, b_eval)
    except ValueError as exc:
        if str(exc) != "nonfinite edge score inputs or results":
            raise
        return dict(es_um=np.nan, a=np.nan, e=np.nan, n_edges=len(edges))


def decide_feedback(inputs_ok, n_repro_ok, r_f, r_n, d_mean, u):
    if (not inputs_ok or any(value is None or not np.isfinite(value)
                            for value in (r_f, r_n, d_mean, u))
            or not n_repro_ok or r_n < base.THRESHOLD):
        return "undecidable", "不可判"
    if r_f < base.THRESHOLD:
        return "rejected", "F 被否决"
    if u < 0:
        return "supported", SUPPORTED
    return "no_gain", "未显示增益，方向偏向 N。" if d_mean > 0 else "未显示增益"


def n_reproduction(new_by_fold, old_n_rows, *, folds=None):
    if "arm" in new_by_fold:
        new_by_fold = new_by_fold.loc[new_by_fold.arm.eq("N")]
    actual = set(new_by_fold[KEY].itertuples(index=False, name=None))
    archived = set(old_n_rows[KEY].itertuples(index=False, name=None))
    if folds is None:
        folds = set(old_n_rows.fold) | set(new_by_fold.fold)
    expected = {(fold, time) for fold in folds for time in base.LANDMARKS}
    new_groups = dict(iter(new_by_fold.groupby(KEY, sort=False)))
    old_groups = dict(iter(old_n_rows.groupby(KEY, sort=False)))
    output = []
    for key in sorted(actual | archived | expected):
        new = new_groups.get(key, ())
        old = old_groups.get(key, ())
        row = dict(zip(KEY, key, strict=True), passed=False, n_new=len(new), n_old=len(old))
        if key in expected and len(new) == len(old) == 1:
            left, right = new.iloc[0], old.iloc[0]
            for column in (*MAIN_FIELDS, "n_edges"):
                row[f"new_{column}"] = left[column]
                row[f"old_{column}"] = right[column]
                row[f"diff_{column}"] = left[column] - right[column]
                row[f"match_{column}"] = (np.isclose(left[column], right[column], atol=1e-10, rtol=1e-10)
                                            if column != "n_edges" else left[column] == right[column])
            row["passed"] = bool(all(row[f"match_{column}"] for column in (*MAIN_FIELDS, "n_edges")))
        output.append(row)
    return pd.DataFrame.from_records(output, columns=[
        *KEY, "passed", "n_new", "n_old",
        *(f"{prefix}_{column}" for column in (*MAIN_FIELDS, "n_edges")
          for prefix in ("new", "old", "diff", "match")),
    ])


def main_result(by_fold, completeness, repro, folds):
    expected = {(fold, time) for fold in folds for time in base.LANDMARKS}
    n_ok = len(repro) == len(expected) and bool(repro.passed.all())
    inputs_ok = (len(completeness) == 2 * len(folds)
                 and not completeness.duplicated(["arm", "fold"]).any()
                 and set(completeness[["arm", "fold"]].itertuples(index=False, name=None))
                 == {(arm, fold) for arm in ("F", "N") for fold in folds}
                 and bool(completeness.complete.all()))
    d_mean = u = r_f = r_n = np.nan
    by_time = pd.DataFrame(columns=[*KEY, "d", "d_um"])
    if inputs_ok:
        f, n = (by_fold.loc[by_fold.arm.eq(arm)].set_index(KEY).sort_index() for arm in ("F", "N"))
        if (len(f) != len(expected) or len(n) != len(expected) or set(f.index) != expected
                or not f.index.equals(n.index) or not f.b_eval_um.equals(n.b_eval_um)
                or not np.isfinite(f.b_eval_um).all() or np.any(f.b_eval_um <= 0)):
            raise ValueError("invalid main score keys or evaluation scales")
        if np.isfinite(by_fold[["es_um", "a", "e"]]).all().all():
            try:
                d, by_time, d_mean = base.main_quantity(by_fold, "F", "N")
                u = base.upper_bound(d.to_numpy())
            except ValueError as exc:
                if str(exc) not in _NF_ERRORS:
                    raise
            r_f = base.ratio_table(by_fold, "F")["total"]
            r_n = base.ratio_table(by_fold, "N")["total"]
    decision, message = decide_feedback(inputs_ok, n_ok, r_f, r_n, d_mean, u)
    return dict(decision=decision, message=message, inputs_ok=inputs_ok, n_repro_ok=n_ok,
                d_mean=d_mean, u=u, r_f=r_f, r_n=r_n), by_time


def references(raw, names, nuclei, centroids, daughters, nhat, points, f2, obs, mapping, codes, g0):
    status, plan = geom.build_plan(raw, names, nuclei, centroids, daughters)
    rows, by_arm = [], {}
    for arm, which, targets in (("T0", "centroid", "plan"), ("T", "centroid", "nhat"),
                                ("T_nuc", "nuclear", "nhat")):
        selection = geom.classify_plan(status, plan, which_sites=which, targets_from=targets, nhat_fr=nhat)
        solver = (geom.decode(points, selection.sites, selection.targets) if selection.status == "ok"
                  else geom.Solved(selection.status))
        distance = empty = np.nan
        result_status = solver.status
        if solver.assigned is not None:
            centers, sizes = geom.region_centroids(points, solver.assigned, len(plan.cell_names))
            by_arm[arm] = {name: center for name, center, size in zip(plan.cell_names, centers, sizes, strict=True)
                           if size > 0}
            empty = int((sizes == 0).sum())
            if obs is None:
                result_status = "unknown_label"
            else:
                grid = geom.pred_label_grid(f2.shape, f2, solver.assigned, plan.cell_names, mapping, codes)
                distance = geom.occupancy_distance(grid, obs) / np.sqrt(2 * g0)
        rows.append(dict(reference=arm, status=result_status, iterations=solver.iterations,
                         err_last=solver.err_last, n_empty=empty, distance=distance,
                         solver_status=solver.status, seconds=solver.seconds))
    distances = {row["reference"]: row["distance"] for row in rows}
    rows[1]["difference"] = distances["T"] - distances["T0"]
    rows[2]["difference"] = distances["T_nuc"] - distances["T"]
    return rows, by_arm


def occupancy_summary(table):
    values = table.pivot(index=KEY, columns="arm", values="es").reindex(columns=["F", "N"])
    paired = values["F"] - values["N"]
    per_fold = paired.unstack("landmark").reindex(columns=base.LANDMARKS).mean(axis=1, skipna=False)
    output = table.merge(paired.rename("F_minus_N").reset_index(), on=KEY, validate="many_to_one")
    by_arm = {arm: values[arm].unstack("landmark").reindex(columns=base.LANDMARKS).mean(axis=1, skipna=False)
              for arm in ("F", "N")}
    for arm, means in by_arm.items():
        rows = output.arm.eq(arm)
        output.loc[rows, "fold_mean_es"] = output.loc[rows, "fold"].map(means)
        output.loc[rows, "overall_es"] = means.loc[per_fold.notna()].mean()
    output["fold_mean_F_minus_N"] = output.fold.map(per_fold)
    n = int(per_fold.notna().sum())
    output["overall_F_minus_N"] = per_fold.mean()
    output["n_paired_folds"] = n
    missing = table.loc[table.es.isna(), [*KEY, "arm", "reason", "n_expected", "n_decoded"]].copy()
    missing["n_paired_folds"] = n
    missing["n_total_folds"] = len(per_fold)
    return output, missing


def dice_scores(obs, pred, labels):
    truth, estimate = obs > 0, pred > 0
    denominator = np.count_nonzero(truth) + np.count_nonzero(estimate)
    fg = 2 * np.count_nonzero(truth & estimate) / denominator if denominator else np.nan
    labels = sorted(set(labels) & set(np.unique(obs)) & set(np.unique(pred)))
    if not labels:
        return np.nan, fg
    # Count on the entire sampled domain, including misses beyond F2.
    dice = restricted_dice(obs, pred, labels, truth | estimate)
    return float(dice.dice.median()), fg


def _unit_projection(delta, direction):
    if not np.isfinite(delta).all() or not np.isfinite(direction).all():
        return np.nan, np.nan
    nd, nu = np.linalg.norm(delta), np.linalg.norm(direction)
    if nu == 0:
        return np.nan, np.nan
    projection = float(np.dot(delta, direction) / nu)
    angle = float(np.degrees(np.arccos(np.clip(projection / nd, -1, 1)))) if nd else np.nan
    return projection, angle


def _center(positions):
    if not positions:
        return {}
    mean = np.mean(list(positions.values()), axis=0)
    return {name: value - mean for name, value in positions.items()}


def projection_rows(f, n, names, nuclei, reference_centers, adj_bg):
    f = f - f.mean(axis=1, keepdims=True)
    n = n - n.mean(axis=1, keepdims=True)
    with np.errstate(over="ignore", invalid="ignore"):
        centered = _center(nuclei)
        t, tn = (_center(reference_centers.get(arm, {})) for arm in ("T", "T_nuc"))
        baseline = n.mean(axis=0)
        delta = f.mean(axis=0) - baseline
        missing = np.full(3, np.nan)
        rows = []
        for i, name in enumerate(names):
            truth = centered[name]
            u_true = truth - baseline[i]
            u_tn = tn.get(name, missing) - baseline[i]
            u_t = t.get(name, missing) - baseline[i]
            p_true, a_true = _unit_projection(delta[i], u_true)
            p_tn, a_tn = _unit_projection(delta[i], u_tn)
            p_t, a_t = _unit_projection(delta[i], u_t)
            _, angle = _unit_projection(u_true, u_tn)
            if not np.linalg.norm(u_true):
                angle = np.nan
            error_f = np.linalg.norm(f[:, i] - truth, axis=1).mean()
            error_n = np.linalg.norm(n[:, i] - truth, axis=1).mean()
            rows.append(dict(kind="projection", cell=name, adj_bg=adj_bg.get(name),
                             proj_true=p_true, angle_true=a_true, proj_tn=p_tn, angle_tn=a_tn,
                             proj_t=p_t, angle_t=a_t, angle_true_tn=angle, error_f_minus_n=error_f-error_n))
    for value in (True, False):
        errors = [row["error_f_minus_n"] for row in rows if row["adj_bg"] is value]
        rows.append(dict(kind="background_group", adj_bg=value, n=len(errors),
                         error_f_minus_n=float(np.mean(errors)) if errors else np.nan))
    return rows


def training_association(table):
    a = table[["a_ap", "a_lr", "a_dv"]].to_numpy(dtype=np.float64)
    y = table[["y_ap", "y_lr", "y_dv"]].to_numpy(dtype=np.float64)
    denom = np.linalg.norm(a, axis=1) * np.linalg.norm(y, axis=1)
    cosine = np.full(len(table), np.nan)
    np.divide(np.sum(a*y, axis=1), denom, out=cosine, where=denom != 0)
    rows = []
    for value in (True, False):
        group = table.adj_bg.eq(value).to_numpy()
        valid = group & np.isfinite(cosine)
        vals, weights = cosine[valid], table.w.to_numpy(dtype=np.float64)[valid]
        order = np.argsort(vals, kind="stable")
        median = vals[order[np.searchsorted(np.cumsum(weights[order]), weights.sum() / 2)]] if len(vals) else np.nan
        rows.append(dict(kind="training_association", adj_bg=value, n=int(group.sum()),
                         n_valid=len(vals), weighted_median_cosine=median))
    return rows
