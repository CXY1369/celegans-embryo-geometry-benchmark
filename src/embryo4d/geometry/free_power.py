"""Discrete static power assignments with a zero-cost empty class."""

import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.spatial import cKDTree

from embryo4d.geometry import power

SPACING = 0.5
POINT_VOLUME = 0.125
TOL = 0.02
MAX_ITER = 300
DAMPING = 0.5
TIE = 1e-9
DICE_MIN = 0.85
BANDS = (5.0, 30.0)
JUDGED = ("4–11", "12–23", "24–49")
N_JUDGED = (10, 17, 17)
CONDITIONS = ("c1", "c2", "c3", "c4", "c5", "c6")
STATUSES = ("converged", "not_converged", "infeasible", "invalid_input", "no_common_cells")


def _radii(targets, point_volume):
    return np.cbrt(3 * np.asarray(targets, dtype=float) * point_volume / (4 * np.pi))


def _lift_points(points):
    return np.column_stack((points, np.zeros(len(points))))


def _assign_free(points, lifted_points, sites, weights):
    if len(sites) == 1:
        costs = ((points - sites[0]) ** 2).sum(axis=1) - weights[0]
        return np.where(costs > 0, -1, 0)

    lifted_sites = np.column_stack((sites, np.sqrt(weights.max() - weights)))
    _, candidates = cKDTree(lifted_sites).query(lifted_points, k=2)
    delta = points[:, None, :] - sites[candidates]
    np.square(delta, out=delta)
    costs = delta.sum(axis=2) - weights[candidates]
    best = costs.argmin(axis=1)
    rows = np.arange(len(points))
    m = costs[rows, best]
    assigned = candidates[rows, best]
    assigned[m > 0] = -1

    tied = np.flatnonzero((m <= 0) & (costs[rows, 1 - best] <= m + TIE))
    for start in range(0, len(tied), 1024):
        batch = tied[start:start + 1024]
        full = ((points[batch, None, :] - sites) ** 2).sum(axis=2) - weights
        minimum = full.min(axis=1)
        eligible = full <= np.minimum(0, minimum + TIE)[:, None]
        assigned[batch] = np.where(minimum > 0, -1, eligible.argmax(axis=1))
    return assigned


def _validated_weights(weights, n_sites):
    values = np.asarray(weights, dtype=float)
    if values.shape != (n_sites,) or not np.isfinite(values).all():
        raise ValueError("Provide one finite weight per site")
    return values


def assign_free(points_um, sites_um, weights) -> np.ndarray:
    """Assign points to ascending site labels; return -1 for the empty class."""
    points, sites = power._validated_coordinates(points_um, sites_um)
    values = _validated_weights(weights, len(sites))
    return _assign_free(points, _lift_points(points), sites, values)


def free_power(
    points_um, sites_um, target_counts, point_volume, *, tol=TOL, max_iter=MAX_ITER, damping=DAMPING, w0=None,
) -> tuple[np.ndarray | None, np.ndarray | None, dict]:
    """Adjust uncentered weights and return the assignment from the last iteration."""
    points, sites = power._validated_coordinates(points_um, sites_um)
    targets = np.asarray(target_counts, dtype=float)
    if (targets.shape != (len(sites),) or not np.isfinite(targets).all()
            or (targets <= 0).any() or (targets != np.floor(targets)).any()):
        raise ValueError("Target counts must be positive integers, one per site")
    if max_iter < 1 or not np.isfinite([tol, damping, point_volume]).all() or point_volume <= 0:
        raise ValueError("Invalid solver parameters")
    initial = None if w0 is None else _validated_weights(w0, len(sites))
    if targets.sum() > len(points):
        return None, None, dict(
            status="infeasible", iterations=np.nan, err_last=np.nan, err_min=np.nan,
            worst_index=np.nan, n_zero=np.nan, n_empty_points=np.nan,
        )

    radii = _radii(targets, point_volume)
    gain = damping * point_volume / (2 * np.pi * radii)
    weights = radii ** 2 if initial is None else initial.copy()
    lifted = _lift_points(points)
    err_min = np.inf
    for iteration in range(1, max_iter + 1):
        assigned = _assign_free(points, lifted, sites, weights)
        counts = np.bincount(assigned[assigned >= 0], minlength=len(sites))
        residual = targets - counts
        errors = np.abs(residual) / targets
        worst = int(errors.argmax())
        err = float(errors[worst])
        err_min = min(err_min, err)
        if err < tol or iteration == max_iter:
            return weights, assigned, dict(
                status="converged" if err < tol else "not_converged",
                iterations=iteration, err_last=err, err_min=err_min, worst_index=worst,
                n_zero=int(np.count_nonzero(counts == 0)), n_empty_points=len(points) - int(counts.sum()),
            )
        weights += gain * residual


def _mother_groups(mothers):
    groups = {}
    for index, mother in enumerate(mothers):
        if mother is not None:
            groups.setdefault(mother, []).append(index)
    return groups


def recursive_targets(plan, pred_vox: dict[str, float]) -> np.ndarray:
    def rounded(name):
        v = pred_vox.get(name, np.nan)
        if not np.isfinite(v):
            raise ValueError(f"Missing finite recursive volume for {name}")
        return int(np.floor(v / 8 + 0.5))

    targets = np.empty(len(plan.cell_names), dtype=np.int64)
    for index, (name, mother) in enumerate(zip(plan.cell_names, plan.mother, strict=True)):
        if mother is None:
            targets[index] = max(1, rounded(name))
    for mother, group in _mother_groups(plan.mother).items():
        total = max(len(group), rounded(mother))
        if len(group) == 1:
            targets[group[0]] = total
        elif len(group) == 2:
            first, second = sorted(group, key=plan.cell_names.__getitem__)
            targets[first], targets[second] = (total + 1) // 2, total // 2
        else:
            raise ValueError(f"More than two retained sites for {mother}")
    return targets


def fragment_fraction(pred, label) -> float:
    mask = pred == label
    n_points = int(mask.sum())
    if not n_points:
        return np.nan
    components, _ = ndimage.label(mask)
    largest = np.bincount(components[mask]).max()
    return float(1 - largest / n_points)


def frame_scores(grid, pred, shell, plan, targets, lag_labels, n_empty_points):
    common = plan.labels[plan.is_common]
    # cell_metrics uses indices for site_outside only. Dice depends on the two grids.
    common_dice = power.cell_metrics(grid, pred, common, [None] * len(common)) if len(common) else None
    dice = np.full(len(plan.labels), np.nan)
    if common_dice is not None:
        dice[plan.is_common] = common_dice["dice"]

    size = int(max(grid.max(), pred.max(), plan.labels.max(initial=0))) + 1
    true_counts = np.bincount(grid.ravel(), minlength=size)
    pred_counts = np.bincount(pred.ravel(), minlength=size)
    boxes = ndimage.find_objects(pred)
    fragments = [
        fragment_fraction(pred[boxes[label - 1]], label) if pred_counts[label] else np.nan
        for label in plan.labels
    ]
    cells = pd.DataFrame({
        "label": plan.labels, "cell": plan.cell_names, "is_common": plan.is_common, "mother": plan.mother,
        "target": targets, "pred_points": pred_counts[plan.labels],
        "true_points": np.where(plan.is_common, true_counts[plan.labels], np.nan),
        "dice": dice, "frag": fragments,
    })
    g, p = grid > 0, pred > 0
    n_g, n_p = int(g.sum()), int(p.sum())
    finite_dice = dice[np.isfinite(dice)]
    finite_frag = cells.loc[np.isfinite(cells["frag"]), "frag"]
    summary = dict(
        dice_med=float(np.median(finite_dice)) if len(finite_dice) else np.nan,
        dice_p10=float(np.percentile(finite_dice, 10)) if len(finite_dice) else np.nan,
        over_frac=int((p & ~g).sum()) / n_p if n_p else np.nan,
        miss_frac=int((g & ~p).sum()) / n_g if n_g else np.nan,
        miss_outside=int((g & ~shell).sum()) / n_g if n_g else np.nan,
        miss_inside=int((g & shell & ~p).sum()) / n_g if n_g else np.nan,
        empty_frac=n_empty_points / int(shell.sum()),
        frag_med=float(finite_frag.median()) if len(finite_frag) else np.nan,
    )

    lag = []
    for mother, group in _mother_groups(plan.mother).items():
        if len(group) != 2:
            continue
        a, b = group
        la, lb = plan.labels[[a, b]]
        mother_label = lag_labels[mother]
        overlap = ((pred == la) | (pred == lb)) & (grid == mother_label)
        n_pred = int(pred_counts[la] + pred_counts[lb])
        n_true = int(true_counts[mother_label])
        lag.append(dict(
            mother=mother, mother_label=mother_label, mother_points=n_true, pred_points=n_pred,
            daughter_1=plan.cell_names[a], daughter_2=plan.cell_names[b],
            dice=2 * int(overlap.sum()) / (n_pred + n_true) if n_pred + n_true else np.nan,
        ))
    return summary, cells, lag


def warm_init(prev: dict | None, names, targets, mother_of, born_now) -> tuple[np.ndarray, dict]:
    weights = _radii(targets, POINT_VOLUME) ** 2
    counts = dict(cold_start=prev is None, n_inherited=0, n_scaled=0, n_reset=0)
    if prev is None:
        return weights, counts
    for index, (name, target) in enumerate(zip(names, targets, strict=True)):
        if name in prev:
            weights[index] = prev[name][0]
            counts["n_inherited"] += 1
        elif name in born_now and mother_of.get(name) in prev:
            w_mother, target_mother = prev[mother_of[name]]
            weights[index] = w_mother * (target / target_mother) ** (2 / 3)
            counts["n_scaled"] += 1
        else:
            counts["n_reset"] += 1
    return weights, counts


def verdict(frames: pd.DataFrame) -> dict:
    judged = frames.loc[frames["condition"].eq("c1") & frames["stage"].isin(JUDGED)]
    sizes = judged.groupby("stage").size().reindex(JUDGED, fill_value=0)
    if tuple(sizes) != N_JUDGED:
        raise ValueError(f"Expected judged frame counts {N_JUDGED}, got {tuple(sizes)}")
    converged = judged["status"].eq("converged")
    stage_dice = judged.loc[converged].groupby("stage")["dice_med"].median().reindex(JUDGED)
    dice_ok = bool(stage_dice.ge(DICE_MIN).all())
    converged_all = bool(converged.all())
    return dict(
        n_judged=sizes.to_dict(), converged_all=converged_all, stage_dice=stage_dice.to_dict(), dice_ok=dice_ok,
        go=converged_all and dice_ok,
        failure_counts={status: int(judged["status"].eq(status).sum()) for status in STATUSES[1:]},
    )


def time_band(seconds: np.ndarray, expected: int = 17) -> dict:
    values = np.asarray(seconds, dtype=float)
    values = values[np.isfinite(values)]
    count = len(values)
    med, p90 = np.percentile(values, [50, 90]) if count else (np.nan, np.nan)
    band = 1 + int(max(med, p90) > BANDS[0]) + int(max(med, p90) > BANDS[1]) if count >= expected else np.nan
    return dict(n_valid=count, n_missing=max(0, expected - count), t_med=float(med), t_p90=float(p90), band=band)


def paired_differences(frames: pd.DataFrame) -> pd.DataFrame:
    fields = ["embryo", "frame", "stage", "status", "diag_only", "dice_med"]
    baseline = frames.loc[frames["condition"].eq("c1"), fields]
    rows = []
    for condition in CONDITIONS[1:]:
        comparison = frames.loc[frames["condition"].eq(condition), fields]
        paired = baseline.merge(comparison, on=fields[:3], how="left", suffixes=("_c1", "_ck"), validate="one_to_one")
        ok = (
            paired["status_c1"].eq("converged") & paired["status_ck"].eq("converged")
            & paired["diag_only_c1"].eq(False) & paired["diag_only_ck"].eq(False)
            & np.isfinite(paired["dice_med_c1"]) & np.isfinite(paired["dice_med_ck"])
        )
        paired["diff"] = (paired["dice_med_ck"] - paired["dice_med_c1"]).where(ok)
        for stage, group in paired.groupby("stage", sort=False):
            differences = group["diff"].dropna()
            rows.append(dict(
                stage=stage, condition=condition, n_expected=len(group), n_valid=len(differences),
                n_failed=len(group) - len(differences), diff_med=differences.median(),
                n_pos=int(differences.gt(0).sum()), n_zero=int(differences.eq(0).sum()),
                n_neg=int(differences.lt(0).sum()),
            ))
    return pd.DataFrame(rows)
