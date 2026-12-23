"""Power assignments and paired comparisons on a shared sampled label volume."""

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

from embryo4d.audit.envelope import envelope_out_of_bounds

STRIDE = 2
SPACING = .5
POINT_VOLUME = SPACING ** 3
FACE_AREA = SPACING ** 2
CONDITIONS = ('nuc_vor', 'nuc_pow', 'cen_vor', 'cen_pow')
CONTRASTS = {
    'X': {'nuc_pow': 1, 'nuc_vor': -1},
    'Y': {'cen_pow': 1, 'cen_vor': -1},
    'Z': {'cen_pow': 1, 'nuc_pow': -1},
    'W': {'cen_vor': 1, 'nuc_vor': -1},
    'D': {'cen_pow': 1, 'nuc_pow': -1, 'cen_vor': -1, 'nuc_vor': 1},
}
EXCLUSION_REASONS = ('absent_after_stride', 'missing_name', 'invalid_nucleus', 'invalid_centroid')


def _validated_coordinates(points_um, sites_um):
    points = np.asarray(points_um, dtype=float)
    sites = np.asarray(sites_um, dtype=float)
    for values in (points, sites):
        if values.ndim != 2 or values.shape[1] != 3 or not len(values) or not np.isfinite(values).all():
            raise ValueError('Points and sites must be nonempty finite N×3 arrays')
    if len(np.unique(sites, axis=0)) != len(sites):
        raise ValueError('Sites must be distinct')
    return points, sites


def _assign_lifted(points, lifted_points, sites, weights):
    if len(sites) == 1:
        return np.zeros(len(points), dtype=np.intp)
    lifted_sites = np.column_stack((sites, np.sqrt(weights.max() - weights)))
    tree = cKDTree(lifted_sites)
    distances, indices = tree.query(lifted_points, k=2)
    assigned = indices[:, 0].copy()
    # Include every contender in an exact or near tie, also when more than two sites tie.
    tied = np.flatnonzero(distances[:, 1] ** 2 - distances[:, 0] ** 2 <= 1e-9 + 1e-12)
    for start in range(0, len(tied), 1024):
        batch = tied[start:start+1024]
        x = points[batch]
        squared = ((x[:, None, :] - sites) ** 2).sum(axis=2) - weights
        assigned[batch] = np.argmax(squared <= squared.min(axis=1, keepdims=True) + 1e-9, axis=1)
    return assigned


def assign(points_um, sites_um, weights) -> np.ndarray:
    """Return zero-based site indices; supply sites in ascending label order."""
    points, sites = _validated_coordinates(points_um, sites_um)
    weights = np.asarray(weights, dtype=float)
    if weights.shape != (len(sites),) or not np.isfinite(weights).all():
        raise ValueError('Provide one finite weight per site')
    return _assign_lifted(points, np.column_stack((points, np.zeros(len(points)))), sites, weights)


def solve_weights(points_um, sites_um, target_counts, point_volume, *, tol=0.02, max_iter=300, damping=0.5):
    points, sites = _validated_coordinates(points_um, sites_um)
    target = np.asarray(target_counts, dtype=float)
    if (target.shape != (len(sites),) or not np.isfinite(target).all() or
            (target <= 0).any() or (target != np.floor(target)).any() or target.sum() != len(points)):
        raise ValueError('Target counts must be positive integers that partition the points')
    if max_iter < 1 or not np.isfinite([point_volume, damping, tol]).all() or point_volume <= 0:
        raise ValueError('Invalid solver parameters')
    radii = np.cbrt(3 * target * point_volume / (4 * np.pi))
    gain = damping * point_volume / (2 * np.pi * radii)
    lifted_points = np.column_stack((points, np.zeros(len(points))))
    weights = np.zeros(len(sites))
    for i in range(1, max_iter + 1):
        assigned = _assign_lifted(points, lifted_points, sites, weights)
        residual = target - np.bincount(assigned, minlength=len(sites))
        error = float(np.max(np.abs(residual) / target))
        if error < tol or i == max_iter:
            return weights, assigned, dict(converged=error < tol, iterations=i, max_rel_err=error)
        weights += gain * residual
        weights -= weights.mean()


def _unique_finite(source, name):
    return np.asarray(source.get(name, ()), dtype=float).shape == (1, 3) and np.isfinite(source[name]).all()


def common_labels(labels_full, name_dict, nuclei, centroids) -> tuple[list[int], dict]:
    """Take name→rows mappings of positions; each accepted position has exactly one row."""
    original_labels, counts = np.unique(labels_full[labels_full > 0], return_counts=True)
    sampled = set(np.unique(labels_full[::STRIDE, ::STRIDE, ::STRIDE]))
    foreground = int(counts.sum())
    excluded = {reason: dict(labels=[], n_labels=0, foreground_voxels=0, foreground_fraction=0.) for reason in EXCLUSION_REASONS}
    common = []
    for index, count in zip(original_labels.tolist(), counts.tolist(), strict=True):
        name = name_dict.get(index)
        if index not in sampled:
            reason = 'absent_after_stride'
        elif name is None:
            reason = 'missing_name'
        elif not _unique_finite(nuclei, name):
            reason = 'invalid_nucleus'
        elif not _unique_finite(centroids, name):
            reason = 'invalid_centroid'
        else:
            common.append(index)
            continue
        stats = excluded[reason]
        stats['labels'].append(index)
        stats['n_labels'] += 1
        stats['foreground_voxels'] += count
    for stats in excluded.values():
        stats['foreground_fraction'] = stats['foreground_voxels'] / foreground if foreground else np.nan
    return common, excluded


def _body(indices, rotation, origin_um):
    return (indices * SPACING - origin_um) @ np.asarray(rotation).T


def shared_domain(labels_full, labels, rotation, origin_um):
    downsampled = labels_full[::STRIDE, ::STRIDE, ::STRIDE]
    mask = np.isin(downsampled, labels)
    true_grid = np.where(mask, downsampled, 0)
    points = _body(np.argwhere(mask), rotation, origin_um)
    target = np.bincount(np.searchsorted(labels, downsampled[mask]), minlength=len(labels))
    return true_grid, points, target


def envelope_fractions(sampled_labels, rotation, origin_um, envelope):
    indices = np.indices(sampled_labels.shape).reshape(3, -1).T
    points = _body(indices, rotation, origin_um)
    inside = ~envelope_out_of_bounds(points, envelope)
    foreground = sampled_labels.ravel() > 0
    return dict(void_frac_ellipsoid=np.mean(~foreground[inside]) if inside.any() else np.nan,
                fg_outside_ellipsoid_frac=np.mean(~inside[foreground]) if foreground.any() else np.nan)


def site_index(site_um, rotation, origin_um, grid_shape) -> tuple[int, int, int] | None:
    position = (np.asarray(site_um) @ np.asarray(rotation) + origin_um) / SPACING
    # Round in grid coordinates. A small tolerance absorbs the inverse rotation's roundoff.
    if (position < -1e-10).any() or (position > np.asarray(grid_shape) - 1 + 1e-10).any():
        return None
    return tuple(np.ceil(position - .5 - 1e-10).astype(int))


def contact_areas(label_grid, face_area) -> dict[tuple[int, int], float]:
    pairs = []
    for axis in range(3):
        rows = np.moveaxis(label_grid, axis, 0)
        left, right = rows[:-1], rows[1:]
        valid = (left > 0) & (right > 0) & (left != right)
        a, b = left[valid], right[valid]
        pairs.append(np.column_stack((np.minimum(a, b), np.maximum(a, b))))
    ordered, count = np.unique(np.concatenate(pairs), axis=0, return_counts=True)
    return {tuple(pair): n * face_area for pair, n in zip(ordered.tolist(), count.tolist(), strict=True)}


def cell_metrics(true_grid, pred_grid, labels, site_indices) -> pd.DataFrame:
    size = max(labels, default=0) + 1
    true = np.bincount(true_grid.ravel(), minlength=size)
    pred = np.bincount(pred_grid.ravel(), minlength=size)
    intersect = np.bincount(true_grid[true_grid == pred_grid], minlength=size)
    rows = []
    for label, site in zip(labels, site_indices, strict=True):
        n, p = int(true[label]), int(pred[label])
        rows.append(dict(label=label, dice=2 * intersect[label] / (n+p) if n+p else np.nan,
                         vol_rel_err=abs(p-n) / n if n else np.nan,
                         site_outside=site is None or pred_grid[site] != label, empty=p == 0))
    return pd.DataFrame(rows)


def contact_metrics(true_contacts, pred_contacts, threshold, *, include_total=True) -> dict:
    t = {pair for pair, area in true_contacts.items() if area >= threshold}
    p = {pair for pair, area in pred_contacts.items() if area >= threshold}
    shared = sorted(t & p)
    t_area = np.array([true_contacts[pair] for pair in shared])
    p_area = np.array([pred_contacts[pair] for pair in shared])
    metrics = dict(
        precision=len(shared) / len(p) if p else np.nan,
        recall=len(shared) / len(t) if t else np.nan,
        f1=2 * len(shared) / (len(t) + len(p)) if t or p else np.nan,
        spearman=float(spearmanr(t_area, p_area).statistic)
        if len(shared) >= 3 and np.ptp(t_area) > 0 and np.ptp(p_area) > 0 else np.nan,
        area_rel_err_med=float(np.median(abs(p_area-t_area) / t_area)) if shared else np.nan,
        missed_area_med=float(np.median([true_contacts[k] for k in t-p])) if t-p else np.nan,
        extra_area_med=float(np.median([pred_contacts[k] for k in p-t])) if p-t else np.nan,
        n_true=len(t), n_pred=len(p), n_shared=len(shared),
    )
    if include_total:
        total = sum(true_contacts.values())
        delta = sum(abs(true_contacts.get(k, 0) - pred_contacts.get(k, 0))
                    for k in true_contacts.keys() | pred_contacts.keys())
        metrics['area_total_abs_rel_err'] = delta / total if total else np.nan
    return metrics


def paired_differences(cells: pd.DataFrame, frames: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (embryo, frame), scores in frames.groupby(['embryo', 'frame'], sort=False):
        scores = scores.set_index('condition')
        dice = cells.loc[cells.embryo.eq(embryo) & cells.frame.eq(frame)].pivot(
            index='label', columns='condition', values='dice').reindex(columns=CONDITIONS)
        row = dict(embryo=embryo, frame=frame)
        for key, signs in CONTRASTS.items():
            needed = list(signs)
            valid = all(c in scores.index and bool(scores.loc[c, 'converged']) for c in needed)
            d = dice[needed].mul(signs).sum(axis=1, skipna=False).dropna()
            row[f'dice_{key}'] = float(d.median()) if valid and len(d) else np.nan
            row[f'f1_{key}'] = sum(float(scores.loc[c, 'f1']) * w for c, w in signs.items()) if valid else np.nan
        rows.append(row)
    return pd.DataFrame(rows)
