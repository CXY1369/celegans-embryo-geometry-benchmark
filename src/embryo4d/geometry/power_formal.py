"""Geometry measurements for the fixed formal CShaper comparison."""

from dataclasses import dataclass
from math import pi

import numpy as np
import pandas as pd
from skimage.measure import marching_cubes, mesh_surface_area

from embryo4d.audit.seg_facts import ratio, zero_neighbors
from embryo4d.geometry import power


@dataclass(frozen=True)
class SitePlan:
    labels: np.ndarray
    cell_names: tuple[str, ...]
    is_common: np.ndarray
    mother: tuple[str | None, ...]
    targets: np.ndarray
    dropped: tuple[str, ...]
    absent: tuple[dict, ...]
    nuclear_sites: tuple
    centroid_sites: tuple


def site_plan(
    sampled_counts: dict[int, int],
    names: dict[int, str],
    nuclei: dict[str, np.ndarray],
    centroids: dict[str, np.ndarray],
    daughters: dict[str, tuple[str, str]],
    next_label: int,
) -> SitePlan:
    """Give each segmented cell or eligible lag daughter a stable site label."""
    seg = {names[label]: label for label in sampled_counts if label in names}
    common = seg.keys() & nuclei.keys()
    if len(seg) != sum(label in names for label in sampled_counts):
        raise ValueError("Duplicate segmentation names")
    sites = [(seg[name], name, None, sampled_counts[seg[name]]) for name in common]
    with_parent = {child for mother in seg for child in daughters.get(mother, ())}
    used_children = set()
    for mother in sorted(seg.keys() - nuclei.keys()):
        children = daughters.get(mother)
        if children is None or not set(children) <= nuclei.keys():
            continue
        a, b = sorted(children)
        if a == b or {a, b} & (common | used_children):
            raise ValueError(f"Conflicting daughter sites for {mother}: {a}, {b}")
        used_children.update(children)
        count = sampled_counts[seg[mother]]
        sites.extend([(next_label, a, mother, (count + 1) // 2),
                      (next_label + 1, b, mother, count // 2)])
        next_label += 2

    present, absent = [], []
    for label, name, mother, target in sorted(sites):
        if target:
            present.append((label, name, mother, target))
        else:
            absent.append(dict(label=label, cell=name, mother=mother, is_common=mother is None,
                               reason="absent_after_stride"))
    return SitePlan(
        labels=np.array([label for label, _, _, _ in present], dtype=np.int32),
        cell_names=tuple(name for _, name, _, _ in present),
        is_common=np.array([mother is None for _, _, mother, _ in present], dtype=bool),
        mother=tuple(mother for _, _, mother, _ in present),
        targets=np.array([target for _, _, _, target in present], dtype=np.int64),
        dropped=tuple(sorted(nuclei.keys() - seg.keys() - with_parent)),
        absent=tuple(absent),
        nuclear_sites=tuple(nuclei[name] for _, name, _, _ in present),
        centroid_sites=tuple(centroids.get(name) if mother is None else nuclei[name]
                             for _, name, mother, _ in present),
    )


def scaled_targets(counts, total) -> np.ndarray:
    original = list(counts)
    if not original or total < len(original) or any(c <= 0 for c in original):
        raise ValueError("Positive targets and at least one domain point per site are required")
    denom = sum(map(int, original))
    products = [int(c) * int(total) for c in original]
    rounded = [n // denom for n in products]
    order = sorted(range(len(rounded)), key=lambda i: (-(products[i] % denom), i))
    for i in order[:total - sum(rounded)]:
        rounded[i] += 1
    for i, value in enumerate(rounded):
        if value == 0:
            donor = max((j for j, count in enumerate(rounded) if count > 1),
                        key=lambda j: (rounded[j] * denom - products[j], -j))
            rounded[donor] -= 1
            rounded[i] = 1
    return np.array(rounded, dtype=np.int64)


def filled_domain(labels_full) -> np.ndarray:
    neighbors = zero_neighbors(labels_full)
    domain = labels_full > 0
    domain[neighbors.near_positive] = neighbors.between
    return domain


def grid_points_body(indices, rotation, origin_um, spacing) -> np.ndarray:
    return (np.asarray(indices) * spacing - origin_um) @ np.asarray(rotation).T


def site_grid_index(site_um, rotation, origin_um, grid_shape, spacing) -> tuple[int, ...] | None:
    position = (np.asarray(site_um) @ rotation + origin_um) / spacing
    if (position < -1e-10).any() or (position > np.asarray(grid_shape) - 1 + 1e-10).any():
        return None
    return tuple(np.ceil(position - .5 - 1e-10).astype(int))


def restricted_dice(true_grid, pred_grid, labels, eval_mask) -> pd.DataFrame:
    true, pred = true_grid[eval_mask], pred_grid[eval_mask]
    size = max(int(true_grid.max()), int(pred_grid.max()), max(labels, default=0)) + 1
    true_counts = np.bincount(true, minlength=size)[labels]
    pred_counts = np.bincount(pred, minlength=size)[labels]
    shared_counts = np.bincount(true[true == pred], minlength=size)[labels]
    denom = true_counts + pred_counts
    dice = np.divide(2 * shared_counts, denom, out=np.full(len(labels), np.nan), where=denom > 0)
    return pd.DataFrame(dict(label=labels, dice=dice))


def planar_contact_areas(pred_grid, sites_body: dict[int, np.ndarray], rotation, eval_labels, spacing) -> dict:
    """Count links between evaluable sites, then correct by the grid-axis direction."""
    masked = np.where(np.isin(pred_grid, list(eval_labels)), pred_grid, 0)
    links = power.contact_areas(masked, 1)
    positions = {label: np.asarray(pos) @ rotation for label, pos in sites_body.items()}
    contacts = {}
    for (a, b), count in links.items():
        direction = positions[b] - positions[a]
        denominator = np.abs(direction).sum() / np.linalg.norm(direction)
        contacts[a, b] = int(count), spacing ** 2 * count / denominator
    return contacts


def shape_scalars(mask, spacing) -> tuple[float, float, float]:
    count = np.count_nonzero(mask)
    if count == 0:
        return 0., 0., np.nan
    volume = count * spacing ** 3
    vertices, faces, _, _ = marching_cubes(np.pad(mask, 1), level=.5, spacing=(spacing,) * 3)
    area = float(mesh_surface_area(vertices, faces))
    psi = pi ** (1 / 3) * (6 * volume) ** (2 / 3) / area
    return volume, area, psi


def pair_set_scores(truth: set, pred: set) -> dict:
    t, p, shared = len(truth), len(pred), len(truth & pred)
    return dict(precision=ratio(shared, p), recall=ratio(shared, t), f1=ratio(2 * shared, t + p),
                jaccard=ratio(shared, t + p - shared), n_true=t, n_pred=p, n_shared=shared)
