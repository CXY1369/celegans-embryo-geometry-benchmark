"""Cold-start F2 partitioning and grid measurements for shape feedback."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from embryo4d.audit.boundary_audit import dilate
from embryo4d.geometry import power_formal
from embryo4d.geometry.free_power import POINT_VOLUME, SPACING, free_power
from embryo4d.models.shape_feedback import InputStop, solver_targets


def shell_f2(raw_t0):
    return dilate(power_formal.filled_domain(raw_t0)[::2, ::2, ::2], 1.0, SPACING)


def shell_points(f2, transform):
    return power_formal.grid_points_body(np.argwhere(f2), transform["rotation_seg_to_body"],
                                        np.asarray(transform["origin_um"]), SPACING)


def check_shell_count(f2, shells, embryo):
    expected = shells.loc[shells.embryo.eq(embryo) & shells.shell.eq("F2"), "shell_points"]
    if len(expected) != 1 or expected.iloc[0] != int(f2.sum()):
        raise InputStop(f"{embryo}: F2 point count does not match the frozen audit")


def check_sites(sites):
    if isinstance(sites, np.ndarray):
        if sites.ndim != 2 or sites.shape[1] != 3:
            raise ValueError("sites must have shape (n, 3)")
    elif not hasattr(sites, "__getitem__") or isinstance(sites, (dict, str, bytes)):
        raise TypeError("sites must be an array or a sequence")
    if not len(sites):
        return "bad_sites"
    if any(np.shape(row) != (3,) for row in sites if row is not None):
        raise ValueError("each site must have shape (3,)")
    if any(row is None for row in sites):
        return "bad_sites"
    array = np.asarray(sites, dtype=np.float64)
    if not np.isfinite(array).all() or len(np.unique(array, axis=0)) != len(array):
        return "bad_sites"
    return None


def build_plan(raw, names, nuclei, centroids, daughters):
    grid = raw[::2, ::2, ::2]
    full_counts = np.bincount(raw.ravel())
    labels = np.flatnonzero(full_counts[1:]) + 1
    counts = np.bincount(grid.ravel(), minlength=len(full_counts))
    sampled = {int(label): int(counts[label]) for label in labels}
    try:
        plan = power_formal.site_plan(sampled, names, nuclei, centroids, daughters,
                                      int(labels.max(initial=0)) + 1)
    except ValueError as exc:
        if str(exc) == "Duplicate segmentation names" or str(exc).startswith("Conflicting daughter sites for "):
            return "invalid_input", None
        raise
    return ("ok", plan) if len(plan.labels) else ("empty_plan", None)


@dataclass(frozen=True)
class Classified:
    status: str
    plan: power_formal.SitePlan | None = None
    sites: np.ndarray | None = None
    targets: np.ndarray | None = None


def classify_plan(status, plan, *, which_sites, targets_from, nhat_fr):
    if status != "ok":
        return Classified(status)
    if targets_from == "nhat":
        try:
            targets = solver_targets(nhat_fr, plan.cell_names)
        except KeyError:
            return Classified("missing_target")
    elif targets_from == "plan":
        targets = plan.targets
    else:
        raise ValueError(f"unknown target source: {targets_from}")
    sites = {"nuclear": plan.nuclear_sites, "centroid": plan.centroid_sites}[which_sites]
    if check_sites(sites):
        return Classified("bad_sites")
    return Classified("ok", plan, np.asarray(sites, dtype=np.float64), targets)


@dataclass(frozen=True)
class Solved:
    status: str
    assigned: np.ndarray | None = None
    iterations: float = np.nan
    err_last: float = np.nan
    seconds: float = np.nan


def solve(points, sites, targets):
    start = perf_counter()
    _, assigned, diag = free_power(points, sites, targets, POINT_VOLUME)
    return Solved(diag["status"], assigned, diag["iterations"], diag["err_last"], perf_counter() - start)


def decode(points, sites, targets):
    status = check_sites(sites)
    return Solved(status) if status else solve(points, sites, targets)


def region_centroids(points, assigned, n_sites):
    counts = np.zeros(n_sites, dtype=np.int64)
    centers = np.full((n_sites, 3), np.nan, dtype=np.float64)
    for i in range(n_sites):
        chosen = points[assigned == i]
        counts[i] = len(chosen)
        if counts[i]:
            centers[i] = chosen.mean(axis=0)
    return centers, counts


def background_neighbors(grid, names):
    positive = grid != 0
    background = np.pad(~positive, 1, constant_values=True)
    near = np.zeros(grid.shape, dtype=bool)
    for axis in range(3):
        for side in (slice(None, -2), slice(2, None)):
            indices = [slice(1, -1)] * 3
            indices[axis] = side
            near |= background[tuple(indices)]
    labels = np.unique(grid[positive])
    adjacent = set(np.unique(grid[near & positive]))
    return {names[label]: bool(label in adjacent) for label in labels if label in names}


def cache_step(raw_t, names_dict, nuclei_t, centroids_t, daughters, f2_points):
    status, plan = build_plan(raw_t, names_dict, nuclei_t, centroids_t, daughters)
    checked = classify_plan(status, plan, which_sites="nuclear", targets_from="plan", nhat_fr=None)
    solved = (solve(f2_points, checked.sites, checked.targets) if checked.status == "ok"
              else Solved(checked.status))
    step = dict(status=solved.status, iterations=solved.iterations, err_last=solved.err_last,
                seconds=solved.seconds)
    if solved.assigned is None:
        return [], step
    centers, sizes = region_centroids(f2_points, solved.assigned, len(plan.cell_names))
    neighbors = background_neighbors(raw_t[::2, ::2, ::2], names_dict)
    rows = [dict(cell=name, c_ap=xyz[0], c_lr=xyz[1], c_dv=xyz[2], n_points=n,
                 adj_bg=neighbors.get(name) if mother is None else None)
            for name, xyz, n, mother in zip(plan.cell_names, centers, sizes, plan.mother, strict=True)]
    return rows, step


def mapping(obs_names, frame_names, daughters):
    result = {name: name for name in obs_names | frame_names}
    for mother in sorted(obs_names - frame_names):
        children = daughters.get(mother)
        if children is not None and set(children) <= frame_names:
            for child in children:
                result[child] = mother
    return result


def label_codes(obs_names, frame_names):
    return {name: i for i, name in enumerate(sorted(set(obs_names) | set(frame_names)), 1)}


def pred_label_grid(grid_shape, f2_mask, assigned, site_names, mapping, codes):
    if f2_mask.shape != grid_shape or len(assigned) != np.count_nonzero(f2_mask):
        raise ValueError("F2 mask and assignment size differ")
    site_codes = np.array([codes[mapping[name]] for name in site_names] + [0], dtype=np.int32)
    if np.any(assigned < -1) or np.any(assigned >= len(site_names)):
        raise ValueError("assignment index outside the site list")
    result = np.zeros(grid_shape, dtype=np.int32)
    result[f2_mask] = site_codes[assigned]
    return result


def obs_label_grid(raw, names_dict, mapping, codes):
    grid = raw[::2, ::2, ::2]
    labels, inverse = np.unique(grid, return_inverse=True)
    if any(label > 0 and label not in names_dict for label in labels):
        return None
    values = np.array([codes[mapping[names_dict[label]]] if label > 0 else 0 for label in labels], dtype=np.int32)
    return values[inverse].reshape(grid.shape)


def occupancy_distance(X, Y):
    if X.shape != Y.shape:
        raise ValueError("occupancy grids have different shapes")
    return float(np.sqrt(2 * np.count_nonzero(X != Y)))


def occupancy_es(samples, obs, g0):
    count = len(samples)
    if obs is None or g0 <= 0 or count < 2 or any(sample is None for sample in samples):
        return np.nan
    observed = sum(occupancy_distance(sample, obs) for sample in samples) / count
    pairs = sum(occupancy_distance(samples[i], samples[j]) for i in range(count) for j in range(i))
    return float((observed - pairs / (count * (count - 1))) / np.sqrt(2 * g0))


def out_of_shell(sites, f2, transform):
    rotation = np.asarray(transform["rotation_seg_to_body"])
    origin = np.asarray(transform["origin_um"])
    indices = [power_formal.site_grid_index(site, rotation, origin, f2.shape, SPACING) for site in sites]
    return float(np.mean([index is None or not f2[index] for index in indices]))
