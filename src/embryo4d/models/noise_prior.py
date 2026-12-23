"""Contact-dependent Gaussian noise with fixed cell-axis marginals."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from scipy import linalg

from embryo4d.models.anchor import DeviationSet
from embryo4d.models.features import KNN_K, TrainingSet, knn_neighbors
from embryo4d.models.repulsion import COINCIDENT_UM, _edge_geometry, _pairs_from_neighbors


NOISE_PRIOR_FORM = "bond_precision_v1"
W_CUT = 1.6
LAMBDA_GRID = (0.0, 2.0, 5.0, 10.0, 20.0, 40.0)
CONTACT_BAND = (0.8, 1.25)
_BondGraph = tuple[np.ndarray, np.ndarray, np.ndarray]


class NoisePriorStop(RuntimeError):
    """The bond prior could not be calibrated or factored."""


def bond_graph(pos_full: np.ndarray, moving_idx: np.ndarray) -> _BondGraph:
    """Return edges, normalized lengths, and unit directions in moving-cell order."""
    pos = np.asarray(pos_full, dtype=np.float64)
    moving = np.asarray(moving_idx, dtype=np.int64)
    if len(moving) <= 1:
        return np.empty((0, 2), dtype=np.int64), np.empty(0), np.empty((0, 3))

    neighbors = knn_neighbors(pos, KNN_K)
    local_idx = np.full(len(pos), -1, dtype=np.int64)
    local_idx[moving] = np.arange(len(moving))
    pairs = _pairs_from_neighbors(neighbors)
    pairs = pairs[np.all(local_idx[pairs] >= 0, axis=1)]
    distance, direction = _edge_geometry(pos, pairs)
    valid = distance > COINCIDENT_UM
    nearest = np.linalg.norm(pos - pos[neighbors[:, 0]], axis=1)
    r_med = max(float(np.median(nearest)), 1e-6)
    return local_idx[pairs[valid]], distance[valid] / r_med, direction[valid]


def bond_precision(m: int, pairs: np.ndarray, s: np.ndarray, u: np.ndarray, lam: float) -> np.ndarray:
    """Construct the (cell, axis)-ordered precision as a block Laplacian."""
    i, j = pairs.T
    weight = lam * np.maximum(1.0 - s / W_CUT, 0.0) ** 2
    bond = weight[:, None, None] * (u[:, :, None] * u[:, None, :])
    blocks = np.zeros((m, m, 3, 3), dtype=np.float64)
    np.add.at(
        blocks, (np.concatenate((i, j, i, j)), np.concatenate((i, j, j, i))),
        np.concatenate((bond, bond, -bond, -bond)),
    )
    precision = blocks.transpose(0, 2, 1, 3).reshape(3 * m, 3 * m)
    precision.flat[:: 3 * m + 1] += 1.0
    return precision


def _precision_factors(p: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    try:
        factor = linalg.cholesky(p, lower=True)
    except np.linalg.LinAlgError as exc:
        raise NoisePriorStop("bond precision Cholesky failed") from exc
    inverse_factor = linalg.solve_triangular(factor, np.eye(len(p)), lower=True)
    sd = np.sqrt(np.square(inverse_factor).sum(axis=0))
    return factor, inverse_factor, sd


def unit_correlated(p: np.ndarray, eps: np.ndarray) -> np.ndarray:
    """Transform independent innovations and normalize the resulting variances."""
    factor, _, sd = _precision_factors(p)
    x = linalg.solve_triangular(factor.T, eps.reshape(-1), lower=False)
    return (x / sd).reshape(eps.shape)


def bond_noise(
    pos_full: np.ndarray, moving_idx: np.ndarray, sigma_z: np.ndarray, lam: float, eps: np.ndarray,
) -> np.ndarray:
    if lam == 0.0 or len(moving_idx) <= 1:
        return eps * sigma_z
    pairs, s, u = bond_graph(pos_full, moving_idx)
    if not len(pairs):
        return eps * sigma_z
    return unit_correlated(bond_precision(len(moving_idx), pairs, s, u, lam), eps) * sigma_z


def analytic_eta(
    pos_full: np.ndarray,
    moving_idx: np.ndarray,
    sigma_z: np.ndarray,
    lam: float,
    band: tuple[float, float] = CONTACT_BAND,
    *,
    graph: _BondGraph | None = None,
    band_mask: np.ndarray | None = None,
) -> tuple[float, float, int]:
    """Return summed radial and transverse variances on the contact band."""
    pairs, s, u = bond_graph(pos_full, moving_idx) if graph is None else graph
    if band_mask is None:
        band_mask = (s >= band[0]) & (s < band[1])
    i, j = pairs[band_mask].T
    if not len(i):
        return 0.0, 0.0, 0

    contact_u = u[band_mask]
    if lam == 0.0:
        relative_diag = 2.0 * sigma_z**2
        radial = np.square(contact_u) @ relative_diag
        total = relative_diag.sum()
    else:
        m = len(moving_idx)
        _, inverse_factor, sd = _precision_factors(bond_precision(m, pairs, s, u, lam))
        scaled = inverse_factor * (np.tile(sigma_z, m) / sd)
        covariance = (scaled.T @ scaled).reshape(m, 3, m, 3).transpose(0, 2, 1, 3)
        relative = covariance[i, i] + covariance[j, j] - covariance[i, j] - covariance[j, i]
        radial = np.einsum("pi,pij,pj->p", contact_u, relative, contact_u)
        total = np.trace(relative, axis1=1, axis2=2)
    transverse = 0.5 * (total - radial)
    return float(radial.sum()), float(transverse.sum()), len(i)


def fit_lambda(
    training: TrainingSet,
    deviation: DeviationSet,
    moving_by_frame: Mapping[int, np.ndarray],
    t_window: tuple[float, float] = (100.0, 180.0),
) -> dict:
    """Match the analytic prior to the supervised training residual fingerprint."""
    from embryo4d.eval.cv_diagnostics import eta_fingerprint
    from embryo4d.models.migration import _migration_rows_by_frame

    sigma_z = np.asarray(deviation.sigma_z, dtype=np.float64)
    if not np.all(np.isfinite(sigma_z)):
        raise NoisePriorStop("non-finite bond-noise scale")
    rows_by_frame = _migration_rows_by_frame(training)
    states, residuals, supervised_movers, contact_graphs = [], [], [], []
    movers, graphs, band_masks = [], [], []
    n_zero_variance_frames = 0
    for frame_idx, moving in moving_by_frame.items():
        state = training.frames[frame_idx]
        if not t_window[0] <= state.t_min <= t_window[1]:
            continue
        rows = np.array([rows_by_frame[frame_idx][int(cell)] for cell in moving], dtype=np.int64)
        supervised = deviation.supervised[rows]
        supervised_idx = np.flatnonzero(supervised)
        if len(supervised_idx) <= 1:
            continue
        residual = deviation.delta_d[rows[supervised_idx]]
        if not np.all(np.isfinite(state.pos)) or not np.all(np.isfinite(residual)):
            raise NoisePriorStop("non-finite position or residual in bond-noise calibration")
        graph = bond_graph(state.pos, moving)
        pairs, s, u = graph
        supervised_pairs = supervised[pairs].all(axis=1)
        contact = supervised_pairs & (s >= CONTACT_BAND[0]) & (s < CONTACT_BAND[1])
        if not np.any(contact):
            continue
        variance = float(residual.var(axis=0).mean())
        if not np.isfinite(variance):
            raise NoisePriorStop("non-finite residual variance in bond-noise calibration")
        if variance == 0.0:
            n_zero_variance_frames += 1
            continue
        states.append(state)
        residuals.append(residual)
        supervised_movers.append(moving[supervised_idx])
        # The target residuals use compact indices so their variance is over supervised movers.
        residual_pairs = np.searchsorted(supervised_idx, pairs[contact])
        contact_graphs.append((residual_pairs, s[contact], u[contact]))
        movers.append(moving)
        graphs.append(graph)
        band_masks.append(contact)
    if not states:
        if n_zero_variance_frames:
            raise NoisePriorStop(
                f"zero residual variance in bond-noise calibration (skipped {n_zero_variance_frames})"
            )
        raise NoisePriorStop("no effective contact pairs in bond-noise calibration")

    target = eta_fingerprint(states, residuals, supervised_movers, whiten=False, graphs=contact_graphs)
    rho = float(target["ratio"])
    if not np.all(np.isfinite([target["eta_par"], target["eta_perp"], rho])):
        raise NoisePriorStop("non-finite residual fingerprint in bond-noise calibration")
    n_pairs = int(target["n_pairs"])
    if not n_pairs:
        raise NoisePriorStop("no effective contact pairs in bond-noise calibration")

    curve = {}
    for lam in LAMBDA_GRID:
        sums = [
            analytic_eta(state.pos, moving, sigma_z, lam, graph=graph, band_mask=mask)
            for state, moving, graph, mask in zip(states, movers, graphs, band_masks, strict=True)
        ]
        par, perp, count = np.sum(sums, axis=0)
        if count != n_pairs:
            raise NoisePriorStop("residual and analytic contact pair counts differ")
        if not np.all(np.isfinite([par, perp])) or perp <= 0.0:
            raise NoisePriorStop(f"invalid analytic variance at lambda={lam}")
        curve[lam] = float(par / perp)
        if not np.isfinite(curve[lam]):
            raise NoisePriorStop(f"non-finite analytic ratio at lambda={lam}")

    best = min(curve, key=lambda lam: (abs(curve[lam] - rho), lam))
    return {
        "lambda": best, "rho_target": rho, "curve": curve, "n_frames": len(states), "n_pairs": n_pairs,
        "n_zero_variance_frames": n_zero_variance_frames,
    }
