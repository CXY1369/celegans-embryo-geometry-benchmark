"""T4: Primary endpoints (P1-P4), fair energy score, Delaunay contact graph + d_b calibration,
secondary endpoints, and held-out frame spline evaluation."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline
from scipy.spatial import Delaunay, cKDTree
from scipy.spatial.distance import pdist, squareform
from scipy.stats import spearmanr

from embryo4d.audit.envelope import envelope_out_of_bounds
from embryo4d.eval.constants import (
    b1_missing_penalty,
    DB_GRID_UM,
    DELAUNAY_QHULL_OPTIONS,
    P3_KNN_K,
    STAGE_GROUPS,
    STAGES_MIN,
)
from embryo4d.registration.affine import CELL_COUNT_BINS, cell_count_bin_label


# ---------------------------------------------------------------------------
# Fair Energy Score & P3 metrics
# ---------------------------------------------------------------------------

def _centroid_all_keys(d: dict[str, np.ndarray]) -> np.ndarray:
    """Centroid over every key of one side (B1 all-cell centering, v1.0.3); sorted for determinism."""
    return np.mean([d[k] for k in sorted(d)], axis=0)

def fair_energy_score(samples: np.ndarray, obs: np.ndarray) -> float:
    """Fair (unbiased) Energy Score (Ferro 2014 / Gneiting & Raftery 2007):

        ES = (1/M) sum_m ||x_m - y||_2 - [1 / (2 M (M - 1))] sum_{m != m'} ||x_m - x_{m'}||_2

    Diagonal terms m == m' are excluded so ensembles of different sizes M (e.g. M=16 vs M=32)
    have the exact same expectation when drawn from the same predictive distribution.
    """
    x = np.asarray(samples, dtype=np.float64)
    y = np.asarray(obs, dtype=np.float64).ravel()
    if x.ndim == 1:
        x = x[:, None]
    m = x.shape[0]
    if m < 2:
        raise ValueError(f"Fair energy score requires M >= 2 samples, got M={m}")
    if x.shape[1] != y.shape[0]:
        raise ValueError(f"Dimension mismatch: samples {x.shape} vs obs {y.shape}")

    term1 = float(np.mean(np.linalg.norm(x - y[None, :], axis=1)))
    # pdist computes all M*(M-1)/2 unordered pairs m < m'; sum_{m!=m'} = 2 * sum_{m<m'}
    # => sum_{m!=m'} / (2 * M * (M - 1)) = sum_{m<m'} / (M * (M - 1))
    pair_dists = pdist(x, metric="euclidean")
    term2 = float(np.sum(pair_dists) / (m * (m - 1)))
    return term1 - term2


def build_training_knn_graph(
    train_mean_coords: dict[str, np.ndarray],
    eval_cells: list[str] | set[str],
    k: int = P3_KNN_K,
) -> list[tuple[str, str]]:
    """Build undirected deduplicated k-NN graph strictly from training mean coordinates.

    Spec v1.0 T4 P3 `[审查新增]`:
      - Eval cells lacking a training mean coordinate do NOT participate in graph construction.
      - Each participating eval cell connects to its `k_eff = min(k, n - 1)` nearest neighbors.
      - Edges are treated as undirected and deduplicated as sorted tuples `(u, v)` with `u < v`.
    """
    nodes = sorted(c for c in set(eval_cells) if c in train_mean_coords)
    n = len(nodes)
    if n < 2:
        return []
    k_eff = min(int(k), n - 1)
    pts = np.array([train_mean_coords[c] for c in nodes], dtype=np.float64)
    dmat = squareform(pdist(pts, metric="euclidean"))
    edges: set[tuple[str, str]] = set()
    for i in range(n):
        # Deterministic tie-breaking by node index (nodes already sorted alphabetically)
        dists_i = dmat[i].copy()
        dists_i[i] = np.inf
        nbr_idx = np.argsort(dists_i, kind="mergesort")[:k_eff]
        ci = nodes[i]
        for j in nbr_idx:
            cj = nodes[int(j)]
            edges.add((ci, cj) if ci < cj else (cj, ci))
    return sorted(edges)


def compute_local_knn_p3_stage(
    sample_dicts: list[dict[str, np.ndarray]],
    true_dict: dict[str, np.ndarray],
    edges: list[tuple[str, str]],
    r_s: float,
) -> float:
    """Compute P3 primary local k-NN relative-vector fair energy score for one stage, divided by R_s."""
    if not edges or not np.isfinite(r_s) or r_s <= 0.0:
        return float("nan")
    scores: list[float] = []
    for ci, cj in edges:
        if ci not in true_dict or cj not in true_dict:
            continue
        rel_samples = [
            sd[ci] - sd[cj] for sd in sample_dicts if (ci in sd and cj in sd)
        ]
        if len(rel_samples) < 2:
            continue
        obs_rel = true_dict[ci] - true_dict[cj]
        es = fair_energy_score(np.asarray(rel_samples, dtype=np.float64), obs_rel)
        scores.append(es / float(r_s))
    return float(np.mean(scores)) if scores else float("nan")


def compute_full_vector_p3_stage(
    sample_dicts: list[dict[str, np.ndarray]],
    true_dict: dict[str, np.ndarray],
    r_s: float,
    frame: str = "centered",
    center_each_side_on_all_cells: bool = False,
) -> float:
    """Compute secondary P3 full-vector fair energy score normalized by `R_s * sqrt(n_cells)`."""
    if not sample_dicts or not true_dict or not np.isfinite(r_s) or r_s <= 0.0:
        return float("nan")
    # Common cells present in true and all samples
    common = set(true_dict.keys())
    for sd in sample_dicts:
        common &= set(sd.keys())
    cells = sorted(common)
    n_c = len(cells)
    if n_c == 0 or len(sample_dicts) < 2:
        return float("nan")

    y_pts = np.array([true_dict[c] for c in cells], dtype=np.float64)
    if frame == "centered" and center_each_side_on_all_cells:
        y_pts = y_pts - _centroid_all_keys(true_dict)
    elif frame == "centered":
        y_pts = y_pts - y_pts.mean(axis=0, keepdims=True)
    y_vec = y_pts.ravel()

    x_vecs = np.empty((len(sample_dicts), 3 * n_c), dtype=np.float64)
    for m, sd in enumerate(sample_dicts):
        xm = np.array([sd[c] for c in cells], dtype=np.float64)
        if frame == "centered" and center_each_side_on_all_cells:
            xm = xm - _centroid_all_keys(sd)
        elif frame == "centered":
            xm = xm - xm.mean(axis=0, keepdims=True)
        x_vecs[m] = xm.ravel()

    es = fair_energy_score(x_vecs, y_vec)
    return float(es / (float(r_s) * np.sqrt(float(n_c))))


def compute_pairwise_distance_rms_stage(
    sample_dicts: list[dict[str, np.ndarray]],
    true_dict: dict[str, np.ndarray],
) -> float:
    """Diagnostic-only unnormalized pairwise distance RMS error (um) averaged across samples."""
    if not sample_dicts or not true_dict:
        return float("nan")
    vals: list[float] = []
    for sd in sample_dicts:
        cells = sorted(set(true_dict.keys()) & set(sd.keys()))
        if len(cells) < 2:
            continue
        y_pts = np.array([true_dict[c] for c in cells], dtype=np.float64)
        x_pts = np.array([sd[c] for c in cells], dtype=np.float64)
        dy = pdist(y_pts, metric="euclidean")
        dx = pdist(x_pts, metric="euclidean")
        vals.append(float(np.sqrt(np.mean((dx - dy) ** 2))))
    return float(np.mean(vals)) if vals else float("nan")


# ---------------------------------------------------------------------------
# P1 & P2 point-error helpers
# ---------------------------------------------------------------------------

def compute_stage_rmse_sample_vs_sample(
    sample_dicts: list[dict[str, np.ndarray]],
    true_dict: dict[str, np.ndarray],
    frame: str = "centered",
    subset_cells: set[str] | None = None,
    center_on_all_cells: bool = True,
    missing_penalty_r_s: float | None = None,
    center_each_side_on_all_cells: bool = False,
) -> tuple[float, float]:
    """Compute (sample-vs-sample mean RMSE, mean-vs-mean RMSE) for one stage.

    - For P1 (`subset_cells=None`): centers pred and true over the participating cells.
    - For P2 (`subset_cells=descendants`): when `center_on_all_cells=True`, centers pred and true
      by their whole-embryo centroids first (preserving subtree placement inside the embryo), then
      evaluates RMSE on `subset_cells`.
    """
    if not sample_dicts or not true_dict:
        return float("nan"), float("nan")

    missing_penalty_per_cell = (
        0.0 if missing_penalty_r_s is None else b1_missing_penalty(missing_penalty_r_s)
    )

    rmses: list[float] = []
    # For mean-vs-mean: collect centered coordinates per cell across samples
    cell_accum: dict[str, list[np.ndarray]] = {}
    true_ref_centered: dict[str, np.ndarray] = {}

    expected_cells = set(true_dict.keys()) if subset_cells is None else set(true_dict.keys()) & set(subset_cells)
    for sd in sample_dicts:
        if not expected_cells:
            continue
        all_shared = sorted(set(true_dict.keys()) & set(sd.keys()))
        eval_cells = [c for c in all_shared if c in expected_cells]
        if not eval_cells:
            if missing_penalty_r_s is None:
                continue
            # v1.0.3: a B1 sample with no matched cell counts as fully missing (RMSE = 2 R_s)
            rmses.append(float(np.sqrt(missing_penalty_per_cell)))
            continue

        if frame == "centered" and center_each_side_on_all_cells:
            ty_c = _centroid_all_keys(true_dict)
            px_c = _centroid_all_keys(sd)
        elif frame == "centered":
            cent_cells = all_shared if center_on_all_cells else eval_cells
            ty_c = np.mean([true_dict[c] for c in cent_cells], axis=0)
            px_c = np.mean([sd[c] for c in cent_cells], axis=0)
        else:
            ty_c = np.zeros(3, dtype=np.float64)
            px_c = np.zeros(3, dtype=np.float64)

        y_arr = np.array([true_dict[c] - ty_c for c in eval_cells], dtype=np.float64)
        x_arr = np.array([sd[c] - px_c for c in eval_cells], dtype=np.float64)
        sq_err = float(np.sum(np.sum((x_arr - y_arr) ** 2, axis=1)))
        n_missing = len(expected_cells - set(eval_cells))
        denominator = len(expected_cells)
        rmses.append(float(np.sqrt((sq_err + float(missing_penalty_per_cell) * n_missing) / denominator)))

        for idx, c in enumerate(eval_cells):
            cell_accum.setdefault(c, []).append(x_arr[idx])
            if c not in true_ref_centered:
                true_ref_centered[c] = y_arr[idx]

    if not rmses:
        return float("nan"), float("nan")

    # Mean-vs-mean RMSE across cells present in all samples
    m_all = len(sample_dicts)
    common_mvm = sorted(c for c, lst in cell_accum.items() if len(lst) == m_all)
    if common_mvm:
        x_mean = np.array([np.mean(cell_accum[c], axis=0) for c in common_mvm], dtype=np.float64)
        y_ref = np.array([true_ref_centered[c] for c in common_mvm], dtype=np.float64)
        mvm_rmse = float(np.sqrt(np.mean(np.sum((x_mean - y_ref) ** 2, axis=1))))
    else:
        mvm_rmse = float("nan")

    return float(np.mean(rmses)), mvm_rmse


# ---------------------------------------------------------------------------
# P4 Contact Graph F1 / Jaccard & d_b calibration
# ---------------------------------------------------------------------------

def delaunay_edge_lengths_all(
    coords_all: np.ndarray,
    cell_names_all: list[str],
    qhull_options: str = DELAUNAY_QHULL_OPTIONS,
) -> dict[tuple[str, str], float]:
    """Run 3D Delaunay triangulation on ALL cells (with `qhull_options='QJ'`) and return
    `{(min_name, max_name): euclidean_length_um}` BEFORE any `V_eval` filtering.

    Spec v1.0 T4 P4:
      1. Triangulate ALL generated cells at the frame;
      2. Filter by length <= d_b;
      3. Restrict to V_eval x V_eval.
    """
    pts = np.asarray(coords_all, dtype=np.float64)
    n = len(cell_names_all)
    if pts.shape != (n, 3):
        raise ValueError(f"coords_all shape {pts.shape} does not match {n} cell names")
    if n < 2:
        return {}

    edges_idx: set[tuple[int, int]] = set()
    if n < 4:
        for i in range(n):
            for j in range(i + 1, n):
                edges_idx.add((i, j))
    else:
        tri = Delaunay(pts, qhull_options=qhull_options)
        simplices = tri.simplices
        # Each tetrahedron has 6 edges
        for a, b in ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)):
            u = simplices[:, a]
            v = simplices[:, b]
            lo = np.minimum(u, v)
            hi = np.maximum(u, v)
            for ii, jj in zip(lo.tolist(), hi.tolist()):
                edges_idx.add((ii, jj))

    edge_lengths: dict[tuple[str, str], float] = {}
    for i, j in edges_idx:
        ni, nj = cell_names_all[i], cell_names_all[j]
        if ni == nj:
            continue
        key = (ni, nj) if ni < nj else (nj, ni)
        dist = float(np.linalg.norm(pts[i] - pts[j]))
        # Keep minimum length if duplicate name ever occurred (shouldn't happen)
        if key not in edge_lengths or dist < edge_lengths[key]:
            edge_lengths[key] = dist
    return edge_lengths


def delaunay_contact_edges(
    coords_all: np.ndarray,
    cell_names_all: list[str],
    d_b: float,
    v_eval: set[str],
    qhull_options: str = DELAUNAY_QHULL_OPTIONS,
) -> set[tuple[str, str]]:
    """Build predicted contact graph strictly in spec order:
      (1) Delaunay on ALL cells -> (2) filter length <= d_b -> (3) restrict to V_eval x V_eval.
    """
    edge_lengths = delaunay_edge_lengths_all(coords_all, cell_names_all, qhull_options=qhull_options)
    return {
        (a, b)
        for (a, b), dist in edge_lengths.items()
        if dist <= float(d_b) and (a in v_eval) and (b in v_eval)
    }


def contact_f1_jaccard(
    pred_edges: set[tuple[str, str]],
    ref_edges: set[tuple[str, str]],
) -> tuple[float, float, int, int, int]:
    """Compute (F1, Jaccard, tp, fp, fn) between predicted and reference undirected edge sets."""
    tp = len(pred_edges & ref_edges)
    fp = len(pred_edges - ref_edges)
    fn = len(ref_edges - pred_edges)
    if tp == 0 and fp == 0 and fn == 0:
        return 1.0, 1.0, 0, 0, 0
    f1 = (2.0 * tp) / float(2 * tp + fp + fn)
    jaccard = tp / float(tp + fp + fn)
    return float(f1), float(jaccard), int(tp), int(fp), int(fn)


def extract_reference_contacts_for_frame(
    stat_df: pd.DataFrame,
    frame: int,
    v_eval: set[str],
    threshold_um2: float,
) -> set[tuple[str, str]]:
    """Extract reference undirected contact edges in `V_eval x V_eval` with area >= `threshold_um2`.

    Blank/NaN entries within `V_eval x V_eval` are treated as contact area 0 (non-edge).
    """
    col = str(int(frame))
    if col not in stat_df.columns:
        return set()
    vals = pd.to_numeric(stat_df[col], errors="coerce").to_numpy(dtype=np.float64)
    mask = np.isfinite(vals) & (vals >= float(threshold_um2))
    if not np.any(mask):
        return set()
    c1s = stat_df["cell1"].to_numpy()[mask]
    c2s = stat_df["cell2"].to_numpy()[mask]
    edges: set[tuple[str, str]] = set()
    for a, b in zip(c1s, c2s):
        sa, sb = str(a), str(b)
        if sa != sb and (sa in v_eval) and (sb in v_eval):
            edges.add((sa, sb) if sa < sb else (sb, sa))
    return edges


def precompute_true_delaunay_for_stages(
    traj_df: pd.DataFrame,
    eval_frames_df: pd.DataFrame,
    stat_by_embryo: dict[str, pd.DataFrame],
    thresholds: tuple[float, ...] = (1.0, 0.5, 2.0),
) -> dict[tuple[str, int], dict[str, Any]]:
    """Precompute per-(embryo, stage) real-nucleus Delaunay edges (restricted to V_eval), V_eval sets,
    and reference contact graphs for fast fold-wise d_b calibration and oracle F1 reporting."""
    cache: dict[tuple[str, int], dict[str, Any]] = {}
    ef_by_emb = {
        emb: grp for emb, grp in eval_frames_df.groupby("embryo", sort=True)
    }
    for emb, grp in traj_df.groupby("embryo", sort=True):
        emb_s = str(emb)
        ef_grp = ef_by_emb[emb_s]
        needed_frames = set(ef_grp["frame"].astype(int).tolist())
        sub = grp[grp["frame"].isin(needed_frames)]
        by_f = {int(f): fgrp for f, fgrp in sub.groupby("frame", sort=False)}
        stat_df = stat_by_embryo[emb_s]

        for r in ef_grp.itertuples(index=False):
            s = int(r.stage_min)
            fr = int(r.frame)
            fgrp = by_f[fr]
            all_names = fgrp["cell"].astype(str).tolist()
            all_coords = fgrp[["ap", "lr", "dv"]].to_numpy(dtype=np.float64)
            in_seg = fgrp["in_seg"].astype(bool).to_numpy()
            v_eval = {name for name, ok in zip(all_names, in_seg) if ok}
            cell_bin = cell_count_bin_label(len(all_names))

            # Delaunay on ALL CD cells first, then store lengths of edges inside V_eval x V_eval
            all_edge_lens = delaunay_edge_lengths_all(all_coords, all_names)
            veval_edge_lens = {
                e: d for e, d in all_edge_lens.items() if (e[0] in v_eval and e[1] in v_eval)
            }

            ref_by_thr = {
                float(thr): extract_reference_contacts_for_frame(stat_df, fr, v_eval, float(thr))
                for thr in thresholds
            }
            # Pre-split sorted Delaunay edge distances into TP vs FP per threshold for O(log E) exact d_b calibration
            sorted_tp_fp_by_thr: dict[float, tuple[np.ndarray, np.ndarray, int]] = {}
            for thr_f, ref_set in ref_by_thr.items():
                tp_d = sorted(dist for e, dist in veval_edge_lens.items() if e in ref_set)
                fp_d = sorted(dist for e, dist in veval_edge_lens.items() if e not in ref_set)
                sorted_tp_fp_by_thr[thr_f] = (
                    np.asarray(tp_d, dtype=np.float64),
                    np.asarray(fp_d, dtype=np.float64),
                    len(ref_set),
                )
            n_v = len(v_eval)
            max_pairs = n_v * (n_v - 1) // 2
            cache[(emb_s, s)] = {
                "embryo": emb_s,
                "stage_min": s,
                "frame": fr,
                "n_cells_total": len(all_names),
                "cell_bin": cell_bin,
                "v_eval": v_eval,
                "n_v_eval": n_v,
                "max_pairs": max_pairs,
                "true_delaunay_veval_edge_lengths": veval_edge_lens,
                "ref_edges_by_thr": ref_by_thr,
                "sorted_tp_fp_by_thr": sorted_tp_fp_by_thr,
            }
    return cache


def calibrate_db_for_fold(
    train_embryos: list[str],
    stage_cache: dict[tuple[str, int], dict[str, Any]],
    threshold_um2: float,
    stages: tuple[int, ...] = STAGES_MIN,
    db_grid: tuple[float, ...] = DB_GRID_UM,
) -> dict[str, Any]:
    """Calibrate per-cell-count-bin `d_b` strictly on the 16 training embryos' real nuclear coordinates."""
    bin_labels = [b[0] for b in CELL_COUNT_BINS]
    by_bin_entries: dict[str, list[dict[str, Any]]] = {lbl: [] for lbl in bin_labels}
    for emb in train_embryos:
        for s in stages:
            entry = stage_cache[(emb, int(s))]
            by_bin_entries[entry["cell_bin"]].append(entry)

    db_arr = np.asarray(db_grid, dtype=np.float64)
    thr_f = float(threshold_um2)
    best_db: dict[str, float] = {}
    best_train_f1: dict[str, float] = {}
    n_train_frames: dict[str, int] = {}

    for lbl in bin_labels:
        entries = by_bin_entries[lbl]
        n_train_frames[lbl] = len(entries)
        if not entries:
            best_db[lbl] = float("nan")
            best_train_f1[lbl] = float("nan")
            continue

        # Exact vectorized sweep across all d_b in db_grid via sorted TP/FP edge distances
        f1_sum = np.zeros(len(db_arr), dtype=np.float64)
        for ent in entries:
            tp_d, fp_d, n_ref = ent["sorted_tp_fp_by_thr"][thr_f]
            tp = np.searchsorted(tp_d, db_arr, side="right")
            fp = np.searchsorted(fp_d, db_arr, side="right")
            denom = tp + fp + n_ref
            f1_vec = np.where(denom == 0, 1.0, (2.0 * tp) / np.maximum(denom, 1))
            f1_sum += f1_vec

        mean_f1_vec = f1_sum / float(len(entries))
        best_val = -1.0
        best_d = float(db_arr[0])
        for d_val, mf1 in zip(db_arr.tolist(), mean_f1_vec.tolist()):
            if mf1 > best_val + 1e-12:
                best_val = mf1
                best_d = float(d_val)
        best_db[lbl] = best_d
        best_train_f1[lbl] = best_val

    return {
        "threshold_um2": thr_f,
        "db_by_bin": best_db,
        "train_mean_f1_by_bin": best_train_f1,
        "n_train_frames_by_bin": n_train_frames,
    }


# ---------------------------------------------------------------------------
# Secondary metrics
# ---------------------------------------------------------------------------

def compute_coverage_and_width_stage(
    sample_dicts: list[dict[str, np.ndarray]],
    true_dict: dict[str, np.ndarray],
    frame: str = "centered",
    center_each_side_on_all_cells: bool = False,
) -> tuple[float, float]:
    """90% empirical interval coverage ([5%, 95%]) and interval width (um) per axis averaged over cells."""
    if len(sample_dicts) < 2 or not true_dict:
        return float("nan"), float("nan")
    common = set(true_dict.keys())
    for sd in sample_dicts:
        common &= set(sd.keys())
    cells = sorted(common)
    if not cells:
        return float("nan"), float("nan")

    y_arr = np.array([true_dict[c] for c in cells], dtype=np.float64)
    if frame == "centered" and center_each_side_on_all_cells:
        y_arr = y_arr - _centroid_all_keys(true_dict)
    elif frame == "centered":
        y_arr = y_arr - y_arr.mean(axis=0, keepdims=True)
    x_stack = np.empty((len(sample_dicts), len(cells), 3), dtype=np.float64)
    for m, sd in enumerate(sample_dicts):
        xm = np.array([sd[c] for c in cells], dtype=np.float64)
        if frame == "centered" and center_each_side_on_all_cells:
            xm = xm - _centroid_all_keys(sd)
        elif frame == "centered":
            xm = xm - xm.mean(axis=0, keepdims=True)
        x_stack[m] = xm

    q05 = np.quantile(x_stack, 0.05, axis=0)
    q95 = np.quantile(x_stack, 0.95, axis=0)
    covered = (y_arr >= q05) & (y_arr <= q95)
    widths = q95 - q05
    return float(np.mean(covered)), float(np.mean(widths))


def compute_variance_rank_corr_stage(
    sample_dicts: list[dict[str, np.ndarray]],
    train_cell_vars: dict[str, float],
    frame: str = "centered",
    center_each_side_on_all_cells: bool = False,
) -> float:
    """Spearman rank correlation between generated per-cell 3D variance and true training inter-embryo variance."""
    if len(sample_dicts) < 2 or not train_cell_vars:
        return float("nan")
    common = set(train_cell_vars.keys())
    for sd in sample_dicts:
        common &= set(sd.keys())
    cells = sorted(common)
    if len(cells) < 3:
        return float("nan")

    x_stack = np.empty((len(sample_dicts), len(cells), 3), dtype=np.float64)
    for m, sd in enumerate(sample_dicts):
        xm = np.array([sd[c] for c in cells], dtype=np.float64)
        if frame == "centered" and center_each_side_on_all_cells:
            xm = xm - _centroid_all_keys(sd)
        elif frame == "centered":
            xm = xm - xm.mean(axis=0, keepdims=True)
        x_stack[m] = xm

    gen_vars = np.sum(np.var(x_stack, axis=0, ddof=1), axis=1)
    true_vars = np.array([train_cell_vars[c] for c in cells], dtype=np.float64)
    if float(np.std(gen_vars)) <= 1e-12 or float(np.std(true_vars)) <= 1e-12:
        return float("nan")
    rho = spearmanr(gen_vars, true_vars).statistic
    return float(rho) if np.isfinite(rho) else float("nan")


def compute_overlap_rate(coords: np.ndarray, threshold_um: float) -> float:
    """Fraction of nuclei whose nearest neighbor is strictly closer than `threshold_um`."""
    pts = np.asarray(coords, dtype=np.float64)
    if len(pts) < 2:
        return 0.0
    dists, _ = cKDTree(pts).query(pts, k=2)
    return float(np.mean(dists[:, 1] < float(threshold_um)))


def compute_envelope_oob_rate(coords_fixed: np.ndarray, envelope_dict: dict[str, Any]) -> float:
    """Fraction of nuclei outside the embryo envelope ellipsoid."""
    if len(coords_fixed) == 0:
        return float("nan")
    return float(np.mean(envelope_out_of_bounds(coords_fixed, envelope_dict)))


def compute_chirality_pass_rate(sample_dicts_s10: list[dict[str, np.ndarray]]) -> float:
    """Fraction of samples satisfying `lr(ABar) - lr(ABal) > 0` and `lr(ABpr) - lr(ABpl) > 0` at s=10 min."""
    req = ("ABal", "ABar", "ABpl", "ABpr")
    ok_list: list[bool] = []
    for sd in sample_dicts_s10:
        if all(c in sd for c in req):
            ok = (sd["ABar"][1] - sd["ABal"][1] > 0.0) and (sd["ABpr"][1] - sd["ABpl"][1] > 0.0)
            ok_list.append(bool(ok))
    return float(np.mean(ok_list)) if ok_list else float("nan")


def compute_centroid_error_stage(
    sample_dicts_fixed: list[dict[str, np.ndarray]],
    true_dict_fixed: dict[str, np.ndarray],
    center_each_side_on_all_cells: bool = False,
) -> float:
    """Fixed-origin embryo centroid trajectory error: mean_m ||mean(x_m) - mean(y)||_2 (um)."""
    if not sample_dicts_fixed or not true_dict_fixed:
        return float("nan")
    errs: list[float] = []
    for sd in sample_dicts_fixed:
        if center_each_side_on_all_cells:
            if not sd:
                continue
            errs.append(float(np.linalg.norm(_centroid_all_keys(sd) - _centroid_all_keys(true_dict_fixed))))
            continue
        common = sorted(set(true_dict_fixed.keys()) & set(sd.keys()))
        if not common:
            continue
        c_true = np.mean([true_dict_fixed[c] for c in common], axis=0)
        c_pred = np.mean([sd[c] for c in common], axis=0)
        errs.append(float(np.linalg.norm(c_pred - c_true)))
    return float(np.mean(errs)) if errs else float("nan")


def aggregate_across_stages(
    stage_values: dict[int, float],
    n_cells_by_stage: dict[int, int],
    stages: tuple[int, ...] = STAGES_MIN,
) -> dict[str, float]:
    """Compute primary time macro-average plus sensitivity cell-weighted and early/mid/late averages."""
    valid_s = [s for s in stages if s in stage_values and np.isfinite(stage_values[s])]
    if not valid_s:
        nan = float("nan")
        return {"macro": nan, "cell_weighted": nan, "early": nan, "mid": nan, "late": nan}

    macro = float(np.mean([stage_values[s] for s in valid_s]))
    weights = np.array([float(n_cells_by_stage.get(s, 1)) for s in valid_s], dtype=np.float64)
    vals = np.array([stage_values[s] for s in valid_s], dtype=np.float64)
    cell_weighted = float(np.sum(weights * vals) / np.sum(weights))

    out = {"macro": macro, "cell_weighted": cell_weighted}
    for grp_name, grp_stages in STAGE_GROUPS.items():
        gs = [s for s in grp_stages if s in stage_values and np.isfinite(stage_values[s])]
        out[grp_name] = float(np.mean([stage_values[s] for s in gs])) if gs else float("nan")
    return out


# ---------------------------------------------------------------------------
# Held-out frames evaluation (T3 & v1.1 §8.2; smoke-tested on L0 and R in M1)
# ---------------------------------------------------------------------------

def evaluate_heldout_frames(
    test_traj_df: pd.DataFrame,
    frame_t0: int,
    pred_samples_df: pd.DataFrame,
    frame: str = "centered",
) -> dict[str, Any]:
    """Evaluate generator predictions on held-out frames `(frame - frame_t0) % 4 == 2` (`frame > frame_t0`)
    against cubic/linear spline interpolation of the test embryo's own adjacent observed frames.

    `pred_samples_df` columns: `sample_id, cell_key, t_min, ap, lr, dv` (at held-out frame `t_min`s).
    """
    tdf = test_traj_df.sort_values(["cell", "frame"], kind="mergesort").copy()
    is_ho = (tdf["frame"].to_numpy(dtype=np.int64) > int(frame_t0)) & (
        ((tdf["frame"].to_numpy(dtype=np.int64) - int(frame_t0)) % 4) == 2
    )
    tdf["is_heldout"] = is_ho

    # Pre-center per frame if requested
    if frame == "centered":
        f_cent = tdf.groupby("frame")[["ap", "lr", "dv"]].transform("mean")
        tdf[["ap", "lr", "dv"]] = tdf[["ap", "lr", "dv"]] - f_cent

    # Build spline interpolation on each cell's NON-held-out frames (evaluated at held-out frames strictly inside cell's non-held-out span)
    spline_preds: dict[tuple[int, str], np.ndarray] = {}
    for cell, grp in tdf.groupby("cell", sort=False):
        obs = grp[~grp["is_heldout"]]
        ho = grp[grp["is_heldout"]]
        if ho.empty or len(obs) < 2:
            continue
        t_obs = obs["t_min"].to_numpy(dtype=np.float64)
        xyz_obs = obs[["ap", "lr", "dv"]].to_numpy(dtype=np.float64)
        t_min_obs, t_max_obs = float(t_obs[0]), float(t_obs[-1])

        if len(obs) >= 4:
            cs = CubicSpline(t_obs, xyz_obs, axis=0, bc_type="not-a-knot")
            use_cubic = True
        else:
            cs = None
            use_cubic = False

        for r in ho.itertuples(index=False):
            tq = float(r.t_min)
            if tq < t_min_obs - 1e-9 or tq > t_max_obs + 1e-9:
                continue  # only interpolate strictly between observed adjacent frames
            if use_cubic and cs is not None:
                p = np.asarray(cs(tq), dtype=np.float64)
            else:
                p = np.array([np.interp(tq, t_obs, xyz_obs[:, k]) for k in range(3)], dtype=np.float64)
            spline_preds[(int(r.frame), str(cell))] = p

    ho_df = tdf[tdf["is_heldout"]]
    frame_to_t = ho_df.groupby("frame")["t_min"].first().to_dict()

    # Index generator samples by (round(t_min, 6), sample_id) -> {cell: xyz}
    sample_ids = sorted(pred_samples_df["sample_id"].unique().tolist()) if not pred_samples_df.empty else []
    gen_by_t: dict[float, dict[int, dict[str, np.ndarray]]] = {}
    if not pred_samples_df.empty:
        for (tv, sid), grp in pred_samples_df.groupby(["t_min", "sample_id"], sort=False):
            tk = round(float(tv), 6)
            coords = grp[["ap", "lr", "dv"]].to_numpy(dtype=np.float64)
            gen_by_t.setdefault(tk, {})[int(sid)] = dict(zip(grp["cell_key"].astype(str).tolist(), coords))

    spline_rmses: list[float] = []
    gen_rmses: list[float] = []
    n_frames_eval = 0

    for fr, fgrp in ho_df.groupby("frame", sort=True):
        fr_i = int(fr)
        t_val = float(frame_to_t[fr_i])
        tk = round(t_val, 6)
        true_map = {
            str(r.cell): np.array([r.ap, r.lr, r.dv], dtype=np.float64)
            for r in fgrp.itertuples(index=False)
        }
        # Spline RMSE on cells that have spline interpolation at this held-out frame
        sp_cells = sorted(c for c in true_map if (fr_i, c) in spline_preds)
        if sp_cells:
            y_sp = np.array([true_map[c] for c in sp_cells], dtype=np.float64)
            p_sp = np.array([spline_preds[(fr_i, c)] for c in sp_cells], dtype=np.float64)
            if frame == "centered":
                y_sp = y_sp - y_sp.mean(axis=0, keepdims=True)
                p_sp = p_sp - p_sp.mean(axis=0, keepdims=True)
            spline_rmses.append(float(np.sqrt(np.mean(np.sum((p_sp - y_sp) ** 2, axis=1)))))

        # Generator RMSE across samples on all held-out cells of this frame
        s_map = gen_by_t.get(tk, {})
        if s_map:
            s_dicts = [s_map[sid] for sid in sample_ids if sid in s_map]
            g_rmse, _ = compute_stage_rmse_sample_vs_sample(s_dicts, true_map, frame=frame)
            if np.isfinite(g_rmse):
                gen_rmses.append(g_rmse)
                n_frames_eval += 1

    return {
        "n_heldout_frames_total": int(ho_df["frame"].nunique()),
        "n_heldout_frames_evaluated": int(n_frames_eval),
        "generator_mean_rmse_um": float(np.mean(gen_rmses)) if gen_rmses else float("nan"),
        "spline_mean_rmse_um": float(np.mean(spline_rmses)) if spline_rmses else float("nan"),
        "n_spline_frames": int(len(spline_rmses)),
    }
