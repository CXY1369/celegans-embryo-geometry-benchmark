"""T8: Reproducible computation of all 13 metrics (a-m) under locked M0 spec v1.0 definitions."""

from __future__ import annotations

import itertools
from typing import Any

import numpy as np
import pandas as pd

from embryo4d.registration.body_axes import rotation_angle_deg

AXIS_TO_IDX: dict[str, int] = {"ap": 0, "lr": 1, "dv": 2}
POS_LETTER_FOR_AXIS: dict[str, str] = {"ap": "p", "lr": "r", "dv": "d"}
NEG_LETTER_FOR_AXIS: dict[str, str] = {"ap": "a", "lr": "l", "dv": "v"}
TIME_TIE_TOL_MIN = 1e-9


def positive_sister_vectors(events_df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """Extract directional division events and their positive sister vectors `v`:
      - a/p: p - a
      - l/r: r - l
      - d/v: d - v   (NOTE: NOT d2 - d1 because alphabetically d < v!)
    """
    dir_df = events_df[events_df["letter_axis"].isin(["ap", "lr", "dv"])].copy().reset_index(drop=True)
    d1_pos = dir_df[["d1_birth_ap", "d1_birth_lr", "d1_birth_dv"]].to_numpy(dtype=np.float64)
    d2_pos = dir_df[["d2_birth_ap", "d2_birth_lr", "d2_birth_dv"]].to_numpy(dtype=np.float64)

    vecs = np.empty_like(d1_pos)
    for i, row in enumerate(dir_df.itertuples(index=False)):
        axis = str(row.letter_axis)
        c1 = str(row.daughter_1)[-1]
        c2 = str(row.daughter_2)[-1]
        pos_ch = POS_LETTER_FOR_AXIS[axis]
        neg_ch = NEG_LETTER_FOR_AXIS[axis]
        if c1 == pos_ch and c2 == neg_ch:
            vecs[i] = d1_pos[i] - d2_pos[i]
        elif c2 == pos_ch and c1 == neg_ch:
            vecs[i] = d2_pos[i] - d1_pos[i]
        else:
            raise ValueError(
                f"Unexpected daughter letters for axis {axis}: {row.daughter_1}, {row.daughter_2}"
            )
    return dir_df, vecs


def compute_efh_from_vectors(dir_df: pd.DataFrame, vecs: np.ndarray) -> dict[str, Any]:
    """Compute T8 metrics e, f, h (primary unsigned 0-90 deg and secondary signed 0-180 deg)."""
    norms = np.linalg.norm(vecs, axis=1)
    valid = norms > 0.0
    if not np.all(valid):
        raise ValueError(f"Found {int(np.sum(~valid))} zero-norm sister vectors")
    v_hat = vecs / norms[:, None]

    axes = dir_df["letter_axis"].astype(str).to_numpy()
    axis_idx = np.array([AXIS_TO_IDX[a] for a in axes], dtype=np.int64)
    rows = np.arange(len(dir_df))

    comp = vecs[rows, axis_idx]
    comp_hat = v_hat[rows, axis_idx]
    abs_vecs = np.abs(vecs)

    # e: component along letter_axis strictly > 0 (== 0 counts as False)
    e_ok = comp > 0.0

    # f: |v_k| strictly greater than both other components (ties count as False)
    other_max = np.empty(len(dir_df), dtype=np.float64)
    for i in range(len(dir_df)):
        k = axis_idx[i]
        other_max[i] = max(abs_vecs[i, (k + 1) % 3], abs_vecs[i, (k + 2) % 3])
    f_ok = abs_vecs[rows, axis_idx] > other_max

    # h: primary unsigned folded angle arccos(|v_hat_k|) > 45 deg; secondary signed arccos(v_hat_k) > 45 deg
    angle_unsigned_deg = np.degrees(np.arccos(np.clip(np.abs(comp_hat), 0.0, 1.0)))
    angle_signed_deg = np.degrees(np.arccos(np.clip(comp_hat, -1.0, 1.0)))
    h_unsigned_gt45 = angle_unsigned_deg > 45.0
    h_signed_gt45 = angle_signed_deg > 45.0

    def _summarize(mask: np.ndarray) -> dict[str, Any]:
        n = int(np.sum(mask))
        if n == 0:
            return {"n": 0, "e": None, "f": None, "h_unsigned_gt45": None, "h_signed_gt45": None}
        return {
            "n": n,
            "e": float(np.mean(e_ok[mask])),
            "f": float(np.mean(f_ok[mask])),
            "h_unsigned_gt45": float(np.mean(h_unsigned_gt45[mask])),
            "h_signed_gt45": float(np.mean(h_signed_gt45[mask])),
            "median_angle_unsigned_deg": float(np.median(angle_unsigned_deg[mask])),
            "median_angle_signed_deg": float(np.median(angle_signed_deg[mask])),
        }

    all_mask = np.ones(len(dir_df), dtype=bool)
    by_axis = {ax: _summarize(axes == ax) for ax in ("ap", "lr", "dv")}
    return {
        "overall": _summarize(all_mask),
        "by_axis": by_axis,
        "_per_event": {
            "e_ok": e_ok,
            "f_ok": f_ok,
            "angle_unsigned_deg": angle_unsigned_deg,
            "angle_signed_deg": angle_signed_deg,
        },
    }


def compute_metric_a(events_df: pd.DataFrame) -> dict[str, Any]:
    """T8(a): Daughter birth distance from mother end position."""
    m = events_df[["mother_end_ap", "mother_end_lr", "mother_end_dv"]].to_numpy(dtype=np.float64)
    d1 = events_df[["d1_birth_ap", "d1_birth_lr", "d1_birth_dv"]].to_numpy(dtype=np.float64)
    d2 = events_df[["d2_birth_ap", "d2_birth_lr", "d2_birth_dv"]].to_numpy(dtype=np.float64)
    avg_dist = 0.5 * (np.linalg.norm(d1 - m, axis=1) + np.linalg.norm(d2 - m, axis=1))

    tmp = pd.DataFrame({"embryo": events_df["embryo"].to_numpy(), "dist": avg_dist})
    emb_medians = tmp.groupby("embryo")["dist"].median()
    return {
        "n_events": int(len(avg_dist)),
        "median_um": float(np.median(avg_dist)),
        "mean_um": float(np.mean(avg_dist)),
        "embryo_median_mean_um": float(emb_medians.mean()),
        "embryo_median_sd_um": float(emb_medians.std(ddof=1)) if len(emb_medians) > 1 else 0.0,
    }


def compute_metric_b(traj_df: pd.DataFrame, cells_df: pd.DataFrame) -> dict[str, Any]:
    """T8(b): Straight-line (chord) migration distance within one cell cycle."""
    # Get first and last body-axis positions per (embryo, cell)
    t_sorted = traj_df.sort_values(["embryo", "cell", "frame"], kind="mergesort")
    grouped = t_sorted.groupby(["embryo", "cell"], sort=False)
    first_pos = grouped[["ap", "lr", "dv"]].first()
    last_pos = grouped[["ap", "lr", "dv"]].last()
    n_frames = grouped["frame"].size()

    chords = np.linalg.norm(
        last_pos.to_numpy(dtype=np.float64) - first_pos.to_numpy(dtype=np.float64), axis=1
    )
    chord_df = pd.DataFrame(
        {"chord_um": chords, "n_frames": n_frames.to_numpy(dtype=np.int64)},
        index=first_pos.index,
    )
    merged = cells_df.set_index(["embryo", "cell"]).join(chord_df, how="left")

    complete = merged[merged["cycle_min"].notna()]
    ge2 = merged[merged["n_frames"] >= 2]
    all_cells = merged

    return {
        "complete_cycles": {
            "n_cells": int(len(complete)),
            "median_um": float(complete["chord_um"].median()),
            "mean_um": float(complete["chord_um"].mean()),
            "max_um": float(complete["chord_um"].max()),
        },
        "all_ge2_frames": {
            "n_cells": int(len(ge2)),
            "median_um": float(ge2["chord_um"].median()),
            "mean_um": float(ge2["chord_um"].mean()),
            "max_um": float(ge2["chord_um"].max()),
        },
        "all_cells_including_1frame": {
            "n_cells": int(len(all_cells)),
            "median_um": float(all_cells["chord_um"].median()),
            "max_um": float(all_cells["chord_um"].max()),
        },
    }


def compute_metric_c(
    traj_df: pd.DataFrame,
    step_min: float = 10.0,
    tol_min: float = 0.7,
    min_embryos: int = 10,
) -> list[dict[str, Any]]:
    """T8(c): Inter-embryo pairwise RMSD every 10 min (tol 0.7 min, >=10 embryos, no interpolation).

    Primary: fixed body-axis origin.
    Secondary: subtract per-frame centroid of all nuclei in that embryo before RMSD.
    """
    embryos = sorted(traj_df["embryo"].unique().tolist())
    # Pre-index per embryo: frame -> t_min, and frame -> (cells_dict, all_nuclei_centroid)
    emb_frame_times: dict[str, pd.Series] = {}
    emb_frame_data: dict[str, dict[int, tuple[dict[str, np.ndarray], np.ndarray]]] = {}

    for emb, e_df in traj_df.groupby("embryo", sort=True):
        emb_frame_times[str(emb)] = e_df.groupby("frame")["t_min"].first()
        fmap: dict[int, tuple[dict[str, np.ndarray], np.ndarray]] = {}
        for f, f_df in e_df.groupby("frame", sort=True):
            coords = f_df[["ap", "lr", "dv"]].to_numpy(dtype=np.float64)
            centroid = coords.mean(axis=0)
            cdict = dict(zip(f_df["cell"].astype(str).tolist(), coords))
            fmap[int(f)] = (cdict, centroid)
        emb_frame_data[str(emb)] = fmap

    max_t = float(traj_df["t_min"].max())
    results: list[dict[str, Any]] = []
    t_target = 0.0
    while t_target <= max_t + tol_min:
        attending: list[tuple[str, int]] = []
        for emb in embryos:
            ft = emb_frame_times[emb]
            diffs = (ft - t_target).abs()
            best_f = int(diffs.idxmin())
            if float(diffs.loc[best_f]) <= tol_min:
                attending.append((emb, best_f))

        if len(attending) < min_embryos:
            break

        # Intersection of cell names across all attending embryos
        shared_cells: set[str] | None = None
        for emb, f in attending:
            cset = set(emb_frame_data[emb][f][0].keys())
            shared_cells = cset if shared_cells is None else (shared_cells & cset)
        shared_list = sorted(shared_cells or set())

        if not shared_list:
            results.append(
                {
                    "t_target_min": float(t_target),
                    "n_embryos": len(attending),
                    "n_cells": 0,
                    "n_pairs": 0,
                    "median_rmsd_fixed_um": None,
                    "median_rmsd_centered_um": None,
                }
            )
            t_target += step_min
            continue

        # Assemble (n_attending, n_cells, 3) arrays
        pos_fixed = np.empty((len(attending), len(shared_list), 3), dtype=np.float64)
        pos_centered = np.empty_like(pos_fixed)
        for i, (emb, f) in enumerate(attending):
            cdict, all_cent = emb_frame_data[emb][f]
            arr = np.array([cdict[c] for c in shared_list], dtype=np.float64)
            pos_fixed[i] = arr
            pos_centered[i] = arr - all_cent

        pair_fixed: list[float] = []
        pair_cent: list[float] = []
        for i, j in itertools.combinations(range(len(attending)), 2):
            diff_f = pos_fixed[i] - pos_fixed[j]
            diff_c = pos_centered[i] - pos_centered[j]
            pair_fixed.append(float(np.sqrt(np.mean(np.sum(diff_f ** 2, axis=1)))))
            pair_cent.append(float(np.sqrt(np.mean(np.sum(diff_c ** 2, axis=1)))))

        results.append(
            {
                "t_target_min": float(t_target),
                "n_embryos": len(attending),
                "n_cells": len(shared_list),
                "n_pairs": len(pair_fixed),
                "median_rmsd_fixed_um": float(np.median(pair_fixed)),
                "median_rmsd_centered_um": float(np.median(pair_cent)),
            }
        )
        t_target += step_min

    return results


def compute_metric_d(
    events_df: pd.DataFrame,
    rotations_by_embryo: dict[str, np.ndarray],
    min_embryos: int = 10,
) -> dict[str, Any]:
    """T8(d): Directional consistency ||mean(unit_vec)|| across embryos (>=10 embryos).

    Primary: mother_end -> daughter_birth unit vectors, before (post-T3 SegCell) vs after (T4 body).
    Secondary: sister separation unit vectors, before vs after.
    """
    m_to_d_after: dict[str, list[np.ndarray]] = {}
    m_to_d_before: dict[str, list[np.ndarray]] = {}
    sis_after: dict[str, list[np.ndarray]] = {}
    sis_before: dict[str, list[np.ndarray]] = {}

    for row in events_df.itertuples(index=False):
        emb = str(row.embryo)
        rot = rotations_by_embryo[emb]  # maps SegCell -> Body: p_body = (p_seg - origin) @ rot.T
        # Therefore delta_seg = delta_body @ rot (exact inverse of T4 pure rotation)
        m_pos = np.array([row.mother_end_ap, row.mother_end_lr, row.mother_end_dv], dtype=np.float64)
        d1_pos = np.array([row.d1_birth_ap, row.d1_birth_lr, row.d1_birth_dv], dtype=np.float64)
        d2_pos = np.array([row.d2_birth_ap, row.d2_birth_lr, row.d2_birth_dv], dtype=np.float64)

        for d_name, d_pos in ((str(row.daughter_1), d1_pos), (str(row.daughter_2), d2_pos)):
            vb = d_pos - m_pos
            nb = float(np.linalg.norm(vb))
            if nb > 0.0:
                ub = vb / nb
                us = ub @ rot  # unit vector in post-T3 pre-rotation SegCell coords
                m_to_d_after.setdefault(d_name, []).append(ub)
                m_to_d_before.setdefault(d_name, []).append(us)

        # Sister vector (consistent ordering per mother: d2 - d1; norm of mean is invariant to global sign)
        svb = d2_pos - d1_pos
        snb = float(np.linalg.norm(svb))
        if snb > 0.0:
            sub = svb / snb
            sus = sub @ rot
            sis_after.setdefault(str(row.mother), []).append(sub)
            sis_before.setdefault(str(row.mother), []).append(sus)

    def _agg(vec_map: dict[str, list[np.ndarray]]) -> dict[str, Any]:
        lengths = [
            float(np.linalg.norm(np.mean(vs, axis=0)))
            for vs in vec_map.values()
            if len(vs) >= min_embryos
        ]
        return {
            "n_items": len(lengths),
            "median": float(np.median(lengths)) if lengths else None,
            "mean": float(np.mean(lengths)) if lengths else None,
        }

    return {
        "mother_to_daughter_before_alignment": _agg(m_to_d_before),
        "mother_to_daughter_after_alignment": _agg(m_to_d_after),
        "sister_vector_before_alignment": _agg(sis_before),
        "sister_vector_after_alignment": _agg(sis_after),
    }


def compute_metrics_efghi(
    events_df: pd.DataFrame,
    min_embryos_g: int = 10,
    min_ap_i: int = 20,
    min_lr_i: int = 5,
    min_dv_i: int = 5,
) -> dict[str, Any]:
    """T8(e, f, g, h, i): Direction-letter agreement, dominance, exception list, obliqueness, and R_sis sensitivity."""
    dir_df, vecs = positive_sister_vectors(events_df)
    efh_t4 = compute_efh_from_vectors(dir_df, vecs)
    pe = efh_t4.pop("_per_event")

    # T8(g): exception mothers (>=10 embryos, e < 0.5 or f < 0.5)
    ev_diag = pd.DataFrame(
        {
            "mother": dir_df["mother"].astype(str),
            "axis": dir_df["letter_axis"].astype(str),
            "e_ok": pe["e_ok"],
            "f_ok": pe["f_ok"],
            "angle_unsigned_deg": pe["angle_unsigned_deg"],
            "angle_signed_deg": pe["angle_signed_deg"],
        }
    )
    exceptions: list[dict[str, Any]] = []
    for mother, grp in ev_diag.groupby("mother", sort=True):
        n_emb = int(len(grp))
        if n_emb < min_embryos_g:
            continue
        e_val = float(grp["e_ok"].mean())
        f_val = float(grp["f_ok"].mean())
        if e_val < 0.5 or f_val < 0.5:
            exceptions.append(
                {
                    "mother": str(mother),
                    "n_embryos": n_emb,
                    "axis": str(grp["axis"].iloc[0]),
                    "e": e_val,
                    "f": f_val,
                    "median_angle_unsigned_deg": float(grp["angle_unsigned_deg"].median()),
                    "median_angle_signed_deg": float(grp["angle_signed_deg"].median()),
                }
            )
    exceptions.sort(key=lambda r: (r["e"], r["f"], r["mother"]))

    # T8(i): per-embryo sister-vector frame R_sis = nearest SO(3) to M = [m_ap; m_lr; m_dv]
    norms = np.linalg.norm(vecs, axis=1)
    v_hat = vecs / norms[:, None]
    included_indices: list[int] = []
    rotated_vecs_list: list[np.ndarray] = []
    per_embryo_r_sis: list[dict[str, Any]] = []
    skipped_embryos: list[dict[str, Any]] = []

    for emb, grp in dir_df.groupby("embryo", sort=True):
        idx = grp.index.to_numpy()
        ax = grp["letter_axis"].astype(str).to_numpy()
        m_ap_idx = idx[ax == "ap"]
        m_lr_idx = idx[ax == "lr"]
        m_dv_idx = idx[ax == "dv"]

        if len(m_ap_idx) < min_ap_i or len(m_lr_idx) < min_lr_i or len(m_dv_idx) < min_dv_i:
            skipped_embryos.append(
                {
                    "embryo": str(emb),
                    "n_ap": int(len(m_ap_idx)),
                    "n_lr": int(len(m_lr_idx)),
                    "n_dv": int(len(m_dv_idx)),
                }
            )
            continue

        m_mat = np.vstack(
            [
                v_hat[m_ap_idx].mean(axis=0),
                v_hat[m_lr_idx].mean(axis=0),
                v_hat[m_dv_idx].mean(axis=0),
            ]
        )
        u, _, vt = np.linalg.svd(m_mat)
        det_uvt = float(np.linalg.det(u @ vt))
        r_sis = u @ np.diag([1.0, 1.0, 1.0 if det_uvt >= 0.0 else -1.0]) @ vt
        angle_deg = rotation_angle_deg(r_sis)

        per_embryo_r_sis.append(
            {
                "embryo": str(emb),
                "n_ap": int(len(m_ap_idx)),
                "n_lr": int(len(m_lr_idx)),
                "n_dv": int(len(m_dv_idx)),
                "angle_to_identity_deg": angle_deg,
                "det": float(np.linalg.det(r_sis)),
            }
        )
        included_indices.extend(idx.tolist())
        rotated_vecs_list.append(vecs[idx] @ r_sis.T)

    if included_indices:
        inc_df = dir_df.iloc[included_indices].reset_index(drop=True)
        inc_vecs_t4 = vecs[included_indices]
        inc_vecs_sis = np.vstack(rotated_vecs_list)
        efh_sis = compute_efh_from_vectors(inc_df, inc_vecs_sis)
        efh_sis.pop("_per_event")
        efh_t4_same_subset = compute_efh_from_vectors(inc_df, inc_vecs_t4)
        efh_t4_same_subset.pop("_per_event")
        angles = [r["angle_to_identity_deg"] for r in per_embryo_r_sis]
        angle_summary = {
            "median_deg": float(np.median(angles)),
            "mean_deg": float(np.mean(angles)),
            "min_deg": float(np.min(angles)),
            "max_deg": float(np.max(angles)),
        }
    else:
        efh_sis = None
        efh_t4_same_subset = None
        angle_summary = None

    return {
        "efh_t4": efh_t4,
        "g_exceptions": exceptions,
        "i_sensitivity": {
            "note": "R_sis is estimated from the evaluated divisions themselves, so its e/f/h metrics are optimistic.",
            "n_embryos_included": len(per_embryo_r_sis),
            "skipped_embryos": skipped_embryos,
            "angle_to_identity_summary": angle_summary,
            "per_embryo": per_embryo_r_sis,
            "efh_r_sis": efh_sis,
            "efh_t4_on_included_embryos": efh_t4_same_subset,
        },
    }


def compute_metrics_jk(cells_df: pd.DataFrame, events_df: pd.DataFrame) -> dict[str, Any]:
    """T8(j, k): Global embryo tempo variance share (PC1) and sister cycle correlation (k1 & k2)."""
    embryos = sorted(cells_df["embryo"].unique().tolist())
    n_emb = len(embryos)

    comp = cells_df[cells_df["cycle_min"].notna()]
    pivot = comp.pivot(index="embryo", columns="cell", values="cycle_min").loc[embryos]
    shared_pivot = pivot.dropna(axis=1, how="any")
    shared_cells = list(shared_pivot.columns)
    x_lin = shared_pivot.to_numpy(dtype=np.float64)
    x_log = np.log(x_lin)

    def _pc1_var_share(mat: np.ndarray) -> float:
        xc = mat - mat.mean(axis=0, keepdims=True)
        s = np.linalg.svd(xc, compute_uv=False)
        return float((s[0] ** 2) / np.sum(s ** 2))

    j_linear = _pc1_var_share(x_lin)
    j_log = _pc1_var_share(x_log)

    # Identify unique unordered sister pairs where both sisters are in shared_cells
    shared_set = set(shared_cells)
    col_idx = {c: i for i, c in enumerate(shared_cells)}
    sister_pairs_set: set[tuple[str, str]] = set()
    for row in events_df[["daughter_1", "daughter_2"]].drop_duplicates().itertuples(index=False):
        d1, d2 = str(row.daughter_1), str(row.daughter_2)
        if d1 in shared_set and d2 in shared_set:
            sister_pairs_set.add(tuple(sorted((d1, d2))))
    sister_pairs = sorted(sister_pairs_set)

    def _sister_corrs(mat: np.ndarray, double_center: bool) -> dict[str, Any]:
        xc = mat - mat.mean(axis=0, keepdims=True)
        if double_center:
            xc = xc - xc.mean(axis=1, keepdims=True)
        rs: list[float] = []
        for c1, c2 in sister_pairs:
            v1 = xc[:, col_idx[c1]]
            v2 = xc[:, col_idx[c2]]
            if np.std(v1) > 0.0 and np.std(v2) > 0.0:
                rs.append(float(np.corrcoef(v1, v2)[0, 1]))
        return {
            "n_pairs": len(rs),
            "median_r": float(np.median(rs)) if rs else None,
            "mean_r": float(np.mean(rs)) if rs else None,
            "q25_r": float(np.percentile(rs, 25)) if rs else None,
            "q75_r": float(np.percentile(rs, 75)) if rs else None,
        }

    return {
        "n_embryos": n_emb,
        "n_shared_complete_cells": len(shared_cells),
        "j_linear_pc1_var_share": j_linear,
        "j_log_pc1_var_share": j_log,
        "k1_col_centered_linear": _sister_corrs(x_lin, double_center=False),
        "k2_double_centered_linear": _sister_corrs(x_lin, double_center=True),
        "k1_col_centered_log": _sister_corrs(x_log, double_center=False),
        "k2_double_centered_log": _sister_corrs(x_log, double_center=True),
    }


def compute_metrics_lm(cells_df: pd.DataFrame) -> dict[str, Any]:
    """T8(l, m): Adjacent division order swaps and stable-order pair fraction across all 17 embryos."""
    embryos = sorted(cells_df["embryo"].unique().tolist())
    div = cells_df[cells_df["div_t_min"].notna()]
    pivot = div.pivot(index="embryo", columns="cell", values="div_t_min").loc[embryos]
    shared = pivot.dropna(axis=1, how="any")

    # Sort shared mothers ascending by (median div_t_min, mean div_t_min, mother_name)
    mothers = list(shared.columns)
    mothers_sorted = sorted(
        mothers,
        key=lambda m: (float(shared[m].median()), float(shared[m].mean()), str(m)),
    )
    mat = shared[mothers_sorted].to_numpy(dtype=np.float64)  # (17, M)
    n_mothers = len(mothers_sorted)

    # Metric l: adjacent pairs in sorted order
    n_adj = n_mothers - 1
    swaps_strict = 0
    swaps_or_tie = 0
    for i in range(n_adj):
        diff = mat[:, i] - mat[:, i + 1]  # positive means m_i divided strictly AFTER m_{i+1}
        if np.any(diff > TIME_TIE_TOL_MIN):
            swaps_strict += 1
        if np.any(diff >= -TIME_TIE_TOL_MIN):
            swaps_or_tie += 1

    # Metric m: all unordered pairs (i < j)
    n_pairs = n_mothers * (n_mothers - 1) // 2
    stable_strict = 0
    stable_allow_ties = 0
    all_tied = 0
    for i in range(n_mothers):
        diffs = mat[:, i : i + 1] - mat[:, i + 1 :]  # (17, M - i - 1)
        all_gt = np.all(diffs > TIME_TIE_TOL_MIN, axis=0)
        all_lt = np.all(diffs < -TIME_TIE_TOL_MIN, axis=0)
        all_ge = np.all(diffs >= -TIME_TIE_TOL_MIN, axis=0)
        all_le = np.all(diffs <= TIME_TIE_TOL_MIN, axis=0)
        stable_strict += int(np.sum(all_gt | all_lt))
        stable_allow_ties += int(np.sum(all_ge | all_le))
        all_tied += int(np.sum(all_ge & all_le))

    return {
        "n_shared_mothers": n_mothers,
        "l_n_adjacent_pairs": n_adj,
        "l_swaps_strict_count": swaps_strict,
        "l_swaps_strict_frac": float(swaps_strict / n_adj) if n_adj > 0 else None,
        "l_swaps_or_tie_count": swaps_or_tie,
        "l_swaps_or_tie_frac": float(swaps_or_tie / n_adj) if n_adj > 0 else None,
        "m_n_total_pairs": n_pairs,
        "m_stable_strict_count": stable_strict,
        "m_stable_strict_frac": float(stable_strict / n_pairs) if n_pairs > 0 else None,
        "m_stable_allow_ties_count": stable_allow_ties,
        "m_stable_allow_ties_frac": float(stable_allow_ties / n_pairs) if n_pairs > 0 else None,
        "m_all_tied_pairs": all_tied,
    }


def compute_all_t8_metrics(
    traj_df: pd.DataFrame,
    cells_df: pd.DataFrame,
    events_df: pd.DataFrame,
    rotations_by_embryo: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Run all 13 T8 metrics (a-m) and return a structured dictionary."""
    efghi = compute_metrics_efghi(events_df)
    jk = compute_metrics_jk(cells_df, events_df)
    lm = compute_metrics_lm(cells_df)
    return {
        "a": compute_metric_a(events_df),
        "b": compute_metric_b(traj_df, cells_df),
        "c": compute_metric_c(traj_df),
        "d": compute_metric_d(events_df, rotations_by_embryo),
        "e_f_h": efghi["efh_t4"],
        "g": efghi["g_exceptions"],
        "i": efghi["i_sensitivity"],
        "j_k": jk,
        "l_m": lm,
    }
