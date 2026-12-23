"""T1: Division-axis stereotypy, localization noise upper bound (`sigma_loc_proxy`), and birth-position RMSD."""

from __future__ import annotations

import itertools
from typing import Any

import numpy as np
import pandas as pd

from embryo4d.audit.flags import compute_embryo_last_frames, flag_division_events
from embryo4d.qc.t8_metrics import NEG_LETTER_FOR_AXIS, POS_LETTER_FOR_AXIS

MAD_TO_STD_GAUSSIAN = 0.6744897501960817  # Phi^{-1}(0.75)
ANGLE_MEDIAN_COEFF = float(2.0 * np.sqrt(np.log(2.0)))  # ~1.6651092223


def directed_sister_vectors_all(events_df: pd.DataFrame) -> np.ndarray:
    """Compute directed sister separation vectors for ALL division events per M1 spec T1:
      - Directional (`ap`/`lr`/`dv`): `p - a`, `r - l`, `d - v`.
      - Non-directional (`none`): `d2 - d1`, where `d1 < d2` alphabetically.
    """
    d1_pos = events_df[["d1_birth_ap", "d1_birth_lr", "d1_birth_dv"]].to_numpy(dtype=np.float64)
    d2_pos = events_df[["d2_birth_ap", "d2_birth_lr", "d2_birth_dv"]].to_numpy(dtype=np.float64)
    vecs = np.empty_like(d1_pos)

    for i, row in enumerate(events_df.itertuples(index=False)):
        axis = str(row.letter_axis)
        d1_name = str(row.daughter_1)
        d2_name = str(row.daughter_2)
        if axis in POS_LETTER_FOR_AXIS:
            pos_ch = POS_LETTER_FOR_AXIS[axis]
            neg_ch = NEG_LETTER_FOR_AXIS[axis]
            c1, c2 = d1_name[-1], d2_name[-1]
            if c1 == pos_ch and c2 == neg_ch:
                vecs[i] = d1_pos[i] - d2_pos[i]
            elif c2 == pos_ch and c1 == neg_ch:
                vecs[i] = d2_pos[i] - d1_pos[i]
            else:
                raise ValueError(f"Unexpected daughter letters for axis {axis}: {d1_name}, {d2_name}")
        else:
            # Non-directional: d2 - d1 with d1, d2 sorted alphabetically
            if d1_name <= d2_name:
                vecs[i] = d2_pos[i] - d1_pos[i]
            else:
                vecs[i] = d1_pos[i] - d2_pos[i]
    return vecs


def compute_sigma_loc_proxy(
    traj_df: pd.DataFrame,
    cells_df: pd.DataFrame,
    min_traj_frames: int = 8,
    trim_ends: int = 2,
    steady_min_gen: int = 7,
) -> dict[str, Any]:
    """Estimate single-axis localization noise upper bound `sigma_loc_proxy` from mid-trajectory 2nd differences.

    Spec v1.0 T1 `[审查新增：细则]`:
      - Single-axis noise proxy: sigma = std(second_diff) / sqrt(6) (plus MAD version).
      - Mid-trajectory only:
          * Skip trajectories with < 8 frames (`len < min_traj_frames`).
          * Remove first 2 frames after birth and last 2 frames before division/end (`trim_ends=2`).
          * Remove `seg_lost == True` frames; require strictly consecutive frame triples `(f-1, f, f+1)`.
      - Stratify by generation, report MAD version, and pool `generation >= 7` as steady-state upper bound.
      - Also reports untrimmed full-trajectory sensitivity for comparison.
    """
    gen_map = {
        (str(r.embryo), str(r.cell)): int(r.generation)
        for r in cells_df[["embryo", "cell", "generation"]].itertuples(index=False)
    }

    def _collect(apply_mid_filter: bool) -> dict[str, Any]:
        by_gen: dict[int, list[np.ndarray]] = {}
        n_traj_total = 0
        n_traj_used = 0
        n_traj_skipped_short = 0
        n_frames_dropped_seg_lost = 0
        n_frames_used_in_triples = 0

        t_sorted = traj_df.sort_values(["embryo", "cell", "frame"], kind="mergesort")
        for (emb, cell), grp in t_sorted.groupby(["embryo", "cell"], sort=False):
            n_traj_total += 1
            n_f = len(grp)
            if apply_mid_filter:
                if n_f < min_traj_frames:
                    n_traj_skipped_short += 1
                    continue
                sub = grp.iloc[trim_ends : n_f - trim_ends]
                lost_mask = sub["seg_lost"].astype(bool).to_numpy()
                n_frames_dropped_seg_lost += int(lost_mask.sum())
                sub = sub.loc[~lost_mask]
            else:
                sub = grp

            if len(sub) < 3:
                continue
            fr = sub["frame"].to_numpy(dtype=np.int64)
            xyz = sub[["ap", "lr", "dv"]].to_numpy(dtype=np.float64)
            consec = (fr[1:-1] - fr[:-2] == 1) & (fr[2:] - fr[1:-1] == 1)
            if not np.any(consec):
                continue
            dd = xyz[2:][consec] - 2.0 * xyz[1:-1][consec] + xyz[:-2][consec]
            n_traj_used += 1
            n_frames_used_in_triples += int(dd.shape[0])
            gen = gen_map[(str(emb), str(cell))]
            by_gen.setdefault(gen, []).append(dd)

        def _stats_from_dd(arr: np.ndarray) -> dict[str, Any]:
            flat = arr.ravel()
            sigma_std = float(np.std(flat, ddof=1) / np.sqrt(6.0))
            med = float(np.median(flat))
            mad = float(np.median(np.abs(flat - med)))
            sigma_mad = float(mad / (MAD_TO_STD_GAUSSIAN * np.sqrt(6.0)))
            per_axis_std = [float(np.std(arr[:, k], ddof=1) / np.sqrt(6.0)) for k in range(3)]
            per_axis_mad = [
                float(np.median(np.abs(arr[:, k] - np.median(arr[:, k]))) / (MAD_TO_STD_GAUSSIAN * np.sqrt(6.0)))
                for k in range(3)
            ]
            return {
                "n_triples": int(arr.shape[0]),
                "n_scalar_diffs": int(flat.size),
                "sigma_loc_proxy_um": sigma_std,
                "sigma_loc_proxy_mad_um": sigma_mad,
                "per_axis_std_um": {"ap": per_axis_std[0], "lr": per_axis_std[1], "dv": per_axis_std[2]},
                "per_axis_mad_um": {"ap": per_axis_mad[0], "lr": per_axis_mad[1], "dv": per_axis_mad[2]},
            }

        gen_summary: dict[int, dict[str, Any]] = {}
        all_chunks: list[np.ndarray] = []
        steady_chunks: list[np.ndarray] = []
        for g in sorted(by_gen.keys()):
            mat = np.vstack(by_gen[g])
            gen_summary[g] = _stats_from_dd(mat)
            all_chunks.append(mat)
            if g >= steady_min_gen:
                steady_chunks.append(mat)

        overall = _stats_from_dd(np.vstack(all_chunks)) if all_chunks else None
        steady = _stats_from_dd(np.vstack(steady_chunks)) if steady_chunks else None

        return {
            "filter_spec": {
                "mid_trajectory_filter": apply_mid_filter,
                "min_traj_frames": int(min_traj_frames) if apply_mid_filter else 3,
                "trim_ends": int(trim_ends) if apply_mid_filter else 0,
                "exclude_seg_lost": bool(apply_mid_filter),
                "require_consecutive_triples": True,
                "steady_min_gen": int(steady_min_gen),
            },
            "n_trajectories_total": n_traj_total,
            "n_trajectories_used": n_traj_used,
            "n_trajectories_skipped_short": n_traj_skipped_short,
            "n_frames_dropped_seg_lost": n_frames_dropped_seg_lost,
            "n_triples_total": n_frames_used_in_triples,
            "by_generation": gen_summary,
            "overall": overall,
            "steady_ge_gen7": steady,
        }

    return {
        "primary_mid_trajectory": _collect(apply_mid_filter=True),
        "sensitivity_all_frames": _collect(apply_mid_filter=False),
    }


def compute_birth_position_rmsd(
    traj_df: pd.DataFrame,
    cells_df: pd.DataFrame,
    min_embryos: int = 10,
) -> pd.DataFrame:
    """Compute inter-embryo birth position RMSD (both centered and fixed) for all cells present in >= min_embryos.

    - Fixed: raw body-axis coordinates `(ap, lr, dv)` at each cell's `birth_frame`.
    - Centered: body-axis coordinates minus the centroid of ALL nuclei present in that embryo at that `birth_frame`.
    - Reports BOTH median pairwise inter-embryo Euclidean distance (consistent with R_s) AND 3D RMS deviation from mean.
    """
    # Precompute per-(embryo, frame) all-nuclei centroid
    frame_cent = traj_df.groupby(["embryo", "frame"], sort=False)[["ap", "lr", "dv"]].mean()
    cent_map = {
        (str(emb), int(fr)): np.array([r.ap, r.lr, r.dv], dtype=np.float64)
        for (emb, fr), r in frame_cent.iterrows()
    }

    # Extract birth-frame position for every (embryo, cell)
    birth_key = cells_df[["embryo", "cell", "birth_frame", "founder", "generation", "birth_axis", "birth_t_min"]].copy()
    birth_key = birth_key.rename(columns={"birth_frame": "frame"})
    merged = birth_key.merge(
        traj_df[["embryo", "cell", "frame", "ap", "lr", "dv"]],
        on=["embryo", "cell", "frame"],
        how="inner",
    )

    fixed_coords = merged[["ap", "lr", "dv"]].to_numpy(dtype=np.float64)
    cents = np.array(
        [cent_map[(str(e), int(f))] for e, f in zip(merged["embryo"], merged["frame"])],
        dtype=np.float64,
    )
    cent_coords = fixed_coords - cents
    merged["c_ap"] = cent_coords[:, 0]
    merged["c_lr"] = cent_coords[:, 1]
    merged["c_dv"] = cent_coords[:, 2]

    rows: list[dict[str, Any]] = []
    for cell, grp in merged.groupby("cell", sort=True):
        n = int(len(grp))
        if n < min_embryos:
            continue
        xf = grp[["ap", "lr", "dv"]].to_numpy(dtype=np.float64)
        xc = grp[["c_ap", "c_lr", "c_dv"]].to_numpy(dtype=np.float64)

        # Pairwise distances (consistent with inter-embryo RMSD definition for single cell)
        pair_f = [float(np.linalg.norm(xf[i] - xf[j])) for i, j in itertools.combinations(range(n), 2)]
        pair_c = [float(np.linalg.norm(xc[i] - xc[j])) for i, j in itertools.combinations(range(n), 2)]

        # 3D RMS deviation from mean (ddof=0 and ddof=1)
        rms_from_mean_f = float(np.sqrt(np.mean(np.sum((xf - xf.mean(axis=0)) ** 2, axis=1))))
        rms_from_mean_c = float(np.sqrt(np.mean(np.sum((xc - xc.mean(axis=0)) ** 2, axis=1))))
        std_from_mean_f = float(np.sqrt(np.sum((xf - xf.mean(axis=0)) ** 2) / (n - 1)))
        std_from_mean_c = float(np.sqrt(np.sum((xc - xc.mean(axis=0)) ** 2) / (n - 1)))

        bt = grp["birth_t_min"].dropna().to_numpy(dtype=np.float64)
        rows.append(
            {
                "cell": str(cell),
                "founder": str(grp["founder"].fillna("").iloc[0]),
                "generation": int(grp["generation"].iloc[0]),
                "birth_axis": str(grp["birth_axis"].iloc[0]),
                "n_embryos": n,
                "median_birth_t_min": float(np.median(bt)) if len(bt) > 0 else float("nan"),
                "birth_pairwise_rmsd_median_centered_um": float(np.median(pair_c)),
                "birth_pairwise_rmsd_median_fixed_um": float(np.median(pair_f)),
                "birth_rms_from_mean_centered_um": rms_from_mean_c,
                "birth_rms_from_mean_fixed_um": rms_from_mean_f,
                "birth_std_from_mean_centered_um": std_from_mean_c,
                "birth_std_from_mean_fixed_um": std_from_mean_f,
            }
        )

    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values(["generation", "founder", "cell"], kind="mergesort").reset_index(drop=True)
    return out


def compute_stereotypy_table(
    events_df: pd.DataFrame,
    cells_df: pd.DataFrame,
    traj_df: pd.DataFrame,
    sigma_steady_um: float,
    min_embryos: int = 10,
    last_n_frames: int = 2,
    exclude_fate_conflict: bool = False,
    fate_h_map: dict[str, str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute T1 division-axis stereotypy table (one row per included mother) and birth-position RMSD table."""
    last_frames = compute_embryo_last_frames(traj_df)
    flagged = flag_division_events(
        events_df,
        last_frames=last_frames,
        fate_h_map=fate_h_map,
        last_n_frames=last_n_frames,
    )
    keep = ~flagged["late_unconfirmed"].to_numpy(dtype=bool)
    if exclude_fate_conflict:
        keep = keep & (~flagged["fate_conflict"].to_numpy(dtype=bool))
    ev = flagged.loc[keep].reset_index(drop=True)

    vecs = directed_sister_vectors_all(ev)
    dists = np.linalg.norm(vecs, axis=1)
    if np.any(dists <= 0.0):
        raise ValueError("Zero-norm sister vector found in division events")
    units = vecs / dists[:, None]

    ev["sis_dist_um"] = dists
    ev["u_ap"] = units[:, 0]
    ev["u_lr"] = units[:, 1]
    ev["u_dv"] = units[:, 2]

    # Map mother metadata from cells_df
    meta = (
        cells_df[["cell", "founder", "generation"]]
        .drop_duplicates(subset=["cell"])
        .set_index("cell")
    )
    birth_df = compute_birth_position_rmsd(traj_df, cells_df, min_embryos=min_embryos)
    birth_idx = birth_df.set_index("cell")

    rows: list[dict[str, Any]] = []
    for mother, grp in ev.groupby("mother", sort=True):
        n = int(len(grp))
        if n < min_embryos:
            continue
        u = grp[["u_ap", "u_lr", "u_dv"]].to_numpy(dtype=np.float64)
        # Orientation tensor T = mean(u u^T)
        t_mat = (u.T @ u) / float(n)
        evals, evecs = np.linalg.eigh(t_mat)
        lambda1 = float(evals[-1])
        v1 = evecs[:, -1]
        mean_u = u.mean(axis=0)
        r_bar = float(np.linalg.norm(mean_u))
        # Orient principal eigenvector to align with mean_u for readability
        if float(np.dot(v1, mean_u)) < 0.0:
            v1 = -v1

        unsigned_disp = float(max(0.0, 1.0 - lambda1))
        dots = np.clip(np.abs(u @ v1), 0.0, 1.0)
        axial_angles_deg = np.degrees(np.arccos(dots))
        med_axial_deg = float(np.median(axial_angles_deg))
        mean_axial_deg = float(np.mean(axial_angles_deg))

        d_med = float(np.median(grp["sis_dist_um"].to_numpy(dtype=np.float64)))
        d_mean = float(np.mean(grp["sis_dist_um"].to_numpy(dtype=np.float64)))

        angle_noise_rms_rad = float(2.0 * sigma_steady_um / d_med)
        angle_noise_med_rad = float(ANGLE_MEDIAN_COEFF * sigma_steady_um / d_med)
        angle_noise_rms_deg = float(np.degrees(angle_noise_rms_rad))
        angle_noise_med_deg = float(np.degrees(angle_noise_med_rad))
        ratio = float(med_axial_deg / angle_noise_med_deg) if angle_noise_med_deg > 0.0 else float("nan")

        founder = str(meta.loc[mother, "founder"]) if mother in meta.index and pd.notna(meta.loc[mother, "founder"]) else ""
        generation = int(meta.loc[mother, "generation"]) if mother in meta.index else -1

        b_row = birth_idx.loc[mother] if mother in birth_idx.index else None
        rows.append(
            {
                "mother": str(mother),
                "founder": founder,
                "generation": generation,
                "letter_axis": str(grp["letter_axis"].iloc[0]),
                "daughter_1": str(grp["daughter_1"].iloc[0]),
                "daughter_2": str(grp["daughter_2"].iloc[0]),
                "n_divisions": n,
                "median_t_div_min": float(grp["t_div_min"].median()),
                "median_sister_dist_um": d_med,
                "mean_sister_dist_um": d_mean,
                "lambda1": lambda1,
                "unsigned_dispersion": unsigned_disp,
                "median_axial_angle_deg": med_axial_deg,
                "mean_axial_angle_deg": mean_axial_deg,
                "r_bar": r_bar,
                "principal_axis_ap": float(v1[0]),
                "principal_axis_lr": float(v1[1]),
                "principal_axis_dv": float(v1[2]),
                "mean_dir_ap": float(mean_u[0]),
                "mean_dir_lr": float(mean_u[1]),
                "mean_dir_dv": float(mean_u[2]),
                "sigma_loc_proxy_steady_um": float(sigma_steady_um),
                "angle_noise_rms_deg": angle_noise_rms_deg,
                "angle_noise_median_deg": angle_noise_med_deg,
                "dispersion_to_noise_ratio": ratio,
                "birth_n_embryos": int(b_row["n_embryos"]) if b_row is not None else 0,
                "birth_rmsd_centered_um": float(b_row["birth_pairwise_rmsd_median_centered_um"]) if b_row is not None else float("nan"),
                "birth_rmsd_fixed_um": float(b_row["birth_pairwise_rmsd_median_fixed_um"]) if b_row is not None else float("nan"),
                "birth_std_centered_um": float(b_row["birth_std_from_mean_centered_um"]) if b_row is not None else float("nan"),
                "birth_std_fixed_um": float(b_row["birth_std_from_mean_fixed_um"]) if b_row is not None else float("nan"),
            }
        )

    stereo_df = pd.DataFrame(rows)
    if not stereo_df.empty:
        stereo_df = stereo_df.sort_values(["generation", "founder", "mother"], kind="mergesort").reset_index(drop=True)
    return stereo_df, birth_df
