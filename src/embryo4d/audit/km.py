"""Kaplan-Meier right-censored cycle length estimation (§2.7 and T7 #1)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from embryo4d.audit.flags import compute_embryo_last_frames, flag_division_events


@dataclass(frozen=True)
class KMResult:
    """Kaplan-Meier survival curve summary."""

    median: float
    n_total: int
    n_events: int
    n_censored: int
    min_survival: float
    curve: tuple[tuple[float, float, int, int], ...]  # (t_event, S(t_event), n_at_risk, n_events_at_t)


def kaplan_meier_median(
    durations: np.ndarray | list[float],
    events: np.ndarray | list[bool] | list[int],
    tol: float = 1e-12,
) -> KMResult:
    """Compute exact Kaplan-Meier survival curve and median survival time.

    Standard product-limit estimator with right censoring:
      - At each distinct event time t_j (sorted ascending),
          n_j = count(T_i >= t_j)   (censored obs tied at t_j remain at risk at t_j)
          d_j = count(T_i == t_j and e_i == 1)
          S(t_j) = prod_{l <= j} (1 - d_l / n_l)
      - Median (R `survival::survfit` convention):
          - If S(t_j) drops strictly below 0.5 at first index j -> median = t_j.
          - If S(t_j) equals 0.5 (within tol):
              * If a subsequent event time t_{j+1} exists -> median = 0.5 * (t_j + t_{j+1}).
              * Else if no observations have T_i > t_j -> median = t_j.
              * Else (censored observations persist past t_j with S remaining 0.5) -> median = t_j
                if max_T == t_j else NaN.
          - If S(t) never reaches <= 0.5 -> median = NaN.
      - Note: with zero censoring, this equals `np.median(durations)` identically for both odd and even n.
    """
    t = np.asarray(durations, dtype=np.float64)
    e = np.asarray(events, dtype=bool)
    if t.shape != e.shape:
        raise ValueError(f"Shape mismatch: durations {t.shape} vs events {e.shape}")
    valid = np.isfinite(t)
    t = t[valid]
    e = e[valid]

    n_total = int(t.size)
    n_events = int(e.sum())
    n_censored = n_total - n_events
    if n_total == 0 or n_events == 0:
        return KMResult(
            median=float("nan"),
            n_total=n_total,
            n_events=n_events,
            n_censored=n_censored,
            min_survival=1.0,
            curve=(),
        )

    # Cluster floating-point near-duplicate event times within `tol` so tied durations
    # (e.g. 13.899999999999999 vs 13.900000000000002 from frame differences) are NEVER double-counted.
    ev_sorted = np.sort(t[e])
    distinct_times: list[float] = []
    grp_start = float(ev_sorted[0])
    grp_vals = [grp_start]
    for val in ev_sorted[1:]:
        vf = float(val)
        if vf - grp_start <= tol:
            grp_vals.append(vf)
        else:
            distinct_times.append(float(np.mean(grp_vals)))
            grp_start = vf
            grp_vals = [vf]
    distinct_times.append(float(np.mean(grp_vals)))

    # Assign each event observation to its unique nearest distinct time (prevents any double-counting)
    dt_arr = np.asarray(distinct_times, dtype=np.float64)
    curve_list: list[tuple[float, float, int, int]] = []
    surv = 1.0
    for idx_j, tj in enumerate(dt_arr):
        lo_bound = -np.inf if idx_j == 0 else 0.5 * (dt_arr[idx_j - 1] + tj)
        hi_bound = np.inf if idx_j == len(dt_arr) - 1 else 0.5 * (tj + dt_arr[idx_j + 1])
        # At risk: T_i >= tj - tol (tied censored observations remain at risk at tj)
        n_risk = int(np.sum(t >= tj - tol))
        # Events strictly assigned to cluster j
        d_j = int(np.sum(e & (t > lo_bound) & (t <= hi_bound)))
        if n_risk > 0 and d_j > 0:
            surv *= 1.0 - (d_j / n_risk)
        curve_list.append((float(tj), float(surv), n_risk, d_j))

    median = float("nan")
    for idx, (tj, sj, _, _) in enumerate(curve_list):
        if sj < 0.5 - tol:
            median = tj
            break
        if abs(sj - 0.5) <= tol:
            if idx + 1 < len(curve_list):
                median = 0.5 * (tj + curve_list[idx + 1][0])
            else:
                # No further events: if no observations exceed tj, median is tj; otherwise undefined (flat at 0.5)
                if float(np.max(t)) <= tj + tol:
                    median = tj
                else:
                    median = float("nan")
            break

    return KMResult(
        median=median,
        n_total=n_total,
        n_events=n_events,
        n_censored=n_censored,
        min_survival=float(surv),
        curve=tuple(curve_list),
    )


def prepare_cell_survival_records(
    cells_df: pd.DataFrame,
    events_df: pd.DataFrame,
    last_frames: dict[str, int],
    dt_min: float = 1.390,
    last_n_frames: int = 2,
    exclude_fate_conflict: bool = False,
    fate_h_map: dict[str, str] | None = None,
    dt_by_embryo: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Attach censoring status and duration to every cell instance with observed birth (`birth_t_min` finite).

    Per §2.6 and §2.7:
    - Confirmed divisions (`end_reason == 'divided'` and NOT `late_unconfirmed`, and not excluded `fate_conflict`):
      event = True, duration = `cycle_min` (= `div_t_min - birth_t_min`).
    - Right-censored (`recording_end`, `no_daughters`, `late_unconfirmed`, or excluded `fate_conflict`):
      event = False, duration = `(end_frame - birth_frame + 0.5) * dt_min`
      (= last observed intact frame time `t_last - birth_t_min`, since `birth_t_min = (birth_frame - 0.5 - frame_t0)*dt_min`).
    A supplied dt_by_embryo replaces the scalar only in the right-censoring formula.
    """
    flagged = flag_division_events(
        events_df,
        last_frames=last_frames,
        fate_h_map=fate_h_map,
        last_n_frames=last_n_frames,
    )
    late_set = set(
        zip(
            flagged.loc[flagged["late_unconfirmed"], "embryo"].astype(str),
            flagged.loc[flagged["late_unconfirmed"], "mother"].astype(str),
        )
    )
    fc_set = (
        set(
            zip(
                flagged.loc[flagged["fate_conflict"], "embryo"].astype(str),
                flagged.loc[flagged["fate_conflict"], "mother"].astype(str),
            )
        )
        if exclude_fate_conflict
        else set()
    )

    df = cells_df.copy()
    df["embryo"] = df["embryo"].astype(str)
    df["cell"] = df["cell"].astype(str)
    df["founder"] = df["founder"].fillna("").astype(str)

    has_birth = df["birth_t_min"].notna().to_numpy()
    keys = list(zip(df["embryo"].tolist(), df["cell"].tolist()))
    is_late = np.array([k in late_set for k in keys], dtype=bool)
    is_fc = np.array([k in fc_set for k in keys], dtype=bool)
    is_div = (df["end_reason"].astype(str) == "divided").to_numpy()

    is_confirmed_event = has_birth & is_div & (~is_late) & (~is_fc) & df["cycle_min"].notna().to_numpy()

    # Conservative right-censoring duration at last confirmed undivided frame:
    # birth_t_min = (birth_frame - 0.5 - frame_t0) * dt_min
    # last_frame_t_min = (end_frame - frame_t0) * dt_min
    # => last_frame_t_min - birth_t_min = (end_frame - birth_frame + 0.5) * dt_min
    censor_dt = float(dt_min)
    if dt_by_embryo is not None:
        censor_dt = np.array([dt_by_embryo[e] for e in df["embryo"]], dtype=np.float64)
    cens_dur = (
        df["end_frame"].to_numpy(dtype=np.float64)
        - df["birth_frame"].to_numpy(dtype=np.float64)
        + 0.5
    ) * censor_dt

    duration = np.where(
        is_confirmed_event,
        df["cycle_min"].to_numpy(dtype=np.float64),
        np.where(has_birth, cens_dur, np.nan),
    )

    censor_type = np.where(
        ~has_birth,
        "left_truncated",
        np.where(
            is_confirmed_event,
            "event",
            np.where(
                is_div & is_late,
                "late_unconfirmed",
                np.where(
                    is_div & is_fc,
                    "fate_conflict_censored",
                    df["end_reason"].astype(str).to_numpy(),
                ),
            ),
        ),
    )

    df["km_observed_birth"] = has_birth
    df["km_event"] = is_confirmed_event
    df["km_duration_min"] = duration
    df["km_censor_type"] = censor_type
    return df


def compute_cycle_km_table(
    cells_df: pd.DataFrame,
    events_df: pd.DataFrame,
    traj_df: pd.DataFrame,
    lineage_ref_df: pd.DataFrame | None = None,
    dt_min: float = 1.390,
    last_n_frames: int = 2,
    exclude_fate_conflict: bool = False,
    fate_h_map: dict[str, str] | None = None,
    dt_by_embryo: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Compute per-cell Kaplan-Meier median cycle table (`data/derived/m1/cycle_km.csv`)."""
    last_frames = compute_embryo_last_frames(traj_df)
    surv_df = prepare_cell_survival_records(
        cells_df=cells_df,
        events_df=events_df,
        last_frames=last_frames,
        dt_min=dt_min,
        last_n_frames=last_n_frames,
        exclude_fate_conflict=exclude_fate_conflict,
        fate_h_map=fate_h_map,
        dt_by_embryo=dt_by_embryo,
    )

    naive_map: dict[str, tuple[float, int]] = {}
    if lineage_ref_df is not None:
        for r in lineage_ref_df.itertuples(index=False):
            naive_map[str(r.cell)] = (
                float(r.cycle_min_median) if pd.notna(r.cycle_min_median) else float("nan"),
                int(r.cycle_min_n),
            )

    rows: list[dict[str, Any]] = []
    for cell, grp in surv_df.groupby("cell", sort=True):
        obs = grp[grp["km_observed_birth"]]
        km = kaplan_meier_median(
            obs["km_duration_min"].to_numpy(dtype=np.float64),
            obs["km_event"].to_numpy(dtype=bool),
        )
        ct = obs["km_censor_type"].value_counts().to_dict()
        # Fallback naive median directly from cells_df if lineage_ref_df not supplied
        if str(cell) in naive_map:
            naive_med, naive_n = naive_map[str(cell)]
        else:
            cyc = grp["cycle_min"].dropna().to_numpy(dtype=np.float64)
            naive_med = float(np.median(cyc)) if len(cyc) > 0 else float("nan")
            naive_n = int(len(cyc))

        diff = (
            float(km.median - naive_med)
            if (np.isfinite(km.median) and np.isfinite(naive_med))
            else float("nan")
        )
        rows.append(
            {
                "cell": str(cell),
                "founder": str(grp["founder"].iloc[0]),
                "generation": int(grp["generation"].iloc[0]),
                "n_present": int(len(grp)),
                "n_observed_birth": int(len(obs)),
                "n_events_confirmed": int(km.n_events),
                "n_censored_total": int(km.n_censored),
                "n_censored_recording_end": int(ct.get("recording_end", 0)),
                "n_censored_late_unconfirmed": int(ct.get("late_unconfirmed", 0)),
                "n_censored_no_daughters": int(ct.get("no_daughters", 0)),
                "n_censored_fate_conflict": int(ct.get("fate_conflict_censored", 0)),
                "km_min_survival": float(km.min_survival),
                "km_median_min": float(km.median),
                "naive_median_min": float(naive_med),
                "naive_n": int(naive_n),
                "diff_km_minus_naive_min": diff,
            }
        )

    out = pd.DataFrame(rows)
    out = out.sort_values(["generation", "founder", "cell"], kind="mergesort").reset_index(drop=True)
    return out


def compute_training_km_cycles(
    cells_df: pd.DataFrame,
    events_df: pd.DataFrame,
    last_frames: dict[str, int],
    dt_min: float = 1.390,
    dt_by_embryo: dict[str, float] | None = None,
) -> tuple[dict[str, float], dict[tuple[str, int], float], dict[str, float], dict[int, float]]:
    """Compute KM median cycle durations strictly from a training split (for L0 and R phase mapping).

    Returns:
      - `cell_km`: {cell: km_median_min} (only finite positive entries)
      - `fg_km`: {(founder, generation): pooled km_median_min}
      - `cell_obs_dur`: {cell: median observed duration (t_last - birth_t) in training}
      - `gen_obs_dur`: {generation: median observed duration in training}
    """
    surv_df = prepare_cell_survival_records(
        cells_df=cells_df,
        events_df=events_df,
        last_frames=last_frames,
        dt_min=dt_min,
        last_n_frames=2,
        dt_by_embryo=dt_by_embryo,
    )
    obs = surv_df[surv_df["km_observed_birth"]].copy()

    cell_km: dict[str, float] = {}
    cell_obs_dur: dict[str, float] = {}
    for cell, grp in obs.groupby("cell", sort=False):
        durs = grp["km_duration_min"].to_numpy(dtype=np.float64)
        evs = grp["km_event"].to_numpy(dtype=bool)
        if len(durs) > 0:
            cell_obs_dur[str(cell)] = float(max(np.median(durs), dt_min))
            km = kaplan_meier_median(durs, evs)
            if np.isfinite(km.median) and km.median > 0.0:
                cell_km[str(cell)] = float(km.median)

    fg_km: dict[tuple[str, int], float] = {}
    for (founder, gen), grp in obs.groupby(["founder", "generation"], sort=False):
        durs = grp["km_duration_min"].to_numpy(dtype=np.float64)
        evs = grp["km_event"].to_numpy(dtype=bool)
        km = kaplan_meier_median(durs, evs)
        if np.isfinite(km.median) and km.median > 0.0:
            fg_km[(str(founder), int(gen))] = float(km.median)

    gen_obs_dur: dict[int, float] = {}
    for gen, grp in obs.groupby("generation", sort=False):
        durs = grp["km_duration_min"].to_numpy(dtype=np.float64)
        if len(durs) > 0:
            gen_obs_dur[int(gen)] = float(max(np.median(durs), dt_min))

    return cell_km, fg_km, cell_obs_dur, gen_obs_dur
