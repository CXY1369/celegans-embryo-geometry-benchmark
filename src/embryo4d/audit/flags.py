"""Record flagging (§2.6) and M0 legacy issue T7 checks (late_unconfirmed, fate_conflict, QC anomalies, lag vs Death)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def compute_embryo_last_frames(traj_df: pd.DataFrame) -> dict[str, int]:
    """Return {embryo: max_recorded_frame} from trajectories."""
    return {
        str(emb): int(fmax)
        for emb, fmax in traj_df.groupby("embryo", sort=True)["frame"].max().items()
    }


def flag_division_events(
    events_df: pd.DataFrame,
    last_frames: dict[str, int],
    fate_h_map: dict[str, str] | None = None,
    last_n_frames: int = 2,
) -> pd.DataFrame:
    """Annotate `events_df` with `last_frame`, `late_unconfirmed`, `late_unconfirmed_3f`, and `fate_conflict`.

    Per M1 spec v1.0 §2.6:
    - `late_unconfirmed` (primary, last_n_frames=2): `birth_frame >= last_frame - 1`
      (equivalently `mother_end_frame >= last_frame - 2` since all 7,052 divisions have birth_frame = mother_end_frame + 1).
    - Sensitivity `late_unconfirmed_3f`: `birth_frame >= last_frame - 2`.
    - `fate_conflict`: `fate_H(mother) == "Death"` AND NOT `late_unconfirmed` (primary 2-frame rule).
    """
    out = events_df.copy()
    out["last_frame"] = out["embryo"].astype(str).map(last_frames).astype(np.int64)
    bf = out["birth_frame"].to_numpy(dtype=np.int64)
    lf = out["last_frame"].to_numpy(dtype=np.int64)

    late_primary = bf >= (lf - 1)
    late_custom = bf >= (lf - (int(last_n_frames) - 1))
    late_3f = bf >= (lf - 2)

    out["late_unconfirmed"] = late_custom
    out["late_unconfirmed_2f"] = late_primary
    out["late_unconfirmed_3f"] = late_3f

    if fate_h_map is not None:
        is_death_mother = out["mother"].astype(str).map(lambda c: fate_h_map.get(c, "") == "Death").to_numpy()
        out["mother_is_death_h"] = is_death_mother
        out["fate_conflict"] = is_death_mother & (~late_primary)
    else:
        out["mother_is_death_h"] = False
        out["fate_conflict"] = False

    return out


def find_qc_anomalies(cells_df: pd.DataFrame, min_cycle_min: float = 5.0) -> pd.DataFrame:
    """List cells with anomalously short observed cycle lengths (default < 5.0 min, e.g., 2 frames = 2.78 min)."""
    mask = cells_df["cycle_min"].notna() & (cells_df["cycle_min"].astype(np.float64) < float(min_cycle_min))
    return (
        cells_df.loc[mask]
        .sort_values(["cycle_min", "embryo", "cell"], kind="mergesort")
        .reset_index(drop=True)
    )


def analyze_t7_flags_and_n_divided(
    events_df: pd.DataFrame,
    cells_df: pd.DataFrame,
    traj_df: pd.DataFrame,
    lineage_ref_df: pd.DataFrame,
    fate_h_map: dict[str, str],
) -> dict[str, Any]:
    """Summarize §2.6 flags and quantify their impact on T10 `lineage_reference.csv` `n_divided`."""
    last_frames = compute_embryo_last_frames(traj_df)
    flagged = flag_division_events(events_df, last_frames=last_frames, fate_h_map=fate_h_map, last_n_frames=2)

    lu2 = flagged[flagged["late_unconfirmed_2f"]].copy()
    lu3 = flagged[flagged["late_unconfirmed_3f"]].copy()
    fc = flagged[flagged["fate_conflict"]].copy()
    death_all = flagged[flagged["mother_is_death_h"]].copy()
    qc_short = find_qc_anomalies(cells_df, min_cycle_min=5.0)

    # Verify birth_frame == mother_end_frame + 1 equivalence
    eq_count = int((flagged["birth_frame"] == flagged["mother_end_frame"] + 1).sum())
    lu2_by_emb = lu2.groupby("embryo", sort=True).size().to_dict()
    lu3_by_emb = lu3.groupby("embryo", sort=True).size().to_dict()

    # Check impact on T10 n_divided per unique cell name
    orig_ndiv = lineage_ref_df.set_index("cell")["n_divided"].to_dict()
    lu2_counts = lu2.groupby("mother").size().to_dict()
    lu3_counts = lu3.groupby("mother").size().to_dict()
    fc_counts = fc.groupby("mother").size().to_dict()

    affected_lu2: list[dict[str, Any]] = []
    for cell, n_drop in sorted(lu2_counts.items()):
        old_n = int(orig_ndiv.get(cell, 0))
        new_n = old_n - int(n_drop)
        affected_lu2.append(
            {
                "cell": str(cell),
                "n_divided_orig": old_n,
                "n_late_unconfirmed_2f": int(n_drop),
                "n_divided_after_2f": new_n,
                "dropped_to_zero": new_n == 0,
            }
        )

    affected_lu3_zero = sum(
        1 for cell, n_drop in lu3_counts.items() if int(orig_ndiv.get(cell, 0)) - int(n_drop) == 0
    )

    # Check whether any flagged/QC record occurs at or before 200 min
    max_s_min = 200.0
    lu2_le_200 = int((lu2["t_div_min"] <= max_s_min).sum())
    lu3_le_200 = int((lu3["t_div_min"] <= max_s_min).sum())
    fc_le_200 = int((fc["t_div_min"] <= max_s_min).sum())
    qc_le_200 = int((qc_short["div_t_min"] <= max_s_min).sum()) if not qc_short.empty else 0

    return {
        "n_events_total": int(len(flagged)),
        "birth_eq_mother_end_plus_1_count": eq_count,
        "late_unconfirmed_2f": {
            "count": int(len(lu2)),
            "per_embryo": {str(k): int(v) for k, v in lu2_by_emb.items()},
            "min_per_embryo": int(min(lu2_by_emb.values())) if lu2_by_emb else 0,
            "max_per_embryo": int(max(lu2_by_emb.values())) if lu2_by_emb else 0,
            "min_t_div_min": float(lu2["t_div_min"].min()) if not lu2.empty else None,
            "n_t_div_le_200": lu2_le_200,
            "n_unique_mothers_affected": len(affected_lu2),
            "n_mothers_dropped_to_zero_ndiv": int(sum(1 for r in affected_lu2 if r["dropped_to_zero"])),
            "records": lu2[
                ["embryo", "mother", "daughter_1", "daughter_2", "mother_end_frame", "birth_frame", "last_frame", "t_div_min"]
            ].to_dict(orient="records"),
        },
        "late_unconfirmed_3f": {
            "count": int(len(lu3)),
            "per_embryo": {str(k): int(v) for k, v in lu3_by_emb.items()},
            "min_t_div_min": float(lu3["t_div_min"].min()) if not lu3.empty else None,
            "n_t_div_le_200": lu3_le_200,
            "n_unique_mothers_affected": len(lu3_counts),
            "n_mothers_dropped_to_zero_ndiv": int(affected_lu3_zero),
        },
        "death_mother_divisions_all": death_all[
            [
                "embryo",
                "mother",
                "daughter_1",
                "daughter_2",
                "mother_end_frame",
                "birth_frame",
                "last_frame",
                "t_div_min",
                "late_unconfirmed_2f",
                "fate_conflict",
            ]
        ].to_dict(orient="records"),
        "fate_conflict": {
            "count": int(len(fc)),
            "n_t_div_le_200": fc_le_200,
            "n_unique_mothers_affected": len(fc_counts),
            "records": fc[
                ["embryo", "mother", "daughter_1", "daughter_2", "mother_end_frame", "birth_frame", "last_frame", "t_div_min"]
            ].to_dict(orient="records"),
        },
        "qc_anomalies_short_cycle": {
            "threshold_min": 5.0,
            "count": int(len(qc_short)),
            "n_div_t_le_200": qc_le_200,
            "records": qc_short[
                ["embryo", "cell", "birth_frame", "end_frame", "birth_t_min", "div_t_min", "cycle_min", "end_reason"]
            ].to_dict(orient="records"),
        },
        "t10_n_divided_impact_2f": affected_lu2,
    }


def analyze_lag_vs_death(
    events_df: pd.DataFrame,
    seg_centroids_df: pd.DataFrame,
    fate_h_map: dict[str, str],
    min_lag_frames: int = 5,
    top_n: int = 15,
) -> dict[str, Any]:
    """Reproduce T7 #5: cytokinesis segmentation lag >= 5 frames vs Sample04 `fate_H == Death` daughters.

    Lag for a division `(embryo, mother -> d1, d2)` with `birth_frame` is defined as the number of frames
    from `birth_frame` onward during which the mother label still persists in `seg_centroids.csv`:
        lag_frames = max(0, max_seg_frame(embryo, mother) - birth_frame + 1) if max_seg_frame >= birth_frame else 0.
    Also reports `max_lag_offset = max_seg_frame - birth_frame` (the M0 report §1.1 `frame - birth_frame` offset).
    """
    seg_max_frame = {
        (str(emb), str(cell)): int(fmax)
        for (emb, cell), fmax in seg_centroids_df.groupby(["embryo", "cell"], sort=False)["frame"].max().items()
    }
    death_cells = {str(c) for c, f in fate_h_map.items() if str(f) == "Death"}

    rows: list[dict[str, Any]] = []
    for r in events_df.itertuples(index=False):
        emb = str(r.embryo)
        mom = str(r.mother)
        d1 = str(r.daughter_1)
        d2 = str(r.daughter_2)
        bf = int(r.birth_frame)
        sm = seg_max_frame.get((emb, mom))
        if sm is not None and sm >= bf:
            lag_frames = sm - bf + 1
            max_offset = sm - bf
        else:
            lag_frames = 0
            max_offset = -1
        d1_death = d1 in death_cells
        d2_death = d2 in death_cells
        rows.append(
            {
                "embryo": emb,
                "mother": mom,
                "daughter_1": d1,
                "daughter_2": d2,
                "birth_frame": bf,
                "mother_max_seg_frame": sm,
                "lag_frames": int(lag_frames),
                "max_lag_offset": int(max_offset),
                "d1_fate_H": fate_h_map.get(d1, ""),
                "d2_fate_H": fate_h_map.get(d2, ""),
                "has_death_daughter": bool(d1_death or d2_death),
            }
        )

    df = pd.DataFrame(rows)
    ge_k = df[df["lag_frames"] >= int(min_lag_frames)].copy()
    n_ge_k = int(len(ge_k))
    n_death_ge_k = int(ge_k["has_death_daughter"].sum()) if n_ge_k > 0 else 0
    frac_death = float(n_death_ge_k / n_ge_k) if n_ge_k > 0 else float("nan")

    ge_offset = df[df["max_lag_offset"] >= int(min_lag_frames)].copy()
    n_ge_off = int(len(ge_offset))
    n_death_ge_off = int(ge_offset["has_death_daughter"].sum()) if n_ge_off > 0 else 0

    top_df = df.sort_values(
        ["lag_frames", "embryo", "mother"], ascending=[False, True, True], kind="mergesort"
    ).head(int(top_n))

    top10 = top_df.head(10)
    top10_embryo_counts = top10["embryo"].value_counts().to_dict()
    top10_death_count = int(top10["has_death_daughter"].sum())

    return {
        "min_lag_frames": int(min_lag_frames),
        "n_divisions_total": int(len(df)),
        "lag_frames_ge_threshold": {
            "n_divisions": n_ge_k,
            "n_with_death_daughter": n_death_ge_k,
            "frac_with_death_daughter": frac_death,
            "per_embryo_counts": {str(k): int(v) for k, v in ge_k.groupby("embryo", sort=True).size().items()},
        },
        "max_lag_offset_ge_threshold": {
            "n_divisions": n_ge_off,
            "n_with_death_daughter": n_death_ge_off,
            "frac_with_death_daughter": float(n_death_ge_off / n_ge_off) if n_ge_off > 0 else float("nan"),
        },
        "top10_embryo_counts": {str(k): int(v) for k, v in top10_embryo_counts.items()},
        "top10_with_death_daughter": top10_death_count,
        "top_longest_lag": top_df.to_dict(orient="records"),
    }
