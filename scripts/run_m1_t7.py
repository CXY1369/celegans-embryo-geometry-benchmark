#!/usr/bin/env python3
"""T7 entry script: KM censored cycle lengths (`data/derived/m1/cycle_km.csv`),
§2.6 record flags (`late_unconfirmed`, `fate_conflict`, QC anomalies), T10 `n_divided` impact,
and reproduction/closure of M0 legacy issue "long cytokinesis lag vs apoptosis".
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from embryo4d.audit.flags import analyze_lag_vs_death, analyze_t7_flags_and_n_divided
from embryo4d.audit.km import compute_cycle_km_table
from embryo4d.config import load_config
from embryo4d.manifest import create_run_dir, get_git_info, hash_paths, write_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Run M1 T7 (KM cycles, §2.6 flags, lag vs Death).")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config.")
    parser.add_argument("--out-dir", type=str, default=None, help="Override data/derived/m1 output directory.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    git_info = get_git_info(cfg.repo_root)

    derived = cfg.derived_dir
    m1_dir = Path(args.out_dir).resolve() if args.out_dir else (derived / "m1")
    m1_dir.mkdir(parents=True, exist_ok=True)

    traj_csv = derived / "trajectories.csv"
    cells_csv = derived / "cells.csv"
    events_csv = derived / "events.csv"
    seg_csv = derived / "seg_centroids.csv"
    lref_csv = derived / "lineage_reference.csv"
    fate_json = derived / "sample04_fate_h.json"

    traj_df = pd.read_csv(traj_csv)
    cells_df = pd.read_csv(cells_csv)
    events_df = pd.read_csv(events_csv)
    seg_df = pd.read_csv(seg_csv)
    lref_df = pd.read_csv(lref_csv)
    fate_h_map = json.loads(fate_json.read_text(encoding="utf-8"))["cell_to_fate_name"]

    # 1. Primary KM cycle table (excluding late_unconfirmed 2f; keeping fate_conflict)
    km_df = compute_cycle_km_table(
        cells_df=cells_df,
        events_df=events_df,
        traj_df=traj_df,
        lineage_ref_df=lref_df,
        dt_min=cfg.dt_min_group1,
        last_n_frames=2,
        exclude_fate_conflict=False,
        fate_h_map=fate_h_map,
    )
    km_csv = m1_dir / "cycle_km.csv"
    km_df.to_csv(km_csv, index=False)

    # Sensitivity KM tables: 3-frame late_unconfirmed and excluding fate_conflict
    km_3f = compute_cycle_km_table(
        cells_df=cells_df,
        events_df=events_df,
        traj_df=traj_df,
        lineage_ref_df=lref_df,
        dt_min=cfg.dt_min_group1,
        last_n_frames=3,
        exclude_fate_conflict=False,
        fate_h_map=fate_h_map,
    )
    km_nofc = compute_cycle_km_table(
        cells_df=cells_df,
        events_df=events_df,
        traj_df=traj_df,
        lineage_ref_df=lref_df,
        dt_min=cfg.dt_min_group1,
        last_n_frames=2,
        exclude_fate_conflict=True,
        fate_h_map=fate_h_map,
    )

    # Compare KM vs naive median
    both_fin = km_df[km_df["km_median_min"].notna() & km_df["naive_median_min"].notna()]
    shifted = both_fin[both_fin["diff_km_minus_naive_min"].abs() > 1e-9]
    naive_only = km_df[km_df["km_median_min"].isna() & km_df["naive_median_min"].notna()]

    # Compare sensitivities vs primary KM
    m_3f = km_df[["cell", "km_median_min"]].merge(
        km_3f[["cell", "km_median_min"]], on="cell", suffixes=("_2f", "_3f")
    )
    changed_3f = int(
        (
            (m_3f["km_median_min_2f"].isna() != m_3f["km_median_min_3f"].isna())
            | ((m_3f["km_median_min_2f"] - m_3f["km_median_min_3f"]).abs() > 1e-9)
        ).sum()
    )
    m_fc = km_df[["cell", "km_median_min"]].merge(
        km_nofc[["cell", "km_median_min"]], on="cell", suffixes=("_keep", "_excl")
    )
    changed_fc = int(
        (
            (m_fc["km_median_min_keep"].isna() != m_fc["km_median_min_excl"].isna())
            | ((m_fc["km_median_min_keep"] - m_fc["km_median_min_excl"]).abs() > 1e-9)
        ).sum()
    )

    # 2. Record flags & T10 n_divided impact
    flags_summary = analyze_t7_flags_and_n_divided(
        events_df=events_df,
        cells_df=cells_df,
        traj_df=traj_df,
        lineage_ref_df=lref_df,
        fate_h_map=fate_h_map,
    )

    # 3. Long lag >= 5 frames vs Death daughters
    lag_summary = analyze_lag_vs_death(
        events_df=events_df,
        seg_centroids_df=seg_df,
        fate_h_map=fate_h_map,
        min_lag_frames=5,
        top_n=15,
    )

    summary = {
        "km_comparison": {
            "n_cells_total": int(len(km_df)),
            "n_with_km_median": int(km_df["km_median_min"].notna().sum()),
            "n_with_naive_median": int(km_df["naive_median_min"].notna().sum()),
            "n_naive_defined_but_km_unreached": int(len(naive_only)),
            "n_both_defined": int(len(both_fin)),
            "n_shifted_km_vs_naive": int(len(shifted)),
            "max_abs_shift_min": float(shifted["diff_km_minus_naive_min"].abs().max()) if not shifted.empty else 0.0,
            "median_shift_among_shifted_min": float(shifted["diff_km_minus_naive_min"].median()) if not shifted.empty else 0.0,
            "top_shifted_cells": shifted.sort_values("diff_km_minus_naive_min", ascending=False).head(15)[
                ["cell", "generation", "n_observed_birth", "n_events_confirmed", "n_censored_total", "naive_median_min", "km_median_min", "diff_km_minus_naive_min"]
            ].to_dict(orient="records"),
            "sensitivity_3f_n_cells_changed": changed_3f,
            "sensitivity_excl_fate_conflict_n_cells_changed": changed_fc,
        },
        "flags_and_t10_impact": flags_summary,
        "lag_vs_death": lag_summary,
    }

    run_dir = create_run_dir(cfg.runs_dir, "run_m1_t7")
    summary_json = run_dir / "t7_summary.json"
    summary_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")

    manifest_path = write_manifest(
        run_dir=run_dir,
        script_name="run_m1_t7",
        repo_root=cfg.repo_root,
        params={"dt_min": cfg.dt_min_group1, "late_unconfirmed_frames": 2, "min_lag_frames": 5},
        input_hashes=hash_paths([traj_csv, cells_csv, events_csv, seg_csv, lref_csv, fate_json]),
        output_hashes=hash_paths([km_csv, summary_json]),
        git_info=git_info,
    )

    print(f"Wrote {km_csv}: {len(km_df)} cells (KM median reached={summary['km_comparison']['n_with_km_median']}, naive-only unreached={summary['km_comparison']['n_naive_defined_but_km_unreached']}, shifted={summary['km_comparison']['n_shifted_km_vs_naive']})")
    print(f"Flags: late_unconfirmed(2f)={flags_summary['late_unconfirmed_2f']['count']} (3f={flags_summary['late_unconfirmed_3f']['count']}), fate_conflict={flags_summary['fate_conflict']['count']}, QC short-cycle={flags_summary['qc_anomalies_short_cycle']['count']}")
    l5 = lag_summary["lag_frames_ge_threshold"]
    print(f"Lag >= 5 frames: n={l5['n_divisions']}, with Death daughter={l5['n_with_death_daughter']} ({100*l5['frac_with_death_daughter']:.1f}%), top10 Death={lag_summary['top10_with_death_daughter']}/10, top10 embryos={lag_summary['top10_embryo_counts']}")
    print(f"Summary: {summary_json}")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
