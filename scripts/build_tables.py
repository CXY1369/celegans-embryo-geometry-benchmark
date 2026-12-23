#!/usr/bin/env python3
"""T5 entry script: build `trajectories.csv`, `cells.csv`, and `events.csv`
in unified right-handed body-axis coordinates `(ap, lr, dv)` and verify all T5 invariants.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from embryo4d.config import load_config
from embryo4d.events.lineage import build_embryo_cells_and_events
from embryo4d.io.cshaper import (
    read_cd,
    read_lostcell_dir,
    read_name_dictionary,
    read_tpcell_dir,
)
from embryo4d.manifest import create_run_dir, hash_paths, write_manifest
from embryo4d.registration.affine import apply_affine


def main() -> None:
    parser = argparse.ArgumentParser(description="Build T5 trajectories, cells, and events tables.")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config.")
    parser.add_argument("--embryos", nargs="+", default=None, help="Subset of embryos (default: all 17).")
    parser.add_argument("--out-dir", type=str, default=None, help="Derived output directory override.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    embryos = list(args.embryos) if args.embryos else list(cfg.embryos)
    derived_dir = Path(args.out_dir).resolve() if args.out_dir else cfg.derived_dir
    transforms_dir = derived_dir / "transforms"
    derived_dir.mkdir(parents=True, exist_ok=True)

    name_dict_path = cfg.dataset_g_dir / "name_dictionary.csv"
    name_dict = read_name_dictionary(name_dict_path)
    valid_names = set(name_dict.values())

    input_files: list[Path] = [name_dict_path]
    traj_dfs: list[pd.DataFrame] = []
    cells_dfs: list[pd.DataFrame] = []
    events_dfs: list[pd.DataFrame] = []

    raw_cd_total_rows = 0
    total_lost_file_entries = 0
    lost_file_entries_in_cd = 0
    names_not_in_dict: set[str] = set()
    all_single_daughters: list[dict[str, Any]] = []
    all_non_adjacent: list[dict[str, Any]] = []
    all_async_sisters: list[dict[str, Any]] = []
    all_non_contiguous: list[dict[str, str]] = []
    frame1_diffs: list[dict[str, Any]] = []
    embryo_stats: list[dict[str, Any]] = []

    for embryo in embryos:
        cd_path = cfg.cd_dir / f"CD{embryo}.txt"
        tx_path = transforms_dir / f"{embryo}.json"
        if not tx_path.is_file():
            raise FileNotFoundError(f"Missing transform file {tx_path}; run scripts/run_registration.py first")
        input_files.extend([cd_path, tx_path])

        tx = json.loads(tx_path.read_text(encoding="utf-8"))
        affine = np.asarray(tx["affine_cd_to_seg"], dtype=np.float64)
        rot = np.asarray(tx["rotation_seg_to_body"], dtype=np.float64)
        origin = np.asarray(tx["origin_um"], dtype=np.float64)
        frame_t0 = int(tx["frame_t0"])

        cd_df = read_cd(cd_path)
        raw_cd_total_rows += len(cd_df)

        tp_by_frame = read_tpcell_dir(cfg.dataset_g_dir, embryo, name_dict)
        lost_by_frame = read_lostcell_dir(cfg.dataset_g_dir, embryo, name_dict)

        # Record TPCell/LostCell files in input manifest
        tp_dir = cfg.dataset_g_dir / embryo / "TPCell"
        lost_dir = cfg.dataset_g_dir / embryo / "LostCell"
        input_files.extend(sorted(tp_dir.glob(f"{embryo}_*_cells.txt")))
        input_files.extend(sorted(lost_dir.glob(f"{embryo}_*_lostCell.txt")))

        # Check all LostCell entries against CD (embryo, frame, cell) presence
        cd_keys = set(zip(cd_df["frame"].astype(int), cd_df["cell"].astype(str)))
        for f, lost_cells in lost_by_frame.items():
            for c in lost_cells:
                total_lost_file_entries += 1
                if (int(f), c) in cd_keys:
                    lost_file_entries_in_cd += 1

        # Transform CD -> SegCell physical -> body axes (ap, lr, dv)
        seg_pts = apply_affine(cd_df[["cd_x", "cd_y", "cd_z"]].to_numpy(dtype=np.float64), affine)
        body_pts = (seg_pts - origin) @ rot.T

        frames = cd_df["frame"].to_numpy(dtype=np.int64)
        cells = cd_df["cell"].astype(str).to_numpy()
        seg_lost = np.array(
            [c in lost_by_frame.get(int(f), set()) for f, c in zip(frames, cells)],
            dtype=bool,
        )
        in_seg = np.array(
            [c in tp_by_frame.get(int(f), set()) for f, c in zip(frames, cells)],
            dtype=bool,
        )

        # Check unknown cell names
        for c in set(cells.tolist()):
            if c not in valid_names:
                names_not_in_dict.add(c)

        traj_df = pd.DataFrame(
            {
                "embryo": embryo,
                "cell": cells,
                "frame": frames,
                "t_min": (frames - frame_t0) * cfg.dt_min_group1,
                "ap": body_pts[:, 0],
                "lr": body_pts[:, 1],
                "dv": body_pts[:, 2],
                "cd_x": cd_df["cd_x"].to_numpy(dtype=np.float64),
                "cd_y": cd_df["cd_y"].to_numpy(dtype=np.float64),
                "cd_z": cd_df["cd_z"].to_numpy(dtype=np.float64),
                "seg_lost": seg_lost,
                "in_seg": in_seg,
            }
        )
        traj_df = traj_df.sort_values(["frame", "cell"], kind="mergesort").reset_index(drop=True)
        traj_dfs.append(traj_df)

        # Frame 1 CD vs TPCell comparison
        cd_f1 = sorted(traj_df.loc[traj_df["frame"] == 1, "cell"].tolist())
        tp_f1 = sorted(tp_by_frame.get(1, set()))
        frame1_diffs.append(
            {
                "embryo": embryo,
                "cd_f1_count": len(cd_f1),
                "tp_f1_count": len(tp_f1),
                "cd_f1_cells": cd_f1,
                "tp_f1_cells": tp_f1,
                "equal": cd_f1 == tp_f1,
                "cd_minus_tp": sorted(set(cd_f1) - set(tp_f1)),
                "tp_minus_cd": sorted(set(tp_f1) - set(cd_f1)),
            }
        )

        # Build cells & events
        res = build_embryo_cells_and_events(embryo, traj_df, frame_t0=frame_t0, dt_min=cfg.dt_min_group1)
        cells_dfs.append(res.cells_df)
        events_dfs.append(res.events_df)
        all_single_daughters.extend(res.single_daughter_divisions)
        all_non_adjacent.extend(res.non_adjacent_divisions)
        all_async_sisters.extend(res.asynchronous_sister_births)
        for c in res.non_contiguous_cells:
            all_non_contiguous.append({"embryo": embryo, "cell": c})

        reason_counts = res.cells_df["end_reason"].value_counts().to_dict()
        embryo_stats.append(
            {
                "embryo": embryo,
                "n_frames": int(traj_df["frame"].nunique()),
                "max_frame": int(traj_df["frame"].max()),
                "frame_t0": frame_t0,
                "n_rows": int(len(traj_df)),
                "n_cells": int(len(res.cells_df)),
                "n_divisions": int(len(res.events_df)),
                "n_divided": int(reason_counts.get("divided", 0)),
                "n_recording_end": int(reason_counts.get("recording_end", 0)),
                "n_no_daughters": int(reason_counts.get("no_daughters", 0)),
                "n_complete_cycles": int(res.cells_df["cycle_min"].notna().sum()),
                "n_seg_lost_rows": int(traj_df["seg_lost"].sum()),
                "seg_lost_frac": float(traj_df["seg_lost"].mean()),
            }
        )

    trajectories_all = (
        pd.concat(traj_dfs, ignore_index=True)
        .sort_values(["embryo", "frame", "cell"], kind="mergesort")
        .reset_index(drop=True)
    )
    cells_all = (
        pd.concat(cells_dfs, ignore_index=True)
        .sort_values(["embryo", "cell"], kind="mergesort")
        .reset_index(drop=True)
    )
    events_all = (
        pd.concat(events_dfs, ignore_index=True)
        .sort_values(["embryo", "t_div_min", "mother"], kind="mergesort")
        .reset_index(drop=True)
    )

    # Verify all 5 T5 table invariants before writing!
    assert not trajectories_all.duplicated(subset=["embryo", "cell", "frame"]).any(), "Duplicate (embryo, cell, frame)"
    assert len(trajectories_all) == raw_cd_total_rows, f"Row count mismatch: {len(trajectories_all)} != {raw_cd_total_rows}"
    assert int((cells_all["end_reason"] == "divided").sum()) == len(events_all), "divided count != events rows"
    assert len(all_async_sisters) == 0, f"Asynchronous sister births detected: {all_async_sisters}"

    cell_lookup = cells_all.set_index(["embryo", "cell"])
    for ev in events_all.itertuples(index=False):
        for d in (ev.daughter_1, ev.daughter_2):
            key = (ev.embryo, d)
            assert key in cell_lookup.index, f"Missing daughter {key} in cells.csv"
            c_row = cell_lookup.loc[key]
            assert c_row["mother"] == ev.mother, f"Mother mismatch for {key}"
            assert int(c_row["birth_frame"]) == int(ev.birth_frame), f"Birth frame mismatch for {key}"

    traj_csv = derived_dir / "trajectories.csv"
    cells_csv = derived_dir / "cells.csv"
    events_csv = derived_dir / "events.csv"
    trajectories_all.to_csv(traj_csv, index=False)
    cells_all.to_csv(cells_csv, index=False)
    events_all.to_csv(events_csv, index=False)

    seg_lost_true_rows = trajectories_all[trajectories_all["seg_lost"]]
    seg_lost_cd_finite_frac = (
        float(seg_lost_true_rows[["cd_x", "cd_y", "cd_z"]].notna().all(axis=1).mean())
        if len(seg_lost_true_rows) > 0
        else 1.0
    )
    lost_file_in_cd_frac = (
        float(lost_file_entries_in_cd / total_lost_file_entries)
        if total_lost_file_entries > 0
        else 1.0
    )

    run_dir = create_run_dir(cfg.runs_dir, "build_tables")
    summary = {
        "n_embryos": len(embryos),
        "total_traj_rows": int(len(trajectories_all)),
        "total_cells": int(len(cells_all)),
        "total_events": int(len(events_all)),
        "total_complete_cycles": int(cells_all["cycle_min"].notna().sum()),
        "total_no_daughters": int((cells_all["end_reason"] == "no_daughters").sum()),
        "single_daughter_divisions": all_single_daughters,
        "non_adjacent_divisions": all_non_adjacent,
        "asynchronous_sister_births": all_async_sisters,
        "non_contiguous_cells": all_non_contiguous,
        "names_not_in_name_dictionary": sorted(names_not_in_dict),
        "total_lost_file_entries": total_lost_file_entries,
        "lost_file_entries_in_cd": lost_file_entries_in_cd,
        "lost_file_in_cd_frac": lost_file_in_cd_frac,
        "seg_lost_true_rows": int(len(seg_lost_true_rows)),
        "seg_lost_cd_finite_frac": seg_lost_cd_finite_frac,
        "frame1_cd_vs_tpcell": frame1_diffs,
        "embryos": embryo_stats,
    }
    summary_json = run_dir / "t5_summary.json"
    summary_json.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    manifest_path = write_manifest(
        run_dir=run_dir,
        script_name="build_tables",
        repo_root=cfg.repo_root,
        params={"embryos": embryos, "dt_min_group1": cfg.dt_min_group1},
        input_hashes=hash_paths(input_files),
        output_hashes=hash_paths([traj_csv, cells_csv, events_csv, summary_json]),
        extra={
            "total_traj_rows": len(trajectories_all),
            "total_cells": len(cells_all),
            "total_events": len(events_all),
        },
    )

    print(f"Wrote {traj_csv} ({len(trajectories_all)} rows)")
    print(f"Wrote {cells_csv} ({len(cells_all)} rows)")
    print(f"Wrote {events_csv} ({len(events_all)} rows)")
    print(
        f"LostCell entries in CD: {lost_file_entries_in_cd}/{total_lost_file_entries} "
        f"({100.0 * lost_file_in_cd_frac:.2f}%)"
    )
    print(
        f"Single-daughter divisions: {len(all_single_daughters)} | "
        f"Non-adjacent: {len(all_non_adjacent)} | Unknown names: {len(names_not_in_dict)}"
    )
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
