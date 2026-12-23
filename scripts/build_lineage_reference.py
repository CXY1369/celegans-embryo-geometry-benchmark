#!/usr/bin/env python3
"""T10 entry script: build `data/derived/lineage_reference.csv` merging all 17 embryos
and run all 5 T10 validation checks (including cross-tabulating `n_ended_early > 0` with `fate_H`).
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import pandas as pd

from embryo4d.config import load_config
from embryo4d.events.lineage import build_lineage_reference
from embryo4d.io.cshaper import read_name_dictionary
from embryo4d.manifest import create_run_dir, hash_paths, write_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build T10 merged reference lineage tree.")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config.")
    parser.add_argument("--out-dir", type=str, default=None, help="Derived directory override.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    derived_dir = Path(args.out_dir).resolve() if args.out_dir else cfg.derived_dir
    cells_csv = derived_dir / "cells.csv"
    events_csv = derived_dir / "events.csv"
    fate_h_json = derived_dir / "sample04_fate_h.json"
    name_dict_path = cfg.dataset_g_dir / "name_dictionary.csv"

    cells_df = pd.read_csv(cells_csv, keep_default_na=True)
    # Restore empty strings for mother/founder columns
    cells_df["mother"] = cells_df["mother"].fillna("").astype(str)
    cells_df["founder"] = cells_df["founder"].fillna("").astype(str)
    events_df = pd.read_csv(events_csv)

    name_dict = read_name_dictionary(name_dict_path)
    valid_names = set(name_dict.values())

    sample04_fate_h: dict[str, str] = {}
    if fate_h_json.is_file():
        sample04_fate_h = json.loads(fate_h_json.read_text(encoding="utf-8"))["cell_to_fate_name"]

    res = build_lineage_reference(
        cells_df=cells_df,
        events_df=events_df,
        name_dict_names=valid_names,
        sample04_fate_h=sample04_fate_h,
    )

    out_csv = derived_dir / "lineage_reference.csv"
    res.lineage_df.to_csv(out_csv, index=False)

    # Founder distribution and ended_early x fate_H cross-tab
    founder_dist = (
        res.lineage_df["founder"]
        .replace("", "(stem)")
        .value_counts()
        .sort_index()
        .to_dict()
    )
    ended_early_by_fate_cells = Counter(
        r["fate_H"] if r["fate_H"] else "(not_in_Sample04_Seg)" for r in res.ended_early_vs_fate_h
    )
    ended_early_by_fate_events = Counter()
    for r in res.ended_early_vs_fate_h:
        key = r["fate_H"] if r["fate_H"] else "(not_in_Sample04_Seg)"
        ended_early_by_fate_events[key] += int(r["n_ended_early"])

    checks_1_to_3_passed = (
        len(res.inconsistent_mothers) == 0
        and len(res.non_complementary_divisions) == 0
        and len(res.missing_from_name_dict) == 0
    )

    run_dir = create_run_dir(cfg.runs_dir, "build_lineage_reference")
    summary = {
        "n_unique_cells": int(len(res.lineage_df)),
        "n_present_in_all_17": int((res.lineage_df["n_present"] == 17).sum()),
        "n_divided_at_least_once": int((res.lineage_df["n_divided"] > 0).sum()),
        "n_divided_in_all_17": int((res.lineage_df["n_divided"] == 17).sum()),
        "total_ended_early_occurrences": int(res.lineage_df["n_ended_early"].sum()),
        "n_cells_with_ended_early": int((res.lineage_df["n_ended_early"] > 0).sum()),
        "founder_distribution": {str(k): int(v) for k, v in founder_dist.items()},
        "check1_inconsistent_mothers": res.inconsistent_mothers,
        "check2_non_complementary_divisions": res.non_complementary_divisions,
        "check3_missing_from_name_dict": res.missing_from_name_dict,
        "checks_1_to_3_passed": checks_1_to_3_passed,
        "check4_name_inference_mismatches": res.name_inference_mismatches,
        "check5_ended_early_by_fate_unique_cells": dict(sorted(ended_early_by_fate_cells.items())),
        "check5_ended_early_by_fate_occurrences": dict(sorted(ended_early_by_fate_events.items())),
        "check5_ended_early_cells": res.ended_early_vs_fate_h,
    }
    summary_json = run_dir / "t10_lineage_summary.json"
    summary_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")

    in_paths = [cells_csv, events_csv, name_dict_path]
    if fate_h_json.is_file():
        in_paths.append(fate_h_json)
    manifest_path = write_manifest(
        run_dir=run_dir,
        script_name="build_lineage_reference",
        repo_root=cfg.repo_root,
        params={},
        input_hashes=hash_paths(in_paths),
        output_hashes=hash_paths([out_csv, summary_json]),
        extra={"checks_1_to_3_passed": checks_1_to_3_passed},
    )

    print(
        f"Wrote {out_csv}: {summary['n_unique_cells']} cells "
        f"({summary['n_present_in_all_17']} in all 17 embryos), "
        f"total ended_early={summary['total_ended_early_occurrences']}"
    )
    print(
        f"Checks 1-3 passed: {checks_1_to_3_passed} | "
        f"Check 4 mismatches: {len(res.name_inference_mismatches)}"
    )
    print(f"Check 5 ended_early by fate_H (occurrences): {summary['check5_ended_early_by_fate_occurrences']}")
    print(f"Manifest: {manifest_path}")

    if not checks_1_to_3_passed:
        raise RuntimeError(
            f"T10 checks 1-3 FAILED: check1={len(res.inconsistent_mothers)}, "
            f"check2={len(res.non_complementary_divisions)}, check3={len(res.missing_from_name_dict)}"
        )


if __name__ == "__main__":
    main()
