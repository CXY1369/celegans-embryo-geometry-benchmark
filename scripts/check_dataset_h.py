#!/usr/bin/env python3
"""T9 entry script: verify DataSet H 9-class fate labels across all 150 Sample04 frames."""

from __future__ import annotations

import argparse
import json

from embryo4d.config import load_config
from embryo4d.io.cshaper import list_segcell_files, read_name_dictionary
from embryo4d.manifest import create_run_dir, hash_paths, write_manifest
from embryo4d.qc.dataset_h import CANDIDATE_H_CLASSES, inspect_dataset_h_sample04


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify DataSet H Sample04 9-class fate labels (T9).")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    name_dict_path = cfg.dataset_g_dir / "name_dictionary.csv"
    name_dict = read_name_dictionary(name_dict_path)

    res = inspect_dataset_h_sample04(
        dataset_h_zip=cfg.dataset_h_zip,
        dataset_g_dir=cfg.dataset_g_dir,
        name_dict=name_dict,
    )

    run_dir = create_run_dir(cfg.runs_dir, "check_dataset_h")
    out_summary = run_dir / "dataset_h_summary.json"
    out_mapping = cfg.derived_dir / "sample04_fate_h.json"
    out_mapping.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "n_clean_frames": res.n_clean_frames,
        "n_conflict_files_skipped": res.n_conflict_files_skipped,
        "conflict_files": res.conflict_files,
        "unique_h_values": res.unique_h_values,
        "candidate_h_classes": {str(k): v for k, v in CANDIDATE_H_CLASSES.items()},
        "support_mismatch_voxels": res.support_mismatch_voxels,
        "total_foreground_voxels": res.total_foreground_voxels,
        "n_cells_in_sample04_seg": len(res.cell_to_dominant_class),
        "n_cross_frame_label_changes": len(res.cross_frame_label_changes),
        "n_within_frame_mixed_cells": len(res.within_frame_mixed_cells),
        "cross_frame_label_changes": res.cross_frame_label_changes,
        "within_frame_mixed_cells": res.within_frame_mixed_cells[:50],
        "class_summary": {str(k): v for k, v in res.class_summary.items()},
    }
    out_summary.write_text(json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")

    mapping_payload = {
        "candidate_h_classes": {str(k): v for k, v in CANDIDATE_H_CLASSES.items()},
        "cell_to_class_id": res.cell_to_dominant_class,
        "cell_to_fate_name": res.cell_to_fate_name,
    }
    out_mapping.write_text(json.dumps(mapping_payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")

    seg_g_files = list_segcell_files(cfg.dataset_g_dir, "Sample04")
    in_hashes = hash_paths([cfg.dataset_h_zip, name_dict_path, *seg_g_files.values()])
    out_hashes = hash_paths([out_summary, out_mapping])
    manifest_path = write_manifest(
        run_dir=run_dir,
        script_name="check_dataset_h",
        repo_root=cfg.repo_root,
        params={"embryo": "Sample04"},
        input_hashes=in_hashes,
        output_hashes=out_hashes,
        extra={
            "n_clean_frames": res.n_clean_frames,
            "n_conflict_files_skipped": res.n_conflict_files_skipped,
            "n_cross_frame_label_changes": len(res.cross_frame_label_changes),
        },
    )

    print(
        f"Verified {res.n_clean_frames} frames (skipped {res.n_conflict_files_skipped} conflict files), "
        f"support_mismatch_voxels={res.support_mismatch_voxels}/{res.total_foreground_voxels}"
    )
    print(
        f"Cross-frame label changes: {len(res.cross_frame_label_changes)} | "
        f"Within-frame mixed cells: {len(res.within_frame_mixed_cells)}"
    )
    for cls_id, info in res.class_summary.items():
        print(
            f"  Class {cls_id} ({info['candidate_name']:11s}): "
            f"n_cells={info['n_cells_dominant']:3d} founders={info['founder_breakdown']} "
            f"sample={info['sample_cells'][:6]}"
        )
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
