"""T9: DataSet H 9-class fate label verification against Sample04 SegCell (all 150 frames)."""

from __future__ import annotations

import gzip
import re
import zipfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np

from embryo4d.io.cshaper import list_segcell_files, read_segcell_labels

# Candidate 9-class mapping table from M0 spec v1.0 Section 5 T9 (alphabetical order)
CANDIDATE_H_CLASSES: dict[int, str] = {
    1: "Death",
    2: "Germline",
    3: "Intestine",
    4: "Muscle",
    5: "Neuron",
    6: "Others",
    7: "Pharynx",
    8: "Skin",
    9: "Unspecified",
}

CLEAN_H_PATTERN = re.compile(r"^Sample04/SegCell/Sample04_(\d+)_segCell\.nii\.gz$")


@dataclass(frozen=True)
class DataSetHCheckResult:
    """Full 150-frame cross-tabulation of Sample04 SegCell vs DataSet H fate classes."""

    n_clean_frames: int
    n_conflict_files_skipped: int
    conflict_files: list[str]
    unique_h_values: list[int]
    cell_to_dominant_class: dict[str, int]
    cell_to_fate_name: dict[str, str]
    cell_class_voxels: dict[str, dict[int, int]]
    cross_frame_label_changes: list[dict[str, Any]]
    within_frame_mixed_cells: list[dict[str, Any]]
    class_summary: dict[int, dict[str, Any]]
    support_mismatch_voxels: int
    total_foreground_voxels: int


def inspect_dataset_h_sample04(
    dataset_h_zip: str | Path,
    dataset_g_dir: str | Path,
    name_dict: dict[int, str],
) -> DataSetHCheckResult:
    """Cross-tabulate all 150 clean frames of DataSet H Sample04 against DataSet G Sample04 SegCell."""
    seg_g_files = list_segcell_files(dataset_g_dir, "Sample04")

    with zipfile.ZipFile(str(dataset_h_zip), "r") as zf:
        all_names = zf.namelist()
        seg_entries = [n for n in all_names if n.startswith("Sample04/SegCell/")]
        conflict_files = sorted(n for n in seg_entries if "冲突文件" in n)

        clean_entries: dict[int, str] = {}
        for n in seg_entries:
            if "冲突文件" in n:
                continue
            m = CLEAN_H_PATTERN.match(n)
            if m:
                clean_entries[int(m.group(1))] = n

        if len(clean_entries) != 150:
            raise ValueError(
                f"Expected exactly 150 clean DataSet H frames for Sample04, found {len(clean_entries)}"
            )

        cell_class_voxels: dict[str, dict[int, int]] = defaultdict(lambda: defaultdict(int))
        cell_frame_classes: dict[str, dict[int, dict[int, int]]] = defaultdict(dict)
        unique_h_vals: set[int] = set()
        support_mismatch = 0
        total_fg = 0

        for frame in sorted(clean_entries.keys()):
            if frame not in seg_g_files:
                raise FileNotFoundError(f"Missing DataSet G Sample04 SegCell frame {frame}")

            g_arr = read_segcell_labels(seg_g_files[frame])
            raw_nii = gzip.decompress(zf.read(clean_entries[frame]))
            h_img = nib.Nifti1Image.from_bytes(raw_nii)
            h_data = np.asarray(h_img.dataobj)
            h_arr = np.rint(h_data).astype(np.int32) if np.issubdtype(h_data.dtype, np.floating) else h_data.astype(np.int32, copy=False)

            if g_arr.shape != h_arr.shape:
                raise ValueError(f"Frame {frame} shape mismatch: G={g_arr.shape}, H={h_arr.shape}")

            g_fg = g_arr > 0
            h_fg = h_arr > 0
            support_mismatch += int(np.count_nonzero(g_fg ^ h_fg))
            mask = g_fg
            total_fg += int(np.count_nonzero(mask))

            g_vals = g_arr[mask].astype(np.int64)
            h_vals = h_arr[mask].astype(np.int64)
            unique_h_vals.update(int(v) for v in np.unique(h_vals))

            # Pairwise histogram using packed keys (h_vals in 0..255)
            packed = (g_vals << 8) | (h_vals & 0xFF)
            uniq_p, counts = np.unique(packed, return_counts=True)
            frame_by_cell: dict[str, dict[int, int]] = defaultdict(dict)
            for p_key, cnt in zip(uniq_p.tolist(), counts.tolist()):
                g_lbl = p_key >> 8
                h_cls = p_key & 0xFF
                cell_name = name_dict.get(g_lbl, f"UNKNOWN_{g_lbl}")
                cell_class_voxels[cell_name][h_cls] += int(cnt)
                frame_by_cell[cell_name][h_cls] = int(cnt)

            for cell_name, cls_map in frame_by_cell.items():
                cell_frame_classes[cell_name][frame] = cls_map

    # Determine dominant class per cell, within-frame mixing, and cross-frame label changes
    cell_to_dom: dict[str, int] = {}
    cell_to_fate: dict[str, str] = {}
    within_frame_mixed: list[dict[str, Any]] = []
    cross_frame_changes: list[dict[str, Any]] = []

    for cell in sorted(cell_class_voxels.keys()):
        cls_counts = dict(cell_class_voxels[cell])
        dom_cls = max(cls_counts.items(), key=lambda kv: kv[1])[0]
        cell_to_dom[cell] = dom_cls
        cell_to_fate[cell] = CANDIDATE_H_CLASSES.get(dom_cls, f"Class_{dom_cls}")

        frame_doms: list[tuple[int, int]] = []
        for frame in sorted(cell_frame_classes[cell].keys()):
            fmap = cell_frame_classes[cell][frame]
            if len(fmap) > 1:
                within_frame_mixed.append({"cell": cell, "frame": frame, "class_voxels": dict(fmap)})
            f_dom = max(fmap.items(), key=lambda kv: kv[1])[0]
            frame_doms.append((frame, f_dom))

        unique_doms = sorted({d for _, d in frame_doms})
        if len(unique_doms) > 1:
            transitions = [
                {"from_frame": frame_doms[i][0], "to_frame": frame_doms[i + 1][0], "from_class": frame_doms[i][1], "to_class": frame_doms[i + 1][1]}
                for i in range(len(frame_doms) - 1)
                if frame_doms[i][1] != frame_doms[i + 1][1]
            ]
            cross_frame_changes.append(
                {
                    "cell": cell,
                    "classes_seen": unique_doms,
                    "n_transitions": len(transitions),
                    "transitions": transitions,
                }
            )

    # Summarize each H class
    class_summary: dict[int, dict[str, Any]] = {}
    for cls_id in sorted(unique_h_vals):
        cells_in_cls = sorted(c for c, d in cell_to_dom.items() if d == cls_id)
        total_vox = sum(cell_class_voxels[c].get(cls_id, 0) for c in cell_class_voxels)
        # Breakdown by founder prefix
        founder_counts: dict[str, int] = defaultdict(int)
        for c in cells_in_cls:
            if c.startswith("AB"):
                founder_counts["AB"] += 1
            elif c.startswith("MS"):
                founder_counts["MS"] += 1
            elif c.startswith("E") and c != "EMS":
                founder_counts["E"] += 1
            elif c.startswith("C"):
                founder_counts["C"] += 1
            elif c.startswith("D"):
                founder_counts["D"] += 1
            elif c in ("P4", "Z2", "Z3"):
                founder_counts["P4/Z"] += 1
            else:
                founder_counts["stem"] += 1
        class_summary[cls_id] = {
            "candidate_name": CANDIDATE_H_CLASSES.get(cls_id, f"Unknown_{cls_id}"),
            "n_cells_dominant": len(cells_in_cls),
            "total_voxels": int(total_vox),
            "founder_breakdown": dict(sorted(founder_counts.items())),
            "sample_cells": cells_in_cls[:15],
        }

    return DataSetHCheckResult(
        n_clean_frames=len(clean_entries),
        n_conflict_files_skipped=len(conflict_files),
        conflict_files=conflict_files,
        unique_h_values=sorted(unique_h_vals),
        cell_to_dominant_class=cell_to_dom,
        cell_to_fate_name=cell_to_fate,
        cell_class_voxels={k: dict(v) for k, v in sorted(cell_class_voxels.items())},
        cross_frame_label_changes=cross_frame_changes,
        within_frame_mixed_cells=within_frame_mixed,
        class_summary=class_summary,
        support_mismatch_voxels=support_mismatch,
        total_foreground_voxels=total_fg,
    )
