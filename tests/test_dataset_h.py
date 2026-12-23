"""Unit tests for T9 DataSet H conflict-file filtering and 150-frame verification."""

from __future__ import annotations

import json
import zipfile

import pytest

from embryo4d.config import load_config
from embryo4d.qc.dataset_h import CLEAN_H_PATTERN


def test_dataset_h_zip_has_150_clean_frames_and_7_conflicts() -> None:
    cfg = load_config()
    if not cfg.dataset_h_zip.is_file():
        pytest.skip("Local DataSet H Sample04.zip not available")

    with zipfile.ZipFile(str(cfg.dataset_h_zip), "r") as zf:
        seg_entries = [n for n in zf.namelist() if n.startswith("Sample04/SegCell/")]
        conflicts = [n for n in seg_entries if "冲突文件" in n]
        clean = [n for n in seg_entries if "冲突文件" not in n and CLEAN_H_PATTERN.match(n)]
    assert len(conflicts) == 7
    assert len(clean) == 150


def test_dataset_h_derived_mapping_if_generated() -> None:
    cfg = load_config()
    mapping_path = cfg.derived_dir / "sample04_fate_h.json"
    if not mapping_path.is_file():
        pytest.skip("Derived sample04_fate_h.json not generated yet")

    data = json.loads(mapping_path.read_text(encoding="utf-8"))
    fates = data["cell_to_fate_name"]
    # Known biological anchor checks in Sample04
    assert fates.get("ABa") == "Unspecified"
    assert fates.get("Z2") == "Germline"
    assert fates.get("Z3") == "Germline"
    assert fates.get("Ea") == "Intestine"
