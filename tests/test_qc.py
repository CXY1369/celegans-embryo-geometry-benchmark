"""Unit tests for R3 run_qc fixes (full-embryo frame_residuals lookup and pre-captured git_info)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pandas as pd

from embryo4d.manifest import write_manifest


def _load_run_qc_module():
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "run_qc.py"
    spec = importlib.util.spec_from_file_location("run_qc_mod", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_find_latest_frame_residuals_skips_partial_subset_runs(tmp_path: Path) -> None:
    run_qc = _load_run_qc_module()
    all_17 = [f"Sample{i:02d}" for i in range(4, 21)]

    # Older full 17-embryo run
    old_dir = tmp_path / "run_registration" / "20261124_135412"
    old_dir.mkdir(parents=True)
    old_csv = old_dir / "frame_residuals.csv"
    pd.DataFrame({"embryo": all_17, "frame": [1] * 17, "rmse_um": [0.75] * 17}).to_csv(old_csv, index=False)

    # Newer partial 2-embryo audit rerun (like Grok's Sample08/16 rerun)
    new_dir = tmp_path / "run_registration" / "20261124_141753"
    new_dir.mkdir(parents=True)
    new_csv = new_dir / "frame_residuals.csv"
    pd.DataFrame({"embryo": ["Sample08", "Sample16"], "frame": [1, 1], "rmse_um": [0.71, 0.76]}).to_csv(
        new_csv, index=False
    )

    picked = run_qc.find_latest_frame_residuals(tmp_path, required_embryos=all_17)
    assert picked == old_csv

    # If only 2 embryos are required, the newer run is picked
    picked_sub = run_qc.find_latest_frame_residuals(tmp_path, required_embryos=["Sample08", "Sample16"])
    assert picked_sub == new_csv


def test_write_manifest_preserves_precaptured_git_info(tmp_path: Path) -> None:
    precaptured = {"commit": "deadbeef", "branch": "m0-data", "dirty": False}
    mf_path = write_manifest(
        run_dir=tmp_path,
        script_name="run_qc",
        repo_root=tmp_path,
        params={},
        input_hashes={},
        output_hashes={},
        git_info=precaptured,
    )
    loaded = json.loads(mf_path.read_text(encoding="utf-8"))
    assert loaded["git"] == precaptured
