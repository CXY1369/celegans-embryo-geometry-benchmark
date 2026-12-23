"""Unit tests for T2 data readers."""

from __future__ import annotations

from pathlib import Path

import pytest

from embryo4d.config import load_config
from embryo4d.io.cshaper import (
    extract_segcell_frame_stats,
    list_segcell_files,
    read_cd,
    read_id_list_file,
    read_lostcell_dir,
    read_name_dictionary,
    read_segcell_labels,
    read_stat_csv,
    read_surface_csv,
    read_tpcell_dir,
    read_volume_csv,
    verify_cd_sha256,
)


def _get_local_config():
    cfg = load_config()
    if not cfg.cd_dir.is_dir() or not cfg.dataset_g_dir.is_dir():
        pytest.skip("Local CShaper raw data paths are not configured on this machine")
    return cfg


def test_read_cd_by_column_name_synthetic(tmp_path: Path) -> None:
    """Verify read_cd reads Z, X, Y strictly by column header regardless of column order."""
    p = tmp_path / "CDTest.txt"
    p.write_text("Cell  Time  Z  X  Y\nABa 1 32.3 201 226\n", encoding="utf-8")
    df = read_cd(p)
    assert list(df.columns) == ["cell", "frame", "cd_x", "cd_y", "cd_z"]
    row = df.iloc[0]
    assert row["cell"] == "ABa"
    assert int(row["frame"]) == 1
    assert row["cd_x"] == 201.0
    assert row["cd_y"] == 226.0
    assert row["cd_z"] == 32.3


def test_read_name_dictionary_and_tpcell_sample04() -> None:
    cfg = _get_local_config()
    name_dict = read_name_dictionary(cfg.dataset_g_dir / "name_dictionary.csv")
    assert len(name_dict) == 6595
    assert name_dict[1] == "AB"

    tp_frame1 = read_id_list_file(
        cfg.dataset_g_dir / "Sample04" / "TPCell" / "Sample04_001_cells.txt",
        name_dict,
    )
    assert set(tp_frame1) == {"ABa", "ABp", "EMS", "P2"}

    lost_frame1 = read_id_list_file(
        cfg.dataset_g_dir / "Sample04" / "LostCell" / "Sample04_001_lostCell.txt",
        name_dict,
    )
    assert lost_frame1 == []


def test_sample04_segcell_voxels_match_volume_csv_bit_exact() -> None:
    cfg = _get_local_config()
    name_dict = read_name_dictionary(cfg.dataset_g_dir / "name_dictionary.csv")
    seg_files = list_segcell_files(cfg.dataset_g_dir, "Sample04")
    assert 1 in seg_files
    assert all(p.name.endswith("_segCell.nii.gz") for p in seg_files.values())

    stats = extract_segcell_frame_stats(seg_files[1], frame=1, name_dict=name_dict, voxel_um=0.25)
    voxel_map = {cell: n_vox for cell, n_vox, *_ in stats.cells}
    assert voxel_map["ABa"] == 350151

    vol_df = read_volume_csv(cfg.dataset_g_dir / "Sample04" / "Sample04_volume.csv")
    expected_vols = {
        "ABa": 5471.109375,
        "ABp": 5848.171875,
        "EMS": 4397.421875,
        "P2": 3125.3125,
    }
    for cell, exp_vol in expected_vols.items():
        csv_val = float(vol_df.loc[1, cell])
        assert csv_val == exp_vol
        assert voxel_map[cell] * (0.25 ** 3) == csv_val


def test_sample04_surface_stat_and_cd_sha256() -> None:
    cfg = _get_local_config()
    sha_report = verify_cd_sha256(cfg.cd_dir, embryos=["Sample04"])
    assert sha_report["CDSample04.txt"]["match"] is True

    cd_df = read_cd(cfg.cd_dir / "CDSample04.txt")
    assert len(cd_df) > 0
    assert set(cd_df.loc[cd_df["frame"] == 1, "cell"]) == {"ABa", "ABp", "EMS", "P2"}

    surf_df = read_surface_csv(cfg.dataset_g_dir / "Sample04" / "Sample04_surface.csv")
    assert int(surf_df.index[0]) == 1
    assert float(surf_df.loc[1, "ABa"]) > 0

    stat_df = read_stat_csv(cfg.dataset_g_dir / "Sample04" / "Sample04_Stat.csv")
    assert list(stat_df.columns[:2]) == ["cell1", "cell2"]
    assert len(stat_df) > 0

    name_dict = read_name_dictionary(cfg.dataset_g_dir / "name_dictionary.csv")
    tp_all = read_tpcell_dir(cfg.dataset_g_dir, "Sample04", name_dict)
    lost_all = read_lostcell_dir(cfg.dataset_g_dir, "Sample04", name_dict)
    assert len(tp_all) == 150
    assert len(lost_all) == 150
    assert read_segcell_labels(list_segcell_files(cfg.dataset_g_dir, "Sample04")[1]).shape == (184, 256, 114)
