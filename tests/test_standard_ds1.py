"""Unit and offline batch tests for T7 & R2 Standard Dataset 1."""

from __future__ import annotations

import importlib.util
import io
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest

from embryo4d.config import find_repo_root, load_config
from embryo4d.io.standard_ds1 import (
    DriveDownloadFormatError,
    EXPECTED_EMBRYOS_46,
    HDF5_MAGIC,
    extract_frame_from_raw_npz,
    extract_standard_ds1_frame,
    has_valid_hdf5_signature,
    load_drive_file_id_map,
    read_imaging_parameters,
    run_sd1_batch_pipeline,
    validate_sd1_frame_df,
    verify_hdf5_magic,
)


def _load_batch_script():
    script_path = find_repo_root() / "scripts" / "batch_standard_ds1.py"
    spec = importlib.util.spec_from_file_location("batch_standard_ds1_mod", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_46_group_map() -> dict[str, int]:
    group_map = {}
    for i in range(4, 50):
        emb = f"Sample{i:02d}"
        if 4 <= i <= 20:
            group_map[emb] = 1
        elif (21 <= i <= 25) or (34 <= i <= 39):
            group_map[emb] = 2
        else:
            group_map[emb] = 3
    return group_map


def _create_fake_cellname_mat(path: Path) -> None:
    """Create a minimal MATLAB v7.3 HDF5 WorkSpace_CellName.mat with 9 slots and 4 founder cells."""
    slot_shapes = [(1, 2), (1, 1), (1, 1), (1, 1), (1, 1), (1, 1), (1, 1), (1, 1), (1, 1)]
    populated = {
        (0, (0, 0)): "ABa",
        (0, (0, 1)): "ABp",
        (7, (0, 0)): "EMS",
        (8, (0, 0)): "P2",
    }
    with h5py.File(str(path), "w") as f:
        refs_grp = f.create_group("#refs#")
        top = np.empty((1, 9), dtype=h5py.ref_dtype)
        counter = 0
        for s, shp in enumerate(slot_shapes):
            grid = np.empty(shp, dtype=h5py.ref_dtype)
            for idx in np.ndindex(shp):
                counter += 1
                name = populated.get((s, idx))
                if name is not None:
                    arr = np.array([[ord(ch)] for ch in name], dtype=np.uint16)
                else:
                    arr = np.array([[0.0]], dtype=np.float64)
                ds = refs_grp.create_dataset(f"c{counter}", data=arr)
                grid[idx] = ds.ref
            slot_ds = refs_grp.create_dataset(f"slot{s}", data=grid, dtype=h5py.ref_dtype)
            top[0, s] = slot_ds.ref
        f.create_dataset("CellName", data=top, dtype=h5py.ref_dtype)


def _create_fake_dataset_mat(path: Path, frame_offset: float = 0.0) -> None:
    """Create a minimal MATLAB v7.3 HDF5 WorkSpace_Dataset_NN.mat for 46 embryos.

    Stores raw coordinates in MATLAB order [dv, ap, lr] inside /Dataset[0, 0] and puts
    a sentinel dummy dataset in /Dataset[0, 1] to confirm membranes are untouched.
    """
    slot_shapes = [(1, 2), (1, 1), (1, 1), (1, 1), (1, 1), (1, 1), (1, 1), (1, 1), (1, 1)]
    base_coords = {
        (0, (0, 0)): np.array([2.5, -15.0, 0.1]),   # ABa
        (0, (0, 1)): np.array([6.5, 2.0, -0.1]),    # ABp
        (7, (0, 0)): np.array([-11.5, 0.5, 0.2]),   # EMS
        (8, (0, 0)): np.array([-0.5, 19.1, -0.2]),  # P2
    }
    with h5py.File(str(path), "w") as f:
        refs_grp = f.create_group("#refs#")
        emb_refs = np.empty((46, 1), dtype=h5py.ref_dtype)
        counter = 0
        for emb_i in range(46):
            slot_refs = np.empty((1, 9), dtype=h5py.ref_dtype)
            for s, shp in enumerate(slot_shapes):
                grid = np.empty(shp, dtype=h5py.ref_dtype)
                for idx in np.ndindex(shp):
                    counter += 1
                    val = base_coords.get((s, idx))
                    if val is not None:
                        vec = (val + 0.01 * emb_i + frame_offset).reshape(3, 1)
                        ds = refs_grp.create_dataset(f"d{counter}", data=vec)
                    else:
                        ds = refs_grp.create_dataset(f"d{counter}", data=np.array([[0.0]]))
                    grid[idx] = ds.ref
                s_ds = refs_grp.create_dataset(f"e{emb_i}_s{s}", data=grid, dtype=h5py.ref_dtype)
                slot_refs[0, s] = s_ds.ref
            e_ds = refs_grp.create_dataset(f"emb{emb_i}", data=slot_refs, dtype=h5py.ref_dtype)
            emb_refs[emb_i, 0] = e_ds.ref

        nuc_ds = refs_grp.create_dataset("nuclei_46", data=emb_refs, dtype=h5py.ref_dtype)
        memb_ds = refs_grp.create_dataset("membrane_placeholder", data=np.array([0], dtype=np.uint64))
        top = np.empty((1, 2), dtype=h5py.ref_dtype)
        top[0, 0] = nuc_ds.ref
        top[0, 1] = memb_ds.ref
        f.create_dataset("Dataset", data=top, dtype=h5py.ref_dtype)


def test_offline_batch_extract_archive_delete_reextract_byte_exact(tmp_path: Path) -> None:
    """R2 offline test: extract -> save raw .npz -> delete .mat -> re-extract from .npz => byte-exact CSV."""
    cellname_path = tmp_path / "WorkSpace_CellName.mat"
    _create_fake_cellname_mat(cellname_path)
    group_map = _make_46_group_map()

    calls: list[int] = []

    def mock_download(frame_idx: int, dest: Path) -> Path:
        calls.append(frame_idx)
        _create_fake_dataset_mat(dest, frame_offset=0.1 * frame_idx)
        return dest

    out_dir = tmp_path / "derived_sd1"
    archive_dir = tmp_path / "raw_archive" / "standard_ds1"
    staging_dir = tmp_path / "staging"
    ledger_path = out_dir / "batch_sha256_ledger.json"

    # First run: frames 2 and 3
    recs1 = run_sd1_batch_pipeline(
        frame_indices=[2, 3],
        output_dir=out_dir,
        cellname_mat_path=cellname_path,
        imaging_group_map=group_map,
        download_fn=mock_download,
        staging_dir=staging_dir,
        raw_archive_dir=archive_dir,
        ledger_path=ledger_path,
        delete_mat_after_extract=True,
    )
    assert calls == [2, 3]
    assert [r.status for r in recs1] == ["processed", "processed"]
    assert all(r.mat_sha256 is not None and len(r.mat_sha256) == 64 for r in recs1)
    assert all(r.npz_sha256 is not None and len(r.npz_sha256) == 64 for r in recs1)
    assert all(len(r.csv_sha256) == 64 for r in recs1)

    # .mat deleted, lossless raw .npz retained
    assert list(staging_dir.glob("*.mat")) == []
    npz2 = archive_dir / "raw_nuclei_frame_02.npz"
    npz3 = archive_dir / "raw_nuclei_frame_03.npz"
    assert npz2.is_file() and npz3.is_file()

    # Re-extract CSV from raw .npz archive and confirm byte-for-byte identical CSV!
    reextracted_dir = tmp_path / "reextracted"
    batch_mod = _load_batch_script()
    re_recs = batch_mod.reextract_frames_from_npz(
        frame_indices=[2, 3],
        raw_archive_dir=archive_dir,
        output_dir=reextracted_dir,
        imaging_group_map=group_map,
    )
    assert [r.status for r in re_recs] == ["reextracted_from_npz", "reextracted_from_npz"]
    assert (out_dir / "frame_02.csv").read_bytes() == (reextracted_dir / "frame_02.csv").read_bytes()
    assert (out_dir / "frame_03.csv").read_bytes() == (reextracted_dir / "frame_03.csv").read_bytes()

    # Also verify direct library helper matches byte-for-byte
    df2_direct = extract_frame_from_raw_npz(npz2, imaging_group_map=group_map)
    assert df2_direct.to_csv(index=False).encode("utf-8") == (out_dir / "frame_02.csv").read_bytes()

    # Verify extracted CSV contents and axis reordering (dv, ap, lr) -> (ap, lr, dv)
    df2 = pd.read_csv(out_dir / "frame_02.csv")
    assert list(df2.columns) == ["embryo", "frame_idx", "imaging_group", "cell", "ap", "lr", "dv"]
    assert len(df2) == 46 * 4
    s04_aba = df2[(df2["embryo"] == "Sample04") & (df2["cell"] == "ABa")].iloc[0]
    assert np.isclose(s04_aba["ap"], -15.0 + 0.2)
    assert np.isclose(s04_aba["lr"], 0.1 + 0.2)
    assert np.isclose(s04_aba["dv"], 2.5 + 0.2)

    # Verify ledger persisted mat_sha256, npz_sha256, and csv_sha256
    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    assert ledger["frame_02"]["mat_sha256"] == recs1[0].mat_sha256
    assert ledger["frame_02"]["npz_sha256"] == recs1[0].npz_sha256
    assert ledger["frame_02"]["csv_sha256"] == recs1[0].csv_sha256

    # Resume check: frames 2, 3, 4 -> 2 & 3 skipped, only 4 downloaded
    recs2 = run_sd1_batch_pipeline(
        frame_indices=[2, 3, 4],
        output_dir=out_dir,
        cellname_mat_path=cellname_path,
        imaging_group_map=group_map,
        download_fn=mock_download,
        staging_dir=staging_dir,
        raw_archive_dir=archive_dir,
        ledger_path=ledger_path,
        delete_mat_after_extract=True,
    )
    assert calls == [2, 3, 4]
    assert [r.status for r in recs2] == ["skipped_existing", "skipped_existing", "processed"]
    assert recs2[0].npz_sha256 == recs1[0].npz_sha256


def test_downloader_rejects_html_and_bad_magic_without_retrying(tmp_path: Path) -> None:
    """R2 #4: HTML confirmation page or non-HDF5 magic must fail immediately on attempt 1 (no retries)."""
    cellname_path = tmp_path / "WorkSpace_CellName.mat"
    _create_fake_cellname_mat(cellname_path)
    group_map = _make_46_group_map()
    batch_mod = _load_batch_script()

    class _FakeResp:
        def __init__(self, body: bytes, content_type: str) -> None:
            self._buf = io.BytesIO(body)
            self.headers = {"Content-Type": content_type}

        def read(self, n: int = -1) -> bytes:
            return self._buf.read(n)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    # Case 1: text/html response from Google Drive confirmation page
    html_attempts = 0

    def fake_urlopen_html(req, timeout=300.0):
        nonlocal html_attempts
        html_attempts += 1
        return _FakeResp(b"<!DOCTYPE html><html>Virus scan warning</html>", "text/html; charset=utf-8")

    dl_html = batch_mod.make_http_downloader({2: "https://example.invalid/f2"}, urlopen_fn=fake_urlopen_html)
    with pytest.raises(DriveDownloadFormatError, match="text/html"):
        run_sd1_batch_pipeline(
            frame_indices=[2],
            output_dir=tmp_path / "out1",
            cellname_mat_path=cellname_path,
            imaging_group_map=group_map,
            download_fn=dl_html,
            staging_dir=tmp_path / "stage1",
            raw_archive_dir=tmp_path / "arch1",
            max_retries=3,
            retry_backoff_sec=0.0,
        )
    assert html_attempts == 1  # Failed immediately without burning retries!

    # Case 2: application/octet-stream but payload does not start with HDF5 magic
    magic_attempts = 0

    def fake_urlopen_bad_magic(req, timeout=300.0):
        nonlocal magic_attempts
        magic_attempts += 1
        return _FakeResp(b"NOT_HDF5_CONTENT_1234567890", "application/octet-stream")

    dl_bad = batch_mod.make_http_downloader({2: "https://example.invalid/f2"}, urlopen_fn=fake_urlopen_bad_magic)
    with pytest.raises(DriveDownloadFormatError, match="HDF5 magic"):
        run_sd1_batch_pipeline(
            frame_indices=[2],
            output_dir=tmp_path / "out2",
            cellname_mat_path=cellname_path,
            imaging_group_map=group_map,
            download_fn=dl_bad,
            staging_dir=tmp_path / "stage2",
            raw_archive_dir=tmp_path / "arch2",
            max_retries=3,
            retry_backoff_sec=0.0,
        )
    assert magic_attempts == 1  # Failed immediately without burning retries!


def test_hdf5_signature_accepts_offset0_and_matlab_v73_offset512() -> None:
    """Verify HDF5 magic check accepts pure HDF5 (offset 0) and MATLAB v7.3 userblock (offset 512)."""
    assert has_valid_hdf5_signature(HDF5_MAGIC + b"\x00" * 600) is True
    matlab_v73_header = b"MATLAB 7.3 MAT-file".ljust(512, b" ") + HDF5_MAGIC + b"\x00" * 16
    assert has_valid_hdf5_signature(matlab_v73_header) is True
    assert has_valid_hdf5_signature(b"<html>Drive virus scan</html>".ljust(600, b" ")) is False

    cfg = load_config()
    if cfg.standard_ds1_frame1_mat.is_file():
        verify_hdf5_magic(cfg.standard_ds1_frame1_mat)


def test_drive_ids_config_json_complete() -> None:
    """R2 #3: Drive file-ID mapping JSON exists in configs/ and covers frames 1..54."""
    json_path = find_repo_root() / "configs" / "standard_ds1_drive_ids.json"
    assert json_path.is_file()
    id_map, template = load_drive_file_id_map(json_path)
    assert sorted(id_map.keys()) == list(range(1, 55))
    assert "drive.usercontent.google.com/download" in template
    assert "confirm=t" in template


def test_real_standard_ds1_frame1_and_imaging_params() -> None:
    cfg = load_config()
    if not cfg.standard_ds1_frame1_mat.is_file() or not cfg.supplementary_data_1_xlsx.is_file():
        pytest.skip("Local Standard Dataset 1 or Supplementary Data 1 not available")

    img_df = read_imaging_parameters(cfg.supplementary_data_1_xlsx)
    assert len(img_df) == 46
    assert list(img_df["embryo"]) == list(EXPECTED_EMBRYOS_46)
    counts = img_df["imaging_group"].value_counts().sort_index().to_dict()
    assert counts == {1: 17, 2: 11, 3: 18}

    grp_map = dict(zip(img_df["embryo"], img_df["imaging_group"]))
    df1 = extract_standard_ds1_frame(
        dataset_mat_path=cfg.standard_ds1_frame1_mat,
        cellname_mat_path=cfg.standard_ds1_cellname_mat,
        frame_idx=1,
        imaging_group_map=grp_map,
    )
    val = validate_sd1_frame_df(df1, frame_idx=1)
    assert val["n_embryos"] == 46
    assert val["n_rows"] == 46 * 4
    assert set(val["cell_stats"].keys()) == {"ABa", "ABp", "EMS", "P2"}
    assert val["imaging_group_counts"] == {1: 17, 2: 11, 3: 18}

    assert -16.5 < val["cell_stats"]["ABa"]["ap_mean"] < -13.5
    assert 17.5 < val["cell_stats"]["P2"]["ap_mean"] < 20.5
    assert val["cell_stats"]["ABp"]["dv_mean"] > 0.0
    assert val["cell_stats"]["EMS"]["dv_mean"] < 0.0
