"""T7 & R2: Standard Dataset 1 (MATLAB v7.3 HDF5) nucleus extractor, raw `.npz` archive,
imaging parameters, and resilient batch download/extract pipeline.

HDF5 internal paths (verified on WorkSpace_CellName.mat and WorkSpace_Dataset_1.mat):
- WorkSpace_CellName.mat:
    /CellName               -> shape (1, 9), dtype=object (h5py.ref_dtype), 9 lineage sub-tables
    /CellName[0, slot]      -> 2D cell array of refs (e.g. (8, 256) for AB, (6, 32) for MS,
                               (5, 16) for E, (5, 16) for C, (4, 8) for D, (1, 1) for P3,
                               (2, 2) for P4/Z2/Z3, (1, 1) for EMS, (1, 1) for P2)
    leaf dataset            -> uint16 ASCII char codes for populated cell names, or float64 [[0.]] if empty

- WorkSpace_Dataset_<N>.mat:
    /Dataset                -> shape (1, 2), dtype=object (h5py.ref_dtype)
    /Dataset[0, 0]          -> NUCLEI ONLY: shape (46, 1) refs for Sample04..Sample49
      embryo_ref[0, slot]   -> 2D cell array matching /CellName[0, slot] shape exactly
        leaf dataset        -> shape (3, 1) float64 [dv, ap, lr] in um if present; (1, 1) [[0.]] if absent
    /Dataset[0, 1]          -> MEMBRANE VOXELS (3 x N_voxels, Sample04..20 only): NEVER READ!

Axis reordering without sign change (M0 spec v1.0 Section 4):
    raw MATLAB components [0, 1, 2] = [dv, ap, lr]
    output table columns  [ap, lr, dv] = [raw[1], raw[2], raw[0]]
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import h5py
import numpy as np
import openpyxl
import pandas as pd

from embryo4d.manifest import sha256_file

EXPECTED_EMBRYOS_46: tuple[str, ...] = tuple(f"Sample{i:02d}" for i in range(4, 50))
HDF5_MAGIC: bytes = b"\x89HDF\r\n\x1a\n"
# Standard HDF5 superblock offsets: 0 for pure HDF5, 512 for MATLAB v7.3 (.mat 512-byte userblock)
HDF5_SIGNATURE_OFFSETS: tuple[int, ...] = (0, 512)
HDF5_HEADER_PROBE_BYTES: int = 512 + len(HDF5_MAGIC)
DEFAULT_DRIVE_URL_TEMPLATE: str = (
    "https://drive.usercontent.google.com/download?id={file_id}&export=download&confirm=t"
)

# Imaging groups per project-plan-v1.1 Section 4.1
IMAGING_GROUP_RULES: dict[tuple[float, float], int] = {
    (1.390, 0.42): 1,  # Samples 04-20 (17 embryos)
    (1.542, 1.01): 2,  # Samples 21-25, 34-39 (11 embryos)
    (1.408, 0.71): 3,  # Samples 26-33, 40-49 (18 embryos)
}


class DriveDownloadFormatError(RuntimeError):
    """Non-retryable download format error (e.g. HTML confirmation page or invalid HDF5 header)."""


def has_valid_hdf5_signature(header: bytes) -> bool:
    """Return True if HDF5 magic appears at offset 0 (pure HDF5) or 512 (MATLAB v7.3 userblock)."""
    return any(
        header[off : off + len(HDF5_MAGIC)] == HDF5_MAGIC
        for off in HDF5_SIGNATURE_OFFSETS
    )


def verify_hdf5_magic(path: str | Path) -> None:
    """Verify the file has the 8-byte HDF5 signature at offset 0 or 512 (MATLAB v7.3)."""
    p = Path(path)
    with p.open("rb") as fh:
        header = fh.read(HDF5_HEADER_PROBE_BYTES)
    if not has_valid_hdf5_signature(header):
        raise DriveDownloadFormatError(
            f"Downloaded file {p} lacks HDF5 magic {HDF5_MAGIC!r} at offset 0 or 512; "
            f"leading bytes={header[:32]!r}"
        )


def load_drive_file_id_map(json_path: str | Path) -> tuple[dict[int, str], str]:
    """Load `{frame_idx: file_id}` and URL template from `configs/standard_ds1_drive_ids.json`."""
    raw = json.loads(Path(json_path).read_text(encoding="utf-8"))
    template = str(raw.get("download_url_template", DEFAULT_DRIVE_URL_TEMPLATE))
    frames_block = raw["frames"] if "frames" in raw else raw
    id_map: dict[int, str] = {}
    for k, v in frames_block.items():
        frame_idx = int(k)
        file_id = str(v["file_id"]) if isinstance(v, dict) else str(v)
        id_map[frame_idx] = file_id
    return id_map, template


def classify_imaging_group(dt_min: float, dz_um: float) -> int:
    """Map (dt_min, dz_um) to imaging group 1, 2, or 3 per v1.1 Section 4.1."""
    for (ref_dt, ref_dz), group_id in IMAGING_GROUP_RULES.items():
        if abs(dt_min - ref_dt) < 1e-3 and abs(dz_um - ref_dz) < 1e-2:
            return group_id
    raise ValueError(f"Unknown imaging group parameters: dt_min={dt_min}, dz_um={dz_um}")


def read_imaging_parameters(xlsx_path: str | Path) -> pd.DataFrame:
    """Parse Supplementary Data 1 (Samples 04-49) via openpyxl into 46-embryo parameter table."""
    wb = openpyxl.load_workbook(str(xlsx_path), data_only=True)
    ws = wb[wb.sheetnames[0]]

    rows: list[dict[str, Any]] = []
    sample_re = re.compile(r"^Sample\s*0*(\d+)$", re.IGNORECASE)
    for row in ws.iter_rows(values_only=True):
        if not row or row[0] is None:
            continue
        m = sample_re.match(str(row[0]).strip())
        if not m:
            continue
        num = int(m.group(1))
        if not (4 <= num <= 49):
            continue
        dt_min = float(row[1])
        dz_um = float(row[2])
        term_frame = int(round(float(row[3]))) if row[3] is not None else -1
        term_cells = int(round(float(row[4]))) if row[4] is not None else -1
        usage = str(row[7]).strip() if len(row) > 7 and row[7] is not None else ""
        group_id = classify_imaging_group(dt_min, dz_um)
        rows.append(
            {
                "embryo": f"Sample{num:02d}",
                "dt_min": dt_min,
                "dz_um": dz_um,
                "terminal_frame": term_frame,
                "terminal_cells": term_cells,
                "imaging_group": group_id,
                "usage": usage,
            }
        )

    df = pd.DataFrame(rows).sort_values("embryo", kind="mergesort").reset_index(drop=True)
    if list(df["embryo"]) != list(EXPECTED_EMBRYOS_46):
        raise ValueError(
            f"Expected 46 embryos Sample04..Sample49 in {xlsx_path}, got {len(df)} embryos"
        )
    return df


def read_cellname_templates(cellname_mat_path: str | Path) -> list[dict[tuple[int, int], str]]:
    """Read `/CellName` (1, 9) lookup tables from `WorkSpace_CellName.mat`.

    Returns a list of 9 dicts mapping 2D index `(r, c)` -> Sulston cell name.
    """
    tables: list[dict[tuple[int, int], str]] = []
    with h5py.File(str(cellname_mat_path), "r") as f:
        cn_refs = f["CellName"][()]
        n_slots = cn_refs.size
        for s in range(n_slots):
            slot_refs = f[cn_refs.flat[s]][()]
            slot_map: dict[tuple[int, int], str] = {}
            for idx in np.ndindex(slot_refs.shape):
                leaf = f[slot_refs[idx]]
                if leaf.dtype == np.uint16 and leaf.size > 0:
                    name = "".join(chr(int(c)) for c in np.asarray(leaf).ravel()).strip()
                    if name:
                        slot_map[idx] = name
            tables.append(slot_map)
    return tables


def extract_raw_nuclei_arrays(
    dataset_mat_path: str | Path,
    cellname_mat_path: str | Path,
    frame_idx: int,
) -> dict[str, np.ndarray]:
    """Losslessly extract raw nucleus coordinates, indices, and cell names from `/Dataset[0, 0]`.

    Strictly reads ONLY `/Dataset[0, 0]` (nuclei); never dereferences `/Dataset[0, 1]` (membranes).
    Preserves raw MATLAB float64 `[dv, ap, lr]` vectors (including any non-finite values if present)
    along with `(embryo_idx, embryo, slot_idx, row_idx, col_idx, cell)` for lossless `.npz` archiving.
    """
    cellname_tables = read_cellname_templates(cellname_mat_path)

    emb_indices: list[int] = []
    emb_names: list[str] = []
    slot_indices: list[int] = []
    row_indices: list[int] = []
    col_indices: list[int] = []
    cell_names: list[str] = []
    raw_coords: list[np.ndarray] = []

    with h5py.File(str(dataset_mat_path), "r") as f:
        ds_top = f["Dataset"][()]  # shape (1, 2); [0, 0] is nuclei, [0, 1] is membrane
        nuc_embryos_refs = f[ds_top[0, 0]][()]  # shape (46, 1)
        if nuc_embryos_refs.size != 46:
            raise ValueError(
                f"Expected 46 embryos in /Dataset[0, 0] of {dataset_mat_path}, got {nuc_embryos_refs.size}"
            )

        for emb_idx in range(46):
            embryo = f"Sample{emb_idx + 4:02d}"
            emb_slots = f[nuc_embryos_refs.flat[emb_idx]][()]  # shape (1, 9)
            if emb_slots.size != len(cellname_tables):
                raise ValueError(
                    f"{embryo}: slot count {emb_slots.size} != CellName slots {len(cellname_tables)}"
                )

            for slot_idx, slot_map in enumerate(cellname_tables):
                if not slot_map:
                    continue
                coord_grid = f[emb_slots.flat[slot_idx]][()]
                for pos_idx, cell_name in slot_map.items():
                    leaf = f[coord_grid[pos_idx]]
                    if leaf.size == 3:
                        raw = np.asarray(leaf, dtype=np.float64).ravel()
                        emb_indices.append(emb_idx)
                        emb_names.append(embryo)
                        slot_indices.append(slot_idx)
                        row_indices.append(int(pos_idx[0]))
                        col_indices.append(int(pos_idx[1]))
                        cell_names.append(cell_name)
                        raw_coords.append(raw)
                    elif leaf.size not in (0, 1) and leaf.dtype != np.uint64:
                        raise ValueError(
                            f"Unexpected nucleus leaf shape={leaf.shape}, dtype={leaf.dtype} "
                            f"at {embryo} slot={slot_idx} pos={pos_idx} cell={cell_name}"
                        )

    coords_arr = (
        np.vstack(raw_coords).astype(np.float64)
        if raw_coords
        else np.empty((0, 3), dtype=np.float64)
    )
    return {
        "frame_idx": np.array(int(frame_idx), dtype=np.int64),
        "embryo_idx": np.asarray(emb_indices, dtype=np.int32),
        "embryo": np.asarray(emb_names, dtype=str),
        "slot_idx": np.asarray(slot_indices, dtype=np.int32),
        "row_idx": np.asarray(row_indices, dtype=np.int32),
        "col_idx": np.asarray(col_indices, dtype=np.int32),
        "cell": np.asarray(cell_names, dtype=str),
        "raw_coords": coords_arr,
    }


def save_raw_nuclei_npz(raw_arrays: dict[str, np.ndarray], npz_path: str | Path) -> Path:
    """Atomically save lossless raw `/Dataset[0, 0]` nucleus arrays to a compressed `.npz` archive."""
    dest = Path(npz_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.parent / f".{dest.stem}.tmp.npz"
    np.savez_compressed(tmp, **raw_arrays)
    tmp.replace(dest)
    return dest


def dataframe_from_raw_nuclei(
    raw_arrays: dict[str, np.ndarray],
    imaging_group_map: dict[str, int],
) -> pd.DataFrame:
    """Convert raw `/Dataset[0, 0]` arrays into canonical Standard Dataset 1 CSV DataFrame.

    Reorders MATLAB `[dv, ap, lr]` -> `[ap, lr, dv]` with no sign changes and drops non-finite entries.
    Output columns: `embryo`, `frame_idx`, `imaging_group`, `cell`, `ap`, `lr`, `dv`.
    """
    frame_idx = int(np.asarray(raw_arrays["frame_idx"]).item())
    embryos = raw_arrays["embryo"]
    cells = raw_arrays["cell"]
    coords = np.asarray(raw_arrays["raw_coords"], dtype=np.float64)

    rows: list[tuple[str, int, int, str, float, float, float]] = []
    for i in range(len(coords)):
        dv_val, ap_val, lr_val = float(coords[i, 0]), float(coords[i, 1]), float(coords[i, 2])
        if np.all(np.isfinite([ap_val, lr_val, dv_val])):
            emb = str(embryos[i])
            rows.append((emb, frame_idx, int(imaging_group_map[emb]), str(cells[i]), ap_val, lr_val, dv_val))

    df = pd.DataFrame(
        rows,
        columns=["embryo", "frame_idx", "imaging_group", "cell", "ap", "lr", "dv"],
    )
    df = df.sort_values(["embryo", "cell"], kind="mergesort").reset_index(drop=True)
    return df


def extract_frame_from_raw_npz(
    npz_path: str | Path,
    imaging_group_map: dict[str, int],
) -> pd.DataFrame:
    """Re-extract a canonical Standard Dataset 1 frame DataFrame from a saved `.npz` raw archive."""
    with np.load(str(npz_path), allow_pickle=False) as data:
        raw_arrays = {k: data[k] for k in data.files}
    return dataframe_from_raw_nuclei(raw_arrays, imaging_group_map=imaging_group_map)


def extract_standard_ds1_frame(
    dataset_mat_path: str | Path,
    cellname_mat_path: str | Path,
    frame_idx: int,
    imaging_group_map: dict[str, int],
) -> pd.DataFrame:
    """Extract normalized nucleus positions from one `WorkSpace_Dataset_NN.mat` file.

    Strictly reads ONLY `/Dataset[0, 0]` (nuclei); never dereferences `/Dataset[0, 1]` (membranes).
    Output columns: `embryo`, `frame_idx`, `imaging_group`, `cell`, `ap`, `lr`, `dv`.
    """
    raw_arrays = extract_raw_nuclei_arrays(
        dataset_mat_path=dataset_mat_path,
        cellname_mat_path=cellname_mat_path,
        frame_idx=frame_idx,
    )
    return dataframe_from_raw_nuclei(raw_arrays, imaging_group_map=imaging_group_map)


def validate_sd1_frame_df(df: pd.DataFrame, frame_idx: int) -> dict[str, Any]:
    """Validate an extracted Standard Dataset 1 frame DataFrame and return summary stats."""
    embryos = sorted(df["embryo"].unique().tolist())
    if embryos != list(EXPECTED_EMBRYOS_46):
        raise ValueError(
            f"Frame {frame_idx}: embryo IDs mismatch (got {len(embryos)}, expected 46 Sample04..Sample49)"
        )
    if df[["ap", "lr", "dv"]].isna().any().any():
        raise ValueError(f"Frame {frame_idx}: NaN coordinates detected")
    if df.duplicated(subset=["embryo", "cell"]).any():
        raise ValueError(f"Frame {frame_idx}: duplicate (embryo, cell) rows detected")

    group_counts = (
        df.drop_duplicates("embryo")["imaging_group"].value_counts().sort_index().to_dict()
    )
    cell_stats: dict[str, dict[str, float | int]] = {}
    for cell, grp in df.groupby("cell", sort=True):
        cell_stats[str(cell)] = {
            "n": int(len(grp)),
            "ap_mean": float(grp["ap"].mean()),
            "ap_std": float(grp["ap"].std(ddof=1)) if len(grp) > 1 else 0.0,
            "lr_mean": float(grp["lr"].mean()),
            "lr_std": float(grp["lr"].std(ddof=1)) if len(grp) > 1 else 0.0,
            "dv_mean": float(grp["dv"].mean()),
            "dv_std": float(grp["dv"].std(ddof=1)) if len(grp) > 1 else 0.0,
        }

    return {
        "frame_idx": int(frame_idx),
        "n_rows": int(len(df)),
        "n_embryos": len(embryos),
        "n_unique_cells": int(df["cell"].nunique()),
        "imaging_group_counts": {int(k): int(v) for k, v in group_counts.items()},
        "cell_stats": cell_stats,
    }


@dataclass(frozen=True)
class BatchFrameRecord:
    """Audit record for one frame processed by the SD1 batch pipeline."""

    frame_idx: int
    status: str  # "processed" | "skipped_existing" | "reextracted_from_npz"
    mat_sha256: str | None
    npz_path: str | None
    npz_sha256: str | None
    csv_path: str
    csv_sha256: str
    n_rows: int
    n_embryos: int


def run_sd1_batch_pipeline(
    frame_indices: list[int],
    output_dir: str | Path,
    cellname_mat_path: str | Path,
    imaging_group_map: dict[str, int],
    download_fn: Callable[[int, Path], Path],
    staging_dir: str | Path,
    raw_archive_dir: str | Path | None = None,
    ledger_path: str | Path | None = None,
    max_retries: int = 3,
    retry_backoff_sec: float = 2.0,
    delete_mat_after_extract: bool = True,
) -> list[BatchFrameRecord]:
    """Download -> verify HDF5 header -> hash `.mat` -> archive lossless raw `.npz` ->
    extract & validate CSV -> record SHA256 ledger -> delete `.mat`, with resume support.

    Non-retryable `DriveDownloadFormatError` (e.g. HTML confirmation page or invalid HDF5 magic)
    fails immediately without burning retries.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stage_dir = Path(staging_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)

    archive_dir = (
        Path(raw_archive_dir)
        if raw_archive_dir is not None
        else (out_dir.parent.parent / "raw_archive" / "standard_ds1")
    )
    archive_dir.mkdir(parents=True, exist_ok=True)

    ledger_file = Path(ledger_path) if ledger_path is not None else (out_dir / "batch_sha256_ledger.json")
    ledger: dict[str, dict[str, Any]] = {}
    if ledger_file.is_file():
        ledger = json.loads(ledger_file.read_text(encoding="utf-8"))

    records: list[BatchFrameRecord] = []
    for frame_idx in frame_indices:
        csv_path = out_dir / f"frame_{frame_idx:02d}.csv"
        npz_path = archive_dir / f"raw_nuclei_frame_{frame_idx:02d}.npz"
        key = f"frame_{frame_idx:02d}"

        # Resume check: skip if CSV exists and passes validation AND raw .npz archive exists
        if csv_path.is_file() and npz_path.is_file():
            try:
                existing_df = pd.read_csv(csv_path)
                val_info = validate_sd1_frame_df(existing_df, frame_idx=frame_idx)
                csv_hash = sha256_file(csv_path)
                npz_hash = sha256_file(npz_path)
                mat_hash = ledger.get(key, {}).get("mat_sha256")
                rec = BatchFrameRecord(
                    frame_idx=frame_idx,
                    status="skipped_existing",
                    mat_sha256=mat_hash,
                    npz_path=str(npz_path),
                    npz_sha256=npz_hash,
                    csv_path=str(csv_path),
                    csv_sha256=csv_hash,
                    n_rows=val_info["n_rows"],
                    n_embryos=val_info["n_embryos"],
                )
                records.append(rec)
                continue
            except Exception:
                csv_path.unlink(missing_ok=True)

        # Download with retry backoff (DO NOT retry DriveDownloadFormatError)
        mat_dest = stage_dir / f"WorkSpace_Dataset_{frame_idx}.mat"
        last_err: Exception | None = None
        downloaded_path: Path | None = None
        for attempt in range(1, max_retries + 1):
            try:
                downloaded_path = Path(download_fn(frame_idx, mat_dest))
                if not downloaded_path.is_file():
                    raise FileNotFoundError(f"Downloader did not produce {downloaded_path}")
                verify_hdf5_magic(downloaded_path)
                break
            except DriveDownloadFormatError:
                if mat_dest.is_file():
                    mat_dest.unlink(missing_ok=True)
                if downloaded_path is not None and downloaded_path.is_file():
                    downloaded_path.unlink(missing_ok=True)
                raise
            except Exception as exc:
                last_err = exc
                downloaded_path = None
                if attempt < max_retries:
                    time.sleep(retry_backoff_sec * attempt)
        if downloaded_path is None:
            raise RuntimeError(f"Failed to download frame {frame_idx} after {max_retries} attempts") from last_err

        try:
            mat_hash = sha256_file(downloaded_path)
            raw_arrays = extract_raw_nuclei_arrays(
                dataset_mat_path=downloaded_path,
                cellname_mat_path=cellname_mat_path,
                frame_idx=frame_idx,
            )
            # R2 #1: Save lossless raw nucleus archive BEFORE deleting .mat
            save_raw_nuclei_npz(raw_arrays, npz_path)
            npz_hash = sha256_file(npz_path)

            df = dataframe_from_raw_nuclei(raw_arrays, imaging_group_map=imaging_group_map)
            val_info = validate_sd1_frame_df(df, frame_idx=frame_idx)

            tmp_csv = out_dir / f".frame_{frame_idx:02d}.csv.tmp"
            df.to_csv(tmp_csv, index=False)
            tmp_csv.replace(csv_path)
            csv_hash = sha256_file(csv_path)

            ledger[key] = {
                "frame_idx": frame_idx,
                "mat_sha256": mat_hash,
                "npz_path": str(npz_path),
                "npz_sha256": npz_hash,
                "csv_path": str(csv_path),
                "csv_sha256": csv_hash,
                "n_rows": val_info["n_rows"],
                "n_embryos": val_info["n_embryos"],
                "n_unique_cells": val_info["n_unique_cells"],
            }
            ledger_file.write_text(
                json.dumps(ledger, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
            records.append(
                BatchFrameRecord(
                    frame_idx=frame_idx,
                    status="processed",
                    mat_sha256=mat_hash,
                    npz_path=str(npz_path),
                    npz_sha256=npz_hash,
                    csv_path=str(csv_path),
                    csv_sha256=csv_hash,
                    n_rows=val_info["n_rows"],
                    n_embryos=val_info["n_embryos"],
                )
            )
        finally:
            if delete_mat_after_extract and downloaded_path.is_file():
                downloaded_path.unlink()

    return records
