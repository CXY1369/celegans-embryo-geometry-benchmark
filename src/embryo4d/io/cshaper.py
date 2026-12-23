"""Readers for CShaper CD, SegCell, name_dictionary, DataSet G CSVs, TPCell, and LostCell.

Format rules (per M0 spec v1.0 Section 1):
- CD files have columns `Cell Time Z X Y` (Z first) and MUST be read by column name.
- CD integrity hashes are checked against `CD/SHA256SUMS` in the same directory.
- SegCell NIfTI files MUST use voxel indices (i, j, k) * 0.25 um and ignore affine/sform/pixdim.
- SegCell directories contain `.DS_Store`; match only `SampleXX_NNN_segCell.nii.gz`.
- `name_dictionary.csv` has a malformed first line `,0` (background); skip row 0.
- Volume, surface, and contact (Stat) CSVs MUST come from DataSet G (1-based frames, um^3/um^2),
  never from CHACAM VolumeAndSurface/ContactInterface.
- TPCell and LostCell files contain comma-separated integer IDs decoded via `name_dictionary.csv`;
  empty LostCell frames contain only a newline.
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

from embryo4d.manifest import parse_sha256sums, sha256_file


def read_name_dictionary(path: str | Path) -> dict[int, str]:
    """Read `name_dictionary.csv`, skipping the first `,0` background line."""
    p = Path(path)
    mapping: dict[int, str] = {}
    with p.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader, None)
        if header is None:
            raise ValueError(f"Empty name dictionary file: {p}")
        # Verify we are skipping the expected malformed `,0` header row
        if not (len(header) >= 2 and header[0].strip() == "" and header[1].strip() == "0"):
            raise ValueError(
                f"Unexpected first row in name_dictionary.csv ({p}): {header!r}; expected ['', '0']"
            )
        for row_num, row in enumerate(reader, start=2):
            if not row or all(cell.strip() == "" for cell in row):
                continue
            if len(row) < 2:
                raise ValueError(f"Malformed row {row_num} in {p}: {row!r}")
            label = int(row[0].strip())
            name = row[1].strip()
            if label in mapping:
                raise ValueError(f"Duplicate label {label} in {p}")
            mapping[label] = name
    return mapping


def read_cd(path: str | Path) -> pd.DataFrame:
    """Read a CShaper CD nucleus file strictly by header column names.

    Returns a DataFrame with columns: `cell`, `frame`, `cd_x`, `cd_y`, `cd_z`.
    """
    p = Path(path)
    df = pd.read_csv(p, sep=r"\s+", engine="python")
    df.columns = [str(c).strip() for c in df.columns]
    required = {"Cell", "Time", "Z", "X", "Y"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CD file {p} missing required columns {sorted(missing)}; found {list(df.columns)}")

    out = pd.DataFrame(
        {
            "cell": df["Cell"].astype(str).str.strip(),
            "frame": df["Time"].astype(np.int64),
            "cd_x": df["X"].astype(np.float64),
            "cd_y": df["Y"].astype(np.float64),
            "cd_z": df["Z"].astype(np.float64),
        }
    )
    return out


def verify_cd_sha256(cd_dir: str | Path, embryos: list[str] | tuple[str, ...] | None = None) -> dict[str, dict[str, object]]:
    """Verify CD files against `CD/SHA256SUMS` in `cd_dir`."""
    cd_path = Path(cd_dir)
    sums_path = cd_path / "SHA256SUMS"
    expected = parse_sha256sums(sums_path)

    filenames = (
        [f"CD{emb}.txt" for emb in embryos]
        if embryos is not None
        else sorted(expected.keys())
    )
    report: dict[str, dict[str, object]] = {}
    for fname in filenames:
        fpath = cd_path / fname
        actual = sha256_file(fpath)
        exp = expected.get(fname)
        report[fname] = {
            "path": str(fpath),
            "expected": exp,
            "actual": actual,
            "match": exp is not None and actual == exp,
        }
    return report


def list_segcell_files(dataset_g_dir: str | Path, embryo: str) -> dict[int, Path]:
    """List SegCell NIfTI files for an embryo, keyed by 1-based frame index.

    Strictly matches `<embryo>_<NNN>_segCell.nii.gz`, skipping `.DS_Store` and any other files.
    """
    seg_dir = Path(dataset_g_dir) / embryo / "SegCell"
    pattern = re.compile(rf"^{re.escape(embryo)}_(\d+)_segCell\.nii\.gz$")
    files: dict[int, Path] = {}
    for entry in sorted(seg_dir.iterdir()):
        if not entry.is_file():
            continue
        m = pattern.match(entry.name)
        if m:
            frame = int(m.group(1))
            files[frame] = entry
    return dict(sorted(files.items()))


def read_segcell_labels(path: str | Path) -> np.ndarray:
    """Read raw integer label array from a SegCell NIfTI file, ignoring affine/sform/pixdim."""
    img = nib.load(str(path))
    data = np.asarray(img.dataobj)
    if np.issubdtype(data.dtype, np.floating):
        return np.rint(data).astype(np.int32)
    return data.astype(np.int32, copy=False)


@dataclass(frozen=True)
class SegCellFrameStats:
    """Per-frame SegCell cell centroids, voxel counts, and foreground summary."""

    frame: int
    cells: list[tuple[str, int, float, float, float]]  # (cell, n_voxels, x_um, y_um, z_um)
    fg_n_voxels: int
    fg_centroid_um: tuple[float, float, float]
    unknown_labels: list[int]


def extract_segcell_frame_stats(
    path: str | Path,
    frame: int,
    name_dict: dict[int, str],
    voxel_um: float = 0.25,
) -> SegCellFrameStats:
    """Compute per-cell physical centroids (i, j, k) * voxel_um and foreground centroid."""
    img = nib.load(str(path))
    data = np.asarray(img.dataobj)
    shape = data.shape
    flat = data.ravel()
    nz = np.flatnonzero(flat > 0)
    if nz.size == 0:
        return SegCellFrameStats(
            frame=frame,
            cells=[],
            fg_n_voxels=0,
            fg_centroid_um=(float("nan"), float("nan"), float("nan")),
            unknown_labels=[],
        )

    fg_raw = flat[nz]
    vals = np.rint(fg_raw).astype(np.int32) if np.issubdtype(fg_raw.dtype, np.floating) else fg_raw.astype(np.int32, copy=False)
    ny, nz_dim = shape[1], shape[2]
    plane = ny * nz_dim
    ii = nz // plane
    rem = nz - ii * plane
    jj = rem // nz_dim
    kk = rem - jj * nz_dim

    fg_centroid = (
        float(ii.mean() * voxel_um),
        float(jj.mean() * voxel_um),
        float(kk.mean() * voxel_um),
    )

    uniq, inv = np.unique(vals, return_inverse=True)
    counts = np.bincount(inv)
    sum_i = np.bincount(inv, weights=ii.astype(np.float64))
    sum_j = np.bincount(inv, weights=jj.astype(np.float64))
    sum_k = np.bincount(inv, weights=kk.astype(np.float64))

    cells: list[tuple[str, int, float, float, float]] = []
    unknown: list[int] = []
    for idx, label_val in enumerate(uniq):
        lbl = int(label_val)
        c = int(counts[idx])
        cx = float((sum_i[idx] / c) * voxel_um)
        cy = float((sum_j[idx] / c) * voxel_um)
        cz = float((sum_k[idx] / c) * voxel_um)
        cell_name = name_dict.get(lbl)
        if cell_name is None:
            unknown.append(lbl)
            continue
        cells.append((cell_name, c, cx, cy, cz))

    return SegCellFrameStats(
        frame=frame,
        cells=cells,
        fg_n_voxels=int(nz.size),
        fg_centroid_um=fg_centroid,
        unknown_labels=unknown,
    )


def _read_dataset_g_matrix_csv(path: str | Path, kind: str) -> pd.DataFrame:
    """Read DataSet G `SampleXX_volume.csv` or `SampleXX_surface.csv` (1-based frame index)."""
    p = Path(path)
    df = pd.read_csv(p, index_col=0)
    df.index = df.index.astype(np.int64)
    df.index.name = "frame"
    df.columns = [str(c).strip() for c in df.columns]
    if len(df.index) == 0 or int(df.index[0]) != 1:
        raise ValueError(
            f"Expected 1-based frame index starting at 1 in DataSet G {kind} CSV {p}, "
            f"got first index {df.index[0] if len(df.index) else None!r} "
            "(check that you are not reading CHACAM 0-based voxel CSVs)"
        )
    return df


def read_volume_csv(path: str | Path) -> pd.DataFrame:
    """Read DataSet G `SampleXX_volume.csv` (frame 1..T, values in um^3)."""
    return _read_dataset_g_matrix_csv(path, kind="volume")


def read_surface_csv(path: str | Path) -> pd.DataFrame:
    """Read DataSet G `SampleXX_surface.csv` (frame 1..T, values in um^2)."""
    return _read_dataset_g_matrix_csv(path, kind="surface")


def read_stat_csv(path: str | Path) -> pd.DataFrame:
    """Read DataSet G `SampleXX_Stat.csv` (contact surface area table: cell1, cell2, 1..T)."""
    p = Path(path)
    df = pd.read_csv(p)
    df.columns = [str(c).strip() for c in df.columns]
    if list(df.columns[:2]) != ["cell1", "cell2"]:
        raise ValueError(
            f"Expected DataSet G Stat CSV with first two columns ['cell1', 'cell2'] in {p}, "
            f"got {list(df.columns[:5])!r} (check that you are not reading transposed CHACAM Stat CSV)"
        )
    df["cell1"] = df["cell1"].astype(str).str.strip()
    df["cell2"] = df["cell2"].astype(str).str.strip()
    return df


def read_id_list_file(path: str | Path, name_dict: dict[int, str]) -> list[str]:
    """Read a comma-separated integer ID file (TPCell or LostCell) and decode to cell names."""
    p = Path(path)
    text = p.read_text(encoding="utf-8").strip()
    if not text:
        return []
    names: list[str] = []
    for tok in text.split(","):
        tok = tok.strip()
        if not tok:
            continue
        lbl = int(tok)
        if lbl not in name_dict:
            raise KeyError(f"Label {lbl} in {p} not found in name_dictionary")
        names.append(name_dict[lbl])
    return names


def read_tpcell_dir(
    dataset_g_dir: str | Path, embryo: str, name_dict: dict[int, str]
) -> dict[int, set[str]]:
    """Read all `TPCell/<embryo>_<NNN>_cells.txt` files into {frame: set(cell_names)}."""
    tp_dir = Path(dataset_g_dir) / embryo / "TPCell"
    pattern = re.compile(rf"^{re.escape(embryo)}_(\d+)_cells\.txt$")
    out: dict[int, set[str]] = {}
    for entry in sorted(tp_dir.iterdir()):
        if not entry.is_file():
            continue
        m = pattern.match(entry.name)
        if m:
            frame = int(m.group(1))
            out[frame] = set(read_id_list_file(entry, name_dict))
    return dict(sorted(out.items()))


def read_lostcell_dir(
    dataset_g_dir: str | Path, embryo: str, name_dict: dict[int, str]
) -> dict[int, set[str]]:
    """Read all `LostCell/<embryo>_<NNN>_lostCell.txt` files into {frame: set(cell_names)}."""
    lost_dir = Path(dataset_g_dir) / embryo / "LostCell"
    pattern = re.compile(rf"^{re.escape(embryo)}_(\d+)_lostCell\.txt$")
    out: dict[int, set[str]] = {}
    for entry in sorted(lost_dir.iterdir()):
        if not entry.is_file():
            continue
        m = pattern.match(entry.name)
        if m:
            frame = int(m.group(1))
            out[frame] = set(read_id_list_file(entry, name_dict))
    return dict(sorted(out.items()))
