#!/usr/bin/env python3
"""T7 & R2 batch script: sequentially download -> verify HDF5 header -> hash `.mat` ->
archive lossless raw nuclei `.npz` -> extract & validate CSV -> delete `.mat`,
with resume support, SHA256 ledger, and `--reextract-from-npz` offline re-extraction.

Download robustness (R2 #4):
- Uses `https://drive.usercontent.google.com/download?id=<id>&export=download&confirm=t`
  loaded from `configs/standard_ds1_drive_ids.json` (no file IDs hardcoded in code).
- Immediately fails with `DriveDownloadFormatError` (no retries) if response `Content-Type`
  is `text/html` or if leading 8 bytes do not match the HDF5 signature `\\x89HDF\\r\\n\\x1a\\n`.
"""

from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path
from typing import Callable

from embryo4d.config import load_config
from embryo4d.io.standard_ds1 import (
    BatchFrameRecord,
    DEFAULT_DRIVE_URL_TEMPLATE,
    DriveDownloadFormatError,
    HDF5_HEADER_PROBE_BYTES,
    HDF5_MAGIC,
    extract_frame_from_raw_npz,
    has_valid_hdf5_signature,
    load_drive_file_id_map,
    read_imaging_parameters,
    run_sd1_batch_pipeline,
    validate_sd1_frame_df,
)
from embryo4d.manifest import create_run_dir, hash_paths, sha256_file, write_manifest


def make_http_downloader(
    url_map: dict[int, str],
    timeout_sec: float = 300.0,
    urlopen_fn: Callable[..., object] = urllib.request.urlopen,
):
    """Build a streaming HTTP downloader for `{frame_idx: direct_url}` with HTML & HDF5 checks."""

    def _download(frame_idx: int, dest_path: Path) -> Path:
        if frame_idx not in url_map:
            raise KeyError(f"No download URL configured for frame {frame_idx}")
        url = url_map[frame_idx]
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = dest_path.with_suffix(dest_path.suffix + ".part")
        req = urllib.request.Request(url, headers={"User-Agent": "embryo4d/0.1"})

        with urlopen_fn(req, timeout=timeout_sec) as resp:  # type: ignore[operator]
            headers = getattr(resp, "headers", None)
            content_type = ""
            if headers is not None:
                content_type = str(headers.get("Content-Type", "")).lower()
            if "text/html" in content_type:
                snippet = resp.read(256)
                raise DriveDownloadFormatError(
                    f"Frame {frame_idx}: server returned text/html instead of HDF5 .mat "
                    f"(url={url}, content_type={content_type!r}, preview={snippet[:120]!r})"
                )

            # Inspect leading 520 bytes (offset 0 pure HDF5 or offset 512 MATLAB v7.3 userblock)
            # BEFORE streaming ~500 MB to disk
            head = b""
            while len(head) < HDF5_HEADER_PROBE_BYTES:
                piece = resp.read(HDF5_HEADER_PROBE_BYTES - len(head))
                if not piece:
                    break
                head += piece
            if not has_valid_hdf5_signature(head):
                raise DriveDownloadFormatError(
                    f"Frame {frame_idx}: response lacks HDF5 magic {HDF5_MAGIC!r} at offset 0 or 512; "
                    f"leading bytes={head[:32]!r} (url={url}, content_type={content_type!r})"
                )

            try:
                with tmp_path.open("wb") as fh:
                    fh.write(head)
                    while True:
                        chunk = resp.read(1 << 20)
                        if not chunk:
                            break
                        fh.write(chunk)
            except Exception:
                tmp_path.unlink(missing_ok=True)
                raise

        tmp_path.replace(dest_path)
        return dest_path

    return _download


def build_drive_url_map(
    drive_ids_json: str | Path,
) -> dict[int, str]:
    """Resolve `{frame_idx: download_url}` from `configs/standard_ds1_drive_ids.json`."""
    id_map, template = load_drive_file_id_map(drive_ids_json)
    return {frame_idx: template.format(file_id=fid) for frame_idx, fid in id_map.items()}


def reextract_frames_from_npz(
    frame_indices: list[int],
    raw_archive_dir: Path,
    output_dir: Path,
    imaging_group_map: dict[str, int],
) -> list[BatchFrameRecord]:
    """Re-extract `frame_NN.csv` files directly from saved lossless `.npz` raw archives."""
    output_dir.mkdir(parents=True, exist_ok=True)
    records: list[BatchFrameRecord] = []
    for frame_idx in frame_indices:
        npz_path = raw_archive_dir / f"raw_nuclei_frame_{frame_idx:02d}.npz"
        if not npz_path.is_file():
            raise FileNotFoundError(f"Missing raw archive {npz_path}")
        df = extract_frame_from_raw_npz(npz_path, imaging_group_map=imaging_group_map)
        val_info = validate_sd1_frame_df(df, frame_idx=frame_idx)
        csv_path = output_dir / f"frame_{frame_idx:02d}.csv"
        tmp_csv = output_dir / f".frame_{frame_idx:02d}.csv.tmp"
        df.to_csv(tmp_csv, index=False)
        tmp_csv.replace(csv_path)
        records.append(
            BatchFrameRecord(
                frame_idx=frame_idx,
                status="reextracted_from_npz",
                mat_sha256=None,
                npz_path=str(npz_path),
                npz_sha256=sha256_file(npz_path),
                csv_path=str(csv_path),
                csv_sha256=sha256_file(csv_path),
                n_rows=val_info["n_rows"],
                n_embryos=val_info["n_embryos"],
            )
        )
    return records


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Batch download, archive raw .npz, extract CSV, validate, and delete Standard Dataset 1 .mat files."
    )
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config.")
    parser.add_argument(
        "--drive-ids-json",
        type=str,
        default="configs/standard_ds1_drive_ids.json",
        help="JSON mapping frame index to Google Drive file ID (default: configs/standard_ds1_drive_ids.json).",
    )
    parser.add_argument(
        "--url-map-json",
        type=str,
        default=None,
        help="Optional JSON mapping frame index directly to full download URL (overrides --drive-ids-json).",
    )
    parser.add_argument(
        "--raw-archive-dir",
        type=str,
        default=None,
        help="Directory for permanent lossless raw_nuclei_frame_NN.npz archives (default: data/raw_archive/standard_ds1).",
    )
    parser.add_argument(
        "--reextract-from-npz",
        action="store_true",
        help="Offline mode: re-extract frame_NN.csv directly from saved raw_nuclei_frame_NN.npz archives.",
    )
    parser.add_argument(
        "--frames",
        type=int,
        nargs="+",
        default=list(range(2, 55)),
        help="Frame indices to process (default: 2..54).",
    )
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--retry-backoff-sec", type=float, default=5.0)
    args = parser.parse_args()

    cfg = load_config(args.config)
    imaging_df = read_imaging_parameters(cfg.supplementary_data_1_xlsx)
    imaging_group_map = dict(zip(imaging_df["embryo"], imaging_df["imaging_group"]))

    out_dir = cfg.derived_dir / "standard_ds1"
    raw_archive_dir = (
        Path(args.raw_archive_dir).resolve()
        if args.raw_archive_dir
        else (cfg.repo_root / "data" / "raw_archive" / "standard_ds1")
    )
    run_dir = create_run_dir(cfg.runs_dir, "batch_standard_ds1")

    if args.reextract_from_npz:
        records = reextract_frames_from_npz(
            frame_indices=args.frames,
            raw_archive_dir=raw_archive_dir,
            output_dir=out_dir,
            imaging_group_map=imaging_group_map,
        )
        in_hashes = hash_paths(
            [cfg.supplementary_data_1_xlsx] + [Path(r.npz_path) for r in records if r.npz_path]
        )
        out_hashes = hash_paths([Path(r.csv_path) for r in records])
        manifest_path = write_manifest(
            run_dir=run_dir,
            script_name="batch_standard_ds1",
            repo_root=cfg.repo_root,
            params={"mode": "reextract_from_npz", "frames": args.frames},
            input_hashes=in_hashes,
            output_hashes=out_hashes,
            extra={"records": [r.__dict__ for r in records]},
        )
        print(f"Re-extracted {len(records)} frames from .npz archives. Manifest: {manifest_path}")
        return

    if args.url_map_json:
        map_path = Path(args.url_map_json).resolve()
        raw_map = json.loads(map_path.read_text(encoding="utf-8"))
        url_map = {int(k): str(v) for k, v in raw_map.items()}
    else:
        map_path = Path(args.drive_ids_json)
        if not map_path.is_absolute():
            map_path = (cfg.repo_root / map_path).resolve()
        url_map = build_drive_url_map(map_path)

    staging_dir = run_dir / "staging"
    ledger_path = out_dir / "batch_sha256_ledger.json"

    records = run_sd1_batch_pipeline(
        frame_indices=args.frames,
        output_dir=out_dir,
        cellname_mat_path=cfg.standard_ds1_cellname_mat,
        imaging_group_map=imaging_group_map,
        download_fn=make_http_downloader(url_map),
        staging_dir=staging_dir,
        raw_archive_dir=raw_archive_dir,
        ledger_path=ledger_path,
        max_retries=args.max_retries,
        retry_backoff_sec=args.retry_backoff_sec,
        delete_mat_after_extract=True,
    )

    in_hashes = hash_paths(
        [cfg.standard_ds1_cellname_mat, cfg.supplementary_data_1_xlsx, map_path]
    )
    out_paths = [Path(r.csv_path) for r in records] + [ledger_path]
    out_paths.extend(Path(r.npz_path) for r in records if r.npz_path)
    manifest_path = write_manifest(
        run_dir=run_dir,
        script_name="batch_standard_ds1",
        repo_root=cfg.repo_root,
        params={
            "mode": "download_and_extract",
            "frames": args.frames,
            "max_retries": args.max_retries,
            "url_template": DEFAULT_DRIVE_URL_TEMPLATE,
        },
        input_hashes=in_hashes,
        output_hashes=hash_paths(out_paths),
        extra={"records": [r.__dict__ for r in records]},
    )
    for r in records:
        print(
            f"Frame {r.frame_idx:02d} [{r.status}]: rows={r.n_rows}, embryos={r.n_embryos}, "
            f"mat_sha256={str(r.mat_sha256)[:16]}, npz_sha256={str(r.npz_sha256)[:16]}, "
            f"csv_sha256={r.csv_sha256[:16]}"
        )
    print(f"Processed {len(records)} frames. Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
