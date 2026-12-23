"""CMap Dataset E reader and pre-opening metadata."""
from __future__ import annotations

from collections import Counter
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
import json
from math import isfinite
import os
from pathlib import Path
import re

import pandas as pd

from embryo4d.baselines.base import TrainTables, prepare_train_tables
from embryo4d.eval.constants import STAGES_MIN, select_eval_frames
from embryo4d.events.lineage import build_embryo_cells_and_events, parse_cell_name
from embryo4d.manifest import sha256_file
from embryo4d.registration.body_axes import FOUR_CELLS, compute_body_axis_transform, find_t0_and_axis_frames

from .cmap_version import V2
from .du2019 import (
    AxisGeometryError, DuAxes, DuEmbryo, DuTables, SealedDataError, _geometry_reason,
    chirality_pairs, concat_du,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
RAW_DIR = REPO_ROOT / "data/raw_archive/cmap_nucloc_E"
MANIFEST = REPO_ROOT / "data/raw_archive/cmap_nucloc_E.manifest.sha256"
MANIFEST_SHA256 = "9ccda77205da50a8302e67c470b3e7761a5c7ff6695fa2a5a82df07a91677ea4"
SAMPLE04_DIR = REPO_ROOT / "data/raw_archive/cmap_m4"
BASE_DIR = REPO_ROOT / "runs/cmap_confirmation"
MARKER_PATH = BASE_DIR / "UNSEALED.json"
EVAL = tuple(f"WT_Sample{i}" for i in range(1, 9))
OPEN = ("MT_lag-1_Sample1", "MT_lag-1_Sample2", "MT_pop-1_Sample1", "MT_pop-1_Sample2")
DT = dict(zip(EVAL + OPEN, (1.443, 1.440, 1.443, 1.436, 1.436, 1.403, 1.431, 1.443,
                           1.449, 1.449, 1.440, 1.440), strict=True))
GROUPS = {"G1": ("WT_Sample1", "WT_Sample3", "WT_Sample8"), "G2": ("WT_Sample4", "WT_Sample5"),
          "G3": ("WT_Sample2",), "G4": ("WT_Sample6",), "G5": ("WT_Sample7",)}
VOXEL_UM = 0.18
DT_FLOOR = 1.44
TOL_CMAP = 0.75
ROW_RULE = "cmap-rows-a1"
HEADER = ("nucleus_label", "nucleus_name", "x_256", "y_356", "z_214", "volume", "surface", "note")
SAMPLE04_HEADER = (*HEADER[:2], "x_184", "y_256", "z_114", *HEADER[5:])
PROTECTED_RUNS = tuple(REPO_ROOT / "runs" / name for name in (
    "du_confirmation", "du_uncompressed_confirmation", "zenodo50_confirmation", "posthoc_g", "posthoc_attr",
))
SEG = ["seg_x", "seg_y", "seg_z"]
BODY = ["ap", "lr", "dv"]


class CmapFormatError(ValueError):
    def __init__(self, file, line, category):
        self.file = Path(file).name
        self.line = line
        self.category = category
        super().__init__(f"{self.file}:{line}: {category}")


def checked_path(path, *, output=False, extra_protected=()) -> Path:
    forbidden = PROTECTED_RUNS + tuple(extra_protected) + ((RAW_DIR, SAMPLE04_DIR, MARKER_PATH) if output else ())
    lexical = Path(os.path.abspath(path))
    if any(lexical.is_relative_to(p) for p in forbidden):
        raise CmapFormatError(lexical, 0, "protected_path")
    try:
        actual = Path(path).resolve()
    except (OSError, RuntimeError):
        raise CmapFormatError(lexical, 0, "path_resolution") from None
    if any(actual.is_relative_to(p) for p in forbidden):
        raise CmapFormatError(lexical, 0, "protected_path")
    return actual


def version_path(path, *, output=False, version=None) -> Path:
    if version is None or version.name == "v1":
        return checked_path(path, output=output)
    extra = (*V2.extra_protected, *version.extra_protected)
    if output:
        extra = (*extra, version.marker_path)
    actual = checked_path(path, output=output, extra_protected=extra)
    if actual != Path(os.path.abspath(path)):
        raise CmapFormatError(path, 0, "symlink")
    return actual


def verify_manifest(root=RAW_DIR, *, version=None) -> str:
    root = version_path(root, version=version)
    manifest = version_path(MANIFEST, version=version)
    try:
        digest = sha256_file(manifest)
        if root == RAW_DIR and digest != MANIFEST_SHA256:
            raise CmapFormatError(manifest, 0, "manifest_digest")
        expected = {}
        with manifest.open(encoding="utf-8") as stream:
            for line, text in enumerate(stream, start=1):
                fields = text.strip().split("  ")
                if (len(fields) not in (2, 3) or not re.fullmatch(r"[0-9a-f]{64}", fields[0])
                        or not fields[1] or fields[1] in expected):
                    raise CmapFormatError(manifest, line, "manifest_record")
                expected[fields[1]] = fields[0]

        def files(directory):
            for entry in sorted(directory.iterdir()):
                actual = version_path(entry, version=version)
                if actual != entry:
                    raise CmapFormatError(entry, 0, "manifest_path")
                if actual.is_dir():
                    yield from files(actual)
                elif actual.is_file():
                    yield actual
                else:
                    raise CmapFormatError(entry, 0, "manifest_path")

        actual = {path.relative_to(root).as_posix(): path for path in files(root)}
        if actual.keys() != expected.keys():
            difference = min(actual.keys() ^ expected.keys())
            raise CmapFormatError(difference, 0, "manifest_file_set")
        for name, path in actual.items():
            if sha256_file(version_path(path, version=version)) != expected[name]:
                raise CmapFormatError(path, 0, "manifest_file_digest")
    except (OSError, UnicodeError):
        raise CmapFormatError(manifest, 0, "manifest_io") from None
    return digest


@dataclass(frozen=True)
class Row:
    frame: int
    line: int
    name: str
    note: str
    blank: tuple[bool, bool, bool]


@dataclass(frozen=True)
class Filtered:
    kept: pd.DataFrame
    counts: dict
    rejected: dict[str, int]
    anomalies: list[tuple[str, int, str]]
    overlaps: list[dict]


def _filename(embryo, frame):
    return f"{embryo}_{frame:03d}_nucLoc.csv"


@dataclass(frozen=True, eq=False)
class _Access:
    root: Path
    marker: Path
    marker_sha256: str
    version_name: str = "v1"


class StartupFailure(RuntimeError):
    pass


_ISSUED: list[_Access] = []
if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_ISSUED.clear)


def open_once(lock_path, lock_sha256, *, marker_path=None, root=RAW_DIR, version=None) -> _Access:
    base_dir = BASE_DIR if version is None else version.base_dir
    registered_marker = MARKER_PATH if version is None else version.marker_path
    if marker_path is None:
        marker_path = registered_marker
    root = version_path(root, version=version)
    if version is None or version.name == "v1":
        if os.path.islink(marker_path):
            raise FileExistsError(marker_path)
    marker = version_path(marker_path, version=version)
    if marker.is_relative_to(RAW_DIR) or marker.is_relative_to(root) or marker.is_relative_to(SAMPLE04_DIR):
        raise StartupFailure("The marker must be outside the raw data root")
    if root == RAW_DIR:
        if marker != registered_marker:
            raise StartupFailure("Registered data require the registered marker")
        try:
            from . import cmap_final

            if version is None or version.name != "v2":
                raise StartupFailure("Real CMap data require the v2 lock")
            cmap_final.verify_lock(version_path(lock_path, version=version), lock_sha256, version=version)
        except Exception as error:
            raise StartupFailure(f"Lock verification failed: {error}") from error
    elif marker == registered_marker or any(marker.is_relative_to(p) for p in (base_dir, V2.base_dir)):
        raise StartupFailure("Fake roots require a marker outside the registered output directory")
    if not re.fullmatch(r"[0-9a-f]{64}", lock_sha256):
        raise ValueError("Invalid lock digest")
    data = json.dumps({"lock_sha256": lock_sha256, "utc": datetime.now(timezone.utc).isoformat()},
                      sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
    descriptor = os.open(marker, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o600)
    with os.fdopen(descriptor, "wb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    descriptor = os.open(marker.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    access = _Access(root, marker, sha256(data).hexdigest(), "v1" if version is None else version.name)
    _ISSUED.append(access)
    return access


def _check_coordinate_access(embryo, access=None, root=RAW_DIR, *, version=None):
    if embryo in OPEN:
        return
    config_name = "v1" if version is None else version.name
    if (embryo in EVAL and any(token is access for token in _ISSUED) and access.version_name == config_name
            and access.root == version_path(root, version=version)):
        try:
            marker = version_path(access.marker, version=version)
            if marker.is_file() and sha256_file(marker) == access.marker_sha256:
                return
        except OSError:
            pass
    raise SealedDataError("coordinates are unavailable")


def _read_file(path, *, header=HEADER, coordinates=False, access=None, root=None, version=None):
    path = version_path(path, version=version)
    sample04 = any(path == version_path(SAMPLE04_DIR / _filename("Sample04", f), version=version) for f in (5, 30)) if (
        header == SAMPLE04_HEADER
    ) else False
    embryo = "Sample04" if sample04 else path.parent.name
    if not sample04 and header != HEADER:
        raise CmapFormatError(path, 0, "unsupported_header")
    if coordinates and not sample04:
        root = version_path(path.parent.parent if root is None else root, version=version)
        if not path.is_relative_to(root / embryo):
            raise CmapFormatError(path, 0, "embryo_file")
        _check_coordinate_access(embryo, access, root, version=version)
    match = re.fullmatch(rf"{re.escape(embryo)}_([0-9]{{3}})_nucLoc\.csv", path.name)
    if not match:
        raise CmapFormatError(path, 0, "filename")
    frame = int(match[1])
    line = 1
    rows = []
    try:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream, strict=True)
            if tuple(next(reader, ())) != header:
                raise CmapFormatError(path, line, "header")
            while True:
                line = reader.line_num + 1
                fields = next(reader, None)
                if fields is None:
                    break
                if len(fields) != len(header):
                    raise CmapFormatError(path, line, "field_count")
                row = Row(frame, line, fields[1], fields[7].strip(),
                          tuple(fields[i].strip() == "" for i in (2, 3, 4)))
                if coordinates:
                    rows.append((row, tuple(fields[2:5])))
                else:
                    rows.append(row)
                del fields
    except (OSError, csv.Error, UnicodeError):
        raise CmapFormatError(path, line, "csv_read") from None
    return rows


def _rows(embryo, *, coordinates: bool, root=RAW_DIR, access=None, version=None):
    if coordinates:
        _check_coordinate_access(embryo, access, root, version=version)
    if embryo not in OPEN + EVAL:
        raise CmapFormatError("dataset", 0, "unknown_embryo")
    root = version_path(root, version=version)
    directory = version_path(root / embryo, version=version)
    if directory != root / embryo:
        raise CmapFormatError(embryo, 0, "embryo_directory")
    try:
        entries = sorted(directory.iterdir())
    except OSError:
        raise CmapFormatError(embryo, 0, "embryo_directory") from None
    for entry in entries:
        path = version_path(entry, version=version)
        if not path.is_relative_to(directory) or path != entry or not path.name.startswith(f"{embryo}_"):
            raise CmapFormatError(entry, 0, "embryo_file")
        yield path.name, _read_file(path, coordinates=coordinates, access=access, root=root, version=version)


def note_kind(note):
    if not note:
        return "(empty)"
    if note.startswith("child of "):
        return "child of *"
    return note


def _classify(row):
    if all(row.blank):
        return "blank", None
    if any(row.blank):
        return "partial_blank", None
    if row.note == "mother":
        return "mother_with_coords", None
    try:
        return "keep", parse_cell_name(row.name).cell
    except ValueError:
        return "reject", None


def _parse_xyz(strings):
    xyz = tuple(map(float, strings))
    if not all(map(isfinite, xyz)):
        raise ValueError("nonfinite")
    return xyz


def apply_rules(embryo, rows, *, coordinates=False, voxel_um=VOXEL_UM) -> Filtered:
    kept, anomalies, overlaps = [], [], []
    counts, first, last = {}, {}, {}
    rejected = Counter()
    seen = set()
    for file, records in rows:
        frame = int(file.removesuffix("_nucLoc.csv").rsplit("_", 1)[1])
        stats = {"rows": len(records), "blank_by_note": Counter(), "kept": 0,
                 "kept_by_note": Counter(), "rejected_rows": 0, "rejected_by_note": Counter()}
        counts[frame] = stats
        for record in records:
            row, xyz = record if coordinates else (record, None)
            kind = note_kind(row.note)
            rule, cell = _classify(row)
            if rule == "blank":
                stats["blank_by_note"][kind] += 1
                continue
            if rule == "reject":
                stats["rejected_by_note"][kind] += 1
                stats["rejected_rows"] += 1
                rejected[row.name] += 1
                continue
            if rule != "keep":
                anomalies.append((file, row.line, rule))
                continue
            stats["kept"] += 1
            stats["kept_by_note"][kind] += 1
            key = row.frame, cell
            if key in seen:
                anomalies.append((file, row.line, "duplicate_name"))
            seen.add(key)
            first.setdefault(cell, row.frame)
            last[cell] = row.frame
            values = (embryo, cell, row.frame, kind)
            if coordinates:
                try:
                    values += tuple(value * voxel_um for value in _parse_xyz(xyz))
                except ValueError:
                    anomalies.append((file, row.line, "nonfinite"))
                    values += (float("nan"),) * 3
            kept.append(values)
    for child, child_frame in first.items():
        mother = parse_cell_name(child).inferred_mother
        if mother in last and last[mother] >= child_frame:
            anomalies.append((_filename(embryo, child_frame), 0, "mother_child_overlap"))
            overlaps.append(dict(mother=mother, mother_last_frame=last[mother],
                                 child=child, child_first_frame=child_frame))
    columns = ["embryo", "cell", "frame", "note_kind", *(SEG if coordinates else [])]
    return Filtered(pd.DataFrame(kept, columns=columns), counts, dict(rejected), anomalies, overlaps)


def read_names(embryo, *, root=RAW_DIR, version=None) -> Filtered:
    return apply_rules(embryo, _rows(embryo, root=root, coordinates=False, version=version))


def read_coordinates(embryo, *, root=RAW_DIR, access=None, version=None) -> Filtered:
    return apply_rules(embryo, _rows(embryo, root=root, coordinates=True, access=access, version=version), coordinates=True)


def read_sample04(frame, *, version=None) -> Filtered:
    if frame not in (5, 30):
        raise CmapFormatError("Sample04", 0, "unsupported_frame")
    directory = version_path(SAMPLE04_DIR, version=version)
    path = directory / _filename("Sample04", frame)
    if version_path(path, version=version) != path:
        raise CmapFormatError(path, 0, "sample04_path")
    rows = _read_file(path, header=SAMPLE04_HEADER, coordinates=True, version=version)
    return apply_rules("Sample04", [(path.name, rows)], coordinates=True, voxel_um=0.25)


def name_frames(embryo, filtered) -> tuple[int, pd.DataFrame]:
    frame_t0 = find_t0_and_axis_frames(filtered.kept)[0]
    return int(frame_t0), filtered.kept.assign(t_min=(filtered.kept.frame - frame_t0) * DT[embryo])


def frame_table(embryo, traj) -> dict[int, dict]:
    table = {}
    subset = traj.loc[traj.embryo == embryo]
    for stage in STAGES_MIN:
        try:
            record = select_eval_frames(subset, stages=(stage,), tol_min=TOL_CMAP).iloc[0]
        except ValueError as error:
            if not str(error).startswith(f"{embryo} stage {stage} min: nearest frame exceeds tolerance "):
                raise
            table[stage] = {"error": "out_of_tolerance"}
        else:
            table[stage] = dict(frame=int(record.frame), t_min=float(record.t_min), n_cells=int(record.n_cells))
    return table


def axes(embryo, filtered) -> DuAxes:
    data = filtered.kept.copy()
    try:
        frame_t0, axis_frames, _ = find_t0_and_axis_frames(data)
        data["t_min"] = (data.frame - frame_t0) * DT[embryo]
        origin = data.loc[(data.frame == frame_t0) & data.cell.isin(FOUR_CELLS), SEG].mean()
        origin_row = dict(zip(["fg_x", "fg_y", "fg_z"], origin, strict=True))
        foreground = pd.DataFrame([dict(frame=frame_t0, fg_n_voxels=0, **origin_row)])
        transform = compute_body_axis_transform(embryo, data, foreground)
    except (ValueError, RuntimeError) as error:
        reason = _geometry_reason(error)
        if reason is None:
            raise
        raise AxisGeometryError(reason) from error
    data[BODY] = transform.transform(data[SEG].to_numpy())
    return DuAxes(embryo, frame_t0, axis_frames, transform.rotation_3x3,
                  data[["embryo", "cell", "frame", "t_min", *BODY]])


def tables(axes_obj, *, dt=None) -> DuEmbryo:
    embryo, traj = axes_obj.embryo, axes_obj.traj_df
    built = build_embryo_cells_and_events(embryo, traj, axes_obj.frame_t0, dt_min=(dt or DT)[embryo])
    notes = {name: len(getattr(built, name)) for name in (
        "single_daughter_divisions", "non_adjacent_divisions", "asynchronous_sister_births",
        "non_contiguous_cells", "unrecognized_names",
    )}
    traj = traj.sort_values(["frame", "cell"], kind="mergesort").reset_index(drop=True)
    return DuEmbryo(embryo, axes_obj.frame_t0, axes_obj.axis_frames, axes_obj.rotation_3x3,
                    traj, built.cells_df, built.events_df, notes)


def train_tables(tables_obj: DuTables, embryos, *, dt=None) -> TrainTables:
    embryos = list(embryos)
    return prepare_train_tables(tables_obj.traj_df, tables_obj.cells_df, tables_obj.events_df, embryos,
                                frame="centered", mode="B2", dt_min=DT_FLOOR,
                                dt_by_embryo={e: (dt or DT)[e] for e in embryos})
