"""Export the H1 open embryos in a common format. CMw 封存，不导出。"""

from __future__ import annotations

import csv
import ctypes
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from functools import cache
from hashlib import file_digest
from pathlib import Path

import numpy as np
import pandas as pd

from embryo4d.audit import dataset_diff
from embryo4d.config import load_config
from embryo4d.external import cmap, du2019, du_uncompressed, zenodo50
from embryo4d.manifest import sha256_file

FIELDS = ("source", "embryo", "cell", "frame", "t_min", "ap", "lr", "dv", "unit")
_FLOAT_FIELDS = ("t_min", "ap", "lr", "dv")
_SEG_FIELDS = ("seg_x", "seg_y", "seg_z")
_DU_COLUMNS = ("X", "Y", "Z")
_FAILURE_COLUMNS = ("source", "embryo", "stage", "reason")

_FIELD_DETAILS = {
    "source": ("str", "来源代码"),
    "embryo": ("str", "胚原名"),
    "cell": ("str", "细胞原名"),
    "frame": ("int64", "原始帧号，SD1 为标志帧序号"),
    "t_min": ("float64", "距四细胞期末的分钟数，SD1 缺失"),
    "ap": ("float64", "前后轴坐标"),
    "lr": ("float64", "左右轴坐标"),
    "dv": ("float64", "背腹轴坐标"),
    "unit": ("str", "体轴坐标单位"),
}


@dataclass(frozen=True)
class SourceSpec:
    reader: str
    native_columns: tuple[str | int, ...] | None
    seg_mapping: dict[str | int, str] | None
    scale_um: float | tuple[float, float, float] | None
    dt_min: float | dict[str, float] | None
    axis_source: str
    compressed: bool
    coord_kind: str
    open_embryos: tuple[str, ...]
    note: str


def _source_specs():
    cfg = load_config()
    opened = dataset_diff.WHITELIST
    du_axis = "embryo4d.external.du2019.axes_from_coordinates"
    zd_columns = (5, 6, 7)
    cmap_columns = ("x_256", "y_356", "z_214")
    return {
        "CS": SourceSpec(
            "embryo4d.audit.dataset_diff._cs_tables", None, None,
            cfg.seg_voxel_um, cfg.dt_min_group1, "M0 配准（data/derived/transforms）",
            True, "body_axis", opened["CS"],
            "读 trajectories.csv、cells.csv。体素尺寸仅作记录，导出时不再乘。",
        ),
        "SD1": SourceSpec(
            "embryo4d.audit.dataset_diff._sd1_table", None, None, None, None,
            "原始 MATLAB 的 [dv, ap, lr] 已在 io/standard_ds1.py:19–21 重排为 "
            "[ap, lr, dv]，符号不变，导出时不再重排。",
            True, "normalized_template", opened["SD1"],
            "磁盘列已是 ap、lr、dv。归一化模板坐标，不与 µm 比。质控索引保留 "
            "imaging_group 和 paired_cs。Sample04–20 与 CS 是同一批胚，不当作独立样本。",
        ),
        "DUc": SourceSpec(
            "embryo4d.external.du2019.read_du_coordinates", _DU_COLUMNS,
            dict(zip(_DU_COLUMNS, _SEG_FIELDS, strict=True)),
            du2019.VOXEL_UM, du2019.DT_DU, du_axis, True, "body_axis", opened["DUc"],
            "X、Y、Z 为整数，Z 是整数层号。",
        ),
        "DUu": SourceSpec(
            "embryo4d.external.du_uncompressed.read_coordinates", _DU_COLUMNS,
            dict(zip(_DU_COLUMNS, _SEG_FIELDS, strict=True)),
            du_uncompressed.VOXEL_UM, du2019.DT_DU, du_axis, False, "body_axis", opened["DUu"],
            "不压片，只有 EMB01–02 开放。返回的第一张表含 seg_x、seg_y、seg_z，"
            "第二张表的坐标列只有 raw_z。",
        ),
        "ZD": SourceSpec(
            "embryo4d.external.zenodo50.read_coordinates", zd_columns,
            dict(zip(zd_columns, _SEG_FIELDS, strict=True)),
            zenodo50.VOXEL_UM, zenodo50.DT_MIN, du_axis, True, "body_axis", opened["ZD"],
            "AceTree 行的坐标下标为 5–7。H1 用 du2019.DT_DU 计算 t_min，其值等于 "
            "zenodo50.DT_MIN。RW10714 手性未过，照报，不翻转。",
        ),
        "CMm": SourceSpec(
            "embryo4d.external.cmap.read_coordinates", cmap_columns,
            dict(zip(cmap_columns, _SEG_FIELDS, strict=True)),
            cmap.VOXEL_UM, {embryo: cmap.DT[embryo] for embryo in opened["CMm"]},
            "embryo4d.external.cmap.axes", False, "body_axis", opened["CMm"],
            "列序为 `x_256 → seg_x`、`y_356 → seg_y`、`z_214 → seg_z`，"
            "存储时的列名与论文的轴名相反，独立核实尚未完成。"
            "手性检查是拟合之后的内部符号判断，不能当作对论文轴名的核对；本任务也不改动列序。",
        ),
    }


SOURCES = _source_specs()

_QC_DTYPES = {
    "dataset": "string",
    "embryo": "string",
    "dt_min": "float64",
    "frames_missing": "Int64",
    "n_frames": "Int64",
    "max_cells": "Int64",
    "t4_last": "float64",
    "chirality_ok": "boolean",
    "chirality_method": "string",
    "chirality_frames": "string",
    "chirality_na_reason": "string",
    "imaging_group": "Int64",
    "paired_cs": "boolean",
}
_QC_CSV_DTYPES = {
    ("source" if field == "dataset" else field): dtype for field, dtype in _QC_DTYPES.items()
}
_H1_PATH = Path("runs/h1_dataset_differences/per_embryo.csv")
_REPO_ROOT = Path(__file__).resolve().parents[3]


def _read_qc(path, dtypes):
    minute_fields = ("dt_min", "t4_last")
    text_dtypes = {**dtypes, **dict.fromkeys(minute_fields, "string")}
    qc = pd.read_csv(
        path, dtype=text_dtypes, usecols=lambda field: field in dtypes,
        keep_default_na=False, na_values=["", "NA", "NaN", "nan"],
    )
    for field in minute_fields:
        if field in qc:
            # Python's float parser round-trips the decimals written by to_csv.
            qc[field] = [np.nan if pd.isna(value) else float(value) for value in qc[field]]
    return qc


def _check_qc_keys(qc):
    expected = {(source, embryo) for source, embryos in dataset_diff.WHITELIST.items()
                for embryo in embryos}
    keys = list(qc[["source", "embryo"]].itertuples(index=False, name=None))
    if len(keys) != len(set(keys)) or set(keys) != expected:
        raise ValueError("QC keys must match the H1 whitelist exactly, with no duplicates")


def qc_index(path=None) -> pd.DataFrame:
    """Select H1 metadata and preserve its three-valued chirality status."""
    path = _REPO_ROOT / _H1_PATH if path is None else path
    required = set(_QC_DTYPES) - {"paired_cs"}
    qc = _read_qc(path, _QC_DTYPES)
    if missing := required.difference(qc.columns):
        raise ValueError(f"Missing H1 QC columns: {sorted(missing)}")
    qc = qc.rename(columns={"dataset": "source"})
    _check_qc_keys(qc)
    sd1 = qc["source"].eq("SD1")
    if "paired_cs" not in qc:
        qc["paired_cs"] = pd.Series(pd.NA, index=qc.index, dtype="boolean")
    implied_pair = qc["embryo"].isin(dataset_diff.WHITELIST["CS"])
    qc["paired_cs"] = qc["paired_cs"].fillna(implied_pair).where(sd1)
    qc["imaging_group"] = qc["imaging_group"].where(sd1)
    return qc.loc[:, list(_QC_CSV_DTYPES)]


def _unit(source):
    return "normalized_um" if source == "SD1" else "um"


class LandmarkFailure(RuntimeError):
    """A source loader could not establish the body axes for an open embryo."""

    def __init__(self, source, embryo, reason):
        self.source = source
        self.embryo = embryo
        self.stage = "body_axis"
        self.reason = reason
        super().__init__(f"{source}/{embryo} ({self.stage}): {reason}")


def export_embryo(source, embryo, *, loader=None):
    """Select and sort the adapter's values without recomputing them."""
    if embryo not in dataset_diff.WHITELIST.get(source, ()):
        raise ValueError(f"Embryo outside H1 whitelist: {source}/{embryo}")
    try:
        loaded = (loader or dataset_diff.load_source)(source, embryo)
    except du2019.AxisGeometryError as exc:
        raise LandmarkFailure(source, embryo, exc.reason) from exc
    traj, _, _ = loaded
    traj = traj.copy()
    traj["source"] = source
    traj["unit"] = _unit(source)
    if source == "SD1":
        traj["t_min"] = np.nan
    if missing := set(FIELDS).difference(traj.columns):
        raise ValueError(f"Missing export columns for {source}/{embryo}: {sorted(missing)}")
    traj = traj.loc[:, list(FIELDS)]
    for field in (*_FLOAT_FIELDS, "frame"):
        dtype = _FIELD_DETAILS[field][0]
        if traj[field].dtype != np.dtype(dtype):
            raise ValueError(f"{source}/{embryo}: {field} must have dtype {dtype}")
    for field in ("source", "embryo", "cell", "unit"):
        if not pd.api.types.is_string_dtype(traj[field]):
            raise ValueError(f"{source}/{embryo}: {field} must contain strings")
    return (traj.sort_values("cell", kind="mergesort")
            .sort_values("frame", kind="mergesort", ignore_index=True))


def _no_symlinks(path):
    # Walk from the anchor so a linked ancestor is rejected before probing its children.
    if ".." in path.parts:
        raise ValueError(f"Parent traversal in path: {path}")
    for part in (*reversed(path.parents), path):
        if part.is_symlink():
            raise ValueError(f"Symlink in path: {part}")
    return path


def _require_absent(path):
    _no_symlinks(path)
    if path.exists():
        raise FileExistsError(path)


@dataclass(frozen=True)
class _Inputs:
    cs: tuple[Path, Path]
    sd1: tuple[Path, ...]
    duc: dict[str, Path]
    duu: dict[str, Path]
    zd_archive: Path
    zd_members: dict[str, str]
    cmm: dict[str, tuple[Path, ...]]
    h1: Path

    def files(self):
        return {
            "CS": self.cs, "SD1": self.sd1, "DUc": tuple(self.duc.values()),
            "DUu": tuple(self.duu.values()),
            "CMm": tuple(path for files in self.cmm.values() for path in files),
            "H1": (self.h1,),
        }


def _plan_inputs(repo, roots):
    opened = dataset_diff.WHITELIST
    if roots is None:
        derived = load_config().derived_dir
        roots = {
            "CS": derived, "SD1": derived / "standard_ds1",
            "DUc": du2019.RAW_DIR / "extracted", "DUu": du_uncompressed.RAW_DIR,
            "ZD": zenodo50.ARCHIVE, "CMm": cmap.RAW_DIR, "H1": repo / _H1_PATH,
        }
    else:
        derived = repo / "data/derived"
        raw = repo / "data/raw_archive"
        roots = {
            "CS": derived, "SD1": derived / "standard_ds1",
            "DUc": raw / du2019.RAW_DIR.name / "extracted",
            "DUu": raw / du_uncompressed.RAW_DIR.name,
            "ZD": raw / zenodo50.ARCHIVE.parent.name / zenodo50.ARCHIVE.name,
            "CMm": raw / cmap.RAW_DIR.name, "H1": repo / _H1_PATH, **roots,
        }
    cs, sd1, duc, duu, zd, cmm, h1 = (
        _no_symlinks((repo / roots[key]).absolute())
        for key in ("CS", "SD1", "DUc", "DUu", "ZD", "CMm", "H1")
    )
    frames = tuple(sorted(sd1.glob("frame_*.csv")))
    if len(frames) != 54:
        raise ValueError(f"SD1 expected 54 landmark frames, found {len(frames)}")
    cmap_files = {
        embryo: tuple(sorted(_no_symlinks(cmm / embryo).glob("*_nucLoc.csv")))
        for embryo in opened["CMm"]
    }
    if any(not files for files in cmap_files.values()):
        raise ValueError("Each open CMm embryo must have at least one *_nucLoc.csv file")
    plan = _Inputs(
        (cs / "trajectories.csv", cs / "cells.csv"), frames,
        {embryo: duc / f"WT-{embryo}.txt" for embryo in opened["DUc"]},
        {embryo: du_uncompressed.track_path(embryo, duu) for embryo in opened["DUu"]},
        zd, {embryo: zenodo50._members(embryo)[-1] for embryo in opened["ZD"]},
        cmap_files, h1,
    )
    for path in (zd, *(path for paths in plan.files().values() for path in paths)):
        if not _no_symlinks(path).is_file():
            raise FileNotFoundError(path)
    return plan


def _build_loader(plan):
    # Use the frozen file list for the derived tables and keep the adapter math in H1.
    @cache
    def cs_tables():
        return tuple(pd.read_csv(path) for path in plan.cs)

    @cache
    def sd1_table():
        return pd.concat([pd.read_csv(p) for p in plan.sd1], ignore_index=True).rename(
            columns={"frame_idx": "frame"})

    def load(source, embryo):
        if source == "CS":
            traj, cells = cs_tables()
            return traj.loc[traj.embryo.eq(embryo)], cells.loc[cells.embryo.eq(embryo)], {}
        if source == "SD1":
            traj = sd1_table()
            traj = traj.loc[traj.embryo.eq(embryo)]
            if len(traj.imaging_group.drop_duplicates()) != 1:
                raise ValueError(f"{embryo}: expected one SD1 imaging group")
            return traj, None, {}
        if source == "DUc":
            # This adapter has no root parameter. Its default path must match the plan.
            if du2019._track_path(embryo) != plan.duc[embryo]:
                raise ValueError(f"DUc adapter input differs from planned path for {embryo}")
            return dataset_diff.load_source(source, embryo)
        if source == "DUu":
            root = plan.duu[embryo].parents[1]
            coordinates, _ = du_uncompressed.read_coordinates(embryo, root=root)
            axes = du2019.axes_from_coordinates(embryo, coordinates)
            tables = du2019.tables_from_axes(axes)
        elif source == "ZD":
            coordinates = zenodo50.read_coordinates(embryo, archive=plan.zd_archive)
            axes = du2019.axes_from_coordinates(embryo, coordinates)
            tables = zenodo50.tables_with_cutoff_censoring(axes)
        else:
            paths = plan.cmm[embryo]
            filtered = cmap.apply_rules(
                embryo, ((path.name, cmap._read_file(path, coordinates=True)) for path in paths),
                coordinates=True,
            )
            axes = cmap.axes(embryo, filtered)
            tables = cmap.tables(axes)
        return axes.traj_df, tables.cells_df, {}

    return load


def _input_hashes(plan, repo):
    def label(path):
        return str(path.relative_to(repo) if path.is_relative_to(repo) else path)

    hashes = {
        source: {label(path): sha256_file(path) for path in paths}
        for source, paths in plan.files().items()
    }
    hashes["ZD"] = {}
    with zenodo50.ZipFile(plan.zd_archive) as outer:
        for member in plan.zd_members.values():
            with outer.open(member) as stream:
                hashes["ZD"][member] = file_digest(stream, "sha256").hexdigest()
    return hashes


def _dictionary():
    return pd.DataFrame(
        dict(source=source, field=field, dtype=_FIELD_DETAILS[field][0],
             description=_FIELD_DETAILS[field][1], unit=_unit(source),
             encoding="float.hex" if field in _FLOAT_FIELDS else "CSV",
             reader=spec.reader, native_columns=repr(spec.native_columns),
             seg_mapping=repr(spec.seg_mapping), scale_um=repr(spec.scale_um),
             dt_min=repr(spec.dt_min), axis_source=spec.axis_source,
             compressed=spec.compressed, coord_kind=spec.coord_kind,
             open_embryos=repr(spec.open_embryos), note=spec.note)
        for source, spec in SOURCES.items() for field in FIELDS
    )


def _git_info(repo):
    def git(*args):
        return subprocess.run(
            ["git", "--no-optional-locks", "-C", str(repo), *args],
            capture_output=True, text=True, check=False,
        )

    head = git("rev-parse", "HEAD")
    status = git("status", "--porcelain")
    return {"commit": head.stdout.strip() if head.returncode == 0 else None,
            "dirty": bool(status.stdout) if status.returncode == 0 else None}


def _publish_no_replace(source, destination):
    # A check followed by POSIX rename can still replace a concurrently created empty directory.
    _require_absent(destination)
    if os.name == "nt":
        os.rename(source, destination)
        return
    libc = ctypes.CDLL(None, use_errno=True)
    src, dst = os.fsencode(source), os.fsencode(destination)
    if sys.platform == "darwin":
        rename_excl = 0x00000004
        result = libc.renamex_np(src, dst, rename_excl)
    elif sys.platform == "linux" and hasattr(libc, "renameat2"):
        at_fdcwd, rename_noreplace = -100, 1
        result = libc.renameat2(at_fdcwd, src, at_fdcwd, dst, rename_noreplace)
    else:
        raise OSError("Atomic directory publication without replacement is unavailable")
    if result != 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), str(destination))


def build_all(out_dir, *, roots=None, loader=None):
    """Write and publish all open exports, returning the manifest.

    Synthetic builds pass a loader and a roots dict. Keys are repo_root, CS
    (derived directory), SD1 (frame directory), DUc (extracted directory),
    DUu (source root), ZD (outer zip), CMm (source root), and H1 (QC CSV).
    Relative input paths are taken relative to repo_root.
    """
    if (roots is None) != (loader is None):
        raise ValueError("Synthetic builds must supply both roots and loader")
    repo = _no_symlinks(Path(_REPO_ROOT if roots is None else roots["repo_root"]).absolute())
    out_dir = Path(out_dir).absolute()
    derived = repo / "data/derived"
    if out_dir == derived or not out_dir.is_relative_to(derived):
        raise ValueError(f"Output must be below {derived}: {out_dir}")
    temporary = out_dir.with_name(f"{out_dir.name}.tmp")
    _require_absent(out_dir)
    _require_absent(temporary)
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    _no_symlinks(out_dir.parent)
    temporary.mkdir(exist_ok=False)

    plan = _plan_inputs(repo, roots)
    load = _build_loader(plan) if loader is None else loader
    qc = qc_index(plan.h1)
    failure_path = temporary / "landmark_failures.csv"
    summary = {}
    first_failure = None
    for source in SOURCES:
        rows = []
        for embryo in dataset_diff.WHITELIST[source]:
            try:
                rows.append(export_embryo(source, embryo, loader=load))
            except LandmarkFailure as exc:
                with failure_path.open("a", newline="", encoding="utf-8") as stream:
                    writer = csv.writer(stream)
                    if first_failure is None:
                        first_failure = exc
                        writer.writerow(_FAILURE_COLUMNS)
                    writer.writerow(getattr(exc, field) for field in _FAILURE_COLUMNS)
        traj = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=FIELDS)
        summary[source] = {"embryos": len(rows), "rows": len(traj)}
        for field in _FLOAT_FIELDS:
            traj[field] = traj[field].map(float.hex)
        traj.to_csv(temporary / f"traj_{source}.csv", index=False)

    if first_failure is not None:
        raise first_failure
    with failure_path.open("x", newline="", encoding="utf-8") as stream:
        csv.writer(stream).writerow(_FAILURE_COLUMNS)
    qc_path = temporary / "qc.csv"
    qc.to_csv(qc_path, index=False)
    if tuple(pd.read_csv(qc_path, nrows=0).columns) != tuple(qc.columns):
        raise ValueError("Written QC columns differ from the H1 index")
    readback = _read_qc(qc_path, _QC_CSV_DTYPES)
    _check_qc_keys(readback)
    pd.testing.assert_frame_equal(readback, qc, check_exact=True)
    _dictionary().to_csv(temporary / "dictionary.csv", index=False)

    manifest = {
        "git": _git_info(repo),
        "inputs": _input_hashes(plan, repo),
        "cs_config": {"seg_voxel_um": SOURCES["CS"].scale_um,
                      "dt_min_group1": SOURCES["CS"].dt_min},
        "outputs": {path.name: sha256_file(path) for path in sorted(temporary.iterdir())},
        "sources": summary,
    }
    (temporary / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    _publish_no_replace(temporary, out_dir)
    return manifest
