"""Synthetic CMap CSV input and first-phase acceptance checks."""

from __future__ import annotations

import csv
import re
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from embryo4d.eval.constants import STAGES_MIN
from embryo4d.manifest import sha256_file

from . import cmap, cmap_final, cmap_main, cmap_run, cmap_synth
from .cmap_version import V2
from .du_confirm import _canonical_json

# Row-vector rotation into synthetic file axes, with translations in lattice units.
ROTATION = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]])
TRANSLATION = cmap.VOXEL_UM * np.array([80, 120, 160])
POINTS = {
    "ABa": (-24, 0, 0), "ABp": (0, 0, 12), "EMS": (0, 0, -12), "P2": (24, 0, 0),
    "ABal": (-22, -12, 2), "ABar": (-20, 13, 4), "ABpl": (-6, -10, 12), "ABpr": (-4, 12, 14),
}
LATER = ("ABal", "ABar", "ABpl", "ABpr", "EMS", "P2")


def _inputs(config):
    rows = [(i, cell, frame, *(np.asarray(xyz) * cmap.VOXEL_UM))
            for i in range(1, 11) for frame in (0, 160) for cell, xyz in POINTS.items()]
    source = cmap_synth.Source(pd.DataFrame(rows, columns=cmap_synth.X_COLUMNS),
                               {"fit": {"global_iso_std": .7}})
    structure = {}
    for embryo, serial in cmap_run.SERIAL.items():
        dt = cmap.DT[embryo]
        frames = {1: tuple(cmap.FOUR_CELLS), **{1 + round(stage / dt): LATER for stage in STAGES_MIN}}
        structure[embryo] = cmap_synth.Skeleton(embryo, serial, config.group_of[embryo], dt, 1, frames)
    dataset = cmap_synth.make_null(config.seed_base, source, structure, noise=False, version=config)
    axes = {}
    for embryo, axis in dataset.axes.items():
        trajectory = axis.traj_df.copy()
        mask = trajectory.frame > axis.frame_t0
        scale = 1 + .025 * cmap_run.SERIAL[embryo]
        trajectory.loc[mask, cmap.BODY] *= scale
        axes[embryo] = replace(axis, traj_df=trajectory)
    return replace(dataset, axes=axes)


def _write_root(root, dataset):
    root.mkdir()
    paths = []
    for embryo, axis in dataset.axes.items():
        destination = root / embryo
        destination.mkdir()
        first_later = min(axis.traj_df.loc[axis.traj_df.frame > axis.frame_t0, "frame"])
        groups = list(axis.traj_df.groupby("frame", sort=True))
        filtered_frame = groups[len(groups) // 2][0]
        for frame, trajectory in groups:
            path = destination / cmap._filename(embryo, frame)
            points = (trajectory[cmap.BODY].to_numpy() @ ROTATION + TRANSLATION) / cmap.VOXEL_UM
            with path.open("x", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(cmap.HEADER)
                for label, (cell, point) in enumerate(zip(trajectory.cell, points, strict=True), 1):
                    note = ""
                    if frame == first_later and cell == "ABal":
                        note = "child of ABa"
                    elif frame == first_later and cell == "ABpl":
                        note = "lost"
                    elif frame == filtered_frame and cell == "ABar":
                        note = "Filtered"
                    writer.writerow((label, cell, *point, "placeholder", "placeholder", note))
                if frame == first_later:
                    writer.writerow((101, "ABa", "", "", "", "placeholder", "placeholder", "mother"))
                    writer.writerow((102, "ABp", "", "", "", "placeholder", "placeholder", "Filtered"))
            paths.append(path)
    manifest = root.with_name(f"{root.name}.manifest.sha256")
    with manifest.open("x", encoding="utf-8") as stream:
        for path in sorted(paths):
            stream.write(f"{sha256_file(path)}  {path.relative_to(root).as_posix()}\n")


def development_seeds(config):
    report = cmap_run.check_seed_overlap_v2(version=config)
    dev = cmap_run.seed_table(version=config)
    registered = cmap_run.seed_table(version=V2)
    overlap = {*dev.seed, config.seed_base} & {*registered.seed, V2.seed_base}
    cmap_final.demand(not overlap, "development sampling overlaps registered seeds")
    return dict(report, registered_overlap=sorted(overlap), dev_count=len(dev), dev_seed_base=config.seed_base)


def _check_readback(dataset, axes, filtered):
    difference = 0.
    columns = ["frame", "cell"]
    for embryo, generated in dataset.axes.items():
        axis = axes[embryo]
        expected = generated.traj_df.sort_values(columns).reset_index(drop=True)
        actual = axis.traj_df.sort_values(columns).reset_index(drop=True)
        raw = filtered[embryo].kept.sort_values(columns).reset_index(drop=True)
        cmap_final.demand(axis.frame_t0 == generated.frame_t0
                          and expected[[*columns, "t_min"]].equals(actual[[*columns, "t_min"]])
                          and expected[columns].equals(raw[columns]), "development readback clock or names")
        at_t0 = expected.frame.eq(generated.frame_t0) & expected.cell.isin(cmap.FOUR_CELLS)
        expected_body = expected[cmap.BODY].to_numpy()
        expected_origin = expected_body[at_t0].mean(axis=0)
        raw_xyz = raw[cmap.SEG].to_numpy()
        raw_origin = raw_xyz[at_t0].mean(axis=0)
        delta_body = expected_body - expected_origin
        coordinate_error = max(float(np.max(np.abs(raw_xyz - raw_origin - delta_body @ ROTATION))),
                               float(np.max(np.abs(actual[cmap.BODY].to_numpy() - delta_body))))
        difference = max(difference, coordinate_error)
    cmap_final.demand(difference <= 1e-9, "development coordinate readback")
    return difference


def _check_downstream(axes, seeds, summary):
    # The independent run deliberately begins with the read-back axes.
    folds = cmap_run.folds(axes, version=V2)
    records = [cmap_run.run_fold(fold, axes, seeds=seeds, dt=None, angles=None, describe=False, version=V2).record
               for fold in folds]
    independent = cmap_run.aggregate(records, eligible=axes, version=V2)["local_um"]
    observed = summary["local_um"]
    differences = [abs(independent["mean_diff"] - observed["mean_diff"])]
    for field in ("by_embryo", "block_means"):
        expected = {str(k): v for k, v in independent[field].items()}
        cmap_final.demand(expected.keys() == observed[field].keys(), "development main keys")
        differences.extend(abs(value - observed[field][key]) for key, value in expected.items())
    difference = max(differences)
    cmap_final.demand(difference <= 1e-12, "development independent main result")
    return difference


def dev_run(round_name, *, dev_dir=None):
    start = perf_counter()
    cmap_final.demand(re.fullmatch(r"[A-Za-z0-9_-]+", round_name), "invalid development round name")
    base_home = V2.dev_dir if dev_dir is None else Path(dev_dir)
    config = replace(V2, base_dir=base_home / f"b2_{round_name}", seed_base=cmap_final.DEV_SEED_BASE)
    base = cmap_final.dev_directory(config)
    base.mkdir(parents=True, exist_ok=False)
    # Check the sampling inventory before creating or sampling the synthetic dataset.
    overlap = development_seeds(config)
    cmap_final.exclusive_write(base / "seed_check.json", _canonical_json(overlap))
    dataset = _inputs(config)
    root = base / "root"
    _write_root(root, dataset)
    lock = cmap_final.build_dev_lock(config=config, root=root)
    sha = cmap_final.write_lock(lock, config=config)
    approval = base / "approval.md"
    cmap_final.exclusive_write(approval, f"lock_sha256: {sha}\n".encode("ascii"))
    path = base / "run" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    end = cmap_main.execute(lock_path=base / "lock.json", lock_sha256=sha, root=root,
                            approval_path=approval, run_dir=path, config=config)
    summary = cmap_final.json_record((path / "summary.json").read_bytes(), "dev summary")
    eligibility = cmap_final.json_record((path / "eligibility.json").read_bytes(), "dev eligibility")
    development = end.pop("development")
    mandatory = {"eligibility.csv", "eligibility.json", "summary.json", "report.md", "end.json",
                 *(f"fold_{fold.group}.json" for fold in development["folds"]),
                 *(f"report_only/{number}.json" for number, _, _ in cmap_main.REPORT_ITEMS)}
    cmap_final.demand(eligibility["n"] == len(cmap.EVAL) and summary["status"] == end["status"]
                      and end["commit_check"]["eligibility_valid"] and end["commit_check"]["summary_valid"]
                      and end["status"] in cmap_final.NUMERICAL and not end.get("commit_check_mismatch", False)
                      and all((path / name).is_file() for name in mandatory) and len(development["folds"]) == len(V2.groups),
                      "development chain acceptance")
    coordinates = _check_readback(dataset, development["axes"], development["filtered"])
    difference = _check_downstream(development["axes"], development["seeds"], summary)
    result = dict(ok=True, eligible=eligibility["n"], status=end["status"], report_only=end["report_only"],
                  coordinate_max_um=coordinates, main_max_difference=difference,
                  seconds=perf_counter() - start, run_dir=str(path), lock_sha256=sha)
    cmap_final.exclusive_write(base / "acceptance.json", _canonical_json(result))
    return result
