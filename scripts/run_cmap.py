#!/usr/bin/env python3
"""Run the CMap Dataset E pre-opening checks."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from math import ceil, isfinite
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

from embryo4d.eval.constants import STAGES_MIN
from embryo4d.external import cmap
from embryo4d.manifest import sha256_file

CHECKS_DIR = cmap.BASE_DIR / "checks"
REFERENCE = CHECKS_DIR / "coordinator_reference_open_a1.json"
REFERENCE_SHA256 = "91f107f2dd72a1caa0bf1dbded31af69c5f210f0ab5cc06fe04bd7f79add05c7"
TRAJECTORIES = cmap.REPO_ROOT / "data/derived/trajectories.csv"
SOURCE_FILES = (
    "src/embryo4d/external/cmap.py", "scripts/run_cmap.py",
    "src/embryo4d/audit/km.py", "src/embryo4d/baselines/base.py", "src/embryo4d/baselines/l0.py",
    "src/embryo4d/baselines/l0_corr.py", "src/embryo4d/external/du_confirm.py",
)
CHIRALITY_PAIRS = (("ABal", "ABar"), ("ABpl", "ABpr"))


def provenance(manifest_sha256=None, *, version=None):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=cmap.REPO_ROOT, text=True).rstrip("\n")

    files = SOURCE_FILES if version is None or version.name == "v1" else (
        *SOURCE_FILES, "src/embryo4d/external/cmap_version.py", "scripts/run_cmap_v2.py",
    )
    return {
        "git_head": git("rev-parse", "HEAD"),
        "git_status_short": git("status", "--short"),
        "manifest_sha256": manifest_sha256,
        "row_rule": cmap.ROW_RULE,
        "source_sha256": {name: sha256_file(cmap.version_path(cmap.REPO_ROOT / name, version=version)) for name in files},
    }


def _reason(file, category, line=0):
    return {"file": Path(file).name, "line": line, "category": category}


def _unique_keys(items):
    record = dict(items)
    if len(record) != len(items):
        raise ValueError("duplicate key")
    return record


def _invalid_constant(_):
    raise ValueError("nonfinite JSON")


def _load_json(data):
    return json.loads(data, object_pairs_hook=_unique_keys, parse_constant=_invalid_constant)


def _rosters(traj):
    return {int(frame): set(group.cell) for frame, group in traj.groupby("frame", sort=True)}


def missing_births(embryo, frame_t0, traj, stages):
    rosters = _rosters(traj)
    zeros = traj.assign(ap=0., lr=0., dv=0.)
    built = cmap.tables(cmap.DuAxes(embryo, frame_t0, [], np.eye(3), zeros))
    birth = built.cells_df.set_index("cell").birth_t_min
    missing = {}
    for stage, row in stages.items():
        current = rosters[row["frame"]] - rosters[frame_t0]
        failures = sorted(cell for cell in current if cell not in birth or not isfinite(birth[cell]))
        if failures:
            missing[stage] = failures
    return missing


def fold_checks(names, *, groups=None, excluded=None, version=None):
    if groups is None:
        groups = cmap.GROUPS if version is None else version.groups
    eligible = {e: stages for e, stages in names.items() if e != excluded}
    stages = tuple(next(iter(eligible.values()), {}))
    folds = {}
    for group, embryos in groups.items():
        held = [e for e in embryos if e in eligible]
        if not held and version is not None and version.name == "v2":
            continue
        donors = [e for e in eligible if e not in embryos]
        n = len(donors)
        thresholds = {"a": ceil((n - 1) / 2), "b": ceil(n / 2)}
        fold = {"n_donors": n, "thresholds": thresholds, "skipped": not held}
        folds[group] = fold
        if not held:
            continue
        minima = {key: [] for key in ("a", "b", "c")}
        for stage in stages:
            donor_names = {e: eligible[e][stage] for e in donors}
            votes = Counter(name for roster in donor_names.values() for name in roster)
            for roster in donor_names.values():
                minima["a"].append(sum(votes[name] - 1 >= thresholds["a"] for name in roster))
            consensus = {name for name, count in votes.items() if count >= thresholds["b"]}
            for e in held:
                roster = eligible[e][stage]
                minima["b"].append(len(roster & consensus))
                minima["c"].append(max((len(roster & other) for other in donor_names.values()), default=0))
        minimum = {key: min(values, default=0) for key, values in minima.items()}
        fold.update(min_common=minimum, passed=all(value >= 3 for value in minimum.values()))
    return {"folds": folds, "passed": all(fold["passed"] for fold in folds.values() if not fold["skipped"])}


def _names_summary(filtered):
    counts = {"kept_by_note": Counter(), "blank_by_note": Counter(), "rejected_by_note": Counter()}
    for frame in filtered.counts.values():
        for key, total in counts.items():
            total.update(frame[key])
    sizes = [frame["kept"] for frame in filtered.counts.values()]
    return {
        **counts,
        "rejected_names": filtered.rejected,
        "n_rejected_names": len(filtered.rejected),
        "rejected_rows": sum(filtered.rejected.values()),
        "n_frames": len(sizes),
        "min_cells": min(sizes, default=0),
        "max_cells": max(sizes, default=0),
        "n_anomalies": len(filtered.anomalies),
        "mother_child_violations": filtered.overlaps,
    }


def _check_names(root, checks_dir, result, *, version=None):
    options = {} if version is None else {"version": version}
    path = cmap.version_path(checks_dir / "open.json", version=version)
    if version is not None and version.name == "v2" and path != checks_dir / "open.json":
        raise cmap.CmapFormatError(path, 0, "result_path")
    try:
        raw = path.read_bytes()
        opened = _load_json(raw)
    except (OSError, ValueError):
        raise cmap.CmapFormatError(path, 0, "open_result_unavailable") from None
    result["open_sha256"] = sha256(raw).hexdigest()
    if opened.get("passed") is not True:
        raise cmap.CmapFormatError(path, 0, "open_result_failed")
    fields = ("manifest_sha256", "row_rule", "source_sha256")
    if version is not None and version.name == "v2":
        fields = (*fields, "version")
    for field in fields:
        if field not in opened or opened[field] != result[field]:
            raise cmap.CmapFormatError(path, 0, "open_result_inputs_changed")

    rosters = {}
    embryos = result["embryos"] = {}
    errors = result["errors"]
    for embryo in cmap.EVAL:
        try:
            filtered = cmap.read_names(embryo, root=root, **options)
        except cmap.CmapFormatError as error:
            errors.append(_reason(error.file, error.category, error.line))
            continue
        summary = embryos[embryo] = _names_summary(filtered)
        if filtered.anomalies:
            errors.extend(_reason(file, category, line) for file, line, category in filtered.anomalies)
            continue
        try:
            frame_t0, traj = cmap.name_frames(embryo, filtered)
        except ValueError as error:
            errors.append(_reason(embryo, cmap._geometry_reason(error) or "name_frame_selection"))
            continue
        stages = cmap.frame_table(embryo, traj)
        summary.update(frame_t0=frame_t0, stages=stages,
                       last_t_min=(max(filtered.counts) - frame_t0) * cmap.DT[embryo])
        selected = {stage: row for stage, row in stages.items() if "frame" in row}
        if len(selected) != len(STAGES_MIN):
            errors.append(_reason(embryo, "out_of_tolerance"))
        frames_by_cell = {cell: set(group.frame) for cell, group in traj.groupby("cell")}
        missing_pairs = [(left, right) for left, right in CHIRALITY_PAIRS
                         if not frames_by_cell.get(left, set()) & frames_by_cell.get(right, set())]
        summary["missing_chirality_pairs"] = missing_pairs
        if missing_pairs:
            errors.append(_reason(embryo, "chirality_pair_absent"))
        missing = missing_births(embryo, frame_t0, traj, selected)
        summary["missing_births"] = missing
        if missing:
            errors.append(_reason(embryo, "nonfinite_birth"))
        if len(selected) == len(STAGES_MIN):
            by_frame = _rosters(traj)
            rosters[embryo] = {stage: by_frame[row["frame"]] for stage, row in selected.items()}
    if len(rosters) == len(cmap.EVAL):
        folds = result["fold_checks"] = fold_checks(rosters, **options)
        errors.extend(_reason(group, "fold_overlap") for group, fold in folds["folds"].items()
                      if not fold.get("passed", False))
        result["single_exclusions"] = {e: fold_checks(rosters, excluded=e, **options) for e in cmap.EVAL}


def _open_record(embryo, root, expected, errors, *, version=None):
    options = {} if version is None else {"version": version}
    filtered = cmap.read_coordinates(embryo, root=root, **options)
    record = {
        "per_file": filtered.counts,
        "rejected_names": filtered.rejected,
        "anomalies": filtered.anomalies,
        "mother_child_violations": filtered.overlaps,
    }
    errors.extend(_reason(file, category, line) for file, line, category in filtered.anomalies)
    files = {int(frame): info for frame, info in expected["per_file"].items()}
    if filtered.counts.keys() != files.keys():
        errors.append(_reason(embryo, "reference_frame_set"))
    for frame in filtered.counts.keys() & files.keys():
        target = files[frame]
        actual = filtered.counts[frame]
        wanted = {**target, "rejected_rows": target["rows"] - sum(target["blank_by_note"].values()) - target["kept"]}
        if any(actual[key] != value for key, value in wanted.items()):
            errors.append(_reason(cmap._filename(embryo, frame), "reference_file_counts"))
    for key in ("anomalies", "mother_child_violations"):
        if len(record[key]) != len(expected[key]):
            errors.append(_reason(embryo, f"reference_{key}"))
    if record["rejected_names"] != expected["rejected_names"]:
        errors.append(_reason(embryo, "reference_rejected_names"))
    if filtered.anomalies:
        return record
    try:
        body = cmap.axes(embryo, filtered)
    except cmap.AxisGeometryError as error:
        record["axes"] = error.reason
        errors.append(_reason(embryo, error.reason))
        return record
    record.update(axes="ok", frame_t0=body.frame_t0, axis_frames=body.axis_frames,
                  chirality=cmap.chirality_pairs(body.traj_df))
    for key in ("axes", "frame_t0", "axis_frames"):
        if record[key] != expected[key]:
            errors.append(_reason(embryo, f"reference_{key}"))
    for key, value in record["chirality"].items():
        target = expected["chirality"][key]
        match = value == target
        if key.endswith("_diff") and value is not None and target is not None:
            match = abs(value - target) <= 0.01
        if not match:
            errors.append(_reason(embryo, f"reference_chirality_{key}"))
    t0, traj = cmap.name_frames(embryo, filtered)
    if t0 != body.frame_t0:
        errors.append(_reason(embryo, "independent_t0_mismatch"))
    stages = record["stages"] = cmap.frame_table(embryo, traj)
    wanted_stages = {int(stage): row for stage, row in expected["stages"].items()}
    if stages.keys() != wanted_stages.keys():
        errors.append(_reason(embryo, "reference_stage_set"))
    for stage in stages.keys() & wanted_stages.keys():
        row, target = stages[stage], wanted_stages[stage]
        if "frame" in row:
            body_rows = body.traj_df.loc[body.traj_df.frame == row["frame"], cmap.BODY]
            row["sd"] = body_rows.to_numpy().std(axis=0, ddof=0).tolist()
        if ("frame" in row) != ("frame" in target):
            errors.append(_reason(embryo, f"reference_stage_{stage}_presence"))
        elif "frame" in row and (
            row["frame"] != target["frame"] or row["n_cells"] != target["n"]
            or not np.allclose(row["sd"], target["sd"], atol=0.01, rtol=0.0)
        ):
            errors.append(_reason(embryo, f"reference_stage_{stage}"))
    return record


def _sample04(errors, *, version=None):
    options = {} if version is None else {"version": version}
    with cmap.version_path(TRAJECTORIES, version=version).open(encoding="utf-8", newline="") as stream:
        derived = pd.read_csv(stream, usecols=["embryo", "cell", "frame", *cmap.BODY])
    derived = derived[derived.embryo == "Sample04"].dropna(subset=cmap.BODY)
    results = {}
    for frame in (5, 30):
        file = cmap._filename("Sample04", frame)
        path = cmap.version_path(cmap.SAMPLE04_DIR / file, version=version)
        filtered = cmap.read_sample04(frame, **options)
        if filtered.anomalies:
            errors.extend(_reason(file, category, line) for file, line, category in filtered.anomalies)
        actual = filtered.kept
        reference = derived.loc[derived.frame == frame, ["cell", *cmap.BODY]]
        shared = actual.merge(reference, on="cell", validate="one_to_one")
        source = shared[cmap.SEG].to_numpy()
        target = shared[cmap.BODY].to_numpy()
        rmse = None
        if len(shared) and np.isfinite(source).all() and np.isfinite(target).all():
            source = source - source.mean(axis=0)
            target = target - target.mean(axis=0)
            u, _, vt = np.linalg.svd(source.T @ target)
            residuals = source @ (u @ vt) - target
            value = float(np.sqrt(np.mean(np.sum(residuals ** 2, axis=1))))
            if isfinite(value):
                rmse = value
        results[frame] = {"n_cells": len(shared), "rmse_um": rmse, "sha256": sha256_file(path)}
        if rmse is None or rmse > 0.3:
            errors.append(_reason(path, "sample04_alignment"))
    return results


def _check_open(root, result, *, version=None):
    options = {} if version is None else {"version": version}
    reference_path = REFERENCE if version is None else version.checks_dir / REFERENCE.name
    expected_sha = REFERENCE_SHA256 if version is None else version.reference_sha256
    path = cmap.version_path(reference_path, version=version)
    if version is not None and version.name == "v2" and path != reference_path:
        raise cmap.CmapFormatError(path, 0, "reference_path")
    if sha256_file(path) != expected_sha:
        raise cmap.CmapFormatError(path, 0, "reference_digest")
    reference = _load_json(path.read_bytes())
    errors = result["errors"]
    result["reference_sha256"] = expected_sha
    records = result["embryos"] = {}
    for embryo in cmap.OPEN:
        records[embryo] = _open_record(embryo, root, reference["embryos"][embryo], errors, **options)
    result["sample04"] = _sample04(errors, **options)


def run_check(check, *, root=cmap.RAW_DIR, checks_dir=CHECKS_DIR):
    filename = f"{check}.json"
    try:
        root = cmap.checked_path(root)
        checks_dir = cmap.checked_path(checks_dir, output=True)
        if root == cmap.RAW_DIR and not checks_dir.is_relative_to(cmap.BASE_DIR):
            raise cmap.CmapFormatError(filename, 0, "checks_directory")
        path = cmap.checked_path(checks_dir / filename, output=True)
        if path != checks_dir / filename:
            raise cmap.CmapFormatError(filename, 0, "result_path")
        checks_dir.mkdir(parents=True, exist_ok=True)
        stream = path.open("x", encoding="utf-8")
    except (cmap.CmapFormatError, OSError):
        print(f"{filename}:0: result_unavailable", file=sys.stderr)
        return 1

    result = {"errors": []}
    with stream:
        try:
            result.update(provenance())
            if root == cmap.RAW_DIR:
                result["manifest_sha256"] = cmap.verify_manifest(root)
            if check == "open":
                _check_open(root, result)
            elif check == "names":
                _check_names(root, checks_dir, result)
            else:
                raise cmap.CmapFormatError(filename, 0, "unknown_check")
        except cmap.CmapFormatError as error:
            result["errors"].append(_reason(error.file, error.category, error.line))
        except Exception:
            # Exceptions from called libraries can contain cell or field contents.
            result["errors"].append(_reason(filename, "check_error"))
        result["passed"] = not result["errors"]
        try:
            payload = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
        except ValueError:
            result = {key: value for key, value in result.items()
                      if key in {"git_head", "git_status_short", "manifest_sha256", "row_rule", "source_sha256"}}
            result.update(passed=False, errors=[_reason(filename, "nonfinite_result")])
            payload = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write(payload + "\n")
    print(f"{filename} {'通过' if result['passed'] else '不通过'}")
    return 0 if result["passed"] else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check")
    check.add_argument("step", choices=("open", "names"))
    check.add_argument("--checks-dir", type=Path, default=CHECKS_DIR)
    args = parser.parse_args(argv)
    return run_check(args.step, checks_dir=args.checks_dir)


if __name__ == "__main__":
    raise SystemExit(main())
