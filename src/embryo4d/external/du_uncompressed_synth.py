"""Pre-opening checks and synthetic controls for the uncompressed Du protocol."""

from bisect import bisect_left
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform

from embryo4d.baselines.l0_corr import _kernel
from embryo4d.events.lineage import parse_cell_name
from embryo4d.manifest import get_git_info, sha256_file
from embryo4d.registration.body_axes import find_t0_and_axis_frames
from . import du_roll
from . import du_uncompressed as u
from .du_uncompressed import ALT_SEEDS, NULL_SEEDS
from .du_confirm import _canonical_json, _sync_dir, _write_json


CHECKS_DIR = u.BASE_DIR / "checks"
DEV_DIR = u.REPO_ROOT / "runs/du_uncompressed_dev"
TIMING_SEED = 20269901
TIMING_PATH = DEV_DIR / f"timing_{TIMING_SEED}.json"
RECOVERY_SEED = 20261300
DESELECT = "tests/test_du_confirm.py::test_real_open_dry_run_uses_no_tested_models"
FOUNDERS = ("ABa", "ABp", "EMS", "P2")
FALLBACK_CHILDREN = {"AB": FOUNDERS[:2], "P1": FOUNDERS[2:], "P0": FOUNDERS}


@dataclass
class BaseTable:
    occurrences: dict[str, list[tuple[float, np.ndarray]]]
    sha256: str
    counters: dict = field(default_factory=lambda: dict.fromkeys(("AB", "P1", "P0", "mother", "unrecognized"), 0))
    _times: dict = field(init=False, repr=False)

    def __post_init__(self):
        self._times = {name: [time for time, _ in rows] for name, rows in self.occurrences.items()}

    def position(self, cell: str, tau: float) -> np.ndarray:
        return self._position(cell, tau, frozenset())

    def _position(self, cell, tau, visited):
        if cell in self.occurrences:
            times = self._times[cell]
            i = _nearest(times, tau)
            return self.occurrences[cell][i][1]
        if cell in visited:
            raise ValueError(f"Fallback has no observed founder for {cell}")
        visited = visited | {cell}
        if cell in FALLBACK_CHILDREN:
            self.counters[cell] += 1
            return np.mean([self._position(c, tau, visited) for c in FALLBACK_CHILDREN[cell]], axis=0)
        try:
            mother = parse_cell_name(cell).inferred_mother
        except ValueError:
            self.counters["unrecognized"] += 1
            raise
        self.counters["mother"] += 1
        return self._position(mother, tau, visited)


def _nearest(times, target):
    right = bisect_left(times, target)
    if right == 0:
        return 0
    if right == len(times) or target - times[right - 1] <= times[right] - target:
        return right - 1
    return right


def _open_axes(root):
    return [u.axes_from_coordinates(e, u.read_coordinates(e, root=root)[0]) for e in u.OPEN]


def _center_by_time(axes):
    frames = {}
    for time, frame in axes.traj_df.groupby("t_min", sort=True):
        xyz = frame[u.AXES_COLUMNS].to_numpy()
        frames[float(time)] = dict(zip(frame.cell, xyz - xyz.mean(axis=0), strict=True))
    return frames


def build_base_table(*, root=u.RAW_DIR) -> BaseTable:
    open_axes = _open_axes(root)
    first, second = map(_center_by_time, open_axes)
    first_times = list(first)
    fits = {}
    for time, cells in second.items():
        if time > 0:
            fit = du_roll.roll_angle(cells, first[first_times[_nearest(first_times, time)]])
            if fit.angle is not None:
                fits[time] = fit.angle
    if not fits:
        raise ValueError("No positive-time open-donor roll angle was estimable")
    estimable = list(fits)
    rotated = {}
    for time, cells in second.items():
        angle = 0. if time <= 0 else fits[estimable[_nearest(estimable, time)]]
        rotated[time] = u._rotate_positions(cells, angle)
    by_time: dict[str, dict[float, np.ndarray]] = {}
    canonical = []
    for axes, frames in zip(open_axes, (first, rotated), strict=True):
        for time, positions in frames.items():
            frame = axes.frame_t0 + round(time / u.DT_DU)
            for cell, point in sorted(positions.items()):
                by_time.setdefault(cell, {}).setdefault(time, point)
                canonical.append([axes.embryo, frame, cell, time, *point.tolist()])
    occurrences = {cell: sorted(times.items()) for cell, times in by_time.items()}
    return BaseTable(occurrences, sha256(_canonical_json(canonical)).hexdigest())


def read_structure(*, root=u.RAW_DIR, complete=False):
    names = {}
    for idx, embryo in enumerate(u.OPEN[:1] if complete else u.ALL, start=1):
        track = u.read_names(embryo, root=root)
        t0, _, _ = find_t0_and_axis_frames(track)
        names[idx] = track[["frame", "cell"]].assign(frame_t0=t0)
    return dict.fromkeys(range(1, 11), names[1]) if complete else names


def _time_fields(frame):
    return (frame.frame - frame.frame_t0) * u.DT_DU


def _count_base_fallbacks(base, structure):
    for table in structure.values():
        for row, time in zip(table.itertuples(index=False), _time_fields(table), strict=True):
            if row.cell not in base.occurrences:
                base.position(row.cell, time)
    return base.counters.copy()


@dataclass
class SynthDataset:
    axes: dict[str, u.DuAxes]
    roll: dict[str, Callable[[float], float]]
    J: np.ndarray
    D: np.ndarray


def correlated_effect(kernel, z):
    eigenvalues, eigenvectors = np.linalg.eigh(kernel)
    return 2.0 * (eigenvectors @ (np.sqrt(np.maximum(eigenvalues, 0)) * (eigenvectors.T @ z)))


def _roller(jump, drift):
    def theta(time):
        return np.interp(time, (10., 20., 200.), (0., jump, jump + drift))
    return theta


def make_dataset(seed, base: BaseTable, structure, *, noise=True, correlated=False) -> SynthDataset:
    rng = np.random.default_rng(seed)
    tracks = {k: structure[k].sort_values(["frame", "cell"], ignore_index=True) for k in range(1, 11)}
    cells = {k: sorted(track.cell.unique()) for k, track in tracks.items()}
    effects = {k: rng.normal(0., 2., (len(names), 3)) for k, names in cells.items()}
    if correlated:
        normals = {k: rng.standard_normal((3, len(names))) for k, names in cells.items()}
        for k, names in cells.items():
            intervals = tracks[k].assign(t_min=_time_fields(tracks[k])).groupby("cell").t_min.agg(["min", "max"])
            refs = np.array([base.position(c, intervals.loc[c].mean()) for c in names])
            kernel = _kernel(squareform(pdist(refs)), 12)
            u_ax = np.column_stack([correlated_effect(kernel, z) for z in normals[k]])
            weight = np.sqrt(.5)
            effects[k] = weight * u_ax + weight * effects[k]
    jumps = rng.uniform(-90., 90., len(u.ALL))
    drifts = rng.uniform(-20., 20., len(u.ALL))
    eps = {k: rng.normal(0., .3, (len(track), 3)) for k, track in tracks.items()}
    axes, rollers = {}, {}
    for k, embryo in enumerate(u.ALL, start=1):
        track = tracks[k]
        t0 = int(track.frame_t0.iloc[0])
        time = _time_fields(track)
        positions = np.array([base.position(c, t) for c, t in zip(track.cell, time, strict=True)])
        if noise:
            offsets = dict(zip(cells[k], effects[k], strict=True))
            positions += np.array([offsets[c] for c in track.cell]) + eps[k]
        rollers[embryo] = _roller(jumps[k - 1], drifts[k - 1])
        traj = track[["cell", "frame"]].assign(embryo=embryo, t_min=time.to_numpy())
        traj[u.AXES_COLUMNS] = du_roll.rotate(positions, rollers[embryo](time))
        axes[embryo] = u.DuAxes(embryo, t0, [t0], np.eye(3), traj[["embryo", "cell", "frame", "t_min", *u.AXES_COLUMNS]])
    return SynthDataset(axes, rollers, jumps, drifts)


def known_angles(dataset, held_out, donors):
    raw = {}
    for embryo in (*donors, held_out):
        frames = u.select_eval_frames(dataset.axes[embryo].traj_df)
        raw[embryo] = dict(zip(frames.stage_min, -dataset.roll[embryo](frames.t_min), strict=True))
    corrections = {name: {} for name in raw}
    for stage in u.STAGES_MIN:
        try:
            gauge = du_roll.circular_mean([raw[e][stage] for e in donors])
        except du_roll.TemplateFailure as exc:
            raise u.FoldFailure("known_gauge", stage, exc.reason) from exc
        for embryo in raw:
            corrections[embryo][stage] = du_roll.wrap(raw[embryo][stage] - gauge)
    held = corrections.pop(held_out)
    return u.FoldAngles(corrections, held, None, None)


def _donors(dataset, held_out):
    return {e: axes for e, axes in dataset.axes.items() if e != held_out}


def run_dataset(dataset, *, known: bool):
    rows, angles, elapsed = [], {}, Counter()
    try:
        registered = u.seed_table()
        for embryo in u.EVAL:
            donors = _donors(dataset, embryo)
            start = perf_counter()
            prescribed = known_angles(dataset, embryo, donors) if known else None
            if known:
                elapsed["known_angles"] += perf_counter() - start
            fold = u.run_fold(embryo, donors, dataset.axes[embryo], arm_factory=u.new_arms,
                              seeds_by_block=u.fold_seeds(embryo, registered), angles=prescribed)
            elapsed.update(fold.elapsed)
            angles[embryo] = {"donor_nodes": fold.angles.donor_nodes, "held": fold.angles.held}
            rows.extend(fold.rows)
            del fold
        start = perf_counter()
        stats = u.summarize(rows)
        for label in ("local", "full"):
            u._valid_stats(json.loads(_canonical_json(stats[label])), set(u.EVAL))
        status = u._statistical_status(stats)
        elapsed["summarize"] = perf_counter() - start
        return {"status": status, "statistics": stats, "angles": angles, "elapsed": dict(elapsed)}
    except Exception as exc:
        return {"status": "不可计算", "error": f"{type(exc).__name__}: {exc}", "elapsed": dict(elapsed)}


def _provenance(require_clean=False):
    info = get_git_info(u.REPO_ROOT)
    if not info["commit"] or info["dirty"] not in (True, False) or (require_clean and info["dirty"] is not False):
        raise ValueError("A known Git commit is required, and formal records require a clean tree")
    return {"commit": info["commit"], "dirty": info["dirty"]}


def _exclusive(path, payload):
    path = u.guard_path(path, output=True)
    with path.open("xb") as stream:
        stream.write(_canonical_json(payload) + b"\n")
        stream.flush()
        os.fsync(stream.fileno())
    _sync_dir(path.parent)


def _check_record(checks_dir, filename, detail, metadata):
    path = checks_dir / filename
    _exclusive(path, {**metadata, **detail})
    return path


def _input_hashes(root, embryos):
    return {e: sha256_file(u.track_path(e, root)) for e in embryos}


def _base_for_checks(checks_dir, root):
    base_path = checks_dir / "base_table.json"
    base = build_base_table(root=root)
    meta = {**_provenance(checks_dir.resolve() == CHECKS_DIR.resolve()), "base_sha256": base.sha256}
    base_meta = {**meta, "input_sha256": _input_hashes(root, u.ALL)}
    if base_path.exists():
        record = u.read_json(base_path)
        if any(record.get(k) != v for k, v in base_meta.items()):
            raise ValueError("Existing base table does not match this checkout or data")
    else:
        checks_dir.mkdir(parents=True, exist_ok=True)
        counters = _count_base_fallbacks(base, read_structure(root=root))
        _exclusive(base_path, {**base_meta, "fallback_counts": counters})
    return base, meta


def _precheck(checks_dir, name, root):
    checks_dir = u.guard_path(checks_dir, output=True)
    if (checks_dir / name).exists():
        raise FileExistsError(checks_dir / name)
    base, meta = _base_for_checks(checks_dir, root)
    return checks_dir, base, meta


def check_names(*, checks_dir=CHECKS_DIR, root=u.RAW_DIR):
    checks_dir, _, meta = _precheck(checks_dir, "names.json", root)
    rosters = {}
    for k, table in read_structure(root=root).items():
        embryo = u.ALL[k - 1]
        track = table.assign(embryo=embryo, t_min=_time_fields(table))
        by_frame = track.groupby("frame")["cell"].agg(set)
        rosters[embryo] = {row.stage_min: by_frame.loc[row.frame] for row in u.select_eval_frames(track).itertuples()}
    details = []
    for excluded in (None, *u.EVAL):
        available = tuple(e for e in u.EVAL if e != excluded)
        for held in available:
            donors = (*u.OPEN, *(e for e in available if e != held))
            for stage in u.STAGES_MIN:
                sets = {e: rosters[e][stage] for e in donors}
                counts = Counter(cell for names in sets.values() for cell in names)
                held_names = rosters[held][stage]
                covered = len(held_names & counts.keys())
                majority = sum(counts[c] >= math.ceil(len(donors) / 2) for c in held_names)
                donor_min = math.ceil((len(donors) - 1) / 2)
                leave_one = {e: sum(counts[c] - 1 >= donor_min for c in names) for e, names in sets.items()}
                details.append({"excluded": excluded, "held": held, "stage": stage, "seen_in_donor": covered,
                                "held_overlap": majority, "donor_overlaps": leave_one,
                                "passed": covered >= 2 and majority >= 3 and min(leave_one.values()) >= 3})
    return _check_record(checks_dir, "names.json", {
        "passed": all(row["passed"] for row in details), "input_sha256": _input_hashes(root, u.ALL), "details": details,
    }, meta)


def check_open_pair(*, checks_dir=CHECKS_DIR, root=u.RAW_DIR):
    checks_dir, _, meta = _precheck(checks_dir, "open_pair.json", root)
    if sha256_file(u.REFERENCE_PATH) != u.REFERENCE_SHA256:
        raise ValueError("Open-pair reference digest mismatch")
    reference = u.REFERENCE_PATH.read_text(encoding="utf-8").splitlines()[24:44]
    records = {}
    for line in reference:
        stage, angle, rmsd = re.fullmatch(
            r"\s*(\d+) roll\s+(-?[0-9.]+)\s+rmsd roll-only\s+([0-9.]+)\s+full\s+[0-9.]+", line
        ).groups()
        records[int(stage)] = (float(angle), float(rmsd))
    first, second = map(_center_by_time, _open_axes(root))
    details = []
    for stage in u.STAGES_MIN:
        y, m = first[stage], second[stage]
        common = sorted(y.keys() & m.keys())
        fit = du_roll.roll_angle(y, m)
        angle, rmsd = fit.angle, None
        expected_angle, expected_rmsd = records[stage]
        if angle is not None:
            yp, mp = np.array([y[c] for c in common]), np.array([m[c] for c in common])
            diff = du_roll.rotate(yp - yp.mean(axis=0), angle) - (mp - mp.mean(axis=0))
            rmsd = float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))
        passed = (angle is not None and abs(du_roll.wrap(angle - expected_angle)) <= .1
                  and abs(rmsd - expected_rmsd) <= .01)
        details.append({"stage": stage, "angle": angle, "rmsd": rmsd, "expected_angle": expected_angle,
                        "expected_rmsd": expected_rmsd, "passed": passed})
    return _check_record(checks_dir, "open_pair.json", {
        "passed": all(row["passed"] for row in details), "details": details,
        "input_sha256": {**_input_hashes(root, u.OPEN), "reference": u.REFERENCE_SHA256},
    }, meta)


def _recovery_details(dataset):
    details, failures = [], []
    for embryo in u.EVAL:
        donors = _donors(dataset, embryo)
        try:
            estimated = u.fold_angles(donors, dataset.axes[embryo])
            known = known_angles(dataset, embryo, donors)
        except u.FoldFailure as exc:
            failures.append({"fold": embryo, "step": exc.step, "stage": exc.stage, "reason": exc.reason})
            continue
        for name in (*donors, embryo):
            a = estimated.held if name == embryo else estimated.donor_nodes[name]
            b = known.held if name == embryo else known.donor_nodes[name]
            for s in u.STAGES_MIN:
                details.append({"fold": embryo, "embryo": name, "stage": s, "error_deg": abs(du_roll.wrap(a[s] - b[s]))})
    errors = [r["error_deg"] for r in details]
    return {"errors": details, "failures": failures,
            "n_inestimable": sum(r["reason"] in ("inestimable", "too_few_common", "nonfinite", "zero_scale",
                                                "weak_alignment") for r in failures),
            "quantiles_deg": np.quantile(errors, [0, .25, .5, .75, 1]).tolist() if errors else None,
            "passed": not failures and bool(errors) and max(errors) < .1}


def check_recovery(*, checks_dir=CHECKS_DIR, root=u.RAW_DIR):
    checks_dir, base, meta = _precheck(checks_dir, "recovery.json", root)
    complete = _recovery_details(make_dataset(RECOVERY_SEED, base, read_structure(root=root, complete=True), noise=False))
    real = _recovery_details(make_dataset(RECOVERY_SEED, base, read_structure(root=root), noise=False))
    real.pop("passed")
    return _check_record(checks_dir, "recovery.json", {
        "passed": complete["passed"], "complete": complete, "real_names": real,
        "input_sha256": _input_hashes(root, u.ALL),
    }, meta)


def check_tests(*, checks_dir=CHECKS_DIR, root=u.RAW_DIR):
    checks_dir, _, meta = _precheck(checks_dir, "tests.json", root)
    command = [sys.executable, "-B", "-m", "pytest", "-o", "addopts=", "-q", "-p", "no:cacheprovider",
               "--deselect", DESELECT, "-x"]
    result = subprocess.run(command, cwd=u.REPO_ROOT, text=True, capture_output=True, check=False)
    last = next((line for line in reversed(result.stdout.splitlines()) if re.search(r"\bin [\d.]+s", line)), "")
    counts = {}
    for label in ("passed", "skipped", "deselected", "failed", "error"):
        match = re.search(rf"(\d+) {label}\b", last)
        counts[label] = int(match[1]) if match else 0
    return _check_record(checks_dir, "tests.json", {
        "passed": result.returncode == 0 and counts["deselected"] == 1,
        "returncode": result.returncode, "counts": counts, "deselected_test": DESELECT,
        "input_sha256": {"source_commit": meta["commit"]},
        "pytest_summary": last, "failure_output": (result.stdout + result.stderr) if result.returncode else None,
    }, meta)


def _dataset_pair(seed, base, root, *, correlated):
    phases = {}
    start = perf_counter()
    dataset = make_dataset(seed, base, read_structure(root=root), correlated=correlated)
    elapsed = perf_counter() - start
    phases["construct"] = elapsed
    estimated = run_dataset(dataset, known=False)
    known = run_dataset(dataset, known=True)
    phases.update(estimated=estimated["elapsed"], known=known["elapsed"])
    error = "; ".join(part["error"] for part in (estimated, known) if part.get("error")) or None
    return estimated, known, phases, error


def _run_registered(seed, series, allowed, checks_dir, root):
    if seed not in allowed:
        raise ValueError(f"Unregistered {series} seed")
    checks_dir = u.guard_path(checks_dir, output=True)
    meta = _provenance(require_clean=True)
    base = build_base_table(root=root)
    meta["base_sha256"] = base.sha256
    base_record = u.read_json(checks_dir / "base_table.json")
    if any(base_record.get(k) != v for k, v in meta.items()):
        raise ValueError("Base table provenance mismatch")
    meta["input_sha256"] = _input_hashes(root, u.ALL)
    if meta["input_sha256"] != base_record.get("input_sha256"):
        raise ValueError("Dataset input digests differ from the base-table record")
    folder = u.guard_path(checks_dir / series, output=True)
    folder.mkdir(exist_ok=True)
    path = folder / f"{seed}.json"
    if path.exists():
        raise FileExistsError(path)
    if series == "null" and seed != allowed[0]:
        first = u.read_json(folder / f"{allowed[0]}.json")
        if any(first.get(k) != v for k, v in meta.items()):
            raise ValueError("First null dataset provenance mismatch")
        if first["elapsed_seconds"] * len(allowed) > 6 * 3600:
            raise ValueError("Estimated formal null runtime exceeds six hours")
    _exclusive(folder / f"{seed}.started.json", {
        **meta, "seed": seed, "pid": os.getpid(), "started_utc": datetime.now(timezone.utc).isoformat(),
    })
    start = perf_counter()
    try:
        est, known, phases, error = _dataset_pair(seed, base, root, correlated=series == "alt")
    except Exception as exc:
        est = known = {"status": "不可计算"}
        phases, error = {}, f"{type(exc).__name__}: {exc}"
    detail = {
        **meta, "seed": seed, "estimated_status": est["status"], "known_status": known["status"],
        "elapsed_seconds": perf_counter() - start, "steps": phases, "error": error,
        "delta_est": est.get("statistics", {}).get("local", {}).get("mean_diff"),
        "delta_known": known.get("statistics", {}).get("local", {}).get("mean_diff"),
    }
    _write_json(path, detail)
    return path


def run_null_dataset(seed, *, checks_dir=CHECKS_DIR, root=u.RAW_DIR):
    return _run_registered(seed, "null", NULL_SEEDS, checks_dir, root)


def run_alt_dataset(seed, *, checks_dir=CHECKS_DIR, root=u.RAW_DIR):
    return _run_registered(seed, "alt", ALT_SEEDS, checks_dir, root)


def _registered_results(series, registered, checks_dir):
    checks_dir = u.guard_path(checks_dir, output=True)
    folder = u.guard_path(checks_dir / series, output=True)
    base = u.read_json(checks_dir / "base_table.json")
    meta = {**_provenance(require_clean=True), "base_sha256": base["base_sha256"],
            "input_sha256": base["input_sha256"]}
    if any(base.get(k) != v for k, v in meta.items()):
        raise ValueError("Base table provenance mismatch")
    for marker in folder.glob("*.started.json"):
        seed = marker.name.removesuffix(".started.json")
        if not (folder / f"{seed}.json").is_file():
            raise ValueError(f"Started dataset lacks a result: {seed}")
    paths = {path.stem: path for path in folder.glob("*.json") if not path.name.endswith(".started.json")}
    if paths.keys() != {str(seed) for seed in registered}:
        raise ValueError(f"Unexpected {series} seed set")
    records, digests = [], {}
    for seed in registered:
        path = paths[str(seed)]
        record = u.read_json(path)
        if record.get("seed") != seed or any(record.get(k) != v for k, v in meta.items()):
            raise ValueError(f"Inconsistent {series} dataset: {seed}")
        records.append(record)
        digests[str(seed)] = sha256_file(path)
    return records, {"dataset_sha256": digests, **meta}


def _status_counts(records):
    return {name: dict(Counter(r[f"{name}_status"] for r in records)) for name in ("estimated", "known")}


def summarize_null(*, checks_dir=CHECKS_DIR):
    checks_dir = u.guard_path(checks_dir, output=True)
    records, meta = _registered_results("null", NULL_SEEDS, checks_dir)
    counts = _status_counts(records)
    complete = all(
        row["estimated_status"] in u.STATUSES[:3] and row["known_status"] in u.STATUSES[:3]
        and u._finite(row["delta_est"]) and u._finite(row["delta_known"]) and not row.get("error")
        for row in records
    )
    criteria = dict.fromkeys(("1", "2", "3", "4"))
    criteria["5"] = complete
    moments = {}
    if complete:
        estimated = np.array([row["delta_est"] for row in records])
        known = np.array([row["delta_known"] for row in records])
        beta = estimated - known
        n = len(records)
        beta_se = float(beta.std(ddof=1) / np.sqrt(n))
        moments = {
            "estimated_mean": float(estimated.mean()), "known_mean": float(known.mean()),
            "estimated_sd": float(estimated.std(ddof=1)), "known_sd": float(known.std(ddof=1)),
            "beta_mean": float(beta.mean()), "beta_se": beta_se,
        }
        criteria.update({
            "1": float(beta.mean()) - 2 * beta_se >= -.002,
            "2": float(estimated.mean() - 2 * estimated.std(ddof=1) / np.sqrt(n)) >= -.002,
            "3": beta_se <= .001,
            "4": counts["estimated"].get("过关", 0) <= 2,
        })
    return _check_record(checks_dir, "null_summary.json", {
        "passed": all(criteria.values()), "criteria": criteria, "moments": moments, "statuses": counts,
        "elapsed_by_seed": {r["seed"]: r["elapsed_seconds"] for r in records},
    }, meta)


def summarize_alt(*, checks_dir=CHECKS_DIR):
    checks_dir = u.guard_path(checks_dir, output=True)
    records, meta = _registered_results("alt", ALT_SEEDS, checks_dir)
    return _check_record(checks_dir, "alt_summary.json", {"statuses": _status_counts(records)}, meta)


def timing(seed, *, root=u.RAW_DIR):
    if seed != TIMING_SEED:
        raise ValueError("Unregistered timing seed")
    path = u.guard_path(TIMING_PATH, output=True)
    if path.exists():
        raise FileExistsError(path)
    start = perf_counter()
    try:
        base = build_base_table(root=root)
        base_time = perf_counter() - start
        est, known, phases, error = _dataset_pair(seed, base, root, correlated=False)
        phases["base_table"] = base_time
    except Exception as exc:
        est = known = {"status": "不可计算"}
        phases, error = {}, f"{type(exc).__name__}: {exc}"
    path.parent.mkdir(parents=True, exist_ok=True)
    _exclusive(path, {
        "elapsed_seconds": perf_counter() - start, "steps": phases,
        "estimated_status": est["status"], "known_status": known["status"], "error": error,
    })
    return path
