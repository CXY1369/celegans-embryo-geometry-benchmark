"""Pre-opening checks and registered synthetic controls for Zenodo 50."""

from ast import literal_eval
from collections import defaultdict
from dataclasses import dataclass
from hashlib import file_digest
import math
import os
from pathlib import Path
import re
import subprocess
import sys
from time import perf_counter
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from embryo4d.baselines.l0_corr import KERNEL_JITTER, L0CorrGenerator, _kernel, _lookup, query_share
from embryo4d.eval.constants import select_eval_frames
from embryo4d.events.lineage import parse_cell_name
from embryo4d.manifest import get_git_info, sha256_file
from embryo4d.registration.body_axes import find_t0_and_axis_frames
from . import zenodo50 as z
from .du2019 import DuAxes, _CHIRALITY_PAIRS, axes_from_coordinates, chirality_pairs
from .du_confirm import _canonical_json, _sync_dir

CHECKS_DIR = z.BASE_DIR / "checks"
DEV_DIR = z.REPO_ROOT / "runs/zenodo50_dev"
NULL_SEEDS = range(20261411, 20261421)
ALT_SEEDS = range(20261421, 20261426)
TIMING_SEED = 20269911
DESELECT = "tests/test_du_confirm.py::test_real_open_dry_run_uses_no_tested_models"


def _check_path(checks_dir, name):
    path = z.checked_path(Path(checks_dir) / name)
    if os.path.lexists(path):
        raise FileExistsError(path)
    return path


def _write_check(path, detail):
    info = get_git_info(z.REPO_ROOT)
    data = _canonical_json({**detail, "commit": info["commit"], "dirty": info["dirty"]})
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(data + b"\n")
        stream.flush()
        os.fsync(stream.fileno())
    _sync_dir(path.parent)
    return path


def _position_members(archive, names):
    result = {}
    with ZipFile(archive) as outer:
        for name in names:
            member = z._members(name)[-1]
            with outer.open(member) as stream:
                result[member] = file_digest(stream, "sha256").hexdigest()
    return result


def _reference_rows(text):
    lines = text.splitlines()
    result = {}
    size = len(z.STAGES_Z) + 2
    if len(lines) != len(z.OPEN) * size:
        raise ValueError("Independent reference has an unexpected number of lines")
    for i in range(0, len(lines), size):
        header = lines[i].split()
        if header[::2] != ["embryo", "frame_t0", "rejected_name_kinds", "rejected_rows"]:
            raise ValueError("Independent reference has invalid embryo fields")
        record = dict(zip(header[2::2], map(int, header[3::2]), strict=True))
        record["chirality"] = literal_eval(lines[i + 1].removeprefix("chirality "))
        stages = {}
        for line in lines[i + 2:i + size]:
            keys, values = line.split()[::2], line.split()[1::2]
            values = [int(v) if j < 3 else float(v) for j, v in enumerate(values)]
            fields = dict(zip(keys, values, strict=True))
            stages[fields.pop("stage")] = fields
        record["stages"] = stages
        result[header[1]] = record
    return result


def _open_record(embryo, archive):
    coordinates = z.read_coordinates(embryo, archive=archive)
    axes = axes_from_coordinates(embryo, coordinates)
    hand = chirality_pairs(axes.traj_df)
    traj = axes.traj_df.loc[axes.traj_df.t_min <= z.T_CUT_MIN]
    frames = select_eval_frames(traj, stages=z.STAGES_Z)
    sd = traj.groupby("frame")[z.XYZ].std(ddof=1)
    stages = {int(frame.stage_min): {
        "frame": int(frame.frame), "n_cells": int(frame.n_cells),
        **{f"std_{axis}": float(sd.loc[frame.frame, axis]) for axis in z.XYZ},
    } for frame in frames.itertuples()}
    return {
        "frame_t0": int(axes.frame_t0), "chirality": hand, "stages": stages,
        **{key: coordinates.attrs[key] for key in ("rejected_name_kinds", "rejected_rows")},
    }


def _reference_differences(actual, expected, key):
    if isinstance(expected, dict):
        if actual.keys() != expected.keys():
            return [f"{key}: fields differ"]
        return [diff for k in expected for diff in _reference_differences(actual[k], expected[k], f"{key}.{k}")]
    if isinstance(expected, float):
        match = actual is not None and math.isfinite(actual) and abs(actual - expected) <= .01
    else:
        match = type(actual) is type(expected) and actual == expected
    return [] if match else [f"{key}: observed {actual!r}, reference {expected!r}"]


def check_open(*, checks_dir=CHECKS_DIR, archive=z.ARCHIVE):
    path = _check_path(checks_dir, "open.json")
    reference_sha = sha256_file(z.REFERENCE)
    if reference_sha != z.REFERENCE_SHA256:
        raise ValueError("Independent reference digest mismatch")
    expected = _reference_rows(z.REFERENCE.read_text())
    actual, errors = {}, []
    for e in z.OPEN:
        try:
            record = _open_record(e, archive)
            actual[e] = record
            errors.extend(_reference_differences(record, expected[e], e))
            if record["chirality"]["passed"] != (z.expected_open_result(e) == "合格"):
                errors.append(f"{e}: unexpected chirality qualification")
        except Exception as exc:
            errors.append(f"{e}: {type(exc).__name__}: {exc}")
    return _write_check(path, {"passed": not errors, "errors": errors, "embryos": actual,
                               "reference_sha256": reference_sha, "member_sha256": _position_members(archive, z.OPEN)})


@dataclass(frozen=True)
class Skeleton:
    embryo: str
    nn: int
    frame_t0: int
    frames: dict[int, tuple[str, ...]]
    valid_by_frame: dict[int, int]


def _name_frames(embryo, archive):
    names = z.read_names(embryo, archive=archive)
    frame_t0, _, _ = find_t0_and_axis_frames(names)
    traj = names.assign(t_min=(names.frame - frame_t0) * z.DT_MIN)
    return int(frame_t0), traj, names.attrs


def _frame_rosters(traj):
    return {int(frame): tuple(sorted(group.cell)) for frame, group in traj.groupby("frame", sort=True)}


def skeleton(*, archive=z.ARCHIVE, inv=None):
    inv = z.inventory(archive) if inv is None else inv
    result = {}
    for row in inv.itertuples():
        start, traj, meta = _name_frames(row.embryo, archive)
        rosters = _frame_rosters(traj.loc[traj.t_min.between(0, z.T_CUT_MIN)])
        result[row.embryo] = Skeleton(row.embryo, row.nn, start, rosters, meta["valid_by_frame"])
    return result


def _check_embryo_names(e, archive):
    frame_t0, traj, meta = _name_frames(e, archive)
    errors = []
    for left, right in _CHIRALITY_PAIRS:
        if not set(traj.loc[traj.cell == left, "frame"]).intersection(traj.loc[traj.cell == right, "frame"]):
            errors.append(f"{e}: no common frame for {left}/{right}")
    cut = traj.loc[traj.t_min <= z.T_CUT_MIN]
    recorded = {}
    for stage in z.STAGES_Z:
        try:
            frame = select_eval_frames(cut, stages=(stage,)).iloc[0]
            recorded[stage] = {"frame": int(frame.frame), "n_cells": int(frame.n_cells)}
        except ValueError as exc:
            errors.append(f"{e}: stage {stage}: {exc}")
    rosters = _frame_rosters(cut)
    if len(recorded) == len(z.STAGES_Z):
        coordinates = cut.assign(**dict.fromkeys(z.XYZ, 0.))
        axes = DuAxes(e, frame_t0, [], np.eye(3), coordinates)
        built = z.tables_from_truncated_axes(axes)
        birth = built.cells_df.set_index("cell").birth_t_min
        initial = set(rosters[frame_t0])
        for stage, record in recorded.items():
            missing = sorted(c for c in rosters[record["frame"]] if c not in initial and not np.isfinite(birth[c]))
            if missing:
                errors.append(f"{e}: stage {stage}: noninitial cells without finite birth: {', '.join(missing)}")
    return ({"frame_t0": frame_t0, "stages": recorded, "rejected_name_kinds": meta["rejected_name_kinds"]},
            {s: set(rosters[row["frame"]]) for s, row in recorded.items()}, errors)


def check_names(*, checks_dir=CHECKS_DIR, archive=z.ARCHIVE):
    path = _check_path(checks_dir, "names.json")
    open_path = path.parent / "open.json"
    opened = z.read_json(open_path)
    if opened.get("passed") is not True:
        raise ValueError("Names check requires the passing open check")
    inv = z.inventory(archive)
    errors, stages, embryos, counts = [], {}, {}, {}
    for e in inv.embryo:
        try:
            embryos[e], stages[e], errors_e = _check_embryo_names(e, archive)
            errors.extend(errors_e)
        except Exception as exc:
            errors.append(f"{e}: {type(exc).__name__}: {exc}")
    qualified = [e for e in inv.embryo if e not in z.OPEN or opened["embryos"][e]["chirality"]["passed"]]
    for fold in z.folds(qualified, inv):
        counts[fold.session] = batch = {}
        for stage in z.STAGES_Z:
            donor_sets = [stages.get(d, {}).get(stage) for d in fold.donors]
            if any(cells is None for cells in donor_sets):
                continue
            donor_union = set().union(*donor_sets)
            for e in fold.scored:
                held = stages.get(e, {}).get(stage)
                if held is None:
                    continue
                best = max(len(held & d) for d in donor_sets)
                batch.setdefault(e, {})[stage] = {
                    "shared": len(held & donor_union), "max_shared_with_one_donor": best,
                    "absent_from_all_donors": len(held - donor_union),
                }
                if best < 3:
                    errors.append(f"{e}: stage {stage}: fewer than three shared names with any donor")
    return _write_check(path, {"passed": not errors, "errors": errors, "embryos": embryos, "folds": counts,
                               "open_check_sha256": sha256_file(open_path),
                               "member_sha256": _position_members(archive, inv.embryo)})


def _parameter_source(archive):
    source = {}
    for e in z.OPEN:
        row, prepared = z.prepare(e, archive=archive)
        if row["result"] != z.expected_open_result(e):
            raise ValueError(f"{e}: unexpected open qualification {row['result']}")
        if prepared is not None:
            source[e] = prepared
    return source


def build_base_table(source=None, *, archive=z.ARCHIVE):
    source = _parameter_source(archive) if source is None else source
    values = defaultdict(lambda: defaultdict(list))
    for prepared in source.values():
        for frame, group in prepared.traj_df.groupby("frame", sort=True):
            j = int(frame) - prepared.frame_t0
            xyz = group[z.XYZ].to_numpy()
            for cell, centered in zip(group.cell, xyz - xyz.mean(axis=0), strict=True):
                values[cell][j].append(centered)
    return {c: {j: np.mean(positions, axis=0) for j, positions in times.items()} for c, times in values.items()}


def _base_position(base, cell, j):
    ancestor = cell
    while ancestor:
        if ancestor in base:
            times = base[ancestor]
            nearest = j if j in times else min(times, key=lambda t: (abs(j - t), t))
            return times[nearest]
        ancestor = parse_cell_name(ancestor).inferred_mother
    raise ValueError(f"No open-cohort position or known ancestor for {cell!r} at relative frame {j}")


def _from_frames(item, frames):
    traj = pd.DataFrame(
        [(item.embryo, c, f, (f - item.frame_t0) * z.DT_MIN, *p)
         for f, coords in frames.items() for c, p in zip(sorted(item.frames[f]), coords, strict=True)],
        columns=["embryo", "cell", "frame", "t_min", *z.XYZ],
    )
    traj.attrs["valid_by_frame"] = item.valid_by_frame
    return z.tables_with_cutoff_censoring(DuAxes(item.embryo, item.frame_t0, [], np.eye(3), traj))


def _roster(item):
    return sorted({cell for cells in item.frames.values() for cell in cells})


def _normal(seed, nn, stream):
    return np.random.default_rng(np.random.SeedSequence([seed, nn, stream]))


def make_null_dataset(seed, base, skeleton):
    result = {}
    for embryo, item in skeleton.items():
        cells = _roster(item)
        offsets = dict(zip(cells, _normal(seed, item.nn, 0).normal(0., 2., (len(cells), 3)), strict=True))
        eps = _normal(seed, item.nn, 1)
        frames = {}
        for f, roster in sorted(item.frames.items()):
            j = f - item.frame_t0
            frames[f] = (np.stack([_base_position(base, c, j) + offsets[c] for c in sorted(roster)])
                         + eps.normal(0., .3, (len(roster), 3)))
        result[embryo] = _from_frames(item, frames)
    return result


_FIT_FIELDS = ("cell_mu", "cell_chol", "t0_birth", "cell_km", "fg_km", "cell_obs_dur",
               "gen_obs_dur", "dt_min", "fg_letter_birth_offset", "gen_birth_offset",
               "fg_iso_std", "gen_iso_std", "global_iso_std", "cell_n")
_TUPLE_KEYS = {"fg_km", "fg_letter_birth_offset", "fg_iso_std"}


def _freeze(gen):
    frozen = {}
    for field in _FIT_FIELDS:
        value = getattr(gen, field)
        if isinstance(value, dict):
            frozen[field] = [[k, v.tolist() if isinstance(v, np.ndarray) else v] for k, v in sorted(value.items())]
        else:
            frozen[field] = value
    return frozen


def _thaw(calibration):
    gen = L0CorrGenerator("kernel", stages=z.STAGES_Z)
    for field, value in calibration["fit"].items():
        if isinstance(value, list):
            value = {
                tuple(k) if field in _TUPLE_KEYS else k: np.asarray(v) if isinstance(v, list) else v
                for k, v in value
            }
        setattr(gen, field, value)
    gen.corr_params = {"ell": calibration["ell"], "share": {int(s): v for s, v in calibration["share"].items()}}
    gen.n_unseen_fallbacks = 0
    return gen


def calibrate(*, checks_dir=CHECKS_DIR, archive=z.ARCHIVE):
    path = _check_path(checks_dir, "calibration.json")
    for name in ("open.json", "names.json"):
        if z.read_json(path.parent / name).get("passed") is not True:
            raise ValueError(f"Calibration requires passing {name}")
    source = _parameter_source(archive)
    tables = z.concat_du(list(source.values()))
    train = z.du_train_tables(tables, list(source))
    causal, corr = z.new_arms()
    causal.fit(train, {}, "B2", "centered")
    corr.fit(train, {}, "B2", "centered")
    shares = corr.corr_params["share"]
    return _write_check(path, {
        "passed": True, "fit": _freeze(corr), "donors": list(source), "ell": corr.corr_params["ell"],
        "share": shares, "all_zero": not any(shares.values()), **z.fit_diagnostics(corr),
        "member_sha256": _position_members(archive, z.OPEN),
    })


def make_alt_dataset(seed, calibration, skeleton, base):
    gen = _thaw(calibration) if isinstance(calibration, dict) else calibration
    result = {}
    for embryo, item in skeleton.items():
        zero = {f: np.zeros((len(cells), 3)) for f, cells in sorted(item.frames.items())}
        lifespans = _from_frames(item, zero).cells_df.set_index("cell")
        initial = set(item.frames[item.frame_t0])
        cells = _roster(item)
        independent = dict(zip(cells, _normal(seed, item.nn, 0).standard_normal((len(cells), 3)), strict=True))
        known = [c for c in cells if c in gen.cell_mu]
        shared = {}
        if known:
            ref = np.stack([gen.cell_mu[c][5] for c in known])
            kernel = _kernel(cdist(ref, ref), gen.corr_params["ell"])
            chol = np.linalg.cholesky((kernel + KERNEL_JITTER * np.eye(len(known))) / (1 + KERNEL_JITTER))
            shared = dict(zip(known, chol @ _normal(seed, item.nn, 1).standard_normal((len(known), 3)), strict=True))
        frames, missing = {}, 0
        birth_info = {c: (gen.t0_birth.get(c, 0.) if c in initial else row.birth_t_min,
                          row.founder, row.generation)
                      for c, row in lifespans.iterrows()}
        for f, roster in sorted(item.frames.items()):
            j = f - item.frame_t0
            time = j * z.DT_MIN
            a = query_share(gen.corr_params["share"], None, time, stages=z.STAGES_Z)
            coords = []
            for cell in sorted(roster):
                birth, founder, generation = birth_info[cell]
                if cell not in initial and not np.isfinite(birth):
                    coords.append(_base_position(base, cell, j) + gen.global_iso_std * independent[cell])
                    missing += 1
                    continue
                mu, factor = _lookup(gen, cell, time, birth, np.nan, founder, generation)
                latent = independent[cell]
                if cell in shared:
                    latent = np.sqrt(1 - a) * latent + np.sqrt(a) * shared[cell]
                coords.append(mu + factor @ latent)
            frames[f] = coords
        prepared = _from_frames(item, frames)
        prepared.builder_notes["missing_birth_fallbacks"] = missing
        result[embryo] = prepared
    return result


def run_dataset(dataset, inv=None):
    inv = z.inventory() if inv is None else inv
    records = []
    try:
        seeds = z.seed_table(inv)
        for fold in z.folds(dataset, inv):
            result = z.run_fold(fold, dataset, seeds=seeds, describe=False)
            records.append(result.record)
        stats = z.aggregate(records, z._sessions(inv))
        if not all(math.isfinite(stats[key]["mean_diff"]) for key in z._END_POINTS):
            raise ValueError("Nonfinite synthetic statistic")
        return {"status": z._decision(stats["local_um"]), **stats,
                "fold_fit": {r["session"]: {"ell": r["ell"], "share": r["share"]} for r in records}}
    except Exception as exc:
        return {"status": "不可计算", "error": f"{type(exc).__name__}: {exc}"}


def _datasets(seed, archive, calibration=None):
    inv = z.inventory(archive)
    try:
        base = build_base_table(archive=archive)
        structure = skeleton(archive=archive, inv=inv)
        dataset = (make_null_dataset(seed, base, structure) if calibration is None
                   else make_alt_dataset(seed, calibration, structure, base))
    except Exception as exc:
        return {"status": "不可计算", "error": f"技术异常: {type(exc).__name__}: {exc}"}
    result = run_dataset(dataset, inv)
    if calibration is not None:
        result["missing_birth_fallbacks"] = {e: d.builder_notes["missing_birth_fallbacks"] for e, d in dataset.items()}
    return result


def _run_registered(seed, series, allowed, checks_dir, archive):
    if seed not in allowed:
        raise ValueError(f"Unregistered {series} seed")
    path = _check_path(checks_dir, f"{series}/{seed}.json")
    names_path = path.parent.parent / "names.json"
    names = z.read_json(names_path)
    if names.get("passed") is not True:
        raise ValueError("Synthetic dataset requires passing name preflight")
    if series == "null" and seed != NULL_SEEDS.start:
        first = z.read_json(path.parent / f"{NULL_SEEDS.start}.json")
        if (first["status"] not in z.STATUSES[:3] or first["seconds"] * len(NULL_SEEDS) > 8 * 3600):
            raise ValueError("First registered null dataset failed or projects more than eight hours")
    calibration_path = path.parent.parent / "calibration.json"
    calibration = z.read_json(calibration_path) if series == "alt" else None
    if calibration and calibration["all_zero"]:
        raise ValueError("开放胚胎上无可标定的联动")
    start = perf_counter()
    result = _datasets(seed, archive, calibration)
    elapsed = perf_counter() - start
    projected = elapsed * len(NULL_SEEDS) if series == "null" and seed == NULL_SEEDS.start else None
    return _write_check(path, {
        **result, "seed": seed, "seconds": elapsed, "projected_seconds": projected,
        "passed": result["status"] in z.STATUSES[:3] and (projected is None or projected <= 8 * 3600),
        "names_check_sha256": sha256_file(names_path),
        "calibration_sha256": sha256_file(calibration_path) if calibration is not None else None,
        "member_sha256": _position_members(archive, z.inventory(archive).embryo),
    })


def run_null_dataset(seed, *, checks_dir=CHECKS_DIR, archive=z.ARCHIVE):
    return _run_registered(seed, "null", NULL_SEEDS, checks_dir, archive)


def run_alt_dataset(seed, *, checks_dir=CHECKS_DIR, archive=z.ARCHIVE):
    return _run_registered(seed, "alt", ALT_SEEDS, checks_dir, archive)


def _read_series(folder, series, seeds):
    paths = {str(seed): folder / series / f"{seed}.json" for seed in seeds}
    return ({seed: sha256_file(path) for seed, path in paths.items()},
            {seed: z.read_json(path) for seed, path in paths.items()})


def _null_gate(datasets):
    means = [value.get("local_um", {}).get("mean_diff") for value in datasets.values()]
    complete = len(means) == len(NULL_SEEDS) and all(
        row["status"] in z.STATUSES[:3] and row["passed"] is True for row in datasets.values()
    ) and all(value is not None and math.isfinite(value) for value in means)
    n_pass = sum(d["status"] == "过关" for d in datasets.values())
    average = float(np.mean(means)) if complete else None
    se = float(np.std(means, ddof=1) / math.sqrt(len(means))) if complete else None
    bound = average - 2 * se if complete else None
    return {"mean_diff": average, "se": se, "lower_bound": bound, "n_pass": n_pass,
            "passed": complete and n_pass <= 1 and bound >= z.PASS_MEAN_UM}


def summarize_null(*, checks_dir=CHECKS_DIR):
    path = _check_path(checks_dir, "null_summary.json")
    hashes, datasets = _read_series(path.parent, "null", NULL_SEEDS)
    return _write_check(path, {**_null_gate(datasets), "dataset_sha256": hashes,
                               "datasets": {s: d["status"] for s, d in datasets.items()}})


def summarize_alt(*, checks_dir=CHECKS_DIR):
    path = _check_path(checks_dir, "alt_summary.json")
    calibration_path = path.parent / "calibration.json"
    calibration = z.read_json(calibration_path)
    result = {"calibration_sha256": sha256_file(calibration_path)}
    if calibration["all_zero"]:
        result.update(skipped=True, dataset_sha256={}, note="开放胚胎上无可标定的联动。灵敏度未测。")
    else:
        hashes, datasets = _read_series(path.parent, "alt", ALT_SEEDS)
        n_pass = sum(d["status"] == "过关" for d in datasets.values())
        result.update(skipped=False, dataset_sha256=hashes, n_pass=n_pass,
                      injected={"ell": calibration["ell"], "share": calibration["share"]},
                      datasets={s: {"status": d["status"],
                                    "mean_um": d.get("local_um", {}).get("mean_diff"),
                                    "mean_normalized": d.get("local_normalized", {}).get("mean_diff"),
                                    "recovered": d.get("fold_fit"), "error": d.get("error")}
                                for s, d in datasets.items()})
        if n_pass < 4:
            result["note"] = "本检验对开放胚胎标定出的这一量级的联动灵敏度不足"
    return _write_check(path, result)


def timing(seed, *, archive=z.ARCHIVE, dev_dir=DEV_DIR):
    if seed != TIMING_SEED:
        raise ValueError("Timing requires the development seed")
    path = _check_path(dev_dir, f"timing_{seed}.json")
    start = perf_counter()
    result = _datasets(seed, archive)
    return _write_check(path, {**result, "seed": seed, "seconds": perf_counter() - start,
                               "passed": result["status"] in z.STATUSES[:3]})


def check_tests(*, checks_dir=CHECKS_DIR):
    path = _check_path(checks_dir, "tests.json")
    command = [sys.executable, "-m", "pytest", "-o", "addopts=", "-q", "--deselect", DESELECT]
    run = subprocess.run(command, cwd=z.REPO_ROOT, capture_output=True, text=True, check=False)
    lines = (run.stdout + "\n" + run.stderr).splitlines()
    summary = next((line for line in reversed(lines) if re.search(r"\bin [\d.]+s", line)), "")
    return _write_check(path, {"passed": run.returncode == 0 and "1 deselected" in summary,
                               "returncode": run.returncode, "pytest_summary": summary,
                               "deselected_test": DESELECT})


def lock_checks(checks_dir, commit, inv, members):
    names = ["open.json", "names.json", "calibration.json", "tests.json", "null_summary.json", "alt_summary.json"]
    names.extend(f"null/{seed}.json" for seed in NULL_SEEDS)
    calibration = z.read_json(checks_dir / "calibration.json")
    if not calibration["all_zero"]:
        names.extend(f"alt/{seed}.json" for seed in ALT_SEEDS)
    paths = {name: z.checked_path(checks_dir / name) for name in names}
    checks = {name: z.read_json(path) for name, path in paths.items()}
    hashes = {name: sha256_file(path) for name, path in paths.items()}
    for name, record in checks.items():
        if record.get("commit") != commit or record.get("dirty") is not False:
            raise ValueError(f"Check provenance differs: {name}")
    for name in ("open.json", "names.json", "calibration.json", "tests.json", "null_summary.json"):
        if checks[name].get("passed") is not True:
            raise ValueError(f"Check did not pass: {name}")
    open_hashes = {r.zip_member: members[r.zip_member] for r in inv.itertuples() if r.group == "open"}
    all_hashes = {member: members[member] for member in inv.zip_member}
    if (checks["open.json"]["reference_sha256"] != z.REFERENCE_SHA256
            or checks["open.json"]["member_sha256"] != open_hashes
            or calibration["member_sha256"] != open_hashes
            or checks["names.json"]["member_sha256"] != all_hashes
            or checks["names.json"]["open_check_sha256"] != hashes["open.json"]
            or checks["tests.json"]["deselected_test"] != DESELECT):
        raise ValueError("Check input digests differ from registered inputs")
    for series, seeds in (("null", NULL_SEEDS), ("alt", () if calibration["all_zero"] else ALT_SEEDS)):
        digest_by_seed = {}
        records = {}
        for seed in seeds:
            name = f"{series}/{seed}.json"
            record = checks[name]
            if (record["seed"] != seed or record["member_sha256"] != all_hashes
                    or record["names_check_sha256"] != hashes["names.json"]
                    or record["calibration_sha256"] != (hashes["calibration.json"] if series == "alt" else None)):
                raise ValueError(f"Synthetic dataset input digests differ: {name}")
            digest_by_seed[str(seed)] = hashes[name]
            records[str(seed)] = record
        summary = checks[f"{series}_summary.json"]
        if summary["dataset_sha256"] != digest_by_seed:
            raise ValueError(f"{series} summary dataset digests differ")
        if series == "null" and not _null_gate(records)["passed"]:
            raise ValueError("Synthetic null gate did not pass when recomputed")
        if series == "alt" and (summary["skipped"] is not calibration["all_zero"]
                                or summary["calibration_sha256"] != hashes["calibration.json"]):
            raise ValueError("Alternative summary does not match calibration")
    return hashes
