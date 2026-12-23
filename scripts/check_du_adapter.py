"""Verify the Du 2019 adapter and membrane-free B2 scoring against frozen inputs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import pandas as pd

from embryo4d.baselines.base import build_b2_test_inputs, prepare_train_tables
from embryo4d.baselines.l0_causal import L0CausalGenerator
from embryo4d.baselines.l0_corr import L0CorrGenerator
from embryo4d.baselines.reference_r import ReferenceRGenerator
from embryo4d.eval.constants import STAGES_MIN, make_sample_seeds, select_eval_frames
from embryo4d.eval.cv_inner import CV_I0, cv_units
from embryo4d.eval.membrane_free import Arm, load_source_tables, sample_arms, score_samples, stage_edges
from embryo4d.eval.runner import (
    _compute_real_stage_nn_p01,
    _compute_train_stage_means_and_vars,
    _extract_true_stage_positions,
)
from embryo4d.external import du2019 as du
from embryo4d.manifest import get_git_info, sha256_file
from embryo4d.registration.body_axes import FOUR_CELLS, check_chirality, find_t0_and_axis_frames

if __package__:
    from . import run_m2_l0_corr_probe as corr_probe
else:
    import run_m2_l0_corr_probe as corr_probe

REPO_ROOT = Path(__file__).resolve().parents[1]
ARCHIVED = REPO_ROOT / "runs/after_m2_l0_corr_probe/20261208T064328Z"
USABILITY = REPO_ROOT / "runs/du2019_usability/20261208T212324.569095Z"
BLOCKS = (2, 3)
ARM_NAMES = ("R", "L0_causal", "L0_corr")
COMPARED_FIELDS = (
    "p3_local_macro", "p3_local_by_stage", "p3_full_macro", "coverage_90_macro",
    "width_90_um_macro", "overlap_lt_2um_macro", "overlap_lt_p01_real_macro",
    "overlap_by_stage", "p1_delta_vs_R_macro", "p1_delta_vs_R_by_stage",
)
LR_M_REFERENCE = 1.2690740030042975


def _row_key(row):
    return row["fold_id"], row["embryo"], row["generator"]


def _index_rows(rows, expected_keys, label):
    indexed = {}
    for row in rows:
        key = _row_key(row)
        if key in indexed:
            raise ValueError(f"{label}: duplicate row {key!r}")
        indexed[key] = row
    missing, extra = expected_keys - indexed.keys(), indexed.keys() - expected_keys
    if missing or extra:
        raise ValueError(f"{label}: missing rows={sorted(missing)!r}, extra rows={sorted(extra)!r}")
    return indexed


def compare_archive_rows(archived, observed, expected_keys) -> int:
    old = _index_rows(archived, expected_keys, "archive")
    new = _index_rows(observed, expected_keys, "recomputed")
    for key in sorted(expected_keys):
        for field in COMPARED_FIELDS:
            for label, row in (("archive", old[key]), ("recomputed", new[key])):
                if field not in row:
                    raise ValueError(f"{key!r}: missing field {field!r} in {label}")
            a = corr_probe._json_value(old[key][field])
            b = corr_probe._json_value(new[key][field])
            if a != b:
                raise ValueError(f"{key!r}, {field}: archived={a!r}, recomputed={b!r}")
    return len(expected_keys)


def _test_inputs(embryo, traj, cells, events, frames):
    ef = frames.loc[frames.embryo == embryo].sort_values("stage_min")
    schedule = [(int(r.stage_min), int(r.frame), float(r.t_min)) for r in ef.itertuples(index=False)]
    inputs = build_b2_test_inputs(
        embryo, traj.loc[traj.embryo == embryo], cells.loc[cells.embryo == embryo],
        events.loc[events.embryo == embryo], schedule, frame="centered",
    )
    return inputs, dict(zip(ef.t_min, ef.stage_min, strict=True)), dict(zip(ef.stage_min, ef.n_cells, strict=True))


def validate_archive(source, paths) -> dict:
    units = cv_units()
    expected = {(u["fold_id"], e, name) for u in units for e in u["eval_embryos"] for name in ARM_NAMES}
    archived = {}
    for block, path in zip(BLOCKS, paths, strict=True):
        rows = json.loads(path.read_text(encoding="utf-8"))["rows"]
        archived[block] = _index_rows((row for row in rows if row["generator"] in ARM_NAMES),
                                      expected, f"archive block {block}")

    true_positions = _extract_true_stage_positions(source.traj_df, source.eval_frames_df)
    compared = dict.fromkeys(BLOCKS, 0)
    for unit in units:
        fold = unit["fold_id"]
        print(f"Validation 1: fold {fold}", flush=True)
        train_embryos = sorted(unit["train_embryos"])
        train = prepare_train_tables(source.traj_df, source.cells_df, source.events_df, train_embryos,
                                     frame="centered", mode="B2")
        arms = [
            Arm("R", ReferenceRGenerator(), len(train_embryos)),
            Arm("L0_causal", L0CausalGenerator(deterministic_mean=False), 16),
            Arm("L0_corr", L0CorrGenerator(structure="kernel", inflate=False, audit=None), 16),
        ]
        for arm in arms:
            arm.generator.fit(train, {}, mode="B2", frame="centered")
        means, _ = _compute_train_stage_means_and_vars(train_embryos, true_positions, frame="centered")
        real_nn_p01 = _compute_real_stage_nn_p01(true_positions, train_embryos)
        for embryo in unit["eval_embryos"]:
            inputs, stage_map, counts = _test_inputs(
                embryo, source.traj_df, source.cells_df, source.events_df, source.eval_frames_df,
            )
            truth = {s: true_positions[(embryo, s)] for s in STAGES_MIN}
            edges = stage_edges(means, truth)
            keys = {(fold, embryo, name) for name in ARM_NAMES}
            for block in BLOCKS:
                seeds = {
                    arm.name: make_sample_seeds(unit["sampling_base"], 0, 4 if arm.name == "R" else block, arm.M)
                    for arm in arms
                }
                samples = sample_arms(arms, inputs, seeds, stage_map)
                observed = score_samples(samples, truth, edges, source.rs_map, real_nn_p01, counts, embryo=embryo)
                try:
                    compared[block] += compare_archive_rows(
                        (archived[block][key] for key in keys),
                        ({**row, "fold_id": fold} for row in observed), keys,
                    )
                except ValueError as exc:
                    raise ValueError(f"Validation 1, block {block}: {exc}") from exc
    return {"rows": sum(compared.values()), "rows_by_block": compared,
            "fields": len(COMPARED_FIELDS), "differences": 0}


def _require_equal(observed, expected, label, *, atol=None):
    equal = observed == expected if atol is None else abs(observed - expected) <= atol
    if not equal:
        raise ValueError(f"{label}: archived={expected!r}, recomputed={observed!r}")


def validate_open(tables, paths) -> dict:
    timing, chirality, builder = [pd.read_csv(p).set_index("embryo") for p in paths[:3]]
    shape = pd.read_csv(paths[3])
    shape = shape.loc[shape.group == "Du_open"].set_index(["embryo", "stage_min"])
    frames = select_eval_frames(tables.traj_df)
    pair_records = {}
    max_chirality = max_shape = 0.0
    axes = ["ap", "lr", "dv"]
    for embryo, record in tables.embryos.items():
        traj = record.traj_df
        observed_timing = {
            "t0": record.frame_t0, "axis_frame_ids": ",".join(map(str, record.axis_frames)),
            "first_t_min": traj.t_min.min(), "last_t_min": traj.t_min.max(),
        }
        for field, value in observed_timing.items():
            _require_equal(value, timing.loc[embryo, field], f"{embryo} timing {field}")

        observed_chirality = check_chirality(traj)
        _require_equal(observed_chirality["frame"], chirality.loc[embryo, "frame"], f"{embryo} chirality frame")
        for field in ("abar_minus_abal_lr_um", "abpr_minus_abpl_lr_um"):
            actual, expected = observed_chirality[field], chirality.loc[embryo, field]
            _require_equal(actual, expected, f"{embryo} chirality {field}", atol=1e-9)
            max_chirality = max(max_chirality, abs(actual - expected))

        for field, value in {"cells": len(record.cells_df), "events": len(record.events_df)}.items():
            _require_equal(value, builder.loc[embryo, field], f"{embryo} builder {field}")
        for field, value in record.builder_notes.items():
            _require_equal(builder.loc[embryo, field], 0, f"{embryo} archived builder {field}")
            _require_equal(value, 0, f"{embryo} builder {field}")

        for row in frames.loc[frames.embryo == embryo].itertuples(index=False):
            observed = traj.loc[traj.frame == row.frame, axes].std(ddof=0)
            for axis, value in observed.items():
                expected = shape.loc[(embryo, row.stage_min), axis]
                _require_equal(value, expected, f"{embryo} stage {row.stage_min} shape {axis}", atol=1e-9)
                max_shape = max(max_shape, abs(value - expected))

        pairs = du.chirality_pairs(traj)
        if not pairs["passed"]:
            raise ValueError(f"{embryo}: chirality pairs failed: {pairs!r}")
        pair_records[embryo] = pairs

        inputs, _, _ = _test_inputs(embryo, traj, record.cells_df, record.events_df, frames)
        _require_equal(set(inputs.t0_state), set(FOUR_CELLS), f"{embryo} B2 founders")

    train = du.du_train_tables(tables, du.DU_OPEN)
    _require_equal(train.dt_min, du.DT_DU, "Du B2 training dt_min")
    return {
        "embryos": len(pair_records), "timing_equal": True, "builder_equal": True,
        "builder_anomalies_zero": True, "b2_t0_four_cells": True, "training_dt_min": train.dt_min,
        "chirality_frame_equal": True, "chirality_max_abs_error": float(max_chirality),
        "chirality_pairs": pair_records, "shape_max_abs_error": float(max_shape),
    }


def check_names(read_names, source_names_by_stage) -> tuple[pd.DataFrame, list[dict]]:
    names_by_embryo = {}
    failures = []
    for embryo in du.DU_ALL:
        stages = STAGES_MIN[:-1] if embryo in du.DU_EXTRA else STAGES_MIN
        try:
            track = read_names(embryo)
            t0, _, _ = find_t0_and_axis_frames(track)
            timed = track.assign(t_min=(track.frame - t0) * du.DT_DU)
            frames = select_eval_frames(timed, stages=stages)
        except ValueError as exc:
            failures.append({"embryo": embryo, "check": str(exc)})
            continue
        frame_cells = track.groupby("frame").cell.agg(set)
        names_by_embryo[embryo] = {int(r.stage_min): frame_cells.loc[r.frame]
                                   for r in frames.itertuples(index=False)}
        if embryo in du.DU_OPEN:
            continue
        frames_by_name = {name: set(group.frame) for name, group in track.groupby("cell")}
        for left, right in (("ABal", "ABar"), ("ABpl", "ABpr")):
            if not (frames_by_name.get(left, set()) & frames_by_name.get(right, set())):
                failures.append({"embryo": embryo, "check": f"no common frame for {left}/{right}"})

    fold_train = {}
    for holdouts in du.DU_FOLDS.values():
        training = set(du.DU_OPEN) | (set(du.DU_EVAL) - set(holdouts))
        union = {s: set().union(*(names_by_embryo.get(e, {}).get(s, set()) for e in training))
                 for s in STAGES_MIN}
        fold_train.update(dict.fromkeys(holdouts, union))

    rows = []
    for embryo in sorted((*du.DU_EVAL, *du.DU_EXTRA)):
        for stage, names in names_by_embryo.get(embryo, {}).items():
            main = len(names & source_names_by_stage[stage])
            fold = len(names & fold_train[embryo][stage]) if embryo in fold_train else None
            rows.append({"embryo": embryo, "stage_min": stage, "n_cells": len(names),
                         "main_nodes": main, "fold_nodes": fold})
            for label, count in (("main_nodes", main), ("fold_nodes", fold)):
                if count is not None and count < 2:
                    failures.append({"embryo": embryo, "stage_min": stage, "check": label, "nodes": count})
    return pd.DataFrame(rows, columns=["embryo", "stage_min", "n_cells", "main_nodes", "fold_nodes"]
                        ).astype({"fold_nodes": "Int64"}), failures


def main(argv=None):
    args_in = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(args_in)
    started = perf_counter()
    git = get_git_info(REPO_ROOT)
    if git["dirty"] is not False or not git["commit"]:
        raise ValueError("Du adapter check requires a clean Git working tree and known HEAD")
    directory = args.output_dir
    directory.mkdir(parents=True, exist_ok=False)
    manifest_path = directory / "manifest.json"
    manifest = {
        "commit": git["commit"], "clean_worktree": True, "started_utc": corr_probe._now(),
        "command": [sys.executable, sys.argv[0], *args_in], "input_sha256": {}, "outputs": {},
        "status": "running", "step_seconds": {},
    }
    corr_probe._write_json(manifest_path, manifest)

    def hash_inputs(paths):
        for path in paths:
            manifest["input_sha256"][str(path.resolve())] = sha256_file(path)

    def validation_1():
        source = load_source_tables()
        paths = [ARCHIVED / f"block_{block}.json" for block in BLOCKS]
        hash_inputs([*source.input_paths, *paths])
        corr_probe._write_json(directory / "validation_1.json", validate_archive(source, paths))
        return source

    def validation_2():
        paths = [USABILITY / f"{table}.csv" for table in ("timing", "chirality", "builder", "shape")]
        archive = du.RAW_DIR / "WT-compressed.7z"
        hash_inputs([*paths, archive, *(du._track_path(e) for e in du.DU_OPEN)])
        _require_equal(manifest["input_sha256"][str(archive.resolve())], du.ARCHIVE_SHA256, "Du archive SHA-256")
        tables = du.build_du_tables(du.DU_OPEN)
        corr_probe._write_json(directory / "validation_2.json", validate_open(tables, paths))
        return tables

    def names_precheck(source):
        hash_inputs(du._track_path(e) for e in (*du.DU_EVAL, *du.DU_EXTRA))
        truth = _extract_true_stage_positions(source.traj_df, source.eval_frames_df)
        means, _ = _compute_train_stage_means_and_vars(sorted(CV_I0), truth, frame="centered")
        rows, failures = check_names(du.read_du_names, {stage: set(cells) for stage, cells in means.items()})
        rows.to_csv(directory / "precheck_names.csv", index=False, na_rep="NA")
        corr_probe._write_json(directory / "precheck_names.json", {"passed": not failures, "failures": failures})
        if failures:
            raise ValueError(f"Names precheck failed for {len(failures)} checks; see precheck_names.json")

    def lr_coefficient(source, tables):
        ratio = du.stage_lr_ratio(tables.traj_df, source.traj_df)
        _require_equal(ratio["m"], LR_M_REFERENCE, "LR m", atol=1e-9)
        _require_equal(ratio["c"], du.LR_COEFFICIENT, "LR coefficient")
        corr_probe._write_json(directory / "lr_coefficient.json", ratio)

    def run_step(name, callback, *args):
        step_start = perf_counter()
        manifest["step"] = name
        corr_probe._write_json(manifest_path, manifest)
        try:
            return callback(*args)
        finally:
            manifest["step_seconds"][name] = perf_counter() - step_start

    try:
        source = run_step("validation_1", validation_1)
        tables = run_step("validation_2", validation_2)
        run_step("precheck_names", names_precheck, source)
        run_step("lr_coefficient", lr_coefficient, source, tables)
        manifest["status"] = "completed"
    except BaseException as exc:
        manifest["status"] = "stopped"
        manifest["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        manifest["outputs"] = {path.name: sha256_file(path) for path in sorted(directory.iterdir())
                               if path.is_file() and path != manifest_path}
        manifest["finished_utc"] = corr_probe._now()
        manifest["total_seconds"] = perf_counter() - started
        corr_probe._write_json(manifest_path, manifest)
    print(f"{manifest['total_seconds']:.2f} s total", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
