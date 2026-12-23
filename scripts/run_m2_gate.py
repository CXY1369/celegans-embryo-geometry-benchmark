#!/usr/bin/env python3
"""Validate the frozen c60 recipe on the registered M2 internal folds."""

from __future__ import annotations

import os

THREAD_ENV = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
for _name in THREAD_ENV:
    os.environ[_name] = "1"

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import dataclass, fields, is_dataclass, replace
from datetime import datetime, timezone
from functools import lru_cache
import hashlib
import inspect
import json
import multiprocessing
from pathlib import Path
import resource
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import traceback
from unittest.mock import patch

import numpy as np
import torch

import embryo4d.eval.harness_m2 as harness
import embryo4d.models.generator as generator_module
from embryo4d.config import load_config
from embryo4d.eval.constants import make_sample_seeds
from embryo4d.eval.cv_diagnostics import fold_diagnostics
from embryo4d.eval.cv_inner import load_cv_rules
from embryo4d.eval.harness_m2 import GeneratorSpec, build_inner_split, evaluate, load_harness_data, m1_baseline_specs
from embryo4d.manifest import get_git_info, sha256_file
from embryo4d.models.anchor import loo_causal_anchors
from embryo4d.models.features import build_training_set
from embryo4d.models.generator import M2Generator
from embryo4d.models.repulsion import ALPHA_BOOT_SEED, RepulsionStop, fit_inputs, fit_repulsion

if __package__:
    from . import run_m2_cv as cv
    from .run_m2_probe_v2 import dev_gate_preview, _registration
else:
    import run_m2_cv as cv
    from run_m2_probe_v2 import dev_gate_preview, _registration

ROOT = cv.ROOT
RULES = cv.RULES
CENTERED = cv.CENTERED
GATE_ROOT = ROOT / "runs/run_m2_gate"
CV_DIR = cv.RUNS / "cv_20261203_175647"
PREVIEW = cv.RUNS / "preview_20261203_220544"
THRESHOLD = ROOT / "runs/run_m2_cov90_threshold/20261129_151902/cov90_threshold.json"
DECISIONS_SHA = "02c5540f36abff4980bac0b7e202abda15b2620bd2aa3813b9218dc59763c6ac"
RECIPE = cv.C_T0 | cv.ARM_CHANGES["N0"] | cv.ARM_CHANGES["T1"]
RECIPE_ERROR = "c60 recipe differs from frozen C_t0 + N0 + T1"
GENERATORS = ("R", "L0", "c60")
BLOCKS = {1: 13, 2: 16}
DIAGNOSTICS_SEED = 20261206
BOOTSTRAP_SEED = 20261290
GATE_FIELDS = {
    "G1": "p1_delta_vs_R_macro", "G2_oob": "envelope_oob_macro",
    "G2_overlap": "overlap_lt_p01_real_macro", "G3": "p3_local_macro",
    "coverage": "coverage_90_macro",
}
REPORT_FIELDS = (*GATE_FIELDS.values(), "p3_full_macro", "width_90_um_macro")


@dataclass(frozen=True)
class GateFold:
    config: str | None
    config_sha256: str
    embryos: list[str]
    unit: dict
    output_dir: Path
    weights_dir: Path
    commit: str
    epochs_mig: int
    epochs_div: int
    input_sha256: str
    table_hashes: dict
    repulsion: dict
    repulsion_seconds: float = 0.0
    boot_seconds: float = 0.0


def _gate_unit(embryos, k):
    outer_train, train, validation = build_inner_split(k, list(embryos))
    outer_test, = set(embryos) - set(outer_train)
    if (k not in range(17) or len(embryos) != 17 or len(train) != 13 or len(validation) != 3
            or outer_test in train or outer_test in validation or set(train).intersection(validation)):
        raise ValueError(f"invalid registered gate split for fold {k}")
    return {"fold_id": k, "train_embryos": train, "eval_embryos": validation, "outer_test_embryo": outer_test}


def _validate_training(tables, registration, unit):
    expected = set(unit["train_embryos"])
    for source, names in (
        ("trajectories", tables.trajectories["embryo"]), ("cells", tables.cells["embryo"]),
        ("events", tables.events["embryo"]), ("last_frames", tables.last_frames),
        ("registration", registration["train_embryos"]), ("envelopes", registration["train_envelopes"]),
    ):
        actual = set(map(str, names))
        if actual != expected:
            raise ValueError(f"training embryo sets do not match: {source}: "
                             f"extra={sorted(actual - expected)}, missing={sorted(expected - actual)}")
    if expected.intersection(unit["eval_embryos"]) or unit["outer_test_embryo"] in expected | set(unit["eval_embryos"]):
        raise ValueError("training and evaluation sets overlap or include the outer test embryo")


_train_tables = cv._train_tables


def _checked_training(data, unit):
    tables = _train_tables(data, unit)
    registration = _registration(data, unit["train_embryos"])
    _validate_training(tables, registration, unit)
    return tables, registration


@lru_cache(maxsize=1)
def _gate_data(config):
    return load_harness_data(config)


def _gate_prepare_fold(data, k, output_dir, weights_dir, commit, recipe, *, config=None, epochs_mig=None,
                       epochs_div=None, reference_repulsion=None):
    unit = _gate_unit(data.embryos, k)
    tables, registration = _checked_training(data, unit)
    hashes = cv._training_hashes(tables, registration)
    repulsion_path = output_dir / f"repulsion_fit_f{k}.json"
    start = time.perf_counter()
    if reference_repulsion is None:
        training = build_training_set(tables, registration["train_envelopes"])
        loo = loo_causal_anchors(tables, recipe["t0_birth"])
        inputs = fit_inputs(training, loo, tables.events)
        payload = fit_repulsion(inputs, seed=ALPHA_BOOT_SEED).to_json()
    else:
        payload = cv._read(reference_repulsion)
    boot_seconds = payload["boot_seconds"]
    payload["boot_seconds"] = 0.0
    cv._write(repulsion_path, payload)
    if payload["stop_reasons"]:
        raise RepulsionStop(", ".join(payload["stop_reasons"]))
    return GateFold(
        config, sha256_file(load_config(config).config_path), data.embryos, unit, output_dir, weights_dir, commit,
        cv.MIGRATION_EPOCHS if epochs_mig is None else epochs_mig,
        cv._registered_division_epochs() if epochs_div is None else epochs_div,
        cv._hash(hashes), hashes, cv._file(repulsion_path) | {"input_sha256": payload["input_sha256"]},
        time.perf_counter() - start, boot_seconds,
    )


def _gate_generator_kwargs(fold, recipe, weights=None):
    kwargs = {
        "group": "C2", "division": "m2", "migration": "m2", "fold_id": fold.unit["fold_id"],
        "c": 57, "base_c": 50, "seed_config": 57, "all_embryos": fold.embryos,
        "epochs_mig": fold.epochs_mig, "epochs_div": fold.epochs_div,
        "repulsion_fit": fold.repulsion["path"], **recipe,
    }
    if weights is not None:
        kwargs.update(migration_weights=weights["mig"]["path"], division_weights=weights["div"]["path"])
    return kwargs


def _gate_weight_request(fold, kind, recipe):
    component = cv._component_recipe(kind, recipe)
    model = M2Generator(**_gate_generator_kwargs(fold, component))
    return {
        "schema": cv.CACHE_SCHEMA, "operator": kind, "gate_fold": fold.unit["fold_id"],
        "epochs": fold.epochs_mig if kind == "mig" else fold.epochs_div,
        "train_embryos": fold.unit["train_embryos"],
        "seed": model._migration_seed(57) if kind == "mig" else model._division_seed(),
        "recipe": component, "input_sha256": fold.input_sha256, "config_sha256": fold.config_sha256,
        "commit": fold.commit, "repulsion_fit_sha256": fold.repulsion["sha256"],
    }


def _training_summary(tables, training):
    def describe(value):
        if isinstance(value, np.ndarray):
            return {"dtype": str(value.dtype), "shape": list(value.shape),
                    "sha256": hashlib.sha256(value.tobytes()).hexdigest()}
        if is_dataclass(value):
            return {f.name: describe(getattr(value, f.name)) for f in fields(value)}
        if isinstance(value, tuple):
            return [describe(item) for item in value]
        return value

    division = training.division
    first_rows = []
    for frame_idx, mother_idx in zip(division.frame_idx[:20], division.mother_idx[:20], strict=True):
        frame = training.frames[frame_idx]
        first_rows.append({"embryo": frame.embryo, "frame": frame.frame, "frame_idx": int(frame_idx),
                           "mother_idx": int(mother_idx), "mother": frame.attrs.keys[mother_idx]})
    return {
        "tables": {name: hashlib.sha256(getattr(tables, name).to_csv(
            index=False, lineterminator="\n").encode()).hexdigest()
                   for name in ("trajectories", "cells", "events")},
        "frames": describe(training.frames), "division": describe(division),
        "division_count": len(division.frame_idx), "first_division_rows": first_rows,
    }


def _check_cancellation(cancel_file):
    if cancel_file is not None and cancel_file.exists():
        raise InterruptedError("gate stopped at the current stage boundary")


def _gate_fit_component(fold, kind, recipe, cancel_file=None, *, data=None, audit_training=False):
    data = _gate_data(fold.config) if data is None else data
    request = _gate_weight_request(fold, kind, recipe)
    k = fold.unit["fold_id"]
    cache = fold.weights_dir / f"f{k}"
    operator = "migration" if kind == "mig" else "division"
    kappa_path = fold.output_dir / f"kappa_f{k}.json"
    with cv._cache_lock(cache, kind, request):
        _check_cancellation(cancel_file)
        found = cv._find_weight(cache, kind, request)
        if found is not None:
            if kind == "mig":
                cv._write(kappa_path, found["kappa"])
            return found

        tables, registration = _checked_training(data, fold.unit)
        gen = M2Generator(**_gate_generator_kwargs(fold, request["recipe"]))

        def on_epoch_end(_operator, epoch, net):
            if cancel_file is not None:
                cv._write(fold.output_dir / f"progress_f{k}.json", {"stage": operator, "last_epoch": epoch})
            _check_cancellation(cancel_file)
            cv._assert_finite_parameters(net)

        captured = {}

        def capture(actual_tables, envelopes):
            training = build_training_set(actual_tables, envelopes)
            captured["training"] = _training_summary(actual_tables, training)
            return training

        fit_args = (tables, registration, "B2", CENTERED)
        fit_kw = {"fit_operators": frozenset({operator}), "on_epoch_end": on_epoch_end}
        if audit_training:
            with patch.object(generator_module, "build_training_set", capture):
                gen.fit(*fit_args, **fit_kw)
        else:
            gen.fit(*fit_args, **fit_kw)
        if kind == "mig":
            op, curve = gen.migration_op, gen.migration_loss_curve
            metadata = gen._expected_migration_metadata(fold.unit["train_embryos"], op.sigma_z, gen.repulsion_fit_result)
            kappa = gen.kappa_fit_result
            cv._write(kappa_path, kappa)
            captured["kappa"] = kappa
            captured["kappa_sha256"] = sha256_file(kappa_path)
        else:
            op, curve = gen.division_op, gen.division_loss_curve
            metadata = gen._expected_weight_metadata(fold.unit["train_embryos"])
        if not curve or not np.isfinite(curve).all():
            raise FloatingPointError(f"missing or non-finite {operator} loss")
        captured.update(fit_stage_seconds=gen.fit_stage_seconds, epoch_seconds=op.epoch_seconds)
        return cv._save_weight(cache, kind, request, metadata, op.net.state_dict(), curve, captured)


def _gate_specs(fold, recipe, weights, block, *, sample_count=None):
    l0 = next(spec for spec in m1_baseline_specs() if spec.name == "L0")
    c60 = GeneratorSpec("c60", cv._EvaluatedGenerator,
                        {"arm_name": "c60", **_gate_generator_kwargs(fold, recipe, weights)},
                        seed_index=BLOCKS[block])
    specs = [l0, c60]
    if sample_count is not None:
        specs = [replace(spec, M=sample_count) for spec in specs]
    return specs


def _is_science_stop(exc, component):
    if isinstance(exc, cv.ArmScienceStop):
        return component == "c60" and exc.arm == "c60"
    return component == "c60" and cv._scientific(exc)


def _gate_score_fold(data, fold, recipe, weights, *, sample_count=None, cancel_file=None):
    rows, blocks, stop = [], {}, None
    k = fold.unit["fold_id"]
    for block in BLOCKS:
        _check_cancellation(cancel_file)
        specs = _gate_specs(fold, recipe, weights, block, sample_count=sample_count)
        try:
            result = evaluate(specs, "inner", CENTERED, data, folds=[k], max_workers=1)
        except cv.ArmScienceStop as exc:
            if not _is_science_stop(exc, "c60"):
                raise
            stop = str(exc)
            break
        evaluated, = result["units"]
        if (evaluated["eval_embryos"] != fold.unit["eval_embryos"]
                or evaluated["train_embryos"] != fold.unit["train_embryos"]
                or evaluated["audit"]["outer_test_embryo"] != fold.unit["outer_test_embryo"]):
            raise ValueError(f"unexpected evaluation split in fold {k}")
        rows.extend({**row, "seed_block": block} for row in result["inner"]["rows"])
        blocks[block] = evaluated["audit"]
    return rows, blocks, stop


def _gate_diagnostics(data, fold, recipe, weights):
    tables, registration = _checked_training(data, fold.unit)
    gen = cv._EvaluatedGenerator(arm_name="c60", **_gate_generator_kwargs(fold, recipe, weights))
    gen.fit(tables, registration, "B2", CENTERED)
    return fold_diagnostics(data, fold.unit, {"c60": gen}, diagnostics_seed=DIAGNOSTICS_SEED,
                            kinds=("fingerprints", "iv", "multistep", "curvature"), rules=load_cv_rules(RULES))


def _record_diagnostics(do_diagnostics):
    try:
        return {"status": "computed", **do_diagnostics()}
    except ValueError as exc:
        if not str(exc).startswith("U27.1 requires 40 eligible truth frames, found "):
            raise
        return {"status": "not_estimable", "reason": str(exc)}


def _row_key(row):
    return int(row["fold_id"]), int(row["seed_block"]), str(row["embryo"])


def _check_row_keys(rows, units):
    expected = {(u["fold_id"], b, e) for u in units for b in BLOCKS for e in u["eval_embryos"]}
    actual = {name: {} for name in GENERATORS}
    for row in rows:
        name, key = row["generator"], _row_key(row)
        if name not in actual or key in actual[name]:
            raise ValueError(f"gate row keys: unexpected generator or duplicate key {name}, {key}")
        actual[name][key] = row
    for name, indexed in actual.items():
        if indexed.keys() != expected:
            raise ValueError(f"gate row keys for {name}: missing={sorted(expected - indexed.keys())}, "
                             f"extra={sorted(indexed.keys() - expected)}")
    return actual


def _paired_differences(rows, units):
    indexed = _check_row_keys(rows, units)
    return _average_paired_blocks(indexed["c60"], indexed["L0"])


def _average_paired_blocks(c60, l0):
    pairs = []
    for k, e in sorted({(k, e) for k, _, e in c60}):
        values = [float(c60[k, b, e]["p3_local_macro"]) - float(l0[k, b, e]["p3_local_macro"]) for b in BLOCKS]
        pairs.append({"fold_id": k, "embryo": e, "blocks": values, "difference": float(np.mean(values))})
    return pairs


def _mean(rows, field):
    return float(np.mean([float(r[field]) if r[field] is not None else np.nan for r in rows]))


def _fold_selection(rows, threshold):
    # Weight the two seed blocks equally for each embryo before taking the fold mean.
    groups = {e: [r for r in rows if r["embryo"] == e] for e in sorted({r["embryo"] for r in rows})}
    values = {field: float(np.mean([_mean(group, field) for group in groups.values()])) for field in REPORT_FIELDS}
    required = ("p1_delta_vs_R_macro", "p3_local_macro", "p3_full_macro", "coverage_90_macro")
    if not all(np.isfinite(values[f]) for f in required):
        return {"status": "all_failed", "reasons": [], "values": values}
    reasons = []
    if values["p1_delta_vs_R_macro"] > 0.25:
        reasons.append("p1_gate")
    if values["coverage_90_macro"] < threshold:
        reasons.append("coverage90_gate")
    return {"status": "failed_gate" if reasons else "ok", "reasons": reasons, "values": values}


def _gate_metrics(rows, threshold):
    rows = sorted(rows, key=lambda row: (row["generator"], *_row_key(row)))
    c60 = dev_gate_preview(rows, ["c60"], "L0", threshold["g2_thr"], threshold["thr_cov90"])["generators"]["c60"]
    limits = {"G1": 0.25, "G3": c60["G3_L0"]["mean"], "coverage": threshold["thr_cov90"],
              **{k: threshold["g2_thr"][GATE_FIELDS[k]] for k in ("G2_oob", "G2_overlap")}}
    result = {}
    for name, limit in limits.items():
        mean = c60[name]["mean"]
        finite = isinstance(mean, (int, float)) and isinstance(limit, (int, float)) and np.isfinite([mean, limit]).all()
        result[name] = {"mean": mean, "threshold": limit,
                        "passed": bool(finite and (mean >= limit if name == "coverage" else mean <= limit)),
                        "finite": bool(finite)}
    return result


def _check_reference_consistency(rows, threshold, *, complete=True):
    def assert_close(actual, expected, message):
        if not np.isclose(actual, expected, atol=1e-12, rtol=0.0):
            raise ValueError(f"{message}: {actual!r} != {expected!r}")

    references = {name: {} for name in ("R", "L0")}
    for row in rows:
        if row["generator"] in references:
            k, b, e = _row_key(row)
            references[row["generator"]].setdefault((k, e), {})[b] = row
    ref_fields = (GATE_FIELDS["G2_oob"], GATE_FIELDS["G2_overlap"], GATE_FIELDS["coverage"])
    registered = {field: {} for field in ref_fields}
    for field, table in zip(ref_fields, ("g2_values", "g2_values", "values"), strict=True):
        registered[field] = {(int(r["fold_id"]), r["embryo"]): r[field] for r in threshold[table]}
    for name, values in references.items():
        for key, blocks in values.items():
            without_block = [{k: v for k, v in row.items() if k != "seed_block"} for row in blocks.values()]
            if len(without_block) == 2 and cv._canonical(without_block[0]) != cv._canonical(without_block[1]):
                raise ValueError(f"reference blocks differ for {name} {key}")
            if name == "R":
                for field in ref_fields:
                    assert_close(_mean(list(blocks.values()), field), registered[field][key],
                                 f"R reference value for {field} {key}")
    if complete:
        for field, expected in registered.items():
            actual = references["R"]
            if actual.keys() != expected.keys() or any(blocks.keys() != BLOCKS.keys() for blocks in actual.values()):
                raise ValueError(f"missing R reference values for {field}")
            distribution = [_mean(list(actual[key].values()), field) for key in sorted(actual)]
            if field == ref_fields[2]:
                raw = float(np.percentile(distribution, 5, method="linear"))
                assert_close(raw, threshold["raw"], "recomputed raw coverage threshold")
                assert_close(raw + 0.054, threshold["thr_cov90"], "recomputed thr_cov90")
            else:
                assert_close(float(np.percentile(distribution, 95, method="linear")), threshold["g2_thr"][field],
                             f"recomputed G2 threshold for {field}")


def _cluster_mean(totals, counts, draws):
    return totals[draws].sum(axis=-1) / counts[draws].sum(axis=-1)


def _cluster_interval(pairs):
    clusters = {}
    for row in sorted(pairs, key=lambda r: (r["embryo"], r.get("fold_id", 0), r["difference"])):
        clusters.setdefault(row["embryo"], []).append(row["difference"])
    totals = np.array([sum(values) for values in clusters.values()])
    counts = np.array([len(values) for values in clusters.values()])
    draws = np.random.default_rng(BOOTSTRAP_SEED).integers(0, len(clusters), size=(10000, len(clusters)))
    return np.percentile(_cluster_mean(totals, counts, draws), [2.5, 97.5], method="linear")


def _summarize(folds, threshold):
    units = [fold["unit"] for fold in folds]
    rows = [row for fold in folds for row in fold["rows"]]
    selections = {}
    for fold in folds:
        k = fold["unit"]["fold_id"]
        if fold["status"] == "science_stop":
            selections[k] = {"status": "science_stop", "reasons": [fold.get("science_stop")]}
        else:
            selections[k] = _fold_selection([r for r in fold["rows"] if r["generator"] == "c60"],
                                           threshold["thr_cov90"])
    failed = [k for k, s in selections.items() if s["status"] in {"all_failed", "science_stop"}]
    if failed:
        return {"status": "not_computable", "reason": f"折 {failed} 存在 all_failed 或 science_stop",
                "selection_by_fold": selections}
    indexed = _check_row_keys(rows, units)
    gates = _gate_metrics(rows, threshold)
    if not all(g["finite"] for g in gates.values()):
        return {"status": "not_computable", "reason": "闸门分数非有限", "selection_by_fold": selections,
                "gates": gates}
    pairs = _paired_differences(rows, units)
    delta = float(np.mean([p["difference"] for p in pairs]))
    expected_delta = gates["G3"]["mean"] - gates["G3"]["threshold"]
    if not np.isclose(delta, expected_delta, rtol=0, atol=1e-12):
        raise ValueError(f"paired G3 mean differs from dev_gate_preview: {delta!r} != {expected_delta!r}")
    by_block = {b: float(np.mean([p["blocks"][b - 1] for p in pairs])) for b in BLOCKS}
    by_fold = {}
    for fold in folds:
        k = fold["unit"]["fold_id"]
        by_fold[k] = {"unit": fold["unit"], "selection": selections[k],
                      "weak_windows": fold.get("weak_windows"), "diagnostics": fold.get("diagnostics"),
                      "scores": {g: {f: _mean([r for r in fold["rows"] if r["generator"] == g], f)
                                     for f in REPORT_FIELDS} for g in GENERATORS}}
    by_embryo = {}
    for e in sorted({p["embryo"] for p in pairs}):
        matching = [p for p in pairs if p["embryo"] == e]
        by_embryo[e] = {
            "count": len(matching), "difference": float(np.mean([p["difference"] for p in matching])),
            "failed_gate": sum(selections[p["fold_id"]]["status"] == "failed_gate" for p in matching),
        }
    noise = {}
    for field in GATE_FIELDS.values():
        changes = [float(indexed["c60"][p["fold_id"], 1, p["embryo"]][field])
                   - float(indexed["c60"][p["fold_id"], 2, p["embryo"]][field]) for p in pairs]
        sigma = float(np.sqrt(np.mean(np.square(changes)) / 2))
        noise[field] = {"block_sigma": sigma, "pooled_sigma": sigma / np.sqrt(2 * len(pairs))}
    i0 = set(units[0].get("train_embryos", []))
    sensitivity = {}
    for name, subset in (
        ("without_fold0", [r for r in rows if r["fold_id"] != 0]),
        ("outside_i0", [r for r in rows if r["embryo"] not in i0]),
        ("outside_i0_without_fold0", [r for r in rows if r["fold_id"] != 0 and r["embryo"] not in i0]),
    ):
        if subset:
            scores = _gate_metrics(subset, threshold)
            sensitivity[name] = {"count": len(subset) // (len(GENERATORS) * len(BLOCKS)), "gates": scores,
                                 "g3_difference": scores["G3"]["mean"] - scores["G3"]["threshold"]}
    return {
        "status": "completed", "passed": all(g["passed"] for g in gates.values()), "gates": gates,
        "selection_by_fold": selections, "by_fold": by_fold, "by_embryo": by_embryo,
        "paired_differences": pairs, "g3_difference": delta, "g3_block_differences": by_block,
        "bootstrap_interval": _cluster_interval(pairs), "noise": noise, "sensitivity": sensitivity,
    }


def _summary_markdown(summary):
    if summary["status"] != "completed":
        return f"不可计算。{summary['reason']}。\n"
    gates = summary["gates"]
    g1, oob, overlap, g3, coverage = (gates[name] for name in GATE_FIELDS)
    def formatted(g, symbol):
        suffix = "" if g["passed"] else "，越过门槛"
        return f"{g['mean']:.8g}（{symbol} {g['threshold']:.8g}{suffix}）"

    noise = summary["noise"]["p3_local_macro"]["pooled_sigma"]
    delta = summary["g3_difference"]
    block1, block2 = summary["g3_block_differences"].values()
    lines = [
        f"C2 {'满足' if summary['passed'] else '不满足'} T7 的 G1–G3。",
        f"- G1 = {formatted(g1, '≤')}。G2 越界 = {formatted(oob, '≤')}、重叠 = {formatted(overlap, '≤')}。"
        f"G3 为 c60 {g3['mean']:.8g} 对 L0 {g3['threshold']:.8g}，差 {delta:.8g}，"
        f"两块各自的差为 {block1:.8g}、{block2:.8g}，本次估的块采样噪声约 ±{noise:.8g}。"
        + ("" if g3["passed"] else "G3 越过同批 L0 门槛。"),
    ]
    if abs(delta) <= 2 * noise:
        lines.append("  G3 的余量在采样噪声以内，应读作与 L0 打平。只是说明，不改判定。")
    selections = summary["selection_by_fold"]
    failures = [s["reasons"] for s in selections.values() if s["status"] == "failed_gate"]
    if failures:
        p1 = sum("p1_gate" in reasons for reasons in failures)
        cov = sum("coverage90_gate" in reasons for reasons in failures)
        both = sum(len(reasons) == 2 for reasons in failures)
        lines.append(f"- {len(selections)} 折中有 {len(failures)} 折选择失败，逐折不算通过（v1.0.2 R3.3）。"
                     f"P1 超限 {p1} 折、覆盖率不足 {cov} 折、两者重叠 {both} 折。"
                     "折号、该折的值和门槛见逐折表，按胚胎计的失败次数见逐胚胎表。这些有限值都已计入 51 项。")
    else:
        lines.append(f"- {len(selections)} 折都通过逐折选择检查。")
    lo, hi = summary["bootstrap_interval"]
    outside = summary["sensitivity"].get("outside_i0", {})
    lines += [
        f"- 整体覆盖率 {formatted(coverage, '≥')}。",
        f"- c60 − L0 的 P3 按胚胎聚类的 95% 区间 [{lo:.8g}, {hi:.8g}]。"
        f"只看未参与挑选的 {outside.get('count', 0)} 次评测，G3 差 {outside.get('g3_difference', float('nan')):.8g}。",
        "- C1 尚待验证，M2 进 M3 由作者决定。",
        "",
        "块采样噪声仅包含 c60 的贡献，是总噪声的下限。聚类区间基于固定拟合结果，"
        "没有计入重训及折间训练集重叠，区间偏窄。",
        "",
        "## 逐折表",
        "",
        "| 折 | 生成器 | P1 Δ_R | 越界 | 重叠 | P3 局部 | 覆盖率 | P3 全向量 | 平均宽度 μm | 选择 | κ 弱窗 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for k, fold in summary["by_fold"].items():
        status = fold["selection"]["status"]
        reasons = ", ".join(fold["selection"]["reasons"])
        for name, scores in fold["scores"].items():
            values = " | ".join(f"{scores[field]:.8g}" for field in REPORT_FIELDS)
            tail = f"{status} {reasons} | {fold['weak_windows']}" if name == "c60" else " | "
            lines.append(f"| {k} | {name} | {values} | {tail} |")
    lines += ["", "## 逐胚胎表", "", "| 胚胎 | 评测次数 | P3 配对均差 | 逐折选择失败次数 |",
              "| --- | --- | --- | --- |"]
    for embryo, values in summary["by_embryo"].items():
        lines.append(f"| {embryo} | {values['count']} | {values['difference']:.8g} | {values['failed_gate']} |")
    return "\n".join(lines) + "\n"


def _frozen_inputs(cv_dir, expected_sha, *, threshold_path=THRESHOLD, rules_path=RULES, root=ROOT):
    git = get_git_info(root)
    if git["dirty"]:
        raise ValueError("gate requires a clean working tree")
    path = cv_dir / "cv_decisions.json"
    actual = sha256_file(path)
    if actual != expected_sha:
        raise ValueError("frozen CV decisions SHA-256 mismatch")
    manifest = cv._read(cv_dir / "manifest.json")
    payload = cv._read(path)
    rules_sha = sha256_file(rules_path)
    if rules_sha != manifest["rules"]["sha256"] or rules_sha != payload["rules_sha256"]:
        raise ValueError("frozen CV rules SHA-256 mismatch")
    threshold = cv._preview_threshold(threshold_path)
    chain = cv._preview_chain(payload)
    recipe = next((node["recipe"] for node in chain if node["configuration"] == "c60"), None)
    if recipe is None:
        raise ValueError("frozen CV chain has no c60")
    if recipe != RECIPE:
        raise ValueError(RECIPE_ERROR)
    inputs = [path, cv_dir / "manifest.json", rules_path, threshold_path, cv.DIVISION_REFERENCE]
    return recipe, threshold, {str(file): sha256_file(file) for file in inputs}


def _reserve_gate(output_dir, marker, *, gate_root=GATE_ROOT, resume=False):
    output_dir = output_dir.resolve()
    gate_root = gate_root.resolve()
    if not output_dir.is_relative_to(gate_root) or output_dir == gate_root:
        raise ValueError("gate output must be a subdirectory of runs/run_m2_gate")
    with cv._cache_lock(gate_root, "start", {}):
        target = output_dir / "gate_started.json"
        starts = set(gate_root.rglob("gate_started.json"))
        if starts - {target}:
            raise ValueError("a gate has already started elsewhere")
        if resume:
            if cv._read(target) != marker:
                raise ValueError("gate start inputs changed since the original run")
            return target
        output_dir.mkdir(parents=True, exist_ok=True)
        with target.open("x", encoding="utf-8") as stream:
            json.dump(marker, stream, indent=2, sort_keys=True)
    return target


def _train_job(config, k, output_dir, weights_dir, commit, recipe, cancel_file):
    start = time.perf_counter()
    _check_cancellation(cancel_file)
    data = _gate_data(config)
    record = {"unit": _gate_unit(data.embryos, k), "rows": [], "status": "trained"}
    try:
        fold = _gate_prepare_fold(data, k, output_dir, weights_dir, commit, recipe, config=config)
        weights = {kind: _gate_fit_component(fold, kind, recipe, cancel_file, data=data) for kind in ("mig", "div")}
        record.update(
            weights=weights, repulsion=fold.repulsion, boot_seconds=fold.boot_seconds,
            repulsion_seconds=fold.repulsion_seconds,
            seeds={"migration_train": _gate_weight_request(fold, "mig", recipe)["seed"],
                   "division_train": _gate_weight_request(fold, "div", recipe)["seed"],
                   "bootstrap": ALPHA_BOOT_SEED},
        )
    except Exception as exc:
        if not _is_science_stop(exc, "c60"):
            raise
        record.update(status="science_stop", science_stop=str(exc), traceback=traceback.format_exc())
        fold = None
    record.update(training_seconds=time.perf_counter() - start, training_rss_mib=cv._maxrss(resource.RUSAGE_SELF))
    cv._write(output_dir / f"fold_{k}.json", record)
    return fold, record


def _score_job(fold, record, recipe, cancel_file):
    if fold is None:
        return record
    start = time.perf_counter()
    k = fold.unit["fold_id"]
    data = _gate_data(fold.config)
    weights = record["weights"]
    cv._write(fold.output_dir / f"progress_f{k}.json", {"stage": "scoring", "last_epoch": None})
    rows, blocks, stop = _gate_score_fold(data, fold, recipe, weights, cancel_file=cancel_file)
    scoring_seconds = time.perf_counter() - start
    record.update(rows=rows, blocks=blocks, status="completed", scoring_seconds=scoring_seconds)
    record["seeds"]["sampling"] = {
        b: list(map(int, make_sample_seeds(data.seeds["sampling_base"], k, seed, 32)))
        for b, seed in BLOCKS.items()
    }
    if stop is not None:
        record.update(status="science_stop", science_stop=stop)
    else:
        _check_cancellation(cancel_file)
        cv._write(fold.output_dir / f"progress_f{k}.json", {"stage": "diagnostics", "last_epoch": None})
        start = time.perf_counter()
        record["diagnostics"] = _record_diagnostics(lambda: _gate_diagnostics(data, fold, recipe, weights))
        record["diagnostics_seconds"] = time.perf_counter() - start
        record["seeds"]["diagnostics"] = DIAGNOSTICS_SEED
        record["diagnostic_frames"] = record["diagnostics"].get("audit", {}).get("fingerprint_frames", [])
    record["weak_windows"] = weights["mig"]["kappa"]["weak_windows"]
    record["scoring_rss_mib"] = cv._maxrss(resource.RUSAGE_SELF)
    cv._write(fold.output_dir / f"fold_{k}.json", record)
    return record


class WindowExpired(RuntimeError):
    pass


def _advance(pool, job, items, workers, cancel_file, *, deadline=None):
    waiting = iter(enumerate(items))
    active = {}
    results = {}
    for index, args in zip(range(workers), waiting):
        item_idx, item = args
        active[pool.submit(job, *item)] = item_idx
    try:
        while active:
            remaining = None if deadline is None else max(0, (deadline - datetime.now(timezone.utc)).total_seconds())
            done, _ = wait(active, timeout=remaining, return_when=FIRST_COMPLETED)
            if not done:
                raise WindowExpired("the authorized window expired")
            for future in done:
                results[active.pop(future)] = future.result()
            for _ in done:
                item = next(waiting, None)
                if item is not None:
                    index, args = item
                    active[pool.submit(job, *args)] = index
    except BaseException:
        cancel_file.touch()
        for future in active:
            future.cancel()
        raise
    return [results[index] for index in sorted(results)]


def _system_memory_bytes():
    if sys.platform == "darwin":
        lines = subprocess.check_output(["vm_stat"], text=True).splitlines()
        page_size = int(lines[0].split("page size of ")[1].split()[0])
        counts = {name: int(value.strip(" .")) for name, value in (line.split(":", 1) for line in lines[1:])
                  if name in ("Anonymous pages", "Pages wired down", "Pages occupied by compressor")}
        return page_size * sum(counts[name] for name in ("Anonymous pages", "Pages wired down",
                                                         "Pages occupied by compressor"))
    content = Path("/proc/meminfo").read_text(encoding="utf-8")
    counts = {key: int(value.split()[0]) for key, value in
              (line.split(":", 1) for line in content.splitlines())}
    return 1024 * (counts["MemTotal"] - counts["MemAvailable"])


class _MemorySampler:
    def __init__(self):
        self.stopped = threading.Event()
        self.thread = threading.Thread(target=self._sample, daemon=True)
        self.peaks = {}
        self.phase = "idle"
        self.error = None

    def _sample(self):
        while not self.stopped.is_set():
            try:
                phase = self.phase
                self.peaks[phase] = max(self.peaks.get(phase, 0), _system_memory_bytes())
            except Exception as exc:
                self.error = str(exc)
                return
            self.stopped.wait(1.0)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_exc):
        self.stopped.set()
        self.thread.join()


def _compare_preview_rows(rows, preview_rows, unit):
    preview_rows = [row for row in preview_rows if row["generator"] in GENERATORS]
    actual = _check_row_keys(rows, [unit])
    expected = _check_row_keys(preview_rows, [unit])
    differences = []
    for name, keyed in actual.items():
        for key in sorted(keyed):
            row, reference = cv._jsonable(keyed[key]), cv._jsonable(expected[name][key])
            if cv._canonical(row) != cv._canonical(reference):
                differences.append({"generator": name, "key": key,
                                    "difference": _first_difference(reference, row)})
    return {"matched": len(rows) - len(differences), "total": len(rows), "differences": differences}


def _first_difference(expected, actual, path=()):
    if isinstance(expected, dict) and isinstance(actual, dict) and expected.keys() == actual.keys():
        for key in expected:
            difference = _first_difference(expected[key], actual[key], (*path, key))
            if difference is not None:
                return difference
        return None
    if isinstance(expected, list) and isinstance(actual, list) and len(expected) == len(actual):
        for index, (left, right) in enumerate(zip(expected, actual, strict=True)):
            difference = _first_difference(left, right, (*path, index))
            if difference is not None:
                return difference
        return None
    if cv._canonical(expected) != cv._canonical(actual):
        return {"path": path, "expected": expected, "actual": actual}
    return None


def _compare_tensors(reference, actual):
    expected = torch.load(reference, map_location="cpu", weights_only=True)
    trained = torch.load(actual, map_location="cpu", weights_only=True)
    result = {"equal": expected.keys() == trained.keys(), "first_different": None, "max_absolute_difference": 0.0}
    if not result["equal"]:
        result["key_mismatch"] = {"missing": sorted(expected.keys() - trained.keys()),
                                  "extra": sorted(trained.keys() - expected.keys())}
    for key, left in expected.items():
        right = trained.get(key)
        compatible = right is not None and left.shape == right.shape and left.dtype == right.dtype
        if compatible and torch.equal(left, right):
            continue
        result["equal"] = False
        if result["first_different"] is None:
            result["first_different"] = key
        if compatible and left.numel():
            delta = (left.to(torch.float64) - right.to(torch.float64)).abs().max().item()
            result["max_absolute_difference"] = max(result["max_absolute_difference"], delta)
    return result


def _historical_training(config, output_dir, *, retrain=False):
    # Execute the single historical path in its archived import tree. The summary
    # function is shared verbatim to keep the per-array serialization identical.
    cfg = load_config(config)
    path = output_dir / ("historical_division_train.json" if retrain else "historical_division_inputs.json")
    program = '''
import hashlib
import json
import sys
from dataclasses import fields, is_dataclass
from pathlib import Path
import numpy as np
import pandas as pd
import torch

from embryo4d.eval.harness_m2 import DEFAULT_SEEDS, build_inner_split, build_unit_train_tables
from embryo4d.models.features import GROUPS, build_training_set
'''
    program += "\n" + inspect.getsource(_training_summary) + "\n"
    program += '''
torch.set_num_threads(1)
derived, output = map(Path, sys.argv[1:3])
embryos = json.loads(sys.argv[3])
_, i0, _ = build_inner_split(0, embryos)
tables = []
for name in ("trajectories", "cells", "events"):
    table = pd.read_csv(derived / f"{name}.csv")
    tables.append(table.loc[table["embryo"].isin(i0)])
b2, _ = build_unit_train_tables(*tables, i0, 0, "centered", DEFAULT_SEEDS["b1_anonymization_base"])
envelopes = {e: json.loads((derived / "m1" / "embryo_envelope" / f"{e}.json").read_text()) for e in i0}
training = build_training_set(b2, envelopes)
payload = {"summary": _training_summary(b2, training)}
if sys.argv[4] == "train":
    from embryo4d.models.division import DivisionOperator
    group = "C2"
    div = DivisionOperator(group, hidden=128)
    div_seed = 20261130 + 10000 * int(GROUPS[group].generator_idx) + 50
    payload["loss_curve"] = div.fit(training, 0.5, 60, seed=div_seed)
    torch.save(div.net.state_dict(), output.with_suffix(".pt"))
output.write_text(json.dumps(payload, indent=2, allow_nan=False))
'''
    with tempfile.TemporaryDirectory(prefix="m2-c50-f0f848b-") as temporary:
        archive = Path(temporary)
        tar = archive / "source.tar"
        subprocess.run(["git", "archive", "--output", str(tar), "f0f848b"], cwd=ROOT, check=True)
        with tarfile.open(tar) as stream:
            stream.extractall(archive, filter="data")
        env = os.environ | {"PYTHONPATH": str(archive / "src")}
        subprocess.run([sys.executable, "-c", program, str(cfg.derived_dir), str(path.resolve()),
                        json.dumps(cfg.embryos), "train" if retrain else "summary"],
                       cwd=archive, env=env, check=True)
    return path


def _check_fold0(args, journal, recipe):
    data = _gate_data(args.config)
    journal.record["inputs"].update({str(p): sha256_file(p) for p in data.input_paths})
    manifest_path = args.preview_dir / "manifest.json"
    preview_path = args.preview_dir / "preview_summary.json"
    weights = cv._read(manifest_path)["phases"]["preview_training"]["weights"]["c60"]
    output = args.output_dir
    commit = journal.record["head"]
    reference_repulsion = args.preview_dir / "repulsion_fit_s0.json"
    reference_kappa = args.preview_dir / "kappa_s0.json"
    files = [manifest_path, preview_path, reference_repulsion, reference_kappa]
    for weight in weights.values():
        path = Path(weight["path"])
        if sha256_file(path) != weight["sha256"]:
            raise ValueError(f"preview weight SHA-256 mismatch: {path}")
        files.append(path)
    journal.record["inputs"].update({str(p): sha256_file(p) for p in files})
    with journal.phase("A2a") as phase:
        fold = _gate_prepare_fold(data, 0, output / "scoring", output / "weights", commit, recipe,
                                  config=args.config, reference_repulsion=reference_repulsion)
        if fold.unit["eval_embryos"] != ["Sample08", "Sample18", "Sample20"]:
            raise ValueError("fold 0 does not match the registered preview embryos")
        started = time.perf_counter()
        rows, blocks, stop = _gate_score_fold(data, fold, recipe, weights)
        phase["score_seconds"] = time.perf_counter() - started
        if stop:
            raise cv.CVStop("stage_a_stop", f"A2a scoring science stop: {stop}")
        comparison = _compare_preview_rows(rows, cv._read(preview_path)["rows"], fold.unit)
        journal.output("preview_comparison.json", comparison)
        journal.output("preview_rows.json", {"rows": rows, "blocks": blocks})
        if comparison["differences"]:
            raise cv.CVStop("stage_a_stop", f"A2a differs in {len(comparison['differences'])} of 18 rows")
    with journal.phase("A2b") as phase:
        history = _historical_training(args.config, output)
        training_start = time.perf_counter()
        if (output / "weights").exists():
            raise ValueError("A2b requires an empty weight cache")
        fold = _gate_prepare_fold(data, 0, output, output / "weights", commit, recipe, config=args.config)
        actual = {kind: _gate_fit_component(fold, kind, recipe, data=data, audit_training=True)
                  for kind in ("mig", "div")}
        phase["training_seconds"] = time.perf_counter() - training_start
        phase["weights"] = actual
        baseline_div = cv._read(cv.DIVISION_REFERENCE)
        fields = ("group", "epochs", "hidden", "seed", "sigma_aug_um", "train_embryos")
        repulsion = cv._read(Path(fold.repulsion["path"]))
        ref_repulsion = cv._read(reference_repulsion)
        old_input = cv._read(history)["summary"]
        checks = {
            "migration": _compare_tensors(weights["mig"]["path"], actual["mig"]["path"]),
            "division": _compare_tensors(weights["div"]["path"], actual["div"]["path"]),
            "sigma_z": actual["mig"]["metadata"]["sigma_z"] == weights["mig"]["metadata"]["sigma_z"],
            "u14": {k: v for k, v in repulsion.items() if k != "boot_seconds"}
            == {k: v for k, v in ref_repulsion.items() if k != "boot_seconds"},
            "kappa": cv._canonical(actual["mig"]["kappa"]["kappa_table"])
            == cv._canonical(cv._read(reference_kappa)["kappa_table"]),
            "division_settings": all(actual["div"]["metadata"][k] == baseline_div[k] for k in fields),
            "division_input_first_difference": _first_difference(old_input, actual["div"]["training"]),
            "division_loss_first_difference": _first_difference(baseline_div["loss_curve"], actual["div"]["loss_curve"]),
            "u14_input_sha256": fold.repulsion["input_sha256"],
        }
        journal.output("retraining_comparison.json", checks)
        if not all(checks[k] for k in ("sigma_z", "u14", "kappa", "division_settings")) or not checks["migration"]["equal"]:
            raise cv.CVStop("stage_a_stop", "A2b changed migration, sigma_z, U14, kappa or division settings")
        if not checks["division"]["equal"]:
            historical = _historical_training(args.config, output, retrain=True)
            comparison = _compare_tensors(weights["div"]["path"], historical.with_suffix(".pt"))
            journal.output("division_attribution.json", comparison)
            if comparison["equal"]:
                raise cv.CVStop("attribution_required", "historical division code reproduces the frozen head")


def _timed_folds(args, journal, recipe, *, previous=None):
    cancel = args.output_dir / "cancel_gate"
    completed = {} if previous is None else {r["unit"]["fold_id"]: r for r in previous
                                             if r["status"] in {"completed", "science_stop"}}
    ids = [k for k in args.folds if k not in completed]
    items = [(args.config, k, args.output_dir, args.weights_dir, journal.record["head"], recipe, cancel)
             for k in ids]
    deadline = _deadline(args)
    with _MemorySampler() as memory, ProcessPoolExecutor(
        max_workers=args.workers, mp_context=multiprocessing.get_context("spawn"), initializer=cv._init_worker
    ) as pool:
        try:
            memory.phase = "training"
            with journal.phase("training") as phase:
                trained = _advance(pool, _train_job, items, args.workers, cancel, deadline=deadline)
                phase["folds"] = [record["unit"]["fold_id"] for _, record in trained]
            memory.phase = "scoring"
            with journal.phase("scoring") as phase:
                score_items = [(fold, record, recipe, cancel) for fold, record in trained]
                outputs = _advance(pool, _score_job, score_items, args.workers, cancel, deadline=deadline)
                completed.update({r["unit"]["fold_id"]: r for r in outputs})
                phase["folds"] = [r["unit"]["fold_id"] for r in outputs]
        finally:
            journal.record["whole_system_peak_bytes"] = dict(memory.peaks)
            journal.record["memory_sampling_error"] = memory.error
    if memory.error is not None:
        raise OSError(f"unable to measure whole-system memory: {memory.error}")
    return [completed[k] for k in args.folds]


def _resume_records(args, journal):
    saved = cv._read(args.resume / "manifest.json")
    if (saved["head"] != journal.record["head"] or saved["inputs"] != journal.record["inputs"]
            or saved["status"] not in {"infrastructure_error", "window_expired"}):
        raise ValueError("resume requires a matching interrupted gate manifest")
    for name, sha in saved["outputs"].items():
        if sha256_file(Path(name)) != sha:
            raise ValueError(f"resume output SHA-256 mismatch: {name}")
    records = []
    for k in args.folds:
        path = (args.resume / f"fold_{k}.json").resolve()
        if path.is_file() and str(path) not in saved["outputs"]:
            raise ValueError(f"resume has an unverified fold file: {path}")
        if path.is_file():
            record = cv._read(path)
            if record["status"] not in {"completed", "trained", "science_stop"} or record["unit"]["fold_id"] != k:
                raise ValueError(f"invalid resume state for fold {k}")
            records.append(record)
    (args.resume / "cancel_gate").unlink(missing_ok=True)
    return records


def _run_gate(args, journal, recipe, threshold):
    data = _gate_data(args.config)
    journal.record["inputs"].update({str(p): sha256_file(p) for p in data.input_paths})
    journal.record["inputs"][str(args.a2a_rows)] = sha256_file(args.a2a_rows)
    marker = {"head": journal.record["head"], "inputs": journal.record["inputs"]}
    if args.resume is not None and args.resume.resolve() != args.output_dir.resolve():
        raise ValueError("resume must point to the original output directory")
    previous = _resume_records(args, journal) if args.resume is not None else None
    journal.output_files.add(_reserve_gate(args.output_dir, marker, resume=previous is not None))
    args.folds = list(range(17))
    folds = _timed_folds(args, journal, recipe, previous=previous)
    rows = [row for fold in folds for row in fold["rows"]]
    stops = any(fold["status"] == "science_stop" for fold in folds)
    if not stops:
        _check_row_keys(rows, [fold["unit"] for fold in folds])
    _check_reference_consistency(rows, threshold, complete=not stops)
    summary = _summarize(folds, threshold)
    summary["consistency"] = {"reference_rows": "checked", "complete": not stops}
    if summary["status"] == "completed":
        old = [r for r in cv._read(args.a2a_rows)["rows"] if r["generator"] == "c60"]
        new = [r for r in folds[0]["rows"] if r["generator"] == "c60"]
        values = {field: {"old": _mean(old, field), "new": _mean(new, field)} for field in GATE_FIELDS.values()}
        field = GATE_FIELDS["G3"]
        delta = values[field]["new"] - values[field]["old"]
        reported_difference = summary["g3_difference"]
        summary["fold0_division_comparison"] = {
            "scores": values, "g3_contribution": delta / 17,
            "changes_g3_pass": (reported_difference <= 0) != (reported_difference - delta / 17 <= 0),
            "per_embryo_g3": {e: _mean([r for r in new if r["embryo"] == e], field)
                             - _mean([r for r in old if r["embryo"] == e], field)
                             for e in folds[0]["unit"]["eval_embryos"]},
        }
    journal.output("gate_summary.json", summary)
    path = args.output_dir / "gate_summary.md"
    cv._atomic(path, lambda stream: stream.write(_summary_markdown(summary)))
    journal.output_files.add(path)
    journal.record["status"] = summary["status"]


def _parse_deadline(value):
    stamp = datetime.fromisoformat(value)
    if stamp.tzinfo is None:
        raise argparse.ArgumentTypeError("use an ISO timestamp with timezone offset")
    return stamp.isoformat()


def _deadline(args):
    window_end = getattr(args, "window_end", None)
    return None if window_end is None else datetime.fromisoformat(window_end)


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--output-dir", type=Path, required=True)
    common.add_argument("--config")
    common.add_argument("--cv-dir", type=Path, default=CV_DIR)
    common.add_argument("--expect-decisions-sha", default=DECISIONS_SHA)
    fold0 = subcommands.add_parser("check-fold0", parents=[common])
    fold0.add_argument("--preview-dir", type=Path, default=PREVIEW)
    timing = subcommands.add_parser("timing", parents=[common])
    timing.add_argument("--folds", type=int, nargs=4, default=[1, 2, 3, 4])
    run = subcommands.add_parser("run", parents=[common])
    run.add_argument("--resume", type=Path)
    run.add_argument("--window-end", type=_parse_deadline, required=True)
    run.add_argument("--a2a-rows", type=Path, required=True)
    for command in (timing, run):
        command.add_argument("--weights-dir", type=Path, default=GATE_ROOT / "weights")
        command.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    return parser


def main(argv=None):
    args = _parser().parse_args(argv)
    if args.command == "timing" and (args.folds != [1, 2, 3, 4] or args.workers != 4):
        raise ValueError("phase A timing requires folds 1 through 4 and four workers")
    if args.command != "run" and (args.output_dir / "manifest.json").exists():
        raise ValueError("choose a fresh phase A output directory")
    recipe, threshold, inputs = _frozen_inputs(args.cv_dir, args.expect_decisions_sha)
    torch.set_num_threads(1)
    journal = cv._Journal(args)
    journal.record.update(script="run_m2_gate", inputs=inputs, status="completed")
    try:
        if args.command == "check-fold0":
            _check_fold0(args, journal, recipe)
        elif args.command == "timing":
            data = _gate_data(args.config)
            journal.record["inputs"].update({str(p): sha256_file(p) for p in data.input_paths})
            data = None
            _gate_data.cache_clear()
            folds = _timed_folds(args, journal, recipe)
            journal.record["folds"] = folds
            journal.record["seeds"] = {r["unit"]["fold_id"]: r.get("seeds") for r in folds}
            journal.output("timing.json", {"folds": folds, "phases": journal.record["phases"],
                                           "whole_system_peak_bytes": journal.record["whole_system_peak_bytes"]})
            if journal.record["whole_system_peak_bytes"].get("scoring", 0) > 12_000_000_000:
                raise cv.CVStop("stage_a_stop", "A3 whole-system peak exceeded 12 GB")
        else:
            args.folds = list(range(17))
            _run_gate(args, journal, recipe, threshold)
    except Exception as exc:
        if isinstance(exc, WindowExpired):
            status = "window_expired"
        elif isinstance(exc, cv.CVStop):
            status = exc.status
        else:
            status = "infrastructure_error"
        journal.record.update(status=status, error=str(exc), traceback=traceback.format_exc())
        traceback.print_exc()
    finally:
        journal.record["end"] = cv._now()
        journal.output_files.update(path for path in args.output_dir.rglob("*") if path.is_file()
                                    and path.name != "manifest.json")
        for path in args.output_dir.glob("fold_*.json"):
            for weight in cv._read(path).get("weights", {}).values():
                journal.output_files.update((Path(weight["path"]), Path(weight["metadata_file"]["path"])))
        journal.save()
    return int(journal.record["status"] not in {"completed", "not_computable"})


if __name__ == "__main__":
    raise SystemExit(main())
