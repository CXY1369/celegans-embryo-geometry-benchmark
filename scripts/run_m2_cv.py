#!/usr/bin/env python3
"""Run the frozen M2 fold-0 internal cross-validation protocol."""

from __future__ import annotations

import os

THREAD_ENV = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
for _variable in THREAD_ENV:
    os.environ.setdefault(_variable, "1")

import argparse
import fcntl
import hashlib
import json
import math
import multiprocessing as mp
import resource
import sys
import tempfile
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass, is_dataclass, replace
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import torch

import embryo4d.eval.harness_m2 as harness
from embryo4d.baselines.base import prepare_train_tables
from embryo4d.eval.constants import make_sample_seeds
from embryo4d.eval.cv_inner import (
    CV_HOLDOUT, CV_I0, CV_RULES_PATH, CV_SEED, REQUIRED, STREAM, ArmMetrics, DivisionScreenMetrics,
    NetFingerprint, choose_network, cv_seed, cv_unit, cv_units, division_closed_loop_pass,
    division_screen_winner, entry_validation_pass, load_cv_rules, reversion_trigger, reversion_winner,
    validate_cv_report, validate_cv_units,
)
from embryo4d.eval.harness_m2 import GeneratorSpec, evaluate, load_harness_data, m1_baseline_specs
from embryo4d.manifest import get_git_info, sha256_file
from embryo4d.models.anchor import CVDataStop, loo_causal_anchors
from embryo4d.models.features import build_training_set
from embryo4d.models.generator import M2Generator
from embryo4d.models.noise_prior import NoisePriorStop
from embryo4d.models.repulsion import ALPHA_BOOT_SEED, RepulsionStop, fit_inputs, fit_repulsion
from embryo4d.models.reversion import fit_kappa

if __package__:
    from .run_m2_probe_v2 import _e_test_inputs, _registration, variant_config
else:
    from run_m2_probe_v2 import _e_test_inputs, _registration, variant_config

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs/run_m2_cv"
RULES = CV_RULES_PATH
DIVISION_REFERENCE = ROOT / "runs/run_m2_probe_v2/weights_20261127_230000/div_C2_c50.json"
MIGRATION_EPOCHS = 20
WORKER_COUNT = 4
TIME_BUDGET_SECONDS = 6 * 3600
CENTERED = "centered"
M = 16
CACHE_SCHEMA = 1

C_T0 = {k: v for k, v in variant_config("c56").items() if k not in {"c", "base_c"}} | {
    "t0_birth": "median_beff_v1"
}
PI = {"pi": "short_range_exclusion_v1"}
BOND = {"noise_prior": "bond_precision_v1"}
DYNAMIC = {"edge_geometry": "dynamic_proposal_v1"}
ARM_CHANGES = {
    "C_t0": {}, "N0": PI, "N1": BOND, "N2": DYNAMIC, "N3": BOND | DYNAMIC,
    "N1+Pi": BOND | PI, "N2+Pi": DYNAMIC | PI, "N3+Pi": BOND | DYNAMIC | PI,
    "D1": {"division_base": "anchor_midpoint_v1"},
    "D2": {"division_base": "anchor_midpoint_sep_prior_v1"},
    "T1": {"reversion": "kappa_piecewise_v1"},
    "T2": {"loss_weighting": "time_window_equal_v1"},
}
ARMS = {name: C_T0 | recipe for name, recipe in ARM_CHANGES.items()}
assert all(not {"c", "base_c"}.intersection(recipe) for recipe in ARMS.values())

INITIAL_MIGRATION = ("C_t0", "N0", "N1", "N2")
INITIAL_DIVISION = ("C_t0", "D1", "D2")
FOLD_TEST_ARMS = (*INITIAL_MIGRATION, "D1", "D2", "T1")
SCIENCE_ERRORS = (RepulsionStop, NoisePriorStop, FloatingPointError, CVDataStop)


class CVStop(RuntimeError):
    def __init__(self, status: str, message: str):
        super().__init__(status, message)
        self.status = status

    def __str__(self):
        return self.args[1]


class ArmScienceStop(RuntimeError):
    def __init__(self, arm: str, message: str):
        super().__init__(arm, message)
        self.arm, self.message = arm, message


def _scientific(exc: Exception) -> bool:
    return isinstance(exc, SCIENCE_ERRORS) or (
        isinstance(exc, np.linalg.LinAlgError) and "positive definite" in str(exc).lower()
    )


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _jsonable(value):
    if is_dataclass(value):
        return _jsonable(asdict(value))
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, np.generic):
        return _jsonable(value.item())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _canonical(value) -> bytes:
    return json.dumps(_jsonable(value), sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _hash(value) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


def _read(path: Path):
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def _atomic(path: Path, write, *, binary: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="wb" if binary else "w", encoding=None if binary else "utf-8",
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent, delete=False,
    ) as stream:
        tmp = Path(stream.name)
        try:
            write(stream)
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def _write(path: Path, value) -> None:
    _atomic(path, lambda stream: json.dump(_jsonable(value), stream, indent=2, sort_keys=True, allow_nan=False))


def _file(path) -> dict:
    path = Path(path).resolve()
    return {"path": str(path), "sha256": sha256_file(path)}


def _registered_division_epochs(path: Path = DIVISION_REFERENCE) -> int:
    reference = _read(path)
    epochs = reference.get("epochs")
    if (type(epochs) is not int or epochs < 1 or reference.get("group") != "C2"
            or reference.get("train_embryos") != list(CV_I0)):
        raise ValueError(f"invalid registered baseline division metadata: {path}")
    return epochs


def _thread_settings() -> dict:
    return {"environment": {name: os.environ[name] for name in THREAD_ENV},
            "torch_num_threads": torch.get_num_threads()}


def _maxrss(usage) -> float:
    divisor = 1024 ** 2 if sys.platform == "darwin" else 1024
    return resource.getrusage(usage).ru_maxrss / divisor


def _profile(fn, *args):
    started = time.perf_counter()
    result = fn(*args)
    return result, {"wall_seconds": time.perf_counter() - started, "threads": _thread_settings(),
                    "self_peak_rss_mib": _maxrss(resource.RUSAGE_SELF),
                    "children_peak_rss_mib": _maxrss(resource.RUSAGE_CHILDREN)}


def _cv_data(config):
    data = load_harness_data(config, allowed_embryos=CV_I0)
    validate_cv_units(cv_units(), data)
    if (data.fate_h_map or set(data.stat_by_embryo) != set(CV_I0)
            or set(data.envelopes_by_embryo) != set(CV_I0)):
        raise ValueError("restricted CV loader returned unauthorized embryo files")
    for path in data.input_paths:
        name = Path(path).name
        if name.lower().startswith("sample") and name.split("_")[0].split(".")[0] not in CV_I0:
            raise ValueError(f"restricted CV loader opened an embryo file outside I_0: {path}")
    return data


@lru_cache(maxsize=1)
def _worker_data(config, preview=False):
    return load_harness_data(config) if preview else _cv_data(config)


def _train_tables(data, unit):
    return prepare_train_tables(data.traj_df, data.cells_df, data.events_df,
                                unit["train_embryos"], frame=CENTERED, mode="B2")


@dataclass(frozen=True)
class FoldInputs:
    config: str | None
    unit: dict
    output_dir: Path
    weights_dir: Path
    commit: str
    epochs_mig: int
    epochs_div: int
    input_sha256: str
    table_hashes: dict
    repulsion: dict
    kappa: dict | None
    calibration_seconds: dict


def _training_hashes(tables, registration) -> dict:
    hashes = {}
    for name in ("trajectories", "cells", "events"):
        table = getattr(tables, name)
        payload = table.to_csv(index=False, lineterminator="\n")
        hashes[name] = hashlib.sha256(payload.encode()).hexdigest()
    hashes["registration"] = _hash(registration)
    hashes["table_attributes"] = _hash({
        "last_frames": tables.last_frames, "dt_min": tables.dt_min,
        "frame": tables.frame, "mode": tables.mode,
    })
    return hashes


def _prepare_fold(config, s, output_dir, weights_dir, commit, epochs_mig, epochs_div, *,
                  data=None, unit=None):
    data = _worker_data(config) if data is None else data
    unit = cv_unit(s) if unit is None else unit
    boot_seed = ALPHA_BOOT_SEED if s == 0 else cv_seed(s, "bootstrap")
    tables = _train_tables(data, unit)
    registration = _registration(data, unit["train_embryos"])
    hashes = _training_hashes(tables, registration)
    training = build_training_set(tables, registration["train_envelopes"])
    loo = loo_causal_anchors(tables, C_T0["t0_birth"])
    repulsion_inputs = fit_inputs(training, loo, tables.events)
    cache_dir = weights_dir / "cv" / f"s{s}"
    calibration_key = _hash({"schema": CACHE_SCHEMA, "commit": commit, "tables": hashes,
                             "repulsion_input_sha256": repulsion_inputs.input_sha256,
                             "bootstrap_seed": boot_seed})
    cache_path = cache_dir / f"calibration_{calibration_key}.json"
    start = time.perf_counter()
    previous = _read(cache_path) if cache_path.is_file() else {}
    repulsion = previous.get("repulsion")
    boot_seconds = 0.0
    if repulsion is None:
        fit = fit_repulsion(repulsion_inputs, seed=boot_seed)
        repulsion = fit.to_json()
        boot_seconds = repulsion["boot_seconds"]
        # Keep the existing file schema and record measured durations in the manifest.
        repulsion["boot_seconds"] = 0.0
    repulsion_seconds = time.perf_counter() - start
    repulsion_file = output_dir / f"repulsion_fit_s{s}.json"
    _write(repulsion_file, repulsion)
    if repulsion["stop_reasons"]:
        raise CVStop("baseline_repulsion_stop", f"fold {s}: {', '.join(repulsion['stop_reasons'])}")
    kappa_payload = previous.get("kappa")
    start = time.perf_counter()
    kappa_file = output_dir / f"kappa_s{s}.json"
    if kappa_payload is None:
        kappa_payload = fit_kappa(training, loo, reversion_rules=load_cv_rules(RULES)["reversion"])
    _write(kappa_file, kappa_payload)
    kappa_seconds = time.perf_counter() - start
    if not previous:
        _write(cache_path, {"repulsion": repulsion, "kappa": kappa_payload})
    return FoldInputs(config, unit, output_dir, weights_dir, commit, epochs_mig, epochs_div,
                      _hash(hashes), hashes, _file(repulsion_file), _file(kappa_file),
                      {"repulsion": repulsion_seconds, "bootstrap": boot_seconds, "kappa": kappa_seconds,
                       "cache_key": calibration_key, "reused": bool(previous)})


def _generator_kwargs(fold: FoldInputs, recipe: dict, weights=None) -> dict:
    s = fold.unit["cv_fold"]
    kwargs = {
        "group": "C2", "division": "m2", "migration": "m2", "fold_id": 0, "c": 57,
        "all_embryos": CV_I0, "base_c": 50, "epochs_mig": fold.epochs_mig,
        "epochs_div": fold.epochs_div,
        **({"seed_config": 57} if s == 0 else {"cv_seed_base": CV_SEED + 1000 * s}),
        "expected_train_embryos": fold.unit["train_embryos"], "repulsion_fit": fold.repulsion["path"],
        **recipe,
    }
    if weights:
        kwargs["migration_weights"] = weights["mig"]["path"]
        kwargs["division_weights"] = weights["div"]["path"]
    return kwargs


def _component_recipe(kind: str, recipe: dict) -> dict:
    if kind == "mig":
        return {key: value for key, value in recipe.items() if key != "division_base"}
    if kind == "div":
        return C_T0 | {"division_base": recipe.get("division_base", "mother_pos")}
    raise ValueError(f"unsupported weight component: {kind!r}")


def _weight_request(fold: FoldInputs, kind: str, recipe: dict) -> dict:
    s = fold.unit["cv_fold"]
    if s == 0:
        gen = M2Generator(**_generator_kwargs(fold, recipe))
        seed = gen._migration_seed(57) if kind == "mig" else gen._division_seed()
    else:
        seed = cv_seed(s, "migration_train" if kind == "mig" else "division_train")
    return {
        "schema": CACHE_SCHEMA, "operator": kind, "cv_fold": s,
        "epochs": fold.epochs_mig if kind == "mig" else fold.epochs_div,
        "train_embryos": fold.unit["train_embryos"],
        "seed": seed,
        "recipe": _component_recipe(kind, recipe),
        "input_sha256": fold.input_sha256, "commit": fold.commit,
        "repulsion_fit_sha256": fold.repulsion["sha256"],
        "kappa_sha256": fold.kappa["sha256"] if recipe.get("reversion") == "kappa_piecewise_v1"
        and kind == "mig" and fold.kappa else None,
    }


def _weight_key(request: dict, model_metadata: dict) -> str:
    return _hash({"request": request, "model_metadata": model_metadata})


def _find_weight(cache_dir: Path, kind: str, request: dict) -> dict | None:
    index = cache_dir / f".{kind}_{_hash(request)}.index.json"
    if not index.is_file():
        return None
    key = _read(index).get("key")
    if not isinstance(key, str) or len(key) != 64 or any(c not in "0123456789abcdef" for c in key):
        raise ValueError(f"invalid weight cache index: {index}")
    path = cache_dir / f"{kind}_{key}.pt"
    meta_path = path.with_suffix(".json")
    if not path.is_file() or not meta_path.is_file():
        raise ValueError(f"incomplete published cache entry: {path}")
    record = _read(meta_path)
    cache = record.pop("_cache")
    loss_curve = record.pop("loss_curve")
    checksum = sha256_file(path)
    if (cache.get("schema") != CACHE_SCHEMA or cache.get("request") != request
            or any(record.get(name) != request[name] for name in ("epochs", "seed", "train_embryos"))
            or _weight_key(request, record) != key or cache.get("weights_sha256") != checksum
            or len(loss_curve) != request["epochs"] or not np.isfinite(loss_curve).all()):
        raise ValueError(f"weight cache validation failed: {path}")
    return {"key": key, "path": str(path.resolve()), "sha256": checksum, "metadata": record,
            "metadata_file": _file(meta_path), "loss_curve": loss_curve, "reused": True,
            **cache.get("audit", {})}


def _save_weight(cache_dir, kind, request, metadata, state_dict, curve, audit):
    metadata = _jsonable(metadata)
    key = _weight_key(request, metadata)
    path = cache_dir / f"{kind}_{key}.pt"
    _atomic(path, lambda stream: torch.save(state_dict, stream), binary=True)
    checksum = sha256_file(path)
    meta_path = path.with_suffix(".json")
    _write(meta_path, {**metadata, "loss_curve": curve, "_cache": {
        "schema": CACHE_SCHEMA, "request": request, "weights_sha256": checksum, "audit": audit,
    }})
    _write(cache_dir / f".{kind}_{_hash(request)}.index.json", {"key": key})
    return {"key": key, "path": str(path.resolve()), "sha256": checksum, "metadata": metadata,
            "metadata_file": _file(meta_path), "loss_curve": curve, "reused": False, **audit}


def _assert_finite_parameters(net) -> None:
    if any(not torch.isfinite(p).all() for p in net.parameters()):
        raise FloatingPointError("non-finite fitted parameters")


@contextmanager
def _cache_lock(cache_dir, kind, request):
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f".{kind}_{_hash(request)}.lock"
    with path.open("ab") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def _train_component(fold: FoldInputs, arm, recipe, kind, cancel_file=None, *, data=None):
    request = _weight_request(fold, kind, recipe)
    cache_dir = fold.weights_dir / "cv" / f"s{fold.unit['cv_fold']}"
    with _cache_lock(cache_dir, kind, request):
        found = _find_weight(cache_dir, kind, request)
        if found is not None:
            return found
        return _fit_component(fold, arm, kind, request, cache_dir, cancel_file, data=data)


def _fit_component(fold, arm, kind, request, cache_dir, cancel_file, *, data):
    def on_epoch_end(_operator, _epoch, net):
        if cancel_file is not None and cancel_file.exists():
            raise InterruptedError(f"{arm} cancelled at an epoch boundary")
        _assert_finite_parameters(net)

    if cancel_file is not None and cancel_file.exists():
        raise InterruptedError(f"{arm} cancelled before fitting")
    data = _worker_data(fold.config, preview=fold.unit["cv_fold"] == 0) if data is None else data
    tables = _train_tables(data, fold.unit)
    registration = _registration(data, fold.unit["train_embryos"])
    gen = M2Generator(**_generator_kwargs(fold, request["recipe"]))
    operator = "migration" if kind == "mig" else "division"
    gen.fit(tables, registration, mode="B2", frame=CENTERED,
            fit_operators=frozenset({operator}), on_epoch_end=on_epoch_end)
    if kind == "mig":
        op, curve = gen.migration_op, gen.migration_loss_curve
        metadata = gen._expected_migration_metadata(fold.unit["train_embryos"], op.sigma_z, gen.repulsion_fit_result)
    else:
        op, curve = gen.division_op, gen.division_loss_curve
        metadata = gen._expected_weight_metadata(fold.unit["train_embryos"])
    if not curve or not np.isfinite(curve).all():
        raise FloatingPointError(f"missing or non-finite {operator} loss: {arm}")
    sisters = getattr(op, "sisters_by_frame", None)
    audit = {} if sisters is None else {
        "sisters_by_frame_sha256": _hash(sisters),
        "sisters_by_frame_count": len(sisters),
    }
    weight = _save_weight(cache_dir, kind, request, metadata, op.net.state_dict(), curve, audit)
    weight["fit_stage_seconds"] = getattr(gen, "fit_stage_seconds", {})
    weight["epoch_seconds"] = op.epoch_seconds
    return weight


def _fit_components(fold, recipes, *, data=None):
    by_request = {}
    weights = {}
    for arm, recipe in recipes.items():
        weights[arm] = {}
        for kind in ("mig", "div"):
            request = _hash(_weight_request(fold, kind, recipe))
            if request not in by_request:
                by_request[request] = _train_component(fold, arm, recipe, kind, data=data)
            entry = by_request[request]
            already_assigned = any(other.get(kind) is entry for other in weights.values())
            weights[arm][kind] = {**entry, "reused": True} if already_assigned else entry
    return weights


def _file_roles(data):
    return [
        {"path": str(Path(path).resolve()), "sha256": sha256_file(path)}
        for path in data.input_paths
    ]


def _fold_audit(data, unit):
    specs = [spec for spec in m1_baseline_specs() if spec.name in {"R", "L0"}]
    ctx = harness._build_context(data, [unit], CENTERED, specs, "cv_inner")
    tables = _train_tables(data, unit)
    sources = {}
    for spec in specs:
        gen = spec.cls(**spec.kwargs)
        gen.fit(tables, {}, mode=spec.fit_mode, frame=CENTERED)
        sources[f"{spec.name}_source_embryos"] = list(getattr(gen, "train_embryos", unit["train_embryos"]))
    fid = unit["fold_id"]
    return {**sources, "p4_train_embryos": ctx["p4_train_embryos_by_unit"][fid],
            "p4_calibration": ctx["p4_calib_by_unit"][fid], "real_nn_p01": ctx["real_nn_p01_by_unit"][fid]}


def run_cv_fold_fits(s, config=None, output_dir=None, weights_dir=None, *, epochs_mig=MIGRATION_EPOCHS,
                     epochs_div=None, arms=FOLD_TEST_ARMS):
    """Run the production fold preparation and selected component fits with a fold-local audit."""
    if epochs_mig < 1 or (epochs_div is not None and epochs_div < 1):
        raise ValueError("epoch counts must be positive")
    output_dir = Path(output_dir or RUNS / f"fold{s}").resolve()
    weights_dir = Path(weights_dir or output_dir / "weights").resolve()
    epochs_div = _registered_division_epochs() if epochs_div is None else epochs_div
    git = get_git_info(ROOT)
    start = _now()
    data = _cv_data(config)
    fold = _prepare_fold(config, s, output_dir, weights_dir, git["commit"], epochs_mig, epochs_div, data=data)
    weights = _fit_components(fold, {arm: ARMS[arm] for arm in arms}, data=data)
    audit = _fold_audit(data, fold.unit)
    if "C_t0" in weights:
        audit["t0_birth"] = weights["C_t0"]["mig"]["metadata"]["t0_birth"]
    if "N0" in weights:
        audit["sisters_by_frame_sha256"] = weights["N0"]["mig"]["sisters_by_frame_sha256"]
        audit["sisters_by_frame_count"] = weights["N0"]["mig"]["sisters_by_frame_count"]
    result = {
        **fold.unit, "training_input_sha256": fold.input_sha256, "table_hashes": fold.table_hashes,
        "repulsion_fit": _read(Path(fold.repulsion["path"])), "repulsion_fit_path": fold.repulsion["path"],
        "kappa": _read(Path(fold.kappa["path"])), "kappa_path": fold.kappa["path"],
        "weights": weights, "fit_audit": audit,
        "calibration_seconds": fold.calibration_seconds,
    }
    _write(output_dir / "fit_manifest.json", {
        "start": start, "end": _now(), "git": git, "rules": _file(RULES), "inputs": _file_roles(data),
        "seeds": {name: cv_seed(s, name) for name in STREAM}, "fit": result,
    })
    return result


class _EvaluatedGenerator(M2Generator):
    """Attach an arm name to registered scientific exceptions from the shared harness."""

    def __init__(self, *, arm_name, **kwargs):
        super().__init__(**kwargs)
        self.arm_name = arm_name

    def fit(self, *args, **kwargs):
        try:
            return super().fit(*args, **kwargs)
        except Exception as exc:
            if _scientific(exc):
                raise ArmScienceStop(self.arm_name, str(exc)) from exc
            raise

    def _step(self, *args, **kwargs):
        try:
            frame = super()._step(*args, **kwargs)
            if not np.isfinite(frame.pos).all():
                raise FloatingPointError("non-finite generated coordinates")
            return frame
        except Exception as exc:
            if _scientific(exc):
                raise ArmScienceStop(self.arm_name, str(exc)) from exc
            raise

    def sample_divisions_from_state(self, *args, **kwargs):
        try:
            daughters = super().sample_divisions_from_state(*args, **kwargs)
            if any(not np.isfinite(positions).all() for positions in daughters):
                raise FloatingPointError("non-finite generated daughter coordinates")
            return daughters
        except Exception as exc:
            if _scientific(exc):
                raise ArmScienceStop(self.arm_name, str(exc)) from exc
            raise


def _specs(fold, recipes, weights):
    l0 = next(spec for spec in m1_baseline_specs() if spec.name == "L0")
    return [replace(l0, M=M, seed_index=2), *[
        GeneratorSpec(arm, _EvaluatedGenerator,
                      {"arm_name": arm, **_generator_kwargs(fold, recipe, weights[arm])},
                      seed_index=1, M=M)
        for arm, recipe in recipes.items()
    ]]


def _stage_mean(values, lo, hi):
    selected = [float(value) for stage, value in values.items() if lo <= int(stage) <= hi
                and math.isfinite(float(value))]
    return float(np.mean(selected)) if selected else math.nan


def _arm_metrics(row, fold):
    p3 = row["p3_local_by_stage"]
    return ArmMetrics(
        row["generator"], fold, row["embryo"], row["p1_delta_vs_R_macro"],
        row["overlap_lt_p01_real_macro"], row["envelope_oob_macro"], row["coverage_90_macro"],
        _stage_mean(p3, 10, 40), _stage_mean(p3, 50, 90), _stage_mean(p3, 100, 200),
        row["p3_local_macro"],
    )


def _evaluate_fold(fold, recipes, weights):
    data = _worker_data(fold.config)
    remaining = dict(recipes)
    failed = {}
    while True:
        try:
            specs = _specs(fold, remaining, weights)
            result = evaluate(specs, "cv_inner", CENTERED, data, units=[fold.unit], max_workers=1)
            break
        except ArmScienceStop as exc:
            if exc.arm == "C_t0":
                raise CVStop("baseline_failed", f"C_t0 closed-loop: {exc.message}") from exc
            failed[exc.arm] = exc.message
            del remaining[exc.arm]
        except Exception as exc:
            if _scientific(exc):
                raise CVStop("baseline_failed", f"reference closed-loop: {exc}") from exc
            raise

    s = fold.unit["cv_fold"]
    rows = result["cv_inner"]["rows"]
    reference = m1_baseline_specs()[0]
    rows += harness._aggregate_cv_inner(result["units"], [reference], data.rs_tables)["rows"]
    metrics = [_arm_metrics(row, s) for row in rows]
    for row in metrics:
        if row.arm != "R" and any(not math.isfinite(getattr(row, key)) for key in REQUIRED):
            message = f"non-finite required metrics for {row.arm}, fold {s}, {row.embryo}"
            if row.arm in ("C_t0", "L0"):
                raise CVStop("baseline_failed", message)
            failed[row.arm] = message
    unit_input = result["units"][0]["audit"]
    calibration = harness._WORKER_CTX["p4_calib_by_unit"][fold.unit["fold_id"]]
    audit = {**unit_input, "L0_source_embryos": unit_input["b2_train_table_embryos"],
             "p4_calibration": calibration, "p4_calibration_sha256": _hash(calibration)}
    return {"cv_fold": s, "rows": rows, "metrics": [asdict(row) for row in metrics],
            "audit": audit, "failed": failed}


def _diagnose_fold(fold, recipes, weights, kinds, rules, embryo_limit=None, division_limit=None):
    from embryo4d.eval.cv_diagnostics import fold_diagnostics

    data = _worker_data(fold.config)
    tables = _train_tables(data, fold.unit)
    registration = _registration(data, fold.unit["train_embryos"])
    gens, failed = {}, {}
    for arm, recipe in recipes.items():
        gen = _EvaluatedGenerator(arm_name=arm, **_generator_kwargs(fold, recipe, weights[arm]))
        try:
            gen.fit(tables, registration, "B2", CENTERED)
        except ArmScienceStop as exc:
            if arm == "C_t0":
                raise CVStop("baseline_failed", f"C_t0 diagnostic fit: {exc.message}") from exc
            failed[arm] = exc.message
        else:
            gens[arm] = gen
    while gens:
        try:
            diagnostic = fold_diagnostics(
                data, fold.unit, gens, diagnostics_seed=cv_seed(fold.unit["cv_fold"], "diagnostics"),
                kinds=kinds, rules=rules, embryo_limit=embryo_limit,
                **({"division_limit": division_limit} if division_limit is not None else {}),
            )
            break
        except ArmScienceStop as exc:
            if exc.arm == "C_t0":
                raise CVStop("baseline_failed", f"C_t0 diagnostics: {exc.message}") from exc
            failed[exc.arm] = exc.message
            del gens[exc.arm]
    else:
        diagnostic = {}

    for arm, fingerprint in diagnostic.get("fingerprints", {}).items():
        if any(not math.isfinite(fingerprint.get(key, math.nan)) for key in ("eta_par", "eta_perp", "ratio")):
            message = f"non-finite U27.1 fingerprint for {arm} in fold {fold.unit['cv_fold']}"
            if arm in ("truth", "C_t0"):
                raise CVStop("baseline_failed", message)
            failed[arm] = message
    return {"cv_fold": fold.unit["cv_fold"], **diagnostic, "failed": failed}


class _Journal:
    def __init__(self, args):
        self.output_dir = args.output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.start = time.perf_counter()
        self.output_files = set()
        git = get_git_info(ROOT)
        self.record = {
            "script": "run_m2_cv", "start": _now(), "git": git, "head": git["commit"], "dirty": git["dirty"],
            "argv": sys.argv, "params": vars(args), "rules": _file(RULES), "inputs": {},
            "status": "incomplete", "phases": {}, "threads": _thread_settings(),
        }

    def save(self):
        self.record["wall_seconds"] = time.perf_counter() - self.start
        self.record["outputs"] = {str(path.resolve()): sha256_file(path) for path in self.output_files if path.is_file()}
        _write(self.output_dir / "manifest.json", self.record)

    def output(self, name, payload):
        path = self.output_dir / name
        _write(path, payload)
        self.output_files.add(path)
        return path

    @contextmanager
    def phase(self, name):
        item = {"start": _now(), "status": "incomplete"}
        start = time.perf_counter()
        self.record["phases"][name] = item
        self.save()
        try:
            yield item
        except BaseException:
            self.output_files.update(self.output_dir.glob("repulsion_fit_s*.json"))
            self.output_files.update(self.output_dir.glob("kappa_s*.json"))
            raise
        else:
            item["status"] = "completed"
        finally:
            item["end"] = _now()
            item["wall_seconds"] = time.perf_counter() - start
            item["rss"] = {"parent_mib": _maxrss(resource.RUSAGE_SELF),
                           "children_mib": _maxrss(resource.RUSAGE_CHILDREN)}
            self.save()


def _init_worker():
    torch.set_num_threads(1)


def _parallel(fn, items, workers, *, on_failure=None, on_result=None, timeout=None):
    if not items:
        return {}
    results = {}
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"),
                             initializer=_init_worker) as pool:
        jobs = {pool.submit(_profile, fn, *args): key for key, args in items.items()}
        try:
            for future in as_completed(jobs, timeout=timeout):
                key = jobs[future]
                results[key] = future.result()
                if on_result:
                    on_result(key, *results[key])
        except BaseException:
            if on_failure:
                on_failure()
            for future in jobs:
                future.cancel()
            raise
    return results


def _training_job(fold, arm, recipe, kind, fatal_stop, arm_stop, *, strict=False):
    if arm_stop.exists():
        return {"failure": "a sibling fold reached a scientific stop"}
    # The operator sees both exits through one path-like cooperative stop.
    class Stop:
        def exists(self):
            return fatal_stop.exists() or arm_stop.exists()
    try:
        return _train_component(fold, arm, recipe, kind, Stop())
    except InterruptedError:
        if arm_stop.exists():
            return {"failure": "a sibling fold reached a scientific stop"}
        raise
    except Exception as exc:
        if not _scientific(exc):
            raise
        if arm == "C_t0" or strict:
            raise CVStop("baseline_failed" if arm == "C_t0" else "timing_scientific_stop", str(exc)) from exc
        arm_stop.touch()
        return {"failure": str(exc), "traceback": traceback.format_exc()}


class _CVRun:
    def __init__(self, args, journal, folds, rules):
        self.args, self.journal, self.folds, self.rules = args, journal, folds, rules
        self.recipes = dict(ARMS)
        self.matches = {}
        self.arm_states = dict.fromkeys(ARMS, "not_requested")
        self.data = {}
        self.metrics = {}
        self.fingerprints = {}
        self.decisions = []
        self.failures = {}
        self.deadline = journal.start + TIME_BUDGET_SECONDS

    def _remaining(self):
        seconds = self.deadline - time.perf_counter()
        if seconds <= 0:
            raise TimeoutError("six-hour CV window exhausted")
        return seconds

    def _weights(self, fold, arm, kind):
        request = _hash(_weight_request(fold, kind, self.recipes[arm]))
        return self.matches.get(request)

    def _record_failures(self, stage, fold, failed):
        for arm, details in failed.items():
            self.arm_states[arm] = "failed"
            self.failures.setdefault(arm, []).append({"stage": stage, "cv_fold": fold, "detail": details})
        self.journal.record["arm_failures"] = self.failures

    def train(self, stage, migration=(), division=()):
        with self.journal.phase(stage) as phase, tempfile.TemporaryDirectory(
            prefix=".cancel-", dir=self.journal.output_dir,
        ) as cancel_dir:
            cancel_dir = Path(cancel_dir)
            fatal_stop = cancel_dir / "all"
            tasks = {}
            for fold in self.folds.values():
                s = fold.unit["cv_fold"]
                for kind, arms in (("mig", migration), ("div", division)):
                    for arm in arms:
                        request = _hash(_weight_request(fold, kind, self.recipes[arm]))
                        if request not in self.matches:
                            tasks[(s, arm, kind, request)] = (
                                fold, arm, self.recipes[arm], kind, fatal_stop, cancel_dir / arm,
                            )
            phase["tasks"] = {}

            def completed(key, result, timing):
                s, arm, kind, request = key
                fold = self.folds[s]
                phase["tasks"][f"s{s}/{arm}/{kind}"] = {
                    "cv_fold": s, "arm": arm, "operator": kind,
                    "train_embryos": fold.unit["train_embryos"], "input_sha256": fold.input_sha256,
                    "recipe_sha256": _hash(self.recipes[arm]), **result, "timing": timing,
                }
                if "failure" in result:
                    self._record_failures(stage, s, {arm: result})
                else:
                    self.matches[request] = result
                    self.journal.output_files.update((Path(result["path"]), Path(result["metadata_file"]["path"])))
                self.journal.save()

            _parallel(_training_job, tasks, self.args.workers, on_failure=fatal_stop.touch,
                      on_result=completed, timeout=self._remaining())

    def _arm_weights(self, fold, arm):
        kind_weights = {kind: self._weights(fold, arm, kind) for kind in ("mig", "div")}
        if not all(kind_weights.values()):
            raise RuntimeError(f"missing trained weights for {arm} in fold {fold.unit['cv_fold']}")
        return kind_weights

    def _task_inputs(self, fold, recipes):
        return {
            "train_embryos": fold.unit["train_embryos"], "eval_embryos": fold.unit["eval_embryos"],
            "training_input_sha256": fold.input_sha256,
            "recipe_sha256": {arm: _hash(recipe) for arm, recipe in recipes.items()},
            "weights": {
                arm: {
                    kind: {key: value[key] for key in ("key", "path", "sha256")}
                    for kind, value in self._arm_weights(fold, arm).items()
                }
                for arm in recipes
            },
        }

    def score(self, stage, arms):
        eligible = {arm: self.recipes[arm] for arm in arms if self.arm_states[arm] != "failed"}
        with self.journal.phase(stage) as phase:
            tasks = {
                s: (fold, eligible, {arm: self._arm_weights(fold, arm) for arm in eligible})
                for s, fold in self.folds.items()
            }
            phase["tasks"] = []
            for s, (result, timing) in sorted(_parallel(
                _evaluate_fold, tasks, self.args.workers, timeout=self._remaining(),
            ).items()):
                self._record_failures(stage, s, result["failed"])
                for row in result["metrics"]:
                    self.metrics.setdefault(row["arm"], {})[(s, row["embryo"])] = ArmMetrics(**row)
                audit = {"fit": result["audit"], "eval_embryos": self.folds[s].unit["eval_embryos"],
                         "seeds": _scoring_seeds(self.folds[s].unit)}
                phase["tasks"].append({"cv_fold": s, "arms": list(eligible), "timing": timing,
                                       **self._task_inputs(self.folds[s], eligible), **audit})
                self.data.setdefault(stage, {})[s] = result

    def diagnose(self, stage, arms, kinds):
        eligible = {arm: self.recipes[arm] for arm in arms if self.arm_states[arm] != "failed"}
        with self.journal.phase(stage) as phase:
            tasks = {
                s: (fold, eligible, {arm: self._arm_weights(fold, arm) for arm in eligible}, kinds, self.rules)
                for s, fold in self.folds.items()
            }
            phase["tasks"] = []
            for s, (result, timing) in sorted(_parallel(
                _diagnose_fold, tasks, self.args.workers, timeout=self._remaining(),
            ).items()):
                self._record_failures(stage, s, result["failed"])
                for arm, record in result.get("fingerprints", {}).items():
                    self.fingerprints.setdefault(arm, {})[s] = NetFingerprint(
                        arm, s, record["eta_par"], record["eta_perp"], record["ratio"],
                    )
                self.data.setdefault(stage, {})[s] = result
                phase["tasks"].append({"cv_fold": s, "arms": list(eligible), "timing": timing,
                                       **self._task_inputs(self.folds[s], eligible), "diagnostics": result.get("audit", {})})
        return self.data[stage]

    def result(self, arm):
        return {"metrics": list(self.metrics.get(arm, {}).values()),
                "fingerprints": list(self.fingerprints.get(arm, {}).values())}

    def complete(self, arms):
        for arm in arms:
            if self.arm_states[arm] != "failed":
                self.arm_states[arm] = "done"

    def decide(self, step, inputs, decision):
        self.decisions.append({"step": step, "input": inputs, "output": decision,
                               "arm_states": self.arm_states.copy()})
        return decision

    def extra_arms(self, stage, arms, *, kinds=("fingerprints",), train=True):
        if train:
            self.train(f"{stage}_training", migration=arms)
        self.score(f"{stage}_scoring", arms)
        diagnostic = self.diagnose(f"{stage}_diagnostics", arms, kinds)
        self.complete(arms)
        return diagnostic

    def run(self):
        self.train("initial_training", INITIAL_MIGRATION, INITIAL_DIVISION)
        self.score("initial_scoring", INITIAL_MIGRATION)
        self.diagnose("initial_diagnostics", INITIAL_MIGRATION, ("fingerprints", "multistep", "curvature"))
        control_iv = self.diagnose("control_iv", ("C_t0",), ("iv",))
        screen_data = self.diagnose("division_screen", INITIAL_DIVISION, ("division",))
        self.complete(INITIAL_MIGRATION)
        screen = _division_rows(screen_data, self.folds, self.rules, self.arm_states)
        division = self.decide("division_screen", screen, division_screen_winner(screen, self.rules))["winner"]
        if division:
            self.extra_arms("division_closed_loop", (division,), train=False)
            child, control = self.result(division), self.result("C_t0")
            passed = self.arm_states[division] == "done" and division_closed_loop_pass(
                child["metrics"], control["metrics"], self.rules,
                fp_arm=child["fingerprints"], fp_ctrl=control["fingerprints"],
            )
            self.decide("division_closed_loop", {division: child, "C_t0": control},
                        {"arm": division, "pass": passed})
            if not passed:
                division = None

        trigger_input = _beta_table(control_iv, self.rules)
        control, l0 = self.result("C_t0"), self.result("L0")
        trigger = self.decide("reversion_trigger", {"beta_table": trigger_input, "C_t0": control, "L0": l0},
                              reversion_trigger(trigger_input, control["metrics"], l0["metrics"], self.rules))
        reversion = None
        if trigger["trigger"]:
            t_data = self.extra_arms("reversion", ("T1", "T2"), kinds=("fingerprints", "iv"))
            results = {"C_t0": control, **{arm: self.result(arm) for arm in ("T1", "T2")
                                         if self.arm_states[arm] == "done"}}
            beta_gap = _beta_gap(trigger["window"], "C_t0", control_iv, {
                arm: t_data for arm in results if arm != "C_t0"
            })
            reversion = self.decide("reversion_selection", {"results": results, "beta_gap": beta_gap},
                                    reversion_winner(results, beta_gap, self.rules))["winner"]

        for attempt in range(1, 4):
            results = {arm: self.result(arm) for arm in ("truth", "C_t0", "N0", "N1", "N2", "N3",
                                                       "N1+Pi", "N2+Pi", "N3+Pi")}
            decision = self.decide(f"network_selection_{attempt}", results,
                                   choose_network(results, self.arm_states, self.rules))
            if not decision["need_arms"]:
                break
            if attempt == 3:
                raise CVStop("decision_stop", "network rule requested another arm after its third decision")
            self.extra_arms(f"network_{attempt}", decision["need_arms"])

        chain = [{"configuration": "c57", "component": "C_t0", "result_arm": "C_t0",
                  "parent": None, "recipe": self.recipes["C_t0"]}]
        for config, component, axis in (("c58", decision["c58"], "network"),
                                        ("c59", division, "division"), ("c60", reversion, "reversion")):
            if not component:
                continue
            parent = chain[-1]
            result_arm = component
            recipe = parent["recipe"] | ARM_CHANGES[component]
            if axis != "network" and parent["configuration"] != "c57":
                result_arm = config
                self.recipes[result_arm] = recipe
                self.arm_states[result_arm] = "not_requested"
                diagnostic = self.extra_arms(
                    f"entry_{config}", (result_arm,), train=axis == "reversion",
                    kinds=("fingerprints", "iv") if axis == "reversion" else ("fingerprints",),
                )
                ctrl_arm = parent["result_arm"]
                child, ctrl = self.result(result_arm), self.result(ctrl_arm)
                beta = None
                if axis == "reversion" and self.arm_states[result_arm] == "done":
                    parent_iv = self.diagnose("entry_parent_iv", (ctrl_arm,), ("iv",))
                    gap = _beta_gap(trigger["window"], ctrl_arm, parent_iv, {result_arm: diagnostic})
                    beta = {**gap, "beta_child": gap["beta_child"][result_arm]}
                assessment = {"pass": False, "reason": "scientific_failure"}
                if self.arm_states[result_arm] == "done":
                    assessment = entry_validation_pass(
                        child["metrics"], ctrl["metrics"], axis, self.rules, beta,
                        fp_arm=child["fingerprints"], fp_ctrl=ctrl["fingerprints"],
                    )
                if not self.decide(f"entry_{config}", {"child": child, "parent": ctrl, "beta": beta},
                                   assessment)["pass"]:
                    continue
            chain.append({"configuration": config, "component": component, "result_arm": result_arm,
                          "parent": parent["configuration"], "recipe": recipe})

        finalists = [node["result_arm"] for node in chain if node["result_arm"] not in INITIAL_MIGRATION]
        if finalists:
            self.diagnose("final_chain_diagnostics", finalists, ("multistep", "curvature"))
        return chain


def _scoring_seeds(unit):
    s = unit["cv_fold"]
    seed = cv_seed(s, "sampling")
    return {"base": seed, "M2": make_sample_seeds(seed, 0, 1, M),
            "L0": make_sample_seeds(seed, 0, 2, M), "R": make_sample_seeds(seed, 0, 4, len(unit["train_embryos"]))}


def _division_rows(diagnostics, folds, rules, states):
    windows = [tuple(rules["division"][f"{name}_window"]) for name in ("early", "screen", "late")]
    result = {}
    for s, by_fold in diagnostics.items():
        for arm, records in by_fold["division"].items():
            if states[arm] == "failed":
                continue
            by_window = result.setdefault(arm, {window: [] for window in windows})
            estimates = {(row["embryo"], row["window"]): row for row in records}
            for window, output in by_window.items():
                lo, hi = window
                for embryo in folds[s].unit["eval_embryos"]:
                    measures = estimates.get((embryo, f"{lo}-{hi}"), {})
                    values = [measures.get(key) for key in
                              ("midpoint_error", "separation_error", "spacing_lower_tail")]
                    output.append(DivisionScreenMetrics(arm, s, embryo, *[
                        math.nan if value is None else float(value) for value in values
                    ]))
    return result


def _iv_row(data, fold, arm, window):
    lo, hi = window
    item = data[fold]["iv"][f"{lo:g}-{hi:g}"]["all"]
    return {"beta_true": item["beta_true"], "beta_model": item["beta_by_arm"][arm]}


def _beta_table(data, rules):
    return {window: {s: _iv_row(data, s, "C_t0", window) for s in data}
            for window in map(tuple, rules["reversion"]["trigger_windows"])}


def _beta_gap(window, parent, parent_diagnostics, child_diagnostics):
    parent_rows = {s: _iv_row(parent_diagnostics, s, parent, window) for s in parent_diagnostics}
    return {"window": window, "beta_true": {s: row["beta_true"]["beta"] for s, row in parent_rows.items()},
            "beta_parent": {s: row["beta_model"]["beta"] for s, row in parent_rows.items()},
            "beta_child": {arm: {s: _iv_row(data, s, arm, window)["beta_model"]["beta"] for s in data}
                           for arm, data in child_diagnostics.items()}}


def _execute_cv(args, journal):
    git = journal.record["git"]
    if git["dirty"] is not False or git["commit"] is None:
        raise CVStop("rules_not_frozen", "cv requires a clean worktree with frozen rules at HEAD")
    rules_sha = journal.record["rules"]["sha256"]
    import subprocess

    tracked = subprocess.check_output(["git", "show", f"HEAD:{RULES.relative_to(ROOT)}"], cwd=ROOT)
    if rules_sha != hashlib.sha256(tracked).hexdigest():
        raise CVStop("rules_not_frozen", "the CV rules differ from the file at HEAD")
    rules = load_cv_rules(RULES)
    data = _cv_data(args.config)
    journal.record["inputs"] = _file_roles(data) + [_file(RULES), _file(args.division_reference)]
    epochs_div = _registered_division_epochs(args.division_reference)
    journal.record["seeds"] = {s: {name: cv_seed(s, name) for name in STREAM} for s in CV_HOLDOUT}
    with journal.phase("fold_calibration") as phase:
        tasks = {s: (args.config, s, args.output_dir, args.weights_dir, git["commit"],
                     MIGRATION_EPOCHS, epochs_div) for s in CV_HOLDOUT}
        results = _parallel(_prepare_fold, tasks, args.workers)
        folds = {s: result for s, (result, _) in sorted(results.items())}
        phase["folds"] = {s: {**asdict(fold), "timing": results[s][1]} for s, fold in folds.items()}
        for fold in folds.values():
            journal.output_files.update((Path(fold.repulsion["path"]), Path(fold.kappa["path"])))
    run = _CVRun(args, journal, folds, rules)
    chain = run.run()
    with journal.phase("reports"):
        fold_records = [fold.unit for fold in folds.values()]
        validate_cv_report(fold_records)
        if sha256_file(RULES) != rules_sha:
            raise CVStop("rules_not_frozen", "the CV rules changed during the run")
        journal.output("cv_results.json", {
            "folds": fold_records, "arms": run.data, "arm_failures": run.failures,
            "rules_sha256": rules_sha,
        })
        journal.output("cv_decisions.json", {
            "folds": fold_records, "rules_sha256": rules_sha, "chain": chain,
            "decisions": run.decisions, "arm_states": run.arm_states,
        })
        lines = ["# Fold-0 internal cross-validation", "",
                 "| Configuration | Selected component | Parent |", "| --- | --- | --- |"]
        lines.extend(f"| {node['configuration']} | {node['component']} | {node['parent'] or '—'} |" for node in chain)
        lines.extend(["", "## Absolute reference means", "",
                      "| Generator | Overlap | OOB | Coverage | P3 10–40 | P3 50–90 | P3 100–200 |",
                      "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"])
        for name in ("R", "L0"):
            metrics = run.result(name)["metrics"]
            means = [np.mean([getattr(row, field) for row in metrics]) for field in
                     ("overlap", "oob", "coverage", "p3_10_40", "p3_50_90", "p3_100_200")]
            lines.append(f"| {name} | " + " | ".join(f"{value:.6g}" for value in means) + " |")
        lines.extend(["", "Per-embryo readings are in `cv_results.json`. The decision record is in `cv_decisions.json`."])
        path = args.output_dir / "cv_summary.md"
        _atomic(path, lambda stream: stream.write("\n".join(lines) + "\n"))
        journal.output_files.add(path)


def _timed_component(fold, arm, kind):
    try:
        return _train_component(fold, arm, ARMS[arm], kind)
    except Exception as exc:
        if _scientific(exc):
            raise CVStop("timing_scientific_stop", f"{arm} {kind}: {exc}") from exc
        raise


def _timing_cv_evaluations(fold, weights):
    original = harness._build_context
    hot_context = None
    sample = _EvaluatedGenerator.sample
    sample_seconds = 0.0

    def context(data, units, frame, specs, split_kind):
        nonlocal hot_context
        if hot_context is None:
            hot_context = original(data, units, frame, specs, split_kind)
        return {**hot_context, "specs": specs}

    def timed_sample(gen, *args, **kwargs):
        nonlocal sample_seconds
        started = time.perf_counter()
        result = sample(gen, *args, **kwargs)
        sample_seconds += time.perf_counter() - started
        return result

    with (patch.object(harness, "_build_context", context),
          patch.object(_EvaluatedGenerator, "sample", timed_sample)):
        results = []
        for temperature in ("cold", "hot", "hot_references"):
            sample_seconds = 0.0
            recipes = {} if temperature == "hot_references" else {"C_t0": C_T0}
            result, measured = _profile(_evaluate_fold, fold, recipes, {"C_t0": weights})
            results.append({"cache": temperature, **measured, "m2_sample_seconds": sample_seconds,
                            "audit": result["audit"]})
    return results


def _timing_sample(fold, arm, weights):
    from embryo4d.models import migration as migration_model, noise_prior

    data = _worker_data(fold.config)
    tables = _train_tables(data, fold.unit)
    gen = _EvaluatedGenerator(arm_name=arm, **_generator_kwargs(fold, ARMS[arm], weights))
    gen.fit(tables, _registration(data, fold.unit["train_embryos"]), "B2", CENTERED)
    embryo = fold.unit["eval_embryos"][0]
    inputs = _e_test_inputs(data, embryo)
    seeds = _scoring_seeds(fold.unit)["M2"][:2]
    parts = {window: {} for window in ("before_100_min", "from_100_min")}
    window = "before_100_min"

    def measured_call(name, fn):
        def timed(*args, **kwargs):
            started = time.perf_counter()
            result = fn(*args, **kwargs)
            entry = parts[window].setdefault(name, {"calls": 0, "seconds": 0.0})
            entry["calls"] += 1
            entry["seconds"] += time.perf_counter() - started
            return result
        return timed

    step = measured_call("step", gen._step)

    def timed_step(frame, *args, **kwargs):
        nonlocal window
        window = "from_100_min" if frame.t_min >= 100.0 else "before_100_min"
        return step(frame, *args, **kwargs)

    try:
        with ExitStack() as stack:
            stack.enter_context(patch.object(gen, "_step", timed_step))
            if arm == "N1":
                for module, names in ((noise_prior, ("bond_graph", "bond_precision")),
                                      (noise_prior.linalg, ("cholesky", "solve_triangular"))):
                    for name in names:
                        stack.enter_context(patch.object(module, name, measured_call(name, getattr(module, name))))
            if arm == "N2":
                stack.enter_context(patch.object(migration_model, "proposal_edge_positions",
                                                 measured_call("edge_proposal", migration_model.proposal_edge_positions)))
                net = gen.migration_op.net
                stack.enter_context(patch.object(net, "forward", measured_call("network_forward", net.forward)))
            positions, measured = _profile(gen.sample, inputs, len(seeds), seeds)
    except ArmScienceStop as exc:
        raise CVStop("timing_scientific_stop", f"{arm}: {exc.message}") from exc
    if not np.isfinite(positions[["ap", "lr", "dv"]].to_numpy()).all():
        raise CVStop("timing_scientific_stop", f"{arm} two-sample rollout contains non-finite positions")
    return {"arm": arm, "embryo": embryo, "samples": len(seeds), "sample_seeds": seeds,
            "sample_wall_seconds": measured["wall_seconds"], "sample_rows": len(positions),
            "lambda": gen.migration_op.noise_lambda, "frame_timing": parts}


def _timed_diagnostics(fold, arm, weights, kinds, rules):
    from embryo4d.eval import cv_diagnostics

    parts = dict.fromkeys(("fit_seconds", "diagnostic_seconds"), 0.0)

    def timed(part, fn):
        def measure(*args, **kwargs):
            start = time.perf_counter()
            result = fn(*args, **kwargs)
            parts[part] += time.perf_counter() - start
            return result
        return measure

    metric = {("fingerprints",): "_fingerprints", ("iv", "curvature"): "_iv_and_curvature",
              ("division",): "division_screen", ("multistep",): "multistep"}[kinds]
    with (patch.object(_EvaluatedGenerator, "fit", timed("fit_seconds", _EvaluatedGenerator.fit)),
          patch.object(cv_diagnostics, metric, timed("diagnostic_seconds", getattr(cv_diagnostics, metric)))):
        result = _diagnose_fold(
            fold, {arm: ARMS[arm]}, {arm: weights}, kinds, rules,
            embryo_limit=1 if "multistep" in kinds else None,
            division_limit=1 if "division" in kinds else None,
        )
    if result["failed"]:
        raise CVStop("timing_scientific_stop", f"{arm} diagnostics: {result['failed'][arm]}")
    return {**result, **parts}


def _network_costs(measured):
    """Project combinations by adding each enabled feature's measured overhead."""
    control = measured["C_t0"]
    bond, dynamic, pi = (max(0.0, measured[arm] - control) for arm in ("N1", "N2", "N0"))
    return {**measured, "N3": control + bond + dynamic, "N3+Pi": control + bond + dynamic + pi}


def _extrapolation(measurement, folds, heldout, throughput):
    """Project sequential-equivalent task seconds, then apply the measured pool rate."""
    trained = {arm: measurement[f"train_{arm}"] for arm in INITIAL_MIGRATION}
    train = {arm: item["wall_seconds"] for arm, item in trained.items()}
    for arm in ("N0", "N1", "N2"):
        item = trained[arm]["result"]
        per_epoch = float(np.mean(item["epoch_seconds"]))
        train[arm] += (MIGRATION_EPOCHS - len(item["epoch_seconds"])) * per_epoch
    division = measurement["train_division"]
    train_div = division["wall_seconds"] + (
        folds[1].epochs_div - len(division["result"]["epoch_seconds"])
    ) * float(np.mean(division["result"]["epoch_seconds"]))
    n_folds = len(CV_HOLDOUT)
    mean_heldout = sum(map(len, CV_HOLDOUT.values())) / n_folds
    scale = mean_heldout / heldout

    benchmark = {arm: measurement["fingerprints" if arm == "C_t0" else f"fingerprints_{arm}"]
                 for arm in INITIAL_MIGRATION}
    fit = _network_costs({arm: item["result"]["fit_seconds"] for arm, item in benchmark.items()})
    fingerprints = _network_costs({arm: item["result"]["diagnostic_seconds"] for arm, item in benchmark.items()})
    iv_curvature = measurement["iv_curvature"]
    multistep = measurement["multistep_one_embryo"]
    screen_measurement = measurement["division_screen_one_step"]
    diagnostic_setup = max(
        item["wall_seconds"] - item["result"]["fit_seconds"] - item["result"]["diagnostic_seconds"]
        for item in (*benchmark.values(), iv_curvature, multistep, screen_measurement)
    )
    screen_events = screen_measurement["result"]["audit"]["available_division_count"]
    division_screen = diagnostic_setup + len(INITIAL_DIVISION) * (
        fit["C_t0"] + screen_measurement["result"]["diagnostic_seconds"] * screen_events * scale
    )

    eval_runs = {item["cache"]: item for item in measurement["evaluation"]["result"]}
    cold, hot, references = (eval_runs[name]["wall_seconds"] for name in ("cold", "hot", "hot_references"))
    control_rollout = eval_runs["hot"]["m2_sample_seconds"]
    sample_rollouts = [*measurement["sample_rollouts"]["result"], measurement["sample_N0"]["result"]]
    rollout_rates = {arm: np.mean([item["sample_wall_seconds"] / item["samples"]
                                  for item in sample_rollouts if item["arm"] == arm]) for arm in ("N0", "N1", "N2")}
    rollout = _network_costs({"C_t0": control_rollout, **{arm: rate * M * heldout for arm, rate in rollout_rates.items()}})
    reference_and_setup = references + max(0.0, cold - hot)
    control_fit_and_scoring = max(0.0, hot - references - control_rollout)

    def scoring(*arms):
        # The harness fits and scores its references once, regardless of the arm count.
        return scale * (reference_and_setup + sum(
            control_fit_and_scoring + max(0.0, fit[arm] - fit["C_t0"]) + rollout[arm] for arm in arms
        ))

    def diagnostics(*arms, fingerprint=False, iv_or_curvature=False, multiple_steps=False):
        # Combined IV + curvature is an upper proxy for one IV-only or curvature-only pass.
        # Use the trajectory costs to allow for more expensive network and projection steps.
        step_seconds = (iv_curvature["result"]["diagnostic_seconds"] * scale * iv_or_curvature
                        + multistep["result"]["diagnostic_seconds"] * mean_heldout * multiple_steps)
        return diagnostic_setup + sum(
            fit[arm] + fingerprints[arm] * fingerprint
            + step_seconds * max(1.0, rollout[arm] / control_rollout) for arm in arms
        )

    base = {
        "calibration": n_folds * measurement["calibration"]["wall_seconds"],
        "train_12_migration": n_folds * sum(train.values()),
        "train_9_division": n_folds * 3 * train_div,
        "evaluate_R_L0_C_t0_N0_N1_N2": n_folds * scoring(*INITIAL_MIGRATION),
        "initial_diagnostics": n_folds * diagnostics(
            *INITIAL_MIGRATION, fingerprint=True, iv_or_curvature=True, multiple_steps=True,
        ),
        "control_iv": n_folds * diagnostics("C_t0", iv_or_curvature=True),
        "division_screen": n_folds * division_screen,
    }
    network_train = _network_costs(train)
    max_network = "N3+Pi"
    optional = {
        "division_closed_loop": n_folds * (scoring("C_t0") + diagnostics("C_t0", fingerprint=True)),
        "reversion_T1_T2": n_folds * (
            2 * train["C_t0"] + scoring("C_t0", "C_t0")
            + diagnostics("C_t0", "C_t0", fingerprint=True, iv_or_curvature=True)
        ),
        "network_N3_and_coexistence": n_folds * sum(
            network_train[arm] + scoring(arm) + diagnostics(arm, fingerprint=True) for arm in ("N3", max_network)
        ),
        "entry_division_and_reversion": n_folds * (
            network_train[max_network] + 2 * scoring(max_network)
            + diagnostics(max_network, fingerprint=True)  # entry division
            + diagnostics(max_network, fingerprint=True, iv_or_curvature=True)  # entry reversion child
            + diagnostics(max_network, iv_or_curvature=True)  # entry reversion parent
        ),
        "final_chain_diagnostics": n_folds * diagnostics(
            max_network, max_network, max_network, iv_or_curvature=True, multiple_steps=True,
        ),
    }
    fold_throughput = min(n_folds, throughput)
    train_categories = {"train_12_migration", "train_9_division"}
    baseline_wall = sum(
        seconds / (throughput if key in train_categories else fold_throughput) for key, seconds in base.items()
    )
    optional_wall = sum(optional.values()) / fold_throughput
    return {
        "formula": {
            "training": "measured 1-epoch (or 5-epoch) task wall + remaining epochs × measured mean epoch seconds",
            "scoring": "one measured reference evaluation and cold-cache markup per scoring stage; add each arm's fit and scoring proxy and M × held-out embryos × measured per-sample rollout time",
            "diagnostics": "one preparation per stage plus each arm's measured fit and applicable fingerprint, IV/curvature, and multistep costs",
            "iv_and_curvature": "one combined C_t0 benchmark on all H_1 embryos as an upper proxy per separate IV or curvature pass, scaled by held-out count and per-arm rollout cost; control IV, T1/T2 IV, entry child and parent IV, and initial and final curvature all counted",
            "division_screen": "one preparation plus each division arm's fit and eligible event count × measured single-event cost, scaled to the mean fold size",
            "network_costs": "C_t0 cost plus nonnegative overhead for each enabled feature measured on N0, N1, or N2; T and D costs use their corresponding network proxy",
            "throughput": "serial sample-task wall divided by parallel sample-task wall, capped at --workers",
            "total": "sum of staged task-seconds divided by measured throughput, capped at three for fold-wise stages",
        },
        "baseline": {"task_seconds": base, "estimated_wall_seconds": baseline_wall},
        "worst_case_additions": {"task_seconds": optional, "estimated_wall_seconds": optional_wall},
        "estimated_total_seconds": baseline_wall + optional_wall, "measured_worker_speedup": throughput,
        "fold_worker_speedup": fold_throughput,
    }


def _execute_timing(args, journal):
    data = _cv_data(args.config)
    rules = load_cv_rules(RULES)
    journal.record["inputs"] = _file_roles(data) + [_file(RULES), _file(args.division_reference)]
    git = journal.record["git"]
    journal.record["seeds"] = {1: {name: cv_seed(1, name) for name in STREAM}}
    journal.record["unit"] = cv_unit(1)
    epochs_div = _registered_division_epochs(args.division_reference)
    # Timing weights stay local until a complete, clean 20-epoch C_t0 can be published.
    local_weights = args.output_dir / "weights"
    measurement = {}

    def work(label, fn, *task_args):
        with journal.phase(label) as phase:
            result, measured = _parallel(fn, {label: task_args}, 1)[label]
            phase["child"] = measured
            if isinstance(result, FoldInputs):
                phase["fold_inputs"] = asdict(result)
            elif isinstance(result, dict):
                phase["task"] = {key: result[key] for key in ("key", "path", "sha256", "audit") if key in result}
                if "path" in result:
                    journal.output_files.update((Path(result["path"]), Path(result["metadata_file"]["path"])))
            measurement[label] = {**measured, "result": result}
            return result

    fold = work("calibration", _prepare_fold, args.config, 1, args.output_dir, local_weights,
                git["commit"], MIGRATION_EPOCHS, epochs_div)
    short = replace(fold, epochs_mig=1)
    scoring = replace(fold, epochs_div=5)
    migration = {"C_t0": work("train_C_t0", _timed_component, fold, "C_t0", "mig")}
    for arm in ("N1", "N2"):
        migration[arm] = work(f"train_{arm}", _timed_component, short, arm, "mig")
    division = work("train_division", _timed_component, scoring, "C_t0", "div")
    baseline = {"mig": migration["C_t0"], "div": division}
    work("evaluation", _timing_cv_evaluations, scoring, baseline)
    work("fingerprints", _timed_diagnostics, scoring, "C_t0", baseline, ("fingerprints",), rules)
    work("iv_curvature", _timed_diagnostics, scoring, "C_t0", baseline, ("iv", "curvature"), rules)
    migration["N0"] = work("train_N0", _timed_component, short, "N0", "mig")

    short_scoring = replace(short, epochs_div=5)
    network_weights = {arm: {"mig": migration[arm], "div": division} for arm in ("N0", "N1", "N2")}
    for arm, weights in network_weights.items():
        work(f"fingerprints_{arm}", _timed_diagnostics, short_scoring, arm, weights, ("fingerprints",), rules)
    work("sample_N0", _timing_sample, short_scoring, "N0", network_weights["N0"])

    repeated_arms = [("N1", "N2")[i % 2] for i in range(max(2, args.workers))]
    tasks = {i: (short_scoring, arm, network_weights[arm]) for i, arm in enumerate(repeated_arms)}
    with journal.phase("sample_rollouts") as phase:
        start = time.perf_counter()
        serial = _parallel(_timing_sample, tasks, 1)
        serial_wall = time.perf_counter() - start
        start = time.perf_counter()
        parallel = _parallel(_timing_sample, tasks, args.workers)
        parallel_wall = time.perf_counter() - start
        phase["serial"] = serial
        phase["parallel"] = parallel
        phase["serial_wall_seconds"] = serial_wall
        phase["parallel_wall_seconds"] = parallel_wall
        phase["worker_speedup"] = min(args.workers, serial_wall / parallel_wall)
        phase["throughput_workload"] = "each task fits stored N1/N2 weights and rolls two H_1 samples"
        measurement["sample_rollouts"] = {"result": [item[0] for item in serial.values()], **{
            key: phase[key] for key in ("serial_wall_seconds", "parallel_wall_seconds", "worker_speedup")
        }}
    work("division_screen_one_step", _timed_diagnostics, scoring, "C_t0", baseline, ("division",), rules)
    work("multistep_one_embryo", _timed_diagnostics, scoring, "C_t0", baseline, ("multistep",), rules)

    estimated = _extrapolation(measurement, {1: fold}, len(fold.unit["eval_embryos"]),
                               measurement["sample_rollouts"]["worker_speedup"])
    over_budget = estimated["estimated_total_seconds"] > TIME_BUDGET_SECONDS
    journal.output("timing.json", {
        "fold": 1, "measurements": {name: {**item, "result": asdict(item["result"])
                                         if isinstance(item["result"], FoldInputs) else item["result"]}
                                   for name, item in measurement.items()},
        "extrapolation": estimated, "budget_seconds": TIME_BUDGET_SECONDS, "over_budget": over_budget,
        "thread_settings": _thread_settings(),
        "peak_rss_mib": {"parent": _maxrss(resource.RUSAGE_SELF), "children": _maxrss(resource.RUSAGE_CHILDREN)},
    })
    journal.output_files.add(Path(fold.repulsion["path"]))
    if over_budget:
        raise CVStop("timing_over_budget", "projected CV wall time exceeds the six-hour budget")
    if git["dirty"] is False:
        source = migration["C_t0"]
        key = source["key"]
        cache_dir = args.weights_dir / "cv/s1"
        request = _weight_request(fold, "mig", C_T0)
        with _cache_lock(cache_dir, "mig", request):
            if _find_weight(cache_dir, "mig", request) is None:
                destination = cache_dir / f"mig_{key}.pt"
                _atomic(destination, lambda stream: stream.write(Path(source["path"]).read_bytes()), binary=True)
                metadata = destination.with_suffix(".json")
                _write(metadata, _read(Path(source["metadata_file"]["path"])))
                _write(cache_dir / f".mig_{_hash(request)}.index.json", {"key": key})
                journal.output_files.update((destination, metadata))


class _PreviewWithoutPi(_EvaluatedGenerator):
    def fit(self, *args, **kwargs):
        super().fit(*args, **kwargs)
        self.pi_params = None


def _preview_threshold(path):
    if __package__:
        from .run_m2_probe_v2 import EXPECTED_THR_COMMIT, EXPECTED_THR_SHA256, _git_is_ancestor
    else:
        from run_m2_probe_v2 import EXPECTED_THR_COMMIT, EXPECTED_THR_SHA256, _git_is_ancestor

    checksum = sha256_file(path)
    value = _read(path)
    commit = str(value["commit"])
    if checksum != EXPECTED_THR_SHA256 or not commit.startswith(EXPECTED_THR_COMMIT) or not _git_is_ancestor(commit, ROOT):
        raise ValueError("preview gates do not match the registered Phase E threshold file")
    limits = [value["thr_cov90"], *(value["g2_thr"][key] for key in
                                   ("envelope_oob_macro", "overlap_lt_p01_real_macro"))]
    if not np.isfinite(np.asarray(limits, dtype=float)).all():
        raise ValueError("non-finite preview gate threshold")
    return value


def _preview_chain(payload):
    chain = payload["chain"]
    if not chain or len(chain) > 4 or chain[0] != {
        "configuration": "c57", "component": "C_t0", "result_arm": "C_t0", "parent": None, "recipe": C_T0,
    }:
        raise ValueError("invalid frozen CV baseline")
    parent = chain[0]
    allowed = {"c58": ("N0", "N1", "N2", "N3", "N1+Pi", "N2+Pi", "N3+Pi"),
               "c59": ("D1", "D2"), "c60": ("T1", "T2")}
    for node in chain[1:]:
        config, component = node["configuration"], node["component"]
        if (config <= parent["configuration"] or node["parent"] != parent["configuration"]
                or component not in allowed.get(config, ())
                or node["recipe"] != parent["recipe"] | ARM_CHANGES[component]):
            raise ValueError(f"invalid frozen preview chain entry: {node}")
        parent = node
    return chain


def _execute_preview(args, journal):
    from embryo4d.eval.cv_diagnostics import fold_diagnostics
    if __package__:
        from .run_m2_probe_v2 import dev_gate_preview
    else:
        from run_m2_probe_v2 import dev_gate_preview

    decisions_path = args.cv_dir / "cv_decisions.json"
    cv_manifest = args.cv_dir / "manifest.json"
    decision_sha = sha256_file(decisions_path)
    if decision_sha != args.expect_decisions_sha:
        raise CVStop("preview_freeze_mismatch", "the CV decisions differ from the coordinator's SHA-256")
    decisions = _read(decisions_path)
    cv_record = _read(cv_manifest)
    if (cv_record["status"] != "completed"
            or cv_record["rules"]["sha256"] != journal.record["rules"]["sha256"]
            or decisions["rules_sha256"] != journal.record["rules"]["sha256"]):
        raise CVStop("preview_freeze_mismatch", "the CV manifest and current rules SHA-256 do not agree")
    chain = _preview_chain(decisions)
    threshold = _preview_threshold(args.threshold)
    journal.record["inputs"] = [_file(path) for path in (RULES, decisions_path, cv_manifest, args.threshold)]
    epochs_div = _registered_division_epochs(args.division_reference)
    canonical_div = args.division_reference.with_suffix(".pt")
    journal.record["inputs"] += [_file(args.division_reference), _file(canonical_div)]
    journal.output_files.add(_reserve_preview(args.output_dir / "preview_started.json", decision_sha))
    with journal.phase("preview_fold0_data") as phase:
        data = load_harness_data(args.config)
        _, train_embryos, val_embryos = harness.build_inner_split(0, data.embryos)
        if train_embryos != list(CV_I0) or "Sample04" in val_embryos or len(val_embryos) != 3:
            raise ValueError("formal fold 0 no longer matches the registered preview split")
        unit = {"fold_id": 0, "cv_fold": 0, "train_embryos": train_embryos, "eval_embryos": val_embryos}
        journal.record["inputs"] += _file_roles(data)
        phase.update(unit)
    with journal.phase("preview_training") as phase:
        fold = _prepare_fold(args.config, 0, args.output_dir, args.output_dir / "weights",
                             journal.record["head"], MIGRATION_EPOCHS, epochs_div, data=data, unit=unit)
        recipes = {item["configuration"]: item["recipe"] for item in chain}
        matched, weights = {}, {}
        phase["weights"] = weights
        for arm, recipe in recipes.items():
            weights[arm] = {}
            for kind in ("mig", "div"):
                if kind == "div" and recipe.get("division_base", "mother_pos") == "mother_pos":
                    weights[arm][kind] = {**_file(canonical_div), "reused": True}
                    continue
                key = _hash(_weight_request(fold, kind, recipe))
                if key not in matched:
                    matched[key] = _train_component(fold, arm, recipe, kind, data=data)
                weights[arm][kind] = matched[key]
                journal.output_files.update((Path(matched[key]["path"]), Path(matched[key]["metadata_file"]["path"])))
        journal.output_files.update((Path(fold.repulsion["path"]), Path(fold.kappa["path"])))
        seed_gen = M2Generator(**_generator_kwargs(fold, C_T0))
        journal.record["seeds"] = {"migration_train": seed_gen._migration_seed(57),
                                   "division_train": seed_gen._division_seed(),
                                   "diagnostics": cv_seed(0, "diagnostics"), "sampling_block_indices": [13, 16]}

    with journal.phase("preview_scoring") as phase:
        l0 = next(spec for spec in m1_baseline_specs() if spec.name == "L0")
        rows, pi_rows = [], []
        pi_arms = [arm for arm, recipe in recipes.items() if recipe.get("pi") == PI["pi"]]
        for block, seed in enumerate((13, 16), start=1):
            specs = [l0]
            for arm, recipe in recipes.items():
                kwargs = {"arm_name": arm, **_generator_kwargs(fold, recipe, weights[arm])}
                specs.append(GeneratorSpec(arm, _EvaluatedGenerator, kwargs, seed_index=seed))
                if arm in pi_arms:
                    twin_name = f"{arm}_Pi_off"
                    specs.append(GeneratorSpec(twin_name, _PreviewWithoutPi, {**kwargs, "arm_name": twin_name},
                                               seed_index=seed))
            evaluation = evaluate(specs, "inner", CENTERED, data, folds=[0], max_workers=1)
            evaluation_unit = evaluation["units"][0]
            if evaluation_unit["eval_embryos"] != val_embryos:
                raise ValueError("preview evaluated an unexpected split")
            rows.extend({**row, "seed_block": block} for row in evaluation["inner"]["rows"])
            for embryo, records in evaluation_unit["per_embryo"].items():
                for name in [variant for arm in pi_arms for variant in (arm, f"{arm}_Pi_off")]:
                    record = records[name]
                    pi_rows.append({"arm": name, "embryo": embryo, "seed_block": block,
                                    "p3_10_40": _stage_mean(record["p3_local_by_stage"], 10, 40),
                                    "coverage": record["secondary"]["coverage_90_macro"]})
            phase.setdefault("blocks", {})[block] = {"seed_index": seed, "audit": evaluation_unit["audit"]}
        gates = dev_gate_preview(rows, list(recipes), "L0", threshold["g2_thr"], threshold["thr_cov90"])

    with journal.phase("preview_diagnostics") as phase:
        tables = _train_tables(data, unit)
        registration = _registration(data, train_embryos)
        gens = {}
        for arm, recipe in recipes.items():
            gen = _EvaluatedGenerator(arm_name=arm, **_generator_kwargs(fold, recipe, weights[arm]))
            gen.fit(tables, registration, "B2", CENTERED)
            gens[arm] = gen
        diagnostics = fold_diagnostics(data, unit, gens, diagnostics_seed=cv_seed(0, "diagnostics"),
                                       kinds=("fingerprints", "iv", "multistep", "curvature"),
                                       rules=load_cv_rules(RULES))
        phase["audit"] = diagnostics["audit"]
    journal.output("preview_summary.json", {
        "chain": chain, "unit": unit, "thresholds": _file(args.threshold), "gates": gates,
        "rows": rows, "pi_paired_rows": pi_rows, "diagnostics": diagnostics,
        "decisions_sha256": decision_sha, "rules_sha256": decisions["rules_sha256"],
    })
    oob_limit = float(threshold["g2_thr"]["envelope_oob_macro"])
    if any(not isinstance(report["G2_oob"]["mean"], (int, float)) or report["G2_oob"]["mean"] > oob_limit
           for report in gates["generators"].values()):
        raise CVStop("preview_oob_stop", "a preview configuration exceeded the registered envelope OOB gate")


def _reserve_preview(path, decisions_sha):
    with path.open("x", encoding="utf-8") as stream:
        json.dump({"start": _now(), "decisions_sha256": decisions_sha}, stream)
    return path


def _parser():
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", help="Path to the local dataset configuration")
    common.add_argument("--output-dir", type=Path, required=True)
    common.add_argument("--weights-dir", type=Path, default=RUNS / "weights")
    common.add_argument("--workers", type=int, default=WORKER_COUNT)
    common.add_argument("--division-reference", type=Path, default=DIVISION_REFERENCE,
                        help="Registered c50 division metadata")
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    timing = subcommands.add_parser("timing", parents=[common], help="Measure registered fold-1 timing paths")
    timing.add_argument("--fold", type=int, choices=(1,), required=True)
    subcommands.add_parser("cv", parents=[common], help="Run the three internal CV folds")
    preview = subcommands.add_parser("preview", parents=[common], help="Run the one-time frozen fold-0 preview")
    preview.add_argument("--cv-dir", type=Path, required=True)
    preview.add_argument("--expect-decisions-sha", required=True, help="SHA-256 supplied by the coordinator")
    preview.add_argument("--threshold", type=Path,
                         default=ROOT / "runs/run_m2_cov90_threshold/20261129_151902/cov90_threshold.json")
    return parser


def main(argv=None):
    parser = _parser()
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be positive")
    args.output_dir = args.output_dir.resolve()
    args.weights_dir = args.weights_dir.resolve()
    args.division_reference = args.division_reference.resolve()
    if args.command == "preview":
        args.cv_dir = args.cv_dir.resolve()
        args.threshold = args.threshold.resolve()
        if (args.output_dir / "preview_started.json").exists():
            parser.error("preview has already started in this output directory")
    elif args.command == "timing" and (args.output_dir / "weights").exists():
        parser.error("timing requires a fresh output directory to measure cold training")
    _init_worker()
    journal = _Journal(args)
    journal.save()
    try:
        {"timing": _execute_timing, "cv": _execute_cv, "preview": _execute_preview}[args.command](args, journal)
    except CVStop as exc:
        journal.record["status"] = exc.status
        journal.record["error"] = {"message": str(exc), "traceback": traceback.format_exc()}
        print(str(exc), file=sys.stderr)
        return 1
    except BaseException as exc:
        journal.record["status"] = "infrastructure_error"
        journal.record["error"] = {"message": str(exc), "traceback": traceback.format_exc()}
        raise
    else:
        journal.record["status"] = "completed"
        return 0
    finally:
        journal.record["end"] = _now()
        journal.save()


if __name__ == "__main__":
    raise SystemExit(main())
