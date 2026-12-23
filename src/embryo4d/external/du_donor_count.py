"""Donor-only subset fits for the fixed uncompressed Du cohort."""

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from datetime import UTC, datetime
from hashlib import sha256
from itertools import combinations
import json
from multiprocessing import get_context
import os
from pathlib import Path
from statistics import mean
from subprocess import check_output
from time import perf_counter

import numpy as np

from embryo4d.baselines.l0_corr import L0CorrGenerator
from embryo4d.eval.constants import STAGES_MIN, select_eval_frames

from . import du_roll, du_uncompressed as u
from .du2019 import DuAxes, concat_du, du_train_tables, tables_from_axes
from .du_uncompressed import _stage_positions
from .du_uncompressed_posthoc import load_axes
from .zenodo50 import fit_diagnostics


EMBRYOS = u.ALL
SIZES = (4, 5, 6, 7, 8, 9, 10)
OUT_DIR = u.REPO_ROOT / "runs/posthoc_donor_count"
DEV_DIR = u.REPO_ROOT / "runs/posthoc_donor_count_dev"

_BLAS_THREADS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS")
_SOURCE_FILES = (
    "src/embryo4d/external/du_donor_count.py",
    "scripts/run_du_donor_count.py",
    "tests/test_du_donor_count.py",
    "src/embryo4d/baselines/l0_corr.py",
    "src/embryo4d/baselines/l0.py",
    "src/embryo4d/external/du_roll.py",
    "src/embryo4d/external/du2019.py",
    "src/embryo4d/external/du_uncompressed.py",
)
_PROTECTED = tuple(u.REPO_ROOT / "runs" / name for name in (
    "du_confirmation", "du_uncompressed_confirmation", "posthoc_g", "posthoc_attr",
    "cmap_confirmation", "zenodo50_confirmation",
))


def subsets(embryos=EMBRYOS, sizes=SIZES) -> list[tuple[str, ...]]:
    return [c for k in sizes for c in combinations(embryos, k)]


def subsets_sha256(items) -> str:
    return sha256("\n".join(",".join(c) for c in items).encode()).hexdigest()


def fit_subset(axes: dict[str, DuAxes]) -> dict:
    start = perf_counter()
    identity = {"donors": list(axes), "k": len(axes)}
    positions = {name: _stage_positions(a) for name, a in axes.items()}
    angles = {name: {} for name in axes}
    n_iter = {}
    for stage in STAGES_MIN:
        try:
            fitted = du_roll.fit_stage_template({name: cells[stage] for name, cells in positions.items()})
        except du_roll.TemplateFailure as exc:
            return {"ok": False, **identity, "reason": "template", "stage": stage,
                    "detail": exc.reason, "seconds": perf_counter() - start}
        for name in axes:
            angles[name][stage] = fitted.angles[name]
        n_iter[stage] = fitted.n_iter

    tables = []
    for name, a in axes.items():
        nodes = select_eval_frames(a.traj_df)
        traj = du_roll.deroll_trajectory(a.traj_df, nodes.t_min, [angles[name][s] for s in nodes.stage_min])
        tables.append(tables_from_axes(replace(a, traj_df=traj)))

    train = du_train_tables(concat_du(tables), tuple(axes))
    gen = L0CorrGenerator(structure="kernel", inflate=False, audit=[])
    gen.fit(train, registration={}, mode="B2", frame="centered")
    diagnostics = [row["diagnostics"] for row in gen.audit if row["event"] == "corr_fit"][-1]
    return {
        "ok": True, **identity, "ell": gen.corr_params["ell"],
        "share": {int(s): float(v) for s, v in gen.corr_params["share"].items()},
        **fit_diagnostics(gen),
        "n_pairs_by_stage": diagnostics["n_pairs_by_stage"],
        "zero_reason_by_stage": diagnostics["zero_reason_by_stage"],
        "template_n_iter": n_iter, "seconds": perf_counter() - start,
    }


def _attempt(axes, donors):
    start = perf_counter()
    subset = {name: axes[name] for name in sorted(donors)}
    try:
        return fit_subset(subset)
    except Exception as exc:
        return {"ok": False, "reason": "error", "detail": repr(exc), "donors": list(subset),
                "k": len(subset), "seconds": perf_counter() - start}


def _init_worker(axes):
    global _worker_axes
    _worker_axes = axes


def _fit_in_worker(donors):
    return _attempt(_worker_axes, donors)


def _pool_fits(axes, items, workers):
    # Spawn imports NumPy after inheriting these limits. Each worker receives the cohort once.
    old = {name: os.environ.get(name) for name in _BLAS_THREADS}
    os.environ.update(dict.fromkeys(_BLAS_THREADS, "1"))
    try:
        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"),
                                 initializer=_init_worker, initargs=(axes,)) as pool:
            pending = {pool.submit(_fit_in_worker, donors): i for i, donors in enumerate(items)}
            fits = [None] * len(items)
            for future in as_completed(pending):
                fits[pending[future]] = future.result()
            return fits
    finally:
        for name, value in old.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def _output_path(path):
    # Reject direct references before resolving any part of a protected path.
    lexical = Path(os.path.abspath(path))
    if any(lexical.is_relative_to(p) for p in _PROTECTED):
        raise ValueError("Protected output path")
    resolved = Path(path).resolve()
    if any(resolved.is_relative_to(p) for p in _PROTECTED):
        raise ValueError("Protected output path")
    if resolved == OUT_DIR or (resolved != DEV_DIR and resolved.is_relative_to(DEV_DIR)):
        return resolved
    raise ValueError("Expected the formal output directory or a child of the development directory")


def _write_json(path, payload):
    encoded = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    with path.open("x", encoding="utf-8") as handle:
        handle.write(encoded)


def _start_record(digest):
    def git(*args):
        return check_output(["git", *args], cwd=u.REPO_ROOT, text=True).rstrip("\n")

    return {
        "utc": datetime.now(UTC).isoformat(),
        "pid": os.getpid(),
        "subsets_sha256": digest,
        "git_head": git("rev-parse", "HEAD"),
        "git_status_short": git("status", "--short"),
        "source_sha256": {name: sha256((u.REPO_ROOT / name).read_bytes()).hexdigest()
                          for name in _SOURCE_FILES},
    }


def run(*, out_dir=OUT_DIR, root=u.RAW_DIR, embryos=EMBRYOS, sizes=SIZES, workers=1,
        limit=None) -> Path:
    out = _output_path(out_dir)
    formal = out == OUT_DIR
    if not isinstance(workers, int) or isinstance(workers, bool) or workers < 1:
        raise ValueError("workers must be a positive integer")
    if limit is not None and (type(limit) is not int or not 1 <= limit <= 11):
        raise ValueError("limit must be an integer from 1 to 11")
    if formal or limit is not None:
        if root != u.RAW_DIR or embryos != EMBRYOS or sizes != SIZES:
            raise ValueError("Expected only the registered Du donor data and subset sizes")
    elif root != u.RAW_DIR or embryos != EMBRYOS:
        raise ValueError("Expected the registered Du donor data")
    if formal and limit is not None:
        raise ValueError("limit is only available for development runs")

    items = subsets(embryos, sizes)
    if limit is not None:
        items = [c for c in items if len(c) == 10] + [c for c in items if len(c) == 9][:limit - 1]
    if formal and len(items) != 848:
        raise ValueError("Expected 848 subsets for a formal run")

    if limit is not None:
        out.mkdir(parents=True, exist_ok=False)
    else:
        out.mkdir(parents=True, exist_ok=True)
        if any(out.iterdir()):
            raise FileExistsError(f"Output directory is not empty: {out}")
    digest = subsets_sha256(items)
    _write_json(out / "started.json", _start_record(digest))

    axes = {name: load_axes(name, root) for name in embryos}
    fits = _pool_fits(axes, items, workers) if workers > 1 else [_attempt(axes, donors) for donors in items]
    path = out / "fits.json"
    _write_json(path, {"subsets_sha256": digest, "n": len(items), "fits": fits})
    _write_json(out / "summary.json", summarize(fits))
    return path


def _mean(values):
    return mean(values) if values else None


def _quantiles(values):
    keys = ("q1", "median", "q3")
    if not values:
        return dict.fromkeys(keys)
    return dict(zip(keys, map(float, np.quantile(values, (.25, .5, .75))), strict=True))


def _delta_summary(deltas):
    return {"n_pairs": len(deltas), "mean": _mean(deltas),
            "frac_positive": _mean([delta > 0 for delta in deltas])}


def summarize(fits) -> dict:
    by_k, by_stage, by_embryo, nested, nested_by_added = {}, {}, {}, {}, {}
    attempted = defaultdict(list)
    scores = {}
    for fit in fits:
        attempted[fit["k"]].append(fit)
        if fit["ok"]:
            scores[frozenset(fit["donors"])] = mean(fit["share"][s] for s in STAGES_MIN)
    embryos = sorted({name for fit in fits for name in fit["donors"]})

    for k, group in sorted(attempted.items()):
        good = [fit for fit in group if fit["ok"]]
        m = [scores[frozenset(fit["donors"])] for fit in good]
        stage_values = {s: [fit["share"][s] for fit in good] for s in STAGES_MIN}
        all_values = [v for values in stage_values.values() for v in values]
        zeros = [s in fit["zero_reason_by_stage"] for fit in good
                 for s in STAGES_MIN if fit["share"][s] == 0]
        n_values = len(all_values)
        pooled = [f["pooled_variance_fraction"] for f in good if f["pooled_variance_fraction"] is not None]
        by_k[k] = {
            "n_attempted": len(group), "n_ok": len(good), "n_failed": len(group) - len(good),
            "failure_counts": dict(Counter(fit["reason"] for fit in group if not fit["ok"])),
            "min": min(m, default=None), **_quantiles(m), "max": max(m, default=None), "mean": _mean(m),
            "frac_stage_zero": len(zeros) / n_values if n_values else None,
            "frac_stage_zero_unestimable": sum(zeros) / n_values if n_values else None,
            "frac_stage_zero_fitted": zeros.count(False) / n_values if n_values else None,
            "frac_stage_at_cap": _mean([v == .9 for v in all_values]),
            "ell_counts": dict(Counter(fit["ell"] for fit in good)),
            "pooled_variance_fraction": _mean(pooled),
        }
        by_stage[k] = {s: {"mean": _mean(values), "frac_zero": _mean([v == 0 for v in values])}
                       for s, values in stage_values.items()}
        by_embryo[k] = {}
        for embryo in embryos:
            included = [value for fit, value in zip(good, m) if embryo in fit["donors"]]
            excluded = [value for fit, value in zip(good, m) if embryo not in fit["donors"]]
            avg_in, avg_out = _mean(included), _mean(excluded)
            by_embryo[k][embryo] = {
                "n_in": len(included), "mean_in": avg_in, "n_out": len(excluded), "mean_out": avg_out,
                "difference": avg_in - avg_out if included and excluded else None,
            }

    for k in SIZES[:-1]:
        low = {frozenset(fit["donors"]) for fit in attempted[k]}
        deltas, by_added = [], {name: [] for name in embryos}
        n_possible = 0
        for fit in attempted[k + 1]:
            high = frozenset(fit["donors"])
            for added in fit["donors"]:
                subset = high - {added}
                if subset in low:
                    n_possible += 1
                    if high in scores and subset in scores:
                        delta = scores[high] - scores[subset]
                        deltas.append(delta)
                        by_added[added].append(delta)
        nested[k] = {"n_possible": n_possible, **_delta_summary(deltas), **_quantiles(deltas)}
        nested_by_added[k] = {name: _delta_summary(values) for name, values in by_added.items()}

    return {"by_k": by_k, "by_k_stage": by_stage, "by_k_embryo": by_embryo,
            "nested": nested, "nested_by_added": nested_by_added,
            "note": "子集高度重叠，不独立；不报告标准误和 p 值。"}
