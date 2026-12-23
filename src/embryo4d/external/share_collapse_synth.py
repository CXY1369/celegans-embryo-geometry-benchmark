"""Fixed synthetic check of the fitted correlation share across donor counts."""

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from hashlib import sha256
from itertools import product
import json
from multiprocessing import get_context
import os
from pathlib import Path
from statistics import mean, median
from subprocess import check_output
from time import perf_counter

import numpy as np
from scipy.spatial.distance import cdist

from embryo4d.baselines.l0 import _safe_cholesky_3x3
from embryo4d.baselines.l0_corr import (
    KERNEL_JITTER, LENGTH_GRID, SHARE_GRID, _StageUnit, _empirical_moments, _fit_stage,
    _kernel, _stage_scale,
)
from embryo4d.eval.constants import STAGES_MIN

from . import du_donor_count, du_uncompressed as u, du_uncompressed_synth


K1 = (4, 5, 6, 7, 8, 9, 10)
K2 = (4, 5, 6, 7, 9)
SEEDS_U = range(20269701, 20269721)
SEEDS_H = range(20269731, 20269741)
STAGE_SEED = 20269721
STAGE_REPS = range(100)
DEV1_SEEDS = {"U": (20269799,)}
DEV2_REPS = range(1000, 1003)
SOURCES = ("T", "S", "I", "P")
SHARE_CAP = float(SHARE_GRID[-1])
FORMAL_DIRS = {step: u.REPO_ROOT / "runs/posthoc_share_collapse" / step
               for step in ("step1", "step2")}
DEV_DIR = u.REPO_ROOT / "runs/posthoc_share_collapse_dev"
PROTECTED = du_donor_count._PROTECTED + (u.REPO_ROOT / "runs/posthoc_donor_count",)
SOURCE_FILES = (
    "src/embryo4d/external/share_collapse_synth.py",
    "scripts/run_share_collapse_synth.py",
    "tests/test_share_collapse_synth.py",
    "src/embryo4d/baselines/l0.py",
    "src/embryo4d/baselines/l0_corr.py",
    "src/embryo4d/external/du_roll.py",
    "src/embryo4d/external/du_uncompressed_synth.py",
    "src/embryo4d/external/du_donor_count.py",
)


def _step1_cohort(base, structure, arm, seed, sizes):
    offset = seed - SEEDS_H.start if arm == "H" else 0
    order = u.ALL[offset:] + u.ALL[:offset]
    rows = []
    for truth, correlated in (("null", False), ("alt", True)):
        dataset = du_uncompressed_synth.make_dataset(seed, base, structure, correlated=correlated)
        for k in sizes:
            donors = sorted(order[:k]) if arm == "H" else list(order[:k])
            axes = {name: dataset.axes[name] for name in donors}
            started = perf_counter()
            try:
                fit = du_donor_count.fit_subset(axes)
            except Exception as exc:
                fit = {"ok": False, "reason": "error", "detail": repr(exc),
                       "seconds": perf_counter() - started}
            rows.append({**fit, "arm": arm, "seed": seed, "truth": truth, "k": k, "donors": donors})
    return rows


def _init_cohort_worker(base, structures):
    global _worker_base, _worker_structures
    _worker_base, _worker_structures = base, structures


def _worker_cohort(task):
    arm, seed, sizes = task
    return _step1_cohort(_worker_base, _worker_structures[arm], arm, seed, sizes)


def step1_records(*, seeds=None, sizes=K1, workers=1):
    if seeds is None:
        seeds = {"U": SEEDS_U, "H": SEEDS_H}
    base = du_uncompressed_synth.build_base_table()
    structures = {}
    if "U" in seeds:
        structures["U"] = du_uncompressed_synth.read_structure(complete=True)
    if "H" in seeds:
        structures["H"] = du_uncompressed_synth.read_structure()
    tasks = [(arm, seed, sizes) for arm, arm_seeds in seeds.items() for seed in arm_seeds]
    if workers == 1:
        return [row for arm, seed, sizes in tasks
                for row in _step1_cohort(base, structures[arm], arm, seed, sizes)]

    old = {name: os.environ.get(name) for name in du_donor_count._BLAS_THREADS}
    os.environ.update(dict.fromkeys(old, "1"))
    try:
        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"),
                                 initializer=_init_cohort_worker, initargs=(base, structures)) as pool:
            return [row for cohort in pool.map(_worker_cohort, tasks) for row in cohort]
    finally:
        for name, value in old.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


@dataclass(frozen=True)
class StageDraws:
    x: np.ndarray
    distances: np.ndarray
    covariance: np.ndarray
    chols: np.ndarray
    e: np.ndarray
    g: np.ndarray
    correlated: np.ndarray
    d: np.ndarray


def stage_draws(rep):
    rng = np.random.default_rng([STAGE_SEED, rep])
    x = rng.uniform(-25, 25, (48, 3))
    x[:, 1:] *= .6
    distances = cdist(x, x)
    a = rng.standard_normal((48, 3, 3))
    covariance = a @ a.swapaxes(1, 2) / 3 + .5 * np.eye(3)
    chols = np.linalg.cholesky(covariance)
    kernel = (_kernel(distances, 12.) + KERNEL_JITTER * np.eye(48)) / (1 + KERNEL_JITTER)
    e = rng.standard_normal((18, 48, 3))
    g = rng.standard_normal((18, 48, 3))
    correlated = np.linalg.cholesky(kernel) @ g
    d = .3 * rng.standard_normal((9, 48, 3))
    return StageDraws(x, distances, covariance, chols, e, g, correlated, d)


def stage_residuals(draws, a):
    z = np.sqrt(1 - a) * draws.e + np.sqrt(a) * draws.correlated
    return ((draws.chols @ z[..., None])[..., 0],
            (draws.chols @ draws.d[..., None])[..., 0])


def _center(rows):
    return rows - rows.mean(axis=0)


def centered_residuals(r, delta, k):
    base = _center(r[:k])
    return base, base + _center(delta[:k])


def _pooled_factor(rows):
    var_by_cell = (_center(rows) ** 2).sum(axis=(0, 2)) / ((len(rows) - 1) * 3)
    chol = np.sqrt(max(float(var_by_cell.mean()), 1e-6)) * np.eye(3)
    return np.broadcast_to(chol, (rows.shape[1], 3, 3))


def _cell_factors(rows):
    if len(rows) < 5:
        return _pooled_factor(rows)
    return np.stack([_safe_cholesky_3x3(np.cov(cell, rowvar=False, ddof=1))
                     for cell in rows.swapaxes(0, 1)])


def stage_factors(r, true_chols, k):
    donors = r[:k]
    pooled = _pooled_factor(donors)
    return {"T": true_chols, "S": pooled if k == 4 else _cell_factors(donors),
            "I": _cell_factors(r[9:9 + k]), "P": pooled}


def fit_stage(chols, distances, residuals):
    units = [_StageUnit(chols, distances, None, _empirical_moments(chols, row)) for row in residuals]
    scale = _stage_scale([unit.empirical for unit in units])
    fitted = _fit_stage(units, scale, "kernel", LENGTH_GRID, False)
    ell_best = min(LENGTH_GRID, key=lambda ell: fitted[ell][1])
    return {"share_at_12": fitted[12][0], "ell_best": ell_best,
            "share_best": fitted[ell_best][0], "scale": scale}


def step2_rep(rep):
    draws = stage_draws(rep)
    records = []
    for a in (0., .7):
        r, delta = stage_residuals(draws, a)
        for k in K2:
            factors = stage_factors(r, draws.chols, k)
            residuals = centered_residuals(r, delta, k)
            for source, perturbed in product(SOURCES, (False, True)):
                result = fit_stage(factors[source], draws.distances, residuals[perturbed])
                records.append({"rep": rep, "a": a, "k": k, "source": source,
                                "perturbed": perturbed, **result})
    return records


def _average(values):
    return mean(values) if values else None


def _quartiles(values):
    keys = ("q1", "median", "q3")
    if not values:
        return dict.fromkeys(keys)
    return dict(zip(keys, map(float, np.quantile(values, (.25, .5, .75))), strict=True))


def _stats(values):
    return {"mean": _average(values), **_quartiles(values)}


def _step1_delta(values):
    return {"n_pairs": len(values), "mean": _average(values),
            "median": median(values) if values else None,
            "frac_negative": _average([v < 0 for v in values])}


def step1_label(paired, n_seeds):
    d54, d57 = paired["d54"], paired["d57"]
    if not n_seeds or min(d54["n_pairs"], d57["n_pairs"]) < .8 * n_seeds:
        return None
    x, y = d54["mean"], d57["mean"]
    if x <= -.15 and y <= -.15 and min(d54["frac_negative"], d57["frac_negative"]) >= .9:
        return "A 有低谷"
    if x <= -.15 and abs(y) < .05:
        return "D 降而不回"
    if abs(x) < .05 and abs(y) < .05:
        return "B 无明显差异"
    return "C 其他"


def summarize_step1(records, seeds):
    groups = defaultdict(list)
    stage_mean = defaultdict(dict)
    failures = []
    for row in records:
        arm, truth, k = row["arm"], row["truth"], row["k"]
        groups[arm, truth, k].append(row)
        if row["ok"]:
            stage_mean[arm, truth][row["seed"], k] = mean(row["share"][s] for s in STAGES_MIN)
        else:
            failures.append(row)

    by_k, bias = [], {}
    for (arm, truth, k), group in groups.items():
        good = [row for row in group if row["ok"]]
        m = [stage_mean[arm, truth][row["seed"], k] for row in good]
        shares = [row["share"][s] for row in good for s in STAGES_MIN]
        pooled = [row["pooled_variance_fraction"] for row in good
                  if row["pooled_variance_fraction"] is not None]
        by_k.append({"arm": arm, "truth": truth, "k": k, "n_ok": len(good),
                     "n_failed": len(group) - len(good), "min": min(m, default=None),
                     **_stats(m), "max": max(m, default=None),
                     "frac_stage_zero": _average([x == 0. for x in shares]),
                     "frac_stage_at_cap": _average([x == SHARE_CAP for x in shares]),
                     "ell_counts": dict(Counter(row["ell"] for row in good)),
                     "pooled_variance_fraction": _average(pooled)})
        if truth == "alt" and k == 10:
            bias[arm] = mean(m) - .5 if m else None

    paired, labels = [], {}
    for arm, truth in dict.fromkeys((arm, truth) for arm, truth, _ in groups):
        m = stage_mean[arm, truth]
        common = [seed for seed in seeds[arm] if all((seed, k) in m for k in (4, 5, 7))]
        deltas = {"d54": _step1_delta([m[s, 5] - m[s, 4] for s in common]),
                  "d57": _step1_delta([m[s, 5] - m[s, 7] for s in common]),
                  "d67": _step1_delta([m[s, 6] - m[s, 7] for s in common if (s, 6) in m])}
        paired.append({"arm": arm, "truth": truth, "n_seeds": len(seeds[arm]), **deltas})
        if truth == "alt":
            labels[arm] = step1_label(deltas, len(seeds[arm]))
    return {"groups": by_k, "paired": paired, "labels": labels,
            "bias_at_10": bias, "failures": failures}


def _share_stats(values):
    return {**_stats(values), "frac_zero": _average([v == 0. for v in values])}


def _stage_labels(contrasts, perturbed):
    def at(name, k):
        return contrasts[name, k, perturbed]

    low = (at("S − T", 5) <= -.15, at("I − T", 5) <= -.15)
    low_label = {(True, True): "两者都低", (True, False): "仅 S 低",
                 (False, True): "仅 I 低", (False, False): "都不低"}[low]
    recovery = None
    if low == (True, False):
        recovery = "到 7 恢复" if abs(at("S − T", 7)) < .05 else "到 7 仍低"
    valleys = [f"{x} 有低谷" for x in ("S", "I")
               if at(f"{x}(5) − {x}(4)", 5) <= -.15 and at(f"{x}(5) − {x}(7)", 5) <= -.15]
    pool_deltas = {k: at("P − T", k) for k in (5, 6)}
    pooled_label = "P 接近 T" if all(abs(d) < .05 for d in pool_deltas.values()) else None
    return {"perturbed": perturbed, "low_at_5": low_label, "recovery": recovery,
            "valleys": valleys, "pooled_label": pooled_label, "pool_deltas": pool_deltas}


def summarize_step2(records):
    groups = defaultdict(list)
    for row in records:
        groups[row["a"], row["k"], row["source"], row["perturbed"]].append(row)
    by_condition = []
    for (a, k, source, perturbed), rows in groups.items():
        by_condition.append({"a": a, "k": k, "source": source, "perturbed": perturbed,
                             "share_at_12": _share_stats([r["share_at_12"] for r in rows]),
                             "share_best": _share_stats([r["share_best"] for r in rows]),
                             "ell_best_counts": dict(Counter(r["ell_best"] for r in rows)),
                             "scale": _stats([r["scale"] for r in rows])})

    alt = {(r["rep"], r["k"], r["source"], r["perturbed"]): r for r in records if r["a"] == .7}
    reps = sorted({rep for rep, _, _, _ in alt})
    paired, contrasts = [], {}

    def value(rep, k, source, perturbed, metric="share_at_12"):
        return alt[rep, k, source, perturbed][metric]

    def add(name, k, perturbed, differences, **fields):
        stats = _stats(differences)
        paired.append({"contrast": name, "k": k, "perturbed": perturbed,
                       "n_pairs": len(differences), **fields, **stats})
        contrasts[name, k, perturbed] = stats["mean"]

    for perturbed in (False, True):
        for k in K2:
            for x, y in (("S", "T"), ("I", "T"), ("S", "I"), ("P", "T")):
                add(f"{x} − {y}", k, perturbed,
                    [value(rep, k, x, perturbed) - value(rep, k, y, perturbed) for rep in reps])
        for x, k in product(("S", "I", "T"), (4, 7)):
            add(f"{x}(5) − {x}({k})", 5, perturbed,
                [value(rep, 5, x, perturbed) - value(rep, k, x, perturbed) for rep in reps])
    for k in K2:
        for x in ("S", "I"):
            add(f"({x}有 − {x}无) − (T有 − T无)", k, None,
                [(value(rep, k, x, True) - value(rep, k, x, False))
                 - (value(rep, k, "T", True) - value(rep, k, "T", False)) for rep in reps])
        for x in SOURCES:
            add("scale 有 − 无", k, None,
                [value(rep, k, x, True, "scale") - value(rep, k, x, False, "scale") for rep in reps],
                source=x)

    labels = [_stage_labels(contrasts, perturbed) for perturbed in (False, True)]
    if contrasts["S − T", 5, False] <= -.15:
        perturbation_label = "无扰动已低"
    elif contrasts["S − T", 5, True] <= -.15:
        perturbation_label = "仅在有扰动时低"
    else:
        perturbation_label = "都不低"
    return {"groups": by_condition, "paired": paired, "labels": labels,
            "perturbation_label": perturbation_label,
            "theory_I": {4: "不适用", 5: "无定义", 6: 5, 7: 3, 9: 2}}


def _guard_path(path, *, file=False):
    lexical = Path(os.path.abspath(path))
    if any(lexical.is_relative_to(root) for root in PROTECTED):
        raise ValueError("Protected output path")
    resolved = lexical.resolve()
    if any(resolved.is_relative_to(root) for root in PROTECTED):
        raise ValueError("Protected output path")
    folder = resolved.parent if file else resolved
    development = folder != DEV_DIR and folder.is_relative_to(DEV_DIR)
    if resolved != lexical or (folder not in FORMAL_DIRS.values() and not development):
        raise ValueError("Output path is outside the permitted directories")
    return resolved


def prepare_output(path):
    out = _guard_path(path)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {out}")
    return out


def _write_json(path, payload):
    path = _guard_path(path, file=True)
    encoded = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    with path.open("x", encoding="utf-8") as handle:
        handle.write(encoded)


def _start_record(seed_list, workers):
    def git(*args):
        return check_output(["git", *args], cwd=u.REPO_ROOT, text=True).rstrip("\n")

    return {"utc": datetime.now(UTC).isoformat(), "pid": os.getpid(), "workers": workers,
            "git_head": git("rev-parse", "HEAD"), "git_status_short": git("status", "--short"),
            "source_sha256": {name: sha256((u.REPO_ROOT / name).read_bytes()).hexdigest()
                              for name in SOURCE_FILES},
            "seed_list": seed_list}


def run(mode, *, workers=1):
    if mode not in ("dev1", "dev2", "step1", "step2"):
        raise ValueError(f"Unknown mode: {mode}")
    if type(workers) is not int or workers < 1 or (mode != "step1" and workers != 1):
        raise ValueError("Only step1 accepts a positive worker count")
    dev = mode.startswith("dev")
    out = prepare_output(DEV_DIR / datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ")
                         if dev else FORMAL_DIRS[mode])
    first = mode in ("dev1", "step1")
    if first:
        seeds = DEV1_SEEDS if dev else {"U": SEEDS_U, "H": SEEDS_H}
        sizes = (5, 10) if dev else K1
        seed_list = {arm: list(seq) for arm, seq in seeds.items()}
    else:
        reps = DEV2_REPS if dev else STAGE_REPS
        seed_list = [[STAGE_SEED, rep] for rep in reps]

    _write_json(out / "started.json", _start_record(seed_list, workers))
    start = perf_counter()
    if first:
        records = step1_records(seeds=seeds, sizes=sizes, workers=workers)
        failures = [row for row in records if not row["ok"]]
        if dev:
            summary = {"n": len(records), "n_failed": len(failures),
                       "fit_seconds": [r["seconds"] for r in records if r["ok"]],
                       "failures": failures}
        else:
            summary = summarize_step1(records, seeds)
    else:
        records = [row for rep in reps for row in step2_rep(rep)]
        summary = {"n": len(records)} if dev else summarize_step2(records)
    summary["seconds"] = perf_counter() - start
    _write_json(out / "records.json", records)
    _write_json(out / "summary.json", summary)
    return out
