#!/usr/bin/env python3
"""Run the registered inner-fold causal-phase L0 diagnostic."""

import argparse
import fcntl
import hashlib
import json
import math
import os
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from tempfile import NamedTemporaryFile
from time import perf_counter

from embryo4d.baselines.base import build_b2_test_inputs
from embryo4d.baselines.l0_causal import L0CausalGenerator
from embryo4d.eval.harness_m2 import (
    STAGES_MIN,
    GeneratorSpec,
    evaluate,
    load_harness_data,
    m1_baseline_specs,
)
from embryo4d.manifest import get_git_info, sha256_file

REPO_ROOT = Path(__file__).resolve().parents[1]
TIMING_FOLD = 3
FOLD_ORDER = (TIMING_FOLD, 0, 1, 2, *range(4, 17))
TIMING_LIMIT_SECONDS = 3600
WINDOWS = ((10, 20), (10, 40), (50, 90), (100, 200))
DIAGNOSTIC_GENERATORS = ("R", "L0", "L0_causal")
ALL_GENERATORS = (*DIAGNOSTIC_GENERATORS, "c60")
SECONDARY_METRICS = (
    "p3_full_macro", "coverage_90_macro", "width_90_um_macro",
    "overlap_lt_p01_real_macro", "envelope_oob_macro", "p1_delta_vs_R_macro",
)
SCORED_STATEMENT = (
    "51 个内部验证单元的真值因 L0_causal 又被评分一次。c60 沿用 T7 的封存行。不用于选型，不改判定。"
)


def _row_key(row):
    return row["fold_id"], row["embryo"], row["generator"]


def validate_row_keys(rows, fold, embryos):
    expected = {(fold, embryo, gen) for embryo in embryos for gen in DIAGNOSTIC_GENERATORS}
    actual = [_row_key(row) for row in rows]
    if len(actual) != 9 or len(expected) != 9 or set(actual) != expected:
        raise ValueError(f"fold {fold}: unexpected or duplicate row keys: {actual!r}; expected {sorted(expected)!r}")


def _missing(value):
    return value is None or (isinstance(value, float) and math.isnan(value))


def _compare_values(expected, actual, path):
    if isinstance(expected, dict) and isinstance(actual, dict):
        expected = {str(key): value for key, value in expected.items()}
        actual = {str(key): value for key, value in actual.items()}
        if expected.keys() != actual.keys():
            raise ValueError(
                f"{path}: missing fields {sorted(expected.keys() - actual.keys())!r}, "
                f"extra fields {sorted(actual.keys() - expected.keys())!r}"
            )
        for key in expected:
            _compare_values(expected[key], actual[key], f"{path}.{key}")
        return
    if isinstance(expected, (list, tuple)) and isinstance(actual, (list, tuple)):
        if len(expected) != len(actual):
            raise ValueError(f"{path}: sequence lengths differ")
        for index, (a, b) in enumerate(zip(expected, actual, strict=True)):
            _compare_values(a, b, f"{path}[{index}]")
        return
    if _missing(expected) and _missing(actual):
        return
    if isinstance(expected, bool) != isinstance(actual, bool) or expected != actual:
        raise ValueError(f"{path}: expected {expected!r}, got {actual!r}")


def compare_t7_row(frozen, current):
    _compare_values(
        {key: value for key, value in frozen.items() if key != "seed_block"},
        {key: value for key, value in current.items() if key != "p3_local_by_stage"},
        f"T7 fold/embryo/generator {_row_key(current)!r}",
    )


def _check_birth_sources(data, unit):
    n_keys = n_unmatched = 0
    max_abs_diff = 0.0
    for embryo in unit["eval_embryos"]:
        traj, cells, events, frames = [
            table.loc[table["embryo"] == embryo]
            for table in (data.traj_df, data.cells_df, data.events_df, data.eval_frames_df)
        ]
        eval_frames = [(int(r.stage_min), int(r.frame), float(r.t_min)) for r in frames.itertuples(index=False)]
        inputs = build_b2_test_inputs(embryo, traj, cells, events, eval_frames, frame="centered")
        queried = {cell for _, _, _, active in inputs.eval_schedule for cell in active} - inputs.t0_state.keys()
        divisions = defaultdict(list)
        for event in events.itertuples(index=False):
            for daughter in {event.daughter_1, event.daughter_2}:
                divisions[(event.mother, daughter)].append(float(event.t_div_min))
        n_keys += len(queried)
        for cell in sorted(queried):
            lifespan = inputs.cell_lifespans[cell]
            matched = divisions[(lifespan["mother"], cell)]
            if len(matched) != 1:
                n_unmatched += 1
                continue
            diff = abs(lifespan["birth_t_min"] - matched[0])
            max_abs_diff = max(max_abs_diff, diff if math.isfinite(diff) else math.inf)
    check = {"n_keys": n_keys, "n_unmatched": n_unmatched, "max_abs_diff": max_abs_diff}
    if n_keys <= 0 or n_unmatched != 0 or max_abs_diff != 0.0:
        raise ValueError(f"fold {unit['fold_id']}: birth-source check failed: {check}")
    return check


def score_fold(data, fold, frozen):
    l0 = next(spec for spec in m1_baseline_specs() if spec.name == "L0")
    audit = []
    causal = GeneratorSpec(
        "L0_causal", L0CausalGenerator, {"deterministic_mean": False, "audit": audit}, "B2", "B2", 0, l0.M,
    )
    result = evaluate([l0, causal], "inner", "centered", data, folds=[fold], max_workers=1)
    evaluated, = result["units"]
    unit = {
        "fold_id": evaluated["fold_id"],
        "train_embryos": evaluated["train_embryos"],
        "eval_embryos": evaluated["eval_embryos"],
        "outer_test_embryo": evaluated["audit"]["outer_test_embryo"],
    }
    if unit != frozen["unit"]:
        raise ValueError(f"fold {fold}: split differs from T7: {unit!r} vs {frozen['unit']!r}")
    embryos = unit["eval_embryos"]
    rows = result["inner"]["rows"]
    validate_row_keys(rows, fold, embryos)

    if [entry["event"] for entry in audit] != ["fit", "sample", "sample", "sample"]:
        raise ValueError(f"fold {fold}: unexpected fit/sample audit: {audit!r}")
    fit, *samples = audit
    if (len(unit["train_embryos"]) != 13 or sorted(fit["train_embryos"]) != sorted(unit["train_embryos"])
            or [sample["embryo"] for sample in samples] != embryos):
        raise ValueError(f"fold {fold}: split differs from generator audit: {audit!r}")

    reference = {}
    for row in frozen["rows"]:
        if row["seed_block"] == 1 and row["generator"] in ("R", "L0"):
            key = _row_key(row)
            if key in reference:
                raise ValueError(f"fold {fold}: duplicate T7 reference row: {key!r}")
            reference[key] = row
    for row in rows:
        embryo, generator = row["embryo"], row["generator"]
        stages = evaluated["per_embryo"][embryo][generator]["p3_local_by_stage"]
        if stages.keys() != set(STAGES_MIN):
            raise ValueError(f"fold {fold}, {embryo}, {generator}: unexpected P3 stage keys: {sorted(stages)}")
        row["p3_local_by_stage"] = stages
        if generator in ("R", "L0"):
            compare_t7_row(reference[_row_key(row)], row)

    return {
        "unit": unit, "split_kind": "inner", "rows": rows,
        "t0_birth": fit["t0_birth"], "t0_birth_info": fit["t0_birth_info"],
        "queries": {
            sample["embryo"]: {key: sample[key] for key in ("n_queries", "n_t0_queries")}
            for sample in samples
        },
        "birth_check": _check_birth_sources(data, unit),
    }


def _finite(value):
    return value is not None and math.isfinite(value)


def unit_window(stages_by_gen, lo, hi):
    stages = [stage for stage in STAGES_MIN if lo <= stage <= hi]
    valid = [stage for stage in stages if all(_finite(stages_by_gen[gen][stage]) for gen in DIAGNOSTIC_GENERATORS)]
    if not valid:
        return None, len(stages)
    scores = {gen: mean(stages_by_gen[gen][stage] for stage in valid) for gen in DIAGNOSTIC_GENERATORS}
    return scores, len(stages) - len(valid)


def summarize_windows(units):
    windows = []
    for lo, hi in WINDOWS:
        unit_results = [unit_window(unit, lo, hi) for unit in units]
        scores = [score for score, _ in unit_results if score is not None]
        p3 = {gen: mean(score[gen] for score in scores) if scores else None for gen in DIAGNOSTIC_GENERATORS}
        windows.append({
            "lo_min": lo, "hi_min": hi, **{f"p3_{gen}": value for gen, value in p3.items()},
            "phase_rule_delta": p3["L0_causal"] - p3["L0"] if scores else None,
            "n_units": len(scores), "n_missing_units": len(units) - len(scores),
            "n_skipped_stages": sum(skipped for _, skipped in unit_results),
        })
    return windows


def _local_metrics(units):
    values = {f"p3_{gen}": mean(unit[f"p3_{gen}"] for unit in units) for gen in ALL_GENERATORS}
    return {
        **values,
        "phase_rule_delta": values["p3_L0_causal"] - values["p3_L0"],
        "c60_minus_L0_causal": values["p3_c60"] - values["p3_L0_causal"],
    }


def summarize(folds, frozen_folds):
    units, stage_units = [], []
    by_fold, by_embryo = defaultdict(list), defaultdict(list)
    for fold, record in sorted(folds.items()):
        by_row = {_row_key(row): row for row in record["rows"]}
        c60 = {}
        for row in frozen_folds[fold]["rows"]:
            if row["generator"] == "c60":
                key = (row["fold_id"], row["embryo"], row["seed_block"])
                if key in c60:
                    raise ValueError(f"duplicate frozen c60 row: {key!r}")
                c60[key] = row
        for embryo, queries in sorted(record["queries"].items()):
            rows = {gen: by_row[fold, embryo, gen] for gen in DIAGNOSTIC_GENERATORS}
            block1, block2 = (c60[fold, embryo, block] for block in (1, 2))
            c60_average = {
                metric: mean((block1[metric], block2[metric]))
                for metric in ("p3_local_macro", *SECONDARY_METRICS)
            }
            combined_rows = {**rows, "c60": c60_average}
            local = {f"p3_{gen}": row["p3_local_macro"] for gen, row in combined_rows.items()}
            unit = {
                "fold_id": fold, "embryo": embryo, **queries, **local,
                "p3_c60_block1": block1["p3_local_macro"], "p3_c60_block2": block2["p3_local_macro"],
                "c60_minus_L0_causal": local["p3_c60"] - local["p3_L0_causal"],
                "secondary": {
                    metric: {gen: row[metric] for gen, row in combined_rows.items()}
                    for metric in SECONDARY_METRICS
                },
            }
            units.append(unit)
            by_fold[fold].append(unit)
            by_embryo[embryo].append(unit)
            stage_units.append({
                gen: {int(stage): value for stage, value in row["p3_local_by_stage"].items()}
                for gen, row in rows.items()
            })

    overall = _local_metrics(units)
    return {
        **overall,
        "c60_minus_L0": overall["p3_c60"] - overall["p3_L0"],
        **{
            f"c60_minus_L0_causal_block{block}": (
                mean(unit[f"p3_c60_block{block}"] for unit in units) - overall["p3_L0_causal"]
            )
            for block in (1, 2)
        },
        "n_units_c60_lower": sum(unit["p3_c60"] < unit["p3_L0_causal"] for unit in units),
        "n_folds_c60_lower": sum(
            mean(unit["p3_c60"] for unit in group) < mean(unit["p3_L0_causal"] for unit in group)
            for group in by_fold.values()
        ),
        **{key: sum(unit[key] for unit in units) for key in ("n_queries", "n_t0_queries")},
        "secondary": {
            metric: {gen: mean(unit["secondary"][metric][gen] for unit in units) for gen in ALL_GENERATORS}
            for metric in SECONDARY_METRICS
        },
        "by_embryo": [
            {"embryo": embryo, "n": len(group), **_local_metrics(group)}
            for embryo, group in sorted(by_embryo.items())
        ],
        "windows": summarize_windows(stage_units),
        "units": units,
    }


def _validate_summary(summary):
    if len(summary["units"]) != 51 or len(summary["by_embryo"]) != 17:
        raise ValueError("summary does not contain 51 units across 17 embryos")
    checks = [
        ("p3_L0", summary["p3_L0"], 0.54334056, 1e-8),
        ("p3_c60", summary["p3_c60"], 0.54679620, 1e-8),
        ("c60_minus_L0", summary["c60_minus_L0"], 0.0034556378, 1e-9),
        ("delta identity", summary["phase_rule_delta"] + summary["c60_minus_L0_causal"],
         summary["c60_minus_L0"], 1e-12),
        ("p3_R at 4 decimals", round(summary["p3_R"], 4), 0.4958, 0.0),
    ]
    for name, actual, expected, tolerance in checks:
        if not math.isclose(actual, expected, abs_tol=tolerance, rel_tol=0.0):
            raise ValueError(f"summary {name}: expected {expected!r} ± {tolerance}, got {actual!r}")


def _table(headers, rows):
    def line(cells):
        return "| " + " | ".join(cells) + " |"

    return [line(headers), line(["---"] * len(headers)), *(line(row) for row in rows)]


def _display(value):
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.6f}"
    return str(value)


def render_summary(summary):
    c60 = summary["p3_c60"]
    residual = summary["c60_minus_L0_causal"]
    if residual == 0:
        comparison = f"c60 的局部 P3（{c60:.6f}）等于这个查表。T7 判定不变。"
    else:
        direction = "大于" if residual > 0 else "小于"
        comparison = f"c60 的局部 P3（{c60:.6f}）{direction}这个查表：c60 − L0_causal = {residual:+.6f}。T7 判定不变。"
    lines = [
        "描述性诊断：因果相位版 L0。不改 T7 判定，不用于选型。",
        f"把 L0 的相位规则换成 c60 锚点的规则后，查表的局部 P3 由 {summary['p3_L0']:.6f} "
        f"变为 {summary['p3_L0_causal']:.6f}（变化 {summary['phase_rule_delta']:+.6f}；P3 越小越好）。",
        comparison,
        SCORED_STATEMENT,
        "", "## 总表", "",
    ]
    lines += _table(("指标", "值"), [
        (key, _display(value)) for key, value in summary.items() if isinstance(value, (int, float))
    ])
    lines += ["", "## 其他指标的单元平均", ""]
    lines += _table(("指标", *ALL_GENERATORS), [
        (metric, *(_display(values[gen]) for gen in ALL_GENERATORS))
        for metric, values in summary["secondary"].items()
    ])
    lines += ["", "## 逐胚胎局部 P3", ""]
    lines += _table(("胚胎", "n", *ALL_GENERATORS, "L0_causal − L0", "c60 − L0_causal"), [
        tuple(_display(row[key]) for key in (
            "embryo", "n", *(f"p3_{gen}" for gen in ALL_GENERATORS), "phase_rule_delta", "c60_minus_L0_causal",
        ))
        for row in summary["by_embryo"]
    ])
    lines += ["", "## 分时间窗局部 P3", ""]
    lines += _table(("分钟", *DIAGNOSTIC_GENERATORS, "L0_causal − L0", "参与单元", "缺失单元", "跳过阶段"), [
        (f"{row['lo_min']}–{row['hi_min']}", *(_display(row[key]) for key in (
            *(f"p3_{gen}" for gen in DIAGNOSTIC_GENERATORS),
            "phase_rule_delta", "n_units", "n_missing_units", "n_skipped_stages",
        )))
        for row in summary["windows"]
    ])
    return "\n".join(lines) + "\n"


def _json_value(value):
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_value(item) for item in value]
    if isinstance(value, float) and math.isnan(value):
        return None
    return value


def _write_json(path, record):
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", prefix=f".{path.name}.", suffix=".tmp", dir=path.parent, delete=False,
    ) as stream:
        tmp = Path(stream.name)
        try:
            json.dump(_json_value(record), stream, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def _gate_snapshot(directory):
    records, hashes = {}, {}
    for fold in FOLD_ORDER:
        path = directory / f"fold_{fold}.json"
        contents = path.read_bytes()
        hashes[path.name] = hashlib.sha256(contents).hexdigest()
        records[fold] = json.loads(contents)
    return records, hashes


def _clean_head():
    info = get_git_info(REPO_ROOT)
    if info["dirty"] is not False or not info["commit"]:
        raise ValueError("diagnostic requires a clean Git working tree and a known HEAD")
    return info["commit"]


def _now():
    return datetime.now(timezone.utc).isoformat()


def _write_manifest(directory, manifest):
    if manifest["status"] == "completed":
        manifest["scoring_statement"] = SCORED_STATEMENT
    else:
        manifest["scoring_statement"] = f"已评分 {3 * len(manifest['outputs'])} 个内部验证单元（共 51 个）。"
    _write_json(directory / "manifest.json", manifest)


def _resume(directory, gate_dir, argv):
    with (directory / ".resume.lock").open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        if manifest["status"] != "paused_after_timing":
            raise ValueError(f"resume requires paused_after_timing, found {manifest['status']!r}")
        if _clean_head() != manifest["head"] or manifest["dirty"] is not False:
            raise ValueError("resume HEAD or clean state differs from the manifest")
        frozen, hashes = _gate_snapshot(gate_dir)
        if hashes != manifest["inputs"]:
            raise ValueError("resume input sha256 differs from the manifest")
        expected = {f"fold_{TIMING_FOLD}.json"}
        if {p.name for p in directory.glob("fold_*.json")} != expected or set(manifest["outputs"]) != expected:
            raise ValueError("resume fold files and manifest must contain exactly fold_3.json")
        name, = expected
        if sha256_file(directory / name) != manifest["outputs"][name]:
            raise ValueError(f"resume output sha256 differs from the manifest: {name}")
        timing_result = json.loads((directory / name).read_text(encoding="utf-8"))
        manifest.update(status="running", end=None, resume_argv=argv)
        _write_manifest(directory, manifest)
    return manifest, frozen, {TIMING_FOLD: timing_result}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gate-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    command_args = [sys.argv[0], *(sys.argv[1:] if argv is None else argv)]
    directory = args.output_dir
    if args.resume:
        manifest, frozen, results = _resume(directory, args.gate_dir, command_args)
        folds = FOLD_ORDER[1:]
    else:
        head = _clean_head()
        directory.mkdir(parents=True, exist_ok=False)
        (directory / ".resume.lock").touch(exist_ok=False)
        frozen, hashes = _gate_snapshot(args.gate_dir)
        manifest = {
            "head": head, "dirty": False, "start": _now(), "end": None, "argv": command_args,
            "status": "running", "inputs": hashes, "outputs": {}, "timing": None,
        }
        _write_manifest(directory, manifest)
        results, folds = {}, FOLD_ORDER

    data = load_harness_data(None)
    for fold in folds:
        started = perf_counter()
        result = score_fold(data, fold, frozen[fold])
        seconds = perf_counter() - started
        result["seconds"] = seconds
        path = directory / f"fold_{fold}.json"
        _write_json(path, result)
        manifest["outputs"][path.name] = sha256_file(path)
        results[fold] = result

        if fold == TIMING_FOLD:
            estimate = seconds * len(FOLD_ORDER)
            manifest["timing"] = {"fold_id": fold, "seconds": seconds, "estimated_seconds": estimate}
            print(f"fold {fold}: {seconds:.3f} s; estimated total: {estimate:.3f} s", flush=True)
            if estimate > TIMING_LIMIT_SECONDS:
                manifest.update(status="paused_after_timing", end=_now())
                _write_manifest(directory, manifest)
                return 3
        _write_manifest(directory, manifest)
        print(f"fold {fold} saved ({seconds:.3f} s)", flush=True)

    summary = summarize(results, frozen)
    _validate_summary(summary)
    markdown = render_summary(summary)
    _write_json(directory / "summary.json", summary)
    (directory / "summary.md").write_text(markdown, encoding="utf-8")
    manifest.update(status="completed", end=_now())
    _write_manifest(directory, manifest)
    return 0


if __name__ == "__main__":
    sys.exit(main())
