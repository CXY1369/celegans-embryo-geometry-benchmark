"""Run the four registered seed blocks of the M2 combined lookup probe."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
import json
import math
from pathlib import Path
import signal
from statistics import stdev
import sys
from time import perf_counter

import numpy as np

from embryo4d.baselines.l0_causal import L0CausalGenerator
from embryo4d.baselines.l0_corr import (
    DIRECTION_MIN_NORM,
    KERNEL_JITTER,
    L0CorrGenerator,
    _kernel,
    lookup_query,
    query_share,
)
from embryo4d.baselines.l0_mix import L0MixGenerator
from embryo4d.eval.constants import P3_KNN_K, STAGES_MIN
from embryo4d.eval.cv_inner import cv_units
from embryo4d.eval.harness_m2 import GeneratorSpec, evaluate, m1_baseline_specs
from embryo4d.eval.metrics import build_training_knn_graph
from embryo4d.eval.runner import _compute_train_stage_means_and_vars, _extract_true_stage_positions
from embryo4d.manifest import get_git_info, sha256_file

if __package__:
    from . import run_m2_l0_corr_probe as corr_probe
else:
    import run_m2_l0_corr_probe as corr_probe

REPO_ROOT = Path(__file__).resolve().parents[1]
BLOCKS = (2, 3, 7, 8)
OLD_BLOCKS = (2, 3)
OLD_RUN = REPO_ROOT / "runs/after_m2_l0_corr_probe/20261208T064328Z"
CONTROL = "L0_corr"
PRIMARY = "L0_joint"
NEW_ARMS = {"L0_mix": "mix", "L0_joint": "joint"}
RUN_LIMIT_SECONDS = 7200

FROZEN_NAMES = ("R", "L0", "L0_causal", CONTROL, "L0_lin")
FIT_NAMES = (CONTROL, "L0_lin", *NEW_ARMS)
ABSOLUTE_NAMES = ("R", "L0_causal", *FIT_NAMES)
METRICS = corr_probe.METRICS
WINDOWS = corr_probe.WINDOWS


def _specs(block, audits):
    l0 = replace(next(spec for spec in m1_baseline_specs() if spec.name == "L0"), M=16, seed_index=block)
    specs = [
        l0,
        GeneratorSpec("L0_causal", L0CausalGenerator, {"deterministic_mean": False}, "B2", "B2", block, 16),
        *(
            GeneratorSpec(name, L0CorrGenerator, {
                "structure": structure, "inflate": False, "audit": audits[name],
            }, "B2", "B2", block, 16)
            for name, structure in ((CONTROL, "kernel"), ("L0_lin", "linear"))
        ),
        *(
            GeneratorSpec(name, L0MixGenerator, {"mode": mode, "audit": audits[name]}, "B2", "B2", block, 16)
            for name, mode in NEW_ARMS.items()
        ),
    ]
    assert all(spec.seed_index == block and spec.M == 16 for spec in specs)
    return specs


def _index_rows(rows, label):
    index = {}
    for row in rows:
        key = (row["fold_id"], row["embryo"], row["generator"])
        if key in index:
            raise ValueError(f"{label} {key} at rows: duplicate key")
        index[key] = row
    return index


def _require_keys(actual, expected, label):
    missing = expected - actual
    if missing:
        raise ValueError(f"{label} {min(missing)} at rows: missing key")
    extra = actual - expected
    if extra:
        raise ValueError(f"{label} {min(extra)} at rows: unexpected key")


def _validate_rows(rows, units, block):
    label = f"block {block}"
    expected = {
        (unit["fold_id"], embryo, name)
        for unit in units for embryo in unit["eval_embryos"] for name in (*FROZEN_NAMES, *NEW_ARMS)
    }
    actual = _index_rows(rows, label)
    _require_keys(actual.keys(), expected, label)


def _first_difference(old, new, path=""):
    if isinstance(old, dict) and isinstance(new, dict):
        for key, value in old.items():
            child = f"{path}.{key}" if path else key
            if key not in new:
                return child
            difference = _first_difference(value, new[key], child)
            if difference is not None:
                return difference
        return None
    if isinstance(old, list) and isinstance(new, list) and len(old) == len(new):
        for index, (left, right) in enumerate(zip(old, new, strict=True)):
            difference = _first_difference(left, right, f"{path}[{index}]")
            if difference is not None:
                return difference
        return None
    if old == new:
        return None
    return path or "row"


def check_against_old_run(rows, block):
    if block not in OLD_BLOCKS:
        raise ValueError(f"block {block} has no frozen scoring rows")
    old = json.loads((OLD_RUN / f"block_{block}.json").read_text(encoding="utf-8"))["rows"]
    new = corr_probe._json_value(rows)
    label = f"block {block}"
    old_index, new_index = (
        _index_rows((row for row in values if row["generator"] in FROZEN_NAMES), f"{label} {source}")
        for values, source in ((old, "frozen"), (new, "current"))
    )
    _require_keys(new_index.keys(), old_index.keys(), label)
    for key in sorted(old_index):
        difference = _first_difference(old_index[key], new_index[key])
        if difference is not None:
            raise ValueError(f"{label} {key} at {difference}: frozen scoring row differs")


def _fit_records(audits, units):
    fits = {unit["cv_fold"]: {} for unit in units}
    for name, events in audits.items():
        event_name = "mix_fit" if name in NEW_ARMS else "corr_fit"
        indices = [i for i, event in enumerate(events) if event["event"] == event_name]
        if len(indices) != len(units):
            raise ValueError(f"{name} emitted {len(indices)} fits for {len(units)} folds")
        for i, unit in zip(indices, units, strict=True):
            parent = events[i - 1]
            if i == 0 or parent["event"] != "fit" or parent["train_embryos"] != sorted(unit["train_embryos"]):
                raise ValueError(f"{name} audit does not match fold {unit['cv_fold']}")
            fits[unit["cv_fold"]][name] = events[i]
    return fits


def _validate_params(fits, first, frozen, block):
    def require_equal(left, right, fold, field):
        if corr_probe._json_value(left) != corr_probe._json_value(right):
            raise ValueError(f"block {block} fold {fold} at {field}: fit parameters differ")

    for fold, arms in fits.items():
        for name in FIT_NAMES:
            field = "mix_params" if name in NEW_ARMS else "corr_params"
            require_equal(first[fold][name][field], arms[name][field], fold, f"{name}.{field} across blocks")
        for name in (CONTROL, "L0_lin"):
            require_equal(frozen[str(fold)]["fits"][name]["corr_params"],
                          arms[name]["corr_params"], fold, f"{name}.corr_params against frozen")
        a, b = (arms[name]["corr_params"] for name in (CONTROL, "L0_lin"))
        for name in NEW_ARMS:
            require_equal({"a": a["share"], "ell": a["ell"], "b": b["share"]},
                          arms[name]["base"], fold, f"{name}.base")


def _delta_stats(pairs, delta):
    stats = corr_probe.paired_deltas({
        block: {embryo: delta(*pair) for embryo, pair in block_pairs.items()}
        for block, block_pairs in pairs.items()
    })
    by_embryo, by_block = stats["by_embryo"], stats["by_block"]
    stats["standard_error"] = (
        stdev(by_embryo.values()) / math.sqrt(len(by_embryo))
        if len(by_embryo) >= 2 and stats["mean"] is not None else None
    )
    stats["old_block_mean"] = corr_probe._mean_if_complete(by_block[block] for block in OLD_BLOCKS)
    stats["new_block_mean"] = corr_probe._mean_if_complete(by_block[block] for block in BLOCKS if block not in OLD_BLOCKS)
    return stats


def summarize_arm(rows_by_block, name, control_name):
    pairs = {}
    for block, rows in rows_by_block.items():
        index = {(row["embryo"], row["generator"]): row for row in rows}
        pairs[block] = {
            embryo: (index[embryo, name], control)
            for (embryo, generator), control in index.items() if generator == control_name
        }
    return {
        "control": control_name,
        "metrics": {
            metric: _delta_stats(pairs, lambda arm, control: corr_probe._row_delta(arm, control, metric))
            for metric in METRICS
        },
        "windows": {
            f"{lo}-{hi}": _delta_stats(pairs, lambda arm, control: corr_probe._window_delta(arm, control, lo, hi))
            for lo, hi in WINDOWS
        },
    }


def verdict(arm):
    primary = arm["metrics"]["p3_local_macro"]
    delta = primary["mean"]
    if not corr_probe._finite(delta):
        raise ValueError("missing local P3 delta for the primary arm")
    if delta > -0.001:
        return "fail"
    full = arm["metrics"]["p3_full_macro"]["mean"]
    early = arm["windows"]["10-40"]["mean"]
    negative_blocks = sum(corr_probe._finite(v) and v < 0 for v in primary["by_block"].values())
    if (
        delta <= -0.003 and primary["n_lower"] >= 10 and negative_blocks >= 3
        and corr_probe._finite(full) and full <= 0.003 and corr_probe._finite(early) and early <= 0.005
    ):
        return "pass"
    return "middle"


def _injection_by_query(gen, inputs, edges_by_frame, params):
    inputs = gen.causal_inputs(inputs)
    for stage, frame, time, _ in inputs.eval_schedule:
        edges = edges_by_frame[frame]
        alpha = query_share(params["alpha"], stage, time)
        beta = query_share(params["beta"], stage, time)
        known = [(a, b) for a, b in edges if a in gen.cell_mu and b in gen.cell_mu]
        directions = {}
        if beta:
            for cell in sorted({cell for pair in known for cell in pair}):
                mu, _ = lookup_query(gen, inputs, time, cell)
                norm = np.linalg.norm(mu)
                if norm >= DIRECTION_MIN_NORM:
                    directions[cell] = mu / norm
        kernel = alpha * math.fsum(
            _kernel(np.linalg.norm(gen.cell_mu[a][5] - gen.cell_mu[b][5]), params["ell"])
            for a, b in known
        ) / (1 + KERNEL_JITTER) if alpha else 0.0
        linear = beta * math.fsum(float(directions[a] @ directions[b]) for a, b in known
                                  if a in directions and b in directions)
        yield stage, len(edges), len(edges) - len(known), kernel + linear


def _fold_diagnostics(data, unit, fits):
    train = sorted(unit["train_embryos"])
    positions = _extract_true_stage_positions(
        data.traj_df.loc[data.traj_df["embryo"].isin(train)],
        data.eval_frames_df.loc[data.eval_frames_df["embryo"].isin(train)],
    )
    means, _ = _compute_train_stage_means_and_vars(train, positions, frame="centered")
    lookup = L0CausalGenerator()
    lookup.fit(corr_probe.fold_tables(data, unit), {}, mode="B2", frame="centered")
    queries = Counter({"n_ge_5": 0, "n_lt_5": 0, "unseen": 0})
    observations = {name: {stage: [] for stage in STAGES_MIN} for name in NEW_ARMS}
    for embryo in unit["eval_embryos"]:
        frames = data.eval_frames_df.loc[data.eval_frames_df["embryo"] == embryo]
        inputs = corr_probe._metadata_inputs(data, embryo, frames)
        edges = {}
        for stage, frame, _, active in inputs.eval_schedule:
            edges[frame] = build_training_knn_graph(means[stage], list(active), k=P3_KNN_K)
            for cell in active:
                count = lookup.cell_n.get(cell, 0)
                queries["n_ge_5" if count >= 5 else "n_lt_5" if count >= 1 else "unseen"] += 1
        for name, stages in observations.items():
            for stage, n_edges, n_unseen, injected in _injection_by_query(lookup, inputs, edges, fits[name]["mix_params"]):
                stages[stage].append((n_edges, n_unseen, injected))

    injection = {}
    for name, stages in observations.items():
        injection[name] = {}
        for stage, records in stages.items():
            n_edges = sum(count for count, _, _ in records)
            n_unseen = sum(count for _, count, _ in records)
            injection[name][stage] = {
                "n_edges": n_edges, "n_unseen": n_unseen,
                "mean_injected": math.fsum(value for _, _, value in records) / n_edges if n_edges else None,
            }
    return {
        "fold_id": unit["fold_id"], "training_embryos": train, "held_out_embryos": unit["eval_embryos"],
        "R_samples": len(train), "fits": fits, "injection": injection, "query_counts": dict(queries),
    }


def summarize(rows_by_block, data, units, fits):
    comparisons = {name: summarize_arm(rows_by_block, name, CONTROL) for name in ("L0_lin", *NEW_ARMS)}
    primary = comparisons[PRIMARY]
    decision = verdict(primary)
    delta = primary["metrics"]["p3_local_macro"]["mean"]
    absolute = {name: {} for name in ABSOLUTE_NAMES}
    for name in absolute:
        rows = [row for block in BLOCKS for row in rows_by_block[block] if row["generator"] == name]
        for metric in METRICS:
            absolute[name][metric] = corr_probe._mean_if_complete(row[metric] for row in rows)
    return {
        "verdict": decision, "arms": comparisons,
        "primary_margins": {"delta_minus_pass_threshold": delta - (-0.003), "delta_minus_fail_threshold": delta - (-0.001)},
        "kernel_vs_causal": summarize_arm(rows_by_block, CONTROL, "L0_causal"),
        "absolute": absolute,
        "folds": {u["cv_fold"]: _fold_diagnostics(data, u, fits[u["cv_fold"]]) for u in units},
    }


def render_summary(summary):
    fmt, table = corr_probe._fmt, corr_probe._table
    lines = ["# 组合臂探针", "", summary["verdict"], "", "## 绝对值", "",
             "R 每折为 8 或 9 个样本。其他臂每块为 16 个样本。", ""]
    lines.extend(table(("臂", *METRICS), (
        (name, *(fmt(values[m]) for m in METRICS)) for name, values in summary["absolute"].items()
    )))
    comparisons = {**summary["arms"], CONTROL: summary["kernel_vs_causal"]}
    for name, arm in comparisons.items():
        lines.extend([f"## {name} − {arm['control']}", ""])
        details = {**arm["metrics"], **{f"局部 P3 {label} min": stats for label, stats in arm["windows"].items()}}
        lines.extend(table(("指标", "均差", "下降胚胎数", *(f"块 {b}" for b in BLOCKS),
                            "旧块均差", "新块均差", "胚胎标准误"), (
            (metric, fmt(stats["mean"]), stats["n_lower"], *(fmt(stats["by_block"][b]) for b in BLOCKS),
             fmt(stats["old_block_mean"]), fmt(stats["new_block_mean"]), fmt(stats["standard_error"]))
            for metric, stats in details.items()
        )))
        local = arm["metrics"]["p3_local_macro"]
        lines.extend(table(("胚胎", "局部 P3 均差"), (
            (embryo, fmt(value)) for embryo, value in local["by_embryo"].items()
        )))
    margins = summary["primary_margins"]
    lines.extend(["## 主臂距两条界线的余量", "",
                  f"均差减去 −0.003 为 {fmt(margins['delta_minus_pass_threshold'])}，"
                  f"减去 −0.001 为 {fmt(margins['delta_minus_fail_threshold'])}。", ""])
    for fold, record in summary["folds"].items():
        lines.extend([f"## 折 {fold} 的拟合与评分边诊断", ""])
        lines.extend(table(("查询类别", "查询数"), record["query_counts"].items()))
        for name in NEW_ARMS:
            fit = record["fits"][name]
            diag = fit["diagnostics"]
            lines.extend([f"### {name}", "",
                          f"核长 {fmt(fit['mix_params']['ell'])} µm，纯核损失 {fmt(diag['kernel_only_loss'])}，"
                          f"拟合损失 {fmt(diag['total_loss'])}。", ""])
            if name == "L0_mix":
                lines.extend([f"选中的 λ 为 {diag['lambda']:.2f}。", ""])
                lines.extend(table(("λ", "损失"), (
                    (f"{i / 20:.2f}", fmt(loss)) for i, loss in enumerate(diag["loss_by_lambda"])
                )))
            lines.extend(table(("分钟", "α", "β", "损失", "近对损失", "远对损失", "对数", "近对数",
                                "近对经验", "近对模型", "相邻格点损失差", "评分边数", "未见边数", "平均注入相关"),
                               _stage_rows(diag, record["injection"][name])))
            for stage, reason in diag["skipped_stages"].items():
                lines.extend([f"{stage} 分钟跳过。{reason}。", ""])
            lines.extend([f"12 细胞规则涉及阶段 {', '.join(map(str, diag['beta_forced_zero'])) or '无'}。", ""])
    return "\n".join(lines)


def _stage_rows(diagnostics, injection):
    fmt = corr_probe._fmt
    for stage, values in diagnostics["stages"].items():
        near_fit = values["near_fit"] or {}
        edges = injection[stage]
        yield (
            stage, fmt(values["alpha"]), fmt(values["beta"]), fmt(values["loss"]),
            fmt(values["loss_near"]), fmt(values["loss_far"]), values["n_pairs"], values["n_near"],
            fmt(near_fit.get("empirical")), fmt(near_fit.get("model")), fmt(values.get("neighbor_gap")),
            edges["n_edges"], edges["n_unseen"], fmt(edges["mean_injected"]),
        )


def _timeout(signum, frame):
    raise TimeoutError(f"probe exceeded {RUN_LIMIT_SECONDS} seconds")


def main(argv=None):
    args_in = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(args_in)
    started = perf_counter()
    start_utc = corr_probe._now()
    info = get_git_info(REPO_ROOT)
    if info["dirty"] is not False or not info["commit"]:
        raise ValueError("probe requires a clean Git working tree and known HEAD")
    directory = args.output_dir
    directory.mkdir(parents=True, exist_ok=False)
    manifest_path = directory / "manifest.json"
    manifest = {
        "commit": info["commit"], "clean_worktree": True, "started_utc": start_utc, "status": "running",
        "command": [sys.executable, sys.argv[0], *args_in], "input_sha256": {}, "outputs": {}, "block_seconds": {},
    }
    corr_probe._write_json(manifest_path, manifest)
    previous_handler = signal.signal(signal.SIGALRM, _timeout)
    try:
        time_left = RUN_LIMIT_SECONDS - (perf_counter() - started)
        if time_left <= 0:
            _timeout(None, None)
        signal.setitimer(signal.ITIMER_REAL, time_left)
        units = cv_units()
        data = corr_probe.load_probe_data(units)
        manifest["input_sha256"] = {str(path.resolve()): sha256_file(path) for path in data.input_paths}
        frozen = json.loads((OLD_RUN / "summary.json").read_text(encoding="utf-8"))["folds"]
        rows_by_block, fits_by_block = {}, {}
        for block in BLOCKS:
            print(f"Starting seed block {block}", flush=True)
            audits = {name: [] for name in FIT_NAMES}
            block_started = perf_counter()
            result = evaluate(_specs(block, audits), "cv_inner", "centered", data, units=units, max_workers=1)
            manifest["block_seconds"][block] = perf_counter() - block_started
            rows = result["cv_inner"]["rows"]
            corr_probe._write_json(directory / f"block_{block}.json", {"seed_index": block, "rows": rows})
            _validate_rows(rows, units, block)
            if block in OLD_BLOCKS:
                check_against_old_run(rows, block)
            rows_by_block[block] = rows
            fits_by_block[block] = _fit_records(audits, units)
            _validate_params(fits_by_block[block], fits_by_block[BLOCKS[0]], frozen, block)
            print(f"Seed block {block} verified in {manifest['block_seconds'][block]:.2f} s", flush=True)
        summary = summarize(rows_by_block, data, units, fits_by_block[BLOCKS[0]])
        rendered = render_summary(summary)
        corr_probe._write_json(directory / "summary.json", summary)
        corr_probe._write_atomic(directory / "summary.md", rendered)
        manifest["status"] = "completed"
    except BaseException as exc:
        signal.setitimer(signal.ITIMER_REAL, 0)
        manifest["status"] = "stopped"
        manifest["error"] = f"{type(exc).__name__}: {exc}"
        for name in ("summary.json", "summary.md"):
            (directory / name).unlink(missing_ok=True)
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous_handler)
        manifest["outputs"] = {
            path.name: sha256_file(path) for path in sorted(directory.iterdir()) if path.is_file() and path != manifest_path
        }
        manifest["finished_utc"] = corr_probe._now()
        manifest["total_seconds"] = perf_counter() - started
        corr_probe._write_json(manifest_path, manifest)
    print(f"{manifest['total_seconds']:.2f} s total", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
