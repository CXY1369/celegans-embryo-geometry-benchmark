"""Run the two registered seed blocks of the M2 correlated lookup probe."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import signal
from statistics import mean
import sys
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np

from embryo4d.baselines.base import build_b2_test_inputs, prepare_train_tables
from embryo4d.baselines.l0_causal import L0CausalGenerator
from embryo4d.baselines.l0_corr import (
    DIRECTION_MIN_NORM,
    KERNEL_JITTER,
    L0CorrGenerator,
    lookup_query,
    query_share,
)
from embryo4d.eval.constants import P3_KNN_K, STAGES_MIN
from embryo4d.eval.cv_inner import CV_I0, cv_units, validate_cv_units
from embryo4d.eval.harness_m2 import GeneratorSpec, evaluate, load_harness_data, m1_baseline_specs
from embryo4d.eval.metrics import build_training_knn_graph
from embryo4d.eval.runner import _compute_train_stage_means_and_vars, _extract_true_stage_positions
from embryo4d.manifest import get_git_info, sha256_file

REPO_ROOT = Path(__file__).resolve().parents[1]
BLOCKS = (2, 3)
ARMS = {
    "L0_corr": ("kernel", False),
    "L0_lin": ("linear", False),
    "L0_infl": ("none", True),
    "L0_corr_infl": ("kernel", True),
}
CONTROL = "L0_causal"
METRICS = (
    "p3_local_macro", "p3_full_macro", "coverage_90_macro", "width_90_um_macro",
    "overlap_lt_p01_real_macro", "envelope_oob_macro", "p1_delta_vs_R_macro",
)
WINDOWS = ((10, 20), (10, 40), (50, 90), (100, 200))
STRATUM = ("Sample07", "Sample10", "Sample15", "Sample19")
RUN_LIMIT_SECONDS = 3600


def load_probe_data(units):
    data = load_harness_data(None, allowed_embryos=CV_I0)
    validate_cv_units(units, data)
    for name in ("traj_df", "cells_df", "events_df", "eval_frames_df"):
        embryos = set(getattr(data, name)["embryo"].astype(str))
        assert embryos == set(CV_I0), f"{name} embryos differ from CV_I0: {sorted(embryos)}"
    return data


def fold_tables(data, unit):
    return prepare_train_tables(
        data.traj_df, data.cells_df, data.events_df, sorted(unit["train_embryos"]),
        frame="centered", mode="B2",
    )


def _specs(block, audits):
    l0 = replace(next(s for s in m1_baseline_specs() if s.name == "L0"), M=16, seed_index=block)
    return [
        l0,
        GeneratorSpec(CONTROL, L0CausalGenerator, {"deterministic_mean": False}, "B2", "B2", block, 16),
        *(
            GeneratorSpec(
                name, L0CorrGenerator, {"structure": structure, "inflate": inflate, "audit": audits[name]},
                "B2", "B2", block, 16,
            )
            for name, (structure, inflate) in ARMS.items()
        ),
    ]


def _validate_rows(rows, units, block):
    names = ("R", "L0", CONTROL, *ARMS)
    expected = {(u["fold_id"], embryo, name) for u in units for embryo in u["eval_embryos"] for name in names}
    keys = [(row["fold_id"], row["embryo"], row["generator"]) for row in rows]
    if len(keys) != len(expected) or set(keys) != expected:
        raise ValueError(f"block {block} has unexpected or duplicate scoring keys")


def _fit_records(audits, units):
    fits = {unit["cv_fold"]: {} for unit in units}
    for name, events in audits.items():
        indices = [i for i, event in enumerate(events) if event["event"] == "corr_fit"]
        if len(indices) != len(units):
            raise ValueError(f"{name} emitted {len(indices)} correlation fits for {len(units)} folds")
        for i, unit in zip(indices, units, strict=True):
            parent = events[i - 1]
            if i == 0 or parent["event"] != "fit" or parent["train_embryos"] != sorted(unit["train_embryos"]):
                raise ValueError(f"{name} correlation fit does not match fold {unit['cv_fold']}")
            fits[unit["cv_fold"]][name] = events[i]
    return fits


def _validate_params(fits_by_block):
    left, right = (fits_by_block[block] for block in BLOCKS)
    for fold, arms in left.items():
        for name, info in arms.items():
            if info["corr_params"] != right[fold][name]["corr_params"]:
                raise ValueError(f"{name} parameters differ across blocks in fold {fold}")
        if arms["L0_corr"]["corr_params"] != arms["L0_corr_infl"]["corr_params"]:
            raise ValueError(f"kernel parameters differ between arms in fold {fold}")
        if any(arms["L0_infl"]["corr_params"]["share"].values()):
            raise ValueError(f"variance-only arm has nonzero correlation in fold {fold}")


def _finite(value):
    return value is not None and math.isfinite(value)


def _mean_if_complete(values):
    values = list(values)
    return mean(values) if values and all(_finite(value) for value in values) else None


def paired_deltas(by_block_unit):
    """Average paired differences within each embryo, then across embryos."""
    blocks = sorted(by_block_unit)
    embryos = sorted(by_block_unit[blocks[0]])
    by_embryo = {
        embryo: _mean_if_complete(by_block_unit[block][embryo] for block in blocks)
        for embryo in embryos
    }
    return {
        "mean": _mean_if_complete(by_embryo.values()),
        "by_embryo": by_embryo,
        "n_lower": sum(value is not None and value < 0 for value in by_embryo.values()),
        "by_block": {block: _mean_if_complete(by_block_unit[block].values()) for block in blocks},
    }


def _window_delta(arm, control, lo, hi):
    arm_stages, control_stages = (row["p3_local_by_stage"] for row in (arm, control))
    joint = [
        (arm_stages.get(stage, arm_stages.get(str(stage))), control_stages.get(stage, control_stages.get(str(stage))))
        for stage in STAGES_MIN if lo <= stage <= hi
    ]
    finite = [(a, b) for a, b in joint if _finite(a) and _finite(b)]
    return mean(a for a, _ in finite) - mean(b for _, b in finite) if finite else None


def _row_delta(arm, control, metric):
    a, b = arm[metric], control[metric]
    return a - b if _finite(a) and _finite(b) else None


def summarize_arm(rows_by_block, name):
    paired = {}
    for block, rows in rows_by_block.items():
        index = {(row["embryo"], row["generator"]): row for row in rows}
        paired[block] = {
            embryo: (index[embryo, name], control)
            for (embryo, generator), control in index.items() if generator == CONTROL
        }
    return {
        "metrics": {
            metric: paired_deltas({
                block: {embryo: _row_delta(*pair, metric) for embryo, pair in pairs.items()}
                for block, pairs in paired.items()
            }) for metric in METRICS
        },
        "windows": {
            f"{lo}-{hi}": paired_deltas({
                block: {embryo: _window_delta(*pair, lo, hi) for embryo, pair in pairs.items()}
                for block, pairs in paired.items()
            }) for lo, hi in WINDOWS
        },
    }


def verdict(arm):
    primary = arm["metrics"]["p3_local_macro"]
    delta = primary["mean"]
    if not _finite(delta):
        raise ValueError("missing local P3 delta for the primary arm")
    if delta > -0.005:
        return "fail"

    full = arm["metrics"]["p3_full_macro"]["mean"]
    early = arm["windows"]["10-40"]["mean"]
    if (
        delta <= -0.010 and primary["n_lower"] >= 10
        and all(_finite(value) and value < 0 for value in primary["by_block"].values())
        and _finite(full) and full <= 0.005 and _finite(early) and early <= 0.005
    ):
        return "pass"
    return "middle"


def injection_by_query(gen, inputs, edges_by_frame, structure, params):
    """Compute injected moments on specified scoring edges from causal query inputs."""
    inputs = gen.causal_inputs(inputs)
    stats = []
    for stage, frame, time, _ in inputs.eval_schedule:
        edges = edges_by_frame[frame]
        share = query_share(params["share"], stage, time)
        known_edges = [(a, b) for a, b in edges if a in gen.cell_mu and b in gen.cell_mu]
        directions = {}
        if structure == "linear" and share:
            for cell in sorted({cell for edge in known_edges for cell in edge}):
                mu, _ = lookup_query(gen, inputs, time, cell)
                norm = np.linalg.norm(mu)
                if norm >= DIRECTION_MIN_NORM:
                    directions[cell] = mu / norm
        injected_sum = 0.0
        if share and structure == "kernel":
            injected_sum = share * math.fsum(
                np.exp(-np.linalg.norm(gen.cell_mu[a][5] - gen.cell_mu[b][5]) / params["ell"])
                for a, b in known_edges
            ) / (1 + KERNEL_JITTER)
        elif share and structure == "linear":
            injected_sum = share * math.fsum(
                float(directions[a] @ directions[b]) for a, b in known_edges
                if a in directions and b in directions
            )
        n_edges = len(edges)
        n_unseen = n_edges - len(known_edges)
        stats.append({
            "stage_min": stage, "n_edges": n_edges, "n_unseen": n_unseen,
            "injected_sum": injected_sum, "mean_injected": injected_sum / n_edges if n_edges else None,
        })
    return stats


def _metadata_inputs(data, embryo, frames):
    schedule = [(int(r.stage_min), int(r.frame), float(r.t_min)) for r in frames.itertuples(index=False)]
    # The causal lookup uses only t0 membership. The builder requires coordinate
    # columns for t0_state, so provide dummy values without accessing true xyz.
    traj = data.traj_df.loc[data.traj_df["embryo"] == embryo, ["cell", "frame", "t_min"]]
    traj = traj.assign(ap=0.0, lr=0.0, dv=0.0)
    cells = data.cells_df.loc[data.cells_df["embryo"] == embryo]
    event_cols = ["t_div_min", "mother", "daughter_1", "daughter_2", "letter_axis"]
    events = data.events_df.loc[data.events_df["embryo"] == embryo, event_cols]
    return build_b2_test_inputs(embryo, traj, cells, events, schedule, frame="centered")


def _fold_diagnostics(data, unit, fits):
    train = sorted(unit["train_embryos"])
    training_positions = _extract_true_stage_positions(
        data.traj_df.loc[data.traj_df["embryo"].isin(train)],
        data.eval_frames_df.loc[data.eval_frames_df["embryo"].isin(train)],
    )
    means, _ = _compute_train_stage_means_and_vars(train, training_positions, frame="centered")
    lookup = L0CausalGenerator()
    lookup.fit(fold_tables(data, unit), {}, mode="B2", frame="centered")
    queries = Counter({"n_ge_5": 0, "n_lt_5": 0, "unseen": 0})
    observations = {
        name: {s: [] for s in STAGES_MIN} for name, (structure, _) in ARMS.items() if structure != "none"
    }
    for embryo in unit["eval_embryos"]:
        frames = data.eval_frames_df.loc[data.eval_frames_df["embryo"] == embryo]
        inputs = _metadata_inputs(data, embryo, frames)
        edges = {}
        for stage, frame, _, active in inputs.eval_schedule:
            edges[frame] = build_training_knn_graph(means[stage], list(active), k=P3_KNN_K)
            for cell in active:
                count = lookup.cell_n.get(cell, 0)
                queries["n_ge_5" if count >= 5 else "n_lt_5" if count >= 1 else "unseen"] += 1
        for name, stages in observations.items():
            structure, _ = ARMS[name]
            params = fits[name]["corr_params"]
            for stats in injection_by_query(lookup, inputs, edges, structure, params):
                stages[stats["stage_min"]].append(stats)

    injection = {}
    for name, stages in observations.items():
        injection[name] = {}
        for stage, records in stages.items():
            n_edges = sum(r["n_edges"] for r in records)
            n_unseen = sum(r["n_unseen"] for r in records)
            injection[name][stage] = {
                "n_edges": n_edges, "n_unseen": n_unseen,
                "mean_injected": math.fsum(r["injected_sum"] for r in records) / n_edges if n_edges else None,
                "unseen_fraction": n_unseen / n_edges if n_edges else None,
            }
    adjacent = {}
    for name in ("L0_corr", "L0_corr_infl"):
        share = fits[name]["corr_params"]["share"]
        adjacent[name] = {
            f"{s}-{t}": math.sqrt((1 - share[s]) * (1 - share[t])) + math.sqrt(share[s] * share[t])
            for s, t in zip(STAGES_MIN[:-1], STAGES_MIN[1:], strict=True)
        }
    return {
        "fold_id": unit["fold_id"], "training_embryos": train, "held_out_embryos": unit["eval_embryos"],
        "R_samples": len(train), "fits": fits, "injection": injection, "query_counts": dict(queries),
        "known_kernel_adjacent_z_correlation": adjacent,
    }


def summarize(rows_by_block, data, units, fits):
    arms = {name: summarize_arm(rows_by_block, name) for name in ARMS}
    for arm in arms.values():
        local = arm["metrics"]["p3_local_macro"]["by_embryo"]
        arm["strata"] = {
            "sample07_10_15_19": _mean_if_complete(local[e] for e in STRATUM),
            "other_9": _mean_if_complete(value for e, value in local.items() if e not in STRATUM),
        }
    absolute = {
        name: mean(row["p3_local_macro"] for rows in rows_by_block.values() for row in rows if row["generator"] == name)
        for name in ("R", CONTROL, *ARMS)
    }
    return {
        "verdict": verdict(arms["L0_corr"]), "arms": arms, "absolute_local_p3": absolute,
        "local_p3_delta_vs_R": {name: value - absolute["R"] for name, value in absolute.items() if name != "R"},
        "folds": {unit["cv_fold"]: _fold_diagnostics(data, unit, fits[unit["cv_fold"]]) for unit in units},
    }


def _table(headers, rows):
    def line(cells):
        return "| " + " | ".join(map(str, cells)) + " |"

    return [line(headers), line(["---"] * len(headers)), *(line(row) for row in rows), ""]


def _fmt(value):
    return "NA" if value is None else f"{value:.6f}"


def _fit_cell(diagnostic):
    if diagnostic is None:
        return "NA"
    return f"{_fmt(diagnostic['empirical'])} / {_fmt(diagnostic['model'])} / {diagnostic['n_pairs']}"


def render_summary(summary):
    lines = ["# 相关查表探针", "", summary["verdict"], "", "## 局部 P3 参照", "",
             "R 每折为 8 或 9 个样本。其他臂每块为 16 个样本。", ""]
    lines.extend(_table(("臂", "局部 P3", "臂 − R"), (
        (name, _fmt(value), _fmt(summary["local_p3_delta_vs_R"].get(name)))
        for name, value in summary["absolute_local_p3"].items()
    )))
    for name, arm in summary["arms"].items():
        metrics = {**arm["metrics"], **{f"局部 P3 {label} min": stats for label, stats in arm["windows"].items()}}
        lines.extend([f"## {name} 相对 {CONTROL}", ""])
        lines.extend(_table(("指标", "均差", "下降胚胎数", "块 2", "块 3"), (
            (key, _fmt(stats["mean"]), stats["n_lower"], *(_fmt(stats["by_block"][b]) for b in BLOCKS))
            for key, stats in metrics.items()
        )))
        lines.extend(_table(("胚胎", *metrics), (
            (embryo, *(_fmt(stats["by_embryo"][embryo]) for stats in metrics.values())) for embryo in CV_I0
        )))
        lines.extend(_table(("预设分层", "局部 P3 均差"), (
            ("Sample19、15、07、10", _fmt(arm["strata"]["sample07_10_15_19"])),
            ("其余 9 个", _fmt(arm["strata"]["other_9"])),
        )))

    lines.extend(["## 拟合、查询和评分边", "",
                  "核与放宽核两臂在同一折的拟合参数一致。两者的注入相关及跨阶段相关相同。", "",
                  "近对列顺序为经验平均、模型平均、对数。配对按参考距离 < 8 µm 选择。", ""])
    adjacent_rows = []
    for fold, record in summary["folds"].items():
        queries = record["query_counts"]
        kernel_fit = record["fits"]["L0_corr"]
        kd = kernel_fit["diagnostics"]
        ld = record["fits"]["L0_lin"]["diagnostics"]
        lines.extend([f"### 折 {fold}", "",
                      f"R 样本数 {record['R_samples']}。核长度 {_fmt(kernel_fit['corr_params']['ell'])} µm。"
                      f"长度在端点 {'是' if kd['ell_at_bound'] else '否'}。", "",
                      f"查询数 n ≥ 5 为 {queries['n_ge_5']}，1 ≤ n < 5 为 {queries['n_lt_5']}，"
                      f"未见为 {queries['unseen']}。", ""])
        lines.extend(_table(("ℓ (µm)", "阶段等权损失"), (
            (ell, _fmt(loss)) for ell, loss in kd["loss_by_ell"].items()
        )))
        lines.extend([
            f"核份额端点阶段 {', '.join(map(str, kd['share_at_bound'])) or '无'}。",
            f"线性份额端点阶段 {', '.join(map(str, ld['share_at_bound'])) or '无'}。", "",
        ])
        stages = []
        for s in STAGES_MIN:
            kernel = record["injection"]["L0_corr"][s]
            linear = record["injection"]["L0_lin"][s]
            stages.append((
                s, _fmt(kd["share_by_stage"][s]), _fmt(ld["share_by_stage"][s]), kernel["n_edges"],
                _fmt(kernel["mean_injected"]), _fmt(linear["mean_injected"]), _fmt(kernel["unseen_fraction"]),
                _fit_cell(kd["near_fit_by_stage"][s]), _fit_cell(ld["near_fit_by_stage"][s]),
                f"{kd['n_pairs_by_stage'][s]} / {kd['n_units_by_stage'][s]}",
                f"{ld['n_pairs_by_stage'][s]} / {ld['n_units_by_stage'][s]}",
                kd["zero_reason_by_stage"].get(s, "—"), ld["zero_reason_by_stage"].get(s, "—"),
            ))
        lines.extend(_table(
            ("阶段", "核份额", "线性份额", "评分边数", "核注入", "线性注入", "未见边比例", "核近对", "线性近对",
             "核训练对 / 单元", "线性训练对 / 单元", "核置零原因", "线性置零原因"),
            stages,
        ))
        adjacent = record["known_kernel_adjacent_z_correlation"]["L0_corr"]
        adjacent_rows.append((fold, " · ".join(f"{window} {_fmt(value)}" for window, value in adjacent.items())))
    lines.extend(["## 核臂已知细胞的相邻阶段 z 相关", ""])
    lines.extend(_table(("折", "相邻阶段 (min) 与相关"), adjacent_rows))
    return "\n".join(lines)


def _json_value(value):
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _write_atomic(path, contents):
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", prefix=f".{path.name}.", suffix=".tmp", dir=path.parent, delete=False,
    ) as stream:
        tmp = Path(stream.name)
        try:
            stream.write(contents)
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def _write_json(path, record):
    _write_atomic(path, json.dumps(_json_value(record), ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True) + "\n")


def _now():
    return datetime.now(timezone.utc).isoformat()


def _timeout(signum, frame):
    raise TimeoutError(f"probe exceeded {RUN_LIMIT_SECONDS} seconds")


def main(argv=None):
    args_in = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(args_in)
    started = perf_counter()
    start_utc = _now()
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
    _write_json(manifest_path, manifest)
    previous_handler = signal.signal(signal.SIGALRM, _timeout)
    signal.setitimer(signal.ITIMER_REAL, RUN_LIMIT_SECONDS - (perf_counter() - started))
    try:
        units = cv_units()
        data = load_probe_data(units)
        manifest["input_sha256"] = {str(path.resolve()): sha256_file(path) for path in data.input_paths}
        rows_by_block, fits_by_block = {}, {}
        for block in BLOCKS:
            print(f"Starting seed block {block}", flush=True)
            audits = {name: [] for name in ARMS}
            block_started = perf_counter()
            result = evaluate(
                _specs(block, audits), "cv_inner", "centered", data, units=units, max_workers=1,
            )
            block_seconds = perf_counter() - block_started
            manifest["block_seconds"][block] = block_seconds
            rows = result["cv_inner"]["rows"]
            _validate_rows(rows, units, block)
            rows_by_block[block] = rows
            fits_by_block[block] = _fit_records(audits, units)
            _write_json(directory / f"block_{block}.json", {"seed_index": block, "rows": rows})
            print(f"Seed block {block} completed in {block_seconds:.2f} s", flush=True)
        _validate_params(fits_by_block)
        summary = summarize(rows_by_block, data, units, fits_by_block[BLOCKS[0]])
        _write_json(directory / "summary.json", summary)
        _write_atomic(directory / "summary.md", render_summary(summary))
        manifest["status"] = "completed"
    except BaseException as exc:
        manifest["status"] = "stopped"
        manifest["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous_handler)
        manifest["outputs"] = {
            path.name: sha256_file(path) for path in sorted(directory.iterdir()) if path.is_file() and path != manifest_path
        }
        manifest["finished_utc"] = _now()
        manifest["total_seconds"] = perf_counter() - started
        _write_json(manifest_path, manifest)
    print(f"{manifest['total_seconds']:.2f} s total", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
