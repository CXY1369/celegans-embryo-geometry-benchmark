"""Auditable, one-shot external confirmation for the Du 2019 cohort."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
import hashlib
from hashlib import sha256
import json
from math import sqrt
import os
import pickle
import re
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
import scipy
from scipy.stats import t as student_t

from embryo4d.baselines.base import (
    BaseGenerator, B2TestInputs, SAMPLE_COLUMNS, build_b2_test_inputs, prepare_train_tables,
)
from embryo4d.baselines.l0_causal import L0CausalGenerator
from embryo4d.baselines.l0_corr import L0CorrGenerator
from embryo4d.baselines.reference_r import ReferenceRGenerator
from embryo4d.eval.constants import FRAME_TOL_MIN, STAGES_MIN, compute_rs_tables, make_sample_seeds, select_eval_frames
from embryo4d.eval.cv_inner import CV_I0
from embryo4d.eval.membrane_free import Arm, SourceTables, sample_arms, score_samples, stage_edges
from embryo4d.eval.metrics import compute_full_vector_p3_stage, compute_local_knn_p3_stage
from embryo4d.eval.runner import (
    _compute_real_stage_nn_p01,
    _compute_train_stage_means_and_vars,
    _extract_true_stage_positions,
    compute_p1_delta,
)
from embryo4d.external import du2019 as du
from embryo4d.manifest import get_git_info, sha256_file


REPO_ROOT = du.REPO_ROOT
SEED_BASE = 20261209
BLOCKS = (10, 11, 12, 13)
M = 16
ARMS = ("L0_causal", "L0_corr")
THRESHOLD_BY_N = {21: 15, 20: 15, 19: 14, 18: 13}
PASS_DELTA = -0.005
FULL_P3_GUARD = 0.005
OVERLAP_UM = 2.0
WINDOWS = ((10, 40), (50, 90), (100, 200))
STAGES_19 = tuple(s for s in STAGES_MIN if s <= 190)
STATUSES = ("过关", "中间", "不过", "无效（手性）", "不完整（n < 18）", "不可计算")
MARKER_PATH = REPO_ROOT / "runs/du_confirmation/UNSEALED.json"
FROZEN_DIR = REPO_ROOT / "runs/du_confirmation/frozen"
OPEN_VALIDATION_PATH = REPO_ROOT / "runs/du_adapter_check/20261209T020346Z/validation_2.json"

_COMMON_OUTPUTS = ["start.json", "eligibility.csv", "eligibility.json", "report.md", "end.json"]
_SCORED_OUTPUTS = ["main_block_*.json", "summary.json", "report_only/"]
OUTPUT_REQUIREMENTS = {
    **{status: {"required": [*_COMMON_OUTPUTS, *_SCORED_OUTPUTS], "summary_verdict": True}
       for status in STATUSES[:3]},
    "无效（手性）": {"required": _COMMON_OUTPUTS, "forbidden": _SCORED_OUTPUTS},
    "不完整（n < 18）": {
        "required": _COMMON_OUTPUTS,
        "n_positive_requires": _SCORED_OUTPUTS,
        "n_zero_forbids": _SCORED_OUTPUTS,
        "summary_verdict": False,
    },
    "不可计算": {"required": [*_COMMON_OUTPUTS, "error.json"], "summary_verdict": False},
    "failure_before_read": {"required": ["error.json", "report.md", "end.json"]},
}


def _checked_output_path(path: Path) -> Path:
    if path.is_symlink():
        raise FileExistsError(path)
    resolved = path.resolve()
    if resolved.is_relative_to(MARKER_PATH.resolve()):
        raise ValueError("Output path is reserved for the one-shot marker")
    return resolved


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sync_dir(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _json_value(value):
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, np.generic):
        return _json_value(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _canonical_json(record) -> bytes:
    return json.dumps(_json_value(record), sort_keys=True, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":")).encode("utf-8")


def _write_text(path: Path, text: str) -> None:
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False,
                            prefix=f".{path.name}.", suffix=".tmp") as stream:
        temp = Path(stream.name)
        try:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            os.replace(temp, path)
            _sync_dir(path.parent)
        finally:
            temp.unlink(missing_ok=True)


def _write_json(path: Path, payload) -> None:
    text = json.dumps(_json_value(payload), sort_keys=True, ensure_ascii=False, allow_nan=False, indent=2)
    _write_text(path, text + "\n")


@dataclass(frozen=True)
class Plan:
    name: str
    eval_embryos: tuple[str, ...]
    extra_embryos: tuple[str, ...]
    open_embryos: tuple[str, ...]
    folds: dict[str, tuple[str, ...]]
    blocks: tuple[int, ...]
    lr_coefficient: float


@dataclass
class Context:
    control: Arm
    test: Arm
    r_src: Arm
    graph_means: dict
    real_nn_p01: dict
    rs_map: dict
    known_cells: set[str]
    fold_arm_factory: Callable[[], tuple[BaseGenerator, BaseGenerator]]
    open_tables: du.DuTables
    unsealed: du.Unsealed | None


class DummyGenerator(BaseGenerator):
    """Noise-only B2 generator for dry runs."""

    def __init__(self, scale: float):
        self.scale = scale

    def fit(self, train_tables, registration, mode, frame):
        pass

    def sample(self, test_inputs, M, seeds):
        rows = []
        for draw in range(M):
            rng = np.random.default_rng(seeds[draw])
            for _, _, time, cells in test_inputs.eval_schedule:
                for cell in cells:
                    rows.append((draw, cell, time, *(rng.standard_normal(3) * self.scale)))
        return pd.DataFrame(rows, columns=SAMPLE_COLUMNS)

    def start_b1(self, *args, **kwargs):
        raise TypeError("DummyGenerator is B2-only")


@dataclass(frozen=True)
class _Query:
    inputs: B2TestInputs
    truth: dict
    edges: dict
    time_to_stage: dict[float, int]
    n_cells: dict[int, int]


@dataclass
class _Evaluated:
    tables: du.DuEmbryo
    query: _Query
    samples: dict = field(default_factory=dict)


def _prepare_query(
    tables: du.DuEmbryo, graph_means, stages=STAGES_MIN, *, edges=None, tol_min=FRAME_TOL_MIN,
) -> _Query:
    frames = select_eval_frames(tables.traj_df, stages=stages, tol_min=tol_min).sort_values("stage_min")
    schedule = [(int(r.stage_min), int(r.frame), float(r.t_min)) for r in frames.itertuples(index=False)]
    inputs = build_b2_test_inputs(tables.embryo, tables.traj_df, tables.cells_df, tables.events_df,
                                  schedule, frame="centered")
    positions = _extract_true_stage_positions(tables.traj_df, frames, stages=stages)
    truth = {s: positions[(tables.embryo, s)] for s in stages}
    if edges is None:
        edges = stage_edges(graph_means, truth, stages=stages)
    return _Query(inputs, truth, edges,
                  {float(r.t_min): int(r.stage_min) for r in frames.itertuples(index=False)},
                  {int(r.stage_min): int(r.n_cells) for r in frames.itertuples(index=False)})


def _sample_main(context: Context, query: _Query, block: int) -> dict:
    seeds = block_seeds(query.inputs.embryo, block, M)
    return sample_arms((context.control, context.test), query.inputs,
                       {context.control.name: seeds, context.test.name: seeds}, query.time_to_stage)


def _score_main(context: Context, query: _Query, block: int, samples, stages=STAGES_MIN) -> list[dict]:
    rows = []
    edges = query.edges
    for arm in (context.control, context.test):
        stage_samples = samples[arm.name]
        local, full = {}, {}
        for s in stages:
            draws, truth, rs = stage_samples[s], query.truth[s], context.rs_map[s]
            local[s] = compute_local_knn_p3_stage(draws, truth, edges[s], rs)
            full[s] = compute_full_vector_p3_stage(draws, truth, rs, frame="centered")
        rows.append({
            "embryo": query.inputs.embryo, "block": block, "generator": arm.name,
            "p3_local_by_stage": local, "p3_full_by_stage": full,
            "n_edges_by_stage": {s: len(edges[s]) for s in stages},
            "edges_sha256": sha256(_canonical_json({s: edges[s] for s in stages})).hexdigest(),
            "M": arm.M,
        })
    return rows


def main_rows(plan: Plan, context: Context, embryo: str, tables: du.DuEmbryo, block: int,
              *, query: _Query | None = None) -> tuple[list[dict], dict]:
    """Sample and score one complete block. Execute supplies its prebuilt shared graph."""
    if embryo != tables.embryo or block not in plan.blocks:
        raise ValueError("Scoring query does not match its embryo and block")
    if query is None:
        query = _prepare_query(tables, context.graph_means)
    samples = _sample_main(context, query, block)
    return _score_main(context, query, block, samples), samples


def check_main(rows, embryos, blocks, stages=STAGES_MIN) -> dict:
    expected = {(e, b, arm) for e in embryos for b in blocks for arm in ARMS}
    by_key = {}
    for row in rows:
        key = (row["embryo"], row["block"], row["generator"])
        if key in by_key:
            raise ValueError(f"Duplicate main row {key!r}")
        by_key[key] = row
    missing, extra = expected - by_key.keys(), by_key.keys() - expected
    if missing or extra:
        raise ValueError(f"Unexpected main row keys: missing={sorted(missing)!r}, extra={sorted(extra)!r}")
    stage_set = set(stages)
    for key, row in by_key.items():
        if row["M"] != M:
            raise ValueError(f"{key!r}: expected M={M}")
        for name in ("p3_local_by_stage", "p3_full_by_stage", "n_edges_by_stage"):
            values = row[name]
            if set(values) != stage_set:
                raise ValueError(f"{key!r}: incomplete stages in {name}")
            for s, value in values.items():
                if not np.isfinite(value) or (name == "n_edges_by_stage" and value < 1):
                    raise ValueError(f"{key!r}, stage {s}: invalid {name}")
    for e in embryos:
        for b in blocks:
            control, test = (by_key[e, b, arm] for arm in ARMS)
            if (control["edges_sha256"] != test["edges_sha256"]
                    or control["n_edges_by_stage"] != test["n_edges_by_stage"]):
                raise ValueError(f"{e}, block {b}: mismatched shared edge sets")
    return {"status": "passed", "rows": len(rows), "stages": len(stage_set), "M": M}


def embryo_block_delta(rows, field, stages=STAGES_MIN) -> dict[tuple[str, int], float]:
    """Average stages within each arm before subtracting paired arms."""
    pair_scores = {}
    for row in rows:
        scores = pair_scores.setdefault((row["embryo"], row["block"]), {})
        arm = row["generator"]
        if arm in scores:
            raise ValueError(f"Duplicate arm {arm!r} in paired summary")
        scores[arm] = float(np.mean([row[field][s] for s in stages]))
    return {key: scores[ARMS[1]] - scores[ARMS[0]] for key, scores in pair_scores.items()}


def _mean(values) -> float:
    return float(np.mean(list(values)))


def summarize_main(rows, stages=STAGES_MIN) -> dict:
    paired = embryo_block_delta(rows, "p3_local_by_stage", stages)
    full = embryo_block_delta(rows, "p3_full_by_stage", stages)
    embryos = sorted({e for e, _ in paired})
    blocks = sorted({b for _, b in paired})

    def grouped(values):
        return {e: _mean(values[e, b] for b in blocks) for e in embryos}

    by_embryo = grouped(paired)
    by_block = {b: _mean(paired[e, b] for e in embryos) for b in blocks}
    n = len(embryos)
    mean = _mean(by_embryo.values())
    sd = float(np.std(list(by_embryo.values()), ddof=1)) if n >= 2 else None
    windows = {}
    for lo, hi in WINDOWS:
        included = tuple(s for s in stages if lo <= s <= hi)
        windows[f"{lo}–{hi}"] = _mean(grouped(embryo_block_delta(rows, "p3_local_by_stage", included)).values())
    return {
        "by_embryo": by_embryo, "mean": mean, "n_lower": sum(v < 0 for v in by_embryo.values()),
        "by_block": by_block, "n_blocks_negative": sum(v < 0 for v in by_block.values()),
        "full_mean": _mean(grouped(full).values()), "sd": sd,
        "t_upper_95": mean + float(student_t.ppf(0.95, n - 1)) * sd / sqrt(n) if sd is not None else None,
        "windows": windows, "n": n, "threshold": THRESHOLD_BY_N.get(n),
    }


def verdict(summary) -> str:
    for field in ("mean", "full_mean"):
        if not np.isfinite(summary[field]):
            raise ValueError(f"Non-finite {field}")
    if summary["threshold"] is None:
        raise ValueError("No threshold for this sample size")
    if len(summary["by_block"]) != 4:
        raise ValueError("by_block must have exactly four blocks")
    if summary["mean"] >= 0.0:
        return "不过"
    if (summary["mean"] <= PASS_DELTA and summary["n_lower"] >= summary["threshold"]
            and summary["n_blocks_negative"] >= 3 and summary["full_mean"] <= FULL_P3_GUARD):
        return "过关"
    return "中间"


_INCOMPLETE = "不完整（n < 18）"
_NOT_COMPUTABLE = "不可计算"
_INVALID_CHIRALITY = "无效（手性）"
_ELIGIBILITY_FIELDS = ("embryo", "group", "result", "error", "aba_frame", "aba_diff", "abp_frame", "abp_diff")
_ELIGIBILITY_RESULTS = ("通过", "无法定轴", "手性不通过", "技术异常")


def _error_text(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"


def _check_eligibility(embryo: str, group: str, authorization) -> tuple[dict, du.DuAxes | None]:
    row = dict.fromkeys(_ELIGIBILITY_FIELDS)
    row.update(embryo=embryo, group=group)
    try:
        data = du.read_du_coordinates(embryo, unsealed=authorization)
    except Exception as exc:
        row.update(result="技术异常", error=_error_text(exc))
        return row, None
    try:
        axes = du.axes_from_coordinates(embryo, data)
    except du.AxisGeometryError as exc:
        row.update(result="无法定轴", error=exc.reason)
        return row, None
    except Exception as exc:
        row.update(result="技术异常", error=_error_text(exc))
        return row, None
    try:
        pairs = du.chirality_pairs(axes.traj_df)
    except Exception as exc:
        row.update(result="技术异常", error=_error_text(exc))
        return row, None
    row.update({k: v for k, v in pairs.items() if k != "passed"})
    row["result"] = "通过" if pairs["passed"] else "手性不通过"
    return row, axes if pairs["passed"] else None


def _eligibility_counts(eligibility):
    return {
        group: {label: sum(row["group"] == group and row["result"] == label for row in eligibility)
                for label in _ELIGIBILITY_RESULTS}
        for group in ("eval", "extra")
    }


def _write_eligibility(out_dir, rows, terminal_status):
    path = out_dir / "eligibility.csv"
    _write_text(path, pd.DataFrame(rows, columns=_ELIGIBILITY_FIELDS).to_csv(index=False))
    counts = _eligibility_counts(rows)
    _write_json(out_dir / "eligibility.json", {
        "csv_sha256": sha256_file(path), "counts": counts, "n": counts["eval"]["通过"],
        "terminal_status": terminal_status,
    })


def _published_summary(out_dir, candidate) -> bool:
    """Recognize a commit if an interruption occurred just after publication."""
    try:
        observed = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
        return (_canonical_json(observed) == _canonical_json(candidate)
                and all(sha256_file(out_dir / name) == digest
                        for name, digest in candidate["input_sha256"].items()))
    except (OSError, ValueError):
        return False


def _eligibility_status(counts) -> str | None:
    if counts["技术异常"]:
        return _NOT_COMPUTABLE
    if counts["手性不通过"] >= 3:
        return _INVALID_CHIRALITY
    if counts["通过"] == 0:
        return _INCOMPLETE
    return None


def _output_hashes(out_dir: Path, *, excluded=()) -> dict[str, str]:
    return {
        path.relative_to(out_dir).as_posix(): sha256_file(path)
        for path in sorted(out_dir.rglob("*"))
        if path.is_file() and path.relative_to(out_dir).as_posix() not in excluded
    }


def _descriptive_report_detail(name, record):
    if record.get("error"):
        details = [record["error"]]
    else:
        details = []
    if "n" in record:
        details.append(f"n = {record['n']}")
    for field, label in (("mean", "局部 P3 均差"), ("full_mean", "全向量 P3 均差")):
        if field in record and record[field] is not None:
            details.append(f"{label} {record[field]:+.8g}")
    if name == "reference_r":
        for arm, values in record.get("references", {}).items():
            if values["status"] == "failed":
                details.append(f"{arm}：{values['error']}")
            else:
                deltas = ", ".join(f"{k} {v:+.8g}" for k, v in values["p1_delta"].items())
                details.append(f"{arm}：{values['donors']} 个供体，局部 P3 {values['p3_local']:.8g}，"
                               f"全向量 P3 {values['p3_full']:.8g}，P1 差 {deltas}")
    for arm, values in record.get("by_arm", {}).items():
        metrics = ", ".join(f"{key} {value:.8g}" for key, value in values.items()
                            if isinstance(value, (int, float)))
        if metrics:
            details.append(f"{arm}：{metrics}")
    if name == "counts" and "rows" in record:
        details.append(f"{len(record['rows'])} 个胚胎阶段")
    if "note" in record:
        details.append(record["note"])
    return "<br>".join(str(item).replace("|", "\\|").replace("\n", " ") for item in details)


def _render_report(plan, state, eligibility, summary, descriptive, *, interrupted=False) -> str:
    headline = state
    if summary is not None:
        headline += (f"：n = {summary['n']}，局部 P3 均差 {summary['mean']:+.8g}，"
                     f"下降 {summary['n_lower']}/{summary['n']}，负块 {summary['n_blocks_negative']}/4，"
                     f"全向量 P3 均差 {summary['full_mean']:+.8g}")
    lines = [headline, "", "## 资格", "",
             "| 胚胎 | 组别 | 结果 | 原因 | ABa 帧 | ABa 差 | ABp 帧 | ABp 差 |",
             "|---|---|---|---|---:|---:|---:|---:|"]
    if plan.name == "dry_run":
        lines[:0] = ["干跑：哑模型，数字没有意义", ""]
    for row in eligibility:
        cells = [str(row[key]).replace("|", "\\|").replace("\n", " ") if row[key] is not None else ""
                 for key in _ELIGIBILITY_FIELDS]
        lines.append("| " + " | ".join(cells) + " |")
    if summary is not None:
        lines.extend(["", "## 主检验", "", "| 汇总单位 | 局部 P3 差（检验臂减对照臂） |", "|---|---:|"])
        for key in ("by_embryo", "by_block", "windows"):
            lines.extend(f"| {label} | {value:+.8g} |" for label, value in summary[key].items())
        bound = summary["t_upper_95"]
        lines.extend(["", f"单侧 95% t 上界为 {bound if bound is not None else 'NA'}。"])
    if descriptive:
        lines.extend(["", "## 第 5 节分析", "", "| 项目 | 状态 | 结果 | 详表 |", "|---|---|---|---|"])
        for index, (name, record) in enumerate(descriptive.items(), 1):
            lines.append(f"| 5.{index} {name} | {record['status']}（只报告，不参与判定） | "
                         f"{_descriptive_report_detail(name, record)} | [记录](report_only/{name}.json) |")
    if interrupted:
        lines.extend(["", "只报告项或结束阶段发生运行中断。"])
    lines.extend(["", "开封前看过评测集的帧号、名字和出生斜率。评测集的坐标和模型表现当时仍封存。",
                  "胚胎之间可能共享采集批次，区间不覆盖实验室之间的变异。", ""])
    return "\n".join(lines)


def execute(plan: Plan, context: Context, out_dir: Path) -> dict:
    """Collect eligibility, commit the primary result, and write ancillary analyses."""
    out_dir.mkdir(parents=True, exist_ok=True)
    eligibility = []
    descriptive = {}
    summary = None
    state = _NOT_COMPUTABLE
    n = 0
    candidate = None
    eligibility_started = False
    committed = False
    interrupted = False
    elapsed = {}
    step = "start"
    tick = perf_counter()

    def transition(next_step):
        nonlocal step, tick
        now = perf_counter()
        elapsed[step] = now - tick
        step, tick = next_step, now

    try:
        _write_json(out_dir / "start.json", {**asdict(plan), "started_utc": _now()})
        transition("eligibility")
        eligibility_started = True
        axes_by_group = {"eval": {}, "extra": {}}
        extra_failures = {}
        for group, names in (("eval", plan.eval_embryos), ("extra", plan.extra_embryos)):
            for embryo in names:
                row, axes = _check_eligibility(embryo, group, context.unsealed)
                eligibility.append(row)
                if axes is not None:
                    axes_by_group[group][embryo] = axes
                elif group == "extra":
                    extra_failures[embryo] = row["error"] or row["result"]
        counts = _eligibility_counts(eligibility)
        n = counts["eval"]["通过"]
        early = _eligibility_status(counts["eval"])
        eligibility_path = out_dir / "eligibility.csv"
        _write_eligibility(out_dir, eligibility, early)
        if early is not None:
            state, committed = early, True
            if early == _NOT_COMPUTABLE:
                _write_json(out_dir / "error.json", {"step": step, "error": "评测组资格技术异常"})
        else:
            transition("tables")
            per_embryo = {}
            for embryo, axes in axes_by_group["eval"].items():
                tables = du.tables_from_axes(axes)
                per_embryo[embryo] = _Evaluated(tables, _prepare_query(tables, context.graph_means))
            transition("main")
            block_paths = []
            rows = []
            for block in plan.blocks:
                block_rows = []
                for embryo, evaluated in per_embryo.items():
                    scored, samples = main_rows(plan, context, embryo, evaluated.tables, block, query=evaluated.query)
                    evaluated.samples[block] = samples
                    block_rows.extend(scored)
                path = out_dir / f"main_block_{block}.json"
                _write_json(path, {"block": block, "rows": block_rows})
                block_paths.append(path)
                rows.extend(block_rows)
            transition("check_main")
            checks = check_main(rows, tuple(per_embryo), plan.blocks)
            transition("summary")
            candidate = summarize_main(rows)
            primary_status = _INCOMPLETE if n < min(THRESHOLD_BY_N) else verdict(candidate)
            candidate.update(
                status=primary_status, check_main=checks,
                input_sha256={p.name: sha256_file(p) for p in (eligibility_path, out_dir / "eligibility.json", *block_paths)},
            )
            if primary_status != _INCOMPLETE:
                candidate["verdict"] = primary_status
            _write_json(out_dir / "summary.json", candidate)
            state, summary, committed = primary_status, candidate, True
            transition("report_only")
            descriptive = write_report_only(plan, context, per_embryo, axes_by_group["extra"],
                                            extra_failures, rows, out_dir, timings=elapsed)
    except BaseException as exc:
        if candidate is not None and not committed and _published_summary(out_dir, candidate):
            summary, state, committed = candidate, candidate["status"], True
        if eligibility_started and not (out_dir / "eligibility.json").exists():
            _write_eligibility(out_dir, eligibility, _NOT_COMPUTABLE)
        if committed and state != _NOT_COMPUTABLE:
            interrupted = True
        else:
            state = _NOT_COMPUTABLE
        _write_json(out_dir / "error.json", {"step": step, "error": _error_text(exc)})
    finally:
        transition("report")
        _write_text(out_dir / "report.md", _render_report(plan, state, eligibility, summary, descriptive,
                                                         interrupted=interrupted))
        transition("end")
        result = {"status": state, "n": n, "finished_utc": _now(), "step_seconds": elapsed,
                  "report_only": {k: v["status"] for k, v in descriptive.items()},
                  "outputs": _output_hashes(out_dir, excluded=("end.json", "manifest.json")),
                  "interrupted": interrupted}
        _write_json(out_dir / "end.json", result)
    return result


def embryo_number(embryo: str) -> int:
    if not re.fullmatch(r"EMB[0-9]{2}", embryo):
        raise ValueError(f"Invalid Du embryo identifier: {embryo!r}")
    return int(embryo[3:])


def block_seeds(embryo: str, block: int, m: int) -> list[int]:
    return make_sample_seeds(SEED_BASE, embryo_number(embryo), block, m)


def seed_table(embryos, blocks=BLOCKS, m=M) -> pd.DataFrame:
    return pd.DataFrame(
        [(embryo, block, sample, seed)
         for embryo in embryos for block in blocks
         for sample, seed in enumerate(block_seeds(embryo, block, m))],
        columns=["embryo", "block", "sample", "seed"],
    )


def _runtime_versions() -> dict[str, str]:
    return {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "pandas": pd.__version__,
    }


def _source_paths() -> list[Path]:
    return [*(REPO_ROOT / "data/derived" / name
              for name in ("trajectories.csv", "cells.csv", "events.csv")),
            REPO_ROOT / "configs/registration/m1_registration.yaml"]


def _repo_relative(path: Path) -> str:
    return str(path.absolute().relative_to(REPO_ROOT))


def content_sha256(value) -> str:
    """Encode mapping keys and typed array metadata before hashing raw values."""
    digest = hashlib.sha256()

    def add(raw: bytes) -> None:
        digest.update(len(raw).to_bytes(8, "big"))
        digest.update(raw)

    def visit(item) -> None:
        if isinstance(item, dict):
            add(b"dict")
            add(str(len(item)).encode("ascii"))
            for key in sorted(item, key=lambda k: (type(k).__name__, k)):
                add(type(key).__name__.encode("ascii"))
                add(str(key).encode("utf-8"))
                visit(item[key])
        else:
            array = np.asarray(item)
            if array.dtype.hasobject:
                raise TypeError("Cannot hash object arrays as numeric content")
            add(b"array")
            add(array.dtype.str.encode("ascii"))
            add(repr(array.shape).encode("ascii"))
            add(array.tobytes())

    visit(value)
    return digest.hexdigest()


def _selfcheck_inputs(source: SourceTables, models: dict):
    embryo = sorted(CV_I0)[0]
    frames = source.eval_frames_df.loc[source.eval_frames_df.embryo == embryo].sort_values("stage_min")
    if tuple(frames.stage_min) != STAGES_MIN:
        raise ValueError("Freeze selfcheck requires all 20 evaluation stages")
    base = build_b2_test_inputs(
        embryo, source.traj_df.loc[source.traj_df.embryo == embryo],
        source.cells_df.loc[source.cells_df.embryo == embryo],
        source.events_df.loc[source.events_df.embryo == embryo],
        list(frames[["stage_min", "frame", "t_min"]].itertuples(index=False, name=None)),
        frame="centered",
    )
    stage, frame, time, active_cells = base.eval_schedule[-1]
    seen = set(models["L0_corr"].cell_mu)
    for donor in models["R_src"].source_trajs.values():
        seen.update(donor)
    parent = next((cell for cell in sorted(active_cells) if cell + "a" not in seen), None)
    if parent is None:
        raise ValueError("Freeze selfcheck found no unseen daughter for the final stage")
    unseen = parent + "a"
    last = (stage, frame, time, tuple(sorted((*active_cells, unseen))))
    lifespans = dict(base.cell_lifespans)
    metadata = lifespans[parent]
    lifespans[unseen] = {**metadata, "mother": parent, "generation": metadata["generation"] + 1}
    return replace(base, embryo="SELFCHECK", eval_schedule=(*base.eval_schedule[:-1], last),
                   cell_lifespans=lifespans)


def fit_frozen(source: SourceTables) -> dict:
    embryos = sorted(CV_I0)
    source_sha256 = {_repo_relative(path): sha256_file(path) for path in source.input_paths}
    commit = get_git_info(REPO_ROOT)["commit"]
    train = prepare_train_tables(source.traj_df, source.cells_df, source.events_df, embryos,
                                 frame="centered", mode="B2")
    audit = []
    models = {
        "L0_causal": L0CausalGenerator(deterministic_mean=False),
        "L0_corr": L0CorrGenerator(structure="kernel", inflate=False, audit=audit),
        "R_src": ReferenceRGenerator(),
    }
    for model in models.values():
        model.fit(train, {}, mode="B2", frame="centered")
    fit = next(record for record in audit if record["event"] == "corr_fit")
    corr = models["L0_corr"]
    corr.audit = None
    true_pos = _extract_true_stage_positions(source.traj_df, source.eval_frames_df)
    graph_means, _ = _compute_train_stage_means_and_vars(embryos, true_pos, frame="centered")
    return {
        "models": models,
        "graph_means": graph_means,
        "real_nn_p01": _compute_real_stage_nn_p01(true_pos, embryos),
        "rs_map": source.rs_map,
        "cell_mu_mid": {cell: values[5] for cell, values in corr.cell_mu.items()},
        "fit": {**fit["corr_params"], "loss_by_ell": fit["diagnostics"]["loss_by_ell"]},
        "_selfcheck_inputs": _selfcheck_inputs(source, models),
        "_provenance": {"embryos": embryos, "commit": commit,
                        "input_sha256": source_sha256, "versions": _runtime_versions()},
    }


def verify_frozen_fit(bundle: dict) -> None:
    fit = bundle["fit"]
    if fit["ell"] != 12.0:
        raise ValueError(f"Freeze reference mismatch: ell={fit['ell']!r}, expected 12.0")
    expected = {8.0: 7.6497, 12.0: 7.6281, 16.0: 7.6544}
    # The protocol registers three reference losses from the frozen model's full grid.
    actual = {ell: round(fit["loss_by_ell"][ell], 4) for ell in expected if ell in fit["loss_by_ell"]}
    if actual != expected:
        raise ValueError(f"Freeze reference mismatch: loss_by_ell={actual!r}, expected {expected!r}")


def load_frozen(directory: Path, expected_sha256: str) -> dict:
    with (directory / "bundle.pkl").open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected_sha256:
            raise ValueError("bundle.pkl SHA-256 mismatch")
        stream.seek(0)
        return pickle.load(stream)


def _verify_freeze_selfcheck(bundle: dict, loaded: dict) -> None:
    inputs = bundle["_selfcheck_inputs"]
    reference = bundle["models"]["R_src"]
    for name, original in bundle["models"].items():
        reloaded = loaded["models"][name]
        m = len(reference.train_embryos) if name == "R_src" else 4
        seeds = list(range(m))
        before = original.sample(inputs, M=m, seeds=seeds)
        after = reloaded.sample(inputs, M=m, seeds=seeds)
        try:
            pd.testing.assert_frame_equal(before, after, check_exact=True)
        except AssertionError as exc:
            raise ValueError(f"Freeze selfcheck samples differ for {name}") from exc
        coordinates = ["ap", "lr", "dv"]
        if before[coordinates].to_numpy().tobytes() != after[coordinates].to_numpy().tobytes():
            raise ValueError(f"Freeze selfcheck sample bits differ for {name}")
    if reference.n_ancestor_fallbacks == 0:
        raise ValueError("Freeze selfcheck did not exercise Reference R ancestor fallback")
    for field in ("graph_means", "real_nn_p01", "rs_map", "cell_mu_mid"):
        if content_sha256(bundle[field]) != content_sha256(loaded[field]):
            raise ValueError(f"Freeze selfcheck differs for {field}")
    if loaded["models"]["L0_corr"].audit is not None:
        raise ValueError("Freeze selfcheck: L0_corr audit remains attached")
    for name in ARMS:
        if loaded["models"][name].dt_min != 1.390:
            raise ValueError(f"Freeze selfcheck: unexpected dt_min for {name}")


def save_frozen(bundle: dict, directory: Path) -> dict:
    directory = _checked_output_path(directory)
    if directory.exists() or directory.is_symlink():
        raise FileExistsError(directory)
    directory.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{directory.name}.", dir=directory.parent) as temp:
        staged = Path(temp) / "payload"
        staged.mkdir()
        bundle_path = staged / "bundle.pkl"
        with bundle_path.open("xb") as stream:
            pickle.dump({key: value for key, value in bundle.items() if not key.startswith("_")},
                        stream, protocol=5)
            stream.flush()
            os.fsync(stream.fileno())
        bundle_sha256 = sha256_file(bundle_path)
        loaded = load_frozen(staged, bundle_sha256)
        _verify_freeze_selfcheck(bundle, loaded)
        summary = {
            **bundle["_provenance"], **bundle["fit"],
            "bundle_sha256": bundle_sha256,
            "rs_map": bundle["rs_map"],
            "real_nn_p01": bundle["real_nn_p01"],
            "content_sha256": {
                "graph_means": content_sha256(bundle["graph_means"]),
                "cell_mu_mid": content_sha256(bundle["cell_mu_mid"]),
                "t0_birth": content_sha256(bundle["models"]["L0_causal"].t0_birth),
            },
            "selfcheck": {"status": "passed", "embryo": "SELFCHECK",
                          "samples": {**dict.fromkeys(ARMS, 4),
                                      "R_src": len(bundle["models"]["R_src"].train_embryos)}},
        }
        _write_json(staged / "frozen_summary.json", summary)
        if directory.exists() or directory.is_symlink():
            raise FileExistsError(directory)
        staged.rename(directory)
        _sync_dir(directory.parent)
    return summary


def _checked_sha256(path: Path, field: str) -> str:
    try:
        return sha256_file(path)
    except OSError as exc:
        raise ValueError(f"Cannot hash {field}: {path}") from exc


def _hash_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _lock_input_inventory() -> dict[str, str]:
    paths = [du.RAW_DIR / "WT-compressed.7z", *(du._track_path(e) for e in du.DU_ALL),
             *_source_paths()]
    inventory = {_repo_relative(path): _checked_sha256(path, "input file") for path in paths}
    if inventory[_repo_relative(paths[0])] != du.ARCHIVE_SHA256:
        raise ValueError("input Du archive SHA-256 mismatch")
    return inventory


def _protocol_relpath(protocol_path: Path) -> str:
    try:
        return str(protocol_path.resolve().relative_to(REPO_ROOT))
    except ValueError as exc:
        raise ValueError("protocol path must be inside the repository") from exc


def build_lock(protocol_path: Path) -> dict:
    git = get_git_info(REPO_ROOT)
    if git["dirty"] is not False or not git["commit"]:
        raise ValueError("lock requires a clean working tree and a known commit")
    relative_protocol = _protocol_relpath(protocol_path)
    protocol_sha256 = _checked_sha256(REPO_ROOT / relative_protocol, "protocol")
    inventory = _lock_input_inventory()
    versions = _runtime_versions()
    bundle_sha256 = _checked_sha256(FROZEN_DIR / "bundle.pkl", "bundle.pkl")
    summary_path = FROZEN_DIR / "frozen_summary.json"
    try:
        summary_bytes = summary_path.read_bytes()
        summary = json.loads(summary_bytes)
    except (OSError, ValueError) as exc:
        raise ValueError(f"Cannot read frozen summary: {summary_path}") from exc
    for key, actual in (
        ("bundle_sha256", bundle_sha256), ("commit", git["commit"]), ("versions", versions),
        ("embryos", sorted(CV_I0)),
        ("input_sha256", {_repo_relative(path): inventory[_repo_relative(path)] for path in _source_paths()}),
    ):
        if summary.get(key) != actual:
            raise ValueError(f"Frozen summary {key} mismatch")
    try:
        percentile = summary["real_nn_p01"]
        if set(percentile) != {str(s) for s in STAGES_MIN}:
            raise ValueError("Frozen summary real_nn_p01 stage keys mismatch")
    except KeyError as exc:
        raise ValueError("Missing frozen summary real_nn_p01") from exc

    seeds = seed_table(sorted((*du.DU_EVAL, *du.DU_EXTRA)))
    if not seeds.seed.is_unique:
        raise ValueError("Duplicate values in the registered seed table")
    rules = {
        "protocol": {"path": relative_protocol, "sha256": protocol_sha256},
        "commit": git["commit"],
        "run_command": [".venv/bin/python", "scripts/run_du_confirmation.py", "run",
                        "--lock", "<lock>", "--lock-sha256", "<sha256>",
                        "--output-dir", "runs/du_confirmation/run/<UTC>"],
        "frozen": {"bundle_sha256": bundle_sha256, "summary_sha256": _hash_bytes(summary_bytes),
                   "summary": summary},
        "embryos": {"eval": du.DU_EVAL, "extra": du.DU_EXTRA, "open": du.DU_OPEN, "folds": du.DU_FOLDS},
        "lr_coefficient": repr(du.LR_COEFFICIENT),
        "seed_base": SEED_BASE, "blocks": BLOCKS, "m": M,
        "seed_sha256": _hash_bytes(seeds.to_csv(index=False, lineterminator="\n").encode("utf-8")),
        "arms": ARMS, "threshold_by_n": THRESHOLD_BY_N, "pass_delta": PASS_DELTA,
        "full_p3_guard": FULL_P3_GUARD, "windows": WINDOWS, "overlap_um": OVERLAP_UM,
        "real_nn_p01": percentile, "real_nn_p01_source": "CV_I0 (13 embryos), _compute_real_stage_nn_p01",
        "input_sha256": inventory,
        "allowed_fields": du.HEADER, "requires_unseal_for": du.HEADER[2:],
        "output_requirements": OUTPUT_REQUIREMENTS,
        "open_validation": {"path": _repo_relative(OPEN_VALIDATION_PATH),
                            "sha256": _checked_sha256(OPEN_VALIDATION_PATH, "open_validation")},
        "marker_path": _repo_relative(MARKER_PATH),
        "versions": versions,
        "enable_secondary": False,
    }
    return json.loads(json.dumps(rules, allow_nan=False))


def write_lock(lock: dict, path: Path) -> str:
    path = _checked_output_path(path)
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{path.name}.", dir=path.parent) as temp:
        staged = Path(temp) / "lock.json"
        _write_json(staged, lock)
        sha256 = sha256_file(staged)
        # Linking an already synced file fails even if another process just created path.
        os.link(staged, path)
        _sync_dir(path.parent)
    return sha256


def _compare_lock_fields(actual, expected, field="lock") -> None:
    if type(actual) is not type(expected):
        raise ValueError(f"{field} type mismatch")
    if isinstance(expected, dict):
        for key, value in expected.items():
            if key not in actual:
                raise ValueError(f"Missing {field}.{key}")
            _compare_lock_fields(actual[key], value, f"{field}.{key}")
        extra = actual.keys() - expected.keys()
        if extra:
            raise ValueError(f"Unexpected {field} fields: {sorted(extra)}")
    elif actual != expected:
        raise ValueError(f"{field} mismatch")


def verify_lock(path: Path, expected_sha256: str) -> dict:
    payload = path.read_bytes()
    if _hash_bytes(payload) != expected_sha256:
        raise ValueError("lock SHA-256 mismatch")
    lock = json.loads(payload)
    try:
        protocol_path = lock["protocol"]["path"]
    except (KeyError, TypeError) as exc:
        raise ValueError("Missing lock.protocol.path") from exc
    if not isinstance(protocol_path, str) or Path(protocol_path).is_absolute():
        raise ValueError("lock.protocol.path must be repository-relative")
    expected = build_lock(REPO_ROOT / protocol_path)
    _compare_lock_fields(lock, expected)
    return lock


def unseal(lock_path: Path, lock_sha256: str) -> du.Unsealed:
    verify_lock(lock_path, lock_sha256)
    return du.issue_unsealed(lock_sha256, MARKER_PATH)


def _positive_radii(rs_map, stages=STAGES_MIN):
    for stage in stages:
        value = rs_map[stage]
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"Stage {stage}: R_s must be finite and positive")


def _reference_arm(tables, names, name):
    if not names or any(name not in tables.embryos for name in names):
        raise ValueError("Open-group donor tables are incomplete")
    training = du.du_train_tables(tables, names)
    generator = ReferenceRGenerator()
    generator.fit(training, registration={}, mode="B2", frame="centered")
    return Arm(name, generator, len(names))


def _reference_draws(arm, query, first_block):
    return sample_arms(
        [arm], query.inputs,
        {arm.name: block_seeds(query.inputs.embryo, first_block, arm.M)},
        query.time_to_stage,
    )[arm.name]


def descriptive_rows(plan, context, per_embryo, *, reference_errors=None) -> list[dict]:
    """Score cached main draws and one set of draws per reference and embryo."""
    errors = reference_errors if reference_errors is not None else {}
    references = [context.r_src]
    try:
        references.append(_reference_arm(context.open_tables, plan.open_embryos, "R_open"))
    except Exception as exc:
        errors["R_open"] = _error_text(exc)

    rows = []
    for embryo, evaluated in per_embryo.items():
        query = evaluated.query
        reference_samples = {}
        for arm in references:
            if arm.name in errors:
                continue
            try:
                reference_samples[arm.name] = _reference_draws(arm, query, plan.blocks[0])
            except Exception as exc:
                errors[arm.name] = _error_text(exc)
        for block in plan.blocks:
            samples = {**evaluated.samples[block], **reference_samples}
            scored = score_samples(
                samples, query.truth, query.edges, context.rs_map, context.real_nn_p01,
                query.n_cells, embryo=embryo, r_name=None,
            )
            rows.extend({**row, "block": block} for row in scored)

    return [row for row in rows if row["generator"] not in errors]


def _row_p3_key(row):
    return row["embryo"], row["block"], row["generator"]


def _same_stage_values(left, right):
    return left.keys() == right.keys() and all(
        float(value).hex() == float(right[stage]).hex() for stage, value in left.items()
    )


def _check_descriptive_p3(rows, main_records):
    expected = {_row_p3_key(row): row for row in main_records}
    fields = ("p3_local_by_stage", "p3_full_by_stage")
    seen = set()
    for row in rows:
        if row["generator"] not in ARMS:
            continue
        key = _row_p3_key(row)
        main = expected.get(key)
        if main is None or key in seen or any(not _same_stage_values(row[f], main[f]) for f in fields):
            raise ValueError(f"Descriptive P3 mismatch for {key}")
        seen.add(key)
    if seen != expected.keys():
        raise ValueError("Descriptive P3 mismatch: main rows are missing")


def _embryo_block_mean(values):
    by_embryo = {}
    for embryo, value in values:
        by_embryo.setdefault(embryo, []).append(value)
    if not by_embryo:
        raise ValueError("No descriptive scores")
    result = float(np.mean([np.mean(by_embryo[name]) for name in sorted(by_embryo)]))
    if not np.isfinite(result):
        raise ValueError("Non-finite descriptive score")
    return result


def _mean_stage_field(row, field, stages=STAGES_MIN):
    values = [row[field][stage] for stage in stages]
    if not np.isfinite(values).all():
        raise ValueError(f"{row['embryo']} {row['generator']}: non-finite {field}")
    return float(np.mean(values))


def reference_r(plan, context, rows, reference_errors):
    indexed = {_row_p3_key(row): row for row in rows}
    references = {}
    for name, donors in (("R_src", context.r_src.M), ("R_open", len(plan.open_embryos))):
        if name in reference_errors:
            references[name] = {"status": "failed", "error": reference_errors[name]}
            continue

        ref_rows = [row for row in rows if row["generator"] == name]
        # The same reference draws and scoring settings recur in every block.
        absolutes = {
            p3: _embryo_block_mean(
                (row["embryo"], _mean_stage_field(row, f"{p3}_by_stage"))
                for row in ref_rows if row["block"] == plan.blocks[0]
            )
            for p3 in ("p3_local", "p3_full")
        }
        comparisons = {}
        for arm in ARMS:
            deltas = []
            for ref in ref_rows:
                row = indexed[(ref["embryo"], ref["block"], arm)]
                delta = compute_p1_delta(
                    row["rmse_by_stage"], ref["rmse_by_stage"], context.rs_map,
                    row["n_cells_by_stage"], STAGES_MIN,
                )
                if not np.isfinite(list(delta["by_stage"].values())).all():
                    raise ValueError(f"{ref['embryo']} {arm} versus {name}: non-finite P1")
                deltas.append((ref["embryo"], delta["macro"]))
            comparisons[arm] = _embryo_block_mean(deltas)
        references[name] = {"status": "success", "donors": donors, **absolutes, "p1_delta": comparisons}

    if all(item["status"] == "failed" for item in references.values()):
        return {"status": "failed", "error": "Both reference arms failed", "references": references}
    return {"references": references}


def secondary_metrics(rows):
    metrics = ("coverage_90_macro", "width_90_um_macro", "overlap_lt_2um_macro", "overlap_lt_p01_real_macro")
    by_arm = {}
    for arm in ARMS:
        selected = [row for row in rows if row["generator"] == arm]
        means = {
            metric: _embryo_block_mean((row["embryo"], row[metric]) for row in selected)
            for metric in metrics
        }
        means["rmse_norm_by_stage"] = {
            stage: _embryo_block_mean((row["embryo"], row["rmse_norm_by_stage"][stage]) for row in selected)
            for stage in STAGES_MIN
        }
        by_arm[arm] = means
    return {"by_arm": by_arm}


def fold_cv(plan, context, per_embryo):
    """Fit each Du split once and pool its held-out embryos before summarizing."""
    rows, folds = [], {}
    for fold, members in plan.folds.items():
        held_out = sorted(per_embryo.keys() & set(members))
        if not held_out:
            raise ValueError(f"Fold {fold}: empty holdout after eligibility")
        names = sorted((per_embryo.keys() - set(members)) | set(plan.open_embryos))
        if len(names) < 2:
            raise ValueError(f"Fold {fold}: at least two training embryos are required")
        if any(name not in context.open_tables.embryos for name in plan.open_embryos):
            raise ValueError("Open-group donor tables are incomplete")
        tables = du.concat_du([
            per_embryo[name].tables if name in per_embryo else context.open_tables.embryos[name]
            for name in names
        ])
        train = du.du_train_tables(tables, names)
        control, test = context.fold_arm_factory()
        reference = ReferenceRGenerator()
        for generator in (control, test, reference):
            generator.fit(train, registration={}, mode="B2", frame="centered")

        frames = select_eval_frames(tables.traj_df)
        truth = _extract_true_stage_positions(tables.traj_df, frames)
        means, _ = _compute_train_stage_means_and_vars(names, truth, frame="centered")
        real_nn = _compute_real_stage_nn_p01(truth, names)
        rs_map = compute_rs_tables(tables.traj_df, frames)["r_s_centered_um"]
        _positive_radii(rs_map)
        ref_arm = Arm("R_fold", reference, len(names))
        split = replace(
            context, control=Arm(ARMS[0], control, M), test=Arm(ARMS[1], test, M),
            graph_means=means, real_nn_p01=real_nn, rs_map=rs_map,
        )

        fold_rows, ref_rows = [], {}
        for embryo in held_out:
            query = _prepare_query(per_embryo[embryo].tables, means)
            reference_samples = _reference_draws(ref_arm, query, plan.blocks[0])
            p3 = {
                "p3_local": [
                    compute_local_knn_p3_stage(reference_samples[s], query.truth[s], query.edges[s], rs_map[s])
                    for s in STAGES_MIN
                ],
                "p3_full": [
                    compute_full_vector_p3_stage(reference_samples[s], query.truth[s], rs_map[s], frame="centered")
                    for s in STAGES_MIN
                ],
            }
            if any(not np.isfinite(values).all() for values in p3.values()):
                raise ValueError(f"Fold {fold}, {embryo}: non-finite reference P3")
            ref_rows[embryo] = {name: float(np.mean(values)) for name, values in p3.items()}
            for block in plan.blocks:
                samples = _sample_main(split, query, block)
                fold_rows.extend(_score_main(split, query, block, samples))
        check_main(fold_rows, held_out, plan.blocks)
        rows.extend(fold_rows)
        folds[fold] = {
            "n_train": len(names), "n_holdout": len(held_out),
            "train_embryos": names, "holdout_embryos": held_out,
            "R": {"donors": len(names), "by_embryo": ref_rows},
            **getattr(test, "corr_params", {}),
        }
    return {
        **summarize_main(rows), "folds": folds,
        "note": "仅描述 Du 内部交叉验证，不使用主检验的 −0.005 阈值。",
    }


def lr_rescaled(plan, context, per_embryo):
    rows = []
    for evaluated in per_embryo.values():
        tables = evaluated.tables
        trajectories, events = tables.traj_df.copy(), tables.events_df.copy()
        trajectories["lr"] *= plan.lr_coefficient
        lr_event_columns = ["mother_end_lr", "d1_birth_lr", "d2_birth_lr"]
        events[lr_event_columns] *= plan.lr_coefficient
        scaled = replace(tables, traj_df=trajectories, events_df=events)
        query = _prepare_query(scaled, context.graph_means, edges=evaluated.query.edges)
        for block in plan.blocks:
            samples = _sample_main(context, query, block)
            rows.extend(_score_main(context, query, block, samples))
    check_main(rows, per_embryo.keys(), plan.blocks)
    return {**summarize_main(rows), "lr_coefficient": plan.lr_coefficient}


def stages_19(plan, context, per_embryo, extra_axes, extra_failures):
    rows = []
    for embryo, evaluated in per_embryo.items():
        query = _prepare_query(evaluated.tables, context.graph_means, stages=STAGES_19)
        for block, samples in evaluated.samples.items():
            rows.extend(_score_main(context, query, block, samples, stages=STAGES_19))
    for embryo in plan.extra_embryos:
        if embryo in extra_failures:
            continue
        tables = du.tables_from_axes(extra_axes[embryo])
        query = _prepare_query(tables, context.graph_means, stages=STAGES_19)
        for block in plan.blocks:
            samples = _sample_main(context, query, block)
            rows.extend(_score_main(context, query, block, samples, stages=STAGES_19))
    extra_names = [name for name in plan.extra_embryos if name not in extra_failures]
    check_main(rows, [*per_embryo, *extra_names], plan.blocks, stages=STAGES_19)
    return {
        **summarize_main(rows, stages=STAGES_19), "eval_n": len(per_embryo), "extra_n": len(extra_names),
        "excluded_extra": extra_failures,
        "note": "评测胚胎复用 20 阶段日程抽样，额外胚胎使用 19 阶段日程另行抽样。",
    }


def counts(context, per_embryo):
    rows = []
    for embryo, evaluated in per_embryo.items():
        for stage in STAGES_MIN:
            active = evaluated.query.truth[stage].keys()
            graph_cells = context.graph_means[stage].keys()
            rows.append({
                "embryo": embryo,
                "stage": stage,
                "n_cells": len(active),
                "n_unknown_cells": len(active - context.known_cells),
                "n_missing_training_means": len(active - graph_cells),
                "n_graph_nodes": len(active & graph_cells),
                "n_edges": len({tuple(sorted(edge)) for edge in evaluated.query.edges[stage]}),
            })
    return {"rows": rows}


def known_only(plan, context, per_embryo, main_records):
    expected = {_row_p3_key(row): row for row in main_records}
    removed, missing, rows = {}, {}, []
    for embryo, evaluated in per_embryo.items():
        query = evaluated.query
        edges = {
            stage: [edge for edge in query.edges[stage] if set(edge) <= context.known_cells]
            for stage in STAGES_MIN
        }
        removed[embryo] = {stage: len(query.edges[stage]) - len(edges[stage]) for stage in STAGES_MIN}
        missing_stages = {
            stage: "所有边的端点均未满足整表已知条件" for stage, pairs in edges.items() if not pairs
        }
        if missing_stages:
            missing[embryo] = missing_stages
        for block, samples in evaluated.samples.items():
            for arm in ARMS:
                values = {
                    stage: compute_local_knn_p3_stage(
                        samples[arm][stage], query.truth[stage], edges[stage], context.rs_map[stage],
                    ) if edges[stage] else None
                    for stage in STAGES_MIN
                }
                if any(value is not None and not np.isfinite(value) for value in values.values()):
                    raise ValueError(f"{embryo} block {block} {arm}: non-finite known-only P3")
                if not any(removed[embryo].values()):
                    primary = expected[(embryo, block, arm)]["p3_local_by_stage"]
                    if not _same_stage_values(values, primary):
                        raise ValueError(f"{embryo} block {block} {arm}: known-only P3 mismatch")
                rows.append({"embryo": embryo, "block": block, "generator": arm, "p3_local_by_stage": values})

    result = {"removed_edges": removed, "missing_stages": missing, "rows": rows}
    if missing:
        return {**result, "status": "incomplete", "mean": None}
    deltas = embryo_block_delta(rows, "p3_local_by_stage")
    return {**result, "mean": _embryo_block_mean((embryo, delta) for (embryo, _), delta in deltas.items())}


def du_rs(plan, context, per_embryo):
    traj = pd.concat([item.tables.traj_df for item in per_embryo.values()], ignore_index=True)
    rs_map = compute_rs_tables(traj, select_eval_frames(traj))["r_s_centered_um"]
    _positive_radii(rs_map)
    scaled_context = replace(context, rs_map=rs_map)
    rows = [
        row
        for item in per_embryo.values()
        for block, samples in item.samples.items()
        for row in _score_main(scaled_context, item.query, block, samples)
    ]
    check_main(rows, per_embryo.keys(), plan.blocks)
    by_arm = {
        arm: {
            field: _embryo_block_mean(
                (row["embryo"], _mean_stage_field(row, f"{field}_by_stage"))
                for row in rows if row["generator"] == arm
            )
            for field in ("p3_local", "p3_full")
        }
        for arm in ARMS
    }
    return {"by_arm": by_arm, "r_s_centered_um": rs_map}


def write_report_only(plan, context, per_embryo, extra_axes, extra_failures, main_records, out_dir, *, timings=None):
    """Persist descriptive analyses independently of the committed main result."""
    directory = out_dir / "report_only"
    directory.mkdir()
    reference_errors = {}
    description = None
    description_error = None

    def shared_description():
        nonlocal description, description_error
        if description_error is not None:
            raise description_error
        if description is None:
            try:
                description = descriptive_rows(plan, context, per_embryo, reference_errors=reference_errors)
                _check_descriptive_p3(description, main_records)
            except Exception as exc:
                description_error = exc
                raise
        return description

    analyses = (
        ("fold_cv", lambda: fold_cv(plan, context, per_embryo)),
        ("lr_rescaled", lambda: lr_rescaled(plan, context, per_embryo)),
        ("stages_19", lambda: stages_19(plan, context, per_embryo, extra_axes, extra_failures)),
        ("reference_r", lambda: reference_r(plan, context, shared_description(), reference_errors)),
        ("secondary_metrics", lambda: secondary_metrics(shared_description())),
        ("counts", lambda: counts(context, per_embryo)),
        ("known_only", lambda: known_only(plan, context, per_embryo, main_records)),
        ("du_rs", lambda: du_rs(plan, context, per_embryo)),
    )
    results = {}
    for name, analyze in analyses:
        started = perf_counter()
        try:
            result = {"status": "success", **analyze()}
        except Exception as exc:
            result = {"status": "failed", "error": _error_text(exc)}
        _write_json(directory / f"{name}.json", result)
        results[name] = result
        if timings is not None:
            timings[f"report_only.{name}"] = perf_counter() - started
    return results
