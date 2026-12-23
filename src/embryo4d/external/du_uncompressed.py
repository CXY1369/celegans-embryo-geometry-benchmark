"""Sealed within-set Du 2019 experiment for the uncompressed cohort."""

from dataclasses import dataclass, replace
from datetime import datetime, timezone
from hashlib import sha256
from itertools import product
import json
import math
import os
from pathlib import Path
import re
import subprocess
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

from embryo4d.baselines.l0 import MIN_SAMPLES_FULL_COV
from embryo4d.baselines.l0_causal import L0CausalGenerator
from embryo4d.baselines.l0_corr import LENGTH_GRID, SHARE_GRID, L0CorrGenerator
from embryo4d.baselines.reference_r import ReferenceRGenerator
from embryo4d.eval.constants import (
    FRAME_TOL_MIN, P3_KNN_K, STAGES_MIN, compute_rs_tables, make_sample_seeds, select_eval_frames,
)
from embryo4d.eval.membrane_free import Arm, sample_arms, score_samples
from embryo4d.eval.metrics import (
    compute_full_vector_p3_stage, compute_local_knn_p3_stage, compute_pairwise_distance_rms_stage,
)
from embryo4d.eval.runner import (
    _compute_real_stage_nn_p01, _compute_train_stage_means_and_vars, _extract_true_stage_positions,
)
from embryo4d.manifest import get_git_info, sha256_file
from . import du_roll
from .du2019 import (
    DT_DU, HEADER, VOXEL_UM, AxisGeometryError, DuAxes, axes_from_coordinates, chirality_pairs,
    concat_du, du_train_tables, tables_from_axes,
)
from .du_confirm import (
    WINDOWS, Context, _Query, _canonical_json, _positive_radii, _prepare_query,
    _runtime_versions, _score_main, _sync_dir, _write_json, _write_text, check_main, embryo_block_delta,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
RAW_DIR = REPO_ROOT / "data/raw_archive/du2019_S-BIAD169_uncompressed"
ARCHIVE_SHA256 = "ac935d58a62053fac4f12fb2ed5041f94f339b878f1fc22b969ba512bb0609b3"
PROTOCOL_SHA256 = "d02d0f885eb1a21e3417587d9f2d9b5e80baa9df6b354b948851fedd2e942108"
REFERENCE_PATH = REPO_ROOT / "docs/reviews/2026-12-09-uncompressed-open-pair-check-output-claude.txt"
REFERENCE_SHA256 = "e778dd35a3ed6f1b7029d25abee56d2910d569baf2f5f6a38893b32cb8a0d3a5"
ALL = tuple(f"uncompressed-EMB{i:02}" for i in range(1, 11))
OPEN, EVAL = ALL[:2], ALL[2:]
SEED_BASE, BLOCKS, M = 20261212, (10, 11, 12, 13), 16
ARMS = ("L0_causal", "L0_corr")
PASS_MIN_LOWER, PASS_DELTA, PASS_MIN_BLOCKS, MIN_N = 7, -0.002, 3, 7
STATUSES = ("过关", "中间", "不过", "不完整（n < 7）", "不可计算")
ELIGIBILITY_RESULTS = ("合格", "无法定轴", "手性不合格", "阶段覆盖不合格", "技术异常")
BASE_DIR = REPO_ROOT / "runs/du_uncompressed_confirmation"
MARKER_PATH = BASE_DIR / "UNSEALED.json"
TOP_LAYER = 30
NULL_SEEDS = tuple(range(20261301, 20261321))
ALT_SEEDS = tuple(range(20261321, 20261326))
ELIGIBILITY_COLUMNS = ("embryo", "result", "error", "aba_frame", "aba_diff", "abp_frame", "abp_diff")
AXES_COLUMNS = ["ap", "lr", "dv"]
INTEGER = re.compile(rb"[+-]?[0-9]+")


class SealedDataError(PermissionError):
    pass


class StartupFailure(RuntimeError):
    pass


class FoldFailure(ValueError):
    def __init__(self, step, stage=None, reason=None):
        self.step, self.stage, self.reason = step, stage, reason
        super().__init__(f"{step}, stage={stage}: {reason}")


@dataclass(frozen=True)
class Access:
    root: Path
    marker_path: Path


_ISSUED: list[Access] = []


def number(embryo: str) -> int:
    match = re.fullmatch(r"uncompressed-EMB(0[1-9]|10)", embryo)
    if not match:
        raise ValueError(f"Unregistered embryo: {embryo!r}")
    return int(match[1])


def guard_path(path, *, output=False) -> Path:
    """Keep new operations out of the earlier experiment and the one-shot marker."""
    path = Path(path)
    old = REPO_ROOT / "runs/du_confirmation"
    normalized = Path(os.path.abspath(path))
    if normalized.is_relative_to(old):
        raise ValueError("The previous confirmation directory is protected")
    actual = normalized.resolve()
    if actual.is_relative_to(old):
        raise ValueError("The previous confirmation directory is protected")
    if output and (normalized.is_relative_to(MARKER_PATH) or actual.is_relative_to(MARKER_PATH)):
        raise ValueError("Output path overlaps the one-shot marker")
    return path


def track_path(embryo: str, root: Path) -> Path:
    number(embryo)
    return guard_path(Path(root) / "extracted" / f"{embryo}.txt")


def _track_rows(embryo, root, *, coordinates, access=None):
    if coordinates:
        root = guard_path(root).resolve()
        if embryo in EVAL and not (any(token is access for token in _ISSUED) and access.root == root):
            raise SealedDataError(f"{embryo}: coordinates are sealed")
    path = track_path(embryo, root)
    if coordinates and path.resolve() != path:
        raise SealedDataError(f"{embryo}: coordinate file aliases another path")
    rows, seen, frames = [], set(), {}
    with path.open("rb") as stream:
        if stream.readline().rstrip(b"\r\n").split(b"\t") != [s.encode("ascii") for s in HEADER]:
            raise ValueError(f"{embryo}: line 1")
        for line_number, line in enumerate(stream, start=2):
            fields = line.split(b"\t", 2)
            try:
                if len(fields) < 2 or not INTEGER.fullmatch(fields[0]):
                    raise ValueError
                frame = int(fields[0])
                cell = fields[1].rstrip(b"\r\n").decode("utf-8")
                if frame < 1 or not cell or (frame, cell) in seen:
                    raise ValueError
                row = (embryo, frame, cell)
                if coordinates:
                    xyz = fields[2].rstrip(b"\r\n").split(b"\t") if len(fields) == 3 else []
                    if len(xyz) != 3 or not all(INTEGER.fullmatch(value) for value in xyz):
                        raise ValueError
                    row += tuple(map(int, xyz))
            except ValueError:
                raise ValueError(f"{embryo}: line {line_number}") from None
            seen.add((frame, cell))
            frames.setdefault(frame, line_number)
            rows.append(row)
    if not rows:
        raise ValueError(f"{embryo}: line 2")
    for expected, frame in enumerate(sorted(frames), 1):
        if frame != expected:
            raise ValueError(f"{embryo}: line {frames[frame]}")
    return rows


def read_names(embryo, *, root=RAW_DIR) -> pd.DataFrame:
    return pd.DataFrame(_track_rows(embryo, root, coordinates=False), columns=["embryo", "frame", "cell"])


def open_once(lock_sha256: str, *, marker_path: Path, root: Path) -> Access:
    root = guard_path(root).resolve()
    marker_path = guard_path(marker_path)
    if root == RAW_DIR.resolve() and marker_path.resolve() != MARKER_PATH.resolve():
        raise SealedDataError("Canonical marker required for registered data")
    with marker_path.open("x", encoding="utf-8") as stream:
        json.dump({"lock_sha256": lock_sha256, "started_utc": datetime.now(timezone.utc).isoformat(),
                   "pid": os.getpid()}, stream)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    _sync_dir(marker_path.parent)
    access = Access(root, marker_path.resolve())
    _ISSUED.append(access)
    return access


def read_coordinates(embryo, *, root=RAW_DIR, access=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    number(embryo)
    rows = _track_rows(embryo, root, coordinates=True, access=access)
    raw = pd.DataFrame(rows, columns=["embryo", "frame", "cell", "x", "y", "raw_z"])
    data = raw[["embryo", "cell", "frame"]].copy()
    data[["seg_x", "seg_y", "seg_z"]] = raw[["x", "y", "raw_z"]].to_numpy() * VOXEL_UM
    return data, raw[["embryo", "frame", "cell", "raw_z"]]


def check_eligibility(embryo, *, root, access):
    row = dict.fromkeys(ELIGIBILITY_COLUMNS)
    row.update(embryo=embryo, result="合格")

    def failure(result, error=None):
        row.update(result=result, error=error)
        return row, None, None

    try:
        data, raw_z = read_coordinates(embryo, root=root, access=access)
        try:
            axes = axes_from_coordinates(embryo, data)
        except AxisGeometryError as exc:
            return failure("无法定轴", exc.reason)
        pairs = chirality_pairs(axes.traj_df)
        row.update({key: pairs[key] for key in ELIGIBILITY_COLUMNS[3:]})
        if not pairs["passed"]:
            return failure("手性不合格", pairs.get("reason"))
        try:
            select_eval_frames(axes.traj_df)
        except ValueError as exc:
            if "nearest frame exceeds tolerance" in str(exc):
                return failure("阶段覆盖不合格", str(exc))
            raise
    except Exception as exc:
        return failure("技术异常", f"{type(exc).__name__}: {exc}")
    return row, axes, raw_z


@dataclass
class FoldAngles:
    donor_nodes: dict[str, dict[int, float]]
    held: dict[int, float]
    templates: dict[int, du_roll.Positions] | None
    fits: dict[str, dict[int, du_roll.RollFit]] | None


def _stage_positions(axes: DuAxes):
    frames = select_eval_frames(axes.traj_df)
    positions = _extract_true_stage_positions(axes.traj_df, frames)
    centered = {}
    for (_, stage), cells in positions.items():
        xyz = np.array(list(cells.values()))
        centered[stage] = dict(zip(cells, xyz - xyz.mean(axis=0), strict=True))
    return centered


def fold_angles(donors: dict[str, DuAxes], held_axes: DuAxes) -> FoldAngles:
    if held_axes.embryo in donors:
        raise ValueError("Held embryo cannot be a donor")
    positions = {name: _stage_positions(axes) for name, axes in donors.items()}
    held_positions = _stage_positions(held_axes)
    donor_nodes = {name: {} for name in donors}
    fits = {name: {} for name in (*donors, held_axes.embryo)}
    templates, held = {}, {}
    for stage in STAGES_MIN:
        try:
            fitted = du_roll.fit_stage_template({name: cells[stage] for name, cells in positions.items()})
        except du_roll.TemplateFailure as exc:
            raise FoldFailure("template", stage, exc.reason) from exc
        templates[stage] = fitted.template
        for name in donors:
            donor_nodes[name][stage] = fitted.angles[name]
            fits[name][stage] = fitted.fits[name]
    for stage in STAGES_MIN:
        fit = du_roll.roll_angle(held_positions[stage], templates[stage])
        if fit.angle is None:
            raise FoldFailure("held_angle", stage, fit.reason)
        fits[held_axes.embryo][stage] = fit
        held[stage] = fit.angle
    return FoldAngles(donor_nodes, held, templates, fits)


@dataclass
class FoldResult:
    embryo: str
    donors: tuple[str, ...]
    angles: FoldAngles | None
    rows: list[dict]
    samples: dict
    query: _Query
    context: Context
    train: object
    elapsed: dict[str, float]


def new_arms():
    return L0CausalGenerator(deterministic_mean=False), L0CorrGenerator(structure="kernel", inflate=False, audit=None)


def _rotate_positions(cells, angle):
    xyz = du_roll.rotate(np.array(list(cells.values())), angle)
    return dict(zip(cells, xyz, strict=True))


def run_fold(held_out, donors, held_axes, *, arm_factory, seeds_by_block, angles=None, deroll=True) -> FoldResult:
    if held_axes.embryo != held_out or held_out in donors:
        raise ValueError("Fold donor and holdout identities overlap or disagree")
    elapsed = {}
    start = perf_counter()
    if deroll and angles is None:
        angles = fold_angles(donors, held_axes)
    elapsed["angles"] = perf_counter() - start
    start = perf_counter()
    training_embryos = []
    names = tuple(donors)
    for name, axes in donors.items():
        if deroll:
            nodes = select_eval_frames(axes.traj_df)
            trajectory = du_roll.deroll_trajectory(
                axes.traj_df, nodes.t_min, [angles.donor_nodes[name][stage] for stage in nodes.stage_min],
            )
            axes = replace(axes, traj_df=trajectory)
        training_embryos.append(tables_from_axes(axes))
    tables = concat_du(training_embryos)
    train = du_train_tables(tables, names)
    elapsed["training_tables"] = perf_counter() - start

    start = perf_counter()
    generators = arm_factory()
    for generator in generators:
        generator.fit(train, registration={}, mode="B2", frame="centered")
    control, test = (Arm(name, generator, M) for name, generator in zip(ARMS, generators, strict=True))
    elapsed["fit"] = perf_counter() - start

    start = perf_counter()
    frames = select_eval_frames(tables.traj_df)
    truth = _extract_true_stage_positions(tables.traj_df, frames)
    means, _ = _compute_train_stage_means_and_vars(names, truth, frame="centered")
    real_nn = _compute_real_stage_nn_p01(truth, names)
    radii = compute_rs_tables(tables.traj_df, frames)["r_s_centered_um"]
    try:
        _positive_radii(radii)
    except Exception as exc:
        raise FoldFailure("rs", reason=str(exc)) from exc
    query = _prepare_query(tables_from_axes(held_axes), means)
    if deroll:
        query = replace(query, truth={s: _rotate_positions(cells, angles.held[s]) for s, cells in query.truth.items()})
    context = Context(control=control, test=test, r_src=None, graph_means=means, real_nn_p01=real_nn,
                      rs_map=radii, known_cells=None, fold_arm_factory=None, open_tables=None, unsealed=None)
    elapsed["scale_graph_query"] = perf_counter() - start

    rows, samples = [], {}
    elapsed.update(sample=0., score=0.)
    for block in BLOCKS:
        start = perf_counter()
        seeds = seeds_by_block[block]
        draws = sample_arms((control, test), query.inputs, dict.fromkeys(ARMS, seeds), query.time_to_stage)
        elapsed["sample"] += perf_counter() - start
        start = perf_counter()
        rows.extend(_score_main(context, query, block, draws))
        elapsed["score"] += perf_counter() - start
        samples[block] = draws
    try:
        check_main(rows, [held_out], BLOCKS)
    except ValueError as exc:
        raise FoldFailure("score", reason=str(exc)) from exc
    return FoldResult(held_out, names, angles if deroll else None, rows, samples, query, context, train, elapsed)


def seed_table(embryos=EVAL) -> pd.DataFrame:
    return pd.DataFrame(
        [(e, b, i, seed) for e in embryos for b in BLOCKS
         for i, seed in enumerate(make_sample_seeds(SEED_BASE, number(e), b, M))],
        columns=["embryo", "block", "index", "seed"],
    )


def fold_seeds(embryo, registered):
    subset = registered.loc[registered.embryo == embryo]
    return {b: subset.loc[subset.block == b, "seed"].tolist() for b in BLOCKS}


def _by_embryo(deltas):
    names = sorted({embryo for embryo, _ in deltas})
    return {e: float(np.mean([deltas[e, b] for b in BLOCKS])) for e in names}


def summarize(rows) -> dict:
    result = {}
    for label, field in (("local", "p3_local_by_stage"), ("full", "p3_full_by_stage")):
        deltas = embryo_block_delta(rows, field)
        by_embryo = _by_embryo(deltas)
        values = np.array(list(by_embryo.values()))
        mean = float(values.mean())
        n = len(values)
        windows = {}
        for lo, hi in WINDOWS:
            stages = tuple(s for s in STAGES_MIN if lo <= s <= hi)
            windows[f"{lo}-{hi}"] = float(np.mean(list(_by_embryo(embryo_block_delta(rows, field, stages)).values())))
        result[label] = {
            "mean_diff": mean, "by_embryo": by_embryo,
            "block_means": {b: float(np.mean([deltas[e, b] for e in by_embryo])) for b in BLOCKS},
            "n_lower": int(np.count_nonzero(values < 0)),
            "t_upper": float(mean + student_t.ppf(.95, n - 1) * values.std(ddof=1) / np.sqrt(n)),
            "sign_flip_fraction": sum(float((values * signs).mean()) <= mean
                                      for signs in product((-1, 1), repeat=n)) / 2**n,
            "windows": windows,
        }
    return result


def decide(mean_diff, n_lower, block_means) -> str:
    if mean_diff >= 0:
        return "不过"
    if n_lower >= PASS_MIN_LOWER and mean_diff <= PASS_DELTA and sum(m < 0 for m in block_means) >= PASS_MIN_BLOCKS:
        return "过关"
    return "中间"


def _statistical_status(stats):
    local = stats["local"]
    return decide(local["mean_diff"], local["n_lower"], local["block_means"].values())


def _eligibility_payload(rows):
    eligible = [r["embryo"] for r in rows if r["result"] == "合格"]
    record = {"eligible": eligible, "n": len(eligible)}
    if any(r["result"] == "技术异常" for r in rows):
        record["status"] = "不可计算"
    elif record["n"] < MIN_N:
        record["status"] = "不完整（n < 7）"
    return record


def _parse_json(data):
    def reject(token):
        raise ValueError(f"Invalid JSON constant {token}")
    return json.loads(data, parse_constant=reject)


def read_json(path):
    return _parse_json(guard_path(path).read_bytes())


def _finite(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _valid_eligibility(run_dir):
    path = run_dir / "eligibility.json"
    record = read_json(path)
    csv = guard_path(run_dir / "eligibility.csv")
    if record["csv_sha256"] != sha256_file(csv):
        raise ValueError("eligibility CSV hash mismatch")
    rows = pd.read_csv(csv, dtype=str, keep_default_na=False).to_dict("records")
    if len(rows) != len(EVAL) or {row["embryo"] for row in rows} != set(EVAL):
        raise ValueError("eligibility CSV embryo membership mismatch")
    if any(row["result"] not in ELIGIBILITY_RESULTS for row in rows):
        raise ValueError("eligibility CSV unknown result")
    expected = _eligibility_payload(sorted(rows, key=lambda row: row["embryo"]))
    if (type(record["n"]) is not int or record["n"] != expected["n"] or
            record["eligible"] != expected["eligible"] or ("status" in record) != ("status" in expected) or
            record.get("status") != expected.get("status")):
        raise ValueError("eligibility status, n or eligible list mismatch")
    return record


def _valid_stats(stats, names):
    fields = {"mean_diff", "by_embryo", "block_means", "n_lower", "t_upper", "sign_flip_fraction", "windows"}
    if not fields <= stats.keys():
        raise ValueError("missing summary statistics")
    if set(stats["by_embryo"]) != names:
        raise ValueError("summary embryo statistics mismatch")
    if set(stats["block_means"]) != {str(b) for b in BLOCKS}:
        raise ValueError("summary block statistics mismatch")
    if set(stats["windows"]) != {f"{lo}-{hi}" for lo, hi in WINDOWS}:
        raise ValueError("summary window statistics mismatch")
    values = [stats[k] for k in ("mean_diff", "n_lower", "t_upper", "sign_flip_fraction")]
    for key in ("by_embryo", "block_means", "windows"):
        values.extend(stats[key].values())
    if not all(map(_finite, values)):
        raise ValueError("non-finite summary statistics")


def _valid_summary(run_dir, eligibility):
    record = read_json(run_dir / "summary.json")
    if eligibility is None or "status" in eligibility:
        raise ValueError("summary requires nonterminal valid eligibility")
    if record["eligibility_sha256"] != sha256_file(guard_path(run_dir / "eligibility.json")):
        raise ValueError("summary eligibility hash mismatch")
    if type(record["n"]) is not int or record["n"] != eligibility["n"]:
        raise ValueError("summary n mismatch")
    eligible = set(eligibility["eligible"])
    expected = {f"fold_{e}.json" for e in eligible}
    files = record["folds"]
    if not isinstance(files, dict) or not files.keys() <= expected:
        raise ValueError("summary invalid fold membership")
    for name, digest in files.items():
        if sha256_file(guard_path(run_dir / name)) != digest:
            raise ValueError(f"summary fold hash mismatch: {name}")
    status = record["status"]
    if status == "不可计算":
        expected_fields = {"status", "n", "eligibility_sha256", "folds", "failure"}
        if record.keys() != expected_fields or not isinstance(record["failure"], str) or not record["failure"].strip():
            raise ValueError("uncomputable summary must contain a failure and omit statistics")
    elif status in STATUSES[:3]:
        if files.keys() != expected:
            raise ValueError("summary missing eligible folds")
        for key in ("local", "full"):
            _valid_stats(record[key], eligible)
        if _statistical_status(record) != status:
            raise ValueError("summary status disagrees with decision rule")
    else:
        raise ValueError("invalid summary status")
    return record


def committed_status(run_dir) -> dict:
    run_dir = guard_path(run_dir)
    invalid = []
    eligibility = None
    if (run_dir / "eligibility.json").is_file():
        try:
            eligibility = _valid_eligibility(run_dir)
        except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError) as exc:
            invalid.append(f"eligibility.json: {exc}")
    if (run_dir / "summary.json").is_file():
        try:
            summary = _valid_summary(run_dir, eligibility)
        except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError) as exc:
            invalid.append(f"summary.json: {exc}")
        else:
            return {"status": summary["status"], "source": "summary", "invalid": invalid}
    if eligibility is not None and "status" in eligibility:
        return {"status": eligibility["status"], "source": "eligibility", "invalid": invalid}
    return {"status": "不可计算", "source": "none", "invalid": invalid}


def _record_angles(fold):
    angles = fold.angles
    by_embryo = {**angles.donor_nodes, fold.embryo: angles.held}
    return {
        e: {
            s: {"angle": nodes[s], "rho": angles.fits[e][s].rho, "n_common": angles.fits[e][s].n_common,
                "jump_over_90": i > 0 and abs(du_roll.wrap(nodes[s] - nodes[STAGES_MIN[i - 1]])) > 90}
            for i, s in enumerate(STAGES_MIN)
        } for e, nodes in by_embryo.items()
    }


def _record_fold(fold):
    templates = {
        s: sha256(_canonical_json({name: point.tolist() for name, point in cells.items()})).hexdigest()
        for s, cells in fold.angles.templates.items()
    }
    return {
        "embryo": fold.embryo, "donors": fold.donors, "templates_sha256": templates, "angles": _record_angles(fold),
        "r_s_centered_um": fold.context.rs_map, "corr_params": fold.context.test.generator.corr_params,
        "rows": fold.rows,
        "d_local": {b: d for (_, b), d in embryo_block_delta(fold.rows, "p3_local_by_stage").items()},
        "d_full": {b: d for (_, b), d in embryo_block_delta(fold.rows, "p3_full_by_stage").items()},
    }


def samples_derolled(fold):
    def aligned(stages):
        result = {}
        for stage, draws in stages.items():
            rotated = []
            for cells in draws:
                xyz = np.array(list(cells.values()))
                centered = dict(zip(cells, xyz - xyz.mean(axis=0), strict=True))
                fit = du_roll.roll_angle(centered, fold.angles.templates[stage])
                if fit.angle is None:
                    raise FoldFailure("sample_angle", stage, fit.reason)
                rotated.append(_rotate_positions(centered, fit.angle))
            result[stage] = rotated
        return result

    return [
        row for block, draws in fold.samples.items()
        for row in _score_main(fold.context, fold.query, block, {name: aligned(stages) for name, stages in draws.items()})
    ]


def no_deroll(fold, donors, axes, arm_factory, seeds):
    return run_fold(fold.embryo, donors, axes, arm_factory=arm_factory,
                    seeds_by_block=seeds, deroll=False).rows


def mask_top_layer(fold, held_axes, raw_z):
    frames = select_eval_frames(held_axes.traj_df)
    query = fold.query
    removed = {}
    edges = {}
    for stage, frame in zip(frames.stage_min, frames.frame, strict=True):
        removed[stage] = set(raw_z.loc[(raw_z.frame == frame) & (raw_z.raw_z == TOP_LAYER), "cell"])
        edges[stage] = [(a, b) for a, b in query.edges[stage] if a not in removed[stage] and b not in removed[stage]]
    return {
        "n_top_by_stage": {s: len(cells) for s, cells in removed.items()}, "max_raw_z": int(raw_z.raw_z.max()),
        "n_edges_by_stage": {s: len(items) for s, items in edges.items()},
        "p3_local": {
            block: {
                arm: {
                    s: compute_local_knn_p3_stage(stages[s], query.truth[s], edges[s], fold.context.rs_map[s])
                    if edges[s] else "不可用" for s in STAGES_MIN
                } for arm, stages in draws.items()
            } for block, draws in fold.samples.items()
        },
    }


def fold_params(fold):
    generator = fold.context.test.generator
    return {"ell": generator.corr_params["ell"],
            "n_stages_at_share_limit": sum(s == SHARE_GRID[-1] for s in generator.corr_params["share"].values()),
            "cell_n_below_min_fraction": sum(n < MIN_SAMPLES_FULL_COV for n in generator.cell_n.values()) /
            len(generator.cell_n)}


def angles(fold):
    return _record_angles(fold)


def counts(fold):
    return {s: {"n_cells": fold.query.n_cells[s], "n_graph_nodes": len({
                    c for edge in fold.query.edges[s] for c in edge
                }), "n_edges": len(fold.query.edges[s]), "r_s_centered_um": fold.context.rs_map[s]}
            for s in STAGES_MIN}


def descriptive(fold):
    query, ctx = fold.query, fold.context
    fields = ("coverage_90_macro", "width_90_um_macro", "rmse_norm_by_stage",
              "overlap_lt_2um_macro", "overlap_lt_p01_real_macro", "overlap_by_stage")
    return {
        b: {row["generator"]: {field: row[field] for field in fields}
            for row in score_samples(draws, query.truth, query.edges, ctx.rs_map, ctx.real_nn_p01,
                                     query.n_cells, embryo=fold.embryo, r_name=None)}
        for b, draws in fold.samples.items()
    }


def pairwise_distance(fold):
    return {b: {arm: {s: compute_pairwise_distance_rms_stage(samples, fold.query.truth[s])
                     for s, samples in stages.items()}
                for arm, stages in draws.items()} for b, draws in fold.samples.items()}


def r_fold(fold):
    reference = ReferenceRGenerator()
    reference.fit(fold.train, registration={}, mode="B2", frame="centered")
    arm = Arm("R_fold", reference, len(fold.donors))
    query, radii = fold.query, fold.context.rs_map
    seeds = make_sample_seeds(SEED_BASE, number(fold.embryo), BLOCKS[0], arm.M)
    samples = sample_arms((arm,), query.inputs, {arm.name: seeds}, query.time_to_stage)[arm.name]
    return {
        "note": "使用了留出胚胎事后的分裂时刻。与两臂的结果并列报告。",
        "M": arm.M,
        "p3_local": {s: compute_local_knn_p3_stage(samples[s], query.truth[s], query.edges[s], radii[s])
                     for s in STAGES_MIN},
        "p3_full": {s: compute_full_vector_p3_stage(samples[s], query.truth[s], radii[s], frame="centered")
                    for s in STAGES_MIN},
    }


REPORT_ITEMS = ("samples_derolled", "no_deroll", "mask_top_layer", "fold_params", "angles",
                "counts", "descriptive", "pairwise_distance", "r_fold")


def _report_only(run_dir, folds, axes, raw_layers, arm_factory, seeds):
    folder = run_dir / "report_only"
    folder.mkdir()
    for name in REPORT_ITEMS:
        try:
            result = {}
            for e, fold in folds.items():
                if name == "no_deroll":
                    donors = {d: axes[d] for d in fold.donors}
                    result[e] = no_deroll(fold, donors, axes[e], arm_factory, fold_seeds(e, seeds))
                elif name == "mask_top_layer":
                    result[e] = mask_top_layer(fold, axes[e], raw_layers[e])
                else:
                    result[e] = globals()[name](fold)
            _write_json(folder / f"{name}.json", result)
        except Exception as exc:
            _write_json(folder / f"{name}.json", {"status": "不可用", "error": f"{type(exc).__name__}: {exc}"})


def write_report(run_dir):
    result = committed_status(run_dir)
    lines = [
        "# 未压片组内检验", "", f"本检验主状态为 **{result['status']}**。压片组外部确认的结果为 **不过**。",
        "引用本检验任何数字时须同时写明这两个状态。只报告项不参与主状态判定。", "",
        "核可能达到成像深度上限，主检验保留这些核。分析使用原发育时标。两个开放胚胎用于制定去滚转规则。"
        "数据来自同一实验室的同一套追踪，评测组共八个胚胎，其帧号和细胞名已用于设计。"
        "节点之间采用线性插值，合成检查验证计算实现。", "",
    ]
    if result["source"] != "none":
        path = run_dir / f"{result['source']}.json"
        record = read_json(path)
        lines.extend([f"提交文件为 `{path.name}`。", "", "```json",
                      json.dumps(record, ensure_ascii=False, indent=2), "```", ""])
        if (result["status"] in STATUSES[:2] and record["local"]["mean_diff"] < 0
                and record["full"]["mean_diff"] > 0):
            lines.extend(["只在近邻相对向量上看到改善。", ""])
    if result["status"] in STATUSES[:3]:
        for name in REPORT_ITEMS:
            path = run_dir / "report_only" / f"{name}.json"
            try:
                item = read_json(path)
            except (OSError, ValueError):
                item = {"status": "不可用"}
            lines.append(f"- {name}  {item.get('status', '已完成')}")
    _write_text(run_dir / "report.md", "\n".join(lines) + "\n")
    _write_json(run_dir / "end.json", result)
    return result


def execute(*, lock_path, lock_sha256, run_dir, root=RAW_DIR, base_dir=BASE_DIR, arm_factory=None) -> dict:
    run_dir, base_dir = guard_path(run_dir, output=True), guard_path(base_dir, output=True)
    if Path(root).resolve() == RAW_DIR.resolve() and (
        base_dir.resolve() != BASE_DIR.resolve() or run_dir.resolve().parent != (BASE_DIR / "run").resolve()
    ):
        raise StartupFailure("Registered data require a run directory under the registered run root")
    marker = base_dir / "UNSEALED.json"
    arm_factory = arm_factory or new_arms

    # 1. Verify without writing.
    verify_lock(lock_path, lock_sha256, checks_dir=base_dir / "checks", root=root)

    # 2. Open-cohort preflight.
    axes, raw_layers = {}, {}
    for embryo in OPEN:
        row, value, _ = check_eligibility(embryo, root=root, access=None)
        if row["result"] != "合格":
            raise StartupFailure(f"{embryo}: {row['result']}")
        axes[embryo] = value

    # 3. Take the one-shot marker before creating the run directory.
    if os.path.lexists(marker) or os.path.lexists(run_dir):
        raise FileExistsError("Marker or run directory already exists")
    if run_dir.resolve() == marker.resolve() or marker.resolve() in run_dir.resolve().parents:
        raise StartupFailure("Run directory overlaps the marker")
    access = open_once(lock_sha256, marker_path=marker, root=root)
    run_dir.mkdir(parents=True)

    # 4. Freeze eligibility and commit its CSV digest.
    rows = []
    for embryo in EVAL:
        row, value, raw_z = check_eligibility(embryo, root=root, access=access)
        rows.append(row)
        if row["result"] == "合格":
            axes[embryo], raw_layers[embryo] = value, raw_z
    csv_path = run_dir / "eligibility.csv"
    _write_text(csv_path, pd.DataFrame(rows, columns=ELIGIBILITY_COLUMNS).to_csv(index=False))
    eligibility = _eligibility_payload(rows)
    eligibility["csv_sha256"] = sha256_file(csv_path)
    eligibility_path = run_dir / "eligibility.json"
    _write_json(eligibility_path, eligibility)

    # 5. An eligibility terminal state needs no fold or summary.
    if "status" in eligibility:
        return write_report(run_dir)

    # 6. Preserve completed folds, leaving process interruptions uncaught.
    folds, digests = {}, {}
    seeds = seed_table()
    summary = {"n": eligibility["n"], "eligibility_sha256": sha256_file(eligibility_path), "folds": digests}
    try:
        for embryo in eligibility["eligible"]:
            donors = {name: value for name, value in axes.items() if name != embryo}
            fold = run_fold(embryo, donors, axes[embryo], arm_factory=arm_factory,
                            seeds_by_block=fold_seeds(embryo, seeds))
            path = run_dir / f"fold_{embryo}.json"
            _write_json(path, _record_fold(fold))
            digests[path.name] = sha256_file(path)
            folds[embryo] = fold
        stats = summarize([row for fold in folds.values() for row in fold.rows])
        eligible = set(eligibility["eligible"])
        for label in ("local", "full"):
            _valid_stats(json.loads(_canonical_json(stats[label])), eligible)
        summary.update(status=_statistical_status(stats), **stats)
    except Exception as exc:
        summary.update(status="不可计算", failure=f"{type(exc).__name__}: {exc}")

    # 7. Commit the main result before optional calculations.
    _write_json(run_dir / "summary.json", summary)

    # 8. Each descriptive analysis owns its failure.
    if summary["status"] in STATUSES[:3]:
        _report_only(run_dir, folds, axes, raw_layers, arm_factory, seeds)

    # 9. Render the report and end record using the committed files.
    return write_report(run_dir)


def _bsdtar(*arguments):
    result = subprocess.run(["/usr/bin/bsdtar", *map(str, arguments)], capture_output=True, check=True)
    if result.stderr:
        raise ValueError("bsdtar reported an error")
    return result.stdout


def archive_member_hashes(archive: Path) -> dict[str, str]:
    archive = guard_path(archive)
    names = _bsdtar("-tf", archive).decode("ascii").splitlines()
    expected = {f"{e}.txt" for e in ALL}
    if len(names) != len(expected) or set(names) != expected:
        raise ValueError("Unexpected archive membership")
    return {name: sha256(_bsdtar("-xOf", archive, name)).hexdigest() for name in sorted(names)}


def _lock_checks(checks_dir: Path, commit: str, members):
    relative = ["base_table.json", "names.json", "open_pair.json", "recovery.json", "tests.json",
                "null_summary.json", "alt_summary.json"]
    for series, seeds in (("null", NULL_SEEDS), ("alt", ALT_SEEDS)):
        relative.extend(f"{series}/{seed}.json" for seed in seeds)
    digests = {name: sha256_file(guard_path(checks_dir / name)) for name in relative}
    records = {name: read_json(checks_dir / name) for name in relative}
    base = records["base_table.json"]["base_sha256"]
    for name, record in records.items():
        if record.get("commit") != commit or record.get("dirty") is not False or record.get("base_sha256") != base:
            raise ValueError(f"Inconsistent check provenance: {name}")
    cohort_hashes = {embryo: members[f"{embryo}.txt"] for embryo in ALL}
    for name, record in records.items():
        if name == "open_pair.json":
            expected_inputs = {**{e: cohort_hashes[e] for e in OPEN}, "reference": REFERENCE_SHA256}
        elif name == "tests.json":
            expected_inputs = {"source_commit": commit}
        else:
            expected_inputs = cohort_hashes
        if record.get("input_sha256") != expected_inputs:
            raise ValueError(f"Inconsistent check input digest: {name}")
    for name in ("names", "open_pair", "recovery", "tests", "null_summary"):
        if records[f"{name}.json"].get("passed") is not True:
            raise ValueError(f"Failed check: {name}")
    for series, seeds in (("null", NULL_SEEDS), ("alt", ALT_SEEDS)):
        expected = {str(seed): digests[f"{series}/{seed}.json"] for seed in seeds}
        if records[f"{series}_summary.json"].get("dataset_sha256") != expected:
            raise ValueError(f"Inconsistent {series} summary inputs")
    return base, digests


def build_lock(protocol_path, *, checks_dir=BASE_DIR / "checks", root=RAW_DIR) -> dict:
    protocol_path, checks_dir, root = map(guard_path, (protocol_path, checks_dir, root))
    info = get_git_info(REPO_ROOT)
    if info["dirty"] is not False or not info["commit"]:
        raise ValueError("Lock requires a known commit and clean working tree")
    seeds = seed_table()
    if len(seeds) != len(EVAL) * len(BLOCKS) * M or seeds.seed.duplicated().any():
        raise ValueError("Unexpected or duplicate sampling seeds")
    protocol_sha = sha256_file(protocol_path)
    if protocol_sha != PROTOCOL_SHA256:
        raise ValueError("Protocol digest mismatch")
    reference_sha = sha256_file(REFERENCE_PATH)
    if reference_sha != REFERENCE_SHA256:
        raise ValueError("Reference digest mismatch")
    archive = root / "WT-uncompressed.7z"
    archive_sha = sha256_file(archive)
    if archive_sha != ARCHIVE_SHA256:
        raise ValueError("Archive digest mismatch")
    members = archive_member_hashes(archive)
    for embryo in ALL:
        if sha256_file(track_path(embryo, root)) != members[f"{embryo}.txt"]:
            raise ValueError(f"Extracted member digest mismatch: {embryo}")
    base, checks = _lock_checks(checks_dir, info["commit"], members)
    return {
        "commit": info["commit"], "dirty": False, "protocol_path": str(protocol_path.resolve()),
        "protocol_sha256": protocol_sha, "archive_sha256": archive_sha, "member_sha256": members,
        "open": list(OPEN), "eval": list(EVAL), "numbers": {e: number(e) for e in ALL},
        "seed_sha256": sha256(seeds.to_csv(index=False).encode("utf-8")).hexdigest(),
        "sampling": {"M": M, "blocks": list(BLOCKS), "base": SEED_BASE},
        "model": {"length_grid": list(LENGTH_GRID), "share_grid": SHARE_GRID.tolist(),
                  "min_samples_full_cov": MIN_SAMPLES_FULL_COV},
        "frames": {"dt": DT_DU, "voxel_um": list(VOXEL_UM), "stages": list(STAGES_MIN),
                   "tolerance": FRAME_TOL_MIN, "knn_k": P3_KNN_K},
        "roll": {"rho_eps": du_roll.RHO_EPS, "gauge_eps": du_roll.GAUGE_EPS,
                 "converge_deg": du_roll.CONVERGE_DEG, "max_iter": du_roll.MAX_ITER},
        "verdict_constants": {"min_n": MIN_N, "min_lower": PASS_MIN_LOWER, "delta": PASS_DELTA,
                              "min_blocks": PASS_MIN_BLOCKS},
        "statuses": list(STATUSES), "eligibility_results": list(ELIGIBILITY_RESULTS),
        "base_sha256": base, "check_sha256": checks, "reference_sha256": reference_sha,
        "versions": {**_runtime_versions(), "bsdtar": _bsdtar("--version").decode("utf-8").strip()},
        "marker_path": str((Path(MARKER_PATH) if root.resolve() == RAW_DIR.resolve()
                            else checks_dir.parent / "UNSEALED.json").resolve()),
    }


def write_lock(lock, path) -> str:
    path = guard_path(path, output=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    _write_json(path, lock)
    return sha256_file(path)


def verify_lock(path, expected_sha256, *, checks_dir=BASE_DIR / "checks", root=RAW_DIR) -> dict:
    path = guard_path(path)
    data = path.read_bytes()
    if sha256(data).hexdigest() != expected_sha256:
        raise ValueError("Lock digest mismatch")
    record = _parse_json(data)
    current = build_lock(record["protocol_path"], checks_dir=checks_dir, root=root)
    for key in sorted(record.keys() | current.keys()):
        if _canonical_json(record.get(key)) != _canonical_json(current.get(key)) or (key in record) != (key in current):
            raise ValueError(f"Lock field mismatch: {key}")
    return record
