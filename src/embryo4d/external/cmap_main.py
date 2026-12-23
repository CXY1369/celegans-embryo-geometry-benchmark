"""CMap v2 eligibility, one-time execution, and post-commit descriptions."""

from __future__ import annotations

import csv
import math
import os
import re
import tempfile
from collections import Counter
from dataclasses import dataclass, field, replace
from datetime import datetime
from hashlib import sha256
from io import StringIO
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial.distance import pdist, squareform

from embryo4d.baselines.l0_corr import LENGTH_GRID, SHARE_GRID
from embryo4d.eval.constants import P3_KNN_K, STAGES_MIN
from embryo4d.eval.membrane_free import score_samples

from . import cmap, cmap_final, cmap_run, du_roll
from .cmap_version import V2
from .du_confirm import _canonical_json, _score_main
from .du_uncompressed import _rotate_positions
from .zenodo50 import _END_POINTS

ELIGIBILITY_FIELDS = ("embryo", "serial", "group", "result", "reason")
APPROVAL = re.compile(r".+-cmap-v2-unsealing-approval-claude\.md")
APPROVAL_LINE = re.compile(r"lock_sha256: ([0-9a-f]{64})")
UTC_NAME = re.compile(r"[0-9]{8}T[0-9]{6}Z")
REPORT_ITEMS = (
    ("1", "_describe_1", False), ("2", "_describe_2", False), ("3", "_describe_3", True),
    ("4", "_describe_4", True), ("5", "_describe_5", False), ("6a", "_describe_6a", False),
    ("6b", "_describe_6b", True), ("7", "_describe_7", True), ("8", "_describe_8", False),
)


def _stages(embryo, trajectory):
    return {str(s): entry for s, entry in cmap.frame_table(embryo, trajectory).items()}


def name_frame_tables(root, *, config):
    result = {}
    for embryo in cmap.EVAL:
        names = cmap.read_names(embryo, root=root, version=config)
        if names.anomalies:
            file, line, category = names.anomalies[0]
            raise cmap.CmapFormatError(file, line, category)
        try:
            _, trajectory = cmap.name_frames(embryo, names)
            table = _stages(embryo, trajectory)
        except Exception:
            raise cmap.CmapFormatError(embryo, 0, "name_frames") from None
        if any("frame" not in row for row in table.values()):
            raise cmap.CmapFormatError(embryo, 0, "out_of_tolerance")
        result[embryo] = table
    return result


def check_eligibility(embryo, *, root, access, name_table, config):
    filtered, axes = None, None

    def result(state, reason=""):
        return (dict(embryo=embryo, serial=cmap_run.SERIAL[embryo], group=config.group_of[embryo],
                     result=state, reason=reason), axes if state == "合格" else None, filtered)

    try:
        filtered = cmap.read_coordinates(embryo, root=root, access=access, version=config)
    except Exception:
        return result("技术异常", "row_rule")
    try:
        if filtered.anomalies:
            return result("技术异常", filtered.anomalies[0][2])
        names = cmap.read_names(embryo, root=root, version=config)
        if names.anomalies:
            return result("技术异常", names.anomalies[0][2])
        if not filtered.kept[["frame", "cell"]].reset_index(drop=True).equals(
                names.kept[["frame", "cell"]].reset_index(drop=True)):
            return result("技术异常", "name_mismatch")
        try:
            axes = cmap.axes(embryo, filtered)
        except cmap.AxisGeometryError:
            return result("无法定轴", "axis_geometry")
        if not cmap.chirality_pairs(axes.traj_df)["passed"]:
            return result("手性不合格", "chirality")
        table = _stages(embryo, axes.traj_df)
        if any(row.get("error") == "out_of_tolerance" for row in table.values()):
            return result("阶段覆盖不合格", "out_of_tolerance")
        if _canonical_json(table) != _canonical_json(name_table[embryo]):
            return result("技术异常", "frame_mismatch")
        return result("合格")
    except Exception:
        return result("技术异常", "other")


def atomic_write(path, raw):
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as stream:
        temp = Path(stream.name)
        try:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)
    cmap_final.sync_directory(path.parent)
    return sha256(raw).hexdigest()


def _write_json(path, value):
    return atomic_write(path, _canonical_json(value))


def _approval(path, sha, *, dev_base):
    try:
        if dev_base is None:
            plans = cmap_final.unlinked(cmap.REPO_ROOT / "docs/plans")
            path = cmap_final.proper_path(path, under=plans)
            cmap_final.demand(path.parent == plans and APPROVAL.fullmatch(path.name), "approval path")
        else:
            path = cmap_final.dev_path(path, dev_base)
        cmap_final.demand(path.is_file(), "approval file missing")
        raw = path.read_bytes()
        matches = [match.group(1) for line in raw.decode("utf-8").splitlines()
                   if (match := APPROVAL_LINE.fullmatch(line))]
        cmap_final.demand(matches == [sha], "approval lock SHA-256")
        return sha256(raw).hexdigest()
    except (OSError, RuntimeError, ValueError):
        raise cmap_final.LockError("invalid approval file") from None


def _run_paths(run_dir, cfg, dev_base):
    marker = cfg.marker_path if dev_base is None else dev_base / "dev-marker.json"
    parent = (cfg.base_dir if dev_base is None else dev_base) / "run"
    run_dir = cmap_final.proper_path(run_dir, under=parent)
    cmap_final.demand(run_dir.parent == parent and UTC_NAME.fullmatch(run_dir.name), "invalid run directory")
    datetime.strptime(run_dir.name, "%Y%m%dT%H%M%SZ")
    if os.path.lexists(marker) or os.path.lexists(run_dir) or (dev_base is None and os.path.lexists(parent)):
        raise FileExistsError("marker or run directory already exists")
    return run_dir, marker


def _eligibility_commit(run_dir, rows, name_table, cfg, lock_sha, approval_sha):
    stream = StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=ELIGIBILITY_FIELDS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    csv_sha = atomic_write(run_dir / "eligibility.csv", stream.getvalue().encode("utf-8"))
    eligible = [row["embryo"] for row in rows if row["result"] == "合格"]
    first = dict(eligible=eligible, n=len(eligible), k=len({cfg.group_of[e] for e in eligible}),
                 stages=name_table, csv_sha256=csv_sha, lock_sha256=lock_sha, approval_sha256=approval_sha)
    if any(row["result"] == "技术异常" for row in rows):
        first["status"] = "不可计算"
    elif first["n"] < cmap_run.MIN_N:
        first["status"] = "不完整"
    return first, _write_json(run_dir / "eligibility.json", first)


def _finite_scores(rows):
    fields = ("p3_local_by_stage", "p3_full_by_stage", "n_edges_by_stage")
    return all(all(math.isfinite(number) for number in row[field].values()) for row in rows for field in fields)


def _calculate(run_dir, first, eligibility_sha, axes, cfg):
    eligible = first["eligible"]
    records, folds_sha, plans, seeds = {}, {}, [], None
    second = dict(n=first["n"], k=first["k"], eligibility_sha256=eligibility_sha, folds_sha256=folds_sha)
    try:
        plans = cmap_run.folds(eligible, version=V2)
        cmap_run.check_folds(plans, eligible, V2)
        seeds = cmap_run.seed_table(version=cfg)
        for fold in plans:
            result = cmap_run.run_fold(fold, axes, seeds=seeds, dt=None, angles=None, describe=False, version=V2)
            if not _finite_scores(result.record["rows"]):
                raise ValueError("nonfinite")
            path = run_dir / f"fold_{fold.group}.json"
            folds_sha[path.name] = _write_json(path, result.record)
            records[fold.group] = result.record
        stats = cmap_run.aggregate(records.values(), eligible=eligible, version=V2)
        if any(not math.isfinite(stats[metric]["mean_diff"]) for metric in _END_POINTS):
            raise ValueError("nonfinite")
        second.update(status=cmap_run.status(stats["local_um"]), **stats)
    except Exception as error:
        second.update(status="不可计算", error=type(error).__name__)
    _write_json(run_dir / "summary.json", second)
    return second, plans, seeds


def read_commits(run_dir, stages):
    raw = (run_dir / "eligibility.csv").read_bytes()
    first = (run_dir / "eligibility.json").read_bytes()
    summary = run_dir / "summary.json"
    second = summary.read_bytes() if summary.is_file() else None
    records = {path.name: path.read_bytes() for path in run_dir.glob("fold_*.json")} if second is not None else {}
    return cmap_run.validate_commit_points(raw, first, second, records, expected_stages=stages, version=V2)


@dataclass
class _Descriptions:
    run_dir: Path
    root: Path
    config: object
    folds: list
    seeds: object
    axes: dict
    filtered: dict
    stages: dict
    records: dict
    replay: dict = field(default_factory=dict)


class DescriptionUnavailable(ValueError):
    def __init__(self, details):
        super().__init__(str(details))
        self.details = details


def _p0(data):
    for fold in data.folds:
        rerun = cmap_run.run_fold(fold, data.axes, seeds=data.seeds, dt=None, angles=None,
                                   describe=True, version=V2)
        rows, committed = rerun.record["rows"], data.records[fold.group]["rows"]
        def scoring_values(scoring_rows):
            return [{key: value for key, value in row.items() if key != "seconds"} for row in scoring_rows]

        if (not _finite_scores(rows) or not _finite_scores(committed)
                or _canonical_json(scoring_values(rows)) != _canonical_json(scoring_values(committed))):
            raise DescriptionUnavailable("rerun_mismatch")
        data.replay[fold.group] = rerun.reporting


def _deltas(data):
    return {(row["embryo"], row["block"]): row["local_um"]
            for record in data.records.values() for row in record["deltas"]}


def _describe_1(data):
    deltas = _deltas(data)
    result = {}
    for removed in sorted({e for e, _ in deltas}):
        stats = cmap_run.summarize({key: v for key, v in deltas.items() if key[0] != removed}, version=data.config)
        result[removed] = dict(stats, status=cmap_run.status(stats))
    return result


def _describe_2(data):
    return {
        g: {"donor_count": len(r["donors"]), "ell": r["ell"], "ell_at_bound": r["ell"] in (LENGTH_GRID[0], LENGTH_GRID[-1]),
            "shares_zero": sum(v == 0 for v in r["share"].values()),
            "shares_at_cap": sum(v == SHARE_GRID[-1] for v in r["share"].values()),
            "fit_diagnostics": r["fit_diagnostics"], "angles": r["angles"], "templates": r["templates"]}
        for g, r in data.records.items()
    }


def _row_counts(data, embryo, stage):
    frame = data.stages[embryo][str(stage)]["frame"]
    path = data.root / embryo / cmap._filename(embryo, frame)
    if data.config is not V2:
        path = cmap_final.dev_path(path, cmap_final.dev_directory(data.config))
    rows = cmap._read_file(path, coordinates=False, version=data.config)
    distinct = {row.name for row in rows if cmap._classify(row)[0] == "reject"}
    counts = data.filtered[embryo].counts[frame]
    return dict(kept=counts["kept"], kept_by_note=dict(counts["kept_by_note"]),
                blank_by_note=dict(counts["blank_by_note"]),
                rejected_rows=counts["rejected_rows"], rejected_names=len(distinct))


def _neighbor_gap(points):
    if len(points) < P3_KNN_K + 2:
        return None
    ordered = np.sort(squareform(pdist(points)), axis=1)
    return float(np.min(ordered[:, P3_KNN_K + 1] - ordered[:, P3_KNN_K]))


def _describe_3(data):
    result = {}
    for group, prepared in data.replay.items():
        context = prepared["context"]
        committed = data.records[group]
        hashes = {row["embryo"]: row["edges_sha256"] for row in committed["rows"]}
        for embryo, (query, _) in prepared["queries"].items():
            result[embryo] = tables = {}
            for stage in STAGES_MIN:
                means, truth = context.graph_means[stage], query.truth[stage]
                nodes = sorted(means.keys() & truth.keys())
                tables[stage] = dict(_row_counts(data, embryo, stage), graph_nodes=len(nodes),
                                     scored_edges=len(query.edges[stage]), r_s_centered_um=context.rs_map[stage],
                                     held_only_cells=len(truth.keys() - means.keys()),
                                     edges_sha256=sha256(_canonical_json(query.edges[stage])).hexdigest(),
                                     all_stages_edges_sha256=hashes[embryo],
                                     min_neighbor_6_7_gap_um=_neighbor_gap([means[cell] for cell in nodes]))
    embryo_notes = {}
    for embryo, filtered in data.filtered.items():
        if filtered is None:
            continue
        counts = {key: Counter() for key in ("kept_by_note", "blank_by_note", "rejected_by_note")}
        for frame in filtered.counts.values():
            for key, counter in counts.items():
                counter.update(frame[key])
        embryo_notes[embryo] = {key: dict(counter) for key, counter in counts.items()}
    return {"by_stage": result, "by_embryo_note_counts": embryo_notes}


def _describe_4(data):
    deltas = _deltas(data)
    results = {}
    for replay in data.replay.values():
        context = replay["context"]
        for embryo, (query, _) in replay["queries"].items():
            distances = {}
            for stage in STAGES_MIN:
                truth, mean = query.truth[stage], context.graph_means[stage]
                cells = sorted(truth.keys() & mean.keys())
                if len(cells) < 2:
                    distances[stage] = "不可用"
                    continue
                left, right = (np.array([points[c] for c in cells]) for points in (truth, mean))
                offset = (left - left.mean(axis=0)) - (right - right.mean(axis=0))
                distances[stage] = float(np.sqrt(np.mean(np.sum(offset**2, axis=1))))
            valid = [value for value in distances.values() if isinstance(value, float)]
            results[embryo] = dict(by_stage_um=distances, valid_stages=len(valid), unavailable_stages=len(STAGES_MIN)-len(valid),
                                   mean_distance_um=math.fsum(valid)/len(valid) if valid else "不可用",
                                   d_e_um=math.fsum(deltas[embryo, b] for b in cmap_run.BLOCKS)/len(cmap_run.BLOCKS))
    return results


def _describe_5(data):
    deltas = _deltas(data)
    summary = cmap_run.summarize(deltas, version=data.config)["by_embryo"]
    manual = {"WT_Sample1", "WT_Sample7"}
    return {"S1_S7": {e: v for e, v in summary.items() if e in manual},
            "others": {e: v for e, v in summary.items() if e not in manual}}


def _recalculate(data, axes, *, deroll=True):
    records = [cmap_run.run_fold(fold, axes, seeds=data.seeds, dt=None, angles=None, deroll=deroll,
                                 describe=False, version=V2).record for fold in data.folds]
    return records, _description_summary(records, axes)


def _description_summary(records, axes):
    stats = cmap_run.aggregate(records, eligible=axes, version=V2)
    return dict(stats["local_um"], status=cmap_run.status(stats["local_um"]))


def _describe_6a(data):
    return _recalculate(data, data.axes, deroll=False)[1]


def _sample_dicts(query, draws):
    return {stage: [dict(zip(sorted(query.truth[stage]), draw, strict=True)) for draw in samples]
            for stage, samples in draws.items()}


def _describe_6b(data):
    records = []
    for fold in data.folds:
        prepared = data.replay[fold.group]
        context, angles = prepared["context"], prepared["angles"]
        rows = []
        for query, blocks in prepared["queries"].values():
            for block, arms in blocks.items():
                aligned = {}
                for arm, draws in arms.items():
                    stages = {}
                    for stage, samples in _sample_dicts(query, draws).items():
                        rotated = []
                        for sample in samples:
                            xyz = np.array(list(sample.values()))
                            centered = dict(zip(sample, xyz - xyz.mean(axis=0), strict=True))
                            fit = du_roll.roll_angle(centered, angles.templates[stage])
                            if fit.angle is None:
                                raise DescriptionUnavailable("sample_angle")
                            rotated.append(_rotate_positions(centered, fit.angle))
                        stages[stage] = rotated
                    aligned[arm] = stages
                rows.extend(_score_main(context, query, block, aligned))
        committed = data.records[fold.group]
        records.append(dict(committed, r_s_centered_um=context.rs_map, rows=rows))
    return _description_summary(records, data.axes)


def _energy_components(samples, truth, edges):
    if not edges:
        raise DescriptionUnavailable("no_scoring_edges")
    names = {cell: index for index, cell in enumerate(sorted(truth))}
    errors, dispersions = [], []
    for left, right in edges:
        observed = truth[left] - truth[right]
        relative = samples[:, names[left]] - samples[:, names[right]]
        errors.append(float(np.linalg.norm(relative - observed, axis=1).mean()))
        dispersions.append(float(pdist(relative).mean()))
    return float(np.mean(errors)), float(np.mean(dispersions))


def _describe_7(data):
    output = {}
    for group, prepared in data.replay.items():
        context = prepared["context"]
        rows = {(r["embryo"], r["generator"], r["block"]): r for r in data.records[group]["rows"]}
        for embryo, (query, blocks) in prepared["queries"].items():
            output[embryo] = per_arm = {}
            for arm in cmap_run.ARMS:
                diagnostics = []
                stages = {stage: [] for stage in STAGES_MIN}
                for block, arms in blocks.items():
                    main = rows[embryo, arm, block]
                    draws = arms[arm]
                    for stage, samples in draws.items():
                        if len(samples) != cmap_run.M:
                            raise DescriptionUnavailable("sample_count")
                        e, a = _energy_components(samples, query.truth[stage], query.edges[stage])
                        reference = context.rs_map[stage] * main["p3_local_by_stage"][str(stage)]
                        if not math.isfinite(e - a / 2) or abs(e - a / 2 - reference) > 1e-9:
                            raise DescriptionUnavailable("p3_equivalence")
                        stages[stage].append((e, a))
                    score, = score_samples({arm: _sample_dicts(query, draws)}, query.truth, query.edges,
                                           context.rs_map, context.real_nn_p01, query.n_cells, embryo=embryo, r_name=None)
                    diagnostics.append([score["coverage_90_macro"], score["width_90_um_macro"],
                                        float(np.mean(list(score["rmse_norm_by_stage"].values())))])
                stage_results = {s: dict(zip(("error_um", "dispersion_um"), np.mean(values, axis=0).tolist()))
                                 for s, values in stages.items()}
                e_mean, a_mean = np.mean([list(x.values()) for x in stage_results.values()], axis=0)
                per_arm[arm] = dict(by_stage=stage_results, error_um=float(e_mean), dispersion_um=float(a_mean),
                                    **dict(zip(("coverage_90", "width_90", "rmse_norm"),
                                               np.mean(diagnostics, axis=0).tolist(), strict=True)))
    return output


def _edge_counts(records):
    return {row["embryo"]: row["n_edges_by_stage"]
            for record in records for row in record["rows"]}


def _require_births(axis, table):
    cells = cmap.tables(axis).cells_df.set_index("cell")
    traj = axis.traj_df
    initial = set(traj.loc[traj.frame == axis.frame_t0, "cell"])
    frames = {row["frame"] for row in table.values()}
    required = set(traj.loc[traj.frame.isin(frames), "cell"]) - initial
    if not required <= set(cells.index) or not np.isfinite(cells.loc[sorted(required), "birth_t_min"]).all():
        raise DescriptionUnavailable("nonfinite_birth")


def _describe_8(data):
    axes, stages, failures = {}, {}, {}
    for embryo in data.axes:
        original = data.filtered[embryo]
        kept = original.kept.loc[original.kept.note_kind.ne("Filtered")].copy()
        try:
            axis = cmap.axes(embryo, replace(original, kept=kept))
            table = _stages(embryo, axis.traj_df)
            if any("frame" not in row for row in table.values()):
                raise DescriptionUnavailable("out_of_tolerance")
            _require_births(axis, table)
            axes[embryo], stages[embryo] = axis, table
        except DescriptionUnavailable as error:
            failures[embryo] = error.details
        except Exception as error:
            failures[embryo] = type(error).__name__
    if failures:
        raise DescriptionUnavailable(failures)
    records, summary = _recalculate(data, axes)
    before, after = _edge_counts(data.records.values()), _edge_counts(records)
    return dict(summary=summary, changes={e: {"stages_before": data.stages[e], "stages_after": stages[e],
                                              "edges_before": before[e], "edges_after": after[e]} for e in axes},
                note="差异包含评分对象的变化，不能归因于这些行的定位质量；不是第二个登记结论")


def report_only(data):
    replay_ok = True
    try:
        _p0(data)
    except Exception:
        replay_ok = False
    outcomes = {}
    directory = data.run_dir / "report_only"
    directory.mkdir(exist_ok=False)
    for number, function, need_replay in REPORT_ITEMS:
        try:
            if need_replay and not replay_ok:
                raise DescriptionUnavailable("rerun_mismatch")
            record = {"status": "完成", "result": globals()[function](data)}
        except DescriptionUnavailable as error:
            record = {"status": "不可用", "error": error.details}
        except Exception as error:
            record = {"status": "不可用", "error": type(error).__name__}
        _write_json(directory / f"{number}.json", record)
        outcomes[number] = record["status"] == "完成"
    return outcomes


def _protocol_text():
    files = tuple(V2.protocols)
    final_text = (cmap.REPO_ROOT / files[0]).read_text(encoding="utf-8")
    amendment = (cmap.REPO_ROOT / files[1]).read_text(encoding="utf-8")
    v2 = (cmap.REPO_ROOT / files[2]).read_text(encoding="utf-8")
    disclosures = v2.split("## 4. 披露", 1)[1].split("## 5.", 1)[0]
    disclosure_bullets = [line for line in disclosures.splitlines() if line.startswith("- ")]
    limitations = final_text.split("## 7. 已知局限", 1)[1].split("## 8.", 1)[0]
    original_limits = [line for line in limitations.splitlines() if line.startswith("- ")]
    amendment_limit = next(line for line in amendment.splitlines() if line.startswith("- **第 7 节**增加"))
    return disclosure_bullets[:6], [original_limits[0], *original_limits[3:], amendment_limit]


def _report(path, decision, outcomes):
    state = decision["status"]
    lines = [state, "", f"CMap V2 {state}。Du 压片外部确认 **不过**（+0.0024，9/21）。"
             "Du 未压片组内 **过关**（−0.0098，7/8）。Zenodo 50 未检验。"]
    if decision["summary_valid"] and state in cmap_final.NUMERICAL:
        summary = cmap_final.json_record((path / "summary.json").read_bytes(), "summary")
        lines += ["", "## 主表与描述量", "",
                  "| 读数 | 微米 | 归一化 |", "|---|---:|---:|"]
        left, right = summary["local_um"], summary["local_normalized"]
        for key, title in (("mean_diff", "均差"), ("n_lower", "下降胚数"), ("n", "合格胚数"),
                           ("k", "非空组数"), ("group_equal_mean", "组等权均差"),
                           ("cluster_se", "聚类标准误"), ("upper_95", "单侧上界"),
                           ("group_flip_fraction", "整组翻号比例")):
            lines.append(f"| {title} | {left[key]} | {right[key]} |")
        for field, name in (("by_embryo", "胚"), ("block_means", "块"), ("group_means", "组"),
                            ("window_means", "时间窗")):
            lines.extend(f"| {name} {key} | {value} | {right[field][key]} |" for key, value in left[field].items())
        lines += [f"| 判定或对照读数 | {state} | {summary['normalized_comparison_status']} |"]
        if left["mean_diff"] * right["mean_diff"] < 0:
            lines += ["", f"两种口径异号。微米均差为 {left['mean_diff']}，归一化均差为 {right['mean_diff']}。"]
        for metric in ("full_um_per_cell", "full_normalized"):
            lines += ["", f"### 全向量 P3（{metric}）", "", "| 读数 | 值 |", "|---|---|",
                      *(f"| {key} | {value} |" for key, value in summary[metric].items())]
    else:
        lines += ["", "## 主表与描述量", "", "不可用。"]
    disclosures, limits = _protocol_text()
    lines += ["", "## 披露", "", *disclosures, "", "## 已知局限", "", *limits,
              "- 按日期分组时，排除一胚后仍可能有只剩 5 个供体的折（v2 第 1.1 节）。",
              "", "## 只报告项", "", "| 项 | 完成情况 | 用途 |", "|---|---|---|"]
    for item, _, _ in REPORT_ITEMS:
        value = f"[完成](report_only/{item}.json)" if outcomes.get(item) else "不可用"
        lines.append(f"| {item} | {value} | 只报告，不改主状态 |")
    lines += ["", "逐键完整性依赖 B1 当时 `validate_recovery` 的键集校验（`cmap_synth.py:566`），锁不能事后重建。",
              "", "冻结前未读这 8 个 CMap 评测胚的坐标数值。", ""]
    atomic_write(path / "report.md", "\n".join(lines).encode("utf-8"))


def execute(*, lock_path, lock_sha256, approval_path, run_dir, root=cmap.RAW_DIR, config=None):
    start = perf_counter()
    cfg = V2 if config is None else config
    lock = cmap_final.verify_lock(lock_path, lock_sha256, version=V2, root=root, config=config)
    dev_base = cmap_final.dev_directory(cfg) if config is not None else None
    if dev_base is not None:
        root = cmap_final.dev_path(root, dev_base)
    else:
        root = cmap_final.unlinked(root)
    approval_sha = _approval(approval_path, lock_sha256, dev_base=dev_base)
    name_table = name_frame_tables(root, config=cfg)
    cmap_final.demand(_canonical_json(name_table) == _canonical_json(lock["name_frames"]), "name frame table changed")
    run_dir, marker = _run_paths(run_dir, cfg, dev_base)
    options = {} if dev_base is None else {"marker_path": marker}
    access = cmap.open_once(lock_path, lock_sha256, version=V2, root=root, **options)
    run_dir.mkdir(parents=True, exist_ok=False)
    rows, axes, filtered = [], {}, {}
    for embryo in cmap.EVAL:
        row, axis, material = check_eligibility(embryo, root=root, access=access, name_table=name_table, config=cfg)
        rows.append(row)
        filtered[embryo] = material
        if row["result"] == "合格":
            axes[embryo] = axis
    first, eligibility_sha = _eligibility_commit(run_dir, rows, name_table, cfg, lock_sha256, approval_sha)
    seeds, folds, outcomes = None, [], {}
    if "status" in first:
        decision = read_commits(run_dir, name_table)
        mismatch = not decision["eligibility_valid"] or decision["status"] != first["status"]
    else:
        second, folds, seeds = _calculate(run_dir, first, eligibility_sha, axes, cfg)
        decision = read_commits(run_dir, name_table)
        mismatch = not decision["summary_valid"] or decision["status"] != second["status"]
        if not mismatch and decision["status"] in cmap_final.NUMERICAL:
            records = {fold.group: cmap_final.json_record((run_dir / f"fold_{fold.group}.json").read_bytes(), "fold")
                       for fold in folds}
            outcomes = report_only(_Descriptions(run_dir, root, cfg, folds, seeds, axes, filtered, name_table, records))
    outcomes = {number: outcomes.get(number, False) for number, _, _ in REPORT_ITEMS}
    _report(run_dir, decision, outcomes)
    end = dict(status=decision["status"], commit_check=decision, report_only=outcomes, seconds=perf_counter()-start,
               commit_b2=lock["commit_b2"], lock_sha256=lock_sha256, approval_sha256=approval_sha)
    if mismatch:
        end["commit_check_mismatch"] = True
    cmap_final.exclusive_write(run_dir / "end.json", _canonical_json(end))
    if dev_base is not None:
        return dict(end, development={"axes": axes, "filtered": filtered, "seeds": seeds, "folds": folds})
    return end
