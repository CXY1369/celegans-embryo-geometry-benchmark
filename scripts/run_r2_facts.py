#!/usr/bin/env python3
"""Measure the six CShaper segmentation facts in the Round 2 F1 plan."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from embryo4d.audit import seg_facts as facts
from embryo4d.config import load_config
from embryo4d.io.cshaper import (
    list_segcell_files,
    read_name_dictionary,
    read_segcell_labels,
    read_stat_csv,
)
from embryo4d.manifest import hash_paths

FIXED_FRAMES = {"Sample04": {26, 75, 118}, "Sample11": {33, 85, 134}}
AREA_BANDS = (("<1", 0, 1), ("1–5", 1, 5), ("5–20", 5, 20), ("≥20", 20, np.inf))
COVERAGE_FLAGS = ("sets_equal", "strict_equal", "pass_10", "pass_05")
EXCLUDED = ("excluded_fg_frac", "fg_unnamed_frac", "fg_lag_frac", "fg_other_frac")
FOREGROUND = (
    "fg_volume_over_ellipsoid", "fg_outside_frac",
    "fg_outside_axis1_frac", "fg_outside_axis2_frac", "fg_outside_axis3_frac",
)
RADIUS = ("radius_median", "radius_p90", "radius_p99", "radius_max")
ADJ_COLUMNS = (
    "embryo", "frame", "candidate", "n_pairs", "count_sum", "n_pairs_ge_1",
    "n_pairs_ge_3", "n_zero_multi",
)
ADJ_STAT_COLUMNS = (
    "embryo", "frame", "candidate", "stat_rows_outside",
    *facts.compare_pairs(None, None, "adj6"),
)
ZERO_COLUMNS = (
    "embryo", "frame", "connected_out", "k", "class", "n_voxels",
    "volume_um3", "over_fg_voxels", "between_candidates",
)
ANOMALY_COLUMNS = ("embryo", "frame", "type", "detail")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def coverage_by_stage(coverage: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (embryo, stage), group in coverage.groupby(["embryo", "stage"], sort=False):
        if stage == "<4":
            continue
        rows.append({
            "embryo": embryo, "stage": stage, "n_frames": len(group),
            **{f"n_{key}": int(group[key].sum()) for key in COVERAGE_FLAGS},
            "excluded_fg_frac_median": group["excluded_fg_frac"].median(),
            "excluded_fg_frac_max": group["excluded_fg_frac"].max(),
            **facts.middle_frames(group),
        })
    return pd.DataFrame.from_records(rows, columns=[
        "embryo", "stage", "n_frames", *(f"n_{key}" for key in COVERAGE_FLAGS),
        "excluded_fg_frac_median", "excluded_fg_frac_max",
        "mid_pass_frame", "mid_frame", "mid_frame_pass_10",
    ]).astype({"mid_pass_frame": "Int64"})


def nuclei_by_stage(nuclei: pd.DataFrame) -> pd.DataFrame:
    nuclei = nuclei[nuclei["stage"] != "<4"]
    return nuclei.groupby(["embryo", "stage"], sort=False, as_index=False).agg(
        n_frames=("frame", "size"), n_nuc_sum=("n_nuc", "sum"),
        n_nuc_rows_sum=("n_nuc_rows", "sum"), n_nuc_outside_sum=("n_nuc_outside", "sum"),
        **{f"{key}_frame_median": (key, "median") for key in ("nuc_outside_frac", *RADIUS)},
    )


def add_fixed_frame(tables, key, labels, coverage, stat):
    counts = facts.neighbor_pairs(labels)
    zeros = facts.zero_neighbors(labels)
    counts["shared_zero"] = zeros.shared_pairs
    zero_grid = facts.zero_classes(labels, zeros)
    between = sum(row[2] for row in zero_grid)
    fg = coverage.metrics["fg_voxels"]
    for connected, values in zip((True, False), zero_grid):
        names = ("outside_deep", "outside_single", "outside_between") if connected else (
            "inside_deep", "inside_single", "inside_between"
        )
        for k, name, count in zip(("0", "1", "≥2"), names, values):
            tables["zero_classes"].append({
                **key, "connected_out": connected, "k": k, "class": name, "n_voxels": count,
                "volume_um3": count * facts.VOXEL_UM ** 3,
                "over_fg_voxels": facts.ratio(count, fg), "between_candidates": between,
            })

    named = coverage.labels_by_name
    frame = key["frame"]
    valid = named is not None and frame in stat.frame_ids
    stat_named = stat.named_pairs(frame, coverage.names) if valid else None
    rows_outside = stat.rows_outside(coverage.names) if valid else np.nan
    by_label = {label: name for name, label in named.items()} if valid else {}
    for method, pairs in counts.items():
        shared = method == "shared_zero"
        tables["adjacency"].append({
            **key, "candidate": method, "n_pairs": len(pairs), "count_sum": sum(pairs.values()),
            "n_pairs_ge_1": len(pairs) if shared else np.nan,
            "n_pairs_ge_3": sum(count >= 3 for count in pairs.values()) if shared else np.nan,
            "n_zero_multi": zeros.n_zero_multi if shared else np.nan,
        })
        candidate = {
            tuple(sorted((by_label[a], by_label[b]))): count
            for (a, b), count in pairs.items() if a in by_label and b in by_label
        } if valid else None
        tables["adjacency_vs_stat"].append({
            **key, "candidate": method, "stat_rows_outside": rows_outside,
            **facts.compare_pairs(candidate, stat_named, method),
        })


def stat_frame_row(key, stat, nuclei, coverage, stage):
    frame = key["frame"]
    raw = stat.raw_frame(frame)
    seg_names = coverage.names if coverage is not None else None
    common = seg_names & nuclei if coverage is not None and coverage.labels_by_name is not None else None
    known_common_count = coverage.metrics["n_common"] if coverage is not None else None
    compared = {
        "n_rows_positive": np.nan, "n_rows_zero": np.nan, "n_rows_nan": np.nan,
        "n_t": np.nan, "t_equals_s": np.nan, "t_equals_n": np.nan,
        "n_t_only_vs_s": np.nan, "n_s_only_vs_t": np.nan,
        "n_t_only_vs_n": np.nan, "n_n_only_vs_t": np.nan,
    }
    if raw is not None:
        names = stat.table_names(raw)
        compared.update(
            n_rows_positive=int((raw > 0).sum()), n_rows_zero=int((raw == 0).sum()),
            n_rows_nan=int(np.isnan(raw).sum()), n_t=len(names), t_equals_n=names == nuclei,
            n_t_only_vs_n=len(names - nuclei), n_n_only_vs_t=len(nuclei - names),
        )
        if seg_names is not None:
            compared.update(
                t_equals_s=names == seg_names, n_t_only_vs_s=len(names - seg_names),
                n_s_only_vs_t=len(seg_names - names),
            )
    states = stat.record_states(frame, common)
    if known_common_count is not None:
        states["n_common_pairs"] = known_common_count * (known_common_count - 1) // 2
    return {**key, "stage": stage, **compared, **states}


def add_stat_tables(tables, embryo, stat, seg_frames):
    seg_frames = set(seg_frames)
    missing = sorted(seg_frames - stat.frame_ids)
    extra = sorted(stat.frame_ids - seg_frames)
    tables["stat_table"].append({
        "embryo": embryo, "frame_columns_equal": not missing and not extra,
        "n_seg_frames": len(seg_frames), "n_stat_frames": len(stat.frame_ids),
        "missing_frames": json.dumps(missing), "extra_frames": json.dumps(extra),
        "n_self_rows": stat.n_self_rows, "n_duplicate_pairs": stat.n_duplicate_pairs,
        "n_value_conflicts": len(stat.conflicts),
    })
    for frame, pair, values in stat.conflicts:
        tables["anomalies"].append({
            "embryo": embryo, "frame": frame, "type": "conflicting_stat_pair",
            "detail": json.dumps({"pair": pair, "values": values}, ensure_ascii=False),
        })
    grid_rows = tables["stat_grid"]
    grid_rows.append({
        "embryo": embryo, "scope": "embryo", "frame": None, "area_band": "all",
        **facts.grid_stats(stat.raw),
    })
    for band, low, high in AREA_BANDS:
        grid_rows.append({
            "embryo": embryo, "scope": "embryo", "frame": None, "area_band": band,
            **facts.grid_stats(stat.raw[(stat.raw >= low) & (stat.raw < high)]),
        })


def audit_embryo(tables, embryo, paths, cfg, name_dict, trajectories, events):
    derived = cfg.derived_dir
    transform_path = derived / "transforms" / f"{embryo}.json"
    envelope_path = derived / "m1" / "embryo_envelope" / f"{embryo}.json"
    stat_path = cfg.dataset_g_dir / embryo / f"{embryo}_Stat.csv"
    paths.extend((transform_path, envelope_path, stat_path))
    transform = read_json(transform_path)
    t0 = read_json(envelope_path)["t0"]
    stat = facts.StatPairs(read_stat_csv(stat_path))
    seg_frames = list_segcell_files(cfg.dataset_g_dir, embryo)
    add_stat_tables(tables, embryo, stat, seg_frames)

    embryo_events = events.loc[events["embryo"] == embryo, ["mother", "daughter_1", "daughter_2"]]
    daughters = {
        row.mother: (row.daughter_1, row.daughter_2) for row in embryo_events.itertuples(index=False)
    }
    embryo_trajectories = trajectories[trajectories["embryo"] == embryo]
    nuc_frames = dict(tuple(embryo_trajectories.groupby("frame", sort=False)))
    fixed = FIXED_FRAMES.get(embryo, set())
    for frame in sorted(seg_frames.keys() | nuc_frames.keys() | stat.frame_ids):
        key = {"embryo": embryo, "frame": int(frame)}
        rows = nuc_frames.get(frame)
        names = rows["cell"].tolist() if rows is not None else []
        nuclei = set(names)
        stage = facts.stage(len(nuclei))
        if frame in seg_frames or rows is not None:
            points = rows[["ap", "lr", "dv"]].to_numpy() if rows is not None else np.empty((0, 3))
            tables["nuclei_envelope"].append({
                **key, "n_nuc": len(nuclei), "stage": stage, **facts.nuclei_envelope(points, t0),
            })
        coverage = None
        if frame in seg_frames:
            labels = read_segcell_labels(seg_frames[frame])
            positive = labels > 0
            label_counts = np.bincount(labels[positive])
            counts = {int(i): int(label_counts[i]) for i in np.flatnonzero(label_counts)}
            coverage = facts.coverage(counts, name_dict, names, daughters)
            tables["coverage"].append({**key, **coverage.metrics})
            for kind, details in coverage.anomalies.items():
                tables["anomalies"].append({
                    **key, "type": kind, "detail": json.dumps(details, ensure_ascii=False),
                })
            indices = np.argwhere(positive)
            tables["foreground_envelope"].append({
                **key, "stage": stage, **facts.foreground_envelope(indices, transform, t0),
            })
            if frame in fixed:
                add_fixed_frame(tables, key, labels, coverage, stat)

        tables["stat_pairs"].append(stat_frame_row(key, stat, nuclei, coverage, stage))
        raw = stat.raw_frame(frame)
        if raw is not None:
            tables["stat_grid"].append({
                **key, "scope": "frame", "area_band": "all", **facts.grid_stats(raw),
            })
    print(f"{embryo}  SegCell {len(seg_frames)} 帧", flush=True)


def _display(value):
    if pd.isna(value):
        return "NA"
    if isinstance(value, (float, np.floating)):
        return f"{value:.6g}"
    return str(value)


def _markdown(columns, rows):
    def line(values):
        return "| " + " | ".join(_display(value) for value in values) + " |"

    return "\n".join([line(columns), line(["---"] * len(columns)), *(line(row) for row in rows)])


def _median_iqr(values):
    clean = values.dropna().astype(float)
    if not len(clean):
        return "NA (0)"
    q1, median, q3 = clean.quantile([0.25, 0.5, 0.75])
    return f"{median:.6g} [{q1:.6g}, {q3:.6g}] ({len(clean)})"


def _stage_summary(table, columns, aggregate, extra_columns=()):
    rows = []
    for stage in facts.STAGES:
        selected = table[table["stage"] == stage]
        per_embryo, extras = aggregate(selected.groupby("embryo", sort=False))
        rows.append([stage, *extras, *(_median_iqr(per_embryo[col]) for col in columns)])
    headers = ["阶段", *extra_columns, *columns]
    early = "，".join(f"`{key}` {value}" for key, value in zip(headers[1:], rows[0][1:]))
    return _markdown(headers, rows[1:]) + "\n\n**<4 个核**  " + early


def _table(frame, columns):
    return _markdown(columns, frame.loc[:, list(columns)].itertuples(index=False, name=None))


def _coverage_summary(grouped):
    pass_count = 0
    mid_count = 0
    for _, group in grouped:
        middle = facts.middle_frames(group)
        pass_count += middle["mid_pass_frame"] is not None
        mid_count += middle["mid_frame_pass_10"]
    result = grouped[list(COVERAGE_FLAGS)].mean()
    return result.join(grouped[list(EXCLUDED)].median()), [grouped.ngroups, pass_count, mid_count]


def _state_summary(grouped):
    columns = [*facts.PAIR_STATES, "n_decidable"]
    counts = grouped[columns].sum(min_count=1)
    denominator = counts[list(facts.PAIR_STATES)].sum(axis=1, min_count=len(facts.PAIR_STATES))
    return counts.div(denominator.where(denominator > 0), axis=0), []


def write_summary(out, tables, embryos, elapsed):
    coverage = tables["coverage"]
    nuclei = tables["nuclei_envelope"]
    foreground = tables["foreground_envelope"]
    stat_pairs = tables["stat_pairs"]
    adj = tables["adjacency"].merge(tables["adjacency_vs_stat"], on=["embryo", "frame", "candidate"])
    zero = tables["zero_classes"]
    anomaly = tables["anomalies"]["type"].value_counts().sort_index()
    grid = tables["stat_grid"]
    embryo_grid = grid[grid["scope"] == "embryo"]
    grid_sum = embryo_grid.groupby(["embryo", "area_band"])[["n_grid", "n_positive"]].sum()
    grid_frac = grid_sum["n_grid"].div(grid_sum["n_positive"].where(grid_sum["n_positive"] > 0))
    grids = [
        (band, _median_iqr(grid_frac[grid_frac.index.get_level_values("area_band") == band]))
        for band in ("all", *(band for band, _, _ in AREA_BANDS))
    ]

    sections = [
        "# 第二轮 F1　CShaper 分割事实核对",
        f"胚胎 {len(embryos)} 个，SegCell {len(coverage):,} 帧，核椭球表 {len(nuclei):,} 帧，"
        f"用时 {elapsed:.1f} 秒。跨胚胎结果写作中位数 [Q1, Q3]（有效胚胎数）。比例按 0–1 表示。",
        "## 1. 覆盖",
        "`fg_lag_frac` 为疑似滞后类占正体素的比例。",
        _stage_summary(
            coverage, (*COVERAGE_FLAGS, *EXCLUDED), _coverage_summary,
            ("有该阶段帧", "至少一帧 pass_10", "mid_frame 通过 pass_10"),
        ),
        "## 2. 固定帧的邻接与接触表正值对",
        "候选对按计数 ≥ 1 比较。`only_candidate` 中接触表为零、NaN、无行的对各占一列。",
        _table(adj, (
            "embryo", "frame", "candidate", "n_pairs", "count_sum", "n_pairs_ge_3",
            "n_stat_positive", "jaccard", "only_stat", "only_candidate",
            "only_candidate_zero", "only_candidate_nan", "only_candidate_absent",
        )),
        "### 轴向截面代理 ÷ 接触表面积",
        _table(adj[adj["candidate"].isin(("adj6", "gap1_axis"))], (
            "embryo", "frame", "candidate", "proxy_ratio_median", "proxy_ratio_p10", "proxy_ratio_p90",
        )),
        "### shared_zero 与接触表面积",
        _table(adj[adj["candidate"] == "shared_zero"], (
            "embryo", "frame", "n_zero_multi",
            *(f"shared_{g}_{v}" for g in ("all", "grid", "off_grid")
              for v in ("n_pairs", "spearman", "area_over_u_count_median")),
            "shared_grid_round_equals_count",
        )),
        "## 3. 标号 0 的连通性与正标号邻域",
        _table(zero, ZERO_COLUMNS),
        "## 4. 核在 t0 椭球外的比例",
        _stage_summary(nuclei, ("nuc_outside_frac",), lambda g: (g[["nuc_outside_frac"]].median(), [])),
        "## 5. 分割前景与 t0 椭球",
        "三轴分别以椭球外前景体素数为分母。",
        _stage_summary(foreground, FOREGROUND, lambda g: (g[list(FOREGROUND)].median(), [])),
        "## 6. 接触表",
        _table(tables["stat_table"], (
            "embryo", "frame_columns_equal", "n_seg_frames", "n_stat_frames", "missing_frames",
            "extra_frames", "n_self_rows", "n_duplicate_pairs", "n_value_conflicts",
        )),
        "### 非 NaN 行中的名字集合相等帧占比",
        _markdown(("T == S", "T == N"), [
            [_median_iqr(stat_pairs.groupby("embryo")[key].mean()) for key in ("t_equals_s", "t_equals_n")]
        ]),
        "### 共同名字对的记录状态",
        _stage_summary(stat_pairs, (*facts.PAIR_STATES, "n_decidable"), _state_summary),
        "### 接触表正值落在固定格点上的比例",
        _markdown(("面积档（µm²）", "格点比例"), grids),
        "## 7. 异常",
        f"共 {int(anomaly.sum())} 条。",
        _markdown(("类型", "条数"), anomaly.items()),
    ]
    (out / "summary.md").write_text("\n\n".join(sections) + "\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/r2_facts"))
    parser.add_argument("--embryos", nargs="+", help="开发试跑的胚胎子集")
    args = parser.parse_args(argv)
    start = datetime.now(timezone.utc)
    timer = perf_counter()
    try:
        args.out.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        parser.exit(1, f"输出目录已存在 {args.out}\n")

    cfg = load_config()
    embryos = tuple(dict.fromkeys(args.embryos or cfg.embryos))
    invalid = set(embryos) - set(cfg.embryos)
    if invalid:
        parser.error(f"胚胎不在配置内 {', '.join(sorted(invalid))}")

    name_dict_path = cfg.dataset_g_dir / "name_dictionary.csv"
    traj_path = cfg.derived_dir / "trajectories.csv"
    events_path = cfg.derived_dir / "events.csv"
    paths = [name_dict_path, traj_path, events_path]
    name_dict = read_name_dictionary(name_dict_path)
    trajectories = pd.read_csv(traj_path, usecols=["embryo", "cell", "frame", "ap", "lr", "dv"])
    events = pd.read_csv(events_path, usecols=["embryo", "mother", "daughter_1", "daughter_2"])
    rows = {key: [] for key in (
        "coverage", "adjacency", "adjacency_vs_stat", "zero_classes", "nuclei_envelope",
        "foreground_envelope", "stat_table", "stat_pairs", "stat_grid", "anomalies",
    )}
    for embryo in embryos:
        audit_embryo(rows, embryo, paths, cfg, name_dict, trajectories, events)

    schema = {
        "adjacency": ADJ_COLUMNS, "adjacency_vs_stat": ADJ_STAT_COLUMNS,
        "zero_classes": ZERO_COLUMNS, "anomalies": ANOMALY_COLUMNS,
    }
    tables = {key: pd.DataFrame.from_records(values, columns=schema.get(key)) for key, values in rows.items()}
    tables["coverage_by_stage"] = coverage_by_stage(tables["coverage"])
    tables["nuclei_envelope_by_stage"] = nuclei_by_stage(tables["nuclei_envelope"])
    for key, table in tables.items():
        table.to_csv(args.out / f"{key}.csv", index=False, na_rep="NA")

    code = [Path(__file__), Path(facts.__file__)]
    code_hashes = hash_paths(code, cfg.repo_root)
    input_hashes = hash_paths(paths, cfg.repo_root)
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=cfg.repo_root, text=True).strip()
    elapsed = perf_counter() - timer
    write_summary(args.out, tables, embryos, elapsed)
    manifest = {
        "code_sha256": code_hashes,
        "input_table_sha256": input_hashes,
        "started_at_utc": start.isoformat(),
        "elapsed_seconds": perf_counter() - timer,
        "git_head": head,
        "command_line": sys.orig_argv if argv is None else [sys.executable, __file__, *argv],
        "embryos": embryos,
    }
    (args.out / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
