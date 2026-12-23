#!/usr/bin/env python3
"""Run the frozen CShaper foreground screen in dev or formal mode."""

import argparse
from datetime import datetime, timezone
import json
import os
import platform
import subprocess
from time import perf_counter

import numpy as np
import pandas as pd

from embryo4d.audit.boundary_audit import dilate
from embryo4d.config import find_repo_root, load_config
from embryo4d.geometry import fg_screen as fg
from embryo4d.geometry.free_power import free_power
from embryo4d.geometry.power_formal import filled_domain, grid_points_body, site_plan
from embryo4d.io.cshaper import read_name_dictionary, read_segcell_labels
from embryo4d.manifest import sha256_file

INPUT_TABLE = "configs/fg_screen_inputs_sha256.csv"
INPUT_TABLE_SHA256 = "d5f480eb09ab11ba3635b8ac985edda8b10ac93679389185b86852497946dd65"
SHELL_PATH = "runs/boundary_audit/shells.csv"
COVERAGE_PATH = "runs/r2_facts/coverage.csv"
TRAJECTORY_PATH = "data/derived/trajectories.csv"
CENTROID_PATH = "data/derived/seg_centroids.csv"
EVENT_PATH = "data/derived/events.csv"
DICT_PATH = "name_dictionary.csv"
SEEN_PATHS = tuple(f"runs/{name}/frames.csv" for name in (
    "l2a_trial", "l2a_trial_dev", "l2a_formal", "l2a_formal_dev", "l2b_static", "l2b_static_dev",
))
TABLE_PATHS = (SHELL_PATH, COVERAGE_PATH, *SEEN_PATHS, TRAJECTORY_PATH, CENTROID_PATH, EVENT_PATH)
CODE_PATHS = ("src/embryo4d/geometry/fg_screen.py", "scripts/run_fg_screen.py", "tests/test_fg_screen.py")
THREAD_ENV = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
DEV_FRAMES = {"Sample04": (8, 18, 34, 63, 94, 117), "Sample06": (71,)}
EXPECTED_CANDIDATES = dict(zip(fg.JUDGED, (71, 51, 249)))
INPUT_COLUMNS = ["role", "embryo", "frame", "stage", "path", "sha256"]
FRAME_COLUMNS = [
    *fg.LIST_KEY, "status", "n_sites", "n_common", "n_lag_sites", "K", "shell_points", "g", "a", "a_over_g",
    "g_minus_k", "u_k", "n_inter", "d_fg", "cov_med", "cov_p10", "cov_min", "n_components",
    "largest_frac", "n_sites_outside_p", "seconds_main", "r1_status", "r1_diag_only", "r1_iterations",
    "d_r1", "r2_status", "d_r2", "f0_status", "d_f0",
]
CELL_COLUMNS = [*fg.FRAME_KEY, "label", "cell", "true_points", "in_p", "coverage"]
HANDOFF_COLUMNS = [*fg.FRAME_KEY, "file", "sha256", "n_points"]


def verified_path(path, expected):
    actual = sha256_file(path)
    if actual != expected:
        raise ValueError(f"SHA-256 不符 {path}，实测 {actual}，要求 {expected}")
    return path


def shared_inputs(root, dataset, inputs):
    table = inputs.loc[inputs["role"].eq("table")].set_index("path")["sha256"]
    transform = inputs.loc[inputs["role"].eq("transform")].set_index("path")["sha256"]
    names = inputs.loc[inputs["role"].eq("dict")].set_index("path")["sha256"]
    transform_paths = {e: f"data/derived/transforms/{e}.json" for e in fg.EMBRYOS}
    for expected, rows in ((TABLE_PATHS, table), (transform_paths.values(), transform), ((DICT_PATH,), names)):
        if not rows.index.is_unique or set(rows.index) != set(expected):
            raise ValueError("输入表的表格、变换或名字表路径与白名单不符")
    tables = {path: verified_path(root / path, table[path]) for path in TABLE_PATHS}
    transformations = {
        e: verified_path(root / path, transform[path]) for e, path in transform_paths.items()
    }
    dictionary = verified_path(dataset / DICT_PATH, names[DICT_PATH])
    return tables, transformations, dictionary


def segmentation_paths(dataset, inputs, starts, frame_list, development):
    start_rows = inputs.loc[inputs["role"].eq("start")]
    chosen = inputs.loc[inputs["role"].eq("dev" if development else "list")]
    embryos = set(DEV_FRAMES) if development else set(starts)
    start_rows = start_rows.loc[start_rows["embryo"].isin(embryos)]
    expected = set(frame_list[fg.FRAME_KEY].itertuples(index=False, name=None))
    for rows, keys in ((start_rows, {(e, starts[e]) for e in embryos}), (chosen, expected)):
        actual = set(rows[fg.FRAME_KEY].itertuples(index=False, name=None))
        if actual != keys or len(actual) != len(rows):
            raise ValueError("分割输入表的胚与帧不符")
    list_paths = set(inputs.loc[inputs["role"].eq("list"), "path"])
    paths = {}
    for row in pd.concat([start_rows, chosen]).itertuples(index=False):
        key = (row.embryo, row.frame)
        relative = f"{row.embryo}/SegCell/{row.embryo}_{row.frame:03d}_segCell.nii.gz"
        if row.path != relative or (development and row.path in list_paths):
            raise ValueError(f"分割路径不符 {key}")
        if key in paths:
            if row.sha256 != paths[key][1]:
                raise ValueError(f"起始与计分帧的哈希不一致 {key}")
        else:
            paths[key] = (verified_path(dataset / row.path, row.sha256), row.sha256)
    return {key: path for key, (path, _) in paths.items()}


def read_positions(path, requested):
    columns = [*fg.FRAME_KEY, "cell", "ap", "lr", "dv"]
    wanted = pd.MultiIndex.from_frame(requested[fg.FRAME_KEY])
    positions = {}
    for chunk in pd.read_csv(path, usecols=columns, chunksize=20_000):
        selected = chunk.loc[pd.MultiIndex.from_frame(chunk[fg.FRAME_KEY]).isin(wanted), columns]
        for embryo, frame, cell, *xyz in selected.itertuples(index=False, name=None):
            table = positions.setdefault((embryo, frame), {})
            table[cell] = np.full(3, np.nan) if cell in table else np.array(xyz)
    return positions


def read_events(path, embryos):
    columns = ["embryo", "mother", "daughter_1", "daughter_2"]
    events = pd.read_csv(path, usecols=columns)[columns]
    daughters = {}
    for embryo, mother, a, b in events.loc[events["embryo"].isin(embryos)].itertuples(index=False, name=None):
        daughters.setdefault(embryo, {})[mother] = (a, b)
    return daughters


def frame_support(raw, names, nuclei, centroids, daughters):
    grid = raw[::2, ::2, ::2]
    full_counts = np.bincount(raw.ravel())
    labels = np.flatnonzero(full_counts[1:]) + 1
    counts = np.bincount(grid.ravel(), minlength=len(full_counts))
    sampled = {int(label): int(counts[label]) for label in labels}
    lag_labels = {
        name: label for label, name in names.items()
        if label in sampled and name not in nuclei and name in daughters and set(daughters[name]) <= nuclei.keys()
    }
    try:
        plan = site_plan(sampled, names, nuclei, centroids, daughters, int(labels.max(initial=0)) + 1)
    except ValueError:
        plan = None
    return grid, plan, lag_labels


def r1_reference(status, points, sites, targets, g_in_shell, g):
    result = dict(r1_status="no_input", r1_diag_only=False, r1_iterations=np.nan, d_r1=np.nan)
    if status in ("invalid_input", "no_common_cells"):
        return result
    try:
        _, assigned, diag = free_power(
            points, sites, targets, fg.POINT_VOLUME, tol=fg.R1_TOL,
            max_iter=fg.R1_MAX_ITER, damping=fg.R1_DAMPING,
        )
    except ValueError:
        result["r1_status"] = "invalid_input"
        return result
    result.update(r1_status=diag["status"], r1_iterations=diag["iterations"])
    if diag["status"] in ("converged", "not_converged"):
        selected = assigned >= 0
        result["d_r1"] = fg.fg_dice(int(np.count_nonzero(selected & g_in_shell)), int(selected.sum()), g)
        result["r1_diag_only"] = diag["status"] == "not_converged"
    elif diag["status"] != "infeasible":
        raise RuntimeError(f"未定义的 R1 状态 {diag['status']}")
    return result


def r2_reference(f0, f2, k, g_mask, g, n_shell):
    if k is None:
        return "no_k", np.nan
    if k > n_shell:
        return "infeasible", np.nan
    if g == 0:
        return "empty_g", np.nan
    selected = fg.signed_distance_fill(f0, f2, k)
    return "valid", fg.fg_dice(int(np.count_nonzero(g_mask.ravel()[selected])), len(selected), g)


def measure_frame(grid, plan, f0, f2, flat, points, rotation, origin):
    g_mask = grid > 0
    g_in_shell = g_mask.ravel()[flat]
    g, a, n_shell = int(g_mask.sum()), int(g_in_shell.sum()), len(flat)
    row = dict(g=g, a=a, a_over_g=a / g if g else np.nan, shell_points=n_shell)
    sites = targets = k = None
    if plan is not None:
        sites, targets = plan.centroid_sites, plan.targets
        k = int(targets.sum())
        n_sites, n_common = len(plan.labels), int(plan.is_common.sum())
        row.update(K=k, n_sites=n_sites, n_common=n_common, n_lag_sites=n_sites - n_common)
        row.update(fg.capacity(k, g, a, n_shell))

    input_status = fg.frame_status(plan, sites, targets, g, k, n_shell)
    status = input_status
    cells = []
    selection = None
    if status is None:
        started = perf_counter()
        score = fg.gaussian_score(points, sites, targets)
        if np.isfinite(score).all():
            selection = fg.select_top_k(score, flat, k)
        row["seconds_main"] = perf_counter() - started
        status = "invalid_input"
        if (selection is not None and len(selection) == k
                and np.isin(selection, flat).all() and len(np.unique(selection)) == k):
            p_mask = np.zeros(grid.shape, dtype=bool)
            p_mask.ravel()[selection] = True
            n_inter = int(np.count_nonzero(p_mask & g_mask))
            fg.check_capacity(n_inter, k, a)
            d_fg = fg.fg_dice(n_inter, k, g)
            if np.isfinite(d_fg):
                status = "valid"
                row.update(n_inter=n_inter, d_fg=d_fg, **fg.component_stats(p_mask))
                row["n_sites_outside_p"] = fg.sites_outside(sites, rotation, origin, grid.shape, p_mask)
                common = plan.is_common
                labels = plan.labels[common]
                true, inside = fg.cell_points(grid, p_mask, labels)
                coverages = np.divide(inside, true, out=np.full(len(true), np.nan), where=true > 0)
                row.update(fg.coverage_stats(coverages[true > 0]))
                names = np.asarray(plan.cell_names)[common]
                cells = [
                    dict(label=label, cell=name, true_points=n, in_p=m, coverage=cov)
                    for label, name, n, m, cov in zip(labels, names, true, inside, coverages)
                ]

    row["status"] = status
    # R1 uses input eligibility, including frames that later fail the Gaussian check.
    row.update(r1_reference(input_status, points, sites, targets, g_in_shell, g))
    row["r2_status"], row["d_r2"] = r2_reference(f0, f2, k, g_mask, g, n_shell)
    row["f0_status"] = "valid" if g else "empty_g"
    row["d_f0"] = fg.fg_dice(int(np.count_nonzero(f0 & g_mask)), int(f0.sum()), g) if g else np.nan
    return row, cells, selection if status == "valid" else None


def process_frames(out, frame_list, paths, transforms, tables, dictionary):
    names = read_name_dictionary(dictionary)
    nuclei = read_positions(tables[TRAJECTORY_PATH], frame_list)
    centroids = read_positions(tables[CENTROID_PATH], frame_list)
    daughters = read_events(tables[EVENT_PATH], frame_list["embryo"])
    shells = pd.read_csv(tables[SHELL_PATH], usecols=["embryo", "shell", "shell_points"])
    expected = shells.loc[shells["shell"].eq("F2")].set_index("embryo")["shell_points"]
    if not expected.index.is_unique:
        raise ValueError("每胚的 F2 壳点数必须唯一")
    handoff_dir = out / "handoff"
    handoff_dir.mkdir()
    rows, cells, handoffs = [], [], []
    start_decode_seconds = {}
    started = perf_counter()
    for embryo, part in frame_list.groupby("embryo", sort=False):
        transform = transforms[embryo]
        frame_t0 = int(transform["frame_t0"])
        rotation = np.asarray(transform["rotation_seg_to_body"])
        origin = np.asarray(transform["origin_um"])
        decode_start = perf_counter()
        first = read_segcell_labels(paths[embryo, frame_t0])
        start_decode_seconds[embryo] = perf_counter() - decode_start
        f0 = filled_domain(first)[::2, ::2, ::2]
        f2 = dilate(f0, 1.0)
        idx = np.argwhere(f2)
        if len(idx) != expected.get(embryo):
            raise ValueError(f"{embryo} F2 壳点数不符，实测 {len(idx)}，要求 {expected.get(embryo)}")
        flat = np.ravel_multi_index(idx.T, f2.shape)
        points = grid_points_body(idx, rotation, origin, fg.SPACING)

        for frame, stage in part[["frame", "stage"]].itertuples(index=False, name=None):
            key = (embryo, frame)
            raw = first if frame == frame_t0 else read_segcell_labels(paths[key])
            if raw.shape != first.shape:
                raise ValueError(f"{embryo} 第 {frame} 帧的分割形状与起始帧不同")
            grid, plan, lag_labels = frame_support(
                raw, names, nuclei.get(key, {}), centroids.get(key, {}), daughters.get(embryo, {}),
            )
            row, frame_cells, selection = measure_frame(grid, plan, f0, f2, flat, points, rotation, origin)
            meta = dict(embryo=embryo, frame=frame)
            rows.append(dict(**meta, stage=stage, **row))
            cells.extend(dict(**meta, **cell) for cell in frame_cells)
            if selection is not None:
                path = handoff_dir / f"{embryo}_{frame:03d}.npz"
                checksum = fg.save_handoff(path, selection, grid.shape, plan, lag_labels, plan.centroid_sites)
                handoffs.append(dict(**meta, file=path.name, sha256=checksum, n_points=len(selection)))
            print(f"{embryo} {frame:03d} {stage} {row['status']} R1={row['r1_status']}", flush=True)
    processing_seconds = perf_counter() - started

    frames = frame_list[fg.FRAME_KEY].merge(
        pd.DataFrame(rows, columns=FRAME_COLUMNS), on=fg.FRAME_KEY, validate="one_to_one",
    )
    frames.to_csv(out / "frames.csv", index=False)
    pd.DataFrame(cells, columns=CELL_COLUMNS).to_csv(out / "cells.csv", index=False)
    pd.DataFrame(handoffs, columns=HANDOFF_COLUMNS).to_csv(handoff_dir / "manifest.csv", index=False)
    return frames, processing_seconds, start_decode_seconds


def run_identity(root):
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    return commit, {path: sha256_file(root / path) for path in CODE_PATHS}


def format_value(value):
    if pd.isna(value):
        return "NA"
    return f"{value:.10f}" if isinstance(value, (float, np.floating)) else str(value)


def markdown(table):
    return [
        "| " + " | ".join(table.columns) + " |",
        "| " + " | ".join(["---"] * len(table.columns)) + " |",
        *("| " + " | ".join(format_value(v) for v in row) + " |"
          for row in table.itertuples(index=False, name=None)),
    ]


def stage_metrics(frames, stages):
    rows = []
    for stage in stages:
        part = frames.loc[frames["stage"].eq(stage)]
        valid = part.loc[part["status"].eq("valid")]
        r1 = part.loc[part["r1_status"].eq("converged"), "d_r1"]
        q1, med, q3 = valid["d_fg"].quantile([.25, .5, .75])
        rows.append(dict(
            stage=stage, n_valid=len(valid), n_list=len(part),
            d_fg_med=med, d_fg_q1=q1, d_fg_q3=q3,
            u_k_med=part["u_k"].median(), u_k_min=part["u_k"].min(),
            n_u_k_below_stop=int(part["u_k"].lt(fg.STOP).sum()),
            n_r1_converged=len(r1), d_r1_med=r1.median(),
            cov_p10_med=valid["cov_p10"].median(), cov_min_med=valid["cov_min"].median(),
        ))
    return pd.DataFrame(rows)


def conclusion_lines(result, metrics):
    if result["passed"]:
        decision = "可以做第二步（定体积划分）。"
    else:
        below = [
            f"{stage}（{format_value(d_fg)}）"
            for stage, d_fg in result["stage_dfg"].items() if not d_fg >= fg.STOP
        ]
        failed = "、".join(f"{status} {n}" for status, n in sorted(result["failure_counts"].items())) or "0"
        decision = f"不过，转方向 D，原因：未过档 {'、'.join(below) or '无'}；失败计数 {failed}。"
    capacity_notes = [
        f"{row.stage} 的 `U_K` 中位数为 {format_value(row.u_k_med)}，低于 0.940："
        "在当前 F2 与目标总量 K 下，该档任何排序都无法达线（不一定是壳覆盖不足，也可能是 K 小于 |G|），"
        "不单独归咎于高斯和；判定照旧。"
        for row in metrics.itertuples(index=False) if row.u_k_med < fg.STOP
    ]
    if not capacity_notes and metrics["u_k_med"].ge(fg.STOP).all():
        capacity_notes = ["三档 `U_K` 中位数都不低于 0.940。"]
    return [decision, "", *capacity_notes]


def write_summary(out, frames, pairs, frame_list, development):
    stages = frames["stage"].unique() if development else fg.JUDGED
    metrics = stage_metrics(frames, stages)
    lines = ["开发运行，不出结论"] if development else conclusion_lines(fg.verdict(frames, frame_list), metrics)
    lines += [
        "", "## 各档分数、容量与覆盖", "", *markdown(metrics),
        "", "## 同帧差（主规则 − 参照）", "", *markdown(pairs), "",
        "主规则和 R1 用当帧分割形心（滞后子位点用核坐标）和当帧目标点数；"
        "R2 用起始几何和当帧目标总量；原样 F0 只用起始几何。各项都与当帧真实前景比较。"
        "这是静态重建，不是预测。17 个胚都参与过选壳，结果是内部描述。", "",
        "前景过线不等于逐胞会过；逐胞以第二步为准。", "",
        "参照只作对照，不参与判定。", "",
        "不过时，按作者 2026-12-15 的决定，动态比较可以在约 0.83 的几何底座上进行，"
        "须另行设计，在结果中写明本判定，并同时报告底座误差与真形心对照臂。第二步只在本判定为'过'时进行。",
    ]
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def dev_frame_list(coverage, inputs):
    expected = {(e, f) for e, frames in DEV_FRAMES.items() for f in frames}
    frozen = inputs.loc[inputs["role"].eq("dev"), fg.FRAME_KEY]
    if not frozen.set_index(fg.FRAME_KEY).index.is_unique or set(frozen.itertuples(index=False, name=None)) != expected:
        raise ValueError("开发帧与冻结输入不符")
    picked = frozen.merge(coverage[fg.LIST_KEY], on=fg.FRAME_KEY, how="left", validate="one_to_one")
    if picked["stage"].isna().any():
        raise ValueError("coverage.csv 缺开发帧阶段")
    return picked.assign(n_candidates=np.nan)[fg.LIST_COLUMNS]


def stop(code, reason):
    print(f"停：{reason}", flush=True)
    return code


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("dev", "formal"))
    mode = parser.parse_args(argv).mode
    development = mode == "dev"
    started_utc = datetime.now(timezone.utc)
    started = perf_counter()
    root = find_repo_root()
    out = root / "runs" / ("fg_screen_dev" if development else "fg_screen")
    if out.exists() or out.is_symlink():
        return stop(2, f"输出目录已存在 {out}")

    env = {name: os.environ.get(name) for name in THREAD_ENV}
    for name, value in env.items():
        if value != "1":
            return stop(2, f"{name} 必须设为 1")
    try:
        input_table = verified_path(root / INPUT_TABLE, INPUT_TABLE_SHA256)
        inputs = pd.read_csv(input_table, usecols=INPUT_COLUMNS, keep_default_na=False)
        counts = {"table": 11, "transform": 17, "dict": 1, "start": 17, "dev": 7, "list": 51}
        if inputs["role"].value_counts().to_dict() != counts:
            raise ValueError("冻结输入表行数不符")
        inputs["frame"] = pd.to_numeric(inputs["frame"].replace("", pd.NA)).astype("Int64")
        cfg = load_config()
        if cfg.seg_voxel_um != fg.SPACING / 2:
            raise ValueError("分割体素间距须为 0.25 µm")
        tables, transform_paths, dictionary = shared_inputs(root, cfg.dataset_g_dir, inputs)
        transforms = {e: json.loads(path.read_text(encoding="utf-8")) for e, path in transform_paths.items()}
        starts = {e: int(data["frame_t0"]) for e, data in transforms.items()}
        seen = fg.seen_frames([pd.read_csv(tables[path], usecols=fg.FRAME_KEY) for path in SEEN_PATHS])
        if len(seen) != fg.N_SEEN:
            raise ValueError(f"已看过帧并集为 {len(seen)}，要求 {fg.N_SEEN}")
        coverage = pd.read_csv(tables[COVERAGE_PATH], usecols=[*fg.LIST_KEY, "pass_10"])
        roster, candidates = fg.build_frame_list(coverage, starts, seen)
    except (OSError, ValueError, KeyError) as exc:
        return stop(2, exc)

    counts = roster.groupby("stage")["embryo"].nunique().reindex(fg.JUDGED, fill_value=0).to_dict()
    reason = fg.list_status(roster)
    if reason:
        print(roster.to_string(index=False), flush=True)
        return stop(3, reason.removeprefix("停："))
    if not fg.same_list(roster, inputs.loc[inputs["role"].eq("list")]):
        return stop(4, "重算名单与 list 行不符")
    if candidates != EXPECTED_CANDIDATES:
        return stop(4, f"候选帧数不符，实测 {candidates}，要求 {EXPECTED_CANDIDATES}")
    print(f"名单与冻结表一致，已看过帧 {len(seen)}，每档胚数 {counts}，候选帧数 {candidates}", flush=True)

    try:
        frame_list = dev_frame_list(coverage, inputs) if development else roster
        frame_list = frame_list.assign(frame_t0=frame_list["embryo"].map(starts))
        commit, code_hashes = run_identity(root)
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        return stop(2, exc)
    try:
        paths = segmentation_paths(cfg.dataset_g_dir, inputs, starts, frame_list, development)
    except (OSError, ValueError, KeyError) as exc:
        return stop(5, exc)

    try:
        out.mkdir(exist_ok=False)
    except OSError as exc:
        return stop(2, exc)
    try:
        list_file = out / "frames_list.csv"
        frame_list.to_csv(list_file, index=False)
        reloaded = pd.read_csv(list_file)
        if not fg.same_list(frame_list, reloaded):
            raise ValueError("frames_list.csv 读回不符")
        frames, processing_seconds, start_decode_seconds = process_frames(
            out, frame_list, paths, transforms, tables, dictionary,
        )
        pairs = fg.paired_differences(frames)
        pairs.to_csv(out / "pairs.csv", index=False)
        write_summary(out, frames, pairs, frame_list, development)
        manifest = dict(
            mode=mode, commit=commit, code_sha256=code_hashes, input_table_sha256=INPUT_TABLE_SHA256,
            thread_env=env, platform=platform.platform(), cpu_count=os.cpu_count(),
            started_utc=started_utc.isoformat(), finished_utc=datetime.now(timezone.utc).isoformat(),
            elapsed_seconds=perf_counter() - started, processing_seconds=processing_seconds,
            start_decode_seconds=start_decode_seconds, n_seen=len(seen), list_embryos=counts,
            candidate_totals=candidates, list_matches_input=True,
        )
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        return stop(6, exc)
    print(f"{mode} 处理 {processing_seconds:.3f}s，端到端 {manifest['elapsed_seconds']:.3f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
