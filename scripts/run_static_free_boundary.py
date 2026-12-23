#!/usr/bin/env python3
"""Run the fixed static free-boundary comparison and timing replay."""

import argparse
from collections import Counter
from contextlib import ExitStack
from datetime import datetime, timezone
import json
import os
import platform
import subprocess
from time import perf_counter

import numpy as np
import pandas as pd

from embryo4d.audit.boundary_audit import convex_hull_mask, dilate
from embryo4d.config import find_repo_root, load_config
from embryo4d.geometry import free_power as free, power, power_formal as formal
from embryo4d.io.cshaper import list_segcell_files, read_name_dictionary, read_segcell_labels
from embryo4d.manifest import sha256_file

FIXED_PATH = "runs/l2a_formal/frames.csv"
SHELL_PATH = "runs/boundary_audit/shells.csv"
PRED_PATH = "runs/boundary_audit/volume_pred.csv"
TRAJECTORY_PATH = "data/derived/trajectories.csv"
CENTROID_PATH = "data/derived/seg_centroids.csv"
EVENT_PATH = "data/derived/events.csv"
INPUT_SHA256 = {
    FIXED_PATH: "e7bb1a38bcd58036b1c4d8372ec946eab87f663359bdbb3a9b2c489611afae90",
    SHELL_PATH: "34131380d8da18b741007730462757dc880ad3bc8342048f6de8a7e57afe9e8d",
    PRED_PATH: "e4b237c7ef917a1125511c46e10ec05b30342aa66a4d08f6bffb3359ab70f646",
    TRAJECTORY_PATH: "dd42390f65351bc6bba96742281c34bc778c5d79a946f6307c0255d249a4d853",
    CENTROID_PATH: "78c4cde0c42e550908e7f16dd965ceb57870c81666248b793cb305517132791a",
    EVENT_PATH: "18ca336fd3978445caf5c2b6f236d6ce37ef51c872fa24edf9421aa4cc688828",
}
CODE_PATHS = ("src/embryo4d/geometry/free_power.py", "scripts/run_static_free_boundary.py", "tests/test_free_power.py")
THREAD_ENV = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
EMBRYOS = tuple(f"Sample{i:02d}" for i in range(4, 21))
DEV_EMBRYO = "Sample04"
REPLAY_RANGE = {"Sample04": (1, 49), "Sample11": (8, 59), "Sample17": (5, 60)}
FRAME_KEY = ["embryo", "frame"]
FIXED_COLS = [*FRAME_KEY, "stage"]
SCORE_COLS = ["dice_med", "dice_p10", "over_frac", "miss_frac", "miss_outside", "miss_inside", "empty_frac", "frag_med"]
SOLVER_DIAG = ["iterations", "err_last", "err_min", "worst_cell", "n_zero", "n_empty_points", "seconds"]
CONDITION_KEY = [*FRAME_KEY, "condition"]
SCORE_KEY = [*CONDITION_KEY, "status", "diag_only"]
REPLAY_COLS = [
    *FRAME_KEY, "is_birth", "cold_start", "status", "iterations", "seconds", "n_sites",
    "n_inherited", "n_scaled", "n_reset",
]
SCORE_TABLES = {
    "frames": [
        *CONDITION_KEY, "stage", "status", "diag_only", *SOLVER_DIAG,
        "n_sites", "n_common", "n_dropped", "n_absent", "n_single_daughter", "n_sites_no_truth",
        "n_sites_outside", "shell_points", "target_sum", "scale", *SCORE_COLS,
    ],
    "cells": [*SCORE_KEY, "label", "cell", "is_common", "mother", "target", "pred_points", "true_points", "dice", "frag"],
    "lag": [*SCORE_KEY, "mother", "mother_label", "mother_points", "pred_points", "daughter_1", "daughter_2", "dice"],
}


def verify_inputs(root):
    hashes = {}
    for path, expected in INPUT_SHA256.items():
        hashes[path] = sha256_file(root / path)
        if hashes[path] != expected:
            raise ValueError(f"SHA-256 不符 {path}，实测 {hashes[path]}，要求 {expected}")
    return hashes


def run_identity(root):
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    return commit, {path: sha256_file(root / path) for path in CODE_PATHS}


def load_transforms(root):
    transform_dir = root / "data/derived/transforms"
    return {
        embryo: json.loads((transform_dir / f"{embryo}.json").read_text(encoding="utf-8"))
        for embryo in EMBRYOS
    }


def read_fixed_frames(path, starts):
    data = pd.read_csv(path, usecols=FIXED_COLS)[FIXED_COLS].drop_duplicates(ignore_index=True)
    if len(data) != 102 or set(data["embryo"]) != set(EMBRYOS) or data.duplicated(FRAME_KEY).any():
        raise ValueError("固定帧表须有 17 胚的 102 个唯一帧")
    if len(data["stage"].unique()) != 6 or data.duplicated(["embryo", "stage"]).any():
        raise ValueError("固定帧表须在每个阶段为每个胚提供一帧")
    after = data.loc[data["frame"].gt(data["embryo"].map(starts))].copy()
    counts = after["stage"].value_counts().reindex(free.JUDGED, fill_value=0)
    if len(after) != 95 or tuple(counts) != free.N_JUDGED:
        raise ValueError("晚于起点的固定帧须为 95 帧，判定阶段帧数须为 10、17、17")
    return after


def read_replay_frames(path, starts):
    rows = pd.read_csv(path, usecols=FRAME_KEY)
    counts = rows.loc[rows["embryo"].isin(REPLAY_RANGE)].groupby(FRAME_KEY).size()
    replay = {}
    for embryo, expected in REPLAY_RANGE.items():
        first = starts[embryo]
        frames = counts.loc[embryo]
        reaching = frames.loc[(frames.index >= first) & frames.ge(50)]
        if reaching.empty or (first, int(reaching.index[0])) != expected:
            raise ValueError(f"{embryo} 的回放起止与规定范围 {expected} 不一致")
        selected = list(range(first, expected[1] + 1))
        if not set(selected).issubset(frames.index):
            raise ValueError(f"{embryo} 的回放帧缺失")
        replay[embryo] = selected
    return replay


def read_positions(path, requested):
    columns = [*FRAME_KEY, "cell", "ap", "lr", "dv"]
    wanted = pd.MultiIndex.from_tuples([(e, f) for e, frames in requested.items() for f in frames])
    positions = {}
    for chunk in pd.read_csv(path, usecols=columns, chunksize=20_000):
        selected = chunk.loc[pd.MultiIndex.from_frame(chunk[FRAME_KEY]).isin(wanted), columns]
        for embryo, frame, cell, *xyz in selected.itertuples(index=False, name=None):
            table = positions.setdefault((embryo, frame), {})
            table[cell] = np.full(3, np.nan) if cell in table else np.array(xyz)
    return positions


def read_events(path, embryos):
    columns = ["embryo", "mother", "daughter_1", "daughter_2", "birth_frame"]
    events = pd.read_csv(path, usecols=columns)[columns]
    events = events.loc[events["embryo"].isin(embryos)]
    daughters, mother_of, births = {}, {}, {}
    for embryo, mother, a, b, frame in events.itertuples(index=False, name=None):
        daughters.setdefault(embryo, {})[mother] = (a, b)
        mother_of.setdefault(embryo, {}).update({a: mother, b: mother})
        births.setdefault((embryo, frame), set()).update((a, b))
    return daughters, mother_of, births


def build_shells(raw_t0):
    f0 = formal.filled_domain(raw_t0)[::2, ::2, ::2]
    return {"F2": dilate(f0, 1.0), "CH2": dilate(convex_hull_mask(f0), 1.0)}


def check_shell_counts(embryo, masks, expected):
    for name, mask in masks.items():
        actual = int(mask.sum())
        target = expected.get((embryo, name))
        if target is None or actual != target:
            raise ValueError(f"{embryo} {name} 壳点数不符，实测 {actual}，要求 {target}")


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
        plan = formal.site_plan(sampled, names, nuclei, centroids, daughters, int(labels.max(initial=0)) + 1)
    except ValueError:
        plan = None
    return grid, plan, lag_labels


def support_status(plan):
    if plan is None:
        return "invalid_input"
    return None if plan.is_common.any() else "no_common_cells"


def site_coordinates(plan, *, nuclear):
    sites = np.asarray(plan.nuclear_sites if nuclear else plan.centroid_sites, dtype=float)
    if sites.shape != (len(plan.labels), 3) or not np.isfinite(sites).all():
        raise ValueError("Missing or nonfinite site coordinates")
    return sites


def solve(points, sites, targets, *, scaled=False, warm=None):
    start = perf_counter()
    w0, warm_stats = free.warm_init(*warm) if warm is not None else (None, {})
    if scaled:
        weights, assigned, old = power.solve_weights(
            points, sites, targets, free.POINT_VOLUME, tol=free.TOL, max_iter=free.MAX_ITER, damping=free.DAMPING
        )
        counts = np.bincount(assigned, minlength=len(sites))
        diag = dict(
            status="converged" if old["converged"] else "not_converged",
            iterations=old["iterations"], err_last=old["max_rel_err"], err_min=np.nan,
            worst_index=int((np.abs(targets - counts) / targets).argmax()),
            n_zero=int(np.count_nonzero(counts == 0)), n_empty_points=0,
        )
    else:
        weights, assigned, diag = free.free_power(points, sites, targets, free.POINT_VOLUME, w0=w0)
    return weights, assigned, diag, perf_counter() - start, warm_stats


def prediction_grid(shell, labels, assigned):
    labels = np.asarray(labels)
    assigned = np.asarray(assigned)
    vec = np.zeros(len(assigned), dtype=labels.dtype)
    occupied = assigned >= 0
    vec[occupied] = labels[assigned[occupied]]
    pred = np.zeros(shell.shape, dtype=labels.dtype)
    pred[shell] = vec
    return pred


def measure_condition(meta, grid, plan, lag_labels, shells, points_by_shell, rotation, origin, pred_vox):
    condition = meta["condition"]
    shell_name = "CH2" if condition == "c5" else "F2"
    scaled = condition == "c6"
    shell, points = shells[shell_name], points_by_shell[shell_name]
    row = {
        **meta, "diag_only": False, "shell_points": len(points), "scale": np.nan, "target_sum": np.nan,
        **dict.fromkeys([*SOLVER_DIAG, *SCORE_COLS, "n_sites_outside"], np.nan),
    }
    failure = support_status(plan)
    if plan is not None:
        child_counts = Counter(mother for mother in plan.mother if mother is not None)
        row.update(
            n_sites=len(plan.labels), n_common=int(plan.is_common.sum()), n_dropped=len(plan.dropped),
            n_absent=len(plan.absent), n_single_daughter=sum(count == 1 for count in child_counts.values()),
            n_sites_no_truth=sum(child_counts.values()),
        )
    if failure is not None:
        return {**row, "status": failure}, [], []

    try:
        sites = site_coordinates(plan, nuclear=condition in ("c2", "c4"))
        if condition in ("c3", "c4"):
            targets = free.recursive_targets(plan, pred_vox)
        elif scaled:
            targets = formal.scaled_targets(plan.targets, len(points))
            row["scale"] = len(points) / int(plan.targets.sum())
        else:
            targets = plan.targets
    except ValueError:
        return {**row, "status": "invalid_input"}, [], []

    row["target_sum"] = int(targets.sum())
    indices = [formal.site_grid_index(site, rotation, origin, grid.shape, free.SPACING) for site in sites]
    row["n_sites_outside"] = sum(index is None or not shell[index] for index in indices)
    try:
        _, assigned, diag, seconds, _ = solve(points, sites, targets, scaled=scaled)
    except ValueError:
        return {**row, "status": "invalid_input"}, [], []

    worst = diag.pop("worst_index")
    row.update(diag, seconds=seconds, diag_only=diag["status"] == "not_converged")
    if assigned is None:
        return row, [], []
    row["worst_cell"] = plan.cell_names[worst]
    pred = prediction_grid(shell, plan.labels, assigned)
    metrics, cells, lag = free.frame_scores(grid, pred, shell, plan, targets, lag_labels, diag["n_empty_points"])
    if int(cells["target"].sum()) != row["target_sum"] or (scaled and row["target_sum"] != row["shell_points"]):
        raise ValueError(f"目标点数核对失败 {meta}")
    row.update(metrics)
    key = {name: row[name] for name in SCORE_KEY}
    return row, [{**key, **record} for record in cells.to_dict("records")], [{**key, **record} for record in lag]


def embryo_setup(dataset, embryo, transform):
    paths = list_segcell_files(dataset, embryo)
    first = read_segcell_labels(paths[transform["frame_t0"]])
    rotation = np.asarray(transform["rotation_seg_to_body"])
    origin = np.asarray(transform["origin_um"])
    return paths, first, rotation, origin


def frame_labels(paths, frame, frame_t0, first):
    raw = first if frame == frame_t0 else read_segcell_labels(paths[frame])
    if raw.shape != first.shape:
        raise ValueError(f"第 {frame} 帧的分割形状与起始帧不同")
    return raw


def run_fixed(out, fixed, dataset, transforms, names, support, expected, predictions):
    frames, all_lag = [], []
    with ExitStack() as stack:
        files = {
            name: stack.enter_context((out / f"{name}.csv").open("w", encoding="utf-8", newline=""))
            for name in SCORE_TABLES
        }
        for name, stream in files.items():
            pd.DataFrame(columns=SCORE_TABLES[name]).to_csv(stream, index=False)
        for embryo, rows in fixed.groupby("embryo", sort=False):
            paths, first, rotation, origin = embryo_setup(dataset, embryo, transforms[embryo])
            shells = build_shells(first)
            check_shell_counts(embryo, shells, expected)
            points = {name: formal.grid_points_body(np.argwhere(mask), rotation, origin, free.SPACING)
                      for name, mask in shells.items()}
            for _, frame, stage in rows[FIXED_COLS].itertuples(index=False, name=None):
                started = perf_counter()
                raw = frame_labels(paths, frame, transforms[embryo]["frame_t0"], first)
                grid, plan, lag_labels = frame_support(raw, names, *support(embryo, frame))
                batch = {name: [] for name in files}
                for condition in free.CONDITIONS:
                    key = dict(embryo=embryo, frame=frame, stage=stage, condition=condition)
                    row, cells, lag = measure_condition(
                        key, grid, plan, lag_labels, shells, points, rotation, origin, predictions.get((embryo, frame), {})
                    )
                    batch["frames"].append(row)
                    batch["cells"].extend(cells)
                    batch["lag"].extend(lag)
                for name, stream in files.items():
                    if batch[name]:
                        pd.DataFrame(batch[name], columns=SCORE_TABLES[name]).to_csv(stream, index=False, header=False)
                    stream.flush()
                frames.extend(batch["frames"])
                all_lag.extend(batch["lag"])
                statuses = "/".join(row["status"] for row in batch["frames"])
                print(f"固定帧 {embryo} {frame} {stage} {perf_counter() - started:.2f}s {statuses}", flush=True)
    return pd.DataFrame(frames, columns=SCORE_TABLES["frames"]), pd.DataFrame(all_lag, columns=SCORE_TABLES["lag"])


def run_replay(out, replay, dataset, transforms, names, support, expected, mother_of, births):
    records = []
    with (out / "replay.csv").open("w", encoding="utf-8", newline="") as stream:
        pd.DataFrame(columns=REPLAY_COLS).to_csv(stream, index=False)
        for embryo, frames in replay.items():
            paths, first, rotation, origin = embryo_setup(dataset, embryo, transforms[embryo])
            prev = None
            for frame in frames:
                raw = frame_labels(paths, frame, transforms[embryo]["frame_t0"], first)
                shells = build_shells(first)
                check_shell_counts(embryo, shells, expected)
                points = formal.grid_points_body(np.argwhere(shells["F2"]), rotation, origin, free.SPACING)
                _, plan, _ = frame_support(raw, names, *support(embryo, frame))
                born = births.get((embryo, frame), set())
                row = dict(
                    embryo=embryo, frame=frame, is_birth=bool(born), cold_start=prev is None,
                    n_sites=len(plan.labels) if plan is not None else np.nan,
                    n_inherited=0, n_scaled=0, n_reset=0, seconds=np.nan, iterations=np.nan,
                )
                status = support_status(plan)
                if status is None:
                    try:
                        sites = site_coordinates(plan, nuclear=False)
                        warm = (prev, plan.cell_names, plan.targets, mother_of.get(embryo, {}), born)
                        weights, _, diag, seconds, warm_stats = solve(points, sites, plan.targets, warm=warm)
                        status = diag["status"]
                        row.update(warm_stats, seconds=seconds, iterations=diag["iterations"])
                    except ValueError:
                        status = "invalid_input"
                prev = (
                    dict(zip(plan.cell_names, zip(weights, plan.targets, strict=True), strict=True))
                    if status == "converged" else None
                )
                row["status"] = status
                records.append(row)
                pd.DataFrame([row], columns=REPLAY_COLS).to_csv(stream, index=False, header=False)
                stream.flush()
                print(f"回放 {embryo} {frame} {status} {row['seconds']:.2f}s", flush=True)
    return pd.DataFrame(records, columns=REPLAY_COLS)


def heat_cold_pairs(main, replay):
    cold = main.loc[main["condition"].eq("c1") & main["status"].eq("converged"), [*FRAME_KEY, "seconds"]]
    hot = replay.loc[replay["status"].eq("converged") & replay["n_inherited"].gt(0), [*FRAME_KEY, "seconds"]]
    pairs = hot.merge(cold, on=FRAME_KEY, suffixes=("_hot", "_cold"), validate="one_to_one")
    valid = np.isfinite(pairs["seconds_hot"]) & np.isfinite(pairs["seconds_cold"]) & pairs["seconds_cold"].gt(0)
    pairs = pairs.loc[valid].copy()
    return pairs.assign(ratio=pairs["seconds_hot"] / pairs["seconds_cold"])


def replay_summary(main, replay):
    pairs = heat_cold_pairs(main, replay)
    rows = []
    for embryo, group in replay.groupby("embryo", sort=False):
        for segment, frames in [
            ("all", group), ("birth", group.loc[group["is_birth"]]), ("non_birth", group.loc[~group["is_birth"]]),
        ]:
            heat = pairs.loc[pairs["embryo"].eq(embryo)]
            ratios = heat.loc[heat["frame"].isin(frames["frame"]), "ratio"]
            rows.append(dict(
                embryo=embryo, segment=segment, n_frames=len(frames), seconds_sum=frames["seconds"].sum(),
                n_missing_seconds=int(frames["seconds"].isna().sum()), iterations_sum=frames["iterations"].sum(),
                n_failed=int(frames["status"].ne("converged").sum()), n_cold_start=int(frames["cold_start"].sum()),
                n_inherited=int(frames["n_inherited"].sum()), n_scaled=int(frames["n_scaled"].sum()),
                n_reset=int(frames["n_reset"].sum()), n_heat_cold_pairs=len(ratios),
                heat_cold_ratio_med=ratios.median(),
            ))
    return pd.DataFrame(rows)


def format_value(value):
    if pd.isna(value):
        return "NA"
    return f"{value:.4f}" if isinstance(value, (float, np.floating)) else str(value)


def markdown(table):
    return [
        "| " + " | ".join(table.columns) + " |",
        "| " + " | ".join(["---"] * len(table.columns)) + " |",
        *("| " + " | ".join(format_value(v) for v in row) + " |"
          for row in table.itertuples(index=False, name=None)),
    ]


def distribution(values):
    finite = values.loc[np.isfinite(values)]
    if finite.empty:
        return "NA"
    q1, med, q3 = finite.quantile([.25, .5, .75])
    return f"{med:.4f} [{q1:.4f}, {q3:.4f}]"


def c1_summary(frames):
    rows = []
    c1 = frames.loc[frames["condition"].eq("c1")]
    for stage, group in c1.groupby("stage", sort=False):
        solved = group.loc[group["status"].eq("converged")]
        rows.append({
            "stage": stage, "n_expected": len(group), "n_converged": len(solved),
            **{name: distribution(solved[name]) for name in SCORE_COLS},
        })
    return pd.DataFrame(rows)


def conclusion_lines(frames):
    verdict = free.verdict(frames)
    if verdict["go"]:
        decision = "可以进入动力学设计。"
    else:
        reasons = []
        if not verdict["converged_all"]:
            statuses = "、".join(f"{s} {n} 帧" for s, n in verdict["failure_counts"].items())
            reasons.append(f"条件 1 的 44 个判定帧未全部收敛（{statuses}）")
        if not verdict["dice_ok"]:
            stages = "、".join(f"{stage}={format_value(dice)}" for stage, dice in verdict["stage_dice"].items()
                                if not np.isfinite(dice) or dice < free.DICE_MIN)
            reasons.append(f"条件 1 有阶段未达到 Dice 中位数 0.85（{stages}）")
        decision = f"不能进入动力学设计，原因：{'；'.join(reasons)}。"

    picked = frames.loc[frames["condition"].eq("c1") & frames["stage"].eq("24–49"), "seconds"]
    timing = free.time_band(picked.to_numpy())
    if np.isnan(timing["band"]):
        line = f"24–49 阶段条件 1 的有效计时 {timing['n_valid']}/17，缺 {timing['n_missing']}，不定档。"
        return [decision, line]
    actions = {
        1: "按现有求解器设计动力学检验，设计里仍列算力预算",
        2: "可以继续，但动力学设计必须先给出算力预算",
        3: "动力学设计之前先优化或更换求解器，并复核数值一致性",
    }
    band = timing["band"]
    line = (f"24–49 阶段条件 1 一次求解的中位用时 {timing['t_med']:.4f} 秒、第 90 百分位 "
            f"{timing['t_p90']:.4f} 秒，按较高者属第 {band} 档。")
    return [decision, line, f"{actions[band]}。"]


def write_summary(out, frames, lag, pairs, replay_stats, *, development):
    lines = ["开发运行，不出结论", ""] if development else []
    lines.extend([
        "# 允许留空的静态重建", "",
        "本步每一行都用了当帧的真实信息，是给定信息下的静态重建，不是预测，不是模型分数。17 个胚都参与过选壳，结果是内部描述。",
        "未收敛只表示这个求解器在这一帧没有达到容差，不表示壳不够或这种表示不行。",
        "0.85 是工程下限。此前的 0.93 只在真实外轮廓内计分，0.74 在整网格计分，两者与本步不可直接比；本步的同帧对照是条件 6。",
        "条件 6 与条件 1 的差同时含留空和体积尺度两件事。递推体积与真实体积的差里还含全分辨率体素除以 8 与抽样点数之差。",
        "热启动是沿真实状态的回放，不是生成的轨迹。", "",
    ])
    if not development:
        lines.extend(["## 正式判定与用时", "", *conclusion_lines(frames),
                      "用时档位单独记录，能否进入动力学设计由正式判定决定。", ""])
    summary = c1_summary(frames)
    judged = summary["stage"].isin(free.JUDGED)
    lag_stats = lag.groupby(["condition", "status"], as_index=False).agg(n_mothers=("dice", "size"), dice_med=("dice", "median"))
    single = frames.groupby("condition", as_index=False)["n_single_daughter"].sum(min_count=1)
    lines.extend([
        "## 条件 1 判定阶段", "",
        "统计取收敛帧，数值为阶段内中位数 [Q1, Q3]。", "",
        *markdown(summary.loc[judged]), "",
        "## 条件 1 描述阶段", "",
        *markdown(summary.loc[~judged]), "",
        "## 条件差", "",
        *markdown(pairs), "",
        "## 滞后母区旁表", "",
        "两子俱全的母区按求解状态汇总。未收敛行的末轮数值仅作诊断。", "",
        *markdown(lag_stats), "",
        "每个条件的单子例外计数。", "",
        *markdown(single), "",
        "## 热启动回放", "",
        "seconds_sum 为已计时帧之和。热冷比较取两次均收敛且有同名权重继承的固定帧。", "",
        *markdown(replay_stats), "",
    ])
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("dev", "formal"))
    mode = parser.parse_args(argv).mode
    development = mode == "dev"
    started_utc = datetime.now(timezone.utc)
    root = find_repo_root()
    out = root / "runs" / ("l2b_static_dev" if development else "l2b_static")
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"输出目录已存在 {out}")
    env = {name: os.environ.get(name) for name in THREAD_ENV}
    for name, value in env.items():
        if value != "1":
            raise ValueError(f"{name} 必须设为 1")
    input_hashes = verify_inputs(root)
    commit, code_hashes = run_identity(root)
    started_main = perf_counter()
    cfg = load_config()
    if cfg.seg_voxel_um != 0.25:
        raise ValueError("分割体素间距须为 0.25 µm")
    transforms = load_transforms(root)
    starts = {embryo: transform["frame_t0"] for embryo, transform in transforms.items()}
    fixed = read_fixed_frames(root / FIXED_PATH, starts)
    replay = read_replay_frames(root / TRAJECTORY_PATH, starts)
    if development:
        fixed = fixed.loc[fixed["embryo"].eq(DEV_EMBRYO)]
        replay = {DEV_EMBRYO: replay[DEV_EMBRYO][:10]}
    if len(fixed) != (6 if development else 95) or sum(map(len, replay.values())) != (10 if development else 157):
        raise ValueError("固定帧或回放帧的总数不符")

    requested = {e: set(part["frame"]) for e, part in fixed.groupby("embryo", sort=False)}
    for embryo, frames in replay.items():
        requested.setdefault(embryo, set()).update(frames)
    dataset = cfg.dataset_g_dir
    names = read_name_dictionary(dataset / "name_dictionary.csv")
    nuclei = read_positions(root / TRAJECTORY_PATH, requested)
    centroids = read_positions(root / CENTROID_PATH, requested)
    daughters, mother_of, births = read_events(root / EVENT_PATH, requested)

    def support(embryo, frame):
        key = (embryo, frame)
        return nuclei.get(key, {}), centroids.get(key, {}), daughters.get(embryo, {})

    shell_counts = pd.read_csv(root / SHELL_PATH, usecols=["embryo", "shell", "shell_points"]).set_index(
        ["embryo", "shell"]
    )["shell_points"]
    if not shell_counts.index.is_unique:
        raise ValueError("壳点数表的胚和壳必须唯一")
    expected = shell_counts.to_dict()
    raw_pred = pd.read_csv(root / PRED_PATH, usecols=[*FRAME_KEY, "cell", "v_pred_vox"])
    if raw_pred.duplicated([*FRAME_KEY, "cell"]).any():
        raise ValueError("递推体积表的胚、帧和细胞名必须唯一")
    predictions = {
        key: group.set_index("cell")["v_pred_vox"].to_dict()
        for key, group in raw_pred.loc[raw_pred["embryo"].isin(requested)].groupby(FRAME_KEY)
    }
    out.mkdir(exist_ok=False)
    frame_table, lag = run_fixed(out, fixed, dataset, transforms, names, support, expected, predictions)
    main_seconds = perf_counter() - started_main
    print(f"固定帧端到端 {main_seconds:.3f}s", flush=True)
    started_replay = perf_counter()
    replay_table = run_replay(out, replay, dataset, transforms, names, support, expected, mother_of, births)
    replay_seconds = perf_counter() - started_replay
    print(f"回放端到端 {replay_seconds:.3f}s", flush=True)

    pairs = free.paired_differences(frame_table)
    replay_stats = replay_summary(frame_table, replay_table)
    pairs.to_csv(out / "pairs.csv", index=False)
    replay_stats.to_csv(out / "replay_summary.csv", index=False)
    write_summary(out, frame_table, lag, pairs, replay_stats, development=development)
    manifest = dict(
        mode=mode, commit=commit, code_sha256=code_hashes, input_sha256=input_hashes,
        env=env, platform=platform.platform(), cpu_count=os.cpu_count(),
        started_utc=started_utc.isoformat(), finished_utc=datetime.now(timezone.utc).isoformat(),
        main_seconds=main_seconds, replay_seconds=replay_seconds,
    )
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
