#!/usr/bin/env python3
"""Run the fixed boundary and volume audit in dev or formal mode."""

import argparse
import csv
from contextlib import ExitStack
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np
import pandas as pd

from embryo4d.audit import boundary_audit as audit
from embryo4d.audit.envelope import envelope_out_of_bounds
from embryo4d.config import find_repo_root, load_config
from embryo4d.geometry.power_formal import filled_domain, grid_points_body
from embryo4d.io.cshaper import list_segcell_files, read_name_dictionary, read_segcell_labels
from embryo4d.manifest import sha256_file

FIXED_PATH = "runs/l2a_formal/frames.csv"
VOL_PATH = "data/derived/seg_centroids.csv"
EVENT_PATH = "data/derived/events.csv"
INPUT_SHA256 = {
    FIXED_PATH: "e7bb1a38bcd58036b1c4d8372ec946eab87f663359bdbb3a9b2c489611afae90",
    VOL_PATH: "78c4cde0c42e550908e7f16dd965ceb57870c81666248b793cb305517132791a",
    EVENT_PATH: "18ca336fd3978445caf5c2b6f236d6ce37ef51c872fa24edf9421aa4cc688828",
}
CODE_PATHS = (
    "src/embryo4d/audit/boundary_audit.py",
    "scripts/run_boundary_audit.py",
    "tests/test_boundary_audit.py",
)
DEV_EMBRYO = "Sample04"
EMBRYOS = tuple(f"Sample{i:02d}" for i in range(4, 21))
ROOT_CELLS = {"ABa", "ABp", "EMS", "P2"}
AXES = ("ap", "lr", "dv")
FRAME_ID = ["embryo", "frame", "stage"]
FRAME_KEY = ["embryo", "frame"]
META = [*FRAME_ID, "rel"]
MEASURES = ["inside_frac", "inside_frac_recentered", "fill_a1", "cell_in_med", "cell_in_p10"]
EXTENT_COLS = [*(f"c_{a}" for a in AXES), *(f"{a}_{q}" for a in AXES for q in ("lo", "hi"))]
VOL_COLS = ["embryo", "frame", "cell", "n_voxels"]
EVENT_COLS = ["embryo", "mother", "daughter_1", "daughter_2", "mother_end_frame", "birth_frame"]
PRED_STATUS = ("ok", "unpredictable", "not_in_tree")
COLUMNS = {
    "shells": ["embryo", "shell", "shell_points", "shell_um3", "touches_border", "convex"],
    "frames": [
        *META, "shell", "fg_points", "a1_points", "shell_points", "inside_frac", "inside_frac_recentered",
        "fill_fg", "fill_a1", "capacity_fg", "capacity_a1", *(f"out_c_{a}" for a in AXES),
        "n_cells", "cell_in_med", "cell_in_p10", "n_cells_below_080", "passes",
    ],
    "cells": [*META, "shell", "label", "cell", "n_true", "n_inside", "cell_in"],
    "extent": [*FRAME_ID, "is_t0", *EXTENT_COLS],
    "volume_total": [*META, "v_tot_vox", "v_tot_um3", "v_tot_over_t0"],
    "divisions": [
        *EVENT_COLS, "v_m_vox", "n_m", "gap_m", "v_d1_vox", "v_d2_vox", "n_common",
        "r", "s", "s_pred", "n_ref", "status",
    ],
    "division_by_mother": ["mother", "n_s", "s_med", "s_q1", "s_q3", "n_r", "r_med", "abs_err_med"],
    "volume_pred": [
        *FRAME_ID, "cell", "v_true_vox", "v_pred_vox", "v_pred2_vox", "rel_err", "rel_err2", "m", "n_ref_m", "status",
    ],
}


def read_fixed_frames(path):
    frames = pd.read_csv(path, usecols=FRAME_ID)[FRAME_ID].drop_duplicates(ignore_index=True)
    stages = set(frames["stage"])
    grouped = frames.groupby(["embryo", "stage"]).size()
    if (
        len(frames) != 102 or set(frames["embryo"]) != set(EMBRYOS) or len(stages) != 6
        or len(grouped) != 102 or not grouped.eq(1).all() or frames.duplicated(FRAME_KEY).any()
        or not set(audit.JUDGED_STAGES).issubset(stages)
    ):
        raise ValueError("固定帧表须为 102 个唯一胚与帧，17 胚 × 6 阶段各一帧")
    return frames


def with_start_frames(fixed, starts):
    starts_table = pd.DataFrame(
        [(embryo, frame, "") for embryo, frame in starts.items()], columns=FRAME_ID
    )
    return pd.concat([fixed[FRAME_ID], starts_table], ignore_index=True).drop_duplicates(FRAME_KEY)


def run_boundary(out, root, dataset, fixed, transforms):
    names = read_name_dictionary(dataset / "name_dictionary.csv")
    frame_rows, shell_rows, extent_rows, timings, checks = [], [], [], [], {}
    with ExitStack() as stack:
        handles = {
            name: stack.enter_context((out / f"{name}.csv").open("w", newline="", encoding="utf-8"))
            for name in ("shells", "frames", "cells", "extent")
        }
        writers = {name: csv.DictWriter(handle, fieldnames=COLUMNS[name]) for name, handle in handles.items()}
        for writer in writers.values():
            writer.writeheader()

        for embryo, frames in fixed.groupby("embryo", sort=False):
            transform = transforms[embryo]
            frame_t0 = transform["frame_t0"]
            rotation = np.asarray(transform["rotation_seg_to_body"])
            origin = np.asarray(transform["origin_um"])
            envelope_file = root / "data/derived/m1/embryo_envelope" / f"{embryo}.json"
            t0 = json.loads(envelope_file.read_text(encoding="utf-8"))["t0"]
            paths = list_segcell_files(dataset, embryo)
            raw_t0 = read_segcell_labels(paths[frame_t0])
            grid_t0 = raw_t0[::2, ::2, ::2]
            f0 = filled_domain(raw_t0)[::2, ::2, ::2]
            lattice = np.indices(grid_t0.shape, dtype=np.int32).reshape(3, -1).T
            body = grid_points_body(lattice, rotation, origin, audit.SPACING)
            ellipsoid = (~envelope_out_of_bounds(body, t0)).reshape(grid_t0.shape)
            shells = audit.build_shells(f0, ellipsoid)
            count = {shell: int(mask.sum()) for shell, mask in shells.items()}
            checks[embryo] = {
                "t0_foreground_in_F0": bool(f0[grid_t0 > 0].all()),
                **{
                    f"{small}_in_{large}": bool(shells[large][shells[small]].all())
                    for small, large in (("F0", "F1"), ("F1", "F2"), ("F2", "F4"), ("F0", "CH0"), ("CH0", "CH2"))
                },
            }
            if not all(checks[embryo].values()) or not all(count.values()):
                raise ValueError(f"{embryo} 的壳为空或未通过包含关系自检")
            t0_extent = audit.extent(body[(grid_t0 > 0).ravel()])
            c_t0 = np.array([t0_extent[f"c_{axis}"] for axis in AXES])
            batch_shells = [
                {
                    "embryo": embryo, "shell": name, "shell_points": count[name],
                    "shell_um3": count[name] * audit.SPACING ** 3,
                    "touches_border": audit.touches_border(mask), "convex": audit.CONVEX[name],
                }
                for name, mask in shells.items()
            ]
            writers["shells"].writerows(batch_shells)
            handles["shells"].flush()
            shell_rows.extend(batch_shells)
            if frame_t0 not in set(frames["frame"]):
                row = {"embryo": embryo, "frame": frame_t0, "stage": "", "is_t0": True, **t0_extent}
                writers["extent"].writerow(row)
                extent_rows.append(row)

            for frame in frames.itertuples(index=False):
                start = perf_counter()
                meta = {**frame._asdict(), "rel": audit.relation(frame.frame, frame_t0)}
                is_t0 = frame.frame == frame_t0
                if is_t0:
                    raw, a1 = raw_t0, f0
                else:
                    raw = read_segcell_labels(paths[frame.frame])
                    if raw.shape != raw_t0.shape:
                        raise ValueError(f"{embryo}:{frame.frame} 的分割形状与起始帧不同")
                    a1 = filled_domain(raw)[::2, ::2, ::2]
                grid = raw[::2, ::2, ::2]
                fg = (grid > 0).ravel()
                if not fg.any():
                    raise ValueError(f"{embryo}:{frame.frame} 的前景为空")
                frame_extent = t0_extent if is_t0 else audit.extent(body[fg])
                row = {**frame._asdict(), "is_t0": is_t0, **frame_extent}
                writers["extent"].writerow(row)
                extent_rows.append(row)
                c_t = np.array([frame_extent[f"c_{axis}"] for axis in AXES])
                shift = audit.recenter_shift(c_t0, c_t, rotation)

                for name, shell in shells.items():
                    counts = audit.frame_counts(grid, a1, shell)
                    cells = audit.cell_containment(grid, shell)
                    summary = audit.frame_summary(cells)
                    centroid = audit.outside_centroid(grid, shell, body)
                    row = {
                        **meta, "shell": name, **counts,
                        "inside_frac_recentered": audit.recentered_inside_frac(grid, shell, shift),
                        **{f"out_c_{axis}": value if np.isfinite(value) else None
                           for axis, value in zip(AXES, centroid, strict=True)},
                        **summary, "passes": audit.frame_passes(counts, summary),
                    }
                    writers["frames"].writerow(row)
                    frame_rows.append(row)
                    for cell in cells.itertuples(index=False):
                        writers["cells"].writerow(
                            {**meta, "shell": name, **cell._asdict(), "cell": names.get(cell.label, "")}
                        )
                for handle in handles.values():
                    handle.flush()
                seconds = perf_counter() - start
                timings.append({**frame._asdict(), "seconds": seconds})
                print(f"A {embryo} {frame.frame} {frame.stage} {seconds:.3f} s", flush=True)

    return pd.DataFrame(shell_rows), pd.DataFrame(frame_rows), pd.DataFrame(extent_rows), timings, checks


def write_table(out, name, table):
    table.to_csv(out / f"{name}.csv", index=False, columns=COLUMNS[name])


def division_by_mother(divisions):
    data = divisions[["mother", "s", "r"]].copy()
    both = np.isfinite(divisions["s"]) & np.isfinite(divisions["s_pred"])
    data["abs_err"] = (divisions["s"] - divisions["s_pred"]).abs().where(both)
    return data.groupby("mother", as_index=False).agg(
        n_s=("s", "count"), s_med=("s", "median"),
        s_q1=("s", lambda x: x.quantile(0.25)), s_q3=("s", lambda x: x.quantile(0.75)),
        n_r=("r", "count"), r_med=("r", "median"), abs_err_med=("abs_err", "median"),
    )


def run_volume(out, vol_path, event_path, fixed, starts, *, development):
    vol = pd.read_csv(vol_path, usecols=VOL_COLS)[VOL_COLS]
    events = pd.read_csv(event_path, usecols=EVENT_COLS)[EVENT_COLS]
    if set(vol["embryo"]) != set(starts) or set(events["embryo"]) != set(starts):
        raise ValueError("体积表、事件表与固定帧表的胚名须一致")
    if not np.isfinite(vol["n_voxels"]).all() or not vol["n_voxels"].gt(0).all():
        raise ValueError("体积表中存在无效体素数")
    audit.daughters_map(events)
    split_data = audit.division_table(vol, events)
    divisions = audit.loo_split(split_data)

    totals = with_start_frames(fixed, starts).merge(
        audit.total_volume(vol), on=FRAME_KEY, how="left", validate="one_to_one"
    )
    start_frames = totals["embryo"].map(starts)
    if totals["v_tot_vox"].isna().any():
        raise ValueError("存在没有实测总体积的固定帧或起始帧")
    totals["rel"] = [
        audit.relation(frame, t0) for frame, t0 in zip(totals["frame"], start_frames, strict=True)
    ]
    initial_totals = totals.loc[totals["rel"].eq("same")].set_index("embryo")["v_tot_vox"]
    totals["v_tot_um3"] = totals["v_tot_vox"] * audit.VOXEL_UM3
    totals["v_tot_over_t0"] = totals["v_tot_vox"] / totals["embryo"].map(initial_totals)
    after = totals.loc[totals["rel"].eq("after"), FRAME_ID]
    observed = after.merge(vol, on=FRAME_KEY, validate="one_to_many")
    initial = vol.loc[vol["frame"].eq(vol["embryo"].map(starts))]
    prediction_rows, initial_checks = [], {}

    for embryo, start in initial.groupby("embryo", sort=False):
        v0 = start.set_index("cell")["n_voxels"].to_dict()
        if set(v0) != ROOT_CELLS:
            raise ValueError(f"{embryo} 起始帧的细胞名与规定四细胞不一致")
        refs = events.loc[events["embryo"].ne(embryo)]
        daughters = audit.daughters_map(refs)
        shares = {mother: pred for mother, (pred, _) in audit.split_prediction(split_data, embryo).items()}
        prediction = audit.propagate(v0, daughters, shares)
        initial_checks[embryo] = {cell: float((prediction[cell] - v0[cell]) / v0[cell]) for cell in sorted(v0)}
        if any(initial_checks[embryo].values()):
            raise ValueError(f"{embryo} 起始四细胞体积误差非零")
        if development and embryo != DEV_EMBRYO:
            continue

        multipliers = audit.stage_multiplier(totals, embryo)
        for row in observed.loc[observed["embryo"].eq(embryo)].itertuples(index=False):
            pred = prediction.get(row.cell, np.nan)
            status = "ok" if np.isfinite(pred) else "unpredictable" if row.cell in prediction else "not_in_tree"
            m, n_ref_m = multipliers.get(row.stage, (np.nan, 0))
            pred2 = pred * m
            prediction_rows.append({
                "embryo": embryo, "frame": row.frame, "stage": row.stage, "cell": row.cell,
                "v_true_vox": row.n_voxels, "v_pred_vox": pred, "v_pred2_vox": pred2,
                "rel_err": (pred - row.n_voxels) / row.n_voxels,
                "rel_err2": (pred2 - row.n_voxels) / row.n_voxels,
                "m": m, "n_ref_m": n_ref_m, "status": status,
            })

    predictions = pd.DataFrame(prediction_rows, columns=COLUMNS["volume_pred"])
    write_table(out, "volume_total", totals)
    write_table(out, "divisions", divisions)
    write_table(out, "division_by_mother", division_by_mother(divisions))
    write_table(out, "volume_pred", predictions)
    return totals, divisions, predictions, initial_checks


def distribution(values):
    series = pd.Series(values, dtype=float)
    finite = series.loc[np.isfinite(series)]
    if finite.empty:
        return "NA"
    q1, med, q3 = finite.quantile([0.25, 0.5, 0.75])
    return f"{med:.4f} [{q1:.4f}, {q3:.4f}]"


def markdown_table(headers, rows):
    return [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
        *("| " + " | ".join(map(str, row)) + " |" for row in rows),
    ]


def boundary_description(frames, extents, verdicts):
    after = frames.loc[frames["rel"].eq("after")]
    rows = [
        [shell, stage, len(group), *(distribution(group[name]) for name in MEASURES)]
        for (shell, stage), group in after.groupby(["shell", "stage"], sort=False)
    ]
    desc = [
        "## 边界描述", "",
        "仅用 after 帧。统计值为跨胚中位数 [Q1, Q3]。", "",
        *markdown_table(["壳", "阶段", "帧数", *MEASURES], rows), "",
        "漏出点的体坐标质心在两侧都漏时会相消。重新居中的量用了当帧位置，仅作描述，不能解释成纯平移的贡献。", "",
        "### 判定范围内的计数", "",
        *markdown_table(["壳", "阶段", "判定帧数", "通过帧数"],
                        verdicts[["shell", "stage", "n_judged", "n_pass"]].itertuples(index=False, name=None)), "",
        "### 前景容量与夹层补全容量", "",
        "各壳在全部固定帧中 capacity_fg 为真而 capacity_a1 为假的帧数。", "",
        *markdown_table(["壳", "帧数"], (
            [shell, int((group["capacity_fg"] & ~group["capacity_a1"]).sum())]
            for shell, group in frames.groupby("shell", sort=False)
        )), "",
        "### 外形范围相对起点的变化", "",
        "按阶段汇总各胚相对起点的变化（µm，中位数 [Q1, Q3]）。这些量仅描述变化，不能区分转动、形变、分割偏差和漂移。", "",
    ]
    baseline = extents.loc[extents["is_t0"]].set_index("embryo")[EXTENT_COLS]
    fixed_extents = extents.loc[extents["stage"].ne("")]
    deltas = fixed_extents[EXTENT_COLS] - baseline.loc[fixed_extents["embryo"]].set_axis(fixed_extents.index)
    deltas["stage"] = fixed_extents["stage"]
    desc.extend(markdown_table(
        ["阶段", *EXTENT_COLS],
        ([stage, *(distribution(group[col]) for col in EXTENT_COLS)]
         for stage, group in deltas.groupby("stage", sort=False)),
    ))
    return desc


def formal_conclusion(shells, frames, verdicts):
    judged = frames.loc[frames["rel"].eq("after") & frames["stage"].isin(audit.JUDGED_STAGES)]
    recommended, tied = audit.recommended_shell(verdicts, shells)
    lines = ["## 边界结论", ""]
    if recommended is None:
        lines.extend(["这八个候选在指定帧上均未达标", ""])
        failures = [
            [shell, stage, int((~g["capacity_fg"]).sum()), int((~g["cell_in_med"].ge(audit.MED_MIN)).sum()),
             int((~g["cell_in_p10"].ge(audit.P10_MIN)).sum())]
            for (shell, stage), g in judged.groupby(["shell", "stage"], sort=False)
        ]
        lines.extend(markdown_table(["壳", "阶段", "容量失败", "中位数失败", "第 10 百分位失败"], failures))
    else:
        passing = set(verdicts.loc[verdicts["shell_passes"], "shell"])
        lines.append(f"通过的壳为 {'、'.join(name for name in audit.SHELLS if name in passing)}。建议采用的边界为 {recommended}。")
        info = []
        for name in audit.SHELLS:
            if name not in passing:
                continue
            border = int(shells.loc[shells["shell"].eq(name), "touches_border"].sum())
            fill = float(judged.loc[judged["shell"].eq(name), "fill_a1"].median())
            convex = "近似" if name == "CH2" else "是" if audit.CONVEX[name] else "否"
            info.append([name, convex, border, f"{fill:.4f}"])
            if name == recommended:
                if border > 0:
                    lines.append("该壳在部分胚上触及数组边缘，体积可能受截断影响。")
                if fill < audit.LOOSE_FILL:
                    lines.append("该壳相对胚体明显偏松。")
        if tied:
            lines.append(f"壳点数中位数并列的壳为 {'、'.join(tied)}。")
        lines.extend(["", *markdown_table(["壳", "凸", "触边胚数", "44 个判定帧的 fill_a1 中位数"], info)])

    lines.extend([
        "", "通过这项工程判据只授权在该边界上进行允许留空的静态求解和计时。通过不能证明存在实际的壁面约束或路线一成立。", "",
        "### 按胚计数", "",
    ])
    embryo_pass = judged.groupby(["shell", "embryo"], sort=False).agg(
        all_pass=("passes", "all"), n_stages=("stage", "nunique")
    )
    lines.extend(markdown_table(
        ["壳", "本胚判定帧全部通过", "三个阶段均有判定帧且全部通过"],
        ([shell, f"{int(group['all_pass'].sum())}/17",
          f"{int((group['all_pass'] & group['n_stages'].eq(3)).sum())}/10"]
         for shell, group in embryo_pass.groupby(level="shell", sort=False)),
    ))
    return lines


def volume_description(totals, divisions, predictions, *, development):
    if development:
        totals = totals.loc[totals["embryo"].eq(DEV_EMBRYO)]
        divisions = divisions.loc[divisions["embryo"].eq(DEV_EMBRYO)]
    lines = [
        "## 体积", "",
        *(["开发摘要仅列 Sample04。", ""] if development else []),
        "总体积汇总有名字的细胞。下表按固定帧阶段列 v_tot_over_t0 的中位数 [Q1, Q3]。", "",
        *markdown_table(["阶段", "固定帧数", "v_tot_over_t0"], (
            [stage, len(group), distribution(group["v_tot_over_t0"])]
            for stage, group in totals.loc[totals["stage"].ne("")].groupby("stage", sort=False)
        )), "",
        "r 包含分割滞后和取样时点的差异，不能解释成真实的体积损失。", "",
    ]
    r = divisions.loc[np.isfinite(divisions["r"]), "r"]
    paired_s = divisions.loc[np.isfinite(divisions["s"]) & np.isfinite(divisions["s_pred"])]
    lines.extend(markdown_table(
        ["分裂量", "有效事件数", "中位数 [Q1, Q3]"],
        [["r", len(r), distribution(r)],
         ["绝对份额误差", len(paired_s), distribution((paired_s["s"] - paired_s["s_pred"]).abs())]],
    ))

    per_frame = []
    volume_by_frame = totals.set_index(FRAME_KEY)["v_tot_vox"]
    for (embryo, frame, stage), group in predictions.groupby(FRAME_ID, sort=False):
        ok = group["status"].eq("ok")
        paired = group.loc[ok & np.isfinite(group["rel_err"]) & np.isfinite(group["rel_err2"])]
        row = {
            "embryo": embryo, "frame": frame, "stage": stage, "n_cells": len(group), "n_paired": len(paired),
            **{status: int(group["status"].eq(status).sum()) for status in PRED_STATUS},
            "volume_fraction": group.loc[ok, "v_true_vox"].sum() / volume_by_frame.loc[(embryo, frame)],
        }
        for err in ("rel_err", "rel_err2"):
            absolute = paired[err].abs()
            row.update({f"{err}_med": absolute.median(), f"{err}_p90": absolute.quantile(0.90)})
        per_frame.append(row)

    lines.extend([
        "", "### 留一递推误差", "",
        '守恒版的误差同时含有“表观体积不守恒（r ≠ 1）的逐代累积”和“份额没猜对”。',
        '总量修正版用了“已知该帧属于哪个阶段”这一条件，是敏感性分析，不是只凭起点的预测。', "",
        "两版误差取同一批 status 为 ok 且两版误差均有限的细胞。逐帧计算绝对相对误差的中位数和第 90 百分位，再跨胚汇总为中位数 [Q1, Q3]。", "",
    ])
    if per_frame:
        stats = pd.DataFrame(per_frame)
        perf_cols = [f"{err}_{q}" for err in ("rel_err", "rel_err2") for q in ("med", "p90")]
        lines.extend(markdown_table(
            ["阶段", "细胞总数", *PRED_STATUS, "配对数", "ok 体积占比", *perf_cols],
            ([stage, *(int(group[col].sum()) for col in ("n_cells", *PRED_STATUS, "n_paired")),
              *(distribution(group[col]) for col in ("volume_fraction", *perf_cols))]
             for stage, group in stats.groupby("stage", sort=False)),
        ))
        lines.extend([
            "", "### 逐帧 ok 细胞真实体积占 V_tot 的比例", "",
            *markdown_table(["胚", "帧", "阶段", "ok 体积占比"], (
                [row.embryo, row.frame, row.stage, f"{row.volume_fraction:.4f}"]
                for row in stats.itertuples(index=False)
            )),
        ])
    return lines


def write_summary(path, conclusion, *, a_description, b_description, development, rel_counts=None):
    lines = ["开发运行，不出结论", ""] if development else []
    lines.extend([
        "本审计不含任何模型或预测分数。",
        "在同一抽样网格上，若某细胞的预测体积恰等于真实体积且预测完全留在壳内，它与真实细胞的重合度不超过 `cell_in`。"
        "这是逐细胞、等体积条件下的上限，不是预测，也不是整帧重建能达到的值。",
        "结论只针对本任务书列出的八个候选壳和指定的帧。有壳通过只表示该壳没有被这项必要条件排除。"
        "17 个胚都参与了选壳，后续在同一批胚上的留一比较不是独立检验。",
    ])
    if rel_counts is not None:
        prefix = "固定帧全表元数据" if development else "固定帧与起始帧的关系"
        lines.extend(["", f"{prefix}为 {rel_counts['after']} 帧 after、{rel_counts['same']} 帧 same、"
                      f"{rel_counts['before']} 帧 before。"])
    lines.extend(["", *a_description, ""])
    if not development:
        lines.extend([*conclusion, ""])
    lines.extend(b_description)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("dev", "formal"))
    mode = parser.parse_args(argv).mode
    development = mode == "dev"
    started = datetime.now(timezone.utc)
    root = find_repo_root()
    out = root / "runs" / ("boundary_audit_dev" if development else "boundary_audit")
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"输出目录已存在 {out}")
    cfg = load_config()
    if cfg.seg_voxel_um != 0.25:
        raise ValueError("分割体素间距须为 0.25 µm")
    hashes = {}
    for path, expected in INPUT_SHA256.items():
        hashes[path] = sha256_file(root / path)
        if hashes[path] != expected:
            raise ValueError(f"SHA-256 不符 {path}，实测 {hashes[path]}，要求 {expected}")
    fixed = read_fixed_frames(root / FIXED_PATH)
    transforms = {
        embryo: json.loads((root / "data/derived/transforms" / f"{embryo}.json").read_text(encoding="utf-8"))
        for embryo in fixed["embryo"].unique()
    }
    starts = {embryo: transform["frame_t0"] for embryo, transform in transforms.items()}
    rel = [
        audit.relation(frame, starts[embryo])
        for embryo, frame in fixed[FRAME_KEY].itertuples(index=False, name=None)
    ]
    rel_counts = {name: rel.count(name) for name in ("after", "same", "before")}
    if rel_counts != {"after": 95, "same": 6, "before": 1}:
        raise ValueError(f"固定帧与起始帧的关系不符 {rel_counts}")
    judged_counts = fixed.loc[np.array(rel) == "after", "stage"].value_counts()
    if [int(judged_counts.get(stage, 0)) for stage in audit.JUDGED_STAGES] != [10, 17, 17]:
        raise ValueError("各判定阶段的 after 帧数须为 10、17、17")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    code_hashes = {path: sha256_file(root / path) for path in CODE_PATHS}
    out.mkdir(exist_ok=False)

    a_frames = fixed.loc[fixed["embryo"].eq(DEV_EMBRYO)] if development else fixed
    start = perf_counter()
    shells, frames, extents, frame_times, shell_checks = run_boundary(out, root, cfg.dataset_g_dir, a_frames, transforms)
    a_seconds = perf_counter() - start
    print(f"A 共 {a_seconds:.3f} s", flush=True)

    start = perf_counter()
    totals, divisions, predictions, t0_checks = run_volume(
        out, root / VOL_PATH, root / EVENT_PATH, fixed, starts, development=development
    )
    b_seconds = perf_counter() - start
    print(f"B 共 {b_seconds:.3f} s", flush=True)

    verdicts = audit.shell_verdicts(frames)
    conclusion = []
    if development:
        verdicts["shell_passes"] = pd.NA
    else:
        conclusion = formal_conclusion(shells, frames, verdicts)
    verdicts.to_csv(out / "verdicts.csv", index=False)
    write_summary(
        out / "summary.md", conclusion, a_description=boundary_description(frames, extents, verdicts),
        b_description=volume_description(totals, divisions, predictions, development=development),
        development=development, rel_counts=rel_counts,
    )
    manifest = {
        "commit": commit, "code_sha256": code_hashes, "input_sha256": hashes, "mode": mode,
        "started_utc": started.isoformat(), "finished_utc": datetime.now(timezone.utc).isoformat(),
        "a_seconds": a_seconds, "b_seconds": b_seconds, "frame_times": frame_times,
        "shell_checks": shell_checks, "t0_relative_errors": t0_checks,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
