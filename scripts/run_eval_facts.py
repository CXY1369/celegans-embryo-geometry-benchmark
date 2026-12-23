#!/usr/bin/env python
"""Build the CShaper evaluation facts tables from the fixed input allowlist."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import product
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
import pandas as pd

from embryo4d.audit import eval_facts as facts, seg_facts as seg
from embryo4d.audit.envelope import envelope_normalized_radius
from embryo4d.config import load_config
from embryo4d.geometry.power_formal import pair_set_scores
from embryo4d.io.cshaper import list_segcell_files, read_name_dictionary, read_segcell_labels, read_stat_csv
from embryo4d.manifest import hash_paths, sha256_file

COVERAGE_SHA256 = "4bff16e1086e52a9581d23bebe18b3cb3ac0017ca05867a6c6f74b3d9d262e67"
DEV_ARGS = ["--out", "runs/eval_facts_dev", "--embryo", "Sample04", "--max-birth-frame", "30"]
DIVISION_STAGES = seg.STAGES[:4]
POSITION_STAGES = seg.STAGES[1:3]
WINDOWS = {"A": (1, 2), "B": (2, 3)}
RANGES = ("all", "replay", "replay_both")
OUTCOMES = (*facts.DECIDED, "undecidable", "unstable", "not_observable")
LAYER_COUNTS = ("L0", "L1", "decided", *OUTCOMES)
DIVISION_KEY = ["embryo", "mother", "birth_frame"]
EVENT_COUNTS = [
    "n_divisions", "n_frames_pass10", "n_local_decidable", "n_both", "n_changed",
    *(f"n_j_{outcome}" for outcome in OUTCOMES),
]
REF_COLUMNS = ["ref_support", "ref_yes", "j_in_ref"]
COORDS = ["ap", "lr", "dv"]
FOUNDERS = {"ABa", "ABp", "EMS", "P2"}
DOMAINS = ("train_ell", "box", "own_ell")
TRUTHS = ("stat_pos", "adj18")
SCORES = ("precision", "recall", "f1", "jaccard")
SCALES = ("B_train_um", "B_eval_um", "Bcell_train_um", "Bcell_eval_um")
OOB_MEASURES = ("n_out", "frac_out", "mean_excess", "r_max")
COORDINATE_NOTE = (
    "体轴原点是本胚 frame_t0 的分割前景质心。旋转由截至该帧的核确定。"
    "体轴坐标量均以已给定配准体轴和 t0 前景原点为条件。"
)

SCHEMAS = {
    "events": [
        "embryo", "mother", "j", "birth_frame", "stage", "post_window", "in_replay",
        "frames_pass10", "passed_L1", "fail_reasons", "first_fail", "pre_state", "post_state",
        "n_yes_with_conflict", "outcome", *REF_COLUMNS, *(f"{c}_replay" for c in REF_COLUMNS),
    ],
    "divisions": [
        "embryo", "mother", "daughter_1", "daughter_2", "birth_frame", "stage", "post_window",
        "frames_exist", "division_fail_reason", "frames_pass10", "in_replay", "replay_fail",
        "nuclei_ok", "n_j_union", "n_j_gap", "mother_seg_in_post", "daughter_seg_in_pre",
        "max_excluded_fg_frac",
        *(f"n_j_{item}{suffix}" for suffix in ("", "_ref_all", "_ref_replay") for item in LAYER_COUNTS),
    ],
    "events_by_embryo": ["embryo", "stage", "post_window", "range", "scope", *EVENT_COUNTS],
    "events_by_stage": [
        "stage", "post_window", "range", "scope", *EVENT_COUNTS, "n_local_min", "n_local_median",
        "n_local_max", "n_embryos_gain_and_loss", "n_embryos_gain_or_loss",
    ],
    "position_frames": "embryo init_frame end_frame stage frame n_nuc t_min".split(),
    "position_folds": [
        "fold", "m_min", "stage", "n_names", "n_edges_knn", "n_edges_kept", "n_isolated", "n_edges_eval",
        *SCALES, "heldout_edge_cov", "heldout_name_cov", "heldout_extra_names", "train_n_nuc_min",
        "train_n_nuc_max", "name_jaccard_median", "n_train_same_set", "reason",
    ],
    "position_edges": ["fold", "m_min", "stage", *facts.EDGE_COLUMNS],
    "voronoi_frames": [
        "embryo", "frame", "stage", "n_nuc", "n_common", "in_all_pass", "in_formal_102", "domain",
        "truth", "status", "reason", *SCORES, "n_true", "n_pred", "n_shared", "n_empty_sites",
        "n_sites_outside", "n_points", "seconds",
    ],
    "voronoi_by_stage": [
        "frame_set", "stage", "domain", "truth", "n_embryos", "n_frames", "n_skipped", "n_empty_truth",
        *(f"{metric}_{q}" for metric in SCORES for q in ("q25", "median", "q75")),
    ],
    "ellipsoid_widths": [
        "embryo", "w_ap", "w_lr", "w_dv", "fold_w_ap", "fold_w_lr", "fold_w_dv", "init_frame",
        "first4_frame", "init_minus_first4", "init4_centroid_offset_um",
    ],
    "oob_frames": ["embryo", "frame", "stage", "in_replay", "n_nuc", "ref", *OOB_MEASURES],
    "oob_by_stage": [
        "stage", "ref", "n_embryos",
        *(column for metric in OOB_MEASURES
          for column in (f"{metric}_median", f"{metric}_max", f"n_embryos_{metric}_nonzero")),
    ],
    "oob_nested": [
        "fold", "stage", "n_valid", "n_missing", "max_frac_out", "median_frac_out",
        "max_mean_excess", "median_mean_excess",
    ],
}


class AuditStop(RuntimeError):
    """An input disagrees with a task-book stopping condition."""


@dataclass
class NucleusFrame:
    names: set[str]
    ordered_names: list[str]
    points: np.ndarray
    t_min: float

    @property
    def stage(self):
        return seg.stage(len(self.names))


@dataclass
class Embryo:
    frames: dict[int, NucleusFrame]
    init_frame: int
    end_frame: int
    t0: dict

    def in_replay(self, frame):
        return self.init_frame <= frame <= self.end_frame


def parse_args(argv):
    if not argv:
        return Path("runs/eval_facts"), False
    if list(argv) == DEV_ARGS:
        return Path("runs/eval_facts_dev"), True
    raise SystemExit("参数无效。正式模式无参数，开发模式使用 " + " ".join(DEV_ARGS))


def required(paths):
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"缺少必需输入 {path}")
    return paths


def read_json(path):
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def read_inputs(cfg):
    root = cfg.repo_root
    coverage_path, formal_path = required([root / "runs/r2_facts/coverage.csv", root / "runs/l2a_formal/frames.csv"])
    digest = sha256_file(coverage_path)
    if digest != COVERAGE_SHA256:
        raise AuditStop(f"coverage.csv SHA-256 不符 {digest}")
    formal = pd.read_csv(formal_path, usecols=["embryo", "frame"]).drop_duplicates()
    if len(formal) != 102:
        raise AuditStop(f"正式帧去重后应有 102 帧，实有 {len(formal)} 帧")
    baseline = pd.read_csv(coverage_path, usecols=["embryo", "frame", "pass_10", "n_common"])
    baseline = baseline.set_index(["embryo", "frame"], verify_integrity=True)

    trajectories_path, events_path = required([cfg.derived_dir / "trajectories.csv", cfg.derived_dir / "events.csv"])
    trajectories = pd.read_csv(trajectories_path, usecols=["embryo", "cell", "frame", "t_min", *COORDS])
    events = pd.read_csv(events_path, usecols=[
        "embryo", "mother", "daughter_1", "daughter_2", "birth_frame", "mother_end_frame",
    ])
    paths = [*required([cfg.config_path]), coverage_path, formal_path, trajectories_path, events_path]
    by_embryo = {}
    for name in cfg.embryos:
        transform, envelope = required([
            cfg.derived_dir / "transforms" / f"{name}.json",
            cfg.derived_dir / "m1/embryo_envelope" / f"{name}.json",
        ])
        paths.extend([transform, envelope])
        init_frame = read_json(transform)["frame_t0"]
        t0 = read_json(envelope)["t0"]
        frames = {}
        for frame, group in trajectories.loc[trajectories["embryo"].eq(name)].groupby("frame"):
            ordered = group.sort_values("cell")
            ordered_names = ordered["cell"].tolist()
            frames[frame] = NucleusFrame(
                set(ordered_names), ordered_names, ordered[COORDS].to_numpy(), float(ordered["t_min"].iloc[0]),
            )
        if init_frame not in frames or frames[init_frame].names != FOUNDERS:
            raise AuditStop(f"{name} 第 {init_frame} 帧核名与四个创始细胞不符")
        end_frame = next((f for f, info in frames.items() if len(info.names) >= 24), None)
        if end_frame is None:
            raise AuditStop(f"{name} 核表没有至少 24 个核的帧，无法确定位置档")
        by_embryo[name] = Embryo(frames, init_frame, end_frame, t0)
    formal_keys = set(formal[["embryo", "frame"]].itertuples(index=False, name=None))
    return by_embryo, events, baseline, formal_keys, paths


def event_j_row(key, j, pre, post, segs, stat):
    parent = {key["mother"]}
    children = {key["daughter_1"], key["daughter_2"]}
    coverage = {frame: record[0] for frame, record in segs.items()}
    missing = [
        ("duplicate_labels", any(c.labels_by_name is None for c in coverage.values())),
        ("no_stat_frame", any(frame not in stat for frame in (*pre, *post))),
        ("mother_not_seg", any(not parent <= coverage[f].names for f in pre)),
        ("daughter_not_seg", any(not children <= coverage[f].names for f in post)),
        ("j_not_seg", any(j not in c.names for c in coverage.values())),
    ]
    reasons = [reason for reason, failed in missing if failed]
    row = {**key, "j": j, "passed_L1": not reasons, "fail_reasons": ";".join(reasons),
           "first_fail": reasons[0] if reasons else "", "outcome": "not_observable"}
    if reasons:
        return row

    def state(frame, cell):
        pair = tuple(sorted((cell, j)))
        return facts.pair_state(stat[frame].get(pair), pair in segs[frame][1])

    pre_state = facts.window_state(*(state(frame, key["mother"]) for frame in pre))
    daughter_states = [(state(frame, key["daughter_1"]), state(frame, key["daughter_2"])) for frame in post]
    post_state = facts.window_state(*(facts.post_frame_state(*pair) for pair in daughter_states))
    return {
        **row, "pre_state": pre_state, "post_state": post_state,
        "n_yes_with_conflict": sum({"yes", "conflict"} == set(pair) for pair in daughter_states),
        "outcome": facts.transition(pre_state, post_state),
    }


def division_rows(embryo, nuclei, events, seg_frames, lookup, stat, init_frame, end_frame):
    divisions, elem = [], []
    first_frame, last_frame = min(nuclei), max(nuclei)
    for event in events.itertuples(index=False):
        b = event.birth_frame
        daughters = {event.daughter_1, event.daughter_2}
        pre = (b - 2, b - 1)
        for window, offsets in WINDOWS.items():
            post = tuple(b + offset for offset in offsets)
            frames = (*pre, *post)
            have = {f for f in frames if f in nuclei and f in seg_frames}
            segs = {f: lookup(f) for f in sorted(have)}
            key = dict(
                embryo=embryo, mother=event.mother, daughter_1=event.daughter_1, daughter_2=event.daughter_2,
                birth_frame=b, stage=seg.stage(len(nuclei[b])), post_window=window,
            )
            fail = []
            replay_fail = []
            if pre[0] < init_frame:
                replay_fail.append("pre_before_init")
            if post[-1] > end_frame:
                replay_fail.append("post_after_end")
            frames_exist = len(have) == len(frames)
            frames_pass10 = frames_exist and all(result.metrics["pass_10"] for result, _ in segs.values())
            key.update(in_replay=not replay_fail, frames_pass10=frames_pass10)
            if pre[0] < first_frame:
                fail.append("pre_before_first_frame")
            if post[-1] > last_frame:
                fail.append("post_after_last_frame")
            if any(first_frame <= f <= last_frame and f not in have for f in frames):
                fail.append("no_seg_file")
            if frames_exist:
                if any(event.mother not in nuclei[f] for f in pre):
                    fail.append("mother_not_in_pre_nuclei")
                if any(not daughters <= nuclei[f] for f in post):
                    fail.append("daughters_not_in_post_nuclei")
            nuclei_ok = frames_exist and not fail

            def seg_present(window_frames, targets):
                if not set(window_frames) <= have:
                    return np.nan
                return any(targets & segs[f][0].names for f in window_frames)

            n_union, max_excluded = np.nan, np.nan
            candidates, gap_count = set(), 0
            if frames_exist:
                excluded = daughters | {event.mother}
                window_names = [nuclei[f] for f in frames]
                n_union = len(set.union(*window_names) - excluded)
                max_excluded = pd.Series([r.metrics["excluded_fg_frac"] for r, _ in segs.values()]).max()
                if nuclei_ok:
                    present_in_windows = set.intersection(*window_names) - excluded
                    candidates = present_in_windows.intersection(
                        *(nuclei.get(f, set()) for f in range(pre[0], post[-1] + 1))
                    )
                    gap_count = len(present_in_windows - candidates)
            elem.extend(event_j_row(key, j, pre, post, segs, stat) for j in sorted(candidates))
            divisions.append(dict(
                **key, frames_exist=frames_exist, division_fail_reason=";".join(fail),
                replay_fail=";".join(replay_fail), nuclei_ok=nuclei_ok,
                n_j_union=n_union, n_j_L0=len(candidates), n_j_gap=gap_count,
                mother_seg_in_post=seg_present(post, {event.mother}),
                daughter_seg_in_pre=seg_present(pre, daughters), max_excluded_fg_frac=max_excluded,
            ))
    return divisions, elem


def _division_counts(events):
    counts = Counter(events["outcome"])
    return {
        "n_j_L0": len(events), "n_j_L1": int(events["passed_L1"].sum()),
        "n_j_decided": sum(counts[outcome] for outcome in facts.DECIDED),
        **{f"n_j_{outcome}": counts[outcome] for outcome in OUTCOMES},
    }


def _summarize_divisions(rows, suffix):
    decided = rows[f"n_j_decided{suffix}"].gt(0)
    changed = rows[f"n_j_gain{suffix}"].gt(0) | rows[f"n_j_loss{suffix}"].gt(0)
    return dict(
        n_divisions=len(rows), n_frames_pass10=int(rows["frames_pass10"].sum()),
        n_local_decidable=int(decided.sum()), n_both=int((decided & rows["frames_pass10"]).sum()),
        n_changed=int(changed.sum()),
        **{f"n_j_{o}": int(rows[f"n_j_{o}{suffix}"].sum()) for o in OUTCOMES},
    )


def event_tables(division_rows, event_rows, embryos, development):
    divisions = pd.DataFrame(division_rows, columns=SCHEMAS["divisions"])
    events = pd.DataFrame(event_rows, columns=SCHEMAS["events"])
    if not development:
        events = facts.reference_flags(events)
        replay = facts.reference_flags(events.assign(outcome=events["outcome"].where(events["in_replay"])))
        for col in REF_COLUMNS:
            events[f"{col}_replay"] = replay[col]
    division_index = [*DIVISION_KEY, "post_window"]
    groups = dict(tuple(events.groupby(division_index, sort=False)))
    empty = events.iloc[:0]
    for idx, row in divisions.iterrows():
        matches = groups.get(tuple(row[division_index]), empty)
        scopes = [("", matches)]
        if not development:
            scopes += [
                ("_ref_all", matches.loc[matches["j_in_ref"]]),
                ("_ref_replay", matches.loc[matches["j_in_ref_replay"]]),
            ]
        for suffix, subset in scopes:
            for column, count in _division_counts(subset).items():
                divisions.at[idx, f"{column}{suffix}"] = count
    count_cols = [c for c in divisions if c.startswith("n_j_")]
    divisions[count_cols] = divisions[count_cols].astype("Int64")

    in_both = divisions["in_replay"].eq(True) & divisions.groupby(DIVISION_KEY)["in_replay"].transform("sum").eq(2)
    subset_by_range = {
        "all": divisions, "replay": divisions.loc[divisions["in_replay"].eq(True)],
        "replay_both": divisions.loc[in_both],
    }
    per_embryo, by_stage = [], []
    for range_name, subset in subset_by_range.items():
        groups = dict(tuple(subset.groupby(["embryo", "stage", "post_window"], sort=False)))
        range_rows = []
        for embryo, stage, window in product(embryos, DIVISION_STAGES, WINDOWS):
            rows = groups.get((embryo, stage, window), divisions.iloc[:0])
            count_scopes = [("all", "")]
            if not development:
                count_scopes.append(("ref", "_ref_all" if range_name == "all" else "_ref_replay"))
            range_rows.extend(
                dict(embryo=embryo, stage=stage, post_window=window, range=range_name, scope=scope,
                     **_summarize_divisions(rows, suffix))
                for scope, suffix in count_scopes
            )
        per_embryo.extend(range_rows)
        embryo_table = pd.DataFrame(range_rows)
        stage_groups = list(embryo_table.groupby(["stage", "post_window", "scope"], sort=False))
        if range_name != "all":
            total = embryo_table.groupby(["embryo", "post_window", "scope"], as_index=False)[EVENT_COUNTS].sum()
            stage_groups.extend(
                (("replay_all", window, scope), rows)
                for (window, scope), rows in total.groupby(["post_window", "scope"], sort=False)
            )
        for (stage, window, scope), rows in stage_groups:
            local = rows["n_local_decidable"]
            gain, loss = rows["n_j_gain"].gt(0), rows["n_j_loss"].gt(0)
            by_stage.append(dict(
                stage=stage, post_window=window, scope=scope, range=range_name, **rows[EVENT_COUNTS].sum().to_dict(),
                n_local_min=local.min(), n_local_median=local.median(), n_local_max=local.max(),
                n_embryos_gain_and_loss=int((gain & loss).sum()), n_embryos_gain_or_loss=int((gain | loss).sum()),
            ))
    return dict(events=events, divisions=divisions, events_by_embryo=pd.DataFrame(per_embryo),
                events_by_stage=pd.DataFrame(by_stage))


def position_tables(embryos):
    selected, frame_rows = {}, []
    for name, embryo in embryos.items():
        for stage in POSITION_STAGES:
            eligible = [
                f for f, info in embryo.frames.items()
                if embryo.init_frame < f < embryo.end_frame and info.stage == stage
                and len(info.names) == len(info.ordered_names) and np.isfinite(info.points).all()
            ]
            if not eligible:
                raise AuditStop(f"{name} 的 {stage} 位置档没有可选帧")
            frame = facts.lower_median_frame(eligible)
            info = embryo.frames[frame]
            selected[name, stage] = dict(zip(info.ordered_names, info.points, strict=True))
            frame_rows.append(dict(
                embryo=name, init_frame=embryo.init_frame, end_frame=embryo.end_frame, stage=stage,
                frame=frame, n_nuc=len(info.names), t_min=info.t_min,
            ))

    fold_rows, edge_rows = [], []
    for fold, m_min in product(embryos, (5, 8)):
        stages = []
        for stage in POSITION_STAGES:
            heldout = set(selected[fold, stage])
            train = {name: selected[name, stage] for name in embryos if name != fold}
            train_names = [set(coords) for coords in train.values()]
            edges, names = facts.fold_scale(train, heldout, m_min)
            kept = edges.loc[edges["kept"]]
            evaluated = kept.loc[kept["in_heldout"]]
            eval_names = names.loc[names["in_heldout"]]
            connected = set(kept["u"]) | set(kept["v"])
            reason = ""
            if kept.empty:
                reason = "empty_graph" if edges.empty else "no_kept_edges"
            elif evaluated.empty:
                reason = "no_eval_edges"
            key = dict(fold=fold, m_min=m_min, stage=stage)
            stages.append(dict(
                **key, n_names=len(names), n_edges_knn=len(edges), n_edges_kept=len(kept),
                n_isolated=len(names) - len(connected), n_edges_eval=len(evaluated),
                B_train_um=kept["B_e_um"].mean(), B_eval_um=evaluated["B_e_um"].mean(),
                Bcell_train_um=names["B_c_um"].mean(), Bcell_eval_um=eval_names["B_c_um"].mean(),
                heldout_edge_cov=seg.ratio(len(evaluated), len(kept)),
                heldout_name_cov=seg.ratio(len(eval_names), len(names)),
                heldout_extra_names=len(heldout - set(names["cell"])),
                train_n_nuc_min=min(map(len, train_names)), train_n_nuc_max=max(map(len, train_names)),
                name_jaccard_median=np.median([len(n & heldout) / len(n | heldout) for n in train_names]),
                n_train_same_set=sum(n == heldout for n in train_names), reason=reason,
            ))
            edge_rows.extend(edges.assign(**key).to_dict("records"))
        fold_rows.extend(stages)
        combined = pd.DataFrame(stages, columns=SCALES).mean(skipna=False).to_dict()
        fold_rows.append(dict(fold=fold, m_min=m_min, stage="both", **combined))
    return dict(position_frames=pd.DataFrame(frame_rows), position_folds=pd.DataFrame(fold_rows),
                position_edges=pd.DataFrame(edge_rows))


def _frame_stages(rows):
    replay = rows.loc[rows["in_replay"]].assign(stage="replay")
    return pd.concat([rows, replay], ignore_index=True)


def oob_tables(embryos, widths, fold_widths):
    width_rows, frame_rows, nested = [], [], []
    for name, embryo in embryos.items():
        w, fold_w = widths[name], fold_widths[name]
        first4 = next(f for f, info in embryo.frames.items() if len(info.names) == 4)
        init = embryo.init_frame
        width_rows.append(dict(
            embryo=name, w_ap=w[0], w_lr=w[1], w_dv=w[2], fold_w_ap=fold_w[0],
            fold_w_lr=fold_w[1], fold_w_dv=fold_w[2], init_frame=init, first4_frame=first4,
            init_minus_first4=init - first4, init4_centroid_offset_um=np.linalg.norm(embryo.frames[init].points.mean(axis=0)),
        ))
        for f, info in embryo.frames.items():
            keys = dict(embryo=name, frame=f, stage=info.stage, in_replay=embryo.in_replay(f), n_nuc=len(info.names))
            frame_rows.extend([
                dict(**keys, ref="train_ell", **facts.oob_stats(facts.normalized_radius(info.points, fold_w))),
                dict(**keys, ref="own_ell", **facts.oob_stats(envelope_normalized_radius(info.points, embryo.t0))),
            ])

    frame_table = pd.DataFrame(frame_rows)
    stage_means = _frame_stages(frame_table).groupby(["stage", "ref", "embryo"])[list(OOB_MEASURES)].mean()
    means_by_stage = dict(tuple(stage_means.reset_index().groupby(["stage", "ref"])))
    stage_rows = []
    for stage, ref in product((*seg.STAGES, "replay"), ("train_ell", "own_ell")):
        means = means_by_stage.get((stage, ref), stage_means.iloc[:0]).dropna(subset=list(OOB_MEASURES), how="all")
        row = dict(stage=stage, ref=ref, n_embryos=len(means))
        for metric in OOB_MEASURES:
            row[f"{metric}_median"] = means[metric].median()
            row[f"{metric}_max"] = means[metric].max()
            row[f"n_embryos_{metric}_nonzero"] = int(means[metric].gt(0).sum()) if len(means) else np.nan
        stage_rows.append(row)

    nested_cols = ["frac_out", "mean_excess"]
    for fold in embryos:
        frame_avgs = []
        for g, embryo in embryos.items():
            if g == fold:
                continue
            half_widths = facts.median_widths(widths, {fold, g})
            rows = pd.DataFrame([
                dict(stage=info.stage, in_replay=embryo.in_replay(f),
                     **facts.oob_stats(facts.normalized_radius(info.points, half_widths)))
                for f, info in embryo.frames.items()
            ])
            frame_avgs.append(_frame_stages(rows).groupby("stage")[nested_cols].mean().reset_index())
        avgs = pd.concat(frame_avgs, ignore_index=True).dropna(subset=nested_cols)
        for stage in (*seg.STAGES, "replay"):
            group = avgs.loc[avgs["stage"].eq(stage)]
            nested.append(dict(
                fold=fold, stage=stage, n_valid=len(group), n_missing=len(embryos) - 1 - len(group),
                **{f"{stat}_{metric}": getattr(group[metric], stat)()
                   for metric, stat in product(nested_cols, ("max", "median"))},
            ))
    return dict(ellipsoid_widths=pd.DataFrame(width_rows), oob_frames=frame_table,
                oob_by_stage=pd.DataFrame(stage_rows), oob_nested=pd.DataFrame(nested))


def domain_grids(train_widths, own_widths, t0):
    train_grid = facts.body_grid(-train_widths, train_widths, 0.5)
    center = np.asarray(t0["center_body_um"])
    own_grid = facts.body_grid(center - own_widths, center + own_widths, 0.5)
    return {
        "train_ell": (train_grid, facts.normalized_radius(train_grid, train_widths) <= 1,
                      lambda p: facts.normalized_radius(p, train_widths) > 1),
        "box": (train_grid, np.ones(train_grid.shape[:-1], dtype=bool),
                lambda p: (np.abs(p) > train_widths).any(axis=1)),
        "own_ell": (own_grid, envelope_normalized_radius(own_grid, t0) <= 1,
                    lambda p: envelope_normalized_radius(p, t0) > 1),
    }


def voronoi_rows(key, info, coverage, adj, stat_pairs, grids):
    reason = ""
    if len(info.ordered_names) != len(info.names):
        reason = "duplicate_nucleus_names"
    elif not np.isfinite(info.points).all():
        reason = "nonfinite_position"
    elif len(np.unique(info.points, axis=0)) != len(info.points):
        reason = "coincident_sites"
    elif coverage.labels_by_name is None:
        reason = "duplicate_labels"

    common = info.names & coverage.names
    truths = {
        "adj18": {pair for pair in adj if set(pair) <= common},
        "stat_pos": None if stat_pairs is None else {
            pair for pair, value in stat_pairs.items() if facts.positive_stat(value) and set(pair) <= common
        },
    }
    frame_rows, timings = [], []
    for domain, (grid, mask, outside) in grids.items():
        started = perf_counter()
        domain_reason = reason
        n_points = int(mask.sum())
        values = {"n_points": n_points}
        if not reason:
            values["n_sites_outside"] = int(outside(info.points).sum())
            if n_points:
                label_pairs, values["n_empty_sites"] = facts.voronoi_pairs(grid, mask, info.points)
                pairs = {
                    (info.ordered_names[i - 1], info.ordered_names[j - 1]) for i, j in label_pairs
                    if info.ordered_names[i - 1] in common and info.ordered_names[j - 1] in common
                }
            else:
                domain_reason = "empty_domain"
        seconds = perf_counter() - started
        timings.append(dict(embryo=key["embryo"], frame=key["frame"], domain=domain, seconds=seconds))
        for truth in TRUTHS:
            truth_reason = domain_reason or ("no_stat_frame" if truths[truth] is None else "")
            scores = {} if truth_reason else pair_set_scores(truths[truth], pairs)
            frame_rows.append(dict(
                **key, **values, **scores, domain=domain, truth=truth, status="skipped" if truth_reason else "ok",
                reason=truth_reason, seconds=seconds,
            ))
    return frame_rows, timings


def summarize_voronoi(frames, development):
    frame_sets = {"all_pass": "in_all_pass"}
    if not development:
        frame_sets["formal_102"] = "in_formal_102"
    result = []
    for frame_set, col in frame_sets.items():
        stages = seg.STAGES[1:4] if frame_set == "all_pass" else seg.STAGES
        groups = dict(tuple(frames.loc[frames[col].eq(True)].groupby(["stage", "domain", "truth"])))
        for stage, domain, truth in product(stages, DOMAINS, TRUTHS):
            group = groups.get((stage, domain, truth), frames.iloc[:0])
            ok = group["status"].eq("ok")
            scored = group.loc[ok & group["n_true"].gt(0)]
            embryos = scored.groupby("embryo")[list(SCORES)].median()
            values = {
                f"{metric}_{label}": embryos[metric].quantile(q)
                for metric, (label, q) in product(SCORES, (("q25", 0.25), ("median", 0.5), ("q75", 0.75)))
            }
            result.append(dict(
                frame_set=frame_set, stage=stage, domain=domain, truth=truth, n_embryos=len(embryos),
                n_frames=len(scored), n_skipped=int((~ok).sum()),
                n_empty_truth=int((ok & group["n_true"].eq(0)).sum()), **values,
            ))
    return pd.DataFrame(result)


def read_segmentation(embryo, frame, path, info, names, daughters, baseline):
    started = perf_counter()
    labels = read_segcell_labels(path)
    label_counts = np.bincount(labels[labels > 0])
    counts = {int(i): int(label_counts[i]) for i in np.flatnonzero(label_counts)}
    result = seg.coverage(counts, names, info.ordered_names if info else [], daughters)
    checks = {key: result.metrics[key] for key in ("pass_10", "n_common")}
    if frame not in baseline.index:
        raise AuditStop(f"{embryo} 第 {frame} 帧实际分割在 coverage.csv 中缺行")
    expected = baseline.loc[frame, list(checks)].to_dict()
    if checks != expected:
        raise AuditStop(f"{embryo} 第 {frame} 帧覆盖不一致，重算 {checks}，原表 {expected}")
    adj = {
        tuple(sorted((names[i], names[j])))
        for i, j in seg.neighbor_pairs(labels)["adj18"] if i in names and j in names and names[i] != names[j]
    }
    return (result, adj), dict(embryo=embryo, frame=frame, **checks, seconds=perf_counter() - started)


def audit_contacts(cfg, embryos, all_events, baseline, formal_keys, widths, fold_widths, development, paths):
    names_path, = required([cfg.dataset_g_dir / "name_dictionary.csv"])
    paths.append(names_path)
    names = read_name_dictionary(names_path)
    divisions, events, voronois, seg_times, vor_times = [], [], [], [], []
    birth_pass = Counter()
    target = [DEV_ARGS[3]] if development else list(embryos)
    for name in target:
        embryo = embryos[name]
        nuclei = {f: info.names for f, info in embryo.frames.items()}
        embryo_events = all_events.loc[all_events["embryo"].eq(name)]
        formal_frames = {f for e, f in formal_keys if e == name} if not development else set()
        eligible = {f for f, labels in nuclei.items() if len(labels) <= 49}
        if development:
            eligible = {f for f in eligible if f <= 30}
        report_events = embryo_events.loc[embryo_events["birth_frame"].isin(eligible)]
        stop_frame = 33 if development else max(eligible) + 3
        scheduled = set(range(1, stop_frame + 1)) | formal_frames
        files = list_segcell_files(cfg.dataset_g_dir, name)
        baseline_embryo = baseline.loc[name] if name in baseline.index.get_level_values("embryo") else baseline.iloc[:0]
        expected = (set(baseline_embryo.index) & scheduled) | formal_frames
        if missing := sorted(expected - files.keys()):
            raise AuditStop(f"{name} 缺少必需的分割帧 {missing}")
        if missing := sorted(formal_frames - nuclei.keys()):
            raise AuditStop(f"{name} 正式帧缺少核表记录 {missing}")
        frames = {f: files[f] for f in sorted(scheduled & files.keys())}
        stat_path, = required([cfg.dataset_g_dir / name / f"{name}_Stat.csv"])
        paths.extend(required([stat_path, *frames.values()]))
        stat = seg.StatPairs(read_stat_csv(stat_path))
        daughters = {
            r.mother: (r.daughter_1, r.daughter_2) for r in embryo_events.itertuples(index=False)
        }
        cache, stat_cache = {}, {}
        for f, path in frames.items():
            info = embryo.frames.get(f)
            cache[f], timing = read_segmentation(name, f, path, info, names, daughters, baseline_embryo)
            seg_times.append(timing)
            if info is not None and f in stat.frame_ids:
                stat_cache[f] = stat.named_pairs(f, info.names)

        embryo_divisions, embryo_elem = division_rows(
            name, nuclei, report_events, frames.keys(), cache.__getitem__, stat_cache, embryo.init_frame, embryo.end_frame
        )
        divisions.extend(embryo_divisions)
        events.extend(embryo_elem)
        for b in report_events["birth_frame"]:
            if b in cache and cache[b][0].metrics["pass_10"]:
                birth_pass[embryo.frames[b].stage] += 1

        grids = domain_grids(fold_widths[name], widths[name], embryo.t0)
        for f, (coverage, adj) in cache.items():
            info = embryo.frames.get(f)
            in_all = (
                f in eligible and info.stage in seg.STAGES[1:4] and coverage.metrics["pass_10"]
            )
            if in_all or f in formal_frames:
                key = dict(
                    embryo=name, frame=f, stage=info.stage, n_nuc=len(info.names), n_common=coverage.metrics["n_common"],
                    in_all_pass=in_all, in_formal_102=f in formal_frames,
                )
                rows, timing = voronoi_rows(key, info, coverage, adj, stat_cache.get(f), grids)
                voronois.extend(rows)
                vor_times.extend(timing)
        print(f"{name} 分割 {len(frames)} 帧，分裂 {len(report_events)} 次", flush=True)

    tables = event_tables(divisions, events, target, development)
    vf = pd.DataFrame(voronois, columns=SCHEMAS["voronoi_frames"])
    tables.update(voronoi_frames=vf, voronoi_by_stage=summarize_voronoi(vf, development))
    return tables, birth_pass, seg_times, vor_times


def check_formal(divisions, birth_pass):
    expected = {
        "A": ([0, 1, 5, 85], 161, 6),
        "B": ([0, 4, 60, 156], 155, 32),
    }
    for window, (expected_pass, n_replay, replay_pass) in expected.items():
        rows = divisions.loc[divisions["post_window"].eq(window)]
        replay = rows.loc[rows["in_replay"]]
        by_stage = rows.groupby("stage").agg(n=("mother", "size"), passed=("frames_pass10", "sum"))
        by_stage = by_stage.reindex(DIVISION_STAGES, fill_value=0)
        computed = (by_stage["n"].tolist(), by_stage["passed"].tolist(), len(replay), int(replay["frames_pass10"].sum()))
        if computed != ([2, 88, 174, 504], expected_pass, n_replay, replay_pass):
            raise AuditStop(f"正式整帧口径不符，后窗 {window} 得到 {computed}")
    if [birth_pass[stage] for stage in DIVISION_STAGES] != [0, 0, 0, 84]:
        raise AuditStop(f"正式出生帧整帧口径不符 {dict(birth_pass)}")


def write_tables(out, tables):
    counts = {}
    for name, columns in SCHEMAS.items():
        frame = tables.get(name, pd.DataFrame()).reindex(columns=columns)
        frame.to_csv(out / f"{name}.csv", index=False, na_rep="NA")
        counts[f"{name}.csv"] = len(frame)
    return counts


def _md_table(rows):
    def display(value):
        if pd.isna(value):
            return "NA"
        return f"{value:.6g}" if isinstance(value, (float, np.floating)) else str(value)

    columns = rows.columns
    return "\n".join([
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
        *("| " + " | ".join(map(display, row)) + " |" for row in rows.itertuples(index=False, name=None)),
    ])


def summarize_input_nuclei(embryos, events):
    initial = [embryo.init_frame for embryo in embryos.values()]
    ends = [embryo.end_frame for embryo in embryos.values()]
    before_end = Counter(
        r.embryo for r in events.itertuples(index=False) if r.birth_frame <= embryos[r.embryo].end_frame
    )
    return pd.DataFrame([dict(
        n_embryos=len(embryos), n_events=len(events),
        n_birth_after_mother_end_by_one=int(events["birth_frame"].eq(events["mother_end_frame"] + 1).sum()),
        n_embryos_start_frame_1=sum(min(e.frames) == 1 for e in embryos.values()),
        n_embryos_frame_1_two_nuclei=sum(1 in e.frames and len(e.frames[1].names) == 2 for e in embryos.values()),
        n_init_last4=sum(
            e.init_frame == max(f for f, info in e.frames.items() if len(info.names) == 4)
            for e in embryos.values()
        ),
        min_init_frame=min(initial), max_init_frame=max(initial),
        min_end_frame=min(ends), max_end_frame=max(ends),
        n_frames_at_most_49=sum(len(info.names) <= 49 for e in embryos.values() for info in e.frames.values()),
        n_events_born_by_end=sum(before_end.values()),
        n_embryos_20_events=sum(n == 20 for n in before_end.values()),
        n_embryos_22_events=sum(n == 22 for n in before_end.values()),
    )])


def write_summary(out, tables, birth_pass, corpus):
    divisions = tables["divisions"]
    whole = divisions.groupby(["stage", "post_window"]).agg(
        n_divisions=("mother", "size"), n_pass10=("frames_pass10", "sum"),
    ).reindex(pd.MultiIndex.from_product([DIVISION_STAGES, WINDOWS], names=["stage", "post_window"]), fill_value=0)
    whole = whole.reset_index().assign(
        n_birth_pass10=lambda rows: rows["stage"].map(lambda stage: birth_pass[stage])
    )
    replay_counts = divisions.loc[divisions["in_replay"]].groupby("post_window").agg(
        n_replay=("mother", "size"), n_pass10=("frames_pass10", "sum"),
    )
    replay_per_embryo = divisions.loc[divisions["in_replay"]].groupby(["post_window", "embryo"]).size()
    replay_ranges = replay_counts.join(replay_per_embryo.groupby(level=0).agg(["min", "max"])).reset_index()
    es = tables["events_by_stage"]
    by_window = es.loc[es["stage"].eq("replay_all"), [
        "post_window", "range", "scope", "n_divisions", "n_frames_pass10", "n_local_decidable",
        "n_both", "n_changed", "n_j_gain", "n_j_loss",
    ]]
    position = tables["position_folds"]
    both = position.loc[position["stage"].eq("both"), ["m_min", "B_eval_um"]].copy()
    both["0.05_B_eval_um"] = 0.05 * both.pop("B_eval_um")
    magnitude = both.groupby("m_min")["0.05_B_eval_um"].agg(["min", "median", "max", "count"]).reset_index()
    v_summary = tables["voronoi_by_stage"].loc[:, [
        "frame_set", "stage", "domain", "truth", "n_embryos", "n_frames", "n_skipped", "n_empty_truth",
        "f1_q25", "f1_median", "f1_q75",
    ]]
    oob = tables["oob_by_stage"].loc[:, [
        "stage", "ref", "n_embryos", "frac_out_median", "frac_out_max", "n_embryos_frac_out_nonzero",
        "mean_excess_median", "mean_excess_max", "n_embryos_mean_excess_nonzero",
    ]]
    sections = [
        "# CShaper 评判事实表",
        "## 表 1 · 分裂转变",
        COORDINATE_NOTE + " 本表按核名和分割名核对局部可判性，未检查核是否落在自己的分割标号内。"
        "单对单帧的 no 表示两个来源均无接触记录。A、B 代表不同随访时刻。"
        "两窗对比的共同分母见 replay_both 的 all 口径。",
        _md_table(whole), _md_table(replay_ranges), _md_table(by_window), _md_table(corpus),
        "## 表 2 · 位置尺度",
        COORDINATE_NOTE + " B_eval 以留出胚核名在场的保留边取平均，边的尺度来自训练胚。"
        "居中的 Bcell 消去整体平移。下表只给两档合并后 5% 的量级，单位为微米。",
        _md_table(magnitude),
        "## 表 3 · 真核 Voronoi",
        COORDINATE_NOTE + " 这些得分是真核输入的器件参照。模型成绩和数学上限均不由此定义。"
        "正式比较的 nuc_vor 使用当帧真前景，两个量的范围定义不同，不能直接相减。"
        "中位数和四分位以胚内中位数为单位，仅汇总有效且真值非空的帧。",
        _md_table(v_summary),
        "## 表 4 · 椭球越界",
        COORDINATE_NOTE + " 两种参照均量真核。阶段汇总先在胚内对帧取平均。"
        "嵌套结果和 t0 核质心偏移分别见 oob_nested.csv、ellipsoid_widths.csv。",
        _md_table(oob),
    ]
    (out / "summary.md").write_text("\n\n".join(sections) + "\n", encoding="utf-8")


def _run(out, development, argv):
    started = datetime.now(timezone.utc)
    timer = perf_counter()
    cfg = load_config()
    embryos, events, baseline, formal, paths = read_inputs(cfg)
    if len(embryos) != 17 or not {name for name, _ in formal} <= embryos.keys():
        raise AuditStop("配置和输入应使用任务书指定的 17 个 CShaper 胚胎")
    tables = position_tables(embryos)
    widths = {name: facts.axis_half_widths(embryo.t0) for name, embryo in embryos.items()}
    fold_widths = {fold: facts.median_widths(widths, {fold}) for fold in embryos}
    contacts, birth_pass, seg_times, vor_times = audit_contacts(
        cfg, embryos, events, baseline, formal, widths, fold_widths, development, paths
    )
    if not development:
        check_formal(contacts["divisions"], birth_pass)
    tables.update(contacts)
    tables.update(oob_tables(embryos, widths, fold_widths))

    code = required([Path(__file__), Path(facts.__file__), cfg.repo_root / "tests/test_eval_facts.py"])
    code_hashes = hash_paths(code, cfg.repo_root)
    input_hashes = hash_paths(required(paths), cfg.repo_root)
    git_head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=cfg.repo_root, text=True).strip()
    counts = write_tables(out, tables)
    write_summary(out, tables, birth_pass, summarize_input_nuclei(embryos, events))
    manifest = {
        "mode": "development" if development else "formal",
        "code_sha256": code_hashes,
        "input_sha256": input_hashes,
        "git_head": git_head,
        "command_line": [sys.executable, str(Path(__file__)), *argv],
        "started_at_utc": started.isoformat(),
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": perf_counter() - timer,
        "table_rows": counts,
        "segmentation_seconds": sum(row["seconds"] for row in seg_times),
        "voronoi_seconds": sum(row["seconds"] for row in vor_times),
        "segmentation_frames": seg_times,
        "voronoi_domains": vor_times,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{out} 用时 {manifest['elapsed_seconds']:.2f} 秒", flush=True)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    out, development = parse_args(argv)
    try:
        out.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        raise SystemExit(f"输出目录已存在 {out}") from None
    try:
        _run(out, development, argv)
    except (AuditStop, FileNotFoundError) as exc:
        raise SystemExit(str(exc)) from None


if __name__ == "__main__":
    main()
