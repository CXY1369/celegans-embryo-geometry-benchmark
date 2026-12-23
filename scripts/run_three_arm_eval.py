#!/usr/bin/env python3
"""Read-only precheck, execution lock, and one-shot three-arm evaluation."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import sys

if __name__ == "__main__":
    sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
import scipy

from embryo4d.config import ProjectConfig, load_config
from embryo4d.eval.three_arm_driver import EVENT_COLUMNS, ClockMismatch, check_clock
from embryo4d.manifest import get_git_info, sha256_file

BASELINE_COMMIT = "3fb56cd3f608bfd74592320305ec8c7c56ab32e5"
AMENDMENT_SHA256 = "ec51f4e277682847687bcd7ebf215e993119ef610ee8a0bec7e9782296cdb15a"
FROZEN = {
    "registration": "875992216f08b17d7d21688ecd73c48a579cb21216ec44fcd2593f26946ed1ce",
    "design": "aafab913c827833b702d78be2858a5fa47590fb8cfd4f1def21991d0a055e957",
    "frames": "eac37b0da9c8cc868176c425dcec4c5c7b78f26953ecf7cd8390d2a6e8fe501b",
    "edges": "06c9efa488533dc11c3431701fc6523bb409cbca0ec56c5ea26ee8895bbfc3fd",
    "scales": "993590cc6aadc8273c0c6dfa2b1c59e19c80b9f1d4c1496ef0cec910b0f2c221",
    "traj": "dd42390f65351bc6bba96742281c34bc778c5d79a946f6307c0255d249a4d853",
    "events": "18ca336fd3978445caf5c2b6f236d6ce37ef51c872fa24edf9421aa4cc688828",
    "cells": "70435d87b0cf9e72a5bad71c504c4aae5ac322f1a9708d01f5205b0b6f88af71",
    "amendment": AMENDMENT_SHA256,
}
EXEC_FILES = (
    "src/embryo4d/models/three_arm.py", "src/embryo4d/eval/three_arm_driver.py",
    "src/embryo4d/eval/three_arm_score.py", "scripts/run_three_arm_eval.py",
    "tests/test_three_arm_model.py", "tests/test_three_arm_driver.py", "tests/test_three_arm_score.py",
)
TRAJ_META = ("embryo", "frame", "cell", "t_min")
XYZ = ["ap", "lr", "dv"]
L0_COLUMNS = ["t_div_min", "mother", "daughter_1", "daughter_2", "letter_axis"]
LANDMARKS = ("early", "late")
KEY = ["fold", "landmark"]
SCORE_COLUMNS = [
    "arm", *KEY, "complete", "n_edges", "es_um", "b_eval_um", "a", "e",
    "centroid_gap_um", "oob_frac", "oob_mean_excess", "cell_es_norm",
]
STIFFNESS_COLUMNS = [
    "fold", "k_rep_raw", "k_adh_raw", "k_rep", "k_adh", "is_zero_rep", "is_zero_adh",
    "clipped_rep", "clipped_adh", "rank", "cond", "n_steps", "n_rows", "rss_ratio",
]
COMPLETE_COLUMNS = ["arm", "fold", "complete", "traj_id", "frame", "substep", "where", "reason"]
OOB_COLUMNS = ["arm", "fold", "frame", "n_nuc", "frac_out", "mean_excess"]

LIMITS = (
    "区间的限定（写进报告）：折与折训练集重叠，参数不随重抽样重拟合；17 个样本的百分位法在偏态或个别胚影响大时"
    "覆盖率不准（正态情形下略偏窄）。它只描述固定拟合下的内部稳定性，不声称 95% 的总体覆盖。\n\n"
    "**功效事前未知。** 没有配对差的方差。仅作量级参考（方差已知的正态近似）：17 个独立的配对差，"
    "单侧 5%、80% 功效大约需要平均改善达到 0.60 个配对标准差。这不是本规则的实际功效。"
)
L0_NOTE = (
    "对居中拟合的模型返回的坐标原样查 ‖X / w‖，不再减样本质心，不加观测质心；"
    "它只检查这个参照自身输出的数值发散，不解释成绝对的卵壳位置，也不与 N、S、P 的未去质心结果相比"
)


class Refusal(RuntimeError):
    """The one-shot command did not meet its execution prerequisites."""


class ScoreMismatch(ValueError):
    """A prespecified shared scoring verification failed."""


@dataclass(frozen=True)
class Context:
    cfg: ProjectConfig
    expected_hashes: dict[str, str]
    n_edges: int = 3939
    n_keys: int = 34
    n_folds: int = 17
    lock_sha256: str | None = None


@dataclass(frozen=True)
class Checked:
    frozen_hashes: dict[str, str]
    embryos: tuple[str, ...]
    frames: pd.DataFrame
    edges: pd.DataFrame
    scales: pd.DataFrame
    frozen_edges: dict[tuple[str, str], frozenset[tuple[str, str]]]
    t0_by_embryo: dict


def input_paths(cfg):
    docs = cfg.repo_root / "docs/plans"
    facts = cfg.runs_dir / "transition_facts"
    return {
        "registration": docs / "2026-12-14-physics-eval-registration-draft-claude.md",
        "design": docs / "2026-12-14-three-arm-design-claude.md",
        "frames": facts / "position_frames_24_49.csv",
        "edges": facts / "position_edges_24_49.csv",
        "scales": facts / "position_folds_24_49.csv",
        "traj": cfg.derived_dir / "trajectories.csv",
        "events": cfg.derived_dir / "events.csv",
        "cells": cfg.derived_dir / "cells.csv",
        "amendment": docs / "2026-12-14-three-arm-design-amendment1-claude.md",
    }


def embryo_paths(cfg, embryo):
    return (cfg.derived_dir / "transforms" / f"{embryo}.json",
            cfg.derived_dir / "m1/embryo_envelope" / f"{embryo}.json")


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _integer(value, field):
    if not isinstance(value, (int, float, np.integer, np.floating)) or not np.isfinite(value) or int(value) != value:
        raise ValueError(f"{field} 必须是整数")
    return int(value)


def _precheck(ctx, *, emit):
    paths = input_paths(ctx.cfg)

    def status(label, passed):
        if emit:
            print(f"{label} {'通过' if passed else '不通过'}")

    def checked(label, operation):
        try:
            value = operation()
        except (OSError, ValueError, TypeError, KeyError, ClockMismatch) as exc:
            status(label, False)
            raise Refusal(f"{label}不通过：{exc}") from exc
        status(label, True)
        return value

    if set(ctx.expected_hashes) != set(paths):
        raise Refusal("冻结输入期望清单不完整")
    hashes, bad = {}, []
    for key, path in paths.items():
        try:
            hashes[key] = sha256_file(path)
        except OSError:
            hashes[key] = None
        passed = hashes[key] == ctx.expected_hashes[key] and hashes[key] is not None
        status(f"SHA-256 {path.name}", passed)
        if not passed:
            bad.append(path.name)
    if bad:
        raise Refusal("冻结输入缺失或哈希不符：" + "、".join(bad))

    def read_names():
        traj = pd.read_csv(paths["traj"], usecols=list(TRAJ_META))
        events = pd.read_csv(paths["events"], usecols=["embryo", *EVENT_COLUMNS], keep_default_na=False)
        embryos = tuple(sorted(ctx.cfg.embryos))
        if (len(set(embryos)) != ctx.n_folds or len(embryos) != ctx.n_folds
                or set(traj.embryo) != set(embryos) or set(events.embryo) != set(embryos)):
            raise ValueError("胚名清单与配置或表不符")
        if (not pd.api.types.is_integer_dtype(traj.frame)
                or not pd.api.types.is_integer_dtype(events.mother_end_frame)
                or not pd.api.types.is_integer_dtype(events.birth_frame)):
            raise ValueError("轨迹与事件表帧号必须是整数")
        return traj, events, embryos

    traj, events, embryos = checked("轨迹与事件白名单列及胚名", read_names)
    keys = {(e, t) for e in embryos for t in LANDMARKS}
    names = {embryo: group.groupby("frame", sort=True).cell.agg(list).to_dict()
             for embryo, group in traj.groupby("embryo", sort=True)}
    t_by_frame = traj.groupby(["embryo", "frame"], sort=True).t_min.agg(["min", "max", "count", "size"])

    def read_envelopes():
        frame_t0, t0 = {}, {}
        for embryo in embryos:
            transform, envelope = embryo_paths(ctx.cfg, embryo)
            frame_t0[embryo] = _integer(_read_json(transform)["frame_t0"], "frame_t0")
            t0[embryo] = _read_json(envelope)["t0"]
            # Same formula as eval_facts.axis_half_widths. Importing eval_facts
            # would initialize Matplotlib and can write a cache during precheck.
            t0_info = t0[embryo]
            widths = np.linalg.norm(np.asarray(t0_info["axes_body"]) * t0_info["semi_axes_um"], axis=1)
            if widths.shape != (3,) or not np.isfinite(widths).all() or np.any(widths <= 0):
                raise ValueError(f"{embryo} 的半宽必须有限且为正")
        return frame_t0, t0

    frame_t0, t0 = checked("变换、包络 JSON 与半宽", read_envelopes)

    def check_frames():
        frames = pd.read_csv(paths["frames"], usecols=[
            "embryo", "init_frame", "f24", "f50", "landmark", "frame", "n_nuc", "t_min",
        ]).rename(columns={"embryo": "fold"})
        if len(frames) != ctx.n_keys or set(frames[KEY].itertuples(index=False, name=None)) != keys:
            raise ValueError("冻结帧表的折和时点不齐全或重复")
        for col in ("init_frame", "f24", "f50", "frame", "n_nuc"):
            if not pd.api.types.is_integer_dtype(frames[col]):
                raise ValueError(f"帧表 {col} 必须是整数")
        for row in frames.itertuples(index=False):
            by_frame = names[row.fold]
            first_50 = next((fr for fr, cells in by_frame.items() if len(cells) >= 50), None)
            t_init = t_by_frame.loc[(row.fold, row.init_frame)]
            time = t_by_frame.loc[(row.fold, row.frame)]
            if (row.init_frame != frame_t0[row.fold] or t_init["min"] != 0. or t_init["max"] != 0.
                    or t_init["count"] != t_init["size"] or row.f50 != first_50
                    or not row.init_frame <= row.f24 <= row.frame < row.f50 or row.n_nuc != len(by_frame[row.frame])
                    or time["count"] != time["size"] or time["min"] != time["max"]
                    or not np.isclose(time["min"], row.t_min, rtol=1e-12, atol=0.)):
                raise ValueError(f"{row.fold} {row.landmark} 的帧号、时间或核数不符")
        for _, pair in frames.groupby("fold"):
            if pair.frame.nunique() != 2 or pair.f24.nunique() != 1:
                raise ValueError("同折的冻结时点重复或 f24 不一致")
        return frames.set_index(KEY).sort_index()

    frames = checked("冻结帧键、起始帧、f50 与核数", check_frames)

    def check_clocks():
        for embryo in embryos:
            f50 = int(frames.loc[(embryo, "early"), "f50"])
            events6 = events.loc[events.embryo.eq(embryo), list(EVENT_COLUMNS)]
            try:
                check_clock(names[embryo], events6, frame_t0[embryo], f50)
            except ClockMismatch as exc:
                raise ClockMismatch(f"{embryo}: {exc}") from exc

    checked("全部胚的逐帧分裂时钟", check_clocks)

    def check_scales_and_edges():
        edges = pd.read_csv(paths["edges"], usecols=[*KEY, "m_min", "u", "v", "kept", "in_heldout"])
        scales = pd.read_csv(paths["scales"], usecols=[*KEY, "m_min", "B_eval_um", "Bcell_eval_um", "n_edges_eval"])
        if any(not pd.api.types.is_bool_dtype(edges[col]) for col in ("kept", "in_heldout")):
            raise ValueError("边表的 kept 与 in_heldout 必须是布尔值")
        edges = edges.loc[edges.m_min.eq(5) & edges.kept & edges.in_heldout].copy()
        scales = scales.loc[scales.m_min.eq(5)].set_index(KEY).sort_index()
        if len(edges) != ctx.n_edges or edges.duplicated([*KEY, "u", "v"]).any():
            raise ValueError("评分边数不符或有重复")
        if len(scales) != ctx.n_keys or set(scales.index) != keys or not scales.index.is_unique:
            raise ValueError("尺度表的折和时点不齐全或重复")
        values = scales[["B_eval_um", "Bcell_eval_um"]].to_numpy(dtype=float)
        if not np.isfinite(values).all() or np.any(values <= 0.):
            raise ValueError("冻结尺度必须有限且为正")
        frozen_edges = {}
        for key, group in edges.groupby(KEY, sort=True):
            pairs = frozenset(group[["u", "v"]].itertuples(index=False, name=None))
            observed = set(names[key[0]][int(frames.loc[key, "frame"])])
            if any(u not in observed or v not in observed for u, v in pairs):
                raise ValueError(f"{key} 的评分边端点缺失")
            if scales.loc[key, "n_edges_eval"] != len(pairs):
                raise ValueError(f"{key} 的 n_edges_eval 与边数不符")
            frozen_edges[key] = pairs
        if set(frozen_edges) != keys:
            raise ValueError("评分边的折和时点不齐全")
        return edges, scales, frozen_edges

    edges, scales, frozen_edges = checked("冻结评分边、端点、尺度与边数", check_scales_and_edges)
    return Checked(hashes, embryos, frames, edges, scales, frozen_edges, t0)


def precheck(ctx):
    return _precheck(ctx, emit=True)


def _execution_paths(ctx):
    root = ctx.cfg.runs_dir
    return (root / "three_arm_eval_lock.json", root / "three_arm_eval_started.json",
            root / "three_arm_eval.tmp", root / "three_arm_eval")


def _require_absent(*paths):
    for path in paths:
        if os.path.lexists(path):
            raise Refusal(f"执行路径已存在：{path}")


def _now():
    return datetime.now(timezone.utc).isoformat()


def _snapshot(ctx, data):
    from embryo4d.audit.dispersion_ref import THRESHOLD
    from embryo4d.models import three_arm as model

    cfg = ctx.cfg
    git = get_git_info(cfg.repo_root)
    if not git or any(git.get(field) is None for field in ("commit", "branch", "dirty")) or git["dirty"] is not False:
        raise Refusal("执行提交与分支必须可核验，工作区必须干净")
    constants = {name: getattr(model, name) for name in (
        "N_SUB", "CUT", "CAP_FRAC", "K_MAX", "SHELL_MAX", "MASTER_SEED", "M_TRAJ", "DT_MIN",
    )}
    constants.update(ARMS=list(model.ARMS), THRESHOLD=THRESHOLD, n_keys=ctx.n_keys,
                     n_edges=ctx.n_edges, n_folds=ctx.n_folds)
    return {
        "implementation_git": {field: git[field] for field in ("commit", "branch", "dirty")},
        "frozen_baseline_commit": BASELINE_COMMIT,
        "frozen_inputs": data.frozen_hashes,
        "config": {"sha256": sha256_file(cfg.config_path), "derived_dir": str(cfg.derived_dir.resolve()),
                   "runs_dir": str(cfg.runs_dir.resolve())},
        "embryos": list(data.embryos),
        "train_by_fold": {f: [e for e in data.embryos if e != f] for f in data.embryos},
        "embryo_json": {e: {"transform": sha256_file(transform), "t0_envelope": sha256_file(envelope)}
                        for e in data.embryos for transform, envelope in [embryo_paths(cfg, e)]},
        "execution_files": {name: sha256_file(cfg.repo_root / name) for name in EXEC_FILES},
        "versions": dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                         pandas=pd.__version__),
        "constants": constants,
        "seed_rules": {
            "H": 'int.from_bytes(hashlib.sha256(s.encode("utf-8")).digest()[:8], "big")',
            "event": 'Generator(PCG64(SeedSequence([20261214, traj_id, H(embryo), int(mother_end_frame), '
                     'H(mother), H(purpose)]))) with purpose in {"axis", "dist"}, traj_id in 0..31',
            "L0_causal": 'SeedSequence([20261214, H("L0_causal"), H(embryo)]).generate_state(32, dtype=np.uint32)',
            "bootstrap": "Generator(PCG64(20261214)).integers(0, 17, size=(10000, 17))",
        },
    }


def _create_json(path, payload):
    try:
        with path.open("x", encoding="utf-8") as stream:
            json.dump(payload, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
    except FileExistsError as exc:
        raise Refusal(f"排他创建时发现路径已存在：{path}") from exc


def lock(ctx):
    data = precheck(ctx)
    lock_path, started, temporary, output = _execution_paths(ctx)
    _require_absent(lock_path, started, temporary, output)
    snapshot = _snapshot(ctx, data)
    _create_json(lock_path, {**snapshot, "created_utc": _now()})
    digest = sha256_file(lock_path)
    print(digest)
    return digest


def _check_release(ctx, lock_path, confirm):
    if not confirm:
        raise Refusal("缺少 --confirm-one-shot")
    if not ctx.lock_sha256:
        raise Refusal("缺少 --lock-sha256")
    try:
        raw = lock_path.read_bytes()
    except OSError as exc:
        raise Refusal("执行锁不可读") from exc
    # Validate the exact bytes we parse against the separately retained release digest.
    if hashlib.sha256(raw).hexdigest() != ctx.lock_sha256:
        raise Refusal("执行锁 SHA-256 与放行记录不符")
    try:
        locked = json.loads(raw)
        created = datetime.fromisoformat(locked.pop("created_utc"))
        if created.utcoffset() != timedelta(0):
            raise ValueError("timestamp must be UTC")
    except (ValueError, TypeError, KeyError, AttributeError) as exc:
        raise Refusal("执行锁内容或 UTC 时间格式无效") from exc

    data = _precheck(ctx, emit=False)
    try:
        expected = _snapshot(ctx, data)
    except OSError as exc:
        raise Refusal("锁定文件不可读") from exc
    for field in sorted(set(locked) | set(expected)):
        if json.dumps(locked.get(field), sort_keys=True) != json.dumps(expected.get(field), sort_keys=True):
            raise Refusal(f"执行锁字段不符：{field}")
    if set(locked) != set(expected):
        raise Refusal("执行锁字段集合不符")
    return data


def _start(started, temporary, output, digest):
    _require_absent(started, temporary, output)
    stamp = _now()
    _create_json(started, dict(started_utc=stamp, lock_sha256=digest, pid=os.getpid()))
    os.mkdir(temporary)
    return stamp


def _scoring_edges(edges, key):
    key_rows = edges.loc[edges.fold.eq(key[0]) & edges.landmark.eq(key[1]), ["u", "v"]]
    return tuple(key_rows.itertuples(index=False, name=None))


def _checked_terms(score, pred, names, obs, edges, b_eval, key):
    try:
        return score.fold_time_terms(pred, names, obs, edges, b_eval)
    except (KeyError, ValueError) as exc:
        raise ScoreMismatch(f"{key} 评分输入核验失败：{exc}") from exc


def _positions(table, embryo_mask, fr):
    points = table.loc[embryo_mask & table.frame.eq(fr), ["cell", *XYZ]]
    return dict(zip(points.cell, points[XYZ].to_numpy(dtype=np.float64), strict=True))


def _l0_prediction(gen, inputs, sched, frame_rows, fit, model, driver):
    def incomplete(fr, traj_id, reason):
        return driver.ReplayDivergence("L0_causal", sched.embryo, traj_id, fr, 0, "l0_causal", reason)

    try:
        samples = gen.sample(inputs, model.M_TRAJ, model.l0_causal_seeds(sched.embryo))
    except model.Divergence as exc:
        raise incomplete(None, None, exc.reason) from exc
    covered = np.zeros(len(samples), dtype=bool)
    out = {}
    for row in frame_rows.itertuples():
        fr = int(row.frame)
        mask = np.isclose(samples.t_min.to_numpy(), row.t_min)
        names = sched.names_by_frame[fr]
        part = samples.loc[mask]
        index = pd.MultiIndex.from_frame(part[["sample_id", "cell_key"]])
        expected = pd.MultiIndex.from_product([range(model.M_TRAJ), names], names=["sample_id", "cell_key"])
        if (covered & mask).any():
            raise incomplete(fr, part.sample_id.iloc[0], "overlapping_output_times")
        if index.has_duplicates:
            raise incomplete(fr, index[index.duplicated()][0][0], "duplicate_output_key")
        missing, extra = expected.difference(index), index.difference(expected)
        if len(missing) or len(extra):
            reason, traj_id = ("missing_output_key", missing[0][0]) if len(missing) else ("extra_output_key", extra[0][0])
            raise incomplete(fr, traj_id, reason)
        pred = (part.set_index(["sample_id", "cell_key"]).reindex(expected)[XYZ]
                .to_numpy(dtype=np.float64).reshape(model.M_TRAJ, len(names), 3))
        for i, pos in enumerate(pred):
            try:
                model.check_state(pos, fit.half_widths, "l0_causal")
            except model.Divergence as exc:
                raise incomplete(fr, i, exc.reason) from exc
        covered |= mask
        out[fr] = pred
    if not covered.all():
        extra = samples.loc[~covered].iloc[0]
        raise incomplete(None, extra.sample_id, f"unexpected_output_time: t_min={extra.t_min}")
    return out


def _save_trajectories(directory, fold, arm, pred, sched, m):
    data = {"frames": np.array(sorted(pred), dtype=np.int64), "traj_ids": np.arange(m)}
    for fr, pos in pred.items():
        data[f"names_{fr}"] = np.asarray(sched.names_by_frame[fr], dtype=str)
        data[f"pos_{fr}"] = np.asarray(pos, dtype=np.float64)
    np.savez_compressed(directory / f"{fold}_{arm}.npz", **data)


def _stiffness_row(fold, values):
    row = {"fold": fold, **{k: values[k] for k in ("rank", "cond", "n_steps", "n_rows", "rss_ratio")}}
    for i, name in enumerate(("rep", "adh")):
        row.update({f"k_{name}_raw": values["raw"][i], f"k_{name}": values["used"][i],
                    f"is_zero_{name}": values["is_zero"][i], f"clipped_{name}": values["clipped"][i]})
    return row


def _evaluate(ctx, data, directory):
    from embryo4d.baselines.base import build_b2_test_inputs, prepare_train_tables
    from embryo4d.baselines.l0_causal import L0CausalGenerator
    from embryo4d.eval import three_arm_driver as driver, three_arm_score as score
    from embryo4d.models import three_arm as model

    paths = input_paths(ctx.cfg)
    traj = pd.read_csv(paths["traj"], usecols=[*TRAJ_META, *XYZ])
    cells = pd.read_csv(paths["cells"])
    events = pd.read_csv(paths["events"])
    arms = (*model.ARMS, "L0_causal")
    scores = {(arm, fold, t): dict(arm=arm, fold=fold, landmark=t)
              for arm in arms for fold in data.embryos for t in LANDMARKS}
    completeness = {(arm, fold): dict(arm=arm, fold=fold, reason="未运行")
                    for arm in arms for fold in data.embryos}
    stiffness = {fold: dict(fold=fold) for fold in data.embryos}
    oob = {(arm, fold, fr): dict(arm=arm, fold=fold, frame=fr)
           for arm in model.ARMS for fold in data.embryos
           for start, end in [data.frames.loc[(fold, "early"), ["f24", "f50"]]]
           for fr in range(int(start), int(end))}
    fallbacks, half_inputs = [], {}
    common_error = None
    trajectory_dir = directory / "trajectories"
    trajectory_dir.mkdir()

    for fold in data.embryos:
        active_arm = None
        try:
            rows = data.frames.loc[fold]
            frame_t0, f50 = (int(rows.loc["early", key]) for key in ("init_frame", "f50"))
            train = [e for e in data.embryos if e != fold]
            tr, ce, ev = tuple(tab.loc[tab.embryo.isin(train)].copy() for tab in (traj, cells, events))
            heldout = traj.embryo.eq(fold)
            held_traj = traj.loc[heldout, list(TRAJ_META)].copy()
            t0_mask = heldout & traj.frame.eq(frame_t0)
            held_traj[XYZ] = traj.loc[t0_mask, XYZ]
            held_events = events.loc[events.embryo.eq(fold), list(dict.fromkeys([*EVENT_COLUMNS, *L0_COLUMNS]))]
            sched = driver.build_schedule(fold, held_traj, held_events, frame_t0, f50)
            fit = model.fit_shared(tr, ce, ev, train, {e: data.t0_by_embryo[e] for e in train})
            stiffness[fold] = _stiffness_row(fold, fit.stiffness)
            for name in sorted({name for names in sched.names_by_frame.values() for name in names}):
                fallbacks.append(dict(fold=fold, kind="vel", name=name, level=model.velocity_level(fit, name)))
            for batch in sched.batches.values():
                for mother, _, _, axis in batch:
                    fallbacks.append(dict(fold=fold, kind="div", name=mother, level=model.division_level(fit, mother, axis)))

            predictions = {}
            for active_arm in arms:
                try:
                    if active_arm == "L0_causal":
                        tables = prepare_train_tables(tr, ce, ev, train, frame="centered", mode="B2")
                        gen0 = L0CausalGenerator(deterministic_mean=False)
                        gen0.fit(tables, {}, "B2", "centered")
                        l0_traj = held_traj.copy()
                        l0_traj.loc[l0_traj.frame.ne(frame_t0), XYZ] = np.nan
                        inputs = build_b2_test_inputs(
                            fold, l0_traj, cells.loc[cells.embryo.eq(fold)], held_events[L0_COLUMNS],
                            [(None, int(row.frame), float(row.t_min)) for row in rows.itertuples()], frame="centered",
                        )
                        pred = _l0_prediction(gen0, inputs, sched, rows, fit, model, driver)
                    else:
                        trajectories = [driver.replay(model.Propagator(fit, active_arm), sched, traj_id)
                                        for traj_id in range(model.M_TRAJ)]
                        pred = {fr: np.stack([path[fr] for path in trajectories]) for fr in sched.names_by_frame}
                    predictions[active_arm] = pred
                except driver.ReplayDivergence as exc:
                    completeness[active_arm, fold].update(complete=False, traj_id=exc.traj_id, frame=exc.frame,
                                                          substep=exc.substep, where=exc.where, reason=exc.reason)
                    for t in LANDMARKS:
                        scores[active_arm, fold, t]["complete"] = False

            active_arm = None
            scoring_inputs = {}
            for t in LANDMARKS:
                key = (fold, t)
                fr = int(rows.loc[t, "frame"])
                names = sched.names_by_frame[fr]
                edge_list = _scoring_edges(data.edges, key)
                if len(edge_list) != len(data.frozen_edges[key]) or set(edge_list) != data.frozen_edges[key]:
                    raise ScoreMismatch(f"{key} 的评分边集合与冻结清单不符")
                obs = _positions(traj, heldout, fr)
                if set(obs) != set(names):
                    raise ScoreMismatch(f"{key} 的观测核名与日程不符")
                scales = data.scales.loc[key]
                b_eval, bcell = float(scales.B_eval_um), float(scales.Bcell_eval_um)
                if not np.isfinite([b_eval, bcell]).all() or min(b_eval, bcell) <= 0.:
                    raise ScoreMismatch(f"{key} 的评分尺度无效")
                train_pos = {e: _positions(tr, tr.embryo.eq(e), int(data.frames.loc[(e, t), "frame"])) for e in train}
                scoring_inputs[t] = (fr, names, obs, edge_list, b_eval, bcell, train_pos)

            for active_arm, pred in predictions.items():
                fold_scores = {}
                for t, (fr, names, obs, edges, b_eval, bcell, train_pos) in scoring_inputs.items():
                    if pred[fr].shape != (model.M_TRAJ, len(names), 3):
                        raise ScoreMismatch(f"{fold} {t} 的评分样本数或核数不符")
                    terms = _checked_terms(score, pred[fr], names, obs, edges, b_eval, (fold, t))
                    fold_scores[t] = dict(complete=True, b_eval_um=b_eval, **terms)
                    if active_arm in model.ARMS:
                        try:
                            cell_es = score.centered_cell_score(pred[fr], names, obs, train_pos, set(names), bcell)
                        except (KeyError, ValueError) as exc:
                            raise ScoreMismatch(f"{fold} {t} 的逐核评分核验失败：{exc}") from exc
                        frame_oob = score.oob_frame(pred[fr], fit.half_widths)
                        fold_scores[t].update(cell_es_norm=cell_es,
                                              centroid_gap_um=score.centroid_gap(pred[fr], list(obs.values())),
                                              oob_frac=frame_oob["frac_out"], oob_mean_excess=frame_oob["mean_excess"])

                _save_trajectories(trajectory_dir, fold, active_arm, pred, sched, model.M_TRAJ)
                if active_arm in model.ARMS:
                    for fr, array in pred.items():
                        if (active_arm, fold, fr) in oob:
                            oob[active_arm, fold, fr].update(n_nuc=array.shape[1],
                                                            **score.oob_frame(array, fit.half_widths))
                for t, terms in fold_scores.items():
                    scores[active_arm, fold, t].update(terms)
                    if active_arm in {"P", "S"}:
                        fr, names, obs, edges, b_eval, _, _ = scoring_inputs[t]
                        half_inputs[fold, t, active_arm] = (pred[fr], names, obs, edges, b_eval)
                completeness[active_arm, fold].update(complete=True, reason=None)

        except (ClockMismatch, model.FitStop, ScoreMismatch) as exc:
            common_error = f"{fold}：{exc}"
            if active_arm is not None:
                completeness[active_arm, fold].update(complete=False, where=type(exc).__name__, reason=str(exc))
                for t in LANDMARKS:
                    scores[active_arm, fold, t]["complete"] = False
            break

    by_fold = pd.DataFrame(scores.values(), columns=SCORE_COLUMNS)
    decision, main, r_embryo, summary, summary_md = _summarize(
        score, arms, data.embryos, by_fold, half_inputs, common_error,
    )
    tables = {
        "by_fold": by_fold,
        "main": main,
        "summary": summary,
        "r_by_embryo": r_embryo,
        "oob_by_frame": pd.DataFrame(oob.values(), columns=OOB_COLUMNS),
        "stiffness": pd.DataFrame(stiffness.values(), columns=STIFFNESS_COLUMNS),
        "fallbacks": pd.DataFrame(fallbacks, columns=["fold", "kind", "name", "level"]),
        "completeness": pd.DataFrame(completeness.values(), columns=COMPLETE_COLUMNS),
    }
    for filename, table in tables.items():
        table.to_csv(directory / f"{filename}.csv", index=False, na_rep="NA")
    (directory / "summary.md").write_text(summary_md, encoding="utf-8")
    return decision


def _summarize(score, arms, embryos, by_fold, half_inputs, common_error):
    comparisons = {arm: None for arm in ("N", "L0_causal")}
    complete = {arm: bool(by_fold.loc[by_fold.arm.eq(arm), "complete"].eq(True).all()) for arm in arms}
    ratios = {arm: score.ratio_table(by_fold, arm) for arm in arms if arm != "L0_causal"}
    r_s, r_p = ratios["S"]["total"], ratios["P"]["total"]
    inputs_ok = common_error is None and complete["P"] and complete["S"]
    d, points, D, U = None, None, None, None
    half = {"0–15": None, "16–31": None}
    if inputs_ok and np.isfinite([r_s, r_p]).all() and r_s >= score.THRESHOLD:
        try:
            try:
                candidate, by_time, estimate = score.main_quantity(by_fold)
                bound = score.upper_bound(candidate.to_numpy())
                if not np.isfinite([estimate, bound]).all():
                    raise ValueError("主量或区间的结果非有限")
                for arm in comparisons:
                    if complete[arm]:
                        comparisons[arm] = score.main_quantity(by_fold, arm, "S")[2]
            except (KeyError, ValueError) as exc:
                raise ScoreMismatch(f"主量或上界核验失败：{exc}") from exc

            half_rows = {label: [] for label in half}
            for fold in embryos:
                for landmark in LANDMARKS:
                    for label, sl in (("0–15", slice(0, 16)), ("16–31", slice(16, 32))):
                        for arm in ("P", "S"):
                            pred, names, obs, edges, b_eval = half_inputs[fold, landmark, arm]
                            terms = _checked_terms(score, pred[sl], names, obs, edges, b_eval, (fold, landmark))
                            half_rows[label].append(dict(arm=arm, fold=fold, landmark=landmark, b_eval_um=b_eval,
                                                         es_um=terms["es_um"]))
            try:
                half = {label: score.main_quantity(pd.DataFrame(rows))[2] for label, rows in half_rows.items()}
                if not np.isfinite([*half.values(), *(x for x in comparisons.values() if x is not None)]).all():
                    raise ValueError("并列主量的结果非有限")
            except (KeyError, ValueError) as exc:
                raise ScoreMismatch(f"并列主量核验失败：{exc}") from exc
            d, points, D, U = candidate, by_time, estimate, bound
        except ScoreMismatch as exc:
            inputs_ok, common_error = False, str(exc)
            comparisons = dict.fromkeys(comparisons)
            half = dict.fromkeys(half)

    decision, reason = score.decide(inputs_ok, r_s, r_p, U)
    if common_error is not None:
        reason = common_error
    elif not inputs_ok:
        reason = "主比较臂不完整：" + "、".join(arm for arm in ("P", "S") if not complete[arm])

    main = pd.DataFrame(index=pd.Index(embryos, name="fold"), columns=["d_early", "d_late", "d"], dtype=float)
    if d is not None:
        by_time = points.pivot(index="fold", columns="landmark", values="d")
        main = by_time.rename(columns=lambda t: f"d_{t}").assign(d=d)[["d_early", "d_late", "d"]]

    summary_rows = []
    no_main = reason if d is None else None

    def add(metric, arm, scope, key, value, note=None):
        summary_rows.append(dict(metric=metric, arm=arm, scope=scope, key=key, value=value, note=note))

    direction = "方向偏向 S" if decision == "no_gain" and D is not None and D > 0 else None
    add("D", "P-S", "total", None, D, no_main or direction)
    add("U", "P-S", "total", None, U, no_main)
    r_rows = []
    ran_keys = set(by_fold.loc[by_fold.complete.notna(), ["arm", "fold"]].itertuples(index=False, name=None))
    for arm, terms in ratios.items():
        add("R", arm, "total", None, terms["total"])
        for t in LANDMARKS:
            add("R", arm, t, None, terms["by_landmark"].get(t))
        ties = "、".join(terms["min_embryos"]) or None
        add("R_embryo_min", arm, "embryo", ties, terms["min_embryo_R"], f"有效胚数 {terms['n_valid_embryos']}")
        add("b_metric", arm, "total", None, terms["b_metric"])
        for fold in embryos:
            r_rows.append(dict(arm=arm, fold=fold, R=terms["by_embryo"].get(fold),
                               n_valid=terms["n_valid"].get(fold) if (arm, fold) in ran_keys else None))
    for arm in arms:
        rows = by_fold.loc[by_fold.arm.eq(arm)]
        add("es_norm", arm, "total", None, (rows.es_um / rows.b_eval_um).mean(skipna=False))
    for label in LANDMARKS:
        add(f"d_{label}", "P-S", "landmark", label, main[f"d_{label}"].mean(skipna=False), no_main)
    raw_difference = (points.pivot(index="fold", columns="landmark", values="d_um")
                      [list(LANDMARKS)].mean(axis=1).mean()) if points is not None else None
    add("d_um", "P-S", "total", None, raw_difference, no_main)
    for arm, value in comparisons.items():
        add("D_comparison", f"{arm}-S", "total", None, value, no_main or (None if complete[arm] else "臂不完整"))
    signs = (None, None, None) if d is None else score.sign_counts(d)
    for key, value in zip(("negative", "positive", "zero"), signs, strict=True):
        add("sign_counts", "P-S", "total", key, value, no_main)
    loo = (None, None) if d is None else score.leave_one_out(d)
    for key, value in zip(("min", "max"), loo, strict=True):
        add("leave_one_out", "P-S", "total", key, value, no_main)
    for key, value in half.items():
        add("D_half", "P-S", "trajectories", key, value, no_main)

    summary = pd.DataFrame(summary_rows)
    labels = {"undecidable": "不可判", "rejected": "被否决", "supported": "支持", "no_gain": "未显示增益"}
    summary_md = [f"# 三臂评估 · {labels[decision]}", "", reason, ""]
    if direction:
        summary_md.extend([direction, ""])
    for metric, value in [("D", D), ("U", U), ("R_N", ratios["N"]["total"]), ("R_S", r_s), ("R_P", r_p)]:
        summary_md.append(f"- `{metric}` = " + ("NA" if value is None or not np.isfinite(value) else repr(value)))
    summary_md.extend(["", LIMITS, "", "本轮不涉及接触；这些轨迹不得再用来算接触或本方案以外的分数。",
                       "", f"`L0_causal` 的发散检查。{L0_NOTE}。", ""])
    return decision, main.reset_index(), pd.DataFrame(r_rows), summary, "\n".join(summary_md)


def _write_manifest(directory, digest, started, decision):
    files = {p.relative_to(directory).as_posix(): sha256_file(p)
             for p in sorted(directory.rglob("*")) if p.is_file()}
    _create_json(directory / "manifest.json", dict(files=files, lock_sha256=digest,
                                                   started_utc=started, finished_utc=_now(), decision=decision))


def run(ctx, confirm):
    lock_path, started, temporary, output = _execution_paths(ctx)
    _require_absent(started, temporary, output)
    data = _check_release(ctx, lock_path, confirm)
    stamp = _start(started, temporary, output, ctx.lock_sha256)
    decision = _evaluate(ctx, data, temporary)
    _write_manifest(temporary, ctx.lock_sha256, stamp, decision)
    _require_absent(output)
    os.rename(temporary, output)
    print(decision)
    print(output / "summary.md")
    return decision


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("precheck")
    commands.add_parser("lock")
    formal = commands.add_parser("run")
    formal.add_argument("--confirm-one-shot", action="store_true")
    formal.add_argument("--lock-sha256", required=True)
    args = parser.parse_args()
    try:
        cfg = load_config()
        if (cfg.repo_root.resolve() != Path(__file__).resolve().parents[1]
                or cfg.runs_dir.resolve() != (cfg.repo_root / "runs").resolve()
                or cfg.derived_dir.resolve() != (cfg.repo_root / "data/derived").resolve()):
            raise Refusal("配置没有指向脚本所在仓库的固定 runs 和 data/derived 路径")
        ctx = Context(cfg, FROZEN, lock_sha256=getattr(args, "lock_sha256", None))
        if args.command == "precheck":
            precheck(ctx)
        elif args.command == "lock":
            lock(ctx)
        else:
            run(ctx, args.confirm_one_shot)
    except Refusal as exc:
        print(f"拒绝：{exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"技术中断（{type(exc).__name__}）", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
