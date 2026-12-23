#!/usr/bin/env python3
"""Two-arm shape-feedback experiment with a gated one-shot runner."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
import json
import os
from pathlib import Path
import platform
import sys
from time import perf_counter

THREAD_ENV = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
if __name__ == "__main__":
    sys.dont_write_bytecode = True
    for variable in THREAD_ENV:
        os.environ.setdefault(variable, "1")

import numpy as np
import pandas as pd
import scipy

if __package__:
    from . import run_three_arm_eval as frozen
else:
    import run_three_arm_eval as frozen

from embryo4d.eval import shape_feedback_score as score
from embryo4d.eval import three_arm_driver as driver
from embryo4d.geometry import shape_feedback_geom as geom
from embryo4d.geometry.free_power import POINT_VOLUME, SPACING
from embryo4d.io.read_gate import ADVANCE_FILES, EXEC_FILES, ReadGate
from embryo4d.manifest import get_git_info
from embryo4d.models import shape_feedback as model
from embryo4d.models import three_arm

FROZEN = {
    "design": "90abe3745a5878792c51eaf7d61bf3ecafc1158a14a108ee93e9d87d584b85e4",
    "amendment1": "d96a4c5efc17fa01229e27e30a216214c2ea9bb0b48e31928a5624f5f4b3a1c7",
    "amendment2": "56ff247b3011ee400a266f7821420492e07ad3b82d3e7cf38e4973fdc8e0ffb8",
    "task": "2c967aaf356b514441a1be70d202f26dbfe04ecfa85fe429304e739d74ffddf8",
    "task_correction1": "c9aca1b98ad007447c81bbe5fb01d3c69e217a4e48b37c24ffb4b1eb88779299",
    **{k: frozen.FROZEN[k] for k in ("frames", "edges", "scales", "traj", "events", "cells")},
    "seg_centroids": "78c4cde0c42e550908e7f16dd965ceb57870c81666248b793cb305517132791a",
    "names": "23fc58d11dbc3cf7f2a81bc155a969d292757c1e8cc3a5bbf59f62496f121931",
    "shells": "34131380d8da18b741007730462757dc880ad3bc8342048f6de8a7e57afe9e8d",
    "old_by_fold": "29b37fd08aba0bc9d2db8ae2bbf7a172b8af9840ac387e200a71ea23953eb6ec",
}
THREE_ARM_DIGESTS = (
    "545ec2fef23eb37f058e3fd20fd0bcac5956fec093496e5c5d88915d20ba6220",
    "be06b19a14052161b2210c9b959435df6045be3536383e157cd9d08b51391dce",
    "b667428c74605471497bc87da26703893f1d8bf8f508e56ac0616a3c7256cf20",
    "e972a1a570493b7521e74af58b891aa96e4d2678471d4d86af514c71389b0c42",
    "fe8f62142801b58be6c8755b44bd7d067d3f5b7bef62a97d58158cb5624a006f",
    "f217278490e98ccbd40b825abec0247a0139e2b47d9d7b567ed420f327fb1042",
    "68ee67df52f0983315fcadd620f14930f30742114b016ce62d0c879c86d077e5",
)
WORKERS = 6
N_CANDIDATES = 515
ARMS = ("F", "N")
XYZ = ["ap", "lr", "dv"]
CACHE_SITE_COLUMNS = ["embryo", "frame", "cell", "c_ap", "c_lr", "c_dv", "n_points", "adj_bg"]
CACHE_STEP_COLUMNS = ["embryo", "frame", "status", "iterations", "err_last", "seconds"]
STEP_COLUMNS = ["traj_id", "frame", "status", "iterations", "err_last", "n_empty", "seconds",
                "applied_ap", "applied_lr", "applied_dv"]


@dataclass(frozen=True)
class Stage:
    repo_root: Path
    cfg: object
    out_root: Path
    embryos: tuple[str, ...]
    frame_t0: dict[str, int]
    hashes: dict[str, str]
    candidates: dict[str, frozenset[int]]

    def gate_args(self):
        return dict(repo_root=self.repo_root, cfg=self.cfg, out_root=self.out_root,
                    embryos=self.embryos, frame_t0=self.frame_t0, expected_hashes=self.hashes,
                    candidate_frames=self.candidates)


def _output_path(root, relative):
    relative = Path(relative)
    target = root / relative
    if relative.is_absolute() or ".." in relative.parts or not target.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"output escapes its root: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    return target


def _write_csv(root, relative, table):
    table.to_csv(_output_path(root, relative), index=False)


def _write_json(root, relative, data):
    _output_path(root, relative).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                                           encoding="utf-8")


def _bootstrap(root, out_root, hashes, *, clocks):
    gate = ReadGate("cache", None, repo_root=root, cfg=None, out_root=out_root,
                    embryos=(), expected_hashes=hashes)
    try:
        cfg = gate.load_config()
        embryos = gate.embryos
        t0 = {e: frozen._integer(gate.read_json(f"transform:{e}")["frame_t0"], "frame_t0") for e in embryos}
        gate.set_frame_t0(t0)
        candidates = {}
        if clocks:
            traj = gate.read_csv("traj", usecols=list(frozen.TRAJ_META))
            events = gate.read_csv("events", usecols=["embryo", *driver.EVENT_COLUMNS])
            if set(traj.embryo) != set(embryos) or set(events.embryo) != set(embryos):
                raise model.InputStop("configured embryos do not match the input tables")
            for embryo, rows in traj.groupby("embryo", sort=True):
                names, f50 = _clock(rows)
                driver.check_clock(names, events.loc[events.embryo.eq(embryo)], t0[embryo], f50)
            candidates = {e: frozenset(frames) for e, frames in model.candidate_steps(traj).items()}
        return Stage(root, cfg, out_root, embryos, t0, hashes, candidates)
    finally:
        gate.close()


def _clock(rows):
    names = rows.groupby("frame", sort=True).cell.agg(list).to_dict()
    f50 = next((frame for frame, group in names.items() if len(group) >= 50), None)
    if f50 is None:
        raise driver.ClockMismatch("no frame with at least 50 nuclei")
    return names, int(f50)


def _paths(root):
    runs = root / "runs"
    return (runs / "shape_feedback_lock.json", runs / "shape_feedback_started.json",
            runs / "shape_feedback.tmp", runs / "shape_feedback")


def _control(stage):
    return ReadGate("control", None, **stage.gate_args())


def _precheck(root, *, require_absent=True, hashes=FROZEN, n_folds=17, n_candidates=N_CANDIDATES):
    lock_path, started, temp, output = _paths(root)
    if require_absent:
        frozen._require_absent(lock_path, started, temp, output)
    else:
        frozen._require_absent(started, temp, output)
    stage = _bootstrap(root, temp, hashes, clocks=True)
    gate = _control(stage)
    try:
        for key, digest in hashes.items():
            if gate.sha256(key) != digest:
                raise model.InputStop(f"SHA-256 mismatch: {key}")
        gate.sha256("config")
    finally:
        gate.close()
    if len(stage.embryos) != n_folds or sum(map(len, stage.candidates.values())) != n_candidates:
        raise model.InputStop("number of folds or candidate steps differs from registration")
    if n_folds == 17 and any(not 26 <= len(frames) <= 34 for frames in stage.candidates.values()):
        raise model.InputStop("candidate count outside 26–34")
    return stage


def precheck(root):
    stage = _precheck(root)
    print(f"冻结哈希、{len(stage.embryos)} 折时钟和 {sum(map(len, stage.candidates.values()))} 个候选步核验通过")
    return stage


def _snapshot(stage):
    git = get_git_info(stage.repo_root)
    if not git.get("commit") or not git.get("branch") or git.get("dirty") is not False:
        raise frozen.Refusal("执行提交与分支必须可核验，工作区必须干净")
    threads = {key: os.environ.get(key) for key in THREAD_ENV}
    if set(threads.values()) != {"1"}:
        raise frozen.Refusal("OMP_NUM_THREADS、OPENBLAS_NUM_THREADS、MKL_NUM_THREADS 必须为 1")
    gate = _control(stage)
    try:
        code = {path: gate.sha256(f"code:{i}") for i, path in enumerate((*EXEC_FILES, *frozen.EXEC_FILES))}
        if tuple(code[path] for path in frozen.EXEC_FILES) != THREE_ARM_DIGESTS:
            raise frozen.Refusal("三臂的冻结执行文件已变动")
        dynamic = {key: gate.sha256(key) for key in (
            "config", *(f"{group}:{embryo}" for group in ("transform", "envelope") for embryo in stage.embryos))}
    finally:
        gate.close()
    return dict(implementation_git=git, frozen_inputs=stage.hashes, dynamic_inputs=dynamic,
                execution_files=code, embryos=list(stage.embryos),
                train_by_fold={fold: [e for e in stage.embryos if e != fold] for fold in stage.embryos},
                constants=dict(KAPPA_MAX=model.KAPPA_MAX, M_TRAJ=three_arm.M_TRAJ, N_SUB=three_arm.N_SUB,
                               MASTER_SEED=three_arm.MASTER_SEED, DT_MIN=model.DT_MIN, SPACING=SPACING,
                               POINT_VOLUME=POINT_VOLUME),
                workers=WORKERS, threads=threads,
                versions=dict(python=platform.python_version(), numpy=np.__version__,
                              pandas=pd.__version__, scipy=scipy.__version__))


def lock(root):
    stage = precheck(root)
    lock_path, started, temp, output = _paths(root)
    snapshot = _snapshot(stage)
    frozen._require_absent(lock_path, started, temp, output)
    frozen._create_json(lock_path, {**snapshot, "created_utc": frozen._now()})
    gate = _control(stage)
    try:
        digest = gate.sha256("lock")
    finally:
        gate.close()
    print(digest)
    return digest


def _released(root, confirm, digest):
    if not confirm or not digest:
        raise frozen.Refusal("需要 --confirm-one-shot 和 --lock-sha256")
    _, started, temp, output = _paths(root)
    frozen._require_absent(started, temp, output)
    gate = ReadGate("control", None, repo_root=root, cfg=None, out_root=temp, embryos=())
    try:
        _, recorded = gate.lock_json("lock", digest)
    finally:
        gate.close()
    stamp = datetime.fromisoformat(recorded.pop("created_utc"))
    if stamp.utcoffset() != timedelta(0):
        raise frozen.Refusal("锁文件时间格式无效")
    hashes = {**FROZEN, **recorded["dynamic_inputs"]}
    # Authenticate the configuration before parsing and recheck all static and dynamic digests.
    stage = _bootstrap(root, temp, hashes, clocks=True)
    if len(stage.embryos) != 17 or sum(map(len, stage.candidates.values())) != N_CANDIDATES:
        raise model.InputStop("number of folds or candidate steps differs from registration")
    gate = _control(stage)
    try:
        for key, expected in hashes.items():
            if gate.sha256(key) != expected:
                raise model.InputStop(f"SHA-256 mismatch: {key}")
    finally:
        gate.close()
    expected_snapshot = _snapshot(replace(stage, hashes=FROZEN))
    if recorded != expected_snapshot:
        raise frozen.Refusal("执行锁字段不符")
    return stage


def _positions(table):
    positions = {}
    for name, *xyz in table[["cell", *XYZ]].itertuples(index=False, name=None):
        positions[name] = np.full(3, np.nan) if name in positions else np.asarray(xyz, dtype=np.float64)
    return positions


def _daughters(events):
    return {mother: (d1, d2) for mother, d1, d2 in events[["mother", "daughter_1", "daughter_2"]]
            .itertuples(index=False, name=None)}


def _geometry_setup(gate, embryo):
    transform = gate.read_json(f"transform:{embryo}")
    raw = gate.read_segcell(embryo, int(transform["frame_t0"]))
    f2 = geom.shell_f2(raw)
    geom.check_shell_count(f2, gate.read_csv("shells"), embryo)
    return raw, f2, geom.shell_points(f2, transform), transform


def cache_task(stage, embryo):
    gate = ReadGate("cache", None, **stage.gate_args())
    try:
        _, _, points, _ = _geometry_setup(gate, embryo)
        keys = ["embryo", "frame", "cell", *XYZ]
        nuclei, centers = (gate.read_csv(key, usecols=keys) for key in ("traj", "seg_centroids"))
        nuclei = nuclei.loc[nuclei.embryo.eq(embryo)]
        centers = centers.loc[centers.embryo.eq(embryo)]
        events = gate.read_csv("events", usecols=["embryo", "mother", "daughter_1", "daughter_2"])
        daughters = _daughters(events.loc[events.embryo.eq(embryo)])
        names = gate.read_name_dictionary()
        all_sites, all_steps, diagnostics = [], [], []
        for frame in sorted(stage.candidates[embryo]):
            raw = gate.read_segcell(embryo, frame)
            sites, step = geom.cache_step(raw, names, _positions(nuclei.loc[nuclei.frame.eq(frame)]),
                                          _positions(centers.loc[centers.frame.eq(frame)]), daughters, points)
            all_sites.extend(dict(embryo=embryo, frame=frame, **row) for row in sites)
            all_steps.append(dict(embryo=embryo, frame=frame, **step))
            diagnostics.append(dict(kind="cache", n_empty=sum(row["n_points"] == 0 for row in sites)
                                    if sites else np.nan, **all_steps[-1]))
        _write_csv(stage.out_root, f"kappa_cache/{embryo}_sites.csv", pd.DataFrame(all_sites, columns=CACHE_SITE_COLUMNS))
        _write_csv(stage.out_root, f"kappa_cache/{embryo}_steps.csv", pd.DataFrame(all_steps, columns=CACHE_STEP_COLUMNS))
        return diagnostics
    finally:
        gate.close()


def _fit_schedule(gate, stage, fold):
    tr, ce, ev = gate.train_tables()
    held_traj, held_events = gate.heldout_schedule_inputs()
    _, f50 = _clock(held_traj)
    sched = driver.build_schedule(fold, held_traj, held_events, stage.frame_t0[fold], f50)
    train = [embryo for embryo in stage.embryos if embryo != fold]
    t0_by_embryo = {e: gate.read_json(f"envelope:{e}")["t0"] for e in train}
    fit = three_arm.fit_shared(tr, ce, ev, train, {e: t0_by_embryo[e] for e in train})
    return fit, sched, tr, ev, train


def _replay_arm(fit, sched, m, arm, *, kappa=0., points=None, nhat=None, check_original=False):
    paths, steps, failures = [], [], []
    for traj_id in range(m):
        prop = model.FeedbackPropagator(fit, arm, kappa, float(arm == "F"), points)
        try:
            replay = model.replay_feedback(prop, sched, traj_id, nhat)
        except driver.ReplayDivergence as exc:
            failures.append({key: getattr(exc, key) for key in ("traj_id", "frame", "substep", "where", "reason")})
            steps.extend(exc.steps)
            continue
        if check_original:
            original = driver.replay(three_arm.Propagator(fit, "N"), sched, traj_id)
            if replay.positions.keys() != original.keys() or any(
                    not model.bitwise_equal(replay.positions[frame], original[frame]) for frame in original):
                raise model.InputStop(f"{sched.embryo}/{traj_id}: N does not reproduce bitwise")
        paths.append(replay.positions)
        steps.extend(replay.steps)
    combined = None if failures else {fr: np.stack([path[fr] for path in paths]) for fr in sched.names_by_frame}
    return combined, steps, failures


def _write_replay(out, relative, prediction, schedule, m):
    data = {"frames": np.array(sorted(prediction), dtype=np.int64), "traj_ids": np.arange(m, dtype=np.int64)}
    for fr, pos in prediction.items():
        data[f"names_{fr}"] = np.asarray(schedule.names_by_frame[fr], dtype=str)
        data[f"pos_{fr}"] = np.asarray(pos, dtype=np.float64)
    np.savez_compressed(_output_path(out, relative), **data)


def _json_numbers(values):
    return {name: None if isinstance(value, float) and not np.isfinite(value) else value
            for name, value in values.items()}


def advance_task(stage, fold, m=three_arm.M_TRAJ):
    gate = ReadGate("advance", fold, **stage.gate_args())
    try:
        fit, sched, tr, ev, train = _fit_schedule(gate, stage, fold)
        cache = [pd.concat([gate.read_csv(f"cache_{kind}:{e}", float_precision="round_trip") for e in train],
                           ignore_index=True) for kind in ("sites", "steps")]
        kappa, diag, excluded = model.fit_kappa(*cache, tr, fit, tuple(train))
        raw = gate.read_segcell(fold, sched.frame_t0)
        start = model.start_counts(raw, gate.read_name_dictionary(), sched.t0_names)
        g0 = model.g0(raw)
        f2 = geom.shell_f2(raw)
        geom.check_shell_count(f2, gate.read_csv("shells"), fold)
        points = geom.shell_points(f2, gate.read_json(f"transform:{fold}"))
        shares = model.share_table(gate.read_csv("seg_centroids"), ev, fold)
        nhat, missing_shares = model.propagate_counts(start, sched.batches, sched.frame_t0, sched.f50, shares)
        for frame, counts in nhat.items():
            if counts.keys() != set(sched.names_by_frame[frame]):
                raise driver.ClockMismatch(f"{fold}/{frame}: volume targets do not match the clock")
        out, subdir = stage.out_root, Path("advance") / fold
        complete, f_steps = [], []
        for arm in ("N", "F"):
            predictions, steps, failures = _replay_arm(
                fit, sched, m, arm, kappa=kappa["kappa"] if arm == "F" else 0.,
                points=points if arm == "F" else None, nhat=nhat if arm == "F" else None)
            complete.extend(dict(arm=arm, fold=fold, complete=not failures, **row) for row in (failures or [{}]))
            if predictions is not None:
                _write_replay(out, subdir / ADVANCE_FILES[f"traj_{arm}"], predictions, sched, m)
            if arm == "F":
                f_steps = steps
        _write_csv(out, subdir / ADVANCE_FILES["completeness"], pd.DataFrame(complete, columns=frozen.COMPLETE_COLUMNS))
        _write_csv(out, subdir / ADVANCE_FILES["steps_F"], pd.DataFrame(f_steps, columns=STEP_COLUMNS))
        _write_csv(out, subdir / ADVANCE_FILES["nhat"], pd.DataFrame(
            [(fr, name, counts[name]) for fr, counts in nhat.items() for name in sorted(counts)],
            columns=["frame", "cell", "nhat"]))
        _write_csv(out, subdir / ADVANCE_FILES["train_diag"], diag)
        _write_csv(out, subdir / ADVANCE_FILES["kappa_excluded"], excluded)
        _write_json(out, subdir / ADVANCE_FILES["fit"], dict(
            half_widths=[float(x).hex() for x in fit.half_widths], kappa=_json_numbers(kappa), g0=g0,
            F2_points=int(f2.sum()), missing_shares=missing_shares))
    finally:
        gate.close()


def _score_inputs(gate, fold):
    frames = gate.read_csv("frames").rename(columns={"embryo": "fold"}).set_index(["fold", "landmark"])
    if not frames.index.is_unique:
        raise model.InputStop("duplicate frozen frame key")
    rows = frames.loc[fold].reindex(frozen.LANDMARKS)
    landmarks = tuple(frozen._integer(frame, "landmark frame") for frame in rows.frame)
    gate.set_landmarks(landmarks)
    edges = gate.read_csv("edges")
    edges = edges.loc[edges.m_min.eq(5) & edges.kept & edges.in_heldout & edges.fold.eq(fold)]
    scales = gate.read_csv("scales")
    scales = scales.loc[scales.m_min.eq(5) & scales.fold.eq(fold)].set_index("landmark")
    if not scales.index.is_unique:
        raise model.InputStop("duplicate frozen scale key")
    traj = gate.read_csv("traj", usecols=["embryo", "frame", "cell", *XYZ])
    return frames, rows, edges, scales, traj


def _score_row(arm, fold, landmark, pred, names, obs, edges, scale, *, m, fit=None, train_pos=None):
    b_eval = float(scale.B_eval_um)
    if len(edges) != int(scale.n_edges_eval):
        raise model.InputStop(f"{fold}/{landmark}: frozen edge count mismatch")
    terms = score.edge_score(pred, names, obs, edges, b_eval, m=m)
    row = dict(arm=arm, fold=fold, landmark=landmark, complete=True, b_eval_um=b_eval, **terms)
    if fit is not None:
        with np.errstate(over="ignore", invalid="ignore"):
            oob = score.base.oob_frame(pred, fit)
            row.update(centroid_gap_um=score.base.centroid_gap(pred, list(obs.values())),
                       oob_frac=oob["frac_out"], oob_mean_excess=oob["mean_excess"],
                       cell_es_norm=score.base.centered_cell_score(
                           pred, names, obs, train_pos, set(names), float(scale.Bcell_eval_um)))
    return row


def _decoded_scores(pred, frame_names, targets, points, f2, obs, dice_obs, mapping, codes, g0, **key):
    samples, dice, foreground, diagnostics, failures = [], [], [], [], []
    common_codes = [codes[mapping[name]] for name in frame_names]
    for traj_id, points_at_frame in enumerate(pred):
        decoded = geom.decode(points, points_at_frame, targets)
        n_empty = np.nan
        if decoded.assigned is None:
            failures.append(decoded.status)
            samples.append(None)
        else:
            assignment = decoded.assigned
            n_empty = len(frame_names) - len(np.unique(assignment[assignment >= 0]))
            label_grid = geom.pred_label_grid(f2.shape, f2, assignment, frame_names, mapping, codes)
            samples.append(label_grid)
            cell, fg = score.dice_scores(dice_obs, label_grid, common_codes)
            if np.isfinite(cell):
                dice.append(cell)
            if np.isfinite(fg):
                foreground.append(fg)
        diagnostics.append(dict(**key, kind="decode", traj_id=traj_id, status=decoded.status,
                                iterations=decoded.iterations, err_last=decoded.err_last,
                                n_empty=n_empty, seconds=decoded.seconds))
    value = geom.occupancy_es(samples, obs, g0)
    reasons = (["unknown_label"] if obs is None else []) + sorted(set(failures))
    occupancy = dict(**key, es=value, reason="|".join(reasons), n_expected=len(pred),
                     n_decoded=len(pred) - len(failures))
    secondary = dict(**key, cell_dice=float(np.mean(dice)) if dice else np.nan, n_cell_dice=len(dice),
                     foreground_dice=float(np.mean(foreground)) if foreground else np.nan,
                     n_foreground_dice=len(foreground))
    return occupancy, secondary, diagnostics


def _prediction_for(archive, frame, m):
    if (not np.array_equal(archive["traj_ids"], np.arange(m))
            or frame not in archive["frames"]):
        raise model.InputStop("prediction archive does not match registered trajectory IDs or frames")
    return archive[f"pos_{frame}"], tuple(archive[f"names_{frame}"])


def score_task(stage, fold, m=three_arm.M_TRAJ):
    gate = ReadGate("score", fold, **stage.gate_args())
    try:
        complete = gate.read_csv("advance:completeness")
        fit = gate.read_json("advance:fit")
        widths = np.asarray([float.fromhex(x) for x in fit["half_widths"]], dtype=np.float64)
        full = {arm: complete.loc[complete.arm.eq(arm), "complete"].tolist() == [True] for arm in ARMS}
        archives = {arm: gate.read_npz(f"advance:traj_{arm}") for arm in ARMS if full[arm]}
        frames, frame_rows, edges, scales, traj = _score_inputs(gate, fold)
        centers = gate.read_csv("seg_centroids", usecols=["embryo", "frame", "cell", *XYZ])
        events = gate.read_csv("events", usecols=["embryo", "mother", "daughter_1", "daughter_2"])
        daughters = _daughters(events.loc[events.embryo.eq(fold)])
        names_dict = gate.read_name_dictionary()
        _, f2, points, transform = _geometry_setup(gate, fold)
        nhat_table = gate.read_csv("advance:nhat", float_precision="round_trip")
        nhat = {fr: dict(zip(rows.cell, rows.nhat, strict=True)) for fr, rows in nhat_table.groupby("frame")}
        result = dict(by_fold=[], occupancy=[], secondary=[], references=[], diag7=[], solver_diag=[])
        for landmark in frozen.LANDMARKS:
            frame = int(frame_rows.loc[landmark, "frame"])
            raw = gate.read_segcell(fold, frame)
            obs = _positions(traj.loc[traj.embryo.eq(fold) & traj.frame.eq(frame)])
            train_pos = {e: _positions(traj.loc[traj.embryo.eq(e) & traj.frame.eq(int(frames.loc[(e, landmark), "frame"]))])
                         for e in stage.embryos if e != fold}
            observed_centroids = _positions(centers.loc[centers.embryo.eq(fold) & centers.frame.eq(frame)])
            known_obs = {names_dict[label] for label in np.unique(raw[::2, ::2, ::2]) if label > 0 and label in names_dict}
            frame_mapping = geom.mapping(known_obs, set(obs), daughters)
            codes = geom.label_codes({frame_mapping[name] for name in known_obs},
                                     {frame_mapping[name] for name in obs})
            labels = geom.obs_label_grid(raw, names_dict, frame_mapping, codes)
            dice_labels = labels
            if labels is None:
                unknown = {int(label): f"unknown:{label}" for label in np.unique(raw[::2, ::2, ::2])
                           if label > 0 and label not in names_dict}
                dice_labels = geom.obs_label_grid(raw, {**names_dict, **unknown},
                    {**frame_mapping, **{name: name for name in unknown.values()}},
                    {**codes, **{name: len(codes) + i for i, name in enumerate(unknown.values(), 1)}})
            scoring_edges = frozen._scoring_edges(edges, (fold, landmark))
            by_arm = {}
            time_key = dict(fold=fold, landmark=landmark)
            for arm in ARMS:
                key = dict(arm=arm, **time_key)
                if not full[arm]:
                    result["by_fold"].append(dict(**key, complete=False))
                    result["occupancy"].append(dict(**key, es=np.nan, reason="incomplete_trajectory",
                                                    n_expected=m, n_decoded=0))
                    continue
                pred, names = _prediction_for(archives[arm], frame, m)
                by_arm[arm] = pred
                primary = _score_row(arm, fold, landmark, pred, names, obs, scoring_edges, scales.loc[landmark],
                                     m=m, fit=widths, train_pos=train_pos)
                result["by_fold"].append(primary)
                targets = model.solver_targets(nhat[frame], names)
                occ, secondary, solver = _decoded_scores(
                    pred, names, targets, points, f2, labels, dice_labels, frame_mapping, codes, fit["g0"], **key)
                secondary["nuclear_oob_frac"] = geom.out_of_shell(pred.reshape(-1, 3), f2, transform)
                secondary.update({name: primary[name] for name in ("centroid_gap_um", "cell_es_norm")})
                result["occupancy"].append(occ)
                result["secondary"].append(secondary)
                result["solver_diag"].extend(solver)
            refs, ref_centers = score.references(raw, names_dict, obs, observed_centroids, daughters, nhat[frame],
                                                 points, f2, labels, frame_mapping, codes, fit["g0"])
            result["references"].extend(dict(**time_key, **row) for row in refs)
            result["solver_diag"].extend(dict(**time_key, kind="reference", arm=row["reference"],
                                              status=row["solver_status"], iterations=row["iterations"],
                                              err_last=row["err_last"], n_empty=row["n_empty"], seconds=row["seconds"])
                                         for row in refs)
            if set(by_arm) == set(ARMS):
                names = tuple(archives["F"][f"names_{frame}"])
                if names != tuple(archives["N"][f"names_{frame}"]):
                    raise model.InputStop("F and N archives have different nuclear names")
                bg = geom.background_neighbors(raw[::2, ::2, ::2], names_dict)
                result["diag7"].extend(dict(**time_key, **row) for row in score.projection_rows(
                    by_arm["F"], by_arm["N"], names, obs, ref_centers, bg))

        steps = gate.read_csv("advance:steps_F", float_precision="round_trip")
        for row in steps.to_dict("records"):
            result["solver_diag"].append(dict(fold=fold, arm="F", kind="advance", **row))
        failed_f = complete.loc[complete.arm.eq("F") & ~complete.complete, "traj_id"]
        successful_steps = steps.loc[~steps.traj_id.isin(failed_f)]
        for frame, rows in successful_steps.groupby("frame", sort=True):
            mean = rows[["applied_ap", "applied_lr", "applied_dv"]].mean().to_dict()
            result["secondary"].append(dict(fold=fold, arm="F", frame=frame, n_trajectories=len(rows), **mean))
        for row in gate.read_csv("advance:kappa_excluded").to_dict("records"):
            result["solver_diag"].append(dict(fold=fold, kind="kappa_excluded", **row))
        train_diag = gate.read_csv("advance:train_diag", float_precision="round_trip")
        result["diag7"].extend(dict(fold=fold, **row) for row in score.training_association(train_diag))
        result["completeness"] = complete.to_dict("records")
        result["old_n"] = gate.read_csv("old_by_fold").to_dict("records")
        kappa = fit["kappa"].copy()
        sizes = kappa.pop("S_e")
        result["kappa_by_fold"] = [dict(fold=fold, missing_shares=fit["missing_shares"],
                                       **kappa, **{f"S_{e}": n for e, n in sizes.items()})]
        return result
    finally:
        gate.close()


def _stages(stage, workers, m=three_arm.M_TRAJ):
    stages = [stage] * len(stage.embryos)
    samples = [m] * len(stage.embryos)
    with ProcessPoolExecutor(workers) as pool:
        cache = list(pool.map(cache_task, stages, stage.embryos))
    with ProcessPoolExecutor(workers) as pool:
        list(pool.map(advance_task, stages, stage.embryos, samples))
    with ProcessPoolExecutor(workers) as pool:
        results = list(pool.map(score_task, stages, stage.embryos, samples))
    for result, cache_diagnostics in zip(results, cache, strict=True):
        result["solver_diag"].extend(cache_diagnostics)
    return results


def _summary_text(main, solver, kappa):
    fields = ("decision", "inputs_ok", "n_repro_ok", "d_mean", "u", "r_f", "r_n")
    lines = ["# 形状反馈 F 与无反馈 N", "", main["message"], "", score.BOTTOM_LINE, "",
             *(f"- {name} = {main[name]}" for name in fields),
             "", "三臂评估的统计参照 L0_causal 在同一评分口径下的平均 ES/B_eval 为 1.072。"
             "参见[三臂评估结果](../../docs/reviews/2026-12-15-three-arm-result-discussion-request-claude.md)。",
             "", "本假设形成于查看三臂 N 后。区间只描述重叠训练折、固定拟合下的内部稳定性。"]
    if not solver.empty and "status" in solver:
        groups = solver.loc[solver.status.notna()].groupby(["kind", "status"], sort=True)
        lines += ["", "## 求解诊断", ""]
        for (kind, status), rows in groups:
            lines.append(f"- {kind} / {status}，{len(rows)} 次，空区域 {rows.n_empty.sum():g}，"
                         f"用时 {rows.seconds.sum():g} 秒")
    if "missing_shares" in kappa:
        lines += ["", f"缺失的分裂份额填 0.5，共 {kappa.missing_shares.sum()} 次。"]
    return "\n".join(lines) + "\n"


def _aggregate(stage, results, *, lock_digest=None, started=None):
    tables = {key: pd.DataFrame.from_records(row for result in results for row in result[key])
              for key in results[0]}
    by_fold = tables["by_fold"].reindex(columns=frozen.SCORE_COLUMNS)
    repro = score.n_reproduction(by_fold, tables["old_n"], folds=stage.embryos)
    main, by_time = score.main_result(by_fold, tables["completeness"], repro, stage.embryos)
    occ, missing = score.occupancy_summary(tables["occupancy"])
    tables.update(by_fold=by_fold, n_repro=repro, occupancy=occ, occupancy_missing=missing)
    if by_time.empty:
        tables["main"] = pd.DataFrame([main])
    else:
        tables["main"] = by_time.assign(**main)
    for key in ("by_fold", "main", "n_repro", "occupancy", "occupancy_missing", "references",
                "secondary", "diag7", "kappa_by_fold", "solver_diag"):
        _write_csv(stage.out_root, f"{key}.csv", tables[key])
    _output_path(stage.out_root, "summary.md").write_text(
        _summary_text(main, tables["solver_diag"], tables["kappa_by_fold"]), encoding="utf-8")
    _write_json(stage.out_root, "manifest.json", dict(
        lock_sha256=lock_digest, started_utc=started, embryos=list(stage.embryos),
        frozen_inputs={key: stage.hashes[key] for key in FROZEN if key in stage.hashes},
        decision=_json_numbers(main)))
    return main


def run(root, confirm, digest):
    stage = _released(root, confirm, digest)
    _, started, temporary, output = _paths(root)
    stamp = frozen._start(started, temporary, output, digest)
    results = _stages(stage, WORKERS)
    result = _aggregate(stage, results, lock_digest=digest, started=stamp)
    frozen._require_absent(output)
    temporary.rename(output)
    print(result["message"])
    return result


def dev_n(root, out, *, hashes=FROZEN):
    fold = "Sample05"
    out = out.resolve()
    if out.is_relative_to(root.resolve()) or (out.exists() and (not out.is_dir() or any(out.iterdir()))):
        raise frozen.Refusal("dev-n 需要仓库外的新目录或空目录")
    started = perf_counter()
    stage = _bootstrap(root, out, hashes, clocks=False)
    advance = ReadGate("advance", fold, **stage.gate_args())
    try:
        fit, sched, _, _, _ = _fit_schedule(advance, stage, fold)
        prediction, _, failures = _replay_arm(fit, sched, three_arm.M_TRAJ, "N", check_original=True)
        if failures:
            raise model.InputStop(f"{fold}: N trajectory failed: {failures}")
    finally:
        advance.close()
    scoring = ReadGate("score", fold, **stage.gate_args())
    try:
        _, rows, edges, scales, traj = _score_inputs(scoring, fold)
        results = []
        for landmark in frozen.LANDMARKS:
            frame = int(rows.loc[landmark, "frame"])
            obs = _positions(traj.loc[traj.embryo.eq(fold) & traj.frame.eq(frame)])
            results.append(_score_row("N", fold, landmark, prediction[frame], sched.names_by_frame[frame], obs,
                                      frozen._scoring_edges(edges, (fold, landmark)), scales.loc[landmark],
                                      m=three_arm.M_TRAJ))
        repro = score.n_reproduction(pd.DataFrame(results), scoring.read_csv("old_by_fold"), folds=(fold,))
    finally:
        scoring.close()
    elapsed = perf_counter() - started
    bitwise = dict(fold=fold, trajectories=three_arm.M_TRAJ, frames_per_trajectory=len(prediction),
                   comparisons=three_arm.M_TRAJ * len(prediction), bitwise=True,
                   score_match=len(repro) == 2 and bool(repro.passed.all()), elapsed_seconds=elapsed)
    _write_csv(out, "by_fold.csv", pd.DataFrame(results))
    _write_csv(out, "n_repro.csv", repro)
    _write_json(out, "dev_n.json", bitwise)
    print(json.dumps(bitwise, ensure_ascii=False))
    if not bitwise["score_match"]:
        raise model.InputStop("Sample05: old N score reproduction failed")
    return bitwise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("precheck")
    commands.add_parser("lock")
    formal = commands.add_parser("run")
    formal.add_argument("--confirm-one-shot", action="store_true")
    formal.add_argument("--lock-sha256")
    dev = commands.add_parser("dev-n")
    dev.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parents[1]
    if args.command == "precheck":
        precheck(root)
    elif args.command == "dev-n":
        dev_n(root, args.out)
    elif args.command == "lock":
        lock(root)
    else:
        run(root, args.confirm_one_shot, args.lock_sha256)


if __name__ == "__main__":
    main()
