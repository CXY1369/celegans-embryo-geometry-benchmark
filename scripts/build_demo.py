#!/usr/bin/env python3
"""Build the single no-feedback trajectory and its static demonstration meshes."""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from embryo4d import config
from embryo4d.eval import three_arm_driver as driver
from embryo4d.events import lineage
from embryo4d.geometry import shape_feedback_geom as geom
from embryo4d.geometry.free_power import POINT_VOLUME, free_power
from embryo4d.io.read_gate import ReadGate
from embryo4d.manifest import get_git_info, sha256_file
from embryo4d.models import shape_feedback as model, three_arm
from embryo4d.viz import glb, meshes

FOLD = "Sample05"
TRAIN = tuple(f"Sample{i:02d}" for i in range(6, 21))
EMBRYOS = (FOLD, *TRAIN)
TRAJ_ID = 32
TITLE = "几何基线 · 无反馈轨迹的静态划分"
LINE1 = "几何基线，非预测验证｜给定真实起点和分裂日程的单次核轨迹示意"
LINE2 = "细胞区域是同一只起始壳内按核位置和递推体积做的逐帧静态划分，不是测得的细胞形状，也不是生长过程"

assert "Sample04" not in EMBRYOS
assert TRAJ_ID not in range(three_arm.M_TRAJ)

EXPECTED = {
    "traj": "dd42390f65351bc6bba96742281c34bc778c5d79a946f6307c0255d249a4d853",
    "cells": "70435d87b0cf9e72a5bad71c504c4aae5ac322f1a9708d01f5205b0b6f88af71",
    "events": "18ca336fd3978445caf5c2b6f236d6ce37ef51c872fa24edf9421aa4cc688828",
    "seg_centroids": "78c4cde0c42e550908e7f16dd965ceb57870c81666248b793cb305517132791a",
    "names": "23fc58d11dbc3cf7f2a81bc155a969d292757c1e8cc3a5bbf59f62496f121931",
    "shells": "34131380d8da18b741007730462757dc880ad3bc8342048f6de8a7e57afe9e8d",
}


def replay_partial(prop, sched, traj_id):
    """Save each checked state so a divergent step leaves a usable prefix."""
    frame, substep = sched.frame_t0, 0
    state = None
    out = {}
    try:
        state = prop.start(list(sched.t0_names), sched.t0_pos)
        if tuple(state.names) != sched.names_by_frame[frame] or state.pos.shape != (len(state.names), 3):
            raise driver.ClockMismatch(f"initial state does not match schedule at frame {frame}")
        out[frame] = state.pos.copy()
        for frame in range(sched.frame_t0, sched.f50):
            t_next = (frame + 1 - sched.frame_t0) * model.DT_MIN
            info = prop.begin_step(state, None)
            prop.substeps(state, t_next, model.N_SUB // 2, info.table)
            batch = sched.batches.get(frame, ())
            if batch:
                try:
                    prop.divide(state, list(batch), sched.embryo, frame, traj_id)
                except ValueError as exc:
                    raise driver.ClockMismatch(f"division at frame {frame}: {exc}") from exc
                info.table.after_divide(batch)
            prop.substeps(state, t_next, model.N_SUB // 2, info.table)
            prop.finish_step(state, t_next)
            if (tuple(state.names) != sched.names_by_frame[frame + 1]
                    or state.pos.shape != (len(state.names), 3)):
                raise driver.ClockMismatch(f"state does not match schedule at frame {frame + 1}")
            out[frame + 1] = state.pos.copy()
    except (three_arm.Divergence, model.TrajectoryFail) as exc:
        if state is not None:
            if exc.where in {"free", "interact"}:
                substep = state.substep + 1
            elif exc.where == "divide":
                substep = model.N_SUB // 2
            elif exc.where == "project":
                substep = model.N_SUB
        return out, dict(frame=frame, substep=substep, where=exc.where, reason=exc.reason)
    return out, None


def _output_paths(out, repo_root):
    out = Path(out)
    if ".." in out.parts:
        raise ValueError("output path must not contain '..'")
    if not out.is_absolute():
        out = repo_root / out
    allowed = repo_root / "viewer/data"
    if not out.is_relative_to(allowed) or out == allowed:
        raise ValueError("output must be below viewer/data/")
    tmp = out.with_name(out.name + ".tmp")
    for path in (*reversed(out.parents), out, tmp):
        if path.is_symlink():
            raise ValueError(f"output path contains a symbolic link: {path}")
    for path in (out, tmp):
        if path.exists():
            raise FileExistsError(path)
    return out, tmp


def _generate(gate):
    t0_by_embryo = {}
    for embryo in EMBRYOS:
        t0 = gate.read_json(f"transform:{embryo}").get("frame_t0")
        if type(t0) is not int:
            raise model.InputStop(f"invalid frame_t0: {embryo}")
        t0_by_embryo[embryo] = t0
    gate.set_frame_t0(t0_by_embryo)

    tr, ce, ev = gate.train_tables()
    held_traj, held_events = gate.heldout_schedule_inputs()
    names = held_traj.groupby("frame", sort=True).cell.agg(list)
    f50 = next((int(frame) for frame, group in names.items() if len(group) >= 50), None)
    if f50 is None:
        raise driver.ClockMismatch("no frame with at least 50 nuclei")
    sched = driver.build_schedule(FOLD, held_traj, held_events, t0_by_embryo[FOLD], f50)
    fit = three_arm.fit_shared(tr, ce, ev, list(TRAIN), {e: gate.read_json(f"envelope:{e}")["t0"] for e in TRAIN})

    raw = gate.read_segcell(FOLD, sched.frame_t0)
    start = model.start_counts(raw, gate.read_name_dictionary(), sched.t0_names)
    f2 = geom.shell_f2(raw)
    geom.check_shell_count(f2, gate.read_csv("shells"), FOLD)
    transform = gate.read_json(f"transform:{FOLD}")
    points = geom.shell_points(f2, transform)

    shares = model.share_table(gate.read_csv("seg_centroids"), ev, FOLD)
    nhat, missing_shares = model.propagate_counts(start, sched.batches, sched.frame_t0, sched.f50, shares)
    if nhat.keys() != sched.names_by_frame.keys():
        raise driver.ClockMismatch("volume target frames do not match the schedule")
    for frame, counts in nhat.items():
        if counts.keys() != set(sched.names_by_frame[frame]):
            raise driver.ClockMismatch(f"volume target names do not match the schedule at frame {frame}")

    prop = model.FeedbackPropagator(fit, "N", 0.0, 0.0, None)
    positions, failure = replay_partial(prop, sched, TRAJ_ID)
    if failure is None:
        reference = model.FeedbackPropagator(fit, "N", 0.0, 0.0, None)
        expected = model.replay_feedback(reference, sched, TRAJ_ID).positions
        if positions.keys() != expected.keys() or any(
            not model.bitwise_equal(position, expected[frame]) for frame, position in positions.items()
        ):
            raise model.InputStop("partial replay does not match replay_feedback bitwise")
        del positions[sched.f50]
    return sched, positions, failure, nhat, missing_shares, f2, points, transform


def _frame_mesh(tmp, frame, names, sites, targets, f2, points, transform, codes, name_dict):
    entry = dict(frame=frame, n_nuclei=len(names), status=geom.check_sites(sites),
                 iterations=None, err_last=None, n_zero=None, glb=None)
    if entry["status"] == "bad_sites":
        return entry
    _, assigned, diag = free_power(points, sites, targets, POINT_VOLUME)
    entry["status"] = diag["status"]
    if entry["status"] == "infeasible":
        return entry
    if entry["status"] not in {"converged", "not_converged"}:
        raise model.InputStop(f"unknown partition status at frame {frame}: {entry['status']}")
    n_zero = int(diag["n_zero"])
    entry.update(iterations=int(diag["iterations"]), err_last=float(diag["err_last"]), n_zero=n_zero)
    if n_zero == len(names):
        return entry
    labels = geom.pred_label_grid(f2.shape, f2, assigned, names, {n: n for n in names}, codes)
    frame_meshes = meshes.frame_meshes(labels, name_dict, 0.5, transform["rotation_seg_to_body"], transform["origin_um"])
    if len(frame_meshes) != len(names) - n_zero:
        raise model.InputStop(f"mesh count does not match nonempty regions at frame {frame}")
    entry["glb"] = f"frame_{frame:03}.glb"
    glb.write_glb(tmp / entry["glb"], frame_meshes, extras={"dataset": "demo_baseline", "frame": frame})
    return entry


def build(out, *, repo_root, cfg):
    """Write a new demonstration and return the build summary for the report."""
    repo_root = Path(repo_root).absolute()
    out, tmp = _output_paths(out, repo_root)
    tmp.parent.mkdir(parents=True, exist_ok=True)
    tmp.mkdir()
    with TemporaryDirectory(prefix="demo-gate-") as gate_out:
        gate = ReadGate("advance", FOLD, repo_root=repo_root, cfg=cfg, out_root=Path(gate_out),
                        embryos=EMBRYOS, frame_t0=None, expected_hashes=EXPECTED)
        try:
            sched, positions, failure, nhat, missing_shares, f2, points, transform = _generate(gate)
        finally:
            gate.close()

    codes = geom.label_codes({name for fr in positions for name in sched.names_by_frame[fr]}, set())
    name_dict = {code: name for name, code in codes.items()}
    mothers = {daughter: mother for batch in sched.batches.values()
               for mother, d1, d2, _ in batch for daughter in (d1, d2)}
    frames, nuclei, cells = [], {}, {}
    for fr in sorted(positions):
        names = list(sched.names_by_frame[fr])
        sites = positions[fr]
        targets = model.solver_targets(nhat[fr], names)
        frames.append(_frame_mesh(tmp, fr, names, sites, targets, f2, points, transform, codes, name_dict))
        nuclei[str(fr)] = [[name, *point] for name, point in zip(names, glb.to_scene(sites).tolist(), strict=True)]
        for name in names:
            if name not in cells:
                cells[name] = dict(mother=mothers.get(name), birth_frame=fr, end_frame=fr,
                                   group=lineage.parse_cell_name(name).founder or "early")
            cells[name]["end_frame"] = fr

    git = get_git_info(repo_root)
    index = dict(dataset="demo_baseline", title=TITLE, labels=[LINE1, LINE2], voxel_um=0.5,
                 units="um", axes=glb.SCENE_AXES, traj_id=TRAJ_ID, frames=frames, nuclei=nuclei,
                 cells=cells, trajectory_failure=failure,
                 provenance=dict(commit=git["commit"], dirty=git["dirty"],
                                 script_sha256=sha256_file(__file__), train=list(TRAIN), fold=FOLD))
    (tmp / "index.json").write_text(json.dumps(index, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    if os.path.lexists(out):
        raise FileExistsError(out)
    tmp.rename(out)

    return dict(frame_t0=sched.frame_t0, f50=sched.f50, displayed_frames=len(frames),
                status_counts={status: sum(entry["status"] == status for entry in frames)
                               for status in ("converged", "not_converged", "infeasible", "bad_sites")},
                partial_empty=sum(0 < (entry["n_zero"] or 0) < entry["n_nuclei"] for entry in frames),
                all_empty=sum(entry["n_zero"] == entry["n_nuclei"] for entry in frames),
                trajectory_failure=failure, missing_shares=missing_shares,
                comparison="bitwise_equal" if failure is None else "not_applicable")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("build").add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cfg = config.load_config()
    summary = build(args.out, repo_root=cfg.repo_root, cfg=cfg)
    print(json.dumps(summary, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
