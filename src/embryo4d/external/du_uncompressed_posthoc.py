"""Read-only, exploratory geometry diagnostics for the uncompressed Du cohort."""

from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

from embryo4d.eval.constants import select_eval_frames
from . import du_roll, du_uncompressed as u
from .du2019 import HEADER, VOXEL_UM, DuAxes, axes_from_coordinates


REGISTERED_RUN = u.BASE_DIR / "run/20261210T061314Z"
EMB05 = u.ALL[4]
COUNT_MILESTONES = (8, 12, 24, 26, 28, 44, 51, 87, 100, 180, 190, 350)


def load_axes(embryo: str, root: Path = u.RAW_DIR) -> DuAxes:
    path = u.track_path(embryo, root)
    raw = pd.read_csv(path, sep="\t")
    if list(raw.columns) != HEADER:
        raise ValueError(f"{embryo}: unexpected track header")
    data = pd.DataFrame({"embryo": embryo, "cell": raw["cell_name"], "frame": raw["time"]})
    data[["seg_x", "seg_y", "seg_z"]] = raw[["X", "Y", "Z"]].to_numpy() * VOXEL_UM
    return axes_from_coordinates(embryo, data)


def _centered_pair(held_cells, template):
    names = sorted(held_cells.keys() & template.keys())
    held = np.asarray([held_cells[name] for name in names], dtype=float).reshape(-1, 3)
    target = np.asarray([template[name] for name in names], dtype=float).reshape(-1, 3)
    if names:
        held -= held.mean(axis=0)
        target -= target.mean(axis=0)
    return names, held, target


def _rms_total(delta):
    return float(np.sqrt(np.mean(np.sum(delta ** 2, axis=1)))) if len(delta) else None


def residuals(held_cells, template, angle) -> dict:
    names, held, target = _centered_pair(held_cells, template)
    rotated = du_roll.rotate(held, angle)
    delta = rotated - target
    result = {"n_common": len(names), "rms_total": _rms_total(delta)}
    for index, axis in enumerate(u.AXES_COLUMNS):
        x, y = target[:, index], rotated[:, index]
        denominator = x @ x
        result[f"rms_{axis}"] = float(np.sqrt(np.mean(delta[:, index] ** 2))) if names else None
        result[f"slope_{axis}"] = float(x @ y / denominator) if denominator else None
    order = np.argsort(-np.linalg.norm(delta, axis=1), kind="stable")
    result["worst"] = [{"cell": names[i], "d": delta[i].tolist()} for i in order[:5]]
    return result


def rigid3d(held_cells, template) -> dict:
    names, held, target = _centered_pair(held_cells, template)
    if len(names) < 3:
        return {"rms_total": None, "angle_deg": None, "axis": None,
                "n_common": len(names), "reason": "too_few_common"}
    rotation, _ = Rotation.align_vectors(target, held)
    magnitude = rotation.magnitude()
    # The identity has no unique axis. Use AP as its unit-axis representative.
    axis = rotation.as_rotvec() / magnitude if magnitude else np.array([1.0, 0.0, 0.0])
    return {"rms_total": _rms_total(rotation.apply(held) - target),
            "angle_deg": float(np.degrees(magnitude)), "axis": axis.tolist(),
            "n_common": len(names)}


def regional_angles(held_cells, template) -> dict:
    common = sorted(held_cells.keys() & template.keys())
    groups = (
        ("lineage", "ab", "non_ab", [name.startswith("AB") for name in common]),
        ("position", "ap_positive", "ap_nonpositive", [template[name][0] > 0 for name in common]),
    )
    result = {}
    for group, first, second, mask in groups:
        parts = {}
        for name, take in ((first, True), (second, False)):
            cells = {cell: held_cells[cell] for cell, positive in zip(common, mask, strict=True)
                     if positive == take}
            parts[name] = asdict(du_roll.roll_angle(cells, template))
            if parts[name]["reason"] is None:
                del parts[name]["reason"]
        a, b = parts[first]["angle"], parts[second]["angle"]
        parts["angle_diff"] = du_roll.wrap(a - b) if a is not None and b is not None else None
        result[group] = parts
    return result


def time_scan(held_axes: DuAxes, templates, shifts=range(-6, 7)) -> dict:
    shifts = tuple(shifts)
    traj = held_axes.traj_df
    selected = select_eval_frames(traj, stages=tuple(templates))
    needed = {frame + k for frame in selected["frame"] for k in shifts}
    by_frame = {}
    for frame, rows in traj[traj["frame"].isin(needed)].groupby("frame", sort=False):
        xyz = rows[u.AXES_COLUMNS].to_numpy(dtype=float)
        by_frame[frame] = dict(zip(rows["cell"], xyz - xyz.mean(axis=0), strict=True))

    by_shift, best = {}, {}
    for stage, frame in selected[["stage_min", "frame"]].itertuples(index=False, name=None):
        results = {}
        template = templates[stage]
        for k in shifts:
            if frame + k not in by_frame:
                continue
            held = by_frame[frame + k]
            fit = du_roll.roll_angle(held, template)
            rms = residuals(held, template, fit.angle)["rms_total"] if fit.angle is not None else None
            results[k] = {"rms_total": rms, "n_common": fit.n_common, "angle": fit.angle}
        estimable = [k for k, row in results.items() if row["rms_total"] is not None]
        by_shift[stage] = results
        best[stage] = min(estimable, key=lambda k: (results[k]["rms_total"], abs(k), k), default=None)
    return {"by_shift": by_shift, "best_shift": best}


def cell_counts(axes_by_embryo) -> dict:
    by_stage, first_reached = {}, {}
    for embryo, axes in axes_by_embryo.items():
        traj = axes.traj_df
        selected = select_eval_frames(traj)
        by_stage[embryo] = dict(zip(selected["stage_min"], selected["n_cells"], strict=True))
        frames = traj.groupby("frame").agg(count=("cell", "count"), t_min=("t_min", "first"))
        first_reached[embryo] = {}
        for threshold in COUNT_MILESTONES:
            times = frames.loc[frames["count"] >= threshold, "t_min"]
            first_reached[embryo][threshold] = float(times.iloc[0]) if len(times) else None
    others = [counts for embryo, counts in by_stage.items() if embryo != EMB05]
    return {
        "by_stage": by_stage,
        "emb05_minus_other_median": {
            stage: float(count - np.median([other[stage] for other in others]))
            for stage, count in by_stage[EMB05].items()
        },
        "first_reached_min": first_reached,
    }


def size_stats(axes_by_embryo) -> dict:
    result = {}
    for embryo, axes in axes_by_embryo.items():
        result[embryo] = {}
        for stage, cells in u._stage_positions(axes).items():
            xyz = np.asarray(list(cells.values()))
            stats = dict(zip(("std_ap", "std_lr", "std_dv"), xyz.std(axis=0), strict=True))
            stats["rms_transverse"] = _rms_total(xyz[:, 1:])
            result[embryo][stage] = stats
    return result


def leave_one_out_summary(run_dir: Path = REGISTERED_RUN) -> dict:
    by_embryo = {}
    for path in sorted(run_dir.glob("fold_*.json")):
        record = u.read_json(path)
        radii = record["r_s_centered_um"]
        fold = {}
        for unit in ("normalized", "um"):
            arm_values = {arm: [] for arm in u.ARMS}
            for row in record["rows"]:
                values = row["p3_local_by_stage"]
                arm_values[row["generator"]].extend(
                    value if unit == "normalized" else value * radii[stage]
                    for stage, value in values.items()
                )
            fold[unit] = {arm: float(np.mean(values)) for arm, values in arm_values.items()}
        by_embryo[record["embryo"]] = fold

    summary = {}
    for group, folds in (
        ("all", list(by_embryo.values())),
        ("without_emb05", [fold for embryo, fold in by_embryo.items() if embryo != EMB05]),
    ):
        if not folds:
            raise ValueError(f"No recorded folds for {group} in {run_dir}")
        summary[group] = {"n_embryos": len(folds)}
        for unit in ("normalized", "um"):
            control, corr = u.ARMS
            diffs = [fold[unit][corr] - fold[unit][control] for fold in folds]
            summary[group][unit] = {
                **{arm: float(np.mean([fold[unit][arm] for fold in folds])) for arm in u.ARMS},
                "mean_diff": float(np.mean(diffs)),
                "n_lower": sum(delta < 0 for delta in diffs),
            }
    return summary
