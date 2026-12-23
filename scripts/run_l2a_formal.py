#!/usr/bin/env python3
"""Run the fixed Round 2 L2a comparison on CShaper."""

import argparse
from collections import Counter
from datetime import datetime, timezone
from io import BytesIO
import json
from pathlib import Path
import subprocess
from time import perf_counter
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd
from scipy.ndimage import find_objects
from scipy.stats import spearmanr

from embryo4d.audit import seg_facts as facts
from embryo4d.audit.envelope import envelope_out_of_bounds
from embryo4d.config import find_repo_root, load_config
from embryo4d.geometry import power, power_formal as formal
from embryo4d.io.cshaper import (
    list_segcell_files, read_name_dictionary, read_segcell_labels, read_stat_csv,
)
from embryo4d.manifest import sha256_file

FORMAL_OUT = "runs/l2a_formal"
DEV_OUT = "runs/l2a_formal_dev"
DEV_FRAMES = "Sample04:26,Sample04:118"
COVERAGE_SHA256 = "4bff16e1086e52a9581d23bebe18b3cb3ac0017ca05867a6c6f74b3d9d262e67"
STAGES = facts.STAGES[1:-1]
FIXED = {
    "Sample04": (8, 18, 34, 63, 94, 117), "Sample05": (8, 23, 42, 70, 100, 124),
    "Sample06": (8, 26, 45, 71, 103, 124), "Sample07": (15, 31, 51, 81, 110, 133),
    "Sample08": (7, 21, 38, 68, 97, 121), "Sample09": (8, 22, 39, 69, 100, 126),
    "Sample10": (6, 24, 40, 70, 103, 123), "Sample11": (7, 25, 43, 74, 105, 126),
    "Sample12": (8, 23, 39, 70, 103, 123), "Sample13": (9, 19, 36, 66, 97, 120),
    "Sample14": (11, 22, 39, 68, 99, 122), "Sample15": (20, 33, 53, 81, 113, 135),
    "Sample16": (6, 21, 42, 73, 105, 136), "Sample17": (8, 21, 42, 74, 106, 124),
    "Sample18": (7, 22, 39, 70, 103, 122), "Sample19": (8, 21, 39, 69, 101, 122),
    "Sample20": (8, 26, 45, 74, 107, 135),
}
FINE = {("Sample04", 94), ("Sample11", 126)}
DEVELOPMENT_FINE = {("Sample04", 118)}
DOMAINS = ("A0", "A1", "B")
THRESHOLDS = (.25, 1., 4.)
SOLVER = dict(tol=.02, max_iter=300, damping=.5)

ID = ["embryo", "frame", "stage"]
CONTEXT = ["n_nuc", "n_common", "n_dropped", "n_absent_common", "excluded_fg_frac",
           "excluded_sampled_fg_frac"]
KEY = ID + CONTEXT
SITE_KEY = KEY + ["stride"]
RESULT_KEY = SITE_KEY + ["domain", "condition", "converged"]
SCORES = list(formal.pair_set_scores(set(), set()))
SCALARS = ["volume_um3", "area_um2", "psi"]
CELL_QUANTILES = ["dice", "psi_abs_err", "vol_rel_err"]
FRAME_METRICS = [f"{metric}_{stat}" for metric in CELL_QUANTILES for stat in ("med", "p10")] + [
    "f1", "n_empty_pred", "n_site_outside_pred", "n_psi_missing_pred", "n_sites_outside_t0",
]
COLUMNS = {
    "frames": RESULT_KEY + ["status", "error", "iterations", "max_rel_err", "domain_points",
                            "scale", "n_sites", "metrics_complete", "seconds", *FRAME_METRICS],
    "cells": RESULT_KEY + ["label", "cell", "dice", "vol_rel_err", "site_outside", "empty",
                          *(f"{kind}_{name}" for kind in ("true", "pred") for name in SCALARS),
                          "psi_abs_err"],
    "contacts": RESULT_KEY + ["line", "threshold_um2", *SCORES, "n_pred_stat_zero",
                             "n_pred_stat_nan", "n_pred_stat_absent", "n_pred_stat_subthreshold",
                             "spearman", "n_spearman"],
    "contact_pairs": RESULT_KEY + ["cell1", "cell2", "stat_state", "stat_area_um2", "adj18",
                                   "links", "pred_area_um2"],
    "stat_vs_adj18": SITE_KEY + SCORES,
    "shape_reference": RESULT_KEY + ["label", "cell", "n_other", "psi_reference", "psi_abs_err",
                                     "comparison_valid"],
    "contact_reference": KEY + ["group", "n_other_total", "n_valid", "n_common_intersection_med",
                                 "n_nuc_diff_med", "j_pred_med", "j_emb_med", "n_pred_all_c",
                                 "n_true_all_c", "n_shared_all_c", "j_pred_all_c", "f1_all_c",
                                 "other_details"],
    "lag": RESULT_KEY + ["mother", "mother_label", "mother_points", "daughter1", "daughter2",
                         "dice", "reason"],
    "volume": KEY + ["foreground_points", "between_points", "ellipsoid_points", "foreground_over_t0",
                     "between_over_t0", "sum_over_t0", "scale_a1", "scale_b"],
    "stride": KEY + ["fine_converged", "coarse_converged", "n_common_both", "n_absent_coarse",
                     "n_absent_fine", "coarse_dice_med", "fine_dice_med", "n_coarse_only",
                     "n_fine_only", "n_shared", "area_fine_over_coarse_med"],
    "sites_dropped": SITE_KEY + ["cell"],
    "sites_absent": SITE_KEY + ["label", "cell", "mother", "is_common", "reason"],
    "paired": KEY + ["stride", "domain", *(f"{metric}_{letter}"
                                          for letter in power.CONTRASTS for metric in ("dice", "f1"))],
}


def parse_run(argv, root):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=FORMAL_OUT, choices=(FORMAL_OUT, DEV_OUT))
    parser.add_argument("--frames")
    args = parser.parse_args(argv)
    development = args.out == DEV_OUT
    if development and args.frames != DEV_FRAMES:
        parser.error(f"开发模式只接受 --frames {DEV_FRAMES}")
    if not development and args.frames is not None:
        parser.error("正式模式不接受 --frames")
    out = root / args.out
    if out.exists() or out.is_symlink():
        parser.error(f"输出目录已存在 {out}")
    return out, development


def validate_coverage(path):
    actual = sha256_file(path)
    if actual != COVERAGE_SHA256:
        raise SystemExit(f"coverage.csv SHA-256 不符 {actual}")
    rows = pd.read_csv(path)
    for embryo, frames in FIXED.items():
        for stage, expected in zip(STAGES, frames, strict=True):
            group = rows.loc[(rows.embryo == embryo) & (rows.stage == stage)]
            actual_frame = facts.middle_frames(group)["mid_pass_frame"] if len(group) else None
            if actual_frame != expected:
                raise SystemExit(f"帧表不符 {embryo} {stage} ({actual_frame} != {expected})")
    return actual


def read_positions(path, requested):
    # Scan the table in chunks and retain positions only for the authorized frames.
    columns = ["embryo", "frame", "cell", "ap", "lr", "dv"]
    wanted = pd.MultiIndex.from_tuples([(e, f) for e, frames in requested.items() for f in frames])
    positions = {}
    for chunk in pd.read_csv(path, usecols=columns, chunksize=20_000):
        selected = chunk.loc[pd.MultiIndex.from_frame(chunk[["embryo", "frame"]]).isin(wanted), columns]
        for embryo, frame, cell, *xyz in selected.itertuples(index=False, name=None):
            table = positions.setdefault((embryo, frame), {})
            table[cell] = np.full(3, np.nan) if cell in table else np.array(xyz)
    return positions


def labeled_shapes(grid, labels, spacing):
    # Tight crops with the required one-voxel padding yield the same scalar measurements.
    boxes = find_objects(grid)
    out = {}
    for label in labels:
        crop = boxes[label - 1] if label <= len(boxes) else None
        out[label] = (
            formal.shape_scalars(grid[crop] == label, spacing) if crop is not None else (0., 0., np.nan)
        )
    return out


def quantiles(values):
    return values.median(), values.quantile(.1)


def named_edges(adjacency, names):
    return {tuple(sorted((names[a], names[b]))) for a, b in adjacency if a in names and b in names}


def stat_state(pair, stat):
    if pair not in stat:
        return "absent"
    if np.isnan(stat[pair]):
        return "nan"
    return "zero" if stat[pair] == 0 else "positive"


def contact_metrics(key, stat, adj18, predicted):
    positive = {pair for pair, area in stat.items() if area > 0}
    lines = [("a", None), *(("b", t) for t in THRESHOLDS), ("pred_vs_adj18", None)]
    if predicted is None:
        rows = [dict(**key, line=line, threshold_um2=threshold) for line, threshold in lines]
        pairs = [dict(**key, cell1=pair[0], cell2=pair[1], stat_state=stat_state(pair, stat),
                      stat_area_um2=stat.get(pair, np.nan), adj18=pair in adj18, links=np.nan,
                      pred_area_um2=np.nan)
                 for pair in sorted(positive | adj18)]
        return rows, pairs
    prediction = set(predicted)
    shared = sorted(positive & prediction)
    obs = [stat[pair] for pair in shared]
    est = [predicted[pair][1] for pair in shared]
    rho = (float(spearmanr(obs, est).statistic)
           if len(shared) >= 3 and np.ptp(obs) > 0 and np.ptp(est) > 0 else np.nan)
    rows = []
    for line, threshold in lines:
        true, pred = positive, prediction
        if line == "b":
            true = {pair for pair, area in stat.items() if area >= threshold}
            pred = {pair for pair, (_, area) in predicted.items() if area >= threshold}
        if line == "pred_vs_adj18":
            true = adj18
        extras = Counter(stat_state(pair, stat) for pair in pred - true)
        rows.append(dict(**key, line=line, threshold_um2=threshold,
                         **formal.pair_set_scores(true, pred),
                         n_pred_stat_zero=extras["zero"] if line != "pred_vs_adj18" else np.nan,
                         n_pred_stat_nan=extras["nan"] if line != "pred_vs_adj18" else np.nan,
                         n_pred_stat_absent=extras["absent"] if line != "pred_vs_adj18" else np.nan,
                         n_pred_stat_subthreshold=extras["positive"] if line == "b" else np.nan,
                         spearman=rho if line == "a" else np.nan,
                         n_spearman=len(shared) if line == "a" else np.nan))
    pairs = [
        dict(**key, cell1=pair[0], cell2=pair[1], stat_state=stat_state(pair, stat),
             stat_area_um2=stat.get(pair, np.nan), adj18=pair in adj18, links=predicted.get(pair, (0, 0.))[0],
             pred_area_um2=predicted.get(pair, (0, 0.))[1])
        for pair in sorted(positive | prediction | adj18)
    ]
    return rows, pairs


def cell_metrics(grid, pred, domain, labels, indices, spacing, truth_shapes):
    if domain == "B":
        cells = power.cell_metrics(grid, pred, labels, indices).reindex(
            columns=["label", "dice", "vol_rel_err", "site_outside", "empty"]
        )
    else:
        cells = formal.restricted_dice(grid, pred, labels, np.isin(grid, labels))
        actual = np.bincount(grid.ravel(), minlength=grid.max() + 1)[labels]
        estimated = np.bincount(pred.ravel(), minlength=grid.max() + 1)[labels]
        cells["vol_rel_err"] = abs(estimated - actual) / actual
        cells["empty"] = estimated == 0
        cells["site_outside"] = [site is None or pred[site] != label
                                 for label, site in zip(labels, indices, strict=True)]
    pred_shapes = labeled_shapes(pred, labels, spacing)
    for kind, shapes in [("true", truth_shapes), ("pred", pred_shapes)]:
        cells[[f"{kind}_{name}" for name in SCALARS]] = pd.DataFrame(
            [shapes[label] for label in labels], index=cells.index, columns=SCALARS
        )
    cells["psi_abs_err"] = (cells["pred_psi"] - cells["true_psi"]).abs()
    return cells


def frame_support(full_counts, grid, names, nuclei, centroids, daughters, base, stride):
    counts = np.bincount(grid.ravel(), minlength=max(full_counts, default=0) + 1)
    sampled = {label: int(counts[label]) for label in full_counts}
    covered = facts.coverage(full_counts, names, nuclei.keys(), daughters)
    problem = ""
    try:
        plan = formal.site_plan(sampled, names, nuclei, centroids, daughters, max(full_counts, default=0) + 1)
    except ValueError as exc:
        plan, problem = None, str(exc)
    common = [label for label, count in sampled.items() if count and names.get(label) in nuclei]
    common_names = {label: names[label] for label in common}
    dropped = (covered.metrics["n_nuc_only_other"] if plan is None else len(plan.dropped))
    key = dict(**base, stride=stride, n_nuc=len(nuclei), n_common=len(common),
               n_dropped=dropped, n_absent_common=covered.metrics["n_common"] - len(common),
               excluded_fg_frac=1 - facts.ratio(sum(full_counts[label] for label in common), sum(full_counts.values())),
               excluded_sampled_fg_frac=1 - facts.ratio(sum(sampled[label] for label in common), sum(sampled.values())))
    lag = {name: (label, sampled[label], sorted(daughters[name]))
           for label, name in names.items() if label in sampled and name not in nuclei and name in daughters
           and set(daughters[name]) <= nuclei.keys()}
    return key, plan, problem, common_names, lag


def lag_metrics(key, grid, pred, lag, plan, error):
    label_by_name = dict(zip(plan.cell_names, plan.labels, strict=True)) if plan else {}
    out = []
    for mother, (label, count, (a, b)) in sorted(lag.items()):
        dice, reason = np.nan, ""
        if count < 2:
            reason = "absent_after_stride"
        elif error:
            reason = "error"
        else:
            union = (pred == label_by_name[a]) | (pred == label_by_name[b])
            actual = grid == label
            dice = 2 * np.count_nonzero(union & actual) / (union.sum() + count)
        out.append(dict(**key, mother=mother, mother_label=label, mother_points=count,
                        daughter1=a, daughter2=b, dice=dice, reason=reason))
    return out


def solve_condition(points, grid, mask, domain, target, condition, plan, rotation, origin, spacing, ellipsoid):
    sites = np.asarray(plan.nuclear_sites if condition.startswith("nuc_") else plan.centroid_sites, dtype=float)
    if condition.endswith("_pow"):
        weights, assigned, diag = power.solve_weights(points, sites, target, spacing ** 3, **SOLVER)
    else:
        weights = np.zeros(len(sites))
        assigned = power.assign(points, sites, weights)
        residual = np.bincount(assigned, minlength=len(sites)) - target
        diag = dict(converged=True, iterations=1, max_rel_err=float(np.max(abs(residual) / target)))
    pred = np.zeros_like(grid)
    pred[mask] = plan.labels[assigned]
    indices = [formal.site_grid_index(site, rotation, origin, grid.shape, spacing)
               for site in sites[plan.is_common]]
    outside = int(envelope_out_of_bounds(sites, ellipsoid).sum()) if domain == "B" else np.nan
    return weights, pred, sites, indices, diag, outside


def measure_grid(raw, filled, stride, base, positions, names, daughters, stat, adj, transform, ellipsoid):
    rotation = np.asarray(transform["rotation_seg_to_body"])
    origin = np.asarray(transform["origin_um"])
    spacing = .25 * stride
    grid = raw[::stride, ::stride, ::stride]
    full = np.bincount(raw.ravel())
    full_counts = {int(i): int(full[i]) for i in np.flatnonzero(full[1:]) + 1}
    key, plan, problem, common, lag = frame_support(full_counts, grid, names, *positions, daughters, base, stride)
    batch = {name: [] for name in COLUMNS}
    solved = {}
    a1 = filled[::stride, ::stride, ::stride]
    score_labels = list(common)
    truth_shapes = labeled_shapes(grid, score_labels, spacing)
    stat_values = stat.named_pairs(base["frame"], set(common.values()))
    stat_positive = {pair for pair, v in stat_values.items() if v > 0}
    adj18 = named_edges(adj, common)
    if stride == 2:
        if plan:
            batch["sites_dropped"] = [dict(**key, cell=cell) for cell in plan.dropped]
        batch["stat_vs_adj18"].append(dict(**key, **formal.pair_set_scores(stat_positive, adj18)))
        a0 = grid > 0
        lattice = np.indices(grid.shape, dtype=np.int32).reshape(3, -1).T
        body = formal.grid_points_body(lattice, rotation, origin, spacing)
        b = (~envelope_out_of_bounds(body, ellipsoid)).reshape(grid.shape)
        del lattice, body
        masks = dict(A0=a0, A1=a1, B=b)
        fg, both, t0 = (int(m.sum()) for m in masks.values())
        between = both - fg
        batch["volume"].append(dict(
            **key, foreground_points=fg, between_points=between, ellipsoid_points=t0,
            foreground_over_t0=facts.ratio(fg, t0), between_over_t0=facts.ratio(between, t0),
            sum_over_t0=facts.ratio(both, t0), scale_a1=facts.ratio(both, fg), scale_b=facts.ratio(t0, fg),
        ))
    else:
        masks = {"A1": a1}
    if plan:
        batch["sites_absent"] = [dict(**key, **row) for row in plan.absent]
    for domain, mask in masks.items():
        points = formal.grid_points_body(np.argwhere(mask), rotation, origin, spacing)
        total = len(points)
        error = problem
        target, scale = None, np.nan
        if not error:
            try:
                target = plan.targets if domain == "A0" else formal.scaled_targets(plan.targets, total)
                scale = 1. if domain == "A0" else facts.ratio(total, int(plan.targets.sum()))
            except ValueError as exc:
                error = str(exc)
        for condition in (power.CONDITIONS if stride == 2 else ("nuc_pow",)):
            start = perf_counter()
            identity = dict(**key, domain=domain, condition=condition)
            condition_error = error
            diag = dict(converged=False, iterations=0, max_rel_err=np.nan)
            stats = dict.fromkeys(FRAME_METRICS, np.nan)
            pred = None
            if not condition_error:
                try:
                    weights, pred, sites, indices, diag, outside = solve_condition(
                        points, grid, mask, domain, target, condition, plan, rotation, origin, spacing, ellipsoid
                    )
                except ValueError as exc:
                    condition_error = str(exc)
            result = dict(**identity, converged=diag["converged"])
            predicted = None
            if not condition_error:
                cells = cell_metrics(grid, pred, domain, score_labels, indices, spacing, truth_shapes)
                cells["cell"] = cells.label.map(common)
                if condition.endswith("_pow"):
                    cells["vol_rel_err"] = np.nan
                batch["cells"].extend(cells.assign(**result).to_dict("records"))
                for metric in CELL_QUANTILES:
                    stats[f"{metric}_med"], stats[f"{metric}_p10"] = quantiles(cells[metric])
                pairs = formal.planar_contact_areas(
                    pred, dict(zip(plan.labels, sites, strict=True)), rotation, score_labels, spacing
                )
                predicted = {tuple(sorted((common[a], common[b]))): v for (a, b), v in pairs.items()}
                stats.update(n_empty_pred=int(cells["empty"].sum()),
                             n_site_outside_pred=int(cells["site_outside"].sum()),
                             n_psi_missing_pred=int(cells.pred_psi.isna().sum()), n_sites_outside_t0=outside)
                solved[domain, condition] = dict(
                    cells=cells.set_index("cell")["dice"].to_dict(), predicted=predicted,
                    weights=weights, labels=plan.labels, names=np.array(plan.cell_names), targets=target,
                    converged=diag["converged"],
                )
            contacts, pair_rows = contact_metrics(result, stat_values, adj18, predicted)
            batch["contacts"].extend(contacts)
            batch["contact_pairs"].extend(pair_rows)
            stats["f1"] = contacts[0].get("f1", np.nan)
            if domain in ("A0", "A1") and stride == 2:
                batch["lag"].extend(lag_metrics(result, grid, pred, lag, plan, condition_error))
            status = "error" if condition_error else ("ok" if diag["converged"] else "nonconverged")
            batch["frames"].append(dict(
                **identity, **diag, **stats, error=condition_error, status=status, domain_points=total, scale=scale,
                n_sites=len(plan.labels) if plan else np.nan, metrics_complete=not condition_error,
                seconds=perf_counter() - start,
            ))
    return batch, solved, dict(key=key, common=set(common.values()), stat=stat_positive,
                               psi={name: truth_shapes[label][2] for label, name in common.items()})


def pair_conditions(cells, frames):
    columns = [col for col in KEY if col in frames]
    pairs = []
    for domain, group in frames.loc[frames.stride == 2].groupby("domain", sort=False):
        subset = cells.loc[(cells.stride == 2) & (cells.domain == domain)]
        values = power.paired_differences(subset, group)
        keys = group[columns].drop_duplicates(["embryo", "frame"])
        pairs.append(values.merge(keys, on=["embryo", "frame"], validate="one_to_one").assign(domain=domain, stride=2))
    return pd.concat(pairs, ignore_index=True) if pairs else pd.DataFrame(columns=COLUMNS["paired"])


def reference_shapes(cells, references):
    lookup = {}
    for (embryo, _), data in references.items():
        for cell, psi in data["psi"].items():
            lookup.setdefault((data["key"]["stage"], cell), {})[embryo] = psi
    rows = []
    for row in cells.loc[(cells.domain == "A0") & (cells.stride == 2)].to_dict("records"):
        others = [p for e, p in lookup.get((row["stage"], row["cell"]), {}).items()
                  if e != row["embryo"] and np.isfinite(p)]
        psi_ref = np.median(np.abs(np.asarray(others) - row["true_psi"])) if len(others) >= 3 else np.nan
        rows.append(dict(
            **{name: row[name] for name in RESULT_KEY}, label=row["label"], cell=row["cell"],
            n_other=len(others), psi_reference=psi_ref, psi_abs_err=row["psi_abs_err"],
            comparison_valid=bool(row["converged"] and np.isfinite(psi_ref) and np.isfinite(row["psi_abs_err"])),
        ))
    return rows


def reference_contacts(references, frame_key):
    rows = []
    embryo, _ = frame_key
    data = references[frame_key]
    key = data["key"]
    predicted = data["predicted"]
    peers = [
        (abs(key["n_nuc"] - other["key"]["n_nuc"]), e, other)
        for (e, _), other in references.items() if e != embryo and other["key"]["stage"] == key["stage"]
    ]
    details = []
    for diff, e, other in sorted(peers):
        common = data["common"] & other["common"]
        true = limit_pairs(data["stat"], common)
        j_emb = formal.pair_set_scores(true, limit_pairs(other["stat"], common))["jaccard"]
        j_pred = (np.nan if predicted is None
                  else formal.pair_set_scores(true, limit_pairs(predicted, common))["jaccard"])
        details.append(dict(embryo=e, n_nuc_diff=diff, n_common_intersection=len(common),
                            j_pred=float(j_pred) if np.isfinite(j_pred) else None,
                            j_emb=float(j_emb) if np.isfinite(j_emb) else None))
    all_c = (dict.fromkeys(SCORES, np.nan) if predicted is None
             else formal.pair_set_scores(data["stat"], set(predicted)))
    for group, candidates in (("all_16", details), ("closest_3", details[:3])):
        valid = [item for item in candidates if item["j_pred"] is not None and item["j_emb"] is not None]
        med = {name + "_med": np.median([item[name] for item in valid]) if valid else np.nan
               for name in ("n_common_intersection", "n_nuc_diff", "j_pred", "j_emb")}
        rows.append(dict(
            **key, group=group, n_other_total=len(candidates), n_valid=len(valid), **med,
            **{f"{name}_all_c": all_c[name] for name in ("n_pred", "n_true", "n_shared", "f1")},
            j_pred_all_c=all_c["jaccard"], other_details=json.dumps(candidates, ensure_ascii=False),
        ))
    return rows


def limit_pairs(pairs, common):
    return {pair for pair in pairs if pair[0] in common and pair[1] in common}


def stride_metrics(key, fine_truth, coarse, fine):
    base, refined = coarse.get(("A1", "nuc_pow"), {}), fine.get(("A1", "nuc_pow"), {})
    c_ok, f_ok = base.get("converged", False), refined.get("converged", False)
    common = key["common"] & fine_truth["common"]
    c_dice = f_dice = n_coarse = n_fine = n_shared = area = np.nan
    if c_ok and f_ok:
        c_dice = np.median([base["cells"][name] for name in common]) if common else np.nan
        f_dice = np.median([refined["cells"][name] for name in common]) if common else np.nan
        c_pairs, f_pairs = (limit_pairs(result["predicted"], common) for result in (base, refined))
        shared = c_pairs & f_pairs
        n_coarse, n_fine, n_shared = len(c_pairs - f_pairs), len(f_pairs - c_pairs), len(shared)
        area = (np.median([refined["predicted"][pair][1] / base["predicted"][pair][1] for pair in shared])
                if shared else np.nan)
    return dict(**key["key"], coarse_converged=c_ok, fine_converged=f_ok, n_common_both=len(common),
                n_absent_coarse=key["key"]["n_absent_common"], n_absent_fine=fine_truth["key"]["n_absent_common"],
                coarse_dice_med=c_dice, fine_dice_med=f_dice, n_coarse_only=n_coarse,
                n_fine_only=n_fine, n_shared=n_shared, area_fine_over_coarse_med=area)


def iqr(values, total=None):
    numbers = values.dropna()
    total = len(values) if total is None else total
    if numbers.empty:
        return f"NA (0/{total})"
    lo, med, hi = numbers.quantile([.25, .5, .75])
    return f"{med:.6g} [{lo:.6g}, {hi:.6g}] ({len(numbers)}/{total})"


def grouped_stages(data, factors):
    for label, subset in (("全部", data), ("有丢弃核", data.loc[data.n_dropped > 0]),
                          ("无丢弃核", data.loc[data.n_dropped == 0])):
        for indices, rows in subset.groupby(["stage", *factors], sort=False, dropna=False):
            yield dict(zip(["stage", *factors], indices, strict=True), group=label), rows


def stage_conditions(frames, metrics):
    rows = []
    coarse = frames.loc[frames.stride == 2]
    for key, group in grouped_stages(coarse, ["domain", "condition"]):
        valid = group.loc[group.converged]
        rows.append(dict(
            **key, **{metric: iqr(valid[metric], len(group)) for metric in metrics},
            **{name: iqr(group[name]) for name in ("excluded_fg_frac", "n_common", "n_dropped") if name in group},
            n_errors=int((group.status == "error").sum()) if "status" in group else len(group) - len(valid),
            n_nonconverged=int((group.status == "nonconverged").sum()) if "status" in group else 0,
        ))
    return pd.DataFrame(rows)


def stage_values(data, factors, metrics, eligible=None):
    rows = []
    for key, group in grouped_stages(data, factors):
        valid = group if eligible is None else group.loc[group[eligible]]
        rows.append(dict(**key, **{name: iqr(valid[name], len(group)) for name in metrics},
                         **{name: iqr(group[name]) for name in ("excluded_fg_frac", "n_common", "n_dropped")}))
    return pd.DataFrame(rows)


def stage_contact_reference(data, metrics):
    return stage_values(data.rename(columns={"group": "reference_group"}), ["reference_group"], metrics)


def stage_pairs(paired):
    rows = []
    for key, group in grouped_stages(paired, ["domain"]):
        for contrast in power.CONTRASTS:
            for metric in ("dice", "f1"):
                values = group[f"{metric}_{contrast}"]
                rows.append(dict(**key, contrast=contrast, metric=metric, difference=iqr(values),
                                 positive=f"{(values > 0).sum()}/{values.notna().sum()}",
                                 failures=int(values.isna().sum())))
    return pd.DataFrame(rows)


def markdown(data):
    if data.empty:
        return "0 行。"

    def fmt(value):
        if pd.isna(value):
            return "NA"
        return f"{value:.6g}" if isinstance(value, float) else str(value).replace("|", r"\|")

    rows = [data.columns, ["---"] * len(data.columns), *data.itertuples(index=False, name=None)]
    return "\n".join("| " + " | ".join(map(fmt, row)) + " |" for row in rows)


def render_summary(frames, paired, volume, contacts, stat_vs, shape_ref, contact_ref, stride):
    stage = stage_conditions(frames, FRAME_METRICS)
    lead = stage.loc[(stage.domain == "A0") & (stage.condition == "nuc_pow"),
                     ["stage", "group", "dice_med", "dice_p10", "f1", "excluded_fg_frac", "n_common", "n_dropped"]]
    status = frames.loc[~frames.converged, RESULT_KEY + ["status", "iterations", "max_rel_err", "error"]]
    stage_volume = stage_values(volume, [], ["foreground_points", "between_points", "ellipsoid_points",
                                             "foreground_over_t0", "between_over_t0", "sum_over_t0",
                                             "scale_a1", "scale_b"])
    stage_contact = stage_values(
        contacts.loc[contacts.stride == 2], ["domain", "condition", "line", "threshold_um2"],
        [*SCORES, "n_pred_stat_zero", "n_pred_stat_nan", "n_pred_stat_absent", "n_pred_stat_subthreshold",
         "spearman", "n_spearman"], "converged",
    )
    # Each frame's two sphericity summaries use the exact same matched cells.
    shape_keys = RESULT_KEY
    shape_rows = []
    for keys, group in shape_ref.groupby(shape_keys, sort=False, dropna=False):
        matched = group.loc[group.comparison_valid]
        shape_rows.append(dict(
            zip(shape_keys, keys, strict=True), n_matched=len(matched),
            n_missing_reference=int(group.psi_reference.isna().sum()),
            psi_prediction_med=matched.psi_abs_err.median(), psi_prediction_p10=matched.psi_abs_err.quantile(.1),
            psi_reference_med=matched.psi_reference.median(), psi_reference_p10=matched.psi_reference.quantile(.1),
        ))
    shape_frame = pd.DataFrame(
        shape_rows, columns=[*shape_keys, "n_matched", "n_missing_reference",
                             "psi_prediction_med", "psi_prediction_p10", "psi_reference_med", "psi_reference_p10"]
    )
    shape_frame = frames.loc[(frames.domain == "A0") & (frames.stride == 2), shape_keys].merge(
        shape_frame, on=shape_keys, how="left", validate="one_to_one"
    )
    shape_stage = stage_values(shape_frame, ["condition"], list(shape_frame.columns[len(shape_keys):]), "converged")
    contact_stage_ref = stage_contact_reference(
        contact_ref, ["n_valid", "n_common_intersection_med", "n_nuc_diff_med", "j_pred_med", "j_emb_med"]
    )
    return "\n\n".join([
        "# CShaper L2a 形状比较",
        "## A0 nuc_pow · Dice 与线 a F1", markdown(lead),
        "## 域与输入",
        "| 域 | 核位置 | 每个细胞的体积 | 胚胎外轮廓 | 细胞之间 0 层的位置 | 形状中心 |\n"
        "| --- | --- | --- | --- | --- | --- |\n"
        "| A0 | 是 | `*_pow` 用 | 是 | 是（域的边界） | `cen_*` 用 |\n"
        "| A1 | 是 | `*_pow` 用（按倍数放大） | 是 | 部分（域由标号关系生成） | `cen_*` 用 |\n"
        "| B | 是 | `*_pow` 用（只用比例） | 本胚 t0 椭球 | 否 | `cen_*` 用 |",
        "### cen_vor、cen_pow · 位点取自分割，不是预测",
        "### B · 给定本胚 t0 壳和体积比例的强制铺满",
        "A0、A1 的 Dice 只计评分掩码内的预测点。A1 增加的夹层点缺少真值，域与目标体积同时改变。"
        "B 的 Dice 计入评分细胞在椭球外的真值以及预测的全部占据点。A 与 B 的评分范围不同。",
        "各表显示阶段内的中位数 [Q1, Q3]（有效数/总数）。帧内按细胞取中位数和第 10 百分位。",
        "## 形状和诊断", markdown(stage),
        "## 逐域配对",
        "Dice 先算同帧同细胞的有符号差，再取帧中位数。D 在取中位数前计算。F1 使用帧级线 a F1 的加减。",
        markdown(stage_pairs(paired)),
        "## 接触集合与面积附表",
        "面积使用格点连线数及位点方向修正。Spearman 只在线 a 的交集上计算，至少需要 3 对与两组非恒定面积。",
        markdown(stage_contact),
        "## 接触表正值对与原分辨率 adj18", markdown(stage_values(stat_vs, [], SCORES)),
        "## 球形度胚间参照 · A0",
        "预测误差与胚间差的帧内分位数使用同一批细胞。胚间差不是预测误差的下限。A1 的预测占据含夹层，真值只含标号。",
        markdown(shape_stage),
        "## 接触的胚间参照 · A0 nuc_pow",
        "两项 Jaccard 使用相同的交集细胞和有效同阶段他胚。匹配后仍存在发育进度差。",
        markdown(contact_stage_ref),
        "## 入选帧的体积账", markdown(stage_volume),
        "## 步长敏感性 · A1 nuc_pow", markdown(stride.drop(columns=["n_nuc", "excluded_sampled_fg_frac"])),
        "## 滞后母细胞旁表",
        "`lag.csv` 按整个域计算两个子位点并集对母标号的 Dice。子细胞的形状没有被观测到。",
        "## 参数错误与未收敛", markdown(status),
    ]) + "\n"


def write_batch(out, batch):
    for name, rows in batch.items():
        if len(rows):
            pd.DataFrame(rows, columns=COLUMNS[name]).to_csv(out / f"{name}.csv", mode="a", header=False,
                                                           index=False, na_rep="NA")


def write_weights(archive, solved, embryo, frame, stride):
    for (domain, condition), result in solved.items():
        prefix = f"{embryo}_{frame:03d}_{domain}_{condition}_s{stride}"
        for field in ("weights", "labels", "names", "targets"):
            buffer = BytesIO()
            np.save(buffer, result[field], allow_pickle=False)
            archive.writestr(f"{prefix}_{field}.npy", buffer.getvalue())
    archive.fp.flush()


def main():
    root = find_repo_root()
    out, development = parse_run(None, root)
    started = datetime.now(timezone.utc).isoformat()
    start_time = perf_counter()
    coverage_hash = None if development else validate_coverage(root / "runs/r2_facts/coverage.csv")
    cfg = load_config()
    if cfg.seg_voxel_um != .25:
        raise ValueError("Expected 0.25 µm input voxels")
    requested = {"Sample04": (26, 118)} if development else FIXED
    fine_frames = DEVELOPMENT_FINE if development else FINE
    out.mkdir(exist_ok=False)
    for name, columns in COLUMNS.items():
        pd.DataFrame(columns=columns).to_csv(out / f"{name}.csv", index=False)
    names = read_name_dictionary(cfg.dataset_g_dir / "name_dictionary.csv")
    derived = cfg.derived_dir
    trajectories = read_positions(derived / "trajectories.csv", requested)
    centroids = read_positions(derived / "seg_centroids.csv", requested)
    events = pd.read_csv(derived / "events.csv", usecols=["embryo", "mother", "daughter_1", "daughter_2"])
    coarse_times, fine_times, completion, references = {}, {}, {}, {}
    with ZipFile(out / "weights.npz", mode="x", compression=ZIP_DEFLATED) as archive:
        for embryo, frames in requested.items():
            paths = list_segcell_files(cfg.dataset_g_dir, embryo)
            transform = json.loads((derived / "transforms" / f"{embryo}.json").read_text())
            ellipsoid = json.loads((derived / "m1/embryo_envelope" / f"{embryo}.json").read_text())["t0"]
            stat_table = read_stat_csv(cfg.dataset_g_dir / embryo / f"{embryo}_Stat.csv")
            stat = facts.StatPairs(stat_table[["cell1", "cell2", *(str(frame) for frame in frames)]])
            del stat_table
            daughters = {a: (b, c) for a, b, c in events.loc[events.embryo == embryo,
                         ["mother", "daughter_1", "daughter_2"]].itertuples(index=False, name=None)}
            for frame_index, frame in enumerate(frames):
                start = perf_counter()
                key = (embryo, frame)
                nuclei = trajectories[key]
                base = dict(embryo=embryo, frame=frame, stage=facts.stage(len(nuclei)))
                if not development and base["stage"] != STAGES[frame_index]:
                    raise ValueError(f"Unexpected stage for {embryo}:{frame}")
                raw = read_segcell_labels(paths[frame])
                filled = formal.filled_domain(raw)
                adj = facts.neighbor_pairs(raw)["adj18"]
                args = (base, (nuclei, centroids.get(key, {})), names, daughters, stat, adj, transform, ellipsoid)
                batch, coarse, truth = measure_grid(raw, filled, 2, *args)
                a0 = coarse.get(("A0", "nuc_pow"), {})
                truth["predicted"] = a0.get("predicted") if a0.get("converged") else None
                references[key] = truth
                frames_df = pd.DataFrame(batch["frames"], columns=COLUMNS["frames"])
                cells_df = pd.DataFrame(batch["cells"], columns=COLUMNS["cells"])
                batch["paired"] = pair_conditions(cells_df, frames_df)
                write_batch(out, batch)
                write_weights(archive, coarse, embryo, frame, 2)
                label = f"{embryo}:{frame}"
                coarse_times[label] = perf_counter() - start
                counts = frames_df.status.value_counts()
                completion[label] = dict(rows=len(frames_df), measured=int(frames_df.metrics_complete.sum()),
                                         status={status: int(n) for status, n in counts.items()})
                print(f"{label} stride=2 {coarse_times[label]:.3f}s {completion[label]}", flush=True)
                if key in fine_frames:
                    start = perf_counter()
                    batch, fine, fine_truth = measure_grid(raw, filled, 1, *args)
                    batch["stride"].append(stride_metrics(truth, fine_truth, coarse, fine))
                    write_batch(out, batch)
                    write_weights(archive, fine, embryo, frame, 1)
                    fine_times[label] = perf_counter() - start
                    row = batch["frames"][0]
                    completion[label]["fine_status"] = row["status"]
                    completion[label]["fine_measured"] = row["metrics_complete"]
                    print(f"{label} stride=1 {fine_times[label]:.3f}s {row['status']}", flush=True)
    finalize = perf_counter()
    cells = pd.read_csv(out / "cells.csv")
    for (embryo, frame), frame_cells in cells.groupby(["embryo", "frame"], sort=False):
        start = perf_counter()
        write_batch(out, {"shape_reference": reference_shapes(frame_cells, references),
                          "contact_reference": reference_contacts(references, (embryo, frame))})
        coarse_times[f"{embryo}:{frame}"] += perf_counter() - start
    for key in references.keys() - set(zip(cells.embryo, cells.frame)):
        start = perf_counter()
        write_batch(out, {"contact_reference": reference_contacts(references, key)})
        coarse_times[f"{key[0]}:{key[1]}"] += perf_counter() - start
    for_summary = ["frames", "paired", "volume", "contacts", "stat_vs_adj18", "shape_reference",
                   "contact_reference", "stride"]
    summary = render_summary(*(pd.read_csv(out / f"{name}.csv") for name in for_summary))
    (out / "summary.md").write_text(summary, encoding="utf-8")
    finalization_seconds = perf_counter() - finalize
    estimate = None
    if development:
        last = completion["Sample04:118"]
        if last["measured"] == last["rows"] == 12 and last.get("fine_measured"):
            estimate = 102 * coarse_times["Sample04:118"] + 2 * fine_times["Sample04:118"]
    code_paths = [
        "scripts/run_l2a_formal.py", "src/embryo4d/geometry/power_formal.py", "tests/test_power_formal.py",
        "src/embryo4d/geometry/power.py", "src/embryo4d/audit/seg_facts.py",
        "src/embryo4d/audit/envelope.py", "src/embryo4d/io/cshaper.py",
        "scripts/run_l2a_trial.py", "scripts/run_r2_facts.py",
    ]
    manifest = dict(
        code_sha256={path: sha256_file(root / path) for path in code_paths},
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip(),
        coverage_sha256=coverage_hash, started_at=started, finished_at=datetime.now(timezone.utc).isoformat(),
        development=development, requested=requested, coarse_seconds=coarse_times, fine_seconds=fine_times,
        finalization_seconds=finalization_seconds, elapsed_seconds=perf_counter() - start_time,
        estimated_formal_seconds=estimate, completion=completion,
    )
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    if development:
        print(f"estimated_formal_seconds={estimate}", flush=True)


if __name__ == "__main__":
    main()
