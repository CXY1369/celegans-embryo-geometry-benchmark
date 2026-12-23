#!/usr/bin/env python3
"""Fit and evaluate the M2 level-1 single-step division operators."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from embryo4d.baselines.l2 import L2Generator, _positive_daughter_is_d1, sample_vmf_3d
from embryo4d.config import load_config
from embryo4d.eval.constants import make_sample_seeds
from embryo4d.eval.anonymize import FIXED_IDENTITY_DIVISIONS
from embryo4d.eval.harness_m2 import (
    build_inner_split,
    build_unit_train_tables,
    dump_json,
    load_harness_data,
)
from embryo4d.manifest import create_run_dir, get_git_info, hash_paths, write_manifest
from embryo4d.models.division import (
    DivisionOperator,
    division_log_prob_parts,
    fixed_identity_mask,
    make_division_batch,
)
from embryo4d.models.features import GROUPS, build_frames_and_samples, build_training_set, encode_frame


SIGMA_AUG_UM = 0.5
EVAL_SAMPLES = 32


def _mean_log_prob_parts(net, group: str, train, sample_idx: np.ndarray) -> dict[str, float]:
    sums = {key: 0.0 for key in ("delta", "log_s", "u", "total")}
    count = 0
    for start in range(0, len(sample_idx), 256):
        idx = sample_idx[start:start + 256]
        tf, mother_rows, delta, log_s, u = make_division_batch(
            train, idx, group, 0.0, np.random.default_rng(0)
        )
        parts = division_log_prob_parts(
            net(tf, mother_rows),
            delta,
            log_s,
            u,
            symmetric=torch.as_tensor(
                GROUPS[group].symmetric & ~fixed_identity_mask(train, idx, group),
                dtype=torch.bool,
            ),
        )
        for key in sums:
            sums[key] += float(parts[key].sum())
        count += len(idx)
    if count <= 0:
        raise RuntimeError(f"no division samples available for {group}")
    return {key: -value / count for key, value in sums.items()}


def _calibration(net, group: str, train, sample_idx: np.ndarray) -> dict[str, Any]:
    z_delta: list[np.ndarray] = []
    z_log_s: list[np.ndarray] = []
    sig_delta: list[np.ndarray] = []
    sig_log_s: list[np.ndarray] = []
    kappas: list[np.ndarray] = []
    alignments: list[np.ndarray] = []
    fixed_rows: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(sample_idx), 256):
            idx = sample_idx[start:start + 256]
            tf, mother_rows, delta, log_s, u = make_division_batch(
                train, idx, group, 0.0, np.random.default_rng(0)
            )
            params = net(tf, mother_rows)
            sigma_delta_t = torch.exp(0.5 * params.delta_logvar)
            sigma_log_s_t = torch.exp(0.5 * params.logs_logvar)
            z_delta.append(((delta - params.delta_mu) / sigma_delta_t).cpu().numpy())
            z_log_s.append(((log_s - params.logs_mu) / sigma_log_s_t).cpu().numpy())
            sig_delta.append(sigma_delta_t.cpu().numpy())
            sig_log_s.append(sigma_log_s_t.cpu().numpy())
            kappas.append(params.kappa.cpu().numpy())
            alignments.append((params.mu * u).sum(dim=-1).cpu().numpy())
            fixed_rows.append(fixed_identity_mask(train, idx, group))
    z_delta_arr = np.concatenate(z_delta)
    z_log_s_arr = np.concatenate(z_log_s)
    kappa_arr = np.concatenate(kappas)
    alignment_arr = np.concatenate(alignments)
    fixed_arr = np.concatenate(fixed_rows)
    kappa_median = float(np.median(kappa_arr))
    return {
        "z_delta_std": np.std(z_delta_arr, axis=0, ddof=0).tolist(),
        "z_log_s_std": float(np.std(z_log_s_arr, ddof=0)),
        "sigma_delta_median": np.median(np.concatenate(sig_delta), axis=0).tolist(),
        "sigma_log_s_median": float(np.median(np.concatenate(sig_log_s))),
        "kappa_median": kappa_median,
        "mean_u_dot_mu": float(
            np.mean(
                np.where(fixed_arr, alignment_arr, np.abs(alignment_arr))
                if GROUPS[group].symmetric
                else alignment_arr
            )
        ),
        "a3_kappa_median": float(1.0 - 1.0 / kappa_median) if kappa_median > 500.0 else float(
            1.0 / np.tanh(kappa_median) - 1.0 / kappa_median
        ),
    }


def _validation_divisions(tables, frames) -> list[dict[str, Any]]:
    frame_map = {(state.embryo, state.frame): state for state in frames}
    events = tables.events[
        (~tables.events["late_unconfirmed_2f"]) & (tables.events["t_div_min"] > 0.0)
    ].sort_values(["embryo", "t_div_min", "mother"], kind="mergesort")
    records: list[dict[str, Any]] = []
    for row in events.itertuples(index=False):
        state = frame_map[(str(row.embryo), int(row.mother_end_frame))]
        mother = str(row.mother)
        records.append({
            "embryo": str(row.embryo),
            "t_div_min": float(row.t_div_min),
            "mother": mother,
            "daughter_1": str(row.daughter_1),
            "daughter_2": str(row.daughter_2),
            "letter_axis": str(row.letter_axis),
            "state": state,
            "mother_idx": int(state.attrs.keys.index(mother)),
            "mother_pos": np.array([row.mother_end_ap, row.mother_end_lr, row.mother_end_dv], dtype=np.float64),
            "true_first": np.array([row.d1_birth_ap, row.d1_birth_lr, row.d1_birth_dv], dtype=np.float64),
            "true_second": np.array([row.d2_birth_ap, row.d2_birth_lr, row.d2_birth_dv], dtype=np.float64),
        })
    return records


def _reference_candidates(train_tables) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], dict[str, list[dict[str, np.ndarray]]]]:
    events = train_tables.events[
        (~train_tables.events["late_unconfirmed_2f"]) & (train_tables.events["t_div_min"] > 0.0)
    ].sort_values(["embryo", "mother_end_frame", "mother"], kind="mergesort")
    candidates_by_mother: dict[str, list[dict[str, np.ndarray]]] = {}
    by_mother: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
    for row in events.itertuples(index=False):
        mother = np.array([row.mother_end_ap, row.mother_end_lr, row.mother_end_dv], dtype=np.float64)
        first = np.array([row.d1_birth_ap, row.d1_birth_lr, row.d1_birth_dv], dtype=np.float64) - mother
        second = np.array([row.d2_birth_ap, row.d2_birth_lr, row.d2_birth_dv], dtype=np.float64) - mother
        by_mother.setdefault(str(row.mother), []).append((first, second))
        candidates_by_mother.setdefault(str(row.mother), []).append({"first": first, "second": second})
    mean_by_mother = {
        key: (np.mean([x[0] for x in values], axis=0), np.mean([x[1] for x in values], axis=0))
        for key, values in by_mother.items()
    }
    return mean_by_mother, candidates_by_mother


def _sample_reference_r(candidates_by_mother, records, seeds):
    outputs = []
    for seed in seeds:
        rng = np.random.default_rng(int(seed))
        first = []
        second = []
        for record in records:
            candidates = candidates_by_mother[record["mother"]]
            candidate = candidates[int(rng.integers(0, len(candidates)))]
            first.append(record["mother_pos"] + candidate["first"])
            second.append(record["mother_pos"] + candidate["second"])
        outputs.append((np.asarray(first), np.asarray(second)))
    return outputs


def _sample_reference_l2(l2, eval_tables, records, seeds):
    meta = eval_tables.cells.drop_duplicates(subset=["cell"]).set_index("cell")
    outputs = []
    for seed in seeds:
        rng = np.random.default_rng(int(seed))
        first = []
        second = []
        for record in records:
            row = meta.loc[record["mother"]]
            params = l2._get_div_params(
                record["mother"], str(row["founder"]), int(row["generation"]), record["letter_axis"]
            )
            direction = sample_vmf_3d(params["mu"], params["kappa"], rng, size=1)
            distance = float(params["dists"][int(rng.integers(0, len(params["dists"])) )])
            midpoint = record["mother_pos"] + params["mid_offset"]
            positive = midpoint + 0.5 * distance * direction
            negative = midpoint - 0.5 * distance * direction
            if _positive_daughter_is_d1(record["daughter_1"], record["daughter_2"], record["letter_axis"]):
                first.append(positive)
                second.append(negative)
            else:
                first.append(negative)
                second.append(positive)
        outputs.append((np.asarray(first), np.asarray(second)))
    return outputs


def _prediction_metrics(
    predictions,
    records,
    unordered: bool,
    fixed_identity: np.ndarray | None = None,
) -> dict[str, float | int]:
    if fixed_identity is not None:
        fixed_identity = np.asarray(fixed_identity, dtype=bool)
        if fixed_identity.shape != (len(records),):
            raise ValueError("fixed_identity must have one value per record")
    rms_values: list[float] = []
    midpoint_values: list[float] = []
    spacing_values: list[float] = []
    for first, second in predictions:
        for i, record in enumerate(records):
            true_first = record["true_first"]
            true_second = record["true_second"]
            score = _rms(first[i], second[i], true_first, true_second)
            if unordered or (fixed_identity is not None and not fixed_identity[i]):
                score = min(score, _rms(first[i], second[i], true_second, true_first))
            rms_values.append(score)
            midpoint_values.append(float(np.linalg.norm(0.5 * (first[i] + second[i]) - 0.5 * (true_first + true_second))))
            spacing_values.append(float(abs(np.linalg.norm(second[i] - first[i]) - np.linalg.norm(true_second - true_first))))
    return {
        "n_eval_pairs": int(len(rms_values)),
        "rms_median_um": float(np.median(rms_values)),
        "rms_mean_um": float(np.mean(rms_values)),
        "midpoint_err_median_um": float(np.median(midpoint_values)),
        "spacing_err_median_um": float(np.median(spacing_values)),
    }


def _reference_comparison(train_tables, eval_tables, records, sampling_base):
    mean_by_mother, candidates_by_mother = _reference_candidates(train_tables)
    excluded = [record for record in records if record["mother"] not in mean_by_mother]
    if excluded:
        raise RuntimeError(f"reference comparison excluded {len(excluded)} V_0 divisions")
    records_used = records
    fixed_identity = np.asarray(
        [record["mother"] in FIXED_IDENTITY_DIVISIONS for record in records_used],
        dtype=bool,
    )
    l2 = L2Generator()
    l2.fit(train_tables, {}, mode="B2", frame="centered")
    ref_r_predictions = _sample_reference_r(
        candidates_by_mother, records_used, make_sample_seeds(sampling_base, 0, 4, EVAL_SAMPLES)
    )
    ref_l2_predictions = _sample_reference_l2(l2, eval_tables, records_used, make_sample_seeds(sampling_base, 0, 2, EVAL_SAMPLES))
    ref_name_predictions = [(
        np.asarray([record["mother_pos"] + mean_by_mother[record["mother"]][0] for record in records_used]),
        np.asarray([record["mother_pos"] + mean_by_mother[record["mother"]][1] for record in records_used]),
    )]
    return {
        "n_candidates": int(sum(len(x) for x in candidates_by_mother.values())),
        "n_eval_divisions": int(len(records_used)),
        "n_matched": int(len(records_used)),
        "n_excluded": int(len(excluded)),
        "metrics": {
            name: {
                "directed": _prediction_metrics(predictions, records_used, unordered=False),
                "unordered_min": _prediction_metrics(predictions, records_used, unordered=True),
                "mixed_fixed_identity": _prediction_metrics(
                    predictions,
                    records_used,
                    unordered=False,
                    fixed_identity=fixed_identity,
                ),
            }
            for name, predictions in {
                "ref_name_mean_point": ref_name_predictions,
                "ref_R_div": ref_r_predictions,
                "ref_L2_div": ref_l2_predictions,
            }.items()
        },
    }


def _rms(first: np.ndarray, second: np.ndarray, true_first: np.ndarray, true_second: np.ndarray) -> float:
    return float(np.sqrt((np.sum((first - true_first) ** 2) + np.sum((second - true_second) ** 2)) / 2.0))


def _evaluate_group(
    operator: DivisionOperator,
    group: str,
    train,
    frames_v,
    division_v,
    sample_seeds: list[int],
) -> tuple[dict[str, float | int | list[float]], float]:
    start = time.perf_counter()
    rms_values: list[float] = []
    midpoint_values: list[float] = []
    spacing_values: list[float] = []
    frame_ids = sorted(set(int(x) for x in division_v.frame_idx.tolist()))
    division_by_frame = {
        frame_idx: np.flatnonzero(division_v.frame_idx == frame_idx).astype(np.int64)
        for frame_idx in frame_ids
    }
    for seed in sample_seeds:
        generator = torch.Generator().manual_seed(int(seed))
        for frame_idx in frame_ids:
            state = frames_v[int(frame_idx)]
            sample_rows = division_by_frame[frame_idx]
            mother_idx = division_v.mother_idx[sample_rows]
            features = encode_frame(state, group, train.envelope_axes, pos=state.pos)
            fixed = np.asarray(
                [state.attrs.keys[int(idx)] in FIXED_IDENTITY_DIVISIONS for idx in mother_idx],
                dtype=bool,
            )
            if GROUPS[group].mode == "B1":
                first, second = operator.sample(
                    features,
                    mother_idx,
                    state.pos[mother_idx],
                    generator,
                    fixed_identity=fixed,
                )
            else:
                first, second = operator.sample(features, mother_idx, state.pos[mother_idx], generator)
            for local, sample_idx in enumerate(sample_rows):
                true_first = division_v.d_first[sample_idx]
                true_second = division_v.d_second[sample_idx]
                score = _rms(first[local], second[local], true_first, true_second)
                if GROUPS[group].symmetric and not fixed[local]:
                    score = min(_rms(first[local], second[local], true_second, true_first), score)
                rms_values.append(score)
                midpoint_values.append(float(np.linalg.norm(0.5 * (first[local] + second[local]) - 0.5 * (true_first + true_second))))
                spacing_values.append(float(abs(np.linalg.norm(second[local] - first[local]) - np.linalg.norm(true_second - true_first))))
    elapsed = time.perf_counter() - start
    return {
        "n_train_divisions": int(len(train.division.frame_idx)),
        "n_eval_divisions": int(len(division_v.frame_idx)),
        "rms_median_um": float(np.median(rms_values)),
        "rms_mean_um": float(np.mean(rms_values)),
        "midpoint_err_median_um": float(np.median(midpoint_values)),
        "spacing_err_median_um": float(np.median(spacing_values)),
        "sample_seconds": float(elapsed),
        "n_eval_pairs": int(len(rms_values)),
    }, elapsed


def main() -> int:
    parser = argparse.ArgumentParser(description="Run M2 single-step division checks.")
    parser.add_argument("--groups", default="A,B1,B2,C1,C2")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--config", type=str, default=None)
    args = parser.parse_args()
    groups = [g.strip() for g in args.groups.split(",") if g.strip()]
    if not groups or any(g not in GROUPS for g in groups):
        raise ValueError(f"invalid groups: {groups!r}")
    torch.set_num_threads(int(args.threads))

    cfg = load_config(args.config)
    data = load_harness_data(args.config)
    t0, i0, v0 = build_inner_split(0, data.embryos)
    if set(data.embryos) - set(t0) != {"Sample04"} or "Sample04" in i0 + v0:
        raise RuntimeError("Sample04 must be the outer test embryo and absent from I_0/V_0")

    train_b2, train_b1 = build_unit_train_tables(
        data.traj_df, data.cells_df, data.events_df, i0, 0, "centered", data.seeds["b1_anonymization_base"]
    )
    eval_b2, eval_b1 = build_unit_train_tables(
        data.traj_df, data.cells_df, data.events_df, v0, 0, "centered", data.seeds["b1_anonymization_base"]
    )
    train_tables = {"B1": train_b1, "B2": train_b2}
    eval_tables = {"B1": eval_b1, "B2": eval_b2}
    train_envelopes = {e: data.envelopes_by_embryo[e] for e in i0}

    run_dir = create_run_dir(cfg.runs_dir, "run_m2_division_check")
    output_path = run_dir / "division_check.json"
    payload = {
        "outer_test_embryo": "Sample04",
        "train_embryos": i0,
        "eval_embryos": v0,
        "sigma_aug_um": SIGMA_AUG_UM,
        "epochs": int(args.epochs),
        "threads": int(args.threads),
        "groups": groups,
        "results": {},
    }
    dump_json(payload, output_path)
    output_paths = [output_path]
    eval_train_cache: dict[str, Any] = {}
    reference_frames_v, _, _ = build_frames_and_samples(eval_tables["B2"])
    reference_records = _validation_divisions(eval_tables["B2"], reference_frames_v)
    reference_base = _reference_comparison(
        train_tables["B2"],
        eval_tables["B2"],
        reference_records,
        data.seeds["sampling_base"],
    )

    for group in groups:
        mode = GROUPS[group].mode
        train = build_training_set(train_tables[mode], train_envelopes)
        frames_v, _, division_v = build_frames_and_samples(eval_tables[mode])
        if mode not in eval_train_cache:
            eval_train_cache[mode] = build_training_set(
                eval_tables[mode], {e: data.envelopes_by_embryo[e] for e in v0}
            )
        eval_train = eval_train_cache[mode]
        seed = 20261130 + 10000 * GROUPS[group].generator_idx + 1
        operator = DivisionOperator(group)
        nll_curve: list[dict[str, Any]] = []

        def on_epoch_end(epoch: int, net) -> None:
            net.eval()
            try:
                if epoch % 10 == 0:
                    with torch.no_grad():
                        nll_curve.append({
                            "epoch": int(epoch),
                            "I_0": _mean_log_prob_parts(
                                net, group, train, np.arange(len(train.division.frame_idx), dtype=np.int64)
                            ),
                            "V_0": _mean_log_prob_parts(
                                net, group, eval_train, np.arange(len(eval_train.division.frame_idx), dtype=np.int64)
                            ),
                        })
            finally:
                net.train()

        train_start = time.perf_counter()
        loss_curve = operator.fit(train, SIGMA_AUG_UM, args.epochs, seed, on_epoch_end=on_epoch_end)
        train_seconds = time.perf_counter() - train_start
        sample_seeds = make_sample_seeds(data.seeds["sampling_base"], 0, GROUPS[group].generator_idx, EVAL_SAMPLES)
        metrics, _ = _evaluate_group(operator, group, train, frames_v, division_v, sample_seeds)
        assert operator.net is not None
        operator.net.eval()
        try:
            with torch.no_grad():
                calibration = _calibration(
                    operator.net,
                    group,
                    eval_train,
                    np.arange(len(eval_train.division.frame_idx), dtype=np.int64),
                )
        finally:
            operator.net.train()
        pairing = "directed" if group in {"B2", "C2"} else "mixed_fixed_identity"
        reference_comparison = {
            **reference_base,
            "comparison_pairing": pairing,
            "selected_references": {
                name: reference_base["metrics"][name][pairing]
                for name in ("ref_name_mean_point", "ref_R_div", "ref_L2_div")
            },
            "model": {
                "rms_median_um": float(metrics["rms_median_um"]),
                "rms_mean_um": float(metrics["rms_mean_um"]),
                "midpoint_err_median_um": float(metrics["midpoint_err_median_um"]),
                "spacing_err_median_um": float(metrics["spacing_err_median_um"]),
            },
        }
        metrics.update({
            "train_seconds": float(train_seconds),
            "epoch_seconds": [float(x) for x in operator.epoch_seconds],
            "loss_curve": [float(x) for x in loss_curve],
            "seed": int(seed),
            "nll_curve": nll_curve,
            "calibration": calibration,
            "reference_comparison": reference_comparison,
        })
        payload["results"][group] = metrics
        weights_path = run_dir / f"weights_{group}.pt"
        weights_meta_path = run_dir / f"weights_{group}.json"
        torch.save(operator.net.state_dict(), weights_path)
        dump_json({
            "group": group,
            "seed": int(seed),
            "epochs": int(args.epochs),
            "sigma_aug_um": SIGMA_AUG_UM,
            "train_embryos": sorted(i0),
            "hidden": int(operator.hidden),
            "commit": get_git_info(cfg.repo_root)["commit"],
        }, weights_meta_path)
        output_paths.extend([weights_path, weights_meta_path])
        dump_json(payload, output_path)

    manifest_path = write_manifest(
        run_dir=run_dir,
        script_name="run_m2_division_check",
        repo_root=cfg.repo_root,
        params={
            "train_embryos": i0,
            "eval_embryos": v0,
            "groups": groups,
            "epochs": int(args.epochs),
            "sigma_aug_um": SIGMA_AUG_UM,
            "threads": int(args.threads),
            "torch_version": torch.__version__,
        },
        input_hashes=hash_paths(data.input_paths, repo_root=cfg.repo_root),
        output_hashes=hash_paths(output_paths, repo_root=cfg.repo_root),
        git_info=get_git_info(cfg.repo_root),
    )
    print(run_dir)
    print(manifest_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
