#!/usr/bin/env python3
"""M2 3b-1 probe helpers and the C2 R1 decision."""

from __future__ import annotations

import argparse
import dataclasses
import json
import multiprocessing as mp
import os
import pickle
import subprocess
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import pandas as pd
import torch

from embryo4d.baselines.base import SAMPLE_COLUMNS, build_b2_test_inputs
from embryo4d.eval.constants import M_DEFAULT, STAGES_MIN, make_sample_seeds
from embryo4d.eval.harness_m2 import (
    GeneratorSpec,
    build_inner_split,
    build_unit_train_tables,
    evaluate,
    load_harness_data,
    m1_baseline_specs,
)
from embryo4d.eval.metrics import compute_overlap_rate
from embryo4d.eval.runner import _compute_real_stage_nn_p01, _extract_true_stage_positions, compute_p1_delta
from embryo4d.manifest import get_git_info, sha256_file, write_manifest
from embryo4d.models.anchor import CausalAnchor, build_deviation_set, centered_anchor, loo_causal_anchors
from embryo4d.models.division import DivisionOperator
from embryo4d.models.features import DT_MIN, DivisionRecord, FrameFeatures, FrameState, GROUPS, build_training_set, encode_frame, knn_neighbors
from embryo4d.models.generator import M2Generator
from embryo4d.models.migration import MigrationNet, MigrationOperator, _migration_rows_by_frame, make_migration_batch
from embryo4d.models.networks import TorchFeatures, collate_frames
from embryo4d.models.repulsion import (
    COINCIDENT_UM,
    FIT_T_MAX_MIN,
    REPULSION_FORM,
    RepulsionFit,
    RepulsionParams,
    _lag_iv_rows,
    fit_inputs,
    fit_repulsion,
    r0_at,
    repulsion_displacement,
    residual_deviation,
    sister_pairs,
)
from embryo4d.models.synthetic_ou import D2_BETA, D2_NOISE_STD


EXPECTED_THR_SHA256 = "73d9809a6e307dba1c5d8156b5024b6da306c5eac4ea79874ce644d93b6040c2"
EXPECTED_THR_COMMIT = "03e5307"


VARIANTS = {
    "c50": {"c": 50, "multistep": False, "migration_target": "clean", "migration_input": "position"},
    "c51": {"c": 51, "multistep": True, "migration_target": "clean", "migration_input": "position"},
    "c53": {"c": 53, "multistep": False, "migration_target": "clean", "migration_input": "anchor_deviation"},
    "c54": {
        "c": 54, "multistep": False, "migration_target": "clean", "migration_input": "anchor_deviation",
        "edge_deviation": True, "repulsion": "none", "loss_weighting": "row",
    },
    "c55": {
        "c": 55, "multistep": False, "migration_target": "clean", "migration_input": "anchor_deviation",
        "edge_deviation": True, "repulsion": REPULSION_FORM, "loss_weighting": "row",
    },
    "c56": {
        "c": 56, "multistep": False, "migration_target": "clean", "migration_input": "anchor_deviation",
        "edge_deviation": True, "repulsion": REPULSION_FORM, "loss_weighting": "frame",
    },
}
E_VARIANTS = ("c54", "c55", "c56")


def variant_config(variant: str) -> dict[str, Any]:
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant: {variant!r}")
    return {
        **VARIANTS[variant],
        "base_c": 50,
        "sigma_aug_mig_um": 0.5,
    }


def _window_decision(block: dict[str, Any], window: str) -> dict[str, Any]:
    values = [
        {
            "embryo": str(item["embryo"]),
            "D": float(item["W_group"]) - float(item["W_control"]),
        }
        for item in block["D"][window]
    ]
    distances = [item["D"] for item in values]
    if not np.all(np.isfinite(distances)):
        raise ValueError(f"non-finite D values in {window}")
    return {
        "D": values,
        "mean": float(np.mean(distances)),
        "exceed": bool(np.mean(distances) > 0.10 and sum(d > 0.10 for d in distances) >= 2),
    }


def r1_decide(block1: dict[str, Any], block2: dict[str, Any], thr_cov90: float) -> dict[str, Any]:
    if not np.isfinite(float(thr_cov90)):
        raise ValueError("non-finite coverage threshold")
    windows = {window: {"block1": _window_decision(block1, window), "block2": _window_decision(block2, window)} for window in ("full", "early", "late")}
    any_exceed = any(item["block1"]["exceed"] and item["block2"]["exceed"] for item in windows.values())
    rows = list(block1["rows"]) + list(block2["rows"])
    p3_g = float(np.mean([float(row["p3_local_group"]) for row in rows]))
    p3_c = float(np.mean([float(row["p3_local_control"]) for row in rows]))
    cov_g = float(np.mean([float(row["cov90_group"]) for row in rows]))
    if not np.all(np.isfinite([p3_g, p3_c, cov_g])):
        raise ValueError("non-finite R1 metric")
    if any_exceed:
        if p3_g >= p3_c:
            decision, reason = "hard_stop", "P3 local is not better than control"
        elif cov_g < float(thr_cov90):
            decision, reason = "hard_stop", "coverage is below the strict gate"
        else:
            decision, reason = "report", "P3 is better and coverage reaches the gate"
    elif cov_g < float(thr_cov90):
        decision, reason = "report", "no window exceeds the D threshold but coverage is below the gate"
    else:
        decision, reason = "pass", "no window exceeds the D threshold and coverage reaches the gate"
    return {
        "windows": windows,
        "any_exceed": any_exceed,
        "p3_g": p3_g,
        "p3_c": p3_c,
        "cov_g": cov_g,
        "thr_cov90": float(thr_cov90),
        "decision": decision,
        "reason": reason,
    }


def r1_summarize(decisions: dict[str, dict[str, Any]]) -> str:
    labels = [str(value["decision"]) for value in decisions.values()]
    if "pass" in labels:
        return "continue"
    if "report" in labels:
        return "report"
    return "back_to_division"


def _rows_to_block(rows: pd.DataFrame, group: str, control: str, seed_block: int) -> dict[str, Any]:
    selected_group = rows[rows["generator"] == group].set_index("embryo")
    selected_control = rows[rows["generator"] == control].set_index("embryo")
    result: dict[str, Any] = {"D": {window: [] for window in ("full", "early", "late")}, "rows": []}
    stages = tuple(range(10, 210, 10))
    for embryo in sorted(selected_group.index):
        rg = selected_group.loc[embryo]
        rc = selected_control.loc[embryo]
        by_stage_g = {int(k): float(v) for k, v in rg["p1_delta_vs_R_by_stage"].items()}
        by_stage_c = {int(k): float(v) for k, v in rc["p1_delta_vs_R_by_stage"].items()}
        for window, use in (("full", stages), ("early", tuple(s for s in stages if 10 <= s <= 40)), ("late", tuple(s for s in stages if 150 <= s <= 200))):
            result["D"][window].append({"embryo": embryo, "W_group": float(np.mean([by_stage_g[s] for s in use])), "W_control": float(np.mean([by_stage_c[s] for s in use]))})
        result["rows"].append({"embryo": embryo, "p3_local_group": float(rg["p3_local_macro"]), "p3_local_control": float(rc["p3_local_macro"]), "cov90_group": float(rg["coverage_90_macro"])})
    result["seed_block"] = seed_block
    return result


def c50_regression_diff(
    current_rows: list[dict[str, Any]],
    baseline_rows: list[dict[str, Any]],
    ignore_keys: frozenset[str] = frozenset({"elapsed_seconds", "train_seconds"}),
) -> dict[str, Any]:
    """Compare c50 rows after the same JSON round trip as the registered run."""
    current = json.loads(json.dumps(current_rows, sort_keys=True))
    baseline = json.loads(json.dumps(baseline_rows, sort_keys=True))
    diffs: list[tuple[str, Any, Any]] = []
    new_fields: list[str] = []

    def walk(left: Any, right: Any, path: str) -> None:
        if isinstance(left, dict) and isinstance(right, dict):
            for key in sorted(set(left) | set(right)):
                if str(key) in ignore_keys:
                    continue
                child = f"{path}.{key}" if path else str(key)
                if key not in right:
                    new_fields.append(child)
                elif key not in left:
                    diffs.append((child, None, right[key]))
                else:
                    walk(left[key], right[key], child)
            return
        if isinstance(left, list) and isinstance(right, list):
            if len(left) != len(right):
                diffs.append((f"{path}.length", len(left), len(right)))
            for index, (left_item, right_item) in enumerate(zip(left, right, strict=False)):
                walk(left_item, right_item, f"{path}[{index}]")
            return
        if left != right:
            diffs.append((path, left, right))

    walk(current, baseline, "rows")
    return {"diffs": diffs, "new_fields": new_fields}


def _r1_block_data(evaluated: dict[str, Any], group: str, variant: str, block: int) -> dict[str, Any]:
    rows = pd.DataFrame(evaluated["inner"]["rows"])
    return _rows_to_block(
        rows,
        f"M2_{group}_{variant}_b{block}",
        f"CTL_{group}mig_{variant}_b{block}",
        block,
    )


def _registration(data, train_embryos: list[str]) -> dict[str, Any]:
    return {
        "train_embryos": sorted(train_embryos),
        "train_envelopes": {e: data.envelopes_by_embryo[e] for e in sorted(train_embryos)},
    }


def _weight_paths(
    weights_dir: Path,
    group: str,
    variant: str,
    division_dir: Path | None = None,
) -> tuple[Path, Path]:
    if variant in {"c53", *E_VARIANTS}:
        div_root = division_dir or weights_dir
        return div_root / f"div_{group}_c50.pt", weights_dir / f"mig_{group}_{variant}.pt"
    if variant == "c50" and division_dir is not None:
        return division_dir / f"div_{group}_c50.pt", division_dir / f"mig_{group}_c50.pt"
    return weights_dir / f"div_{group}_{variant}.pt", weights_dir / f"mig_{group}_{variant}.pt"


def _repulsion_fit_path(weights_dir: Path, group: str, variant: str) -> Path | None:
    if variant_config(variant).get("repulsion", "none") == "none":
        return None
    return weights_dir / f"repulsion_fit_{group}.json"


def _e_generator_switches(weights_dir: Path, group: str, variant: str) -> dict[str, Any]:
    if variant not in E_VARIANTS:
        return {}
    config = variant_config(variant)
    path = _repulsion_fit_path(weights_dir, group, variant)
    return {
        "edge_deviation": config["edge_deviation"],
        "repulsion": config["repulsion"],
        "loss_weighting": config["loss_weighting"],
        "repulsion_fit": str(path) if path is not None else None,
    }


def _inner_train_v0_embryos(data) -> tuple[list[str], list[str]]:
    """Return I_0 and V_0, with an explicit guard against split inversion."""
    _, train_embryos, v0_embryos = build_inner_split(0, data.embryos)
    train_embryos = list(train_embryos)
    v0_embryos = list(v0_embryos)
    expected_v0 = ["Sample08", "Sample18", "Sample20"]
    if sorted(v0_embryos) != expected_v0:
        raise AssertionError(f"fold 0 V_0 mismatch: {v0_embryos!r}")
    if set(train_embryos) & set(v0_embryos):
        raise AssertionError("fold 0 I_0 and V_0 overlap")
    return train_embryos, v0_embryos


def _write_weight(path: Path, state_dict: dict[str, torch.Tensor], metadata: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state_dict, path)
    path.with_suffix(".json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")


def _migration_v0_loss(
    net,
    v0,
    group: str,
    *,
    train=None,
    deviation=None,
) -> float:
    """Evaluate one fixed V0 draw; the same tau/z draw is reused by every epoch."""
    rng = np.random.default_rng(0)
    evaluation = v0
    if train is not None:
        evaluation = dataclasses.replace(
            v0,
            envelope_axes=train.envelope_axes.copy(),
            sigma_z=(train.sigma_z if deviation is None else deviation.sigma_z).copy(),
        )
    batch = (
        np.unique(evaluation.migration.frame_idx)
        if group == "C2"
        else np.arange(len(evaluation.migration.frame_idx), dtype=np.int64)
    )
    tf, extra, moving_rows, delta, _, z = make_migration_batch(
        evaluation, batch, group, 0.0, rng, deviation=deviation,
    )
    with torch.no_grad():
        raw = net(tf, extra)[moving_rows]
        sigma = torch.as_tensor(evaluation.sigma_z, dtype=torch.float32)
        velocity = raw * sigma
        return float(((velocity - (delta - z)) ** 2).mean())


def _load_division_operator(group: str, hidden: int, path: Path) -> DivisionOperator:
    operator = DivisionOperator(group, hidden=hidden)
    from embryo4d.models.division import DivisionNet

    operator.net = DivisionNet(group, hidden=hidden)
    operator.net.load_state_dict(torch.load(path, map_location="cpu"))
    operator.net.eval()
    return operator


def _load_migration_operator(
    group: str,
    hidden: int,
    path: Path,
    sigma_z: np.ndarray,
    deviation_input: bool = False,
    edge_deviation: bool = False,
) -> MigrationOperator:
    operator = MigrationOperator(group, hidden=hidden, deviation_input=deviation_input, edge_deviation=edge_deviation)
    operator.net = MigrationNet(group, hidden=hidden, deviation_input=deviation_input, edge_deviation=edge_deviation)
    operator.net.load_state_dict(torch.load(path, map_location="cpu"))
    operator.net.eval()
    operator.sigma_z = np.asarray(sigma_z, dtype=np.float64).copy()
    return operator


def _train_operator_weights(data, weights_dir: Path, group: str, ediv: int, variant: str) -> dict[str, Any]:
    train_embryos, v0_embryos = _inner_train_v0_embryos(data)
    train_b2, _ = build_unit_train_tables(
        data.traj_df, data.cells_df, data.events_df, train_embryos, 0, "centered", data.seeds["b1_anonymization_base"]
    )
    v0_b2, _ = build_unit_train_tables(
        data.traj_df, data.cells_df, data.events_df, v0_embryos, 0, "centered", data.seeds["b1_anonymization_base"]
    )
    train = build_training_set(
        train_b2,
        {e: data.envelopes_by_embryo[e] for e in train_embryos},
    )
    v0 = build_training_set(
        v0_b2,
        {e: data.envelopes_by_embryo[e] for e in v0_embryos},
    )
    div_path, mig_path = _weight_paths(weights_dir, group, variant)
    if div_path.is_file() and mig_path.is_file() and div_path.with_suffix(".json").is_file() and mig_path.with_suffix(".json").is_file():
        return {
            "division": str(div_path),
            "migration": str(mig_path),
            "ediv": ediv,
            "division_metadata": json.loads(div_path.with_suffix(".json").read_text(encoding="utf-8")),
            "migration_metadata": json.loads(mig_path.with_suffix(".json").read_text(encoding="utf-8")),
        }
    if variant == "c50":
        div = DivisionOperator(group, hidden=128)
        div_start = time.perf_counter()
        div_seed = 20261130 + 10000 * int(GROUPS[group].generator_idx) + 50
        div_curve = div.fit(train, 0.5, ediv, seed=div_seed)
        div_seconds = time.perf_counter() - div_start
        mig = MigrationOperator(group, hidden=128)
        v0_curve: list[dict[str, Any]] = []

        def on_epoch_end(epoch: int, net) -> None:
            v0_curve.append({"epoch": int(epoch), "V_0": _migration_v0_loss(net, v0, group)})

        mig_start = time.perf_counter()
        mig_curve = mig.fit(train, 0.5, 20, seed=div_seed, on_epoch_end=on_epoch_end)
        mig_seconds = time.perf_counter() - mig_start
        assert div.net is not None and mig.net is not None
        div_meta = {
            "group": group,
            "seed": div_seed,
            "epochs": int(ediv),
            "sigma_aug_um": 0.5,
            "train_embryos": sorted(train_embryos),
            "hidden": 128,
            "train_seconds": div_seconds,
            "loss_curve": div_curve,
            "commit": get_git_info(Path.cwd()).get("commit"),
        }
        mig_meta = {
            "group": group,
            "seed": div_seed,
            "epochs": 20,
            "sigma_aug_um": 0.5,
            "train_embryos": sorted(train_embryos),
            "hidden": 128,
            "sigma_z": [float(x) for x in mig.sigma_z],
            "multistep": False,
            "finetune": None,
            "train_seconds": mig_seconds,
            "loss_curve": mig_curve,
            "v0_curve": v0_curve,
            "finetune_result": None,
            "commit": get_git_info(Path.cwd()).get("commit"),
        }
        _write_weight(div_path, div.net.state_dict(), div_meta)
        _write_weight(mig_path, mig.net.state_dict(), mig_meta)
    elif variant == "c51":
        div50, mig50 = _weight_paths(weights_dir, group, "c50")
        div50_meta = json.loads(div50.with_suffix(".json").read_text(encoding="utf-8"))
        mig50_meta = json.loads(mig50.with_suffix(".json").read_text(encoding="utf-8"))
        div = _load_division_operator(group, 128, div50)
        mig = _load_migration_operator(group, 128, mig50, np.asarray(mig50_meta["sigma_z"], dtype=np.float64))
        assert div.net is not None and mig.net is not None
        finetune_start = time.perf_counter()
        finetune_result = mig.finetune(
            train_b2,
            train,
            div,
            steps=2000,
            n_start=4,
            horizon=4,
            seed=20261130 + 10000 * int(GROUPS[group].generator_idx) + 51,
            lr=1e-4,
            weight_decay=1e-4,
        )
        finetune_seconds = time.perf_counter() - finetune_start
        c51_seed = 20261130 + 10000 * int(GROUPS[group].generator_idx) + 51
        mig_meta = {
            "group": group,
            "seed": int(mig50_meta["seed"]),
            "epochs": 20,
            "sigma_aug_um": 0.5,
            "train_embryos": sorted(train_embryos),
            "hidden": 128,
            "sigma_z": [float(x) for x in mig.sigma_z],
            "multistep": True,
            "finetune": {
                "seed": c51_seed,
                "steps": 2000,
                "n_start": 4,
                "horizon": 4,
                "lr": 1e-4,
                "division_seed": int(div50_meta["seed"]),
                "division_epochs": int(div50_meta["epochs"]),
            },
            "train_seconds": float(mig50_meta.get("train_seconds", 0.0)),
            "loss_curve": list(mig50_meta.get("loss_curve", [])),
            "v0_curve": list(mig50_meta.get("v0_curve", [])),
            "finetune_seconds": finetune_seconds,
            "finetune_result": finetune_result,
            "commit": get_git_info(Path.cwd()).get("commit"),
        }
        _write_weight(div_path, div.net.state_dict(), div50_meta)
        _write_weight(mig_path, mig.net.state_dict(), mig_meta)
    return {
        "division": str(div_path),
        "migration": str(mig_path),
        "ediv": ediv,
        "division_metadata": json.loads(div_path.with_suffix(".json").read_text(encoding="utf-8")),
        "migration_metadata": json.loads(mig_path.with_suffix(".json").read_text(encoding="utf-8")),
    }


def _block_specs(
    data,
    variant: str,
    block: int,
    weights_dir: Path,
    ediv_ab: int,
    ediv_c: int,
    c50_weights_dir: Path | None = None,
) -> list[GeneratorSpec]:
    baselines = {spec.name: spec for spec in m1_baseline_specs()}
    specs = [baselines["L0"], baselines["L2"]]
    seed_indices = {"B2": (12, 15), "C2": (13, 16)}
    config = variant_config(variant)
    for group in ("B2", "C2"):
        ediv = ediv_ab if group == "B2" else ediv_c
        div_path, mig_path = _weight_paths(weights_dir, group, variant, c50_weights_dir)
        seed_index = seed_indices[group][block - 1]
        common = {
            "group": group, "migration": "m2", "fold_id": 0, "c": config["c"], "base_c": config["base_c"],
            "all_embryos": data.embryos, "epochs_div": ediv, "epochs_mig": 20,
            "multistep": config["multistep"], "migration_target": config["migration_target"],
            "migration_input": config["migration_input"], "sigma_aug_mig_um": config["sigma_aug_mig_um"],
            "migration_weights": str(mig_path),
        }
        specs.append(GeneratorSpec(f"CTL_{group}mig_{variant}_b{block}", M2Generator, {**common, "division": "l2"}, "B2", "B2", seed_index, M_DEFAULT))
        specs.append(GeneratorSpec(f"M2_{group}_{variant}_b{block}", M2Generator, {**common, "division": "m2", "division_weights": str(div_path)}, "B2", "B2", seed_index, M_DEFAULT))
    return specs


def _diagnostic_specs(
    data,
    variant: str,
    group: str,
    weights_dir: Path,
    ediv_ab: int,
    ediv_c: int,
    sampling_mode: str,
    c50_weights_dir: Path | None = None,
    *,
    n_samples: int = M_DEFAULT,
) -> list[GeneratorSpec]:
    div_path, mig_path = _weight_paths(weights_dir, group, variant, c50_weights_dir)
    config = variant_config(variant)
    ediv = ediv_ab if group == "B2" else ediv_c
    common = {
        "group": group,
        "migration": "m2",
        "fold_id": 0,
        "c": config["c"],
        "base_c": config["base_c"],
        "all_embryos": data.embryos,
        "epochs_div": ediv,
        "epochs_mig": 20,
        "multistep": config["multistep"],
        "migration_target": config["migration_target"],
        "migration_input": config["migration_input"],
        "sigma_aug_mig_um": config["sigma_aug_mig_um"],
        "migration_weights": str(mig_path),
    }
    return [
        GeneratorSpec(
            f"M2_{group}_{variant}_{sampling_mode}",
            M2Generator,
            {
                **common,
                "division": "m2",
                "division_weights": str(div_path),
                "sampling_mode": sampling_mode,
                **_e_generator_switches(weights_dir, group, variant),
            },
            "B2",
            "B2",
            12 if group == "B2" else 13,
            n_samples,
        ),
    ]


def _e_block_specs(
    data, variant: str, block: int, weights_dir: Path, c50_weights_dir: Path, ediv_c: int,
) -> list[GeneratorSpec]:
    l0 = next(spec for spec in m1_baseline_specs() if spec.name == "L0")
    candidate, = _diagnostic_specs(data, variant, "C2", weights_dir, 150, ediv_c, "full", c50_weights_dir)
    return [
        l0,
        dataclasses.replace(candidate, name=f"M2_C2_{variant}_b{block}", seed_index=(13, 16)[block - 1]),
    ]


def _evaluate_e_block(args: tuple) -> tuple[str, int, dict[str, Any]]:
    config, variant, block, weights_dir, c50_weights_dir, ediv_c = args
    torch.set_num_threads(1)
    data = load_harness_data(config)
    specs = _e_block_specs(data, variant, block, weights_dir, c50_weights_dir, ediv_c)
    return variant, block, evaluate(specs, "inner", "centered", data, folds=[0], max_workers=1)


def _evaluate_block_task(args: tuple[str | None, str, int, Path, int, int]) -> tuple[str, int, dict[str, Any]]:
    if len(args) == 6:
        config, variant, block, weights_dir, ediv_ab, ediv_c = args
        c50_weights_dir = None
    else:
        config, variant, block, weights_dir, c50_weights_dir, ediv_ab, ediv_c = args
    torch.set_num_threads(1)
    data = load_harness_data(config)
    specs = _block_specs(data, variant, block, weights_dir, ediv_ab, ediv_c, c50_weights_dir)
    return variant, block, evaluate(specs, "inner", "centered", data, folds=[0], max_workers=1)


def _ablation_task(args: tuple, *, progress: _DiagnosticProgress | None = None) -> tuple[str, dict[str, Any]]:
    if len(args) == 7:
        config, variant, group, weights_dir, ediv_ab, ediv_c, sampling_mode = args
        c50_weights_dir = None
        n_samples = M_DEFAULT
    else:
        config, variant, group, weights_dir, c50_weights_dir, ediv_ab, ediv_c, sampling_mode, n_samples = args
    torch.set_num_threads(1)
    data = load_harness_data(config)
    specs = _diagnostic_specs(
        data, variant, group, weights_dir, ediv_ab, ediv_c, sampling_mode, c50_weights_dir, n_samples=n_samples,
    )
    if progress is not None:
        class ProgressGenerator(M2Generator):
            def rollout_trajectory(self, test_inputs, seed):
                trajectory = super().rollout_trajectory(test_inputs, seed)
                progress.advance()
                return trajectory

        _, v0_embryos = _inner_train_v0_embryos(data)
        spec, = specs
        progress.start(len(v0_embryos) * int(spec.M))
        specs = [dataclasses.replace(spec, cls=ProgressGenerator)]
    evaluated = evaluate(specs, "inner", "centered", data, folds=[0], max_workers=1)
    target = f"M2_{group}_{variant}_{sampling_mode}"
    return f"{variant}_{group}_{sampling_mode}", {
        "stage_metrics": _stage_metrics(evaluated, data, target),
        "rows": [row for row in evaluated["inner"]["rows"] if row["generator"] == target],
    }


def _single_step_task(args: tuple, *, progress: _DiagnosticProgress | None = None) -> tuple[str, dict[str, Any]]:
    kwargs = {}
    if len(args) == 8:
        args, fit_file = args[:7], args[7]
        kwargs["repulsion_fit"] = RepulsionFit.from_json(json.loads(Path(fit_file).read_text(encoding="utf-8")))
    if len(args) == 4:
        # The probe_v2 driver retains its original sampling configuration.
        config, weights_dir, variant, group = args
        c50_weights_dir = None
        n_samples, n_z = 400, 64
    else:
        config, weights_dir, c50_weights_dir, variant, group, n_samples, n_z = args
    torch.set_num_threads(1)
    data = load_harness_data(config)
    return f"{variant}_{group}", _single_step_diagnostics(
        data, weights_dir, variant, group, n_samples=n_samples, n_z=n_z,
        c50_weights_dir=c50_weights_dir, progress=progress, **kwargs,
    )


def _persistence_task(args: tuple[str | None, Path, str, str, int, int]) -> tuple[str, dict[str, Any]]:
    if len(args) == 6:
        config, weights_dir, variant, group, ediv_ab, ediv_c = args
        c50_weights_dir = None
    else:
        config, weights_dir, c50_weights_dir, variant, group, ediv_ab, ediv_c = args
    torch.set_num_threads(1)
    data = load_harness_data(config)
    return f"{variant}_{group}", _persistence_diagnostics(data, weights_dir, variant, group, ediv_ab, ediv_c, n_samples=32, c50_weights_dir=c50_weights_dir)


def _persistence_generator(
    data,
    weights_dir: Path,
    variant: str,
    group: str,
    ediv_ab: int,
    ediv_c: int,
    c50_weights_dir: Path | None = None,
) -> M2Generator:
    config = variant_config(variant)
    div_path, mig_path = _weight_paths(weights_dir, group, variant, c50_weights_dir)
    return M2Generator(
        group=group,
        division="m2",
        migration="m2",
        fold_id=0,
        c=config["c"],
        base_c=config["base_c"],
        all_embryos=data.embryos,
        epochs_div=ediv_ab if group == "B2" else ediv_c,
        epochs_mig=20,
        division_weights=str(div_path),
        migration_weights=str(mig_path),
        multistep=config["multistep"],
        migration_target=config["migration_target"],
        migration_input=config["migration_input"],
        sigma_aug_mig_um=config["sigma_aug_mig_um"],
        **_e_generator_switches(weights_dir, group, variant),
    )


def _sampling_features(feats: FrameFeatures, group: str, moving_idx: np.ndarray) -> TorchFeatures:
    """Build the same TorchFeatures shape used by MigrationOperator.sample."""
    if GROUPS[group].graph:
        return collate_frames([feats])
    moving_idx = np.asarray(moving_idx, dtype=np.int64)
    return collate_frames(
        [
            FrameFeatures(
                feats.x_rel[moving_idx],
                feats.scalars[moving_idx],
                None if feats.b1_ancestor is None else feats.b1_ancestor[moving_idx],
                None if feats.b2_root is None else feats.b2_root[moving_idx],
                None if feats.b2_letters is None else feats.b2_letters[moving_idx],
                None if feats.b2_special is None else feats.b2_special[moving_idx],
                None,
            )
        ]
    )


def _repeat_torch_features(tf: TorchFeatures, repeats: int) -> TorchFeatures:
    if repeats <= 0:
        raise ValueError("repeats must be positive")
    n = int(tf.x_rel.shape[0])

    def repeat_rows(value: torch.Tensor | None) -> torch.Tensor | None:
        return None if value is None else value.repeat((repeats,) + (1,) * (value.ndim - 1))

    nbr = None
    if tf.nbr is not None:
        offsets = torch.arange(repeats, dtype=tf.nbr.dtype).view(-1, 1) * n
        nbr = tf.nbr.repeat((repeats, 1))
        valid = nbr >= 0
        nbr = torch.where(valid, nbr + offsets.repeat_interleave(n, dim=0), nbr)
    return TorchFeatures(
        x_rel=tf.x_rel.repeat((repeats, 1)),
        scalars=tf.scalars.repeat((repeats, 1)),
        b1_ancestor=repeat_rows(tf.b1_ancestor),
        b2_root=repeat_rows(tf.b2_root),
        b2_letters=repeat_rows(tf.b2_letters),
        b2_special=repeat_rows(tf.b2_special),
        nbr=nbr,
    )


def _sample_many_z(
    operator: MigrationOperator,
    feats: FrameFeatures,
    moving_idx: np.ndarray,
    seed: int,
    n_z: int,
    anchor_cen: np.ndarray | None = None,
) -> np.ndarray:
    """Sample n_z draws in one network batch, preserving sequential RNG order."""
    moving_idx = np.asarray(moving_idx, dtype=np.int64)
    if len(moving_idx) == 0:
        return np.empty((n_z, 0, 3), dtype=np.float64)
    tf = _sampling_features(feats, operator.group, moving_idx)
    if operator.deviation_input:
        if anchor_cen is None:
            raise ValueError("anchor_cen is required for deviation input")
        anchor_cen = np.asarray(anchor_cen, dtype=np.float64)
        if anchor_cen.shape != (len(feats.x_rel), 3):
            raise ValueError(f"anchor_cen must have shape ({len(feats.x_rel)}, 3)")
        sample_anchor = anchor_cen if GROUPS[operator.group].graph else anchor_cen[moving_idx]
    elif anchor_cen is not None:
        raise ValueError("anchor_cen is only valid for deviation input")
    else:
        sample_anchor = None
    repeated = _repeat_torch_features(tf, n_z)
    n_cells = int(tf.x_rel.shape[0])
    if GROUPS[operator.group].graph:
        offsets = np.arange(n_z, dtype=np.int64) * n_cells
        expanded_idx = np.concatenate([moving_idx + offset for offset in offsets])
    else:
        expanded_idx = np.arange(n_z * len(moving_idx), dtype=np.int64)
    generator = torch.Generator().manual_seed(int(seed))
    if operator.net is None:
        raise RuntimeError("fit must be called before diagnostic sampling")
    z_parts = [
        torch.randn((len(moving_idx), 3), generator=generator, dtype=torch.float64)
        * torch.as_tensor(operator.sigma_z, dtype=torch.float64)
        for _ in range(n_z)
    ]
    z = torch.cat(z_parts, dim=0)
    y = z.clone()
    operator.net.eval()
    with torch.no_grad():
        for step in range(8):
            repeated_anchor = None
            if sample_anchor is not None:
                repeated_anchor = torch.as_tensor(
                    np.concatenate([sample_anchor] * n_z, axis=0),
                    dtype=torch.float32,
                    device=repeated.x_rel.device,
                )
            extra = operator._extra_for_state(
                y,
                step / 8.0,
                expanded_idx,
                int(repeated.x_rel.shape[0]),
                repeated.x_rel.device,
                anchor_cen=repeated_anchor,
                x_rel=repeated.x_rel,
            )
            raw = operator.net(repeated, extra)
            velocity = raw[expanded_idx] * torch.as_tensor(operator.sigma_z, dtype=raw.dtype)
            y = y + velocity.to(torch.float64) / 8.0
    return y.detach().cpu().numpy().reshape(n_z, len(moving_idx), 3)


def _reference_mean_by_grid(states: list[FrameState], min_embryos: int = 3) -> dict[tuple[int, str], np.ndarray]:
    values: dict[tuple[int, str], dict[str, np.ndarray]] = {}
    for state in states:
        grid = int(round(float(state.t_min) / DT_MIN))
        for idx, key in enumerate(state.attrs.keys):
            values.setdefault((grid, str(key)), {})[str(state.embryo)] = state.pos[idx]
    return {
        key: np.mean(np.asarray(list(by_embryo.values())), axis=0)
        for key, by_embryo in values.items()
        if len(by_embryo) >= min_embryos
    }


def _tracks_by_grid(
    states: list[FrameState], reference_mean: dict[tuple[int, str], np.ndarray]
) -> dict[str, dict[int, np.ndarray]]:
    tracks, _ = _tracks_by_grid_with_dropped(states, reference_mean)
    return tracks


def _tracks_by_grid_with_dropped(
    states: list[FrameState], reference_mean: dict[tuple[int, str], np.ndarray]
) -> tuple[dict[str, dict[int, np.ndarray]], int]:
    result: dict[str, dict[int, np.ndarray]] = {}
    dropped = 0
    for state in states:
        grid = int(round(float(state.t_min) / DT_MIN))
        for idx, key in enumerate(state.attrs.keys):
            ref = reference_mean.get((grid, str(key)))
            if ref is None:
                dropped += 1
                continue
            result.setdefault(str(key), {})[grid] = state.pos[idx] - ref
    return result, dropped


def _contraction_label(
    decision: str,
    p1_c50: float,
    p1_c51: float,
    p3_c50: float,
    p3_c51: float,
    ratio: np.ndarray,
    residual: np.ndarray,
) -> bool:
    del decision
    if not p1_c51 < p1_c50:
        return False
    return bool(p3_c51 >= p3_c50 or np.any((ratio < 0.85) & (residual > 1.25)))


def _stage_metrics(evaluated: dict[str, Any], data, generator: str) -> list[dict[str, Any]]:
    """Keep per-stage P1/P3/coverage metrics for the R4 tables and plots."""
    rs_map = data.rs_tables["r_s_centered_um"]
    rows: list[dict[str, Any]] = []
    for unit in evaluated["units"]:
        for embryo in unit["eval_embryos"]:
            rec = unit["per_embryo"][embryo][generator]
            rec_r = unit["per_embryo"][embryo]["R"]
            delta = compute_p1_delta(
                rec["rmse_by_stage"],
                rec_r["rmse_by_stage"],
                rs_map,
                rec["n_cells_by_stage"],
                STAGES_MIN,
            )
            for stage in STAGES_MIN:
                rows.append(
                    {
                        "fold_id": int(unit["fold_id"]),
                        "embryo": str(embryo),
                        "generator": generator,
                        "stage": int(stage),
                        "p1_delta_vs_R": float(delta["by_stage"][int(stage)]),
                        "p3_local": float(rec["p3_local_by_stage"][int(stage)]),
                        "p3_full": float(rec["p3_full_by_stage"][int(stage)]),
                        "coverage_90": float(rec["secondary"]["coverage_90_macro"]),
                        "width_90_um": float(rec["secondary"]["width_90_um_macro"]),
                        "envelope_oob": float(rec["secondary"]["envelope_oob_by_stage"][int(stage)]),
                    }
                )
    return rows


def _finite_mean(values: list[float] | np.ndarray) -> float | str:
    array = np.asarray(values, dtype=np.float64)
    return float(np.mean(array)) if array.size and np.all(np.isfinite(array)) else "nonfinite"


def _seed_block(row: dict[str, Any]) -> str:
    if "seed_block" in row:
        return str(row["seed_block"])
    if "block" in row:
        return str(row["block"])
    suffix = str(row.get("generator", "")).rpartition("_b")[2]
    return suffix if suffix.isdecimal() else str(row.get("fold_id", 0))


def _preview_row_key(row: dict[str, Any]) -> tuple[int, str, str]:
    return int(row.get("fold_id", 0)), _seed_block(row), str(row["embryo"])


def _gate_field(rows, values) -> dict[str, Any]:
    by_embryo, by_block = {}, {}
    for row, value in zip(rows, values, strict=True):
        by_embryo.setdefault(str(row["embryo"]), []).append(value)
        by_block.setdefault(_seed_block(row), []).append(value)
    return {
        "mean": _finite_mean(values),
        "std": float(np.std(values, ddof=0)) if values and np.all(np.isfinite(values)) else "nonfinite",
        "by_embryo": {key: _finite_mean(items) for key, items in sorted(by_embryo.items())},
        "by_block": {key: _finite_mean(items) for key, items in sorted(by_block.items())},
    }


def dev_gate_preview(
    rows: list[dict[str, Any]],
    generator_names: list[str] | tuple[str, ...],
    l0_name: str,
    g2_thr: dict[str, float],
    thr_cov90: float,
) -> dict[str, Any]:
    """Report per-configuration gates and paired seed-block and embryo means."""
    field_map = {
        "G1": "p1_delta_vs_R_macro",
        "G2_oob": "envelope_oob_macro",
        "G2_overlap": "overlap_lt_p01_real_macro",
        "G3": "p3_local_macro",
        "coverage": "coverage_90_macro",
    }
    paired_l0 = {
        _preview_row_key(row): row.get("p3_local_macro", np.nan)
        for row in rows if str(row.get("generator")) == l0_name
    }

    def gate_pass(value, limit, comparator):
        return isinstance(value, (int, float)) and isinstance(limit, (int, float)) and bool(comparator(value, limit))

    result: dict[str, Any] = {
        "thresholds": {**g2_thr, "p1_delta_vs_R_macro": 0.25, "coverage_90_macro": float(thr_cov90)},
        "replication": "Two seed blocks repeat the same three V_0 embryos.",
        "generators": {},
    }
    for generator in generator_names:
        selected = [
            row for row in rows
            if str(row.get("generator")) in {generator, f"{generator}_b1", f"{generator}_b2"}
        ]
        by_field = {
            label: _gate_field(selected, [float(row.get(key, np.nan)) for row in selected])
            for label, key in field_map.items()
        }
        by_field["G3_L0"] = _gate_field(selected, [float(paired_l0.get(_preview_row_key(row), np.nan)) for row in selected])
        by_field["G1_pass"] = gate_pass(by_field["G1"]["mean"], 0.25, np.less_equal)
        by_field["G2_pass"] = all(
            gate_pass(by_field[label]["mean"], float(g2_thr[field_map[label]]), np.less_equal)
            for label in ("G2_overlap", "G2_oob")
        )
        by_field["G3_pass"] = gate_pass(by_field["G3"]["mean"], by_field["G3_L0"]["mean"], np.less_equal)
        by_field["coverage_pass"] = gate_pass(by_field["coverage"]["mean"], float(thr_cov90), np.greater_equal)
        result["generators"][str(generator)] = by_field
    return result


def _preview_metric(preview: dict[str, Any], key: str) -> float | None:
    candidates = [
        preview.get(key),
        preview.get("metrics", {}).get(key) if isinstance(preview.get("metrics"), dict) else None,
        preview.get("G2_overlap", {}).get("mean") if key == "overlap_lt_p01_real_macro" and isinstance(preview.get("G2_overlap"), dict) else None,
        preview.get("G2_oob", {}).get("mean") if key == "envelope_oob_macro" and isinstance(preview.get("G2_oob"), dict) else None,
    ]
    for value in candidates:
        if value is None:
            continue
        if isinstance(value, str) and value == "nonfinite":
            return float("nan")
        array = np.asarray(value, dtype=np.float64)
        if array.size == 1:
            return float(array.reshape(-1)[0])
        if array.size:
            return float(np.mean(array))
    return None


def g2_stop(preview_c2_c53: dict[str, Any], g2_thr: dict[str, float]) -> dict[str, Any]:
    reasons: list[str] = []
    for key in ("overlap_lt_p01_real_macro", "envelope_oob_macro"):
        value = _preview_metric(preview_c2_c53, key)
        threshold = float(g2_thr[key])
        if value is None or not np.isfinite(value) or not np.isfinite(threshold):
            reasons.append(f"{key}:nonfinite")
        elif value > threshold:
            reasons.append(f"{key}:{value}>{threshold}")
    return {"stop": bool(reasons), "reasons": reasons}


_DEVIATION_WINDOWS = {"10-40": (10., 40.), "50-90": (50., 90.), "100-140": (100., 140.), "150-200": (150., 200.)}
_MOMENT_KEYS = ("sum_x", "sum_y", "sum_x2", "sum_y2", "sum_xy", "n")


def _pair_moments(x: np.ndarray, y: np.ndarray) -> list[dict[str, float]]:
    return [
        {
            "sum_x": float(a.sum()), "sum_y": float(b.sum()), "sum_x2": float(a @ a),
            "sum_y2": float(b @ b), "sum_xy": float(a @ b), "n": len(a),
        }
        for a, b in zip(x.T, y.T, strict=True)
    ]


def _combine_moments(parts) -> list[dict[str, float]]:
    totals = [dict.fromkeys(_MOMENT_KEYS, 0) for _ in range(3)]
    for axes in parts:
        for total, moments in zip(totals, axes, strict=True):
            for key in _MOMENT_KEYS:
                total[key] += moments[key]
    return totals


def _field_moments(axes, kind):
    counts = [axis["n"] for axis in axes]
    values = []
    for axis in axes:
        x, y, xx, yy, xy, n = (axis[key] for key in _MOMENT_KEYS)
        if kind == "nearest_neighbor":
            vx = xx - x * x / n if n else 0.
            vy = yy - y * y / n if n else 0.
            value = (xy - x * y / n) / np.sqrt(vx * vy) if vx > 0. and vy > 0. else float("nan")
        else:
            value = xy / xx if xx > 0. else float("nan")
        values.append(float(value))
    result = {"value": values, "sufficient": axes}
    if kind == "mother_to_child":
        result["pairs"] = counts[0]
    else:
        result["pairs" if kind == "nearest_neighbor" else "rows"] = counts
    return result


def pool_deviation_fields(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Reduce sufficient statistics before computing pooled correlations and slopes."""
    result: dict[str, Any] = {}
    for kind in ("nearest_neighbor", "persistence"):
        keys = dict.fromkeys(key for item in results for key in item[kind])
        result[kind] = {
            key: _field_moments(_combine_moments(
                item[kind][key]["sufficient"] for item in results if key in item[kind]
            ), kind)
            for key in keys
        }
    lineage = _combine_moments(item["mother_to_child"]["sufficient"] for item in results)
    result["mother_to_child"] = _field_moments(lineage, "mother_to_child")
    return result


def deviation_field_diagnostics(
    states: list[FrameState],
    anchors: dict[tuple[str, int], np.ndarray],
    *,
    events: list[dict[str, Any] | DivisionRecord] | None = None,
    max_t_min: float = 200.16,
) -> dict[str, Any]:
    """Compute nearest-neighbor, lineage, and persistence diagnostics for d=x-a."""
    by_key = {(str(state.embryo), int(state.frame)): state for state in states}
    deviations = {
        key: np.asarray(state.pos, dtype=np.float64) - np.asarray(anchors[key], dtype=np.float64)
        for key, state in by_key.items()
    }
    nearest = {name: [] for name in _DEVIATION_WINDOWS}
    for key, state in by_key.items():
        if state.t_min > max_t_min or len(state.pos) < 2:
            continue
        window = next((name for name, (lo, hi) in _DEVIATION_WINDOWS.items() if lo <= state.t_min <= hi), None)
        if window is None:
            continue
        distance = np.linalg.norm(state.pos[:, None, :] - state.pos[None, :, :], axis=2)
        np.fill_diagonal(distance, np.inf)
        k = min(6, len(state.pos) - 1)
        neighbors = np.argpartition(distance, k - 1, axis=1)[:, :k]
        d = deviations[key]
        nearest[window].append(_pair_moments(np.repeat(d, k, axis=0), d[neighbors].reshape(-1, 3)))
    nearest_out = {
        window: _field_moments(_combine_moments(parts), "nearest_neighbor") for window, parts in nearest.items()
    }

    persistence = {}
    for lag in (10, 30):
        parts = []
        for key, state in by_key.items():
            next_key = (key[0], key[1] + lag)
            other = by_key.get(next_key)
            if state.t_min > max_t_min or other is None or other.t_min > max_t_min:
                continue
            follow_index = {name: i for i, name in enumerate(other.attrs.keys)}
            shared = [(i, follow_index[name]) for i, name in enumerate(state.attrs.keys) if name in follow_index]
            if shared:
                start_rows, end_rows = zip(*shared, strict=True)
                parts.append(_pair_moments(deviations[key][list(start_rows)], deviations[next_key][list(end_rows)]))
        persistence[str(lag)] = _field_moments(_combine_moments(parts), "persistence")

    lineage_x, lineage_y = [], []
    embryos = {key[0] for key in by_key}
    for event in events or []:
        if isinstance(event, DivisionRecord):
            if len(embryos) != 1:
                raise ValueError("generated division records require a single rollout")
            embryo, = embryos
            t_div, mother, daughters = event.t_min, event.mother_key, event.daughter_keys
        else:
            if bool(event.get("late_unconfirmed_2f", False)):
                continue
            t_div = float(event.get("t_div_min", event.get("t_min", np.nan)))
            embryo = str(event.get("embryo", ""))
            mother = str(event.get("mother", event.get("mother_key", "")))
            daughters = tuple(event.get("daughter_keys", (event.get("daughter_1"), event.get("daughter_2"))))
        if not np.isfinite(t_div) or t_div > max_t_min:
            continue
        before = [state for state in states if state.embryo == embryo and state.t_min <= t_div and mother in state.attrs.keys]
        if not before:
            continue
        mother_state = max(before, key=lambda state: state.t_min)
        mother_value = deviations[(embryo, mother_state.frame)][mother_state.attrs.keys.index(mother)]
        for daughter in daughters:
            after = [state for state in states if state.embryo == embryo and state.t_min >= t_div and daughter in state.attrs.keys]
            if after:
                child_state = min(after, key=lambda state: state.t_min)
                child_value = deviations[(embryo, child_state.frame)][child_state.attrs.keys.index(daughter)]
                lineage_x.append(mother_value)
                lineage_y.append(child_value)
    lineage = _pair_moments(np.asarray(lineage_x).reshape(-1, 3), np.asarray(lineage_y).reshape(-1, 3))
    return {
        "nearest_neighbor": nearest_out,
        "mother_to_child": _field_moments(lineage, "mother_to_child"),
        "persistence": persistence,
    }


def _single_step_diagnostics(
    data,
    weights_dir: Path,
    variant: str,
    group: str,
    n_samples: int = 400,
    n_z: int = 64,
    c50_weights_dir: Path | None = None,
    *,
    progress: _DiagnosticProgress | None = None,
    repulsion_fit: RepulsionFit | None = None,
) -> dict[str, Any]:
    """Estimate local response and one-step calibration on the held-out V0 frames."""
    train_embryos, v0_embryos = _inner_train_v0_embryos(data)
    train_b2, _ = build_unit_train_tables(
        data.traj_df, data.cells_df, data.events_df, train_embryos, 0, "centered", data.seeds["b1_anonymization_base"]
    )
    v0_b2, _ = build_unit_train_tables(
        data.traj_df, data.cells_df, data.events_df, v0_embryos, 0, "centered", data.seeds["b1_anonymization_base"]
    )
    train = build_training_set(train_b2, {e: data.envelopes_by_embryo[e] for e in train_embryos})
    v0 = build_training_set(v0_b2, {e: data.envelopes_by_embryo[e] for e in v0_embryos})
    config = variant_config(variant)
    _, mig_path = _weight_paths(weights_dir, group, variant, c50_weights_dir)
    metadata = json.loads(mig_path.with_suffix(".json").read_text(encoding="utf-8"))
    deviation_v0 = None
    inference_anchor = None
    if config["migration_input"] == "anchor_deviation":
        inference_anchor = CausalAnchor.fit(train_b2)
        deviation_v0 = build_deviation_set(v0, {embryo: inference_anchor for embryo in v0_embryos})
    use_repulsion = config.get("repulsion", "none") != "none"
    r0_params = repulsion_fit.params() if repulsion_fit is not None and repulsion_fit.r0_um else None
    if use_repulsion and r0_params is None:
        raise ValueError(f"{variant} single-step diagnosis requires fitted repulsion")
    edge_switch = {"edge_deviation": True} if config.get("edge_deviation", False) else {}
    operator = _load_migration_operator(
        group, 128, mig_path, np.asarray(metadata["sigma_z"], dtype=np.float64),
        deviation_input=config["migration_input"] == "anchor_deviation", **edge_switch,
    )
    eligible = np.asarray([
        row for row, frame_idx in enumerate(v0.migration.frame_idx)
        if float(v0.frames[int(frame_idx)].t_min) <= 200.16
        and (deviation_v0 is None or bool(deviation_v0.supervised[row]))
    ], dtype=np.int64)
    if len(eligible) == 0:
        raise ValueError("no eligible single-step rows in the scoring window")
    eligible_rows = set(int(row) for row in eligible)
    rows_by_frame: dict[int, list[tuple[int, int]]] = {}
    for row, (frame, cell) in enumerate(zip(v0.migration.frame_idx, v0.migration.cell_idx, strict=True)):
        if variant in E_VARIANTS or row in eligible_rows:
            rows_by_frame.setdefault(int(frame), []).append((row, int(cell)))
    all_rows = eligible
    rng = np.random.default_rng(20261127)
    chosen = rng.choice(all_rows, size=min(n_samples, len(all_rows)), replace=len(all_rows) < n_samples)
    if progress is not None:
        progress.start(len(chosen))
    beta = np.asarray([-0.0426, -0.0456, -0.0235], dtype=np.float64)
    derivatives: list[np.ndarray] = []
    model_means: list[np.ndarray] = []
    model_stds: list[np.ndarray] = []
    true_deltas: list[np.ndarray] = []
    coverages: list[np.ndarray] = []
    widths: list[np.ndarray] = []
    residual_z: list[np.ndarray] = []
    selected_rows: list[dict[str, Any]] = []
    normal_derivatives: list[np.ndarray] = []
    true_beta = D2_BETA if deviation_v0 is not None else beta
    axis = np.eye(3, dtype=np.float64)

    def slope_summary(values):
        mean = np.mean(values, axis=0)
        return {
            "mean": mean.tolist(), "median": np.median(values, axis=0).tolist(),
            "true_beta": true_beta.tolist(), "ratio_to_true_beta": (mean / true_beta).tolist(),
        }

    def one_position(pos: np.ndarray, state: FrameState, cell: int, moving_cells: np.ndarray, seed: int) -> np.ndarray:
        features = encode_frame(state, group, train.envelope_axes, pos=pos)
        anchor_cen = None
        if inference_anchor is not None:
            anchor_cen, _ = centered_anchor(inference_anchor, state)
        selected_cells = moving_cells if group == "C2" else np.asarray([cell], dtype=np.int64)
        values = _sample_many_z(operator, features, selected_cells, seed, n_z, anchor_cen=anchor_cen)
        column = int(np.flatnonzero(moving_cells == cell)[0]) if group == "C2" else 0
        cell_values = values[:, column, :]
        if use_repulsion:
            disp, _ = repulsion_displacement(pos, state.t_min, moving_cells, r0_params)
            cell_values = cell_values + disp[cell]
        return cell_values

    for sample_no, row in enumerate(chosen):
        frame_idx = int(v0.migration.frame_idx[int(row)])
        cell = int(v0.migration.cell_idx[int(row)])
        state = v0.frames[frame_idx]
        moving_cells = np.asarray([cell_idx for _, cell_idx in rows_by_frame[frame_idx]], dtype=np.int64)
        seed = 20261127 + sample_no * 10000
        base = one_position(state.pos, state, cell, moving_cells, seed)
        plus_values: list[np.ndarray] = []
        minus_values: list[np.ndarray] = []
        for direction in range(3):
            plus_pos = state.pos.copy()
            minus_pos = state.pos.copy()
            plus_pos[cell] += axis[direction]
            minus_pos[cell] -= axis[direction]
            plus_values.append(one_position(plus_pos, state, cell, moving_cells, seed))
            minus_values.append(one_position(minus_pos, state, cell, moving_cells, seed))
        plus = np.stack(plus_values, axis=1)
        minus = np.stack(minus_values, axis=1)
        model_means.append(base.mean(axis=0))
        model_stds.append(base.std(axis=0, ddof=0))
        true = np.asarray(
            (v0.migration.delta if deviation_v0 is None else deviation_v0.delta_d)[int(row)],
            dtype=np.float64,
        )
        true_deltas.append(true)
        lo, hi = np.percentile(base, [5.0, 95.0], axis=0, method="linear")
        coverages.append((true >= lo) & (true <= hi))
        widths.append(hi - lo)
        residual_z.append(np.divide(true - base.mean(axis=0), base.std(axis=0, ddof=0), out=np.full(3, np.nan), where=base.std(axis=0, ddof=0) > 0))
        derivative = np.diagonal(np.mean((plus - minus) / 2.0, axis=0))
        derivatives.append(derivative)
        if repulsion_fit is not None:
            nn_over_r0 = None
            if r0_params is not None and len(state.pos) > 1:
                neighbor = int(knn_neighbors(state.pos, 1)[cell, 0])
                cutoff = r0_at(r0_params, state.t_min)
                if cutoff > 0.:
                    nn_over_r0 = float(np.linalg.norm(state.pos[cell] - state.pos[neighbor]) / cutoff)
                if nn_over_r0 is not None and nn_over_r0 >= 1.:
                    normal_derivatives.append(derivative)
            selected_rows.append({
                "embryo": state.embryo, "frame": state.frame, "row": int(row), "cell_idx": cell,
                "nn_over_r0": nn_over_r0, "model_displacement_mean": base.mean(axis=0).tolist(),
                "true_delta": true.tolist(),
            })
        if progress is not None:
            progress.advance()
    model_mean = np.asarray(model_means)
    model_std = np.asarray(model_stds)
    true_delta = np.asarray(true_deltas)
    std_z = np.mean(model_std, axis=0)
    std_ratio = std_z
    result = {
        "variant": variant,
        "group": group,
        "n_samples": int(len(chosen)),
        "n_z": int(n_z),
        "response_slope": slope_summary(derivatives),
        "single_step": {
            "model_displacement_mean": np.mean(model_mean, axis=0).tolist(),
            "std_z": std_z.tolist(),
            "true_displacement_std": np.std(true_delta, axis=0, ddof=0).tolist(),
            "coverage_90": np.mean(coverages, axis=0).tolist(),
            "width_90_um": np.mean(widths, axis=0).tolist(),
            "residual_z_std": np.nanstd(np.asarray(residual_z), axis=0, ddof=0).tolist(),
            "std_ratio_to_same_variant": std_ratio.tolist(),
        },
    }
    if repulsion_fit is not None:
        result["selected_rows"] = selected_rows
        result["n_response_slope_normal_distance"] = len(normal_derivatives)
        result["response_slope_normal_distance"] = slope_summary(normal_derivatives) if normal_derivatives else None
        if "r0_empty_bin" in repulsion_fit.stop_reasons:
            result["r0_unavailable"] = "r0_empty_bin"
        return _json_finite(result)
    return result


def _persistence_diagnostics(
    data,
    weights_dir: Path,
    variant: str,
    group: str,
    ediv_ab: int,
    ediv_c: int,
    n_samples: int = 32,
    c50_weights_dir: Path | None = None,
) -> dict[str, Any]:
    """Compare lagged deviation slopes for generated and V0 trajectories."""
    train_embryos, v0_embryos = _inner_train_v0_embryos(data)
    train_b2, _ = build_unit_train_tables(
        data.traj_df, data.cells_df, data.events_df, train_embryos, 0, "centered", data.seeds["b1_anonymization_base"]
    )
    train = build_training_set(train_b2, {e: data.envelopes_by_embryo[e] for e in train_embryos})
    generator = _persistence_generator(data, weights_dir, variant, group, ediv_ab, ediv_c, c50_weights_dir)
    registration = {
        "train_embryos": sorted(train_embryos),
        "train_envelopes": {e: data.envelopes_by_embryo[e] for e in train_embryos},
    }
    generator.fit(train_b2, registration, "B2", "centered")
    reference_mean = _reference_mean_by_grid(list(train.frames), min_embryos=3)

    def slope(track_map: dict[str, dict[int, np.ndarray]], lag: int) -> list[float]:
        x_values: list[np.ndarray] = []
        y_values: list[np.ndarray] = []
        for points in track_map.values():
            for frame, value in points.items():
                if frame + lag in points:
                    x_values.append(value)
                    y_values.append(points[frame + lag])
        if not x_values:
            return [float("nan")] * 3
        x = np.asarray(x_values)
        y = np.asarray(y_values)
        denom = np.sum(x * x, axis=0)
        return np.divide(np.sum(x * y, axis=0), denom, out=np.full(3, np.nan), where=denom > 0).tolist()

    true_slopes = {10: [], 30: []}
    generated_slopes = {10: [], 30: []}
    true_dropped_total = 0
    generated_dropped_total = 0
    for embryo in v0_embryos:
        embryo_traj = data.traj_df[data.traj_df["embryo"].astype(str) == str(embryo)]
        embryo_cells = data.cells_df[data.cells_df["embryo"].astype(str) == str(embryo)]
        embryo_events = data.events_df[data.events_df["embryo"].astype(str) == str(embryo)]
        eval_frames = data.eval_frames_df[data.eval_frames_df["embryo"].astype(str) == str(embryo)]
        schedule = [(int(r.stage_min), int(r.frame), float(r.t_min)) for r in eval_frames.itertuples(index=False)]
        test_inputs = build_b2_test_inputs(embryo, embryo_traj, embryo_cells, embryo_events, schedule, frame="centered")
        true_states = [state for state in build_training_set(
            build_unit_train_tables(
                data.traj_df, data.cells_df, data.events_df, [embryo], 0, "centered", data.seeds["b1_anonymization_base"]
            )[0],
            {embryo: data.envelopes_by_embryo[embryo]},
        ).frames]
        true_track, true_dropped = _tracks_by_grid_with_dropped(true_states, reference_mean)
        true_dropped_total += true_dropped
        for lag in (10, 30):
            true_slopes[lag].append(slope(true_track, lag))
        seeds = make_sample_seeds(data.seeds["sampling_base"], 0, 12 if group == "B2" else 13, n_samples)
        for seed in seeds:
            generated = generator.rollout_trajectory(test_inputs, int(seed))
            generated_track, generated_dropped = _tracks_by_grid_with_dropped(generated, reference_mean)
            generated_dropped_total += generated_dropped
            for lag in (10, 30):
                generated_slopes[lag].append(slope(generated_track, lag))
    return {
        "variant": variant,
        "group": group,
        "n_samples": n_samples,
        "reference_keys": int(len(reference_mean)),
        "true_track_points_dropped": int(true_dropped_total),
        "generated_track_points_dropped": int(generated_dropped_total),
        "true": {str(lag): np.nanmean(np.asarray(values), axis=0).tolist() for lag, values in true_slopes.items()},
        "generated": {str(lag): np.nanmean(np.asarray(values), axis=0).tolist() for lag, values in generated_slopes.items()},
    }


def _read_rollout_cache(record: dict[str, Any]) -> dict[str, Any]:
    path = Path(record["path"])
    if sha256_file(path) != record["sha256"]:
        raise ValueError(f"rollout cache sha256 mismatch: {path}")
    with path.open("rb") as handle:
        return pickle.load(handle)


def _truth_frames(data, embryo: str) -> list[FrameState]:
    tables, _ = build_unit_train_tables(
        data.traj_df, data.cells_df, data.events_df, [embryo], 0, "centered", data.seeds["b1_anonymization_base"],
    )
    return list(build_training_set(tables, {embryo: data.envelopes_by_embryo[embryo]}).frames)


def _cached_deviation_fields(config, variant, cache_record, progress):
    data = load_harness_data(config)
    _, v0_embryos, train_b2, _, _, _ = _build_fold0_training(data)
    anchor = CausalAnchor.fit(train_b2)
    cache = _read_rollout_cache(cache_record)
    if progress is not None:
        progress.start(sum(len(entry["full"]) for entry in cache.values()))

    def measure(states, events):
        anchors = {(state.embryo, state.frame): centered_anchor(anchor, state)[0] for state in states}
        return deviation_field_diagnostics(states, anchors, events=events)

    result, truth_fields, generated_fields = {}, [], []
    for embryo in v0_embryos:
        truth = _truth_frames(data, embryo)
        truth_events = data.events_df.loc[data.events_df["embryo"].astype(str) == embryo].to_dict(orient="records")
        true = measure(truth, truth_events)
        generated = []
        record = cache[embryo]
        for states, events_by_frame in zip(record["full"], record["divisions"]["full"], strict=True):
            generated.append(measure(states, [event for _, events in events_by_frame for event in events]))
            if progress is not None:
                progress.advance()
        truth_fields.append(true)
        generated_fields.extend(generated)
        result[embryo] = {"true": true, "generated": generated, "n_samples": len(generated)}
    result["pooled"] = {"truth": pool_deviation_fields(truth_fields), "generated": pool_deviation_fields(generated_fields)}
    return f"{variant}_C2", _json_finite(result)


def _deviation_field_task(
    args: tuple, *, progress: _DiagnosticProgress | None = None,
) -> tuple[str, dict[str, Any]]:
    if len(args) == 3:
        return _cached_deviation_fields(*args, progress)
    config, weights_dir, c50_weights_dir, group, ediv_ab, ediv_c, n_samples = args
    torch.set_num_threads(1)
    data = load_harness_data(config)
    train_embryos, v0_embryos, train_b2, _, train, _ = _build_fold0_training(data)
    if progress is not None:
        progress.start(len(v0_embryos) * n_samples)
    full_anchor = CausalAnchor.fit(train_b2)
    generator = _persistence_generator(data, weights_dir, "c53", group, ediv_ab, ediv_c, c50_weights_dir)
    registration = {
        "train_embryos": sorted(train_embryos),
        "train_envelopes": {e: data.envelopes_by_embryo[e] for e in train_embryos},
    }
    generator.fit(train_b2, registration, "B2", "centered")
    result: dict[str, Any] = {}
    seed_index = 12 if group == "B2" else 13
    for embryo in v0_embryos:
        embryo_tables, _ = build_unit_train_tables(
            data.traj_df, data.cells_df, data.events_df, [embryo], 0, "centered", data.seeds["b1_anonymization_base"]
        )
        true_train = build_training_set(embryo_tables, {embryo: data.envelopes_by_embryo[embryo]})
        true_anchors = {
            (str(state.embryo), int(state.frame)): centered_anchor(full_anchor, state)[0]
            for state in true_train.frames
        }
        embryo_events = [
            row for row in data.events_df.to_dict(orient="records") if str(row.get("embryo")) == str(embryo)
        ]
        true_field = deviation_field_diagnostics(list(true_train.frames), true_anchors, events=embryo_events)
        embryo_traj = data.traj_df[data.traj_df["embryo"].astype(str) == str(embryo)]
        embryo_cells = data.cells_df[data.cells_df["embryo"].astype(str) == str(embryo)]
        eval_frames = data.eval_frames_df[data.eval_frames_df["embryo"].astype(str) == str(embryo)]
        schedule = [(int(r.stage_min), int(r.frame), float(r.t_min)) for r in eval_frames.itertuples(index=False)]
        test_inputs = build_b2_test_inputs(
            embryo, embryo_traj, embryo_cells,
            data.events_df[data.events_df["embryo"].astype(str) == str(embryo)],
            schedule, frame="centered",
        )
        generated_fields: list[dict[str, Any]] = []
        for sample_no, seed in enumerate(make_sample_seeds(data.seeds["sampling_base"], 0, seed_index, n_samples)):
            generated = [dataclasses.replace(state, embryo=f"{embryo}::sample{sample_no}") for state in generator.rollout_trajectory(test_inputs, int(seed))]
            generated_anchors = {
                (str(state.embryo), int(state.frame)): centered_anchor(full_anchor, state)[0]
                for state in generated
            }
            generated_fields.append(deviation_field_diagnostics(generated, generated_anchors))
            if progress is not None:
                progress.advance()
        edge_upgrade_suggested = False
        for window in ("100-140", "150-200"):
            true_values = np.asarray(true_field["nearest_neighbor"][window]["value"], dtype=np.float64)
            learned_values = np.asarray([
                item["nearest_neighbor"][window]["value"] for item in generated_fields
            ], dtype=np.float64)
            learned_mean = np.nanmean(learned_values, axis=0) if learned_values.size else np.full(3, np.nan)
            edge_upgrade_suggested = edge_upgrade_suggested or bool(
                np.any(np.isfinite(true_values) & np.isfinite(learned_mean) & (learned_mean < 0.5 * true_values))
            )
        result[str(embryo)] = {
            "true": true_field,
            "generated": generated_fields,
            "n_samples": n_samples,
            "edge_upgrade_suggested": edge_upgrade_suggested,
        }
    return f"c53_{group}", result


def _json_finite(value):
    if isinstance(value, dict):
        return {key: _json_finite(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_finite(item) for item in value]
    if isinstance(value, (float, np.floating)) and not np.isfinite(value):
        return None
    return value


def _mean_by_stage(samples: pd.DataFrame, inputs) -> dict[int, dict[str, np.ndarray]]:
    means = samples.groupby(["t_min", "cell_key"])[["ap", "lr", "dv"]].mean()
    return {
        int(stage): {str(cell): means.loc[(float(t), cell)].to_numpy(dtype=np.float64) for cell in names}
        for stage, _, t, names in inputs.eval_schedule if stage is not None
    }


def _trajectory_stages(states: list[FrameState], inputs) -> dict[int, dict[str, np.ndarray]]:
    queries, _ = M2Generator._check_grid(None, inputs)
    by_grid = {int(round(state.t_min / DT_MIN)): state for state in states}
    rows: list[tuple[int, str, float, float, float, float]] = []
    for grid, stages in queries.items():
        state = by_grid[grid]
        M2Generator._append_queries(rows, 0, stages, state.attrs.keys, state.pos)
    return _mean_by_stage(pd.DataFrame(rows, columns=SAMPLE_COLUMNS), inputs)


def _stage_mean_drift(truth, generated) -> dict[str, Any]:
    by_embryo = {}
    for embryo, targets in truth.items():
        by_stage = {}
        for stage, cells in targets.items():
            got = generated[embryo][stage]
            squared = [float((got[key] - target) @ (got[key] - target)) for key, target in cells.items() if key in got]
            by_stage[stage] = {
                "rms_um": float(np.sqrt(np.mean(squared))) if squared else None, "n_cells": len(squared),
            }
        stage_rms = [value["rms_um"] for value in by_stage.values() if value["rms_um"] is not None]
        by_embryo[embryo] = {
            "mean_um": float(np.mean(stage_rms)) if stage_rms else None, "by_stage": by_stage,
        }
    means = [value["mean_um"] for value in by_embryo.values() if value["mean_um"] is not None]
    return {"mean_um": float(np.mean(means)) if means else None, "by_embryo": by_embryo}


_E_WINDOWS = {"10-40": (10, 40), "50-90": (50, 90), "100-200": (100, 200)}


def _p3_by_window(blocks: dict[str, Any], variants: list[str]) -> dict[str, Any]:
    result, counts = {}, {}
    for label in ["L0", "R", *variants]:
        source = "c53" if label in {"L0", "R"} else label
        stage_maps = [
            {int(stage): value for stage, value in record[
                label if label in {"L0", "R"} else f"M2_C2_{label}_b{block}"
            ]["p3_local_by_stage"].items()}
            for block in (1, 2)
            for unit in blocks[f"{source}_block{block}"]["units"]
            for record in unit["per_embryo"].values()
        ]
        result[label], counts[label] = {}, {}
        for name, (lo, hi) in _E_WINDOWS.items():
            stages = range(lo, hi + 1, 10)
            per_row = [
                [mapping[s] for s in stages if mapping.get(s) is not None and np.isfinite(mapping[s])]
                for mapping in stage_maps
            ]
            row_means = [np.mean(values) for values in per_row if values]
            result[label][name] = float(np.mean(row_means)) if row_means else None
            counts[label][name] = {"n_stages": sum(map(len, per_row)), "n_rows": len(row_means)}
    return {**result, "_counts": counts}


def _count_rate(n: int, denominator: int) -> dict[str, int | float | None]:
    return {"n": n, "fraction": n / denominator if denominator else None}


def _close_window_summary(stage_records: list[tuple[int, dict[str, Any]]]) -> dict[str, Any]:
    windows = {}
    for label, (lo, hi) in {**_E_WINDOWS, "all": (0, 200)}.items():
        records = [record for stage, record in stage_records if lo <= stage <= hi]
        n_nuclei = sum(record["n_nuclei"] for record in records)
        n_pairs = sum(record["n_pairs"] for record in records)
        n_close_pairs = sum(record["n_close_pairs"] for record in records)
        rows = [event for record in records for event in record["events"]]
        n_close = len(rows)
        fields = ("sister", "anchor_lt_p01", "anchor_lt_r0", "reentry", "nn_switched", "threshold_artifact")
        windows[label] = {
            "n_nuclei": n_nuclei, "n_close_nuclei": n_close, "overlap_rate": n_close / n_nuclei if n_nuclei else None,
            "n_pairs": n_pairs, "n_close_pairs": n_close_pairs, "close_pair_fraction": n_close_pairs / n_pairs if n_pairs else None,
            "classification": {
                key: _count_rate(sum(row["classification"] == key for row in rows), n_close)
                for key in ("boundary", "birth_near", "became_near")
            },
            "boundary_reason": {
                key: _count_rate(sum(row["boundary_reason"] == key for row in rows), n_close)
                for key in ("t0", "gap_first", "gap_near")
            },
            "frames_since_division": {
                key: _count_rate(sum(row["frames_since_division_bin"] == key for row in rows), n_close)
                for key in ("0", "1-3", ">3", "no_division_t0")
            },
            **{
                key: _count_rate(sum(row[key] is True for row in rows), sum(row[key] is not None for row in rows))
                for key in fields
            },
        }
    return windows


def _close_pair_diagnostics(states, stage_frames, thresholds, anchors, sisters, r0_params) -> dict[str, Any]:
    """Classify directed per-nucleus overlap events and count unique undirected pairs."""
    frames = {state.frame: state for state in sorted(states, key=lambda state: state.frame)}
    indexes = {f: {cell: i for i, cell in enumerate(state.attrs.keys)} for f, state in frames.items()}
    first_observed = next(iter(frames))
    first_seen: dict[str, int] = {}
    segment_starts = {}
    start = first_observed
    for f, cells in indexes.items():
        if f - 1 not in frames:
            start = f
        segment_starts[f] = start
        for cell in cells:
            first_seen.setdefault(cell, f)
    stages = sorted(stage_frames)
    query_times = [frames[stage_frames[stage]].t_min for stage in stages]
    query_thresholds = [thresholds[stage] for stage in stages]
    theta = {f: float(np.interp(state.t_min, query_times, query_thresholds)) for f, state in frames.items()}
    neighbors = {}
    histories = {}

    def get_neighbors(f):
        if f not in neighbors:
            neighbors[f] = knn_neighbors(frames[f].pos, 1)[:, 0]
        return neighbors[f]

    def history(left, right, pair):
        if pair not in histories:
            distances = {}
            for f, index in indexes.items():
                if left in index and right in index:
                    p = frames[f].pos
                    distances[f] = float(np.linalg.norm(p[index[left]] - p[index[right]]))
            histories[pair] = distances
        return histories[pair]

    stage_records = {}
    for stage in stages:
        f = stage_frames[stage]
        state = frames[f]
        cutoff = thresholds[stage]
        unique_pairs, close_pairs, events = set(), set(), []
        for i, j in enumerate(get_neighbors(f)):
            if j < 0:
                continue
            cell, neighbor = state.attrs.keys[i], state.attrs.keys[j]
            pair = frozenset((cell, neighbor))
            unique_pairs.add(pair)
            r = float(np.linalg.norm(state.pos[i] - state.pos[j]))
            if r >= cutoff:
                continue
            close_pairs.add(pair)
            distances = history(cell, neighbor, pair)
            f0 = next(iter(distances))
            f_segment = max(f0, segment_starts[f])
            fc = f
            while fc > f_segment and fc - 1 in distances and distances[fc - 1] < theta[fc - 1]:
                fc -= 1

            boundary_reason = None
            if fc > f_segment:
                kind = "became_near"
            elif f_segment > f0:
                before_gap = max(k for k in distances if k < f_segment)
                if distances[before_gap] >= theta[before_gap]:
                    kind = "became_near"
                else:
                    kind, boundary_reason = "boundary", "gap_near"
            elif f0 == first_observed:
                kind, boundary_reason = "boundary", "t0"
            elif f0 - 1 in frames:
                kind = "birth_near"
            else:
                kind, boundary_reason = "boundary", "gap_first"

            first_crossing = next(k for k, d in distances.items() if k <= f and d < theta[k])
            since_division = fc - max(first_seen[cell], first_seen[neighbor])
            if first_seen[cell] == first_seen[neighbor] == first_observed:
                division_bin = "no_division_t0"
            else:
                division_bin = "0" if since_division == 0 else "1-3" if since_division <= 3 else ">3"
            switched = False
            previous_idx = indexes.get(f - 1, {}).get(cell)
            if previous_idx is not None:
                previous_nn = get_neighbors(f - 1)[previous_idx]
                switched = previous_nn >= 0 and frames[f - 1].attrs.keys[previous_nn] != neighbor
            previous_stage = stage - 10
            previous_stage_frame = stage_frames.get(previous_stage)
            prior_r = distances.get(previous_stage_frame)
            artifact = (
                previous_stage >= 10 and prior_r is not None
                and thresholds[previous_stage] <= prior_r < cutoff and r >= prior_r
            )
            anchor_r = float(np.linalg.norm(anchors[f][i] - anchors[f][j]))
            events.append({
                "cell": cell, "neighbor": neighbor, "distance": r, "threshold": float(cutoff),
                "classification": kind, "boundary_reason": boundary_reason, "f0": f0, "f_c": fc,
                "f_segment": f_segment, "reentry": first_crossing < fc, "nn_switched": bool(switched),
                "first_crossing_frame": first_crossing, "birth_distance": distances[f0],
                "previous_distance": distances.get(fc - 1) if fc > f0 else None,
                "previous_threshold": theta.get(fc - 1) if fc > f0 else None,
                "sister": pair in sisters, "anchor_lt_p01": anchor_r < cutoff,
                "anchor_lt_r0": anchor_r < r0_at(r0_params, state.t_min) if r0_params is not None else None,
                "frames_since_division": since_division, "frames_since_division_bin": division_bin,
                "threshold_artifact": bool(artifact),
            })
        stage_records[stage] = {
            "frame": f, "n_nuclei": len(state.pos), "n_pairs": len(unique_pairs),
            "n_close_pairs": len(close_pairs), "events": events,
        }
    return {"stages": stage_records, "windows": _close_window_summary(list(stage_records.items()))}


def _repulsion_trajectory_stats(trajectories, params: RepulsionParams) -> dict[str, Any]:
    steps, magnitudes = [], []
    for sample, states in enumerate(trajectories):
        for frame, following in zip(states, states[1:]):
            if following.frame != frame.frame + 1:
                continue
            following_keys = set(following.attrs.keys)
            moving = np.array([i for i, name in enumerate(frame.attrs.keys) if name in following_keys], dtype=np.int64)
            disp, stats = repulsion_displacement(frame.pos, frame.t_min, moving, params)
            magnitudes.append(np.linalg.norm(disp[moving], axis=1))
            steps.append({
                "embryo": frame.embryo, "sample": sample, "frame": frame.frame, "t_min": frame.t_min,
                **stats, "n_moving": len(moving),
                "fraction_clipped": stats["n_clipped"] / len(moving) if len(moving) else None,
            })
    n_moving = sum(step["n_moving"] for step in steps)
    n_clipped = sum(step["n_clipped"] for step in steps)
    summary = dict.fromkeys(("p50", "p90", "p99", "max"))
    if n_moving:
        values = np.concatenate(magnitudes)
        summary = dict(zip(summary, map(float, [*np.percentile(values, [50, 90, 99]), values.max()]), strict=True))
    return {
        "steps": steps, "n_moving": n_moving, "n_clipped": n_clipped,
        "n_coincident": sum(step["n_coincident"] for step in steps),
        "fraction_clipped": n_clipped / n_moving if n_moving else None,
        "displacement_um": summary,
    }


def _radial_residual_bins(ratio, y, x, alpha) -> dict[str, Any]:
    result = {}
    for key, lo, hi in (("0-0.5", 0., 0.5), ("0.5-0.7", 0.5, 0.7), ("0.7-1.0", 0.7, 1.)):
        selected = (ratio >= lo) & (ratio < hi)
        residual = y[selected] - alpha * x[selected]
        n = len(residual)
        result[key] = {
            "n": n, "mean": float(residual.mean()) if n else None,
            "sem": float(residual.std(ddof=1) / np.sqrt(n)) if n > 1 else None,
        }
    return result


def _flow_probe(operator, state, pos, moving, axes, anchors) -> np.ndarray:
    result = np.zeros_like(pos)
    if len(moving):
        features = encode_frame(state, "C2", axes, pos=pos)
        result[moving] = operator.sample(
            features, moving, torch.Generator().manual_seed(20261231), z_scale=0., anchor_cen=anchors,
        )
    return result


def _r0_crossing_errors(train, deviation, operator, params, draws) -> dict[str, Any]:
    groups: dict[str, list[tuple[float, float]]] = {key: [] for key in ("in→in", "out→in", "in→out", "out→out")}
    by_frame = _migration_rows_by_frame(train)
    skipped_neighbor = skipped_coincident = 0
    for f, noise in draws:
        state = train.frames[f]
        row_by_cell = by_frame.get(f, {})
        moving = np.array(sorted(row_by_cell), dtype=np.int64)
        supervised = {i for i in row_by_cell if deviation.supervised[row_by_cell[i]]}
        if not supervised:
            continue
        clean_pos, noisy_pos = state.pos, state.pos + noise
        cutoff = r0_at(params, state.t_min)
        neighbors = knn_neighbors(clean_pos, 1)[:, 0]
        anchors = deviation.anchor_cen[f]
        dirty_flow = _flow_probe(operator, state, noisy_pos, moving, train.envelope_axes, anchors)
        clean_flow = _flow_probe(operator, state, clean_pos, moving, train.envelope_axes, anchors)
        dirty_rep, _ = repulsion_displacement(noisy_pos, state.t_min, moving, params)
        clean_rep, _ = repulsion_displacement(clean_pos, state.t_min, moving, params)
        dirty_pred, clean_pred = dirty_flow + dirty_rep, clean_flow + clean_rep
        for i in sorted(supervised):
            j = int(neighbors[i])
            if j not in supervised:
                skipped_neighbor += 1
                continue
            dx = clean_pos[i] - clean_pos[j]
            distance = np.linalg.norm(dx)
            if distance <= COINCIDENT_UM:
                skipped_coincident += 1
                continue
            u = dx / distance
            new_distance = np.linalg.norm(noisy_pos[i] - noisy_pos[j])
            old_label = "in" if distance < cutoff else "out"
            new_label = "in" if new_distance < cutoff else "out"
            truth = deviation.delta_d[row_by_cell[i]] - deviation.delta_d[row_by_cell[j]]
            groups[f"{old_label}→{new_label}"].append((
                float((dirty_pred[i] - dirty_pred[j] - truth) @ u),
                float((clean_pred[i] - clean_pred[j] - truth) @ u),
            ))
    bins = {}
    for key, values in groups.items():
        errors = np.asarray(values).reshape(-1, 2)
        bins[key] = {
            "n": len(errors),
            "noisy_mean": float(errors[:, 0].mean()) if len(errors) else None,
            "clean_mean": float(errors[:, 1].mean()) if len(errors) else None,
            "noisy_mse": float(np.square(errors[:, 0]).mean()) if len(errors) else None,
            "clean_mse": float(np.square(errors[:, 1]).mean()) if len(errors) else None,
        }
    return {"bins": bins, "skipped_neighbor": skipped_neighbor, "skipped_coincident": skipped_coincident}


def _anchor_interval_stats(training, deviation, operator, params, draw, *, envelope_axes) -> dict[str, Any]:
    labels = ("0-0.5", "0.5-1", "1-1.5", "1.5+")
    groups: list[list[tuple[float, float]]] = [[] for _ in labels]
    by_frame = _migration_rows_by_frame(training)
    for f in draw:
        state = training.frames[f]
        moving = np.array(sorted(by_frame.get(f, {})), dtype=np.int64)
        if not len(moving):
            continue
        neighbors = knn_neighbors(state.pos, 1)[:, 0]
        cutoff = r0_at(params, state.t_min)
        if cutoff <= 0.:
            continue
        anchor = deviation.anchor_cen[f]
        flow = _flow_probe(operator, state, state.pos, moving, envelope_axes, anchor)
        disp, _ = repulsion_displacement(state.pos, state.t_min, moving, params)
        for i in moving:
            j = neighbors[i]
            if j < 0:
                continue
            dx = state.pos[i] - state.pos[j]
            distance = np.linalg.norm(dx)
            if distance <= COINCIDENT_UM:
                continue
            u = dx / distance
            ratio = np.linalg.norm(anchor[i] - anchor[j]) / cutoff
            index = int(np.searchsorted([0.5, 1., 1.5], ratio, side="right"))
            groups[index].append((float((disp[i] - disp[j]) @ u), float((flow[i] - flow[j]) @ u)))
    result = {}
    for key, values in zip(labels, groups, strict=True):
        projections = np.asarray(values).reshape(-1, 2)
        n = len(projections)
        rep, flow = projections.T
        opposite = (rep * flow) < 0.
        magnitudes = np.minimum(np.abs(rep[opposite]), np.abs(flow[opposite]))
        result[key] = {
            "n": n, "n_opposite": int(opposite.sum()),
            "mean_repulsion": float(rep.mean()) if n else None,
            "mean_flow": float(flow.mean()) if n else None,
            "opposite_fraction": float(opposite.mean()) if n else None,
            "mean_cancellation": float(magnitudes.mean()) if len(magnitudes) else None,
        }
    return result


def _make_stage_plots(output_dir: Path, stage_rows: dict[str, list[dict[str, Any]]]) -> None:
    import matplotlib.pyplot as plt

    for metric, label in (("p1_delta_vs_R", "P1 Δ_R"), ("p3_local", "P3 local")):
        for variant in ("c50", "c51"):
            fig, ax = plt.subplots(figsize=(8, 4.5))
            for key, rows in sorted(stage_rows.items()):
                if not key.startswith(f"{variant}_"):
                    continue
                grouped: dict[int, list[float]] = {}
                for row in rows:
                    grouped.setdefault(int(row["stage"]), []).append(float(row[metric]))
                stages = sorted(grouped)
                ax.plot(stages, [np.mean(grouped[s]) for s in stages], marker=".", label=key.split("_", 2)[1])
            ax.set_xlabel("stage (min)")
            ax.set_ylabel(label)
            ax.legend()
            ax.grid(alpha=0.25)
            fig.tight_layout()
            fig.savefig(output_dir / f"{metric}_{variant}.png", dpi=150)
            plt.close(fig)


def _git_is_ancestor(commit: str, repo_root: Path) -> bool:
    if not commit or not all(ch in "0123456789abcdef" for ch in str(commit).lower()):
        return False
    return subprocess.run(
        ["git", "merge-base", "--is-ancestor", str(commit), "HEAD"],
        cwd=repo_root,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    ).returncode == 0


def _validate_d_inputs(
    config: str | None,
    data,
    c50_weights_dir: Path,
    thr_file: Path,
    precheck_file: Path,
) -> dict[str, Any]:
    del config
    repo_root = Path.cwd()
    precheck = json.loads(precheck_file.read_text(encoding="utf-8"))
    constants = precheck.get("constants", {})
    if constants.get("model") != "deviation" or constants.get("noise") != "iid" or constants.get("beta_set") != "window":
        raise ValueError("precheck must be deviation/iid/window")
    if not np.array_equal(np.asarray(constants.get("beta"), dtype=np.float64), D2_BETA):
        raise ValueError("precheck beta mismatch")
    if not np.array_equal(np.asarray(constants.get("noise_std"), dtype=np.float64), D2_NOISE_STD):
        raise ValueError("precheck noise_std mismatch")
    if precheck.get("d_decision", {}).get("stop"):
        raise RuntimeError("precheck d_decision.stop is true")
    precheck_commit = precheck.get("commit")
    if not _git_is_ancestor(str(precheck_commit), repo_root):
        raise ValueError("precheck commit is not an ancestor of HEAD")
    if not thr_file.is_file():
        raise FileNotFoundError(thr_file)
    threshold = json.loads(thr_file.read_text(encoding="utf-8"))
    for key in ("thr_cov90", "g2_thr"):
        if key not in threshold:
            raise ValueError(f"threshold file missing {key}")
    if not np.isfinite(float(threshold["thr_cov90"])):
        raise ValueError("threshold thr_cov90 is non-finite")
    if not isinstance(threshold["g2_thr"], dict):
        raise ValueError("threshold g2_thr must be a mapping")
    for key in ("envelope_oob_macro", "overlap_lt_p01_real_macro"):
        if key not in threshold["g2_thr"] or not np.isfinite(float(threshold["g2_thr"][key])):
            raise ValueError(f"threshold g2_thr missing or non-finite {key}")
    threshold_sha256 = sha256_file(thr_file)
    if threshold_sha256 != EXPECTED_THR_SHA256:
        raise ValueError("threshold sha256 mismatch")
    threshold_commit = threshold.get("commit")
    if str(threshold_commit) != EXPECTED_THR_COMMIT and not str(threshold_commit).startswith(EXPECTED_THR_COMMIT):
        raise ValueError("threshold generated commit mismatch")
    if not _git_is_ancestor(str(threshold_commit), repo_root):
        raise ValueError("threshold commit is not an ancestor of HEAD")
    c50_records = {}
    for group in ("B2", "C2"):
        div_path, mig_path = _weight_paths(c50_weights_dir, group, "c50")
        if not all(path.is_file() and path.with_suffix(".json").is_file() for path in (div_path, mig_path)):
            raise FileNotFoundError(f"missing c50 weights for {group}")
        migration_metadata = json.loads(mig_path.with_suffix(".json").read_text(encoding="utf-8"))
        expected_seed = 20261130 + 10000 * int(GROUPS[group].generator_idx) + 50
        if int(migration_metadata.get("seed", -1)) != expected_seed:
            raise ValueError(f"c50 migration seed mismatch for {group}")
        c50_records[group] = {
            "division": str(div_path),
            "migration": str(mig_path),
            "division_sha256": sha256_file(div_path),
            "migration_sha256": sha256_file(mig_path),
            "division_metadata": json.loads(div_path.with_suffix(".json").read_text(encoding="utf-8")),
            "migration_metadata": migration_metadata,
        }
    return {
        "precheck": precheck,
        "precheck_sha256": sha256_file(precheck_file),
        "thr_file": str(thr_file.resolve()),
        "thr_sha256": threshold_sha256,
        "thr": threshold,
        "c50": c50_records,
        "commit": get_git_info(repo_root).get("commit"),
        "data_embryos": list(data.embryos),
    }


def _build_fold0_training(data):
    train_embryos, v0_embryos = _inner_train_v0_embryos(data)
    train_b2, _ = build_unit_train_tables(
        data.traj_df, data.cells_df, data.events_df, train_embryos, 0, "centered", data.seeds["b1_anonymization_base"]
    )
    v0_b2, _ = build_unit_train_tables(
        data.traj_df, data.cells_df, data.events_df, v0_embryos, 0, "centered", data.seeds["b1_anonymization_base"]
    )
    train = build_training_set(train_b2, {e: data.envelopes_by_embryo[e] for e in train_embryos})
    v0 = build_training_set(v0_b2, {e: data.envelopes_by_embryo[e] for e in v0_embryos})
    return train_embryos, v0_embryos, train_b2, v0_b2, train, v0


def _window_has_unsupervised(train, deviation, max_t_min: float = 200.16) -> bool:
    return any(
        float(train.frames[int(frame_idx)].t_min) <= max_t_min and not bool(deviation.supervised[row])
        for row, frame_idx in enumerate(train.migration.frame_idx)
    )


class _DiagnosticProgress:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.n_samples: int | None = None
        self.completed = 0

    def _write(self) -> None:
        temp = self.path.with_suffix(".tmp")
        temp.write_text(json.dumps({"completed_samples": self.completed, "n_samples": self.n_samples}) + "\n",
                        encoding="utf-8")
        os.replace(temp, self.path)

    def start(self, n_samples: int) -> None:
        self.n_samples = n_samples
        self._write()

    def advance(self) -> None:
        self.completed += 1
        if self.completed % 10 == 0:
            self._write()

    def finish(self) -> None:
        if self.n_samples is not None:
            self._write()


def _read_diagnostic_progress(path: Path) -> dict[str, Any]:
    try:
        progress = json.loads(path.read_text(encoding="utf-8"))
        completed, total = progress["completed_samples"], progress["n_samples"]
        if type(completed) is int and type(total) is int and 0 <= completed <= total:
            return {"completed_samples": completed, "actual_n_samples": total}
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return {"completed_samples": None, "actual_n_samples": None}


class _DiagnosticFailure(RuntimeError):
    def __init__(self, message: str, child_type: str) -> None:
        super().__init__(message)
        self.child_type = child_type


def _diagnostic_child(target, args, result_path: Path, progress_path: Path | None) -> None:
    try:
        if progress_path is None:
            result = target(*args)
        else:
            progress = _DiagnosticProgress(progress_path)
            result = target(*args, progress=progress)
            progress.finish()
        message = {"ok": True, "result": result}
    except _ERunStop as exc:
        message = {"ok": False, "error": str(exc), "e_status": exc.status, "details": exc.details}
    except BaseException as exc:  # pragma: no cover - exercised through parent error handling
        message = {"ok": False, "error": f"{type(exc).__name__}: {exc}", "child_type": type(exc).__name__}
    result_path.write_text(json.dumps(message), encoding="utf-8")


def run_diagnostic_item(
    path: Path,
    target,
    args: tuple[Any, ...],
    *,
    commit: str,
    weights_sha256: dict[str, str],
    params: dict[str, Any],
    timeout_s: float = 10800.0,
    process_holder: list[Any] | None = None,
    track_progress: bool = False,
) -> dict[str, Any]:
    """Run one diagnostic in an isolated process and cache only matching results."""
    expected = {"commit": commit, "weights_sha256": weights_sha256, "params": params}
    if path.is_file():
        cached = json.loads(path.read_text(encoding="utf-8"))
        if all(cached.get(key) == value for key, value in expected.items()):
            if not params.get("rollout_cache"):
                return cached
            record = cached["result"][1]
            artifact = Path(record["path"])
            if artifact.is_file() and sha256_file(artifact) == record["sha256"]:
                return cached
    path.parent.mkdir(parents=True, exist_ok=True)
    progress_path = path.with_suffix(".progress.json")
    progress_path.unlink(missing_ok=True)
    progress_path.with_suffix(".tmp").unlink(missing_ok=True)
    context = mp.get_context("fork") if "fork" in mp.get_all_start_methods() else mp.get_context("spawn")
    started = time.monotonic()
    loadavg_start = os.getloadavg()
    # Write the result outside the IPC pipe so the child can exit before join,
    # even when a deviation-field result exceeds the pipe buffer.
    with tempfile.TemporaryDirectory(dir=path.parent) as scratch:
        result_path = Path(scratch) / "result.json"
        process = context.Process(target=_diagnostic_child, args=(
            target, args, result_path, progress_path if track_progress else None,
        ))
        process.start()
        if process_holder is not None:
            process_holder.append(process)
        process.join(timeout=float(timeout_s))
        timed_out = process.is_alive()
        if timed_out:
            process.terminate()
            process.join()
        timing = {
            "elapsed_seconds": time.monotonic() - started,
            "loadavg_start": list(loadavg_start),
            "loadavg_end": list(os.getloadavg()),
        }
        progress_path.with_suffix(".tmp").unlink(missing_ok=True)
        progress_record = _read_diagnostic_progress(progress_path)
        if not timed_out:
            if not result_path.is_file() or process.exitcode != 0:
                raise RuntimeError(f"diagnostic exited without a result: {path.name}")
            message = json.loads(result_path.read_text(encoding="utf-8"))
    if timed_out:
        timeout_payload = {
            **expected, **timing, **progress_record, "timed_out": True,
        }
        path.with_name(path.stem + ".timed_out.json").write_text(
            json.dumps(timeout_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        raise TimeoutError(f"diagnostic timed out: {path.name}")
    if not message.get("ok"):
        if "e_status" in message:
            raise _ERunStop(message["e_status"], message["error"], message.get("details"))
        raise _DiagnosticFailure(str(message.get("error")), message.get("child_type", "RuntimeError"))
    payload = {**expected, **timing, **progress_record, "timed_out": False, "result": message["result"]}
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return payload


def _train_c53_migration(
    train,
    v0,
    group: str,
    deviation_train,
    deviation_v0,
    seed: int,
    on_epoch_end=None,
    *,
    edge_deviation: bool = False,
    loss_weighting: str = "row",
) -> tuple[MigrationOperator, list[float], list[dict[str, Any]]]:
    operator = MigrationOperator(group, hidden=128, deviation_input=True, edge_deviation=edge_deviation)
    v0_curve: list[dict[str, Any]] = []

    def callback(epoch: int, net) -> None:
        score = _migration_v0_loss(
            net,
            v0,
            group,
            train=train,
            deviation=dataclasses.replace(deviation_v0, sigma_z=deviation_train.sigma_z.copy()),
        )
        if edge_deviation and not np.isfinite(score):
            raise FloatingPointError(f"non-finite V_0 migration loss at epoch {epoch}")
        v0_curve.append({"epoch": int(epoch), "V_0": float(score)})
        if on_epoch_end is not None:
            on_epoch_end(epoch, net)

    curve = operator.fit(
        train,
        0.5,
        20,
        seed=seed,
        target_mode="clean",
        deviation=deviation_train,
        on_epoch_end=callback,
        loss_weighting=loss_weighting,
    )
    return operator, curve, v0_curve


def run_d(
    config,
    output_dir: Path,
    weights_dir: Path,
    c50_weights_dir: Path,
    thr_file: Path,
    precheck_file: Path,
    ediv_ab: int,
    ediv_c: int,
    *,
    c50_b2_reference: Path | None = None,
) -> dict[str, Any]:
    """Train c53 and evaluate only fold 0, with resumable diagnostics."""
    started = time.monotonic()
    git_info = get_git_info(Path.cwd())
    expected_b2 = (
        None if c50_b2_reference is None
        else json.loads(c50_b2_reference.read_text(encoding="utf-8"))["result"]
    )
    torch.set_num_threads(1)
    data = load_harness_data(config)
    context = _validate_d_inputs(config, data, c50_weights_dir, thr_file, precheck_file)
    train_embryos, v0_embryos, train_b2, v0_b2, train, v0 = _build_fold0_training(data)
    full_anchor = CausalAnchor.fit(train_b2)
    deviation_train = build_deviation_set(train, loo_causal_anchors(train_b2))
    deviation_v0 = build_deviation_set(v0, {embryo: full_anchor for embryo in v0_embryos})
    if _window_has_unsupervised(train, deviation_train) or _window_has_unsupervised(v0, deviation_v0):
        raise RuntimeError("scoring window contains supervised=False deviation rows")
    output_dir.mkdir(parents=True, exist_ok=False)
    weights_dir.mkdir(parents=True, exist_ok=True)
    training_records: dict[str, Any] = {}
    for group, epochs_div in (("B2", ediv_ab), ("C2", ediv_c)):
        seed = 20261130 + 10000 * int(GROUPS[group].generator_idx) + 53
        mig_path = weights_dir / f"mig_{group}_c53.pt"
        mig_meta_path = mig_path.with_suffix(".json")
        if mig_path.is_file() and mig_meta_path.is_file():
            metadata = json.loads(mig_meta_path.read_text(encoding="utf-8"))
            if int(metadata.get("seed", -1)) != seed:
                raise ValueError(f"c53 migration seed mismatch for {group}")
            training_records[group] = metadata
            continue
        train_group = train
        v0_group = v0
        div_path, _ = _weight_paths(c50_weights_dir, group, "c50")
        c50_meta = json.loads((c50_weights_dir / f"mig_{group}_c50.json").read_text(encoding="utf-8"))
        operator, curve, v0_curve = _train_c53_migration(
            train_group,
            v0_group,
            group,
            deviation_train,
            deviation_v0,
            seed,
        )
        assert operator.net is not None
        model = M2Generator(
            group, "m2", "m2", 0, 53, data.embryos, base_c=50,
            epochs_div=epochs_div, migration_input="anchor_deviation",
        )
        metadata = model._expected_migration_metadata(train_embryos, deviation_train.sigma_z)
        metadata.update({
            "train_seconds": float(sum(operator.epoch_seconds)),
            "loss_curve": [float(value) for value in curve],
            "v0_curve": v0_curve,
            "commit": get_git_info(Path.cwd()).get("commit"),
            "precheck_sha256": context["precheck_sha256"],
            "thr_sha256": context["thr_sha256"],
            "dropped_by_window": {"train": deviation_train.dropped_by_window, "V_0": deviation_v0.dropped_by_window},
            "sigma_z": deviation_train.sigma_z.tolist(),
            "division_weights": str(div_path),
            "division_metadata_seed": c50_meta.get("seed"),
        })
        mig_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(operator.net.state_dict(), mig_path)
        mig_meta_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        training_records[group] = metadata
    blocks_started = time.monotonic()
    stage_seconds = {"preparation_and_weights": blocks_started - started}
    weight_hashes = {}
    for variant in ("c50", "c53"):
        weight_hashes[variant] = {}
        for group in ("B2", "C2"):
            division, migration = _weight_paths(weights_dir, group, variant, c50_weights_dir)
            weight_hashes[variant][group] = {"division": sha256_file(division), "migration": sha256_file(migration)}
    inputs = {
        "thr_file": {"path": str(thr_file.resolve()), "sha256": context["thr_sha256"], "commit": context["thr"].get("commit")},
        "precheck": {"path": str(precheck_file.resolve()), "sha256": context["precheck_sha256"]},
    }

    def write_run_manifest(status: str) -> None:
        artifacts = {
            str(path.relative_to(output_dir)): sha256_file(path)
            for path in sorted(output_dir.rglob("*.json"))
            if path.name != "manifest.json"
        }
        write_manifest(
            output_dir, "run_m2_probe_v2", Path.cwd(),
            params={"driver": "d", "config": config, "folds": [0], "ediv_ab": ediv_ab, "ediv_c": ediv_c},
            input_hashes={
                **{record["path"]: record["sha256"] for record in inputs.values()},
                **{f"{variant}/{group}/{kind}": digest for variant, groups in weight_hashes.items()
                   for group, hashes in groups.items() for kind, digest in hashes.items()},
            },
            output_hashes=artifacts,
            extra={"status": status, "stage_seconds": stage_seconds, "elapsed_seconds": time.monotonic() - started},
            git_info={**git_info, "commit": context["commit"]},
        )

    block_tasks = [
        (config, variant, block, weights_dir, c50_weights_dir, ediv_ab, ediv_c)
        for variant in ("c50", "c53")
        for block in (1, 2)
    ]
    raw_blocks: dict[str, Any] = {}
    with ProcessPoolExecutor(max_workers=4) as executor:
        for variant, block, evaluated in executor.map(_evaluate_block_task, block_tasks):
            raw_blocks[f"{variant}_block{block}"] = evaluated
    raw_blocks_path = output_dir / "blocks_raw.json"
    raw_payload = {**raw_blocks, "_meta": {
        "commit": context["commit"], "folds": [0], "weights_sha256": weight_hashes, **inputs,
    }}
    raw_blocks_path.write_text(json.dumps(raw_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    regression_started = time.monotonic()
    stage_seconds["evaluation_blocks"] = regression_started - blocks_started
    baseline_path = Path("runs/run_m2_probe_v2/20261128_000000/probe_v2.json")
    c50_regression: dict[str, Any] = {}
    c50_failures: dict[str, Any] = {}
    if baseline_path.is_file():
        baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
        for block in (1, 2):
            current_rows = raw_blocks[f"c50_block{block}"]["inner"]["rows"]
            baseline_rows = baseline["blocks"][f"c50_block{block}"]["inner"]["rows"]
            result = c50_regression_diff(current_rows, baseline_rows)
            c50_regression[f"c50_block{block}"] = {
                "diff_count": len(result["diffs"]),
                "diffs": result["diffs"][:20],
                "new_fields": result["new_fields"],
            }
            if result["diffs"]:
                c50_failures[f"c50_block{block}"] = result["diffs"]
    gates_started = time.monotonic()
    stage_seconds["c50_regression"] = gates_started - regression_started
    if c50_failures:
        first_block = sorted(c50_failures)[0]
        first_diff = c50_failures[first_block][0]
        (output_dir / "c50_regression_failed.json").write_text(
            json.dumps({"commit": context["commit"], "blocks": c50_failures}, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        (output_dir / "d_summary.json").write_text(
            json.dumps(
                {
                    "commit": context["commit"],
                    "blocks_raw": str(raw_blocks_path.resolve()),
                    "c50_regression": c50_regression,
                    "stopped": f"c50 regression mismatch in {first_block} at {first_diff[0]}",
                    "folds": [0],
                },
                indent=2,
                sort_keys=True,
            ) + "\n",
            encoding="utf-8",
        )
        write_run_manifest("c50_regression_mismatch")
        raise RuntimeError(f"c50 regression mismatch in {first_block} at {first_diff[0]}")
    r1: dict[str, Any] = {group: {} for group in ("B2", "C2")}
    for group in ("B2", "C2"):
        for variant in ("c50", "c53"):
            first = _r1_block_data(raw_blocks[f"{variant}_block1"], group, variant, 1)
            second = _r1_block_data(raw_blocks[f"{variant}_block2"], group, variant, 2)
            r1[group][variant] = r1_decide(first, second, float(context["thr"]["thr_cov90"]))
    r1["summary_C2"] = {variant: r1["C2"][variant]["decision"] for variant in ("c50", "c53")}
    previews: dict[str, Any] = {}
    for group in ("B2", "C2"):
        for variant in ("c50", "c53"):
            name = f"M2_{group}_{variant}"
            selected = [
                dict(row, seed_block=b)
                for b in (1, 2) for row in raw_blocks[f"{variant}_block{b}"]["inner"]["rows"]
                if row["generator"] in {"L0", f"{name}_b{b}"}
            ]
            preview = dev_gate_preview(
                selected,
                [name],
                "L0",
                context["thr"]["g2_thr"],
                float(context["thr"]["thr_cov90"]),
            )
            previews[f"{group}_{variant}"] = preview
    c53_c2_fields = {}
    c53_c2_preview = previews.get("C2_c53", {})
    generator_values = c53_c2_preview.get("generators", {})
    for field, metric in (("envelope_oob_macro", "G2_oob"), ("overlap_lt_p01_real_macro", "G2_overlap")):
        values = [
            details[metric]["mean"]
            for details in generator_values.values()
            if isinstance(details.get(metric, {}).get("mean"), (float, int))
        ]
        c53_c2_fields[field] = float(np.mean(values)) if values else float("nan")
    gate_stop = g2_stop(c53_c2_fields, context["thr"]["g2_thr"])
    absolute_comparison: dict[str, Any] = {group: {} for group in ("B2", "C2")}
    metric_names = (
        "p3_local_macro", "p3_full_macro", "width_90_um_macro", "coverage_90_macro",
        "envelope_oob_macro", "overlap_lt_p01_real_macro",
    )
    for group in ("B2", "C2"):
        for label in ("R", "L0", "L2", "c50", "c53"):
            selected: list[dict[str, Any]] = []
            for block in (1, 2):
                block_name = "c50" if label in {"R", "L0", "L2", "c50"} else "c53"
                rows = raw_blocks[f"{block_name}_block{block}"]["inner"]["rows"]
                if label in {"R", "L0", "L2"}:
                    selected.extend(row for row in rows if row.get("generator") == label)
                else:
                    selected.extend(
                        row for row in rows
                        if row.get("generator") == f"M2_{group}_{label}_b{block}"
                    )
            absolute_comparison[group][label] = {
                "n": len(selected),
                "mean": {
                    metric: _finite_mean([float(row[metric]) for row in selected])
                    for metric in metric_names
                },
                "by_embryo": {
                    embryo: {
                        metric: _finite_mean([float(row[metric]) for row in selected if str(row["embryo"]) == embryo])
                        for metric in metric_names
                    }
                    for embryo in sorted({str(row["embryo"]) for row in selected})
                },
            }
    v0_started = time.monotonic()
    stage_seconds["r1_gates_and_absolute_comparison"] = v0_started - gates_started
    c50_v0_baseline: dict[str, float] = {}
    for group in ("B2", "C2"):
        mig_path = Path(context["c50"][group]["migration"])
        operator = _load_migration_operator(
            group, 128, mig_path,
            np.asarray(context["c50"][group]["migration_metadata"]["sigma_z"], dtype=np.float64),
        )
        assert operator.net is not None
        c50_v0_baseline[group] = _migration_v0_loss(operator.net, v0, group, train=train)
    pre_diag = {
        "commit": context["commit"],
        "blocks_raw": str(raw_blocks_path.resolve()),
        "c50_regression": c50_regression,
        "r1": r1,
        "absolute_comparison": absolute_comparison,
        "training": training_records,
        "dev_gate_preview": previews,
        "g2_stop": gate_stop,
        "c50_v0_baseline": c50_v0_baseline,
        "C1": "unchanged; G1/G2 not judged",
        **inputs,
        "folds": [0],
    }
    (output_dir / "d_pre_diag.json").write_text(json.dumps(pre_diag, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    diagnostics_started = time.monotonic()
    stage_seconds["c50_v0_baseline_and_pre_diag"] = diagnostics_started - v0_started
    status = "diagnostic_failed"
    try:
        diagnostics = _run_d_diagnostics(
            config, output_dir / "diag", weights_dir, c50_weights_dir, ediv_ab, ediv_c,
            context["commit"], weight_hashes, expected_b2,
        )
        summary = {**pre_diag, "blocks": raw_blocks, "diagnostics": diagnostics}
        (output_dir / "d_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        status = "completed"
        return summary
    except TimeoutError:
        status = "diagnostic_timeout"
        raise
    finally:
        stage_seconds["diagnostics"] = time.monotonic() - diagnostics_started
        write_run_manifest(status)


def _run_d_diagnostics(
    config, diag_dir, weights_dir, c50_weights_dir, ediv_ab, ediv_c, commit, weight_hashes, expected_b2,
) -> dict[str, Any]:
    diagnostics: dict[str, Any] = {}
    for variant in ("c50", "c53"):
        for group in ("B2", "C2"):
            item = f"{variant}_{group}_single_step"
            params = {"variant": variant, "group": group, "n_samples": 400 if group == "B2" else 100,
                      "n_z": 64, "max_t_min": 200.16}
            diagnostics[item] = run_diagnostic_item(
                diag_dir / f"{item}.json",
                _single_step_task,
                ((config, weights_dir, c50_weights_dir, variant, group, params["n_samples"], params["n_z"]),),
                commit=commit, weights_sha256=weight_hashes[variant][group], params=params, track_progress=True,
            )
            if item == "c50_B2_single_step" and expected_b2 is not None:
                if json.dumps(diagnostics[item]["result"], sort_keys=True) != json.dumps(expected_b2, sort_keys=True):
                    raise RuntimeError("c50 B2 single-step result differs from the prior run")
    ablation_specs = [
        ("c50", "all_mean"),
        ("c53", "all_mean"),
        ("c53", "migration_mean"),
        ("c53", "no_delta_g2_5"),
    ]
    for variant, sampling_mode in ablation_specs:
        for group in ("B2", "C2"):
            item = f"{variant}_{group}_{sampling_mode}"
            params = {"variant": variant, "group": group, "sampling_mode": sampling_mode, "n_samples": M_DEFAULT}
            diagnostics[item] = run_diagnostic_item(
                diag_dir / f"{item}.json",
                _ablation_task,
                ((config, variant, group, weights_dir, c50_weights_dir, ediv_ab, ediv_c, sampling_mode, params["n_samples"]),),
                commit=commit, weights_sha256=weight_hashes[variant][group], params=params, track_progress=True,
            )
    for group in ("B2", "C2"):
        item = f"c53_{group}_deviation_field"
        params = {"variant": "c53", "group": group, "n_samples": 32, "max_t_min": 200.16}
        diagnostics[item] = run_diagnostic_item(
            diag_dir / f"{item}.json",
            _deviation_field_task,
            ((config, weights_dir, c50_weights_dir, group, ediv_ab, ediv_c, params["n_samples"]),),
            commit=commit, weights_sha256=weight_hashes["c53"][group], params=params, track_progress=True,
        )
    return diagnostics


def run_probe_v2(
    config: str | None,
    output_dir: Path,
    threshold: float,
    weights_dir: Path,
    ediv_ab: int,
    ediv_c: int,
) -> dict[str, Any]:
    torch.set_num_threads(1)
    data = load_harness_data(config)
    weights_dir.mkdir(parents=True, exist_ok=True)
    weight_records = {}
    for group, ediv in (("B2", ediv_ab), ("C2", ediv_c)):
        for variant in ("c50", "c51"):
            weight_records[f"{group}_{variant}"] = _train_operator_weights(data, weights_dir, group, ediv, variant)
    started = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=False)
    raw_blocks: dict[str, Any] = {}
    decisions: dict[str, Any] = {}
    stage_rows: dict[str, list[dict[str, Any]]] = {}
    block_tasks = [
        (config, variant, block, weights_dir, ediv_ab, ediv_c)
        for variant in ("c50", "c51")
        for block in (1, 2)
    ]
    with ProcessPoolExecutor(max_workers=4) as executor:
        block_results = list(executor.map(_evaluate_block_task, block_tasks))
    for variant, block, evaluated in sorted(block_results, key=lambda item: (item[0], item[1])):
        raw_blocks[f"{variant}_block{block}"] = evaluated
        for group in ("B2", "C2"):
            stage_rows[f"{variant}_{group}_block{block}"] = _stage_metrics(
                evaluated, data, f"M2_{group}_{variant}_b{block}"
            )
        rows = pd.DataFrame(evaluated["inner"]["rows"])
        for group in ("B2", "C2"):
            control = f"CTL_{group}mig_{variant}_b{block}"
            experiment = f"M2_{group}_{variant}_b{block}"
            control_rows = rows[rows["generator"] == control].copy()
            group_rows = rows[rows["generator"] == experiment].copy()
            merged = group_rows.merge(control_rows, on=["fold_id", "embryo"], suffixes=("_group", "_control"))
            block_data = {"D": {window: [] for window in ("full", "early", "late")}, "rows": []}
            stages = tuple(range(10, 210, 10))
            for row in merged.to_dict(orient="records"):
                bg = {int(k): float(v) for k, v in row["p1_delta_vs_R_by_stage_group"].items()}
                bc = {int(k): float(v) for k, v in row["p1_delta_vs_R_by_stage_control"].items()}
                for window, use in (("full", stages), ("early", tuple(s for s in stages if 10 <= s <= 40)), ("late", tuple(s for s in stages if 150 <= s <= 200))):
                    block_data["D"][window].append({"embryo": row["embryo"], "W_group": float(np.mean([bg[s] for s in use])), "W_control": float(np.mean([bc[s] for s in use]))})
                block_data["rows"].append({"embryo": row["embryo"], "p3_local_group": row["p3_local_macro_group"], "p3_local_control": row["p3_local_macro_control"], "cov90_group": row["coverage_90_macro_group"]})
            decisions.setdefault(group, {}).setdefault(variant, {})[block] = block_data
    r1 = {group: {variant: r1_decide(decisions[group][variant][1], decisions[group][variant][2], threshold) for variant in ("c50", "c51")} for group in ("B2", "C2")}
    r1["summary_C2"] = r1_summarize(r1["C2"])
    pre_diagnostics = {
        "blocks": raw_blocks,
        "r1": r1,
        "weights": weight_records,
        "elapsed_seconds_to_r1": time.perf_counter() - started,
        "commit": get_git_info(Path.cwd()).get("commit"),
    }
    (output_dir / "probe_v2.json").write_text(
        json.dumps(pre_diagnostics, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8"
    )
    (output_dir / "r1_decision.json").write_text(
        json.dumps(r1, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8"
    )
    if r1["summary_C2"] != "continue":
        raise RuntimeError(f"§8 stop: C2 R1 summary is {r1['summary_C2']}")
    ablations: dict[str, Any] = {}
    ablation_tasks = [
        (config, variant, group, weights_dir, ediv_ab, ediv_c, sampling_mode)
        for variant in ("c50", "c51")
        for group in ("B2", "C2")
        for sampling_mode in ("migration_mean", "all_mean", "no_delta_g2_5")
    ]
    with ProcessPoolExecutor(max_workers=4) as executor:
        for name, result in executor.map(_ablation_task, ablation_tasks):
            ablations[name] = result
    response: dict[str, Any] = {}
    response_tasks = [
        (config, weights_dir, variant, group)
        for variant in ("c50", "c51")
        for group in ("B2", "C2")
    ]
    with ProcessPoolExecutor(max_workers=4) as executor:
        for name, result in executor.map(_single_step_task, response_tasks):
            response[name] = result
    persistence: dict[str, Any] = {}
    persistence_tasks = [
        (config, weights_dir, variant, group, ediv_ab, ediv_c)
        for variant in ("c50", "c51")
        for group in ("B2", "C2")
    ]
    with ProcessPoolExecutor(max_workers=4) as executor:
        for name, result in executor.map(_persistence_task, persistence_tasks):
            persistence[name] = result
    for group in ("B2", "C2"):
        base = np.asarray(response[f"c50_{group}"]["single_step"]["std_z"], dtype=np.float64)
        p1_c50 = np.mean([row["p1_delta_vs_R"] for row in stage_rows[f"c50_{group}_block1"]])
        p1_c51 = np.mean([row["p1_delta_vs_R"] for row in stage_rows[f"c51_{group}_block1"]])
        p3_c50 = np.mean([row["p3_local"] for row in stage_rows[f"c50_{group}_block1"]])
        p3_c51 = np.mean([row["p3_local"] for row in stage_rows[f"c51_{group}_block1"]])
        for variant in ("c50", "c51"):
            current = np.asarray(response[f"{variant}_{group}"]["single_step"]["std_z"], dtype=np.float64)
            response[f"{variant}_{group}"]["single_step"]["std_ratio_c51_to_c50"] = (current / base).tolist()
            response[f"{variant}_{group}"]["response_slope"]["ratio_to_attenuation_upper"] = (
                np.asarray(response[f"{variant}_{group}"]["response_slope"]["ratio_to_true_beta"], dtype=np.float64)
                / np.asarray([0.89, 0.85, 0.93], dtype=np.float64)
            ).tolist()
        ratio = np.asarray(response[f"c51_{group}"]["single_step"]["std_ratio_c51_to_c50"])
        residual = np.asarray(response[f"c51_{group}"]["single_step"]["residual_z_std"])
        contraction = _contraction_label(
            r1[group]["c51"]["decision"], p1_c50, p1_c51, p3_c50, p3_c51, ratio, residual
        )
        response[f"c51_{group}"]["contraction_label"] = bool(contraction)
    diagnostics = {
        "training": weight_records,
        "stage_metrics": stage_rows,
        "rolling_ablation": ablations,
        "single_step": response,
        "persistence": persistence,
    }
    payload = {
        "blocks": raw_blocks,
        "r1": r1,
        "weights": weight_records,
        "diagnostics": diagnostics,
        "elapsed_seconds": time.perf_counter() - started,
        "commit": get_git_info(Path.cwd()).get("commit"),
    }
    _make_stage_plots(output_dir, stage_rows)
    (output_dir / "probe_v2.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    (output_dir / "r1_decision.json").write_text(json.dumps(r1, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    (output_dir / "diagnostics.json").write_text(json.dumps(diagnostics, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    return payload


def _e_test_inputs(data, embryo):
    et = data.traj_df.loc[data.traj_df["embryo"].astype(str) == embryo]
    ec = data.cells_df.loc[data.cells_df["embryo"].astype(str) == embryo]
    ee = data.events_df.loc[data.events_df["embryo"].astype(str) == embryo]
    stages = data.eval_frames_df.loc[data.eval_frames_df["embryo"].astype(str) == embryo]
    schedule = [(int(row.stage_min), int(row.frame), float(row.t_min)) for row in stages.itertuples(index=False)]
    return build_b2_test_inputs(embryo, et, ec, ee, schedule, frame="centered")


def _e_truth_stage_positions(data):
    return _extract_true_stage_positions(data.traj_df, data.eval_frames_df, stages=STAGES_MIN)


class _RecordingM2Generator(M2Generator):
    def _step(self, frame, divisions, disappear, rngs, test_inputs=None):
        self.step_divisions.append((frame.frame, list(divisions)))
        return super()._step(frame, divisions, disappear, rngs, test_inputs)


def _rollout_cache_task(
    config, variant, weights_dir, c50_weights_dir, ediv_c, output_path, *, progress=None,
):
    torch.set_num_threads(1)
    data = load_harness_data(config)
    train_embryos, v0_embryos, train_b2, _, _, _ = _build_fold0_training(data)
    spec, = _diagnostic_specs(data, variant, "C2", weights_dir, 150, ediv_c, "all_mean", c50_weights_dir)
    generator = _RecordingM2Generator(**spec.kwargs)
    generator.fit(train_b2, {
        "train_embryos": sorted(train_embryos),
        "train_envelopes": {e: data.envelopes_by_embryo[e] for e in train_embryos},
    }, "B2", "centered")
    sampling_base = data.seeds["sampling_base"]
    mean_seeds = make_sample_seeds(sampling_base, 0, 13, 2)
    full_seeds = [] if variant == "c50" else make_sample_seeds(sampling_base, 0, 13, 32)
    if progress is not None:
        progress.start(len(v0_embryos) * (2 + len(full_seeds)))

    def generate(inputs, mode, seed):
        generator.sampling_mode = mode
        generator.step_divisions = []
        states = generator.rollout_trajectory(inputs, int(seed))
        if progress is not None:
            progress.advance()
        return states, generator.step_divisions

    cached = {}
    for embryo in v0_embryos:
        inputs = _e_test_inputs(data, embryo)
        mean, mean_div = generate(inputs, "all_mean", mean_seeds[0])
        other, other_div = generate(inputs, "all_mean", mean_seeds[1])
        if pickle.dumps(mean, protocol=pickle.HIGHEST_PROTOCOL) != pickle.dumps(other, protocol=pickle.HIGHEST_PROTOCOL) or mean_div != other_div:
            raise _ERunStop(
                "all_mean_nondeterministic", f"{variant} all_mean differs across seeds for {embryo}",
                {"variant": variant, "embryo": embryo},
            )
        full, full_div = [], []
        for seed in full_seeds:
            states, divisions = generate(inputs, "full", seed)
            full.append(states)
            full_div.append(divisions)
        cached[embryo] = {"all_mean": mean, "full": full, "divisions": {"all_mean": mean_div, "full": full_div}}

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = output_path.with_suffix(".tmp")
    with tmp.open("wb") as handle:
        pickle.dump(cached, handle, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, output_path)
    div, mig = _weight_paths(weights_dir, "C2", variant, c50_weights_dir)
    return f"{variant}_C2_rollouts", {
        "path": str(output_path.resolve()), "sha256": sha256_file(output_path),
        "embryos": v0_embryos, "n_all_mean": len(cached), "n_full": len(cached) * len(full_seeds),
        "weights_sha256": {"division": sha256_file(div), "migration": sha256_file(mig)},
        "seeds": {"all_mean": list(map(int, mean_seeds)), "full": list(map(int, full_seeds))},
        "anchor": "CausalAnchor.fit(full I_0 training tables)" if variant != "c50" else None,
        "all_mean_bitwise_equal": True,
    }


def _e_l0_stage_mean_task(config, *, progress=None):
    torch.set_num_threads(1)
    data = load_harness_data(config)
    _, v0_embryos, train_b2, _, _, _ = _build_fold0_training(data)
    spec = next(spec for spec in m1_baseline_specs() if spec.name == "L0")
    l0 = spec.cls(**spec.kwargs)
    l0.fit(train_b2, {}, spec.fit_mode, "centered")
    seeds = make_sample_seeds(data.seeds["sampling_base"], 0, spec.seed_index, 32)
    if progress is not None:
        progress.start(len(v0_embryos))
    values = {}
    for embryo in v0_embryos:
        inputs = _e_test_inputs(data, embryo)
        means = _mean_by_stage(l0.sample(inputs, 32, seeds), inputs)
        values[embryo] = {stage: {cell: xyz.tolist() for cell, xyz in cells.items()} for stage, cells in means.items()}
        if progress is not None:
            progress.advance()
    return "L0_C2_stage_mean", {"means": values, "seeds": list(map(int, seeds)), "n_samples": 32}


def _e_all_mean_drift_task(config, cache_records, l0, *, progress=None):
    data = load_harness_data(config)
    _, v0_embryos = _inner_train_v0_embryos(data)
    inputs = {e: _e_test_inputs(data, e) for e in v0_embryos}
    truth = {e: _trajectory_stages(_truth_frames(data, e), inputs[e]) for e in v0_embryos}
    l0_means = {
        embryo: {int(stage): {cell: np.asarray(x) for cell, x in cells.items()} for stage, cells in stages.items()}
        for embryo, stages in l0["means"].items()
    }
    result = {"L0": _stage_mean_drift(truth, l0_means)}
    if progress is not None:
        progress.start(len(cache_records) + 1)
        progress.advance()
    for variant, record in cache_records.items():
        cache = _read_rollout_cache(record)
        stages = {e: _trajectory_stages(cache[e]["all_mean"], inputs[e]) for e in v0_embryos}
        result[variant] = _stage_mean_drift(truth, stages)
        if progress is not None:
            progress.advance()
    return "C2_all_mean_drift", result


def _e_fixed_controls_task(config, blocks, variants, ablations, c53_run_dir, c53_migration_mean, *, progress=None):
    data = load_harness_data(config)
    _, v0_embryos, train_b2, _, _, _ = _build_fold0_training(data)
    all_truth = _e_truth_stage_positions(data)
    thresholds = _compute_real_stage_nn_p01(all_truth, data.embryos)
    anchor = CausalAnchor.fit(train_b2)
    if progress is not None:
        progress.start(len(v0_embryos))
    baseline = {"truth": {}, "anchor_table": {}}
    for embryo in v0_embryos:
        states = {state.frame: state for state in _truth_frames(data, embryo)}
        for stage, frame, _, cells in _e_test_inputs(data, embryo).eval_schedule:
            state = states[frame]
            cell_idx = {name: i for i, name in enumerate(state.attrs.keys)}
            a, _ = centered_anchor(anchor, state)
            baseline["anchor_table"].setdefault(embryo, {})[stage] = compute_overlap_rate(
                a[[cell_idx[cell] for cell in cells]], thresholds[stage],
            )
            baseline["truth"].setdefault(embryo, {})[stage] = compute_overlap_rate(
                np.asarray([all_truth[(embryo, stage)][cell] for cell in cells]), thresholds[stage],
            )
        if progress is not None:
            progress.advance()

    def overlap(rows):
        by_embryo = {}
        for row in rows:
            by_embryo.setdefault(str(row["embryo"]), []).append(float(row["overlap_lt_p01_real_macro"]))
        return {
            "mean": _finite_mean([float(row["overlap_lt_p01_real_macro"]) for row in rows]),
            "by_embryo": {embryo: _finite_mean(values) for embryo, values in by_embryo.items()},
        }

    def full_rows(variant, name):
        return [
            row for block in (1, 2) for row in blocks[f"{variant}_block{block}"]["inner"]["rows"]
            if row["generator"] == (f"M2_C2_{variant}_b{block}" if name is None else name)
        ]

    result = {"real_nn_p01": thresholds}
    for label, by_embryo in baseline.items():
        means = {embryo: float(np.mean(list(stages.values()))) for embryo, stages in by_embryo.items()}
        result[label] = {"mean": float(np.mean(list(means.values()))), "by_embryo": means, "by_stage": by_embryo}
    result["R"] = overlap(full_rows("c53", "R"))
    reference = Path(c53_migration_mean["path"])
    if sha256_file(reference) != c53_migration_mean["sha256"]:
        raise ValueError("c53 migration_mean reference changed during the run")
    result["c53_migration_mean_reference"] = c53_migration_mean
    result["variants"] = {}
    for variant in variants:
        controls = {"full": overlap(full_rows(variant, None))}
        for mode in ("all_mean", "migration_mean"):
            item = f"{variant}_C2_{mode}"
            if variant == "c53" or (variant == "c50" and mode == "all_mean"):
                payload = _e_read_json(c53_run_dir / f"diag/{item}.json")["result"][1]
            else:
                payload = ablations.get(item)
            controls[mode] = (
                overlap(payload["rows"]) if payload is not None
                else {"mean": None, "by_embryo": {}, "reason": "no retained c50 migration_mean diagnostic"}
            )
        result["variants"][variant] = controls
    return "C2_fixed_controls", result


def _e_close_pairs_task(config, variant, cache_record, fit_file, *, progress=None):
    data = load_harness_data(config)
    _, v0_embryos, train_b2, _, _, _ = _build_fold0_training(data)
    anchor = CausalAnchor.fit(train_b2)
    cutoffs = _compute_real_stage_nn_p01(_e_truth_stage_positions(data), data.embryos)
    fit = RepulsionFit.from_json(_e_read_json(fit_file))
    params = fit.params() if fit.r0_um else None
    truth = variant == "truth"
    cache = None if truth else _read_rollout_cache(cache_record)
    observed_sisters = sister_pairs(data.events_df) if truth else frozenset()
    if progress is not None:
        progress.start(len(v0_embryos) if truth else sum(len(entry["full"]) for entry in cache.values()))
    combined = []
    by_embryo = {}
    for embryo in v0_embryos:
        inputs = _e_test_inputs(data, embryo)
        if truth:
            tracks = [(_truth_frames(data, embryo), {pair for e, pair in observed_sisters if e == embryo})]
            stages = {stage: frame for stage, frame, _, _ in inputs.eval_schedule}
        else:
            record = cache[embryo]
            tracks = [
                (states, {frozenset(event.daughter_keys) for _, records in divisions for event in records})
                for states, divisions in zip(record["full"], record["divisions"]["full"], strict=True)
            ]
            by_grid, _ = M2Generator._check_grid(None, inputs)
            stages = {stage: grid for grid, queries in by_grid.items() for stage, *_ in queries if stage is not None}
        records, samples = [], []
        for track, sisters in tracks:
            anchors = {state.frame: centered_anchor(anchor, state)[0] for state in track}
            found = _close_pair_diagnostics(track, stages, cutoffs, anchors, sisters, params)
            records.extend(found["stages"].items())
            samples.append(found["stages"])
            if progress is not None:
                progress.advance()
        combined.extend(records)
        by_embryo[embryo] = {"windows": _close_window_summary(records), "samples": samples}
    payload = {"by_embryo": by_embryo, "pooled": _close_window_summary(combined), "real_nn_p01": cutoffs}
    if params is None:
        payload["r0_unavailable"] = "r0_empty_bin"
    return f"{variant}_C2_close_pairs", payload


def _e_p3_task(blocks, variants, *, progress=None):
    if progress is not None:
        progress.start(1)
    result = _p3_by_window(blocks, variants)
    if progress is not None:
        progress.advance()
    return "C2_p3_by_window", result


def _probe_draw(training, rng, n_frames=300):
    eligible = [i for i, frame in enumerate(training.frames) if frame.t_min <= FIT_T_MAX_MIN]
    return rng.choice(eligible, size=min(n_frames, len(eligible)), replace=False).tolist()


def _e_repulsion_stats_task(
    config, variant, weights_dir, cache_record, fit_file, response, out_of_bounds, *, progress=None,
):
    torch.set_num_threads(1)
    data = load_harness_data(config)
    _, v0_embryos, train_b2, v0_b2, train, v0 = _build_fold0_training(data)
    loo = loo_causal_anchors(train_b2)
    full_anchor = CausalAnchor.fit(train_b2)
    v0_anchors = dict.fromkeys(v0_embryos, full_anchor)
    train_dev = build_deviation_set(train, loo)
    v0_dev = build_deviation_set(v0, v0_anchors)
    fit = RepulsionFit.from_json(_e_read_json(fit_file))
    params = fit.params()
    mig = weights_dir / f"mig_C2_{variant}.pt"
    weights = _e_read_json(mig.with_suffix(".json"))
    operator = _load_migration_operator(
        "C2", 128, mig, np.asarray(weights["sigma_z"], dtype=np.float64), deviation_input=True, edge_deviation=True,
    )
    cache = _read_rollout_cache(cache_record)
    if progress is not None:
        progress.start(5)
    generated = _repulsion_trajectory_stats([track for entry in cache.values() for track in entry["full"]], params)
    final_t = {e: max(q[2] for q in _e_test_inputs(data, e).eval_schedule) for e in v0_embryos}
    true = _repulsion_trajectory_stats([
        [state for state in v0.frames if state.embryo == embryo and state.t_min <= final_t[embryo]]
        for embryo in v0_embryos
    ], params)
    if progress is not None:
        progress.advance()
        progress.advance()
    radial = {}
    for label, inputs in (
        ("I_0", fit_inputs(train, loo, train_b2.events)),
        ("V_0", fit_inputs(v0, v0_anchors, v0_b2.events)),
    ):
        rows = _lag_iv_rows(inputs, params)
        radial[label] = _radial_residual_bins(rows.ref_ratio, rows.y, rows.x, params.alpha)
    if progress is not None:
        progress.advance()
    rng = np.random.default_rng(20261231)
    train_draw = _probe_draw(train, rng)
    sampled = [(f, rng.normal(0., 0.5, train.frames[f].pos.shape)) for f in train_draw]
    crossing = _r0_crossing_errors(train, train_dev, operator, params, sampled)
    if progress is not None:
        progress.advance()
    v0_draw = _probe_draw(v0, np.random.default_rng(20261231))
    anchor_groups = _anchor_interval_stats(v0, v0_dev, operator, params, v0_draw, envelope_axes=train.envelope_axes)
    if progress is not None:
        progress.advance()
    return f"{variant}_C2_repulsion_stats", {
        "generated": generated, "truth": true, "radial_residual": radial,
        "cross_r0": crossing, "anchor_intervals": anchor_groups, "response_slope_normal_distance": response,
        "envelope_oob_macro": out_of_bounds,
        "I_0_draw": [(train.frames[f].embryo, train.frames[f].frame) for f in train_draw],
        "V_0_draw": [(v0.frames[f].embryo, v0.frames[f].frame) for f in v0_draw],
        "probe": "z_scale=0 is a deterministic zero-initialized probe. Cross-r0 errors are in-sample on I_0.",
    }


def _run_e_diagnostics(
    config, output_dir, directories, c50_weights_dir, c53_run_dir, ediv_c, commit, hashes,
    candidates, fit_file, fit_sha, blocks, sampling_base, c53_migration_mean,
):
    diag_dir = output_dir / "diag"
    retained = {}
    variants = ["c50", "c53", *candidates]
    aggregate_hashes = {f"{v}/{kind}": digest for v, values in hashes.items() for kind, digest in values.items()}

    def run(name, target, args, variant, n_samples, seeds, **details):
        _check_e_window(output_dir)
        path = diag_dir / f"{name}.json"
        directory = directories.get(variant)
        params = {
            "variant": variant, "weights_dir": str(directory) if directory is not None else None,
            "repulsion_fit": str(fit_file), "repulsion_fit_sha256": fit_sha,
            "n_samples": n_samples, "seeds": seeds, **details,
        }
        payload = run_diagnostic_item(
            path, target, args, commit=commit, weights_sha256=hashes.get(variant, aggregate_hashes),
            params=params, timeout_s=10800, track_progress=True,
        )
        retained[name] = {
            "path": str(path.resolve()), "sha256": sha256_file(path),
            **{key: payload[key] for key in ("params", "elapsed_seconds", "loadavg_start", "loadavg_end",
                                             "completed_samples", "actual_n_samples")},
        }
        _check_e_window(output_dir, last_diagnostic=name)
        return payload["result"][1]

    normal_slopes = {}
    for variant in candidates:
        result = run(
            f"{variant}_C2_single_step", _single_step_task,
            ((config, directories[variant], c50_weights_dir, variant, "C2", 100, 64, fit_file),),
            variant, 100, "20261127 for row selection; 20261127 + 10000 * sample_index for z", n_z=64,
        )
        normal_slopes[variant] = result.get("response_slope_normal_distance")
    generated_seeds = {"sampling_base": sampling_base, "fold_id": 0, "seed_index": 13}
    ablations = {}
    for variant in candidates:
        for mode in ("all_mean", "migration_mean"):
            name = f"{variant}_C2_{mode}"
            ablations[name] = run(
                name, _ablation_task, ((config, variant, "C2", directories[variant], c50_weights_dir, 150, ediv_c, mode, 32),),
                variant, 32, generated_seeds, sampling_mode=mode,
            )
    cache_records = {}
    for variant in variants:
        cache_records[variant] = run(
            f"{variant}_C2_rollouts", _rollout_cache_task,
            (config, variant, directories[variant], c50_weights_dir, ediv_c, diag_dir / "rollouts" / f"{variant}_C2.pkl"),
            variant, 1 if variant == "c50" else 32, generated_seeds, rollout_cache=True,
            anchor="full I_0 training table" if variant != "c50" else None,
        )
    l0 = run(
        "L0_C2_stage_mean", _e_l0_stage_mean_task, (config,), "L0", 32,
        {"sampling_base": sampling_base, "fold_id": 0, "seed_index": 0},
    )
    run("C2_all_mean_drift", _e_all_mean_drift_task, (config, cache_records, l0), None, 1, generated_seeds)
    for variant in variants[1:]:
        run(
            f"{variant}_C2_deviation_field", _deviation_field_task, ((config, variant, cache_records[variant]),),
            variant, 32, generated_seeds,
        )
    run(
        "C2_fixed_controls", _e_fixed_controls_task,
        (config, blocks, variants, ablations, c53_run_dir, c53_migration_mean),
        None, 32, generated_seeds, c53_migration_mean_reference=c53_migration_mean,
    )
    for variant in ["truth", *variants[1:]]:
        run(
            f"{variant}_C2_close_pairs", _e_close_pairs_task, (config, variant, cache_records.get(variant), fit_file),
            variant, 1 if variant == "truth" else 32, None if variant == "truth" else generated_seeds,
        )
    run("C2_p3_by_window", _e_p3_task, (blocks, variants), None, 32, {"seed_blocks": [13, 16]})
    out_of_bounds = {
        v: _finite_mean([
            row["envelope_oob_macro"] for b in (1, 2) for row in blocks[f"{v}_block{b}"]["inner"]["rows"]
            if row["generator"] == f"M2_C2_{v}_b{b}"
        ])
        for v in candidates
    }
    for variant in candidates:
        if variant in {"c55", "c56"}:
            run(
                f"{variant}_C2_repulsion_stats", _e_repulsion_stats_task,
                (config, variant, directories[variant], cache_records[variant], fit_file, normal_slopes, out_of_bounds),
                variant, 32, {**generated_seeds, "probe_frame_seed": 20261231}, n_probe_frames=300,
            )
    return retained


E_C50_SHA256 = {
    "B2": {
        "division": "90928482f4f97236217562a1b4847674ccdd51a62fde3b1e49b7b29102769826",
        "migration": "afb67f8f9f5806d705ff39dd0c4b61ac194f795112bf8af990eba63eeffda783",
    },
    "C2": {
        "division": "0555c209d9015af02880fce7cf228376cc7201854615b543c99c384a65b19b1c",
        "migration": "b473667b792c720bf67babb8dcb7685b2df829670a4bcc6555657086b930f717",
    },
}
E_C53_COMMIT = "a50e0f2fc72848291011794b5c9598b541c948f0"
E_C53_SHA256 = {
    "blocks_raw.json": "2b0427822babb3ac1690ddee43f7f330f85942f62a616c134d670554beb78807",
    "mig_C2_c53.pt": "12540e9d741fa04cbb18a969da1697dc9f50133e22c3c2540f1c3216beff9142",
    "diag/c53_C2_all_mean.json": "b27199e2749d1071e60b4e43f2415f3fe996b0d2a9c334d2797078b5e0b7ef9d",
    "diag/c50_C2_all_mean.json": "c214cf67611aa60aebe0c8de1660db49e23faa4862cdb0fa59c3131e8bcd11be",
}


class _ERunStop(RuntimeError):
    """An E stop whose status and details must survive diagnostic processes."""

    def __init__(self, status: str, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(status, message, details)
        self.status = status
        self.message = message
        self.details = details or {}

    def __str__(self) -> str:
        return self.message


def _e_write_json(path: Path, value) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _e_read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _e_json_equal(a, b) -> bool:
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def _validate_e_inputs(config, data, c50_weights_dir, c53_weights_dir, c53_run_dir, thr_file, precheck_file):
    context = _validate_d_inputs(config, data, c50_weights_dir, thr_file, precheck_file)
    for group, expected in E_C50_SHA256.items():
        checked = context["c50"][group]
        for kind, digest in expected.items():
            actual = checked[f"{kind}_sha256"]
            if actual != digest:
                raise ValueError(f"c50 {group} {kind} sha256 mismatch: {actual} != {digest}")
    git = get_git_info(Path.cwd())
    if git["dirty"] is not False or not git["commit"] or git["commit"] != context["commit"]:
        raise ValueError("run_e requires a clean worktree and a stable HEAD")
    references = {}
    for name, expected in E_C53_SHA256.items():
        root = c53_weights_dir if name == "mig_C2_c53.pt" else c53_run_dir
        path = root / name
        actual = sha256_file(path)
        if actual != expected:
            raise ValueError(f"c53 reference sha256 mismatch for {path}: {actual} != {expected}")
        references[name] = {"path": str(path.resolve()), "sha256": actual}
    blocks = _e_read_json(c53_run_dir / "blocks_raw.json")
    if blocks.get("_meta", {}).get("commit") != E_C53_COMMIT:
        raise ValueError("c53 blocks reference commit mismatch")
    return context, git, references, blocks


def _save_e_fit(result: RepulsionFit, weights_dir: Path, output_dir: Path) -> Path:
    weight_file = weights_dir / "repulsion_fit_C2.json"
    output_file = output_dir / "repulsion_fit.json"
    if weight_file.exists():
        existing = _e_read_json(weight_file)
        current = result.to_json()
        if not _e_json_equal(
            {k: v for k, v in existing.items() if k != "boot_seconds"},
            {k: v for k, v in current.items() if k != "boot_seconds"},
        ):
            raise ValueError("repulsion_fit_C2.json differs from this training-fold fit")
    else:
        _e_write_json(weight_file, result.to_json())
    # Reuse the already-recorded payload, including its original timing, so
    # weight metadata remains bound to the exact fit bytes across new runs.
    output_file.write_bytes(weight_file.read_bytes())
    return output_file


def _knn_noise_change(train) -> dict[str, Any]:
    rng = np.random.default_rng(20261231)
    totals = {label: np.zeros(4, dtype=np.int64) for label in (*_E_WINDOWS, "all")}
    for state in train.frames:
        if state.t_min > FIT_T_MAX_MIN:
            continue
        clean = knn_neighbors(state.pos)
        noisy_pos = state.pos + rng.normal(0., 0.5, state.pos.shape)
        noisy = knn_neighbors(noisy_pos)
        changed_cells = np.any(np.sort(clean, axis=1) != np.sort(noisy, axis=1), axis=1)
        disappeared = np.all(clean[:, :, None] != noisy[:, None, :], axis=2) & (clean >= 0)
        counts = np.array([len(clean), changed_cells.sum(), (clean >= 0).sum(), disappeared.sum()])
        totals["all"] += counts
        for label, (lo, hi) in _E_WINDOWS.items():
            if lo <= state.t_min <= hi:
                totals[label] += counts
    return {
        key: {"n_cells": n, "n_edges": e, "changed_cells": _count_rate(n_changed, n),
              "changed_directed_edges": _count_rate(e_changed, e)}
        for key, values in totals.items()
        for n, n_changed, e, e_changed in [tuple(map(int, values))]
    }


class _ETraining(NamedTuple):
    train: Any
    v0: Any
    deviation_train: Any
    deviation_v0: Any
    fit: RepulsionFit
    fit_sha256: str
    embryos: list[str]
    train_embryos: list[str]
    weights_dir: Path
    c50_weights_dir: Path
    ediv_c: int
    commit: str
    precheck_sha256: str
    thr_sha256: str
    cancel_file: Path


def _train_e_candidate(args: tuple[str, _ETraining]) -> tuple[str, dict[str, Any]]:
    variant, task = args

    def check_cancellation(*_):
        if task.cancel_file.exists():
            raise InterruptedError(f"{variant} stopped at an epoch boundary after a sibling training failure")

    check_cancellation()
    torch.set_num_threads(1)
    variant_cfg = variant_config(variant)
    switches = _e_generator_switches(task.weights_dir, "C2", variant)
    gen = M2Generator(
        "C2", "m2", "m2", 0, variant_cfg["c"], task.embryos, base_c=50, epochs_div=task.ediv_c,
        migration_input=variant_cfg["migration_input"], **switches,
    )
    with_repulsion = task.fit if variant_cfg.get("repulsion", "none") != "none" else None
    deviation_train, deviation_v0 = task.deviation_train, task.deviation_v0
    if with_repulsion is not None:
        params = with_repulsion.params()
        deviation_train = residual_deviation(task.train, deviation_train, params)
        deviation_v0 = residual_deviation(task.v0, deviation_v0, params)
    seed = 20261130 + 10000 * GROUPS["C2"].generator_idx + variant_cfg["c"]
    if seed != gen._seed(variant_cfg["c"]):
        raise ValueError(f"{variant} migration seed does not match the generator")
    expected = gen._expected_migration_metadata(task.train_embryos, deviation_train.sigma_z, with_repulsion)
    if with_repulsion is not None:
        expected["repulsion_fit_sha256"] = task.fit_sha256
    div, mig = _weight_paths(task.weights_dir, "C2", variant, task.c50_weights_dir)
    meta = mig.with_suffix(".json")
    if mig.exists() or meta.exists():
        if not mig.is_file() or not meta.is_file():
            raise ValueError(f"incomplete migration weight and metadata pair for {variant}")
        record = _e_read_json(meta)
        for key, value in expected.items():
            if key not in record or not _e_json_equal(record[key], value):
                raise ValueError(f"{variant} reused migration weight metadata mismatch for {key}")
        return variant, record

    try:
        operator, loss, v0_loss = _train_c53_migration(
            task.train, task.v0, "C2", deviation_train, deviation_v0, seed,
            on_epoch_end=check_cancellation,
            edge_deviation=variant_cfg.get("edge_deviation", False), loss_weighting=variant_cfg.get("loss_weighting", "row"),
        )
        if not np.isfinite(loss).all() or not all(np.isfinite(row["V_0"]) for row in v0_loss):
            raise FloatingPointError(f"non-finite migration or V_0 loss in {variant}")
    except (ValueError, FloatingPointError) as exc:
        if isinstance(exc, FloatingPointError) or "no supervised rows" in str(exc):
            raise _ERunStop("training_failed", str(exc), {"variant": variant, "cause_type": type(exc).__name__}) from exc
        raise
    check_cancellation()
    assert operator.net is not None
    c50_metadata = _e_read_json(task.c50_weights_dir / "mig_C2_c50.json")
    record = {
        **expected,
        "train_seconds": float(sum(operator.epoch_seconds)),
        "loss_curve": [float(value) for value in loss],
        "v0_curve": v0_loss,
        "commit": task.commit,
        "precheck_sha256": task.precheck_sha256,
        "thr_sha256": task.thr_sha256,
        "dropped_by_window": {"train": deviation_train.dropped_by_window, "V_0": deviation_v0.dropped_by_window},
        "sigma_z": deviation_train.sigma_z.tolist(),
        "division_weights": str(div),
        "division_metadata_seed": c50_metadata.get("seed"),
        "v0_loss_weighting": "row",
    }
    _write_weight(mig, operator.net.state_dict(), record)
    return variant, record


def _block_row_index(block, block_number, generator_names):
    rows = {}
    for row in block["inner"]["rows"]:
        name = row["generator"]
        if name not in generator_names:
            continue
        key = (int(row["fold_id"]), block_number, str(row["embryo"]), str(name))
        if key in rows:
            raise ValueError(f"duplicate evaluation row {key}")
        rows[key] = row
    return rows


def _verify_e_baseline_rows(blocks, references, candidates, v0_embryos):
    failures, checks = {}, {}
    for variant in candidates:
        for b in (1, 2):
            key = f"{variant}_block{b}"
            candidate = f"M2_C2_{variant}_b{b}"
            names = {"L0", "R", candidate}
            expected = {(0, b, e, name) for e in v0_embryos for name in names}
            ref_expected = {row_key for row_key in expected if row_key[-1] in {"L0", "R"}}
            try:
                got = _block_row_index(blocks[key], b, names)
                ref = _block_row_index(references[f"c53_block{b}"], b, {"L0", "R"})
                if set(got) != expected or set(ref) != ref_expected or len(blocks[key]["inner"]["rows"]) != len(expected):
                    raise ValueError(f"{key} expected exactly L0, R and candidate rows for the three V_0 embryos")
                differences = [
                    {"row": row_key, "reference": row, "actual": got[row_key]}
                    for row_key, row in ref.items() if not _e_json_equal(row, got[row_key])
                ]
                if differences:
                    failures[key] = differences
                checks[key] = {"match": not differences, "n_compared": len(ref)}
            except (KeyError, ValueError) as exc:
                failures[key] = {"error": str(exc)}
    return checks, failures


def _e_preview(blocks, candidates, limits):
    previews, baseline_rows = {}, []
    for b in (1, 2):
        baseline_rows.extend(
            dict(row, seed_block=b) for row in blocks[f"c53_block{b}"]["inner"]["rows"] if row["generator"] in {"L0", "R"}
        )
    for group, variants in (("C2", ["c50", "c53", *candidates]), ("B2", ["c50", "c53"])):
        previews[group] = {}
        for variant in variants:
            name = f"M2_{group}_{variant}"
            rows = [
                dict(row, seed_block=b)
                for b in (1, 2) for row in blocks[f"{variant}_block{b}"]["inner"]["rows"]
                if row["generator"] in {"L0", f"{name}_b{b}"}
            ]
            previews[group][variant] = dev_gate_preview(
                rows, [name], "L0", limits["g2_thr"], limits["thr_cov90"],
            )["generators"][name]
    previews["C2"].update(dev_gate_preview(
        baseline_rows, ["L0", "R"], "L0", limits["g2_thr"], limits["thr_cov90"],
    )["generators"])
    return previews


def _e_weight_hashes(directories, c50_weights_dir):
    return {
        variant: {
            kind: sha256_file(path)
            for kind, path in zip(("division", "migration"), _weight_paths(directory, "C2", variant, c50_weights_dir), strict=True)
        }
        for variant, directory in directories.items()
    }


def _mark_e_window_exhausted(output_dir: Path) -> None:
    path = output_dir / "manifest.json"
    manifest = _e_read_json(path)
    manifest["extra"]["status"] = "window_exhausted"
    _e_write_json(path, manifest)


def _check_e_window(output_dir: Path, *, last_diagnostic: str | None = None) -> None:
    manifest = _e_read_json(output_dir / "manifest.json")
    if manifest["extra"].get("status") == "window_exhausted":
        raise _ERunStop("window_exhausted", "stopped at a diagnostic boundary", {"last_diagnostic": last_diagnostic})


def run_e(config, output_dir, weights_dir, c50_weights_dir, c53_weights_dir, c53_run_dir, thr_file, precheck_file, ediv_c):
    """Run the E protocol for C2 and fold 0 using the pinned D references."""
    started = stage_started = time.monotonic()
    stage = "0_input_validation"
    torch.set_num_threads(1)
    data = load_harness_data(config)
    context, git, references, reference_blocks = _validate_e_inputs(
        config, data, c50_weights_dir, c53_weights_dir, c53_run_dir, thr_file, precheck_file,
    )
    output_dir.mkdir(parents=True, exist_ok=False)
    stages: dict[str, float] = {}
    commit = git["commit"]
    input_records = {
        "thr_file": {"path": str(thr_file.resolve()), "sha256": context["thr_sha256"]},
        "precheck": {"path": str(precheck_file.resolve()), "sha256": context["precheck_sha256"]},
    }
    status = "failed_other"
    error = None
    hashes = {}

    def next_stage(name):
        nonlocal stage, stage_started
        now = time.monotonic()
        stages[stage] = now - stage_started
        stage, stage_started = name, now

    def manifest(final_status, error_details=None):
        outputs = {
            str(path.relative_to(output_dir)): sha256_file(path)
            for path in sorted(output_dir.rglob("*"))
            if path.is_file() and path.name != "manifest.json" and path.suffix != ".tmp"
        }
        extra = {
            "stage_seconds": stages, "elapsed_seconds": time.monotonic() - started,
            "c53_reference_commit": E_C53_COMMIT, "weights_sha256": hashes,
        }
        if final_status is not None:
            extra["status"] = final_status
        if error_details is not None:
            extra["error"] = error_details
        write_manifest(
            output_dir, "run_m2_probe_v2", Path.cwd(),
            params={"driver": "e", "config": config, "folds": [0], "ediv_c": ediv_c},
            input_hashes={
                **{record["path"]: record["sha256"] for record in [*input_records.values(), *references.values()]},
                **{str(Path(record[kind]).resolve()): record[f"{kind}_sha256"]
                   for record in context["c50"].values() for kind in ("division", "migration")},
            },
            output_hashes=outputs, extra=extra, git_info=git,
        )

    try:
        next_stage("1_repulsion_fit")
        weights_dir.mkdir(parents=True, exist_ok=True)
        train_embryos, v0_embryos, train_b2, _, train, v0 = _build_fold0_training(data)
        loo = loo_causal_anchors(train_b2)
        inputs = fit_inputs(train, loo, train_b2.events)
        try:
            fit = fit_repulsion(inputs)
        except TimeoutError as exc:
            raise _ERunStop("bootstrap_timeout", str(exc), {"cause_type": type(exc).__name__}) from exc
        fit_file = _save_e_fit(fit, weights_dir, output_dir)
        fit_sha = sha256_file(fit_file)
        stages["bootstrap_seconds"] = fit.boot_seconds
        candidates = ["c54"] if fit.stop_reasons else list(E_VARIANTS)

        next_stage("1b_knn_noise_change")
        knn_change = _knn_noise_change(train)
        _e_write_json(output_dir / "knn_noise_change.json", knn_change)

        next_stage("2_training")
        full_anchor = CausalAnchor.fit(train_b2)
        deviation_train = build_deviation_set(train, loo)
        deviation_v0 = build_deviation_set(v0, {embryo: full_anchor for embryo in v0_embryos})
        with tempfile.TemporaryDirectory(dir=output_dir) as scratch:
            cancel_file = Path(scratch) / "cancel_training"
            training_task = _ETraining(
                train, v0, deviation_train, deviation_v0, fit, fit_sha, list(data.embryos), train_embryos,
                weights_dir, c50_weights_dir, ediv_c, commit, context["precheck_sha256"], context["thr_sha256"], cancel_file,
            )
            with ProcessPoolExecutor(max_workers=3) as executor:
                futures = [executor.submit(_train_e_candidate, (variant, training_task)) for variant in candidates]
                training = {}
                try:
                    for future in as_completed(futures):
                        variant, record = future.result()
                        training[variant] = record
                except BaseException:
                    cancel_file.touch()
                    for future in futures:
                        future.cancel()
                    raise
        directories = {"c50": c50_weights_dir, "c53": c53_weights_dir, **dict.fromkeys(candidates, weights_dir)}
        hashes = _e_weight_hashes(directories, c50_weights_dir)

        next_stage("3_default_path_regression")
        diag_dir = output_dir / "diag"
        regressions = {}
        for variant in ("c53", "c50"):
            name = f"{variant}_C2_all_mean"
            found = run_diagnostic_item(
                diag_dir / f"regress_{name}.json", _ablation_task,
                ((config, variant, "C2", directories[variant], c50_weights_dir, 150, ediv_c, "all_mean", 32),),
                commit=commit, weights_sha256=hashes[variant],
                params={"variant": variant, "group": "C2", "sampling_mode": "all_mean", "n_samples": 32},
                timeout_s=10800, track_progress=True,
            )
            reference_path = c53_run_dir / f"diag/{name}.json"
            expected = _e_read_json(reference_path)["result"]
            if not _e_json_equal(found["result"], expected):
                _e_write_json(output_dir / "default_path_regression_failed.json", {
                    "item": name, "expected": expected, "actual": found["result"], "reference": str(reference_path),
                })
                raise _ERunStop("input_or_regression_failed", f"default path mismatch for {name}")
            regressions[variant] = {"match": True, "reference": str(reference_path)}

        next_stage("4_blocks")
        tasks = [(config, variant, b, weights_dir, c50_weights_dir, ediv_c) for variant in candidates for b in (1, 2)]
        with ProcessPoolExecutor(max_workers=3) as executor:
            blocks = {f"{variant}_block{b}": value for variant, b, value in executor.map(_evaluate_e_block, tasks)}
        raw_path = output_dir / "blocks_raw.json"
        _e_write_json(raw_path, {**blocks, "_meta": {
            "commit": commit, "folds": [0], "weights_sha256": hashes, **input_records,
            "repulsion_fit_sha256": fit_sha, "c53_reference": {"commit": E_C53_COMMIT, **references["blocks_raw.json"]},
        }})
        # Compare the persisted form on both sides: stage keys are JSON strings.
        blocks = _e_read_json(raw_path)
        del blocks["_meta"]
        baseline_checks, mismatches = _verify_e_baseline_rows(blocks, reference_blocks, candidates, v0_embryos)
        if mismatches:
            _e_write_json(output_dir / "baseline_rows_mismatch.json", mismatches)
            raise _ERunStop("input_or_regression_failed", "L0 or R evaluation rows differ from the pinned reference")

        next_stage("5_preview")
        all_blocks = {**reference_blocks, **blocks}
        preview = _e_preview(all_blocks, candidates, context["thr"])
        preliminary = {
            "commit": commit, "folds": [0], "candidates": candidates, "repulsion_stop": list(fit.stop_reasons),
            "repulsion_fit": fit.to_json(), "repulsion_fit_sha256": fit_sha, "blocks_raw": str(raw_path),
            "preview": preview, "thresholds": context["thr"]["g2_thr"] | {"G1": 0.25, "coverage": context["thr"]["thr_cov90"]},
            "training": training, "knn_noise_change": knn_change,
            "replication": "The six rows repeat three V_0 embryos across two seed blocks.",
            "L0_R_regression": baseline_checks, "default_path_regression": regressions,
        }
        _e_write_json(output_dir / "e_pre_diag.json", preliminary)
        if any(
            fields[key]["mean"] == "nonfinite"
            for group in preview.values() for fields in group.values()
            for key in ("G1", "G2_oob", "G2_overlap", "G3", "G3_L0", "coverage")
        ):
            raise _ERunStop("nonfinite_preview", "a fold-0 development preview metric is non-finite")

        next_stage("6_diagnostics")
        migration_mean_ref = c53_run_dir / "diag/c53_C2_migration_mean.json"
        c53_migration_mean = {"path": str(migration_mean_ref.resolve()), "sha256": sha256_file(migration_mean_ref)}
        input_records["c53_migration_mean"] = c53_migration_mean
        manifest(None)
        diagnostics = _run_e_diagnostics(
            config, output_dir, directories, c50_weights_dir, c53_run_dir, ediv_c, commit, hashes,
            candidates, fit_file, fit_sha, all_blocks, data.seeds["sampling_base"], c53_migration_mean,
        )
        _check_e_window(output_dir, last_diagnostic=next(reversed(diagnostics), None))
        summary = {**preliminary, "diagnostics": diagnostics}
        _e_write_json(output_dir / "e_summary.json", summary)
        status = "completed_c54_only_repulsion_stop" if fit.stop_reasons else "completed"
        return summary
    except _ERunStop as exc:
        status = exc.status
        error = {"type": type(exc).__name__, "message": str(exc), "step": stage, **exc.details}
        if status == "window_exhausted":
            return {"status": status, "candidates": candidates}
        raise
    except TimeoutError as exc:
        status = "diagnostic_timeout" if stage == "6_diagnostics" or stage == "3_default_path_regression" else "failed_other"
        error = {"type": type(exc).__name__, "message": str(exc), "step": stage}
        raise
    except BaseException as exc:
        error_type = exc.child_type if isinstance(exc, _DiagnosticFailure) else type(exc).__name__
        error = {"type": error_type, "message": str(exc), "step": stage}
        raise
    finally:
        stages[stage] = time.monotonic() - stage_started
        manifest(status, error)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--driver", choices=("probe_v2", "d", "e"), default="probe_v2")
    parser.add_argument("--config", default=None)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--c53-run-dir", type=Path)
    parser.add_argument("--c53-weights-dir", type=Path)
    parser.add_argument("--mark-window-exhausted", type=Path)
    parser.add_argument("--thr-cov90", type=float, default=None)
    parser.add_argument("--weights-dir", type=Path, default=Path("runs/run_m2_probe_v2/weights"))
    parser.add_argument("--c50-weights-dir", type=Path, default=Path("runs/run_m2_probe_v2/weights"))
    parser.add_argument("--thr-file", type=Path, default=Path("runs/run_m2_cov90_threshold/20261129_151902/cov90_threshold.json"))
    parser.add_argument("--precheck-file", type=Path, default=Path("runs/run_m2_ou_sigma_aug/20261129_220000/ou_sigma_aug.json"))
    parser.add_argument("--c50-b2-reference", type=Path, default=Path("/private/tmp/m2-run-d-9f00e03/diag/c50_B2_single_step.json"))
    parser.add_argument("--ediv-ab", type=int, default=150)
    parser.add_argument("--ediv-c", type=int, default=60)
    args = parser.parse_args()
    if args.mark_window_exhausted is not None:
        _mark_e_window_exhausted(args.mark_window_exhausted)
        return
    if args.output_dir is None:
        parser.error("--output-dir is required")
    if args.driver == "e":
        if args.c53_run_dir is None or args.c53_weights_dir is None:
            parser.error("--driver e requires --c53-run-dir and --c53-weights-dir")
        run_e(
            args.config, args.output_dir, args.weights_dir, args.c50_weights_dir,
            args.c53_weights_dir, args.c53_run_dir, args.thr_file, args.precheck_file, args.ediv_c,
        )
    elif args.driver == "d":
        run_d(
            args.config,
            args.output_dir,
            args.weights_dir,
            args.c50_weights_dir,
            args.thr_file,
            args.precheck_file,
            args.ediv_ab,
            args.ediv_c,
            c50_b2_reference=args.c50_b2_reference,
        )
    else:
        if args.thr_cov90 is None:
            parser.error("--thr-cov90 is required for --driver probe_v2")
        run_probe_v2(args.config, args.output_dir, args.thr_cov90, args.weights_dir, args.ediv_ab, args.ediv_c)


if __name__ == "__main__":
    main()
