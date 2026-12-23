#!/usr/bin/env python3
"""Select the M2 division epoch count by an I_0 internal holdout."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from embryo4d.config import load_config
from embryo4d.eval.harness_m2 import build_inner_split, build_unit_train_tables, load_harness_data
from embryo4d.manifest import create_run_dir, get_git_info
from embryo4d.models.division import DivisionOperator
from embryo4d.models.features import GROUPS, build_training_set


SIGMA_AUG_UM = 0.5
HOLDOUT_SEED = 20261129 + 1000
DIVISION_SEED_BASE = 20261130
AB_EPOCHS = (100, 150, 200)
C_EPOCHS = (40, 60, 80, 100)


def holdout_split(i0: list[str] | tuple[str, ...]) -> tuple[list[str], list[str]]:
    names = sorted(str(x) for x in i0)
    heldout = sorted(
        np.random.default_rng(HOLDOUT_SEED).choice(names, size=2, replace=False).tolist()
    )
    train = [name for name in names if name not in set(heldout)]
    return train, heldout


def _seed(group: str, fold: int, config: int) -> int:
    return DIVISION_SEED_BASE + 10000 * GROUPS[group].generator_idx + 100 * fold + int(config)


def _division_check_helpers():
    import importlib.util

    path = Path(__file__).with_name("run_m2_division_check.py")
    spec = importlib.util.spec_from_file_location("run_m2_division_check_helpers", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module._calibration, module._mean_log_prob_parts


def _run_one(group: str, epochs: int, config: str | None = None, output_dir: Path | None = None) -> dict[str, Any]:
    started = time.perf_counter()
    calibration, mean_log_prob_parts = _division_check_helpers()
    data = load_harness_data(config)
    _, i0, _ = build_inner_split(0, data.embryos)
    train_embryos, holdout_embryos = holdout_split(i0)
    train_b2, train_b1 = build_unit_train_tables(
        data.traj_df, data.cells_df, data.events_df, train_embryos, 0, "centered", data.seeds["b1_anonymization_base"]
    )
    eval_b2, eval_b1 = build_unit_train_tables(
        data.traj_df, data.cells_df, data.events_df, holdout_embryos, 0, "centered", data.seeds["b1_anonymization_base"]
    )
    mode = GROUPS[group].mode
    train = build_training_set(
        train_b1 if mode == "B1" else train_b2,
        {e: data.envelopes_by_embryo[e] for e in train_embryos},
    )
    holdout = build_training_set(
        eval_b1 if mode == "B1" else eval_b2,
        {e: data.envelopes_by_embryo[e] for e in holdout_embryos},
    )
    op = DivisionOperator(group)
    curve = op.fit(train, SIGMA_AUG_UM, epochs, seed=_seed(group, 0, 60))
    assert op.net is not None
    train_idx = np.arange(len(train.division.frame_idx), dtype=np.int64)
    holdout_idx = np.arange(len(holdout.division.frame_idx), dtype=np.int64)
    result = {
        "group": group,
        "epochs": int(epochs),
        "seed": _seed(group, 0, 60),
        "train_embryos": train_embryos,
        "holdout_embryos": holdout_embryos,
        "train_nll": mean_log_prob_parts(op.net, group, train, train_idx),
        "holdout_nll": mean_log_prob_parts(op.net, group, holdout, holdout_idx),
        "calibration_holdout": calibration(op.net, group, holdout, holdout_idx),
        "loss_curve": curve,
        "train_seconds": time.perf_counter() - started,
        "commit": get_git_info(Path.cwd()).get("commit"),
    }
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / f"ediv_{group}_{epochs}.json").write_text(
            json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8"
        )
    return result


def summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = {"AB": [], "C": []}
    for result in results:
        key = "C" if str(result["group"]).startswith("C") else "AB"
        grouped[key].append(result)
    selected: dict[str, int] = {}
    scores: dict[str, dict[str, float]] = {}
    for kind, values in grouped.items():
        by_epochs: dict[int, list[float]] = {}
        for value in values:
            by_epochs.setdefault(int(value["epochs"]), []).append(float(value["holdout_nll"]["total"]))
        score = {str(epoch): float(np.mean(vals)) for epoch, vals in by_epochs.items()}
        best = min(by_epochs, key=lambda epoch: (float(np.mean(by_epochs[epoch])), epoch))
        selected[kind] = int(best)
        scores[kind] = score
    return {"selected": selected, "scores": scores, "results": results, "commit": get_git_info(Path.cwd()).get("commit")}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", choices=tuple(GROUPS))
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    torch.set_num_threads(int(args.threads))
    cfg = load_config(args.config)
    run_dir = args.run_dir or create_run_dir(cfg.runs_dir, "run_m2_ediv_holdout")
    if args.summarize:
        files = sorted(run_dir.glob("ediv_*.json"))
        results = [json.loads(path.read_text(encoding="utf-8")) for path in files]
        payload = summarize(results)
        (run_dir / "ediv_selection.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
        print(run_dir / "ediv_selection.json")
        return
    if args.group is None or args.epochs is None:
        raise SystemExit("--group and --epochs are required unless --summarize is used")
    print(run_dir / f"ediv_{args.group}_{args.epochs}.json")
    _run_one(args.group, args.epochs, args.config, run_dir)


if __name__ == "__main__":
    main()
