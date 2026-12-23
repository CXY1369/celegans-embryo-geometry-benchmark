"""Run the M2 phase-3a inner-fold end-to-end probe."""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from embryo4d.eval.constants import M_DEFAULT
from embryo4d.eval.harness_m2 import GeneratorSpec, build_inner_split, evaluate, load_harness_data, m1_baseline_specs
from embryo4d.models.generator import M2Generator


def _latest_division_run(repo_root: Path) -> Path:
    candidates = sorted((repo_root / "runs" / "run_m2_division_check").glob("*/weights_C2.pt"))
    if not candidates:
        raise FileNotFoundError("no 3a-3 weights_C2.pt found; pass --division-run-dir")
    return candidates[-1].parent


def _find_group_run(run_dir: Path, group: str) -> Path:
    if (run_dir / "division_check.json").is_file():
        payload = json.loads((run_dir / "division_check.json").read_text(encoding="utf-8"))
        if group in payload.get("groups", []):
            return run_dir
    for candidate in sorted(run_dir.parent.glob("*/division_check.json"), reverse=True):
        payload = json.loads(candidate.read_text(encoding="utf-8"))
        if group in payload.get("groups", []):
            return candidate.parent
    raise FileNotFoundError(f"no division check run for {group} near {run_dir}")


def _window_values(rows: pd.DataFrame, generator: str, stages: tuple[int, ...]) -> dict[str, Any]:
    selected = rows[rows["generator"] == generator].copy()
    if selected.empty:
        raise RuntimeError(f"missing probe rows for {generator}")
    early_stages = [s for s in stages if 10 <= s <= 40]
    late_stages = [s for s in stages if 150 <= s <= 200]
    per_embryo: dict[str, dict[str, float]] = {}
    for row in selected.to_dict(orient="records"):
        by_stage = {int(k): float(v) for k, v in row["p1_delta_vs_R_by_stage"].items()}
        per_embryo[str(row["embryo"])] = {
            "full": float(row["p1_delta_vs_R_macro"]),
            "early": float(np.mean([by_stage[s] for s in early_stages])),
            "late": float(np.mean([by_stage[s] for s in late_stages])),
        }
    return {
        "per_embryo": per_embryo,
        "mean": {
            key: float(np.mean([value[key] for value in per_embryo.values()]))
            for key in ("full", "early", "late")
        },
    }


def _summary_table(rows: pd.DataFrame) -> pd.DataFrame:
    fields = {
        "p1_delta_vs_R_macro": "p1_delta_vs_R_full",
        "p3_local_macro": "p3_local",
        "p4_f1_1p0_macro": "p4_f1_1p0",
        "overlap_lt_2um_macro": "overlap_lt_2um",
        "overlap_lt_p01_real_macro": "overlap_lt_p01_real",
        "envelope_oob_macro": "envelope_oob",
    }
    records: list[dict[str, Any]] = []
    for generator, group in rows.groupby("generator", sort=False):
        for row in group.to_dict(orient="records"):
            records.append({"generator": generator, "embryo": row["embryo"], **{out: float(row[src]) for src, out in fields.items()}})
        means = group[list(fields)].mean(numeric_only=True)
        records.append({"generator": generator, "embryo": "MEAN", **{out: float(means[src]) for src, out in fields.items()}})
    return pd.DataFrame(records)


def _assert_finite(obj: Any, path: str = "root") -> None:
    if isinstance(obj, dict):
        for key, value in obj.items():
            _assert_finite(value, f"{path}.{key}")
    elif isinstance(obj, (list, tuple)):
        for i, value in enumerate(obj):
            _assert_finite(value, f"{path}[{i}]")
    elif isinstance(obj, (float, int)) and not np.isfinite(obj):
        raise RuntimeError(f"non-finite probe value at {path}: {obj!r}")


def run_probe(
    config: str | None,
    division_run_dir: Path,
    repo_root: Path,
    output_dir: Path,
    b2_division_run_dir: Path | None = None,
) -> Path:
    data = load_harness_data(config)
    _, inner_embryos, _ = build_inner_split(0, data.embryos)
    weight_path = division_run_dir / "weights_C2.pt"
    if not weight_path.is_file():
        raise FileNotFoundError(weight_path)

    baselines = {spec.name: spec for spec in m1_baseline_specs()}
    specs = [
        baselines["L0"],
        baselines["L2"],
        GeneratorSpec(
            "M2P_L2div",
            M2Generator,
            {
                "group": "B2", "division": "l2", "migration": "l2_velocity",
                "fold_id": 0, "c": 1, "all_embryos": data.embryos,
            },
            "B2", "B2", 14, M_DEFAULT,
        ),
        GeneratorSpec(
            "M2P_B2",
            M2Generator,
            {
                "group": "B2", "division": "m2", "migration": "l2_velocity",
                "fold_id": 0, "c": 1, "all_embryos": data.embryos,
            },
            "B2", "B2", 12, M_DEFAULT,
        ),
        GeneratorSpec(
            "M2P_C2",
            M2Generator,
            {
                "group": "C2", "division": "m2", "migration": "l2_velocity",
                "fold_id": 0, "c": 1, "all_embryos": data.embryos,
                "division_weights": str(weight_path),
            },
            "B2", "B2", 13, M_DEFAULT,
        ),
    ]

    M2Generator.last_fit_seconds.clear()
    M2Generator.last_sample_seconds.clear()
    M2Generator.last_loss_curves.clear()
    torch.set_num_threads(1)
    started = time.perf_counter()
    evaluated = evaluate(specs, "inner", "centered", data, folds=[0], max_workers=1)
    evaluate_seconds = time.perf_counter() - started

    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / "probe.json").write_text(
        json.dumps(evaluated, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8"
    )
    rows = pd.DataFrame(evaluated["inner"]["rows"])
    stages = tuple(range(10, 210, 10))
    windows = {generator: _window_values(rows, generator, stages) for generator in rows["generator"].unique()}
    summary_table = _summary_table(rows)
    summary_table.to_csv(output_dir / "summary.csv", index=False)

    plt.figure(figsize=(9, 5))
    for generator in rows["generator"].unique():
        selected = rows[rows["generator"] == generator]
        values = [float(np.mean([r.get(s, np.nan) for r in selected["p1_delta_vs_R_by_stage"]])) for s in stages]
        plt.plot(stages, values, marker="o", label=generator)
    plt.axhline(0.0, color="black", linewidth=0.8)
    plt.xlabel("stage (min)")
    plt.ylabel("P1 delta vs R")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "p1_delta_vs_R_by_stage.png", dpi=160)
    plt.close()

    windows_for_d = {key: windows[key]["mean"] for key in ("M2P_L2div", "M2P_B2", "M2P_C2", "L2")}
    deltas = {}
    for group in ("B2", "C2"):
        deltas[group] = {
            window: {
                "mean": windows["M2P_" + group]["mean"][window] - windows["M2P_L2div"]["mean"][window],
                "per_embryo": {
                    embryo: windows["M2P_" + group]["per_embryo"][embryo][window]
                    - windows["M2P_L2div"]["per_embryo"][embryo][window]
                    for embryo in windows["M2P_" + group]["per_embryo"]
                },
            }
            for window in ("full", "early", "late")
        }
    cross = {
        "C2_minus_B2": {
            window: windows["M2P_C2"]["mean"][window] - windows["M2P_B2"]["mean"][window]
            for window in ("full", "early", "late")
        },
        "L2_minus_M2P_L2div": {
            window: windows["L2"]["mean"][window] - windows["M2P_L2div"]["mean"][window]
            for window in ("full", "early", "late")
        },
    }

    formal_json = _find_group_run(b2_division_run_dir or division_run_dir, "B2") / "division_check.json"
    formal = json.loads(formal_json.read_text(encoding="utf-8"))
    expected_curve = formal["results"]["B2"]["loss_curve"]
    actual_curve = M2Generator.last_loss_curves.get(("B2", "m2"), [])
    loss_check = {"formal_run": str(formal_json), "exact": actual_curve == expected_curve}
    metadata = json.loads((division_run_dir / "weights_C2.json").read_text(encoding="utf-8"))
    expected_metadata = {
        "group": "C2", "seed": 20261130 + 10000 * 11 + 1,
        "epochs": 200, "sigma_aug_um": 0.5, "train_embryos": sorted(inner_embryos), "hidden": 128,
    }
    metadata_check = {key: metadata.get(key) == value for key, value in expected_metadata.items()}
    metadata_check["exact"] = all(metadata_check.values())
    timing = {
        "evaluate_total_seconds": evaluate_seconds,
        "fit_seconds": {"/".join(key): value for key, value in M2Generator.last_fit_seconds.items()},
        "rollout_seconds": {"/".join(key): value for key, value in M2Generator.last_sample_seconds.items()},
        "scoring_and_harness_remainder_seconds": max(
            0.0,
            evaluate_seconds
            - sum(M2Generator.last_fit_seconds.values())
            - sum(M2Generator.last_sample_seconds.values()),
        ),
    }
    summary = {
        "windows": windows,
        "deltas": deltas,
        "cross_checks": cross,
        "loss_curve_check": loss_check,
        "c2_weight_metadata_check": metadata_check,
        "timing": timing,
        "summary_csv": str(output_dir / "summary.csv"),
        "plot": str(output_dir / "p1_delta_vs_R_by_stage.png"),
    }
    _assert_finite(summary)
    (output_dir / "probe_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8"
    )
    if not loss_check["exact"]:
        raise RuntimeError("M2P_B2 loss curve differs from 3a-3 B2 curve")
    if not metadata_check["exact"]:
        raise RuntimeError("M2P_C2 weight metadata check failed")
    triggered = [
        (group, window, values["mean"])
        for group, group_values in deltas.items()
        for window, values in group_values.items()
        if values["mean"] > 0.10
    ]
    if triggered:
        raise RuntimeError(f"D0 stop rule triggered: {triggered}")
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    parser.add_argument("--division-run-dir", type=Path, default=None)
    parser.add_argument("--b2-division-run-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    division_run_dir = args.division_run_dir or _latest_division_run(repo_root)
    output_dir = args.output_dir or repo_root / "runs" / "run_m2_probe" / datetime.now().strftime("%Y%m%d_%H%M%S")
    if args.b2_division_run_dir is not None:
        b2_run = args.b2_division_run_dir
    else:
        b2_run = _find_group_run(division_run_dir, "B2")
    result = run_probe(args.config, division_run_dir, repo_root, output_dir, b2_division_run_dir=b2_run)
    print(result)


if __name__ == "__main__":
    main()

