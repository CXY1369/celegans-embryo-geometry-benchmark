#!/usr/bin/env python3
"""T3 & T6 registration builder: generate `configs/registration/m1_registration.yaml` from a clean
full 17-fold `run_m1_baselines` output after verifying all 5 T5 feasibility checks pass.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import yaml

from embryo4d.config import load_config
from embryo4d.eval.constants import (
    DEFAULT_SEEDS,
    M_DEFAULT,
    M_REFERENCE_R,
    STAGES_MIN,
    build_loocv_folds,
    build_registration_dict,
    make_sample_seeds,
    select_eval_frames,
)
from embryo4d.manifest import create_run_dir, get_git_info, hash_paths, sha256_file, write_manifest


def _find_latest_baselines_json(runs_dir: Path) -> Path:
    base_dir = runs_dir / "run_m1_baselines"
    if not base_dir.is_dir():
        raise FileNotFoundError(f"No run_m1_baselines directory found under {runs_dir}")
    candidates = sorted(
        [p / "m1_baselines_and_power.json" for p in base_dir.iterdir() if (p / "m1_baselines_and_power.json").is_file()],
        key=lambda p: p.parent.name,
        reverse=True,
    )
    if not candidates:
        raise FileNotFoundError(f"No m1_baselines_and_power.json found under {base_dir}")
    return candidates[0]


def _repo_label(path: Path, repo_root: Path) -> str:
    try:
        return str(path.resolve().relative_to(repo_root.resolve()))
    except ValueError:
        return f"external/{path.parent.name}/{path.name}"


def _write_registration_artifact(path: Path, payload: object) -> dict[str, str]:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    return {"path": str(path), "sha256": sha256_file(path)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate configs/registration/m1_registration.yaml.")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config.")
    parser.add_argument("--baselines-json", type=str, default=None, help="Explicit m1_baselines_and_power.json path.")
    parser.add_argument(
        "--out-yaml",
        type=str,
        default="configs/registration/m1_registration.yaml",
        help="Output YAML path (relative to repo root if not absolute).",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    git_info = get_git_info(cfg.repo_root)

    baselines_json = Path(args.baselines_json).resolve() if args.baselines_json else _find_latest_baselines_json(cfg.runs_dir)
    data = json.loads(baselines_json.read_text(encoding="utf-8"))
    source_manifest_path = baselines_json.parent / "manifest.json"
    source_manifest = json.loads(source_manifest_path.read_text(encoding="utf-8"))
    source_run_code_version = source_manifest["git"]
    if source_run_code_version.get("dirty") is not False:
        raise SystemExit(
            "Source baseline run is not clean: "
            f"run={baselines_json.parent} commit={source_run_code_version.get('commit')}"
        )

    fc = data["eval_results"]["feasibility_checks"]
    if not fc["all_5_passed"] or fc["stop_for_author_decision"]:
        raise RuntimeError(
            "STOP (§5 #1): One or more T5 feasibility checks FAILED or P3 fallback triggered! "
            f"Do NOT finalize registration without author decision. Checks: {fc}"
        )

    derived = cfg.derived_dir
    artifact_dir = baselines_json.parent / "registration_artifacts"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    folds = build_loocv_folds(cfg.embryos)
    generator_indices = {"L0": 0, "L1": 1, "L2": 2, "ancestor": 3, "R": 4, "L0_mean": 5, "L2_pooled": 6}
    sample_seeds = {
        generator: {
            fold["test_embryo"]: make_sample_seeds(
                DEFAULT_SEEDS["sampling_base"], fold["fold_id"], generator_idx,
                M_REFERENCE_R if generator == "R" else M_DEFAULT,
            )
            for fold in folds
        }
        for generator, generator_idx in generator_indices.items()
    }
    artifact_payloads = {
        "sample_seeds": sample_seeds,
        "l1_sigmas": data["eval_results"]["l1_sigmas_by_frame"],
        "eval_frames": select_eval_frames(pd.read_csv(derived / "trajectories.csv"), stages=STAGES_MIN).to_dict(orient="records"),
        "power_grid": data["power_results"],
        "p4_calibration": data["eval_results"]["p4_calibration_by_fold"],
    }
    artifact_refs = {
        name: _write_registration_artifact(artifact_dir / f"{name}.json", payload)
        for name, payload in artifact_payloads.items()
    }
    for ref in artifact_refs.values():
        ref["path"] = _repo_label(artifact_dir / Path(ref["path"]).name, cfg.repo_root)

    traj_csv = derived / "trajectories.csv"
    traj_df = pd.read_csv(traj_csv)
    eval_frames_df = select_eval_frames(traj_df, stages=STAGES_MIN)

    input_files = [
        derived / "trajectories.csv",
        derived / "cells.csv",
        derived / "events.csv",
        derived / "seg_centroids.csv",
        derived / "lineage_reference.csv",
        derived / "sample04_fate_h.json",
        *(derived / "transforms" / f"{e}.json" for e in cfg.embryos),
        *(cfg.dataset_g_dir / e / f"{e}_Stat.csv" for e in cfg.embryos),
    ]

    reg_dict = build_registration_dict(
        repo_root=cfg.repo_root,
        embryos=cfg.embryos,
        eval_frames_df=eval_frames_df,
        rs_tables=data["rs_tables"],
        holdout_info=data["holdout_info"],
        input_file_paths=input_files,
        power_summary={
            key: data["power_results"][key]
            for key in ("alpha", "n_sims", "seed", "mde_intervals")
            if key in data["power_results"]
        },
        feasibility_checks={("rule_version" if k == "spec_version" else k): v for k, v in fc.items()},
        seeds=DEFAULT_SEEDS,
        artifact_refs=artifact_refs,
    )
    # Record exact commit captured before writing YAML & full provenance (including v1.0.1 recheck if applicable)
    reg_dict["code_version"] = git_info
    reg_dict["source_run_code_version"] = source_run_code_version
    if "source_baselines_json" in data:
        source_run = Path(data["source_baselines_json"])
        reg_dict["source_baselines_run"] = _repo_label(source_run, cfg.repo_root)
        reg_dict["feasibility_recheck_run"] = _repo_label(baselines_json, cfg.repo_root)
    else:
        reg_dict["source_baselines_run"] = _repo_label(baselines_json, cfg.repo_root)
    if "raw_loo_rmse_over_rs" in data["eval_results"]:
        reg_dict["stages"]["raw_loo_rmse_over_rs_centered"] = {
            int(k): float(v)
            for k, v in data["eval_results"]["raw_loo_rmse_over_rs"]["centered"]["stage_median"].items()
        }
        reg_dict["stages"]["raw_loo_rmse_over_rs_fixed"] = {
            int(k): float(v)
            for k, v in data["eval_results"]["raw_loo_rmse_over_rs"]["fixed"]["stage_median"].items()
        }

    out_yaml = Path(args.out_yaml)
    if not out_yaml.is_absolute():
        out_yaml = (cfg.repo_root / out_yaml).resolve()
    out_yaml.parent.mkdir(parents=True, exist_ok=True)
    out_yaml.write_text(
        yaml.safe_dump(reg_dict, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    yaml_hash = sha256_file(out_yaml)

    run_dir = create_run_dir(cfg.runs_dir, "build_m1_registration")
    manifest_path = write_manifest(
        run_dir=run_dir,
        script_name="build_m1_registration",
        repo_root=cfg.repo_root,
        params={"baselines_json": _repo_label(baselines_json, cfg.repo_root), "out_yaml": _repo_label(out_yaml, cfg.repo_root)},
        input_hashes=hash_paths([baselines_json, *input_files], repo_root=cfg.repo_root),
        output_hashes=hash_paths([out_yaml, *[artifact_dir / f"{name}.json" for name in artifact_payloads]], repo_root=cfg.repo_root),
        extra={"m1_registration_yaml_sha256": yaml_hash},
        git_info=git_info,
    )

    print(f"Wrote {out_yaml}")
    print(f"SHA256: {yaml_hash}")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
