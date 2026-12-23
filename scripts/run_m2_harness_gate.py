#!/usr/bin/env python3
"""Run the frozen six M1 baselines through the M2 harness regression gate."""

from __future__ import annotations

import argparse
from pathlib import Path

from embryo4d.config import load_config
from embryo4d.eval.harness_m2 import dump_json, evaluate, load_harness_data, m1_baseline_specs
from embryo4d.manifest import create_run_dir, get_git_info, hash_paths, write_manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the M2 harness M1 regression gate.")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--config", type=str, default=None)
    args = parser.parse_args()

    data = load_harness_data(args.config)
    specs = m1_baseline_specs()
    outputs = {
        frame: evaluate(specs, "outer", frame, data, max_workers=args.workers)
        for frame in ("centered", "fixed")
    }
    payload = {
        "eval_results": {
            "frames": {
                "centered": outputs["centered"]["frames"]["centered"],
                "fixed": outputs["fixed"]["frames"]["fixed"],
            }
        },
        "guard": {
            "centered": outputs["centered"]["guard"],
            "fixed": outputs["fixed"]["guard"],
        },
        "m1_compatibility_only_frames": ["fixed"],
    }

    cfg = load_config(args.config)
    run_dir = create_run_dir(cfg.runs_dir, "run_m2_harness_gate")
    output_path = run_dir / "harness_gate.json"
    dump_json(payload, output_path)
    manifest_path = write_manifest(
        run_dir=run_dir,
        script_name="run_m2_harness_gate",
        repo_root=cfg.repo_root,
        params={
            "split_kind": "outer",
            "specs": [spec.name for spec in specs],
            "workers": int(args.workers),
            "guard_reasons": [outputs["centered"]["guard"]["reason"], outputs["fixed"]["guard"]["reason"]],
        },
        input_hashes=hash_paths(data.input_paths, repo_root=cfg.repo_root),
        output_hashes=hash_paths([output_path], repo_root=cfg.repo_root),
        git_info=get_git_info(cfg.repo_root),
    )
    print(run_dir)
    print(manifest_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
