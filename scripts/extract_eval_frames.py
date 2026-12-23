#!/usr/bin/env python3
"""Extract the M1-compatible frame subtrees from an evaluation JSON."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from embryo4d.eval.harness_m2 import dump_json


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract P1/P3/P4/secondary M1 frame results.")
    parser.add_argument("input_json", type=Path)
    parser.add_argument("output_json", type=Path)
    args = parser.parse_args()
    obj = json.loads(args.input_json.read_text(encoding="utf-8"))
    frames = obj["eval_results"]["frames"]
    keep = ("P1", "P3", "P4", "diagnostics", "secondary")
    extracted: dict[str, dict[str, object]] = {}
    for frame_name, frame_obj in frames.items():
        missing = [key for key in keep if key not in frame_obj]
        if missing:
            print(f"missing {missing[0]} in frame {frame_name}")
            return 2
        extracted[frame_name] = {key: frame_obj[key] for key in keep}
    dump_json({"eval_results": {"frames": extracted}}, args.output_json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
