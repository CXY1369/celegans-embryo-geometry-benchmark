#!/usr/bin/env python3
"""Compare two M1 baseline JSON runs for B2 and B1 regression checks."""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any


def _flatten(value: Any, path: tuple[str, ...] = ()) -> dict[tuple[str, ...], Any]:
    if isinstance(value, dict):
        out: dict[tuple[str, ...], Any] = {}
        for key, child in value.items():
            out.update(_flatten(child, path + (str(key),)))
        return out
    if isinstance(value, list):
        out = {}
        for index, child in enumerate(value):
            out.update(_flatten(child, path + (f"[{index}]",)))
        return out
    return {path: value}


def _path(path: tuple[str, ...]) -> str:
    return ".".join(path) if path else "<root>"


def _group_path(path: tuple[str, ...], depth: int) -> str:
    return ".".join(path[:depth]) if path else "<root>"


def _category(path: tuple[str, ...], b1_generators: list[str]) -> str:
    """B1 only at the generator level: eval_results.frames.<frame>.<endpoint>.<generator>..."""
    if len(path) > 4 and path[0] == "eval_results" and path[1] == "frames" and path[4] in b1_generators:
        return "B1"
    return "non-B1"


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _numeric_diff(left: Any, right: Any) -> float | None:
    if not _is_number(left) or not _is_number(right):
        return None
    left_f = float(left)
    right_f = float(right)
    if math.isnan(left_f) and math.isnan(right_f):
        return 0.0
    if math.isnan(left_f) or math.isnan(right_f):
        return math.inf
    return abs(left_f - right_f)


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare two m1_baselines_and_power.json files.")
    parser.add_argument("old_json", type=Path)
    parser.add_argument("new_json", type=Path)
    parser.add_argument("--b1-generators", nargs="+", required=True)
    args = parser.parse_args()

    old = _flatten(json.loads(args.old_json.read_text(encoding="utf-8")))
    new = _flatten(json.loads(args.new_json.read_text(encoding="utf-8")))
    shared = sorted(old.keys() & new.keys())
    only_old = sorted(old.keys() - new.keys())
    only_new = sorted(new.keys() - old.keys())

    groups: dict[tuple[str, str], dict[str, Any]] = defaultdict(
        lambda: {"count": 0, "max_diff": 0.0, "max_path": ""}
    )
    non_b1_nonnumeric: list[tuple[tuple[str, ...], Any, Any]] = []
    non_b1_numeric_max = 0.0

    for path in shared:
        category = _category(path, args.b1_generators)
        diff = _numeric_diff(old[path], new[path])
        if diff is None:
            if (type(old[path]) is not type(new[path]) or old[path] != new[path]) and category == "non-B1":
                non_b1_nonnumeric.append((path, old[path], new[path]))
            diff_for_group = 0.0
        else:
            diff_for_group = diff
            if category == "non-B1":
                non_b1_numeric_max = max(non_b1_numeric_max, diff)
        group = groups[(category, _group_path(path, 3))]
        group["count"] += 1
        if diff_for_group > group["max_diff"]:
            group["max_diff"] = diff_for_group
            group["max_path"] = _path(path)

    print(f"old: {args.old_json}")
    print(f"new: {args.new_json}")
    print(f"b1_generators: {', '.join(args.b1_generators)}")
    print("shared leaf groups:")
    for (category, prefix), group in sorted(groups.items()):
        print(
            f"  {category:7s} {prefix}: count={group['count']} "
            f"max_abs_diff={group['max_diff']:.17g} path={group['max_path'] or '<none>'}"
        )

    print("non-B1 nonnumeric differences:")
    if non_b1_nonnumeric:
        for path, left, right in non_b1_nonnumeric:
            print(f"  {_path(path)}: {left!r} != {right!r}")
    else:
        print("  none")

    only_groups: dict[tuple[str, str, str], int] = defaultdict(int)
    for path in only_old:
        category = _category(path, args.b1_generators)
        only_groups[("old_only", category, _group_path(path, 4))] += 1
    for path in only_new:
        category = _category(path, args.b1_generators)
        only_groups[("new_only", category, _group_path(path, 4))] += 1
    print("one-sided paths:")
    if only_groups:
        for (side, category, prefix), count in sorted(only_groups.items()):
            print(f"  {side:8s} {category:7s} {prefix}: count={count}")
    else:
        print("  none")

    non_b1_one_sided = [p for p in only_old + only_new if _category(p, args.b1_generators) == "non-B1"]
    print(f"non-B1 one-sided count={len(non_b1_one_sided)}")
    exit_code = 1 if non_b1_numeric_max > 1e-12 or non_b1_nonnumeric or non_b1_one_sided else 0
    print(f"non-B1 numeric max_abs_diff={non_b1_numeric_max:.17g}")
    print(f"exit_code={exit_code}")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
