#!/usr/bin/env python3
"""Command-line entry points for the registered uncompressed Du experiment."""

import argparse
from pathlib import Path
import sys
from time import perf_counter

from embryo4d.external import du_uncompressed as experiment
from embryo4d.external import du_uncompressed_synth as checks
from embryo4d.manifest import sha256_file


def make_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check")
    check.add_argument("check", choices=("names", "open-pair", "recovery", "tests",
                                         "null", "null-summary", "alt", "alt-summary"))
    check.add_argument("--checks-dir", type=Path, default=checks.CHECKS_DIR)
    check.add_argument("--seed", type=int)
    timing = commands.add_parser("timing")
    timing.add_argument("--seed", required=True, type=int, choices=(checks.TIMING_SEED,))
    lock = commands.add_parser("lock")
    lock.add_argument("--protocol", required=True, type=Path)
    lock.add_argument("--output", required=True, type=Path)
    lock.add_argument("--checks-dir", type=Path, default=checks.CHECKS_DIR)
    run = commands.add_parser("run")
    run.add_argument("--lock", required=True, type=Path)
    run.add_argument("--lock-sha256", required=True)
    run.add_argument("--run-dir", required=True, type=Path)
    return parser


def main(argv=None):
    parser = make_parser()
    args = parser.parse_args(argv)
    command = args.command
    step = args.check if command == "check" else command
    if command == "check":
        allowed = {"null": checks.NULL_SEEDS, "alt": checks.ALT_SEEDS}
        if step in allowed and args.seed not in allowed[step]:
            parser.error("The check requires a registered data seed")
        if step not in allowed and args.seed is not None:
            parser.error("--seed is only accepted for null and alt checks")
    start = perf_counter()
    print(step, flush=True)
    try:
        path = None
        states = []
        passed = True
        if command == "check":
            functions = {"names": checks.check_names, "open-pair": checks.check_open_pair,
                         "recovery": checks.check_recovery, "tests": checks.check_tests,
                         "null": checks.run_null_dataset, "null-summary": checks.summarize_null,
                         "alt": checks.run_alt_dataset, "alt-summary": checks.summarize_alt}
            kwargs = {} if args.seed is None else {"seed": args.seed}
            path = functions[step](checks_dir=args.checks_dir, **kwargs)
            record = experiment.read_json(path)
            states = [record[key] for key in ("estimated_status", "known_status") if key in record]
            passed = record.get("passed", not record.get("error"))
        elif command == "timing":
            path = checks.timing(args.seed)
            record = experiment.read_json(path)
            states = [record["estimated_status"], record["known_status"]]
            passed = not record["error"]
        elif command == "lock":
            record = experiment.build_lock(args.protocol, checks_dir=args.checks_dir)
            experiment.write_lock(record, args.output)
            path = args.output
        else:
            record = experiment.execute(lock_path=args.lock, lock_sha256=args.lock_sha256, run_dir=args.run_dir)
            path = args.run_dir / "end.json"
            states = [record["status"]]
    except Exception as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        print(f"{perf_counter() - start:.2f}s")
        print("不通过")
        return 1
    print(f"{perf_counter() - start:.2f}s")
    if path is not None:
        print(path)
        print(sha256_file(path))
    for status in states:
        print(status)
    print("通过" if passed else "不通过")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
