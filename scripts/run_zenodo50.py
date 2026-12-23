#!/usr/bin/env python3
"""Command-line entry points for the registered Zenodo 50 experiment."""

import argparse
from pathlib import Path
import sys
from time import perf_counter

from embryo4d.external import zenodo50 as experiment, zenodo50_synth as checks
from embryo4d.manifest import sha256_file


CHECKS = {
    "open": checks.check_open, "names": checks.check_names, "calibrate": checks.calibrate,
    "null": checks.run_null_dataset, "null-summary": checks.summarize_null,
    "alt": checks.run_alt_dataset, "alt-summary": checks.summarize_alt, "tests": checks.check_tests,
}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check")
    check.add_argument("step", choices=CHECKS)
    check.add_argument("--checks-dir", type=Path, default=checks.CHECKS_DIR)
    check.add_argument("--seed", type=int)
    timing = commands.add_parser("timing")
    timing.add_argument("--seed", required=True, type=int, choices=(checks.TIMING_SEED,))
    lock = commands.add_parser("lock")
    lock.add_argument("--protocol", type=Path, default=experiment.PROTOCOL)
    lock.add_argument("--output", type=Path, default=experiment.BASE_DIR / "lock.json")
    lock.add_argument("--checks-dir", type=Path, default=checks.CHECKS_DIR)
    run = commands.add_parser("run")
    run.add_argument("--lock", required=True, type=Path)
    run.add_argument("--lock-sha256", required=True)
    run.add_argument("--run-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    start = perf_counter()
    try:
        if args.command == "check":
            registered = {"null": checks.NULL_SEEDS, "alt": checks.ALT_SEEDS}
            kwargs = {"checks_dir": args.checks_dir}
            if args.step in registered:
                if args.seed not in registered[args.step]:
                    parser.error("The check requires a registered data seed")
                kwargs["seed"] = args.seed
            elif args.seed is not None:
                parser.error("--seed is only accepted for null and alt checks")
            path = CHECKS[args.step](**kwargs)
            record = experiment.read_json(path)
        elif args.command == "timing":
            path = checks.timing(args.seed)
            record = experiment.read_json(path)
        elif args.command == "lock":
            path = args.output
            experiment.write_lock(experiment.build_lock(args.protocol, checks_dir=args.checks_dir), path)
            record = {}
        else:
            record = experiment.execute(lock_path=args.lock, lock_sha256=args.lock_sha256, run_dir=args.run_dir)
            path = args.run_dir / "end.json"
    except Exception as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(path)
    print(sha256_file(path))
    print(f"{perf_counter() - start:.2f}s")
    if "status" in record:
        print(record["status"])
    if record.get("all_zero"):
        print("开放胚胎上无可标定的联动。灵敏度未测。")
    passed = record.get("passed", True)
    print("通过" if passed else "不通过")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
