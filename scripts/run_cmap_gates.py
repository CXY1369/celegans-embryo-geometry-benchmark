"""Run one CMap B1 check or development check."""
import argparse
from pathlib import Path
import sys
from time import perf_counter

from embryo4d.external import cmap_synth as synth
from embryo4d.manifest import sha256_file


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="step", required=True)
    operations = {
        "source": synth.run_source, "recovery": synth.check_recovery, "null": synth.run_null,
        "null-summary": synth.summarize_null, "b": synth.run_b, "b-summary": synth.summarize_b,
        "a": synth.run_a, "a-summary": synth.summarize_a,
        "dev-source": lambda: synth.build_source(out_dir=synth.DEV_DIR / "scenario_source"),
        "dev-null": synth.dev_null, "dev-build": synth.dev_build,
    }
    for name in operations:
        command = commands.add_parser(name)
        command.add_argument("--checks-dir", type=Path, default=synth.CHECKS_DIR)
        if name in {"null", "b", "a"}:
            command.add_argument("--seed", type=int, required=True)
    args = parser.parse_args(argv)
    start = perf_counter()
    try:
        if args.step.startswith("dev-"):
            if args.checks_dir != synth.CHECKS_DIR:
                raise ValueError("Development input must use the registered precheck directory")
            result = operations[args.step]()
        else:
            kwargs = {"checks_dir": args.checks_dir}
            if hasattr(args, "seed"):
                kwargs["seed"] = args.seed
            result = operations[args.step](**kwargs)
        record = synth._read_json(result)
        passed = record["passed"] is True
        print(f"{result}  sha256={sha256_file(result)}  wall={perf_counter() - start:.3f}s  "
              f"status={record.get('status', 'skipped' if record.get('skipped') else '—')}  "
              f"{'通过' if passed else '不通过'}", flush=True)
        if "error" in record:
            print(record["error"], file=sys.stderr)
        unavailable = args.step == "a" and record.get("status") == "不可用"
        return int(not (passed or unavailable))
    except Exception as error:
        print(f"{type(error).__name__}: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
