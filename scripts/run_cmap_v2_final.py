#!/usr/bin/env python3
"""CMap v2 final-phase CLI. The first phase calls only dev-run."""

import argparse
import os
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

from embryo4d.external import cmap, cmap_final, cmap_main
from embryo4d.external.cmap_version import V2
from embryo4d.external.du_confirm import _canonical_json
from embryo4d.manifest import get_git_info, sha256_file


class Evidence:
    def __init__(self):
        self.collected = 0
        self.collection_errors = 0
        self.outcomes = {}

    def pytest_collection_finish(self, session):
        self.collected = len(session.items)

    def pytest_collectreport(self, report):
        self.collection_errors += int(report.failed)

    def pytest_runtest_logreport(self, report):
        if (report.when == "call" or report.failed or report.skipped) and self.outcomes.get(report.nodeid) != "failed":
            self.outcomes[report.nodeid] = "xfail_or_xpass" if hasattr(report, "wasxfail") else report.outcome


def _capture_b2(output):
    import pytest

    evidence = Evidence()
    code = int(pytest.main(["-q", "-p", "no:cacheprovider", f"--deselect={cmap_final.TEST_EXCLUSION}"],
                           plugins=[evidence]))
    Path(output).write_bytes(_canonical_json(vars(evidence)))
    return code


def _b2_tests():
    start = perf_counter()
    checks = cmap_final.unlinked(V2.checks_dir)
    summary_path, evidence_path = (checks / name for name in ("b2_tests.json", "b2_tests_evidence.json"))
    cmap_final.demand(not any(os.path.lexists(p) for p in (summary_path, evidence_path)), "B2 evidence already exists")
    state = get_git_info(cmap.REPO_ROOT)
    cmap_final.demand(state["dirty"] is False and state["commit"], "B2 tests require a clean commit")
    dependencies = cmap_final.dependencies()
    baseline_sha = sha256_file(cmap_final.unlinked(checks / "v2_baseline.json"))
    with tempfile.TemporaryDirectory(prefix="cmap-b2-tests-") as temp:
        result = Path(temp) / "evidence.json"
        package = "from scripts.run_cmap_v2_final import _capture_b2; import sys; sys.exit(_capture_b2(sys.argv[1]))"
        command = [sys.executable, "-c", package, str(result)]
        process = subprocess.run(command, cwd=cmap.REPO_ROOT,
                                 env={**os.environ, "PYTHONPATH": "src"}, check=False)
        data = result.read_bytes() if result.is_file() else _canonical_json(
            dict(collected=0, collection_errors=0, outcomes={}))
    value = cmap_final.json_record(data, "B2 child test evidence")
    value.update(exit_code=process.returncode, interrupted=process.returncode == 2 or process.returncode < 0)
    verified_state = get_git_info(cmap.REPO_ROOT)
    cmap_final.demand(verified_state == state and dependencies == cmap_final.dependencies(), "B2 test inputs changed")
    try:
        required = cmap_final.check_test_evidence(value)
        passed = True
    except cmap_final.LockError:
        required, passed = {}, False
    cmap_final.exclusive_write(evidence_path, data)
    outcomes = value["outcomes"]
    target = dict(value, passed=passed, commit=state["commit"], clean=True, dependencies_sha256=dependencies,
                  evidence_sha256=sha256_file(evidence_path), required=required, pythonpath="src",
                  version="v2", mode="registered", step="b2-tests", series=None, seed=None,
                  baseline_sha256=baseline_sha, prerequisite_sha256={}, command=command,
                  seconds=perf_counter() - start,
                  n_passed=sum(value == "passed" for value in outcomes.values()),
                  n_skipped=sum(value == "skipped" for value in outcomes.values()),
                  n_failed=sum(value == "failed" for value in outcomes.values()),
                  n_xfail_or_xpass=sum(value == "xfail_or_xpass" for value in outcomes.values()))
    cmap_final.exclusive_write(summary_path, _canonical_json(target))
    print(summary_path)
    return 0 if passed else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("b2-tests")
    commands.add_parser("lock")
    run = commands.add_parser("run")
    run.add_argument("--lock-sha256", required=True)
    run.add_argument("--approval", type=Path, required=True)
    dev = commands.add_parser("dev-run")
    dev.add_argument("round")
    args = parser.parse_args(argv)
    try:
        if args.command == "dev-run":
            from embryo4d.external.cmap_fake_root import dev_run

            print(_canonical_json(dev_run(args.round)).decode())
        elif args.command == "b2-tests":
            return _b2_tests()
        elif args.command == "lock":
            print(cmap_final.write_lock(cmap_final.build_lock()))
        else:
            print("这是唯一一次开封。", flush=True)
            name = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            result = cmap_main.execute(lock_path=V2.base_dir / "lock.json", lock_sha256=args.lock_sha256,
                                       approval_path=args.approval, run_dir=V2.base_dir / "run" / name)
            print(_canonical_json(result).decode())
    except (cmap_final.LockError, cmap.CmapFormatError) as error:
        print(f"{args.command}: {error}", file=sys.stderr)
        return 1
    except Exception as error:
        print(f"{args.command}: {type(error).__name__}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
