#!/usr/bin/env python3
"""CMap v2 development and pre-opening confirmation checks."""

import argparse
from dataclasses import dataclass
from hashlib import sha256
import os
import subprocess
import re
from time import perf_counter

import numpy as np

from embryo4d.external import cmap, cmap_run, cmap_synth as synth
from embryo4d.external.cmap_version import V2
if __package__:
    from scripts import run_cmap
else:
    import run_cmap


DEVELOPMENT = ("dev-open", "dev-names", "dev-source", "dev-null", "dev-build")
REGISTERED = ("tests", "seed-check", "open", "names", "source", "recovery", "null", "null-summary",
              "b", "b-summary", "a", "a-summary")


def _round_name(value):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", value):
        raise argparse.ArgumentTypeError("Use a single development round name")
    return value


def _parse(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    for command in DEVELOPMENT:
        subparsers.add_parser(command).add_argument("round", type=_round_name)
    for command in REGISTERED:
        subparser = subparsers.add_parser(command)
        if command in ("null", "b", "a"):
            subparser.add_argument("--seed", required=True, type=int)
    return parser.parse_args(argv)


def _checked_pair(directory, root, du_root, *, version):
    directory = synth._path(directory, output=True, version=version)
    root = synth._path(root, version=version)
    du_root = synth._path(du_root, version=version)
    real = version.base_dir == V2.base_dir
    if real != (root == cmap.RAW_DIR) or real != (du_root == synth.du_uncompressed.RAW_DIR):
        raise ValueError("Raw input roots and v2 output configuration must match")
    if not real and (directory.is_relative_to(V2.base_dir) or directory.is_relative_to(V2.dev_dir)):
        raise ValueError("Synthetic inputs require a separate v2 output directory")
    return directory, root, du_root


def _preflight(command, root, directory, *, version, mode):
    result = dict(errors=[], version=version.name, mode=mode)
    try:
        result.update(run_cmap.provenance(version=version))
        if root == cmap.RAW_DIR:
            result["manifest_sha256"] = cmap.verify_manifest(root, version=version)
        if command == "open":
            run_cmap._check_open(root, result, version=version)
        else:
            opened = synth._read_json(directory / "open.json", version=version)
            if opened.get("mode") != mode:
                raise cmap.CmapFormatError("open.json", 0, "open_result_mode")
            run_cmap._check_names(root, directory, result, version=version)
    except cmap.CmapFormatError as error:
        result["errors"].append(run_cmap._reason(error.file, error.category, error.line))
    except Exception as error:
        result["errors"].append(run_cmap._reason(f"{command}.json", type(error).__name__))
    return dict(result, passed=not result["errors"])


def _dev_result(directory, name, *, version):
    result = synth._read_json(directory / f"{name}.json", version=version)
    if (result.get("version") != version.name or result.get("mode") != "development"
            or result.get("passed") is not True):
        raise ValueError(f"Development {name} preflight failed")
    return result


def _dev_inputs(directory, root, *, version):
    _dev_result(directory, "open", version=version)
    _dev_result(directory, "names", version=version)
    source_record = _dev_result(directory, "source", version=version)
    source_dir = directory / "scenario_source"
    if source_record["source_files_sha256"] != synth._verify_source_v2(source_dir, version=version):
        raise ValueError("Development scenario source changed")
    return (synth.load_source(source_dir, version=version),
            synth.skeleton(root=root, names_path=directory / "names.json", version=version))


def run_development(command, round_name, *, root=cmap.RAW_DIR, du_root=synth.du_uncompressed.RAW_DIR, version=V2):
    directory, root, du_root = _checked_pair(version.dev_dir / _round_name(round_name), root, du_root, version=version)
    name = command.removeprefix("dev-")
    start = perf_counter()
    if name == "open":
        directory.mkdir(parents=True, exist_ok=False)
        result = _preflight(name, root, directory, version=version, mode="development")
    elif name == "names":
        _dev_result(directory, "open", version=version)
        result = _preflight(name, root, directory, version=version, mode="development")
    elif name == "source":
        _dev_result(directory, "open", version=version)
        _dev_result(directory, "names", version=version)
        out = directory / "scenario_source"
        result = dict(synth.build_source_v2(out, root=du_root, version=version))
        if result["passed"]:
            result["source_files_sha256"] = synth._digests(out, synth.SOURCE_FILES, version=version)
    else:
        source, structure = _dev_inputs(directory, root, version=version)
        overlap_path = directory / "seed_check.json"
        if name == "null":
            overlap_start = perf_counter()
            try:
                overlap = cmap_run.check_seed_overlap_v2(version=version)
            except cmap_run.SeedOverlapError as error:
                overlap = error.report
            synth._write_json(overlap_path, dict(overlap, version=version.name, mode="development",
                                                 seconds=perf_counter() - overlap_start), version=version)
            if not overlap["passed"]:
                return overlap_path
            seed = version.dev_seeds[0]
            model_start = perf_counter()
            dataset = synth.make_null(seed, source, structure, version=version)
            result = synth.run_dataset(dataset, version=version)
            result.update(seed=seed, passed=result["status"] in synth.TERMINAL, notes=dataset.notes,
                          dataset_seconds=perf_counter() - model_start)
            result["projected_null_seconds"] = result["dataset_seconds"] * len(version.null_seeds)
        elif name == "build":
            _dev_result(directory, "seed_check", version=version)
            seed = version.dev_seeds[1]
            notes = {}
            for series, builder in (("b", synth.make_b), ("a", synth.make_a)):
                options = {"check_tables": True} if series == "a" else {}
                dataset = builder(seed, source, structure, version=version, **options)
                for embryo, axes in dataset.axes.items():
                    if not np.isfinite(axes.traj_df[cmap.BODY].to_numpy()).all():
                        raise ValueError("Nonfinite synthetic positions")
                    if series == "b":
                        cmap.tables(axes, dt={embryo: structure[embryo].dt})
                notes[series] = dataset.notes
            result = dict(seed=seed, notes=notes, passed=True)
        else:
            raise ValueError("Unknown development command")
    result.update(version=version.name, mode="development", seconds=perf_counter() - start)
    return synth._write_json(directory / f"{name}.json", result, version=version)


TEST_ARGS = ("-q", "--deselect=tests/test_du_confirm.py::test_real_open_dry_run_uses_no_tested_models")
# This inventory is reviewed alongside the parameterized tests. Collection
# alone or a green process exit cannot substitute for a passing call report.
_REQUIRED_CASES = {
    "test_v1_baseline": (),
    "test_versions": (),
    "test_explicit_v1_and_version_isolation": (),
    "test_missing_embryo": ("WT_Sample2-5-5-scored0", "WT_Sample1-6-6-scored1"),
    "test_bad_folds": ("missing", "duplicate", "in_group", "old_groups"),
    "test_aggregate_validates_folds": ("missing", "swapped", "duplicate_donor", "wrong_donor"),
    "test_recovery_keys": ("valid", "missing", "wrong_key", "repeat", "nan", "inf", "boundary"),
    "test_sampling_table_size": (),
    "test_protected_path": ("True", "False"),
    "test_seed_overlap_v2": (),
    "test_seed_collision": ("seed_base", "recovery_seed", "known", "internal"),
    "test_source_build_and_inputs": ("archive", "extra", "missing", "track", "X.csv", "fit.json", "None"),
    "test_v2_cli_forbids_checks_dir": (),
    "test_registration_chain": ("pass", "null_failure", "b_failure", "budget", "a_unavailable", "a_skip"),
    "test_registration_refuses_invalid_prerequisites": (
        "missing", "failed", "missing_test", "skipped_test", "xfailed_test", "already_started",
        "dependency", "old_open", "names", "source", "swapped_seeds", "protocol_sha",
        "missing_protocol", "names_business_field",
    ),
    "test_registration_exclusive_start": (),
    "test_commit_points": (
        "ok", "bad_csv_hash", "short_csv", "wrong_embryo", "wrong_group", "wrong_result",
        "invalid_json", "wrong_n", "wrong_k", "wrong_eligible", "extra_status",
        "missing_status", "wrong_priority", "bad_stage", "missing_stage",
        "eligible_terminal", "missing_fold", "bad_fold_hash", "bad_eligibility_hash",
        "bad_donors", "bad_scored", "bad_scale", "bad_edge", "bad_stage_row", "bad_delta",
        "bad_mean", "bad_embryo_stat", "bad_block_stat", "bad_count", "bad_status",
        "failure_subset", "failure_bad_subset", "failure_missing_reason", "failure_with_stats",
    ),
    "test_nucloc_sentinels": (),
    "test_v2_seed_delivery": (),
}
REQUIRED_TESTS = tuple(
    f"tests/test_cmap_v2.py::{test}{suffix}"
    for test, cases in _REQUIRED_CASES.items()
    for suffix in (tuple(f"[{case}]" for case in cases) if cases else ("",))
)


class Evidence:
    def __init__(self):
        self.collected = 0
        self.collection_errors = 0
        self.reports = {}

    def pytest_collection_finish(self, session):
        self.collected = len(session.items)

    def pytest_collectreport(self, report):
        self.collection_errors += int(report.failed)

    def pytest_runtest_logreport(self, report):
        if report.when == "call" or report.failed or report.skipped:
            outcome = "xfail_or_xpass" if hasattr(report, "wasxfail") else report.outcome
            if self.reports.get(report.nodeid) != "failed":
                self.reports[report.nodeid] = outcome


def _capture_tests(args):
    import pytest

    output, *options = args
    output = synth._path(output, output=True, version=V2)
    if output != V2.checks_dir / "tests_evidence.json":
        raise ValueError("Unexpected test evidence path")
    evidence = Evidence()
    code = int(pytest.main(options, plugins=[evidence]))
    reports = evidence.reports
    synth._write_json(output, dict(collected=evidence.collected, collection_errors=evidence.collection_errors,
                                   outcomes=reports), version=V2)
    return code


def _run_tests(checks):
    path = checks / "tests_evidence.json"
    command = [
        ".venv/bin/python", "-c", "import sys; from scripts.run_cmap_v2 import _capture_tests; "
        "sys.exit(_capture_tests(sys.argv[1:]))", str(path), *TEST_ARGS,
    ]
    process = subprocess.run(command, cwd=cmap.REPO_ROOT, env={**os.environ, "PYTHONPATH": "src"},
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False)
    path = synth._path(path, version=V2)
    evidence = synth._read_json(path, version=V2) if path.exists() else {}
    return dict(evidence, exit_code=process.returncode, command=command, pythonpath="src")


def _test_result(raw):
    outcomes = raw.get("outcomes", {})
    requirements = {name: outcomes.get(name, "missing") for name in REQUIRED_TESTS}
    collected = raw.get("collected", 0)
    failed = sum(value == "failed" for value in outcomes.values())
    passed = (raw.get("exit_code") == 0 and collected > 0 and raw.get("collection_errors") == 0
              and len(outcomes) == collected and not failed
              and all(outcome == "passed" for outcome in requirements.values()))
    return dict(raw, passed=passed, required=requirements,
                n_passed=sum(value == "passed" for value in outcomes.values()),
                n_skipped=sum(value == "skipped" for value in outcomes.values()), n_failed=failed,
                n_xfail_or_xpass=sum(value == "xfail_or_xpass" for value in outcomes.values()))


def _repo_state():
    return dict(commit=synth._git("rev-parse", "HEAD"), clean=synth._git("status", "--porcelain") == "")


@dataclass(frozen=True)
class Step:
    name: str
    seed: int | None = None

    @property
    def key(self):
        return self.name if self.seed is None else f"{self.name}-{self.seed}"

    @property
    def result(self):
        if self.seed is not None:
            return f"{self.name}/{self.seed}.json"
        return f"{self.name.replace('-', '_')}.json"

    def identity(self):
        return dict(step=self.name, series=self.name if self.seed is not None else None, seed=self.seed)


def _exclusive_start(path, identity, *, version):
    return synth._write_json(path, identity, version=version)


class Registration:
    def __init__(self, *, root=cmap.RAW_DIR, du_root=synth.du_uncompressed.RAW_DIR, version=V2):
        if version.name != "v2":
            raise ValueError("Registration requires v2")
        self.version = version
        self.checks, self.root, self.du_root = _checked_pair(version.checks_dir, root, du_root, version=version)
        self.baseline_path = self.checks / "v2_baseline.json"

    def _read(self, path):
        return synth._read_json(path, version=self.version)

    def _write(self, path, record):
        return synth._write_json(path, record, version=self.version)

    def _hash(self, path):
        return synth._hash(path, version=self.version)

    def _series(self, name):
        return getattr(self.version, f"{name}_seeds")

    def _validate_step(self, step):
        if step.name not in REGISTERED:
            raise ValueError("Unknown registration step")
        if step.name in ("null", "b", "a"):
            if type(step.seed) is not int or step.seed not in self._series(step.name):
                raise ValueError("Unregistered dataset seed")
        elif step.seed is not None:
            raise ValueError("Unexpected dataset seed")

    def _prerequisites(self, step):
        fixed = {
            "tests": (), "seed-check": ("tests",), "open": ("seed-check",),
            "names": ("open",), "source": ("names",), "recovery": ("source",),
            "null": ("recovery",), "b": ("null-summary",), "a": ("b-summary",),
        }
        if step.name.endswith("-summary"):
            series = step.name.split("-", 1)[0]
            return tuple(Step(series, seed) for seed in self._series(series))
        dependencies = tuple(Step(name) for name in fixed[step.name])
        if step.name == "null" and step.seed != self.version.null_seeds[0]:
            return (*dependencies, Step("null", self.version.null_seeds[0]))
        return dependencies

    def _baseline(self):
        state = _repo_state()
        if state["clean"] is not True:
            raise ValueError("Registration requires a clean commit")
        provenance = synth._v2_source_provenance(self.version)
        if provenance["commit"] != state["commit"]:
            raise ValueError("Registration commit changed")
        try:
            protocols = synth._digests(cmap.REPO_ROOT, self.version.protocols, version=self.version)
        except OSError:
            raise ValueError("Frozen protocol missing") from None
        if protocols != dict(V2.protocols) or protocols != self.version.protocols:
            raise ValueError("Frozen protocol digest mismatch")
        return dict(provenance, clean=True, protocol_sha256=protocols,
                    versions=synth.du_confirm._runtime_versions())

    def _verify_baseline(self):
        try:
            record = self._read(self.baseline_path)
        except (OSError, ValueError):
            raise ValueError("Registration baseline unavailable") from None
        if record != self._baseline():
            raise ValueError("Registration baseline changed")
        return self._hash(self.baseline_path)

    def _done(self, step):
        return self.checks / "completed" / f"{step.key}.json"

    def _validate_record(self, step, baseline_sha, observed):
        if step in observed:
            return observed[step]
        dependencies = {dep.result: self._validate_record(dep, baseline_sha, observed)[0]
                        for dep in self._prerequisites(step)}
        path = self.checks / step.result
        try:
            data = synth._path(path, version=self.version).read_bytes()
            digest = sha256(data).hexdigest()
            record = cmap_run._json_record(data)
            completion = self._read(self._done(step))
        except (OSError, ValueError):
            raise ValueError(f"Unavailable prerequisite {step.key}") from None
        if completion != dict(step.identity(), result_sha256=digest):
            raise ValueError(f"Prerequisite completion digest mismatch for {step.key}")
        if (record.get("version") != self.version.name or record.get("mode") != "registered"
                or record.get("baseline_sha256") != baseline_sha
                or record.get("prerequisite_sha256") != dependencies
                or any(record.get(key) != value for key, value in step.identity().items())):
            raise ValueError(f"Prerequisite binding mismatch for {step.key}")
        unavailable_a = (step.name == "a" and record.get("passed") is False
                         and record.get("status") == "不可用" and bool(record.get("error")))
        if record.get("passed") is not True and not unavailable_a:
            raise ValueError(f"Failed prerequisite {step.key}")
        if step.name == "tests" and not _test_result(record)["passed"]:
            raise ValueError("Required tests did not pass")
        if step.name == "source":
            files = synth._verify_source_v2(self.checks / "scenario_source", version=self.version)
            if record.get("source_files_sha256") != files:
                raise ValueError("Frozen scenario source digest mismatch")
        observed[step] = digest, record
        return observed[step]

    def _reject_failed_series(self, step, baseline_sha, observed):
        if step.name not in ("null", "b"):
            return
        for seed in self._series(step.name):
            other = Step(step.name, seed)
            if other != step and synth._path(self._done(other), version=self.version).exists():
                self._validate_record(other, baseline_sha, observed)

    def _dataset(self, step, source, start):
        series = step.name
        if series == "a" and source.fit["all_zero"]:
            return dict(passed=True, skipped=True)
        structure = synth.skeleton(root=self.root, names_path=self.checks / "names.json", version=self.version)
        builder = {"null": synth.make_null, "b": synth.make_b, "a": synth.make_a}[series]
        try:
            dataset = builder(step.seed, source, structure, version=self.version)
            scored = synth.run_dataset(dataset, version=self.version)
            scored["notes"] = dataset.notes
            if scored.get("status") not in synth.TERMINAL:
                raise ValueError("nonterminal_dataset")
        except Exception as error:
            if series == "a":
                return dict(passed=False, status="不可用", error=type(error).__name__)
            return dict(passed=False, gate_passed=False, status="不可计算", error=type(error).__name__)
        result = dict(scored, passed=True)
        if series == "null" and step.seed == self.version.null_seeds[0]:
            estimate = (perf_counter() - start) * len(self.version.null_seeds)
            result["projected_seconds"] = estimate
            if estimate > 8 * 3600:
                result.update(passed=False, budget_stop=True, error="null_budget")
        return result

    def _execute(self, step, direct, start):
        name = step.name
        if name == "tests":
            return _test_result(_run_tests(self.checks))
        if name == "seed-check":
            try:
                return cmap_run.check_seed_overlap_v2(version=self.version)
            except cmap_run.SeedOverlapError as error:
                return error.report
        if name in ("open", "names"):
            return _preflight(name, self.root, self.checks, version=self.version, mode="registered")
        source_dir = self.checks / "scenario_source"
        if name == "source":
            result = synth.build_source_v2(source_dir, root=self.du_root, version=self.version)
            if result["passed"]:
                files = synth._digests(source_dir, synth.SOURCE_FILES, version=self.version)
                self._write(self.checks / "source_digest_v2.json", files)
                result["source_files_sha256"] = files
            return result
        if name.endswith("-summary"):
            series = name.split("-", 1)[0]
            summarize = {"null": synth._null_gate, "b": synth._b_gate, "a": synth._a_summary}[series]
            datasets = {dep.seed: record for dep, (_, record) in direct.items()}
            fields = ("status", "skipped", "error", "local_um", "local_normalized", "fold_fit",
                      "seconds", "notes", "projected_seconds")
            return dict(summarize(datasets, self._series(series)),
                        datasets={seed: {key: record[key] for key in fields if key in record}
                                  for seed, record in datasets.items()},
                        datasets_sha256={dep.seed: digest for dep, (digest, _) in direct.items()})
        source = synth.load_source(source_dir, version=self.version)
        if name == "recovery":
            return synth._recover(source, synth.skeleton(root=self.root, names_path=self.checks / "names.json",
                                                        version=self.version), version=self.version)
        return self._dataset(step, source, start)

    def run(self, name, seed=None):
        step = Step(name, seed)
        self._validate_step(step)
        observed = {}
        started = self.checks / "started" / f"{step.key}.json"
        if synth._path(started, output=True, version=self.version).exists():
            raise FileExistsError(started.name)
        direct = {}
        if name != "tests":
            baseline_sha = self._verify_baseline()
            direct = {dep: self._validate_record(dep, baseline_sha, observed) for dep in self._prerequisites(step)}
            self._reject_failed_series(step, baseline_sha, observed)
        _exclusive_start(started, step.identity(), version=self.version)
        start = perf_counter()
        if name == "tests":
            self._write(self.baseline_path, self._baseline())
            baseline_sha = self._hash(self.baseline_path)
        record = self._execute(step, direct, start)
        result = self._write(self.checks / step.result, dict(
            record, **step.identity(), mode="registered", version=self.version.name,
            baseline_sha256=baseline_sha, prerequisite_sha256={dep.result: dig for dep, (dig, _) in direct.items()},
            seconds=perf_counter() - start,
        ))
        self._write(self._done(step), dict(step.identity(), result_sha256=self._hash(result)))
        return result


def main(argv=None):
    args = _parse(argv)
    try:
        if args.command in DEVELOPMENT:
            path = run_development(args.command, args.round, version=V2)
        else:
            path = Registration(version=V2).run(args.command, getattr(args, "seed", None))
        result = synth._read_json(path, version=V2)
        print(f"{path} SHA-256 {synth._hash(path, version=V2)}")
        print(f'{result.get("seconds", 0):.2f}s {result.get("status", "完成")} '
              f'{"通过" if result["passed"] else "不通过"}')
        return 0 if result["passed"] or result.get("status") == "不可用" else 1
    except cmap.CmapFormatError as error:
        print(f"{error.file}:{error.line}: {error.category}")
    except Exception as error:
        print(f"{args.command}: {type(error).__name__}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
