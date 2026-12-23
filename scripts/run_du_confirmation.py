"""Freeze, dry-run, lock, or run the registered Du 2019 confirmation."""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np

from embryo4d.eval.membrane_free import Arm, load_source_tables
from embryo4d.external import du2019 as du, du_confirm as dc
from embryo4d.manifest import sha256_file


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("freeze", allow_abbrev=False)
    dry = commands.add_parser("dry-run", allow_abbrev=False)
    dry.add_argument("--frozen-sha256", required=True)
    dry.add_argument("--output-dir", required=True, type=Path)
    lock = commands.add_parser("lock", allow_abbrev=False)
    lock.add_argument("--protocol", required=True, type=Path)
    lock.add_argument("--output", required=True, type=Path)
    run = commands.add_parser("run", allow_abbrev=False)
    run.add_argument("--lock", required=True, type=Path)
    run.add_argument("--lock-sha256", required=True)
    run.add_argument("--output-dir", required=True, type=Path)
    return parser


def _new_real_arms():
    return (
        dc.L0CausalGenerator(deterministic_mean=False),
        dc.L0CorrGenerator(structure="kernel", inflate=False, audit=None),
    )


def _new_dummy_arms():
    return dc.DummyGenerator(5.0), dc.DummyGenerator(4.0)


def _context(bundle, open_tables, *, dry: bool):
    factory = _new_dummy_arms if dry else _new_real_arms
    control, test = factory() if dry else (bundle["models"][name] for name in dc.ARMS)
    reference = bundle["models"]["R_src"]
    return dc.Context(
        Arm(dc.ARMS[0], control, dc.M), Arm(dc.ARMS[1], test, dc.M),
        Arm("R_src", reference, len(dc.CV_I0)),
        bundle["graph_means"], bundle["real_nn_p01"], bundle["rs_map"], set(bundle["cell_mu_mid"]),
        factory, open_tables, None,
    )


def _confirmation_plan() -> dc.Plan:
    return dc.Plan("confirmation", du.DU_EVAL, du.DU_EXTRA, du.DU_OPEN, du.DU_FOLDS, dc.BLOCKS,
                   du.LR_COEFFICIENT)


def _dry_plan() -> dc.Plan:
    embryos = ("EMB03", "EMB04", "EMB05")
    return dc.Plan("dry_run", embryos, ("EMB06",), ("EMB01", "EMB02"),
                   {key: (embryo,) for key, embryo in zip("ABC", embryos, strict=True)},
                   dc.BLOCKS, du.LR_COEFFICIENT)


def _probe_output(directory: Path) -> None:
    with NamedTemporaryFile(dir=directory, prefix=".du-output-probe.") as stream:
        stream.write(b"writable\n")
        stream.flush()
        os.fsync(stream.fileno())


def _validate_open_control(tables: du.DuTables) -> None:
    archive = json.loads(dc.OPEN_VALIDATION_PATH.read_text(encoding="utf-8"))["chirality_pairs"]
    if set(tables.embryos) != set(du.DU_OPEN) or set(archive) != set(du.DU_OPEN):
        raise ValueError("Open control does not contain the registered embryos")
    for name, embryo in tables.embryos.items():
        values = du.chirality_pairs(embryo.traj_df)
        if not values["passed"]:
            raise ValueError(f"Open control chirality failed for {name}")
        if dc._canonical_json(values) != dc._canonical_json(archive[name]):
            raise ValueError(f"Open control differs from the frozen result for {name}")


def _log_attempt(lock_sha256, step, exc):
    path = dc.MARKER_PATH.parent / "attempts.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {"started_utc": dc._now(), "step": step, "error": dc._error_text(exc), "lock_sha256": lock_sha256}
    with path.open("ab") as stream:
        stream.write(dc._canonical_json(record) + b"\n")
        stream.flush()
        os.fsync(stream.fileno())


def _verify_numbers(value, field=""):
    if isinstance(value, dict):
        for key, item in value.items():
            _verify_numbers(item, key)
    elif isinstance(value, list):
        for item in value:
            _verify_numbers(item, field)
    elif value is None and field not in ("threshold", "p1_delta_vs_R_macro", "p1_delta_vs_R_by_stage"):
        raise ValueError(f"Dry run: missing finite value for {field}")
    elif isinstance(value, float) and not np.isfinite(value):
        raise ValueError(f"Dry run: non-finite value for {field}")


def _validate_dry(directory, result):
    if result["status"] != "不完整（n < 18）" or result["n"] != 3 or result["interrupted"]:
        raise ValueError(f"Dry run: unexpected main status {result['status']!r}")
    names = ("fold_cv", "lr_rescaled", "stages_19", "reference_r", "secondary_metrics", "counts", "known_only", "du_rs")
    statuses = result["report_only"]
    if statuses != dict.fromkeys(names, "success"):
        raise ValueError(f"Dry run: report-only analyses did not succeed: {statuses!r}")
    required = [
        "start.json", "eligibility.csv", "eligibility.json", "summary.json", "report.md", "end.json",
        *(f"main_block_{b}.json" for b in dc.BLOCKS),
        *(f"report_only/{name}.json" for name in names),
    ]
    for name in required:
        path = directory / name
        if not path.is_file():
            raise ValueError(f"Dry run: missing {name}")
        if name.startswith(("main_block_", "report_only/")) or name == "summary.json":
            _verify_numbers(json.loads(path.read_text(encoding="utf-8")))
    references = json.loads((directory / "report_only/reference_r.json").read_text(encoding="utf-8"))["references"]
    if any(record["status"] != "success" for record in references.values()):
        raise ValueError("Dry run: a reference column failed")


def main(argv=None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    args = make_parser().parse_args(arguments)
    start = perf_counter()
    manifest = {"command": [sys.executable, sys.argv[0], *arguments], "started_utc": dc._now(),
                "status": "running", "step_seconds": {}}
    manifest_path = None
    step = "prepare_output"

    def call(name, fn, *params):
        nonlocal step
        step = name
        started = perf_counter()
        try:
            return fn(*params)
        finally:
            elapsed = perf_counter() - started
            manifest["step_seconds"][name] = elapsed
            print(f"{name} {elapsed:.3f} s", flush=True)

    try:
        git = dc.get_git_info(dc.REPO_ROOT)
        if git["dirty"] is not False or not git["commit"]:
            raise ValueError("Du confirmation requires a clean working tree and a known commit")
        manifest["commit"] = git["commit"]
        if args.command == "freeze":
            directory = dc._checked_output_path(dc.FROZEN_DIR)
            if directory.exists() or directory.is_symlink():
                raise FileExistsError(directory)
            bundle = call("fit_frozen", dc.fit_frozen, load_source_tables())
            call("verify_frozen_fit", dc.verify_frozen_fit, bundle)
            summary = call("save_frozen", dc.save_frozen, bundle, directory)
            manifest_path = directory / "manifest.json"
            manifest["input_sha256"] = summary["input_sha256"]
            manifest["bundle_sha256"] = summary["bundle_sha256"]
            print(directory / "bundle.pkl", flush=True)
            print(summary["bundle_sha256"], flush=True)
        elif args.command == "lock":
            args.output = dc._checked_output_path(args.output)
            if args.output.exists() or args.output.is_symlink():
                raise FileExistsError(args.output)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            manifest_path = args.output.parent / "manifest.json"
            if manifest_path.exists() or manifest_path.is_symlink() or args.output.resolve() == manifest_path.resolve():
                manifest_path = None
                raise ValueError("Lock output requires a new manifest path")
            locked = call("build_lock", dc.build_lock, args.protocol)
            digest = call("write_lock", dc.write_lock, locked, args.output)
            manifest["lock_sha256"] = digest
            print(args.output, flush=True)
            print(digest, flush=True)
        else:
            directory = dc._checked_output_path(args.output_dir)
            directory.mkdir(parents=True, exist_ok=False)
            call("prepare_output", _probe_output, directory)
            manifest_path = directory / "manifest.json"
            if args.command == "run":
                locked = call("verify_lock", dc.verify_lock, args.lock, args.lock_sha256)
                manifest["lock_sha256"] = args.lock_sha256
                frozen_hash = locked["frozen"]["bundle_sha256"]
                bundle = call("load_frozen", dc.load_frozen, dc.FROZEN_DIR, frozen_hash)
                open_tables = call("open_control", _build_open_control)
                step = "context"
                plan, context = _confirmation_plan(), _context(bundle, open_tables, dry=False)
                token = call("unseal", dc.unseal, args.lock, args.lock_sha256)
                context = replace(context, unsealed=token)
            else:
                bundle = call("load_frozen", dc.load_frozen, dc.FROZEN_DIR, args.frozen_sha256)
                plan = _dry_plan()
                open_tables = call("open_tables", du.build_du_tables, plan.open_embryos)
                context = _context(bundle, open_tables, dry=True)
            result = call("execute", dc.execute, plan, context, directory)
            manifest.update(execute_status=result["status"], execute_step_seconds=result["step_seconds"])
            print(result["status"], flush=True)
            if args.command == "dry-run":
                call("validate_dry_run", _validate_dry, directory, result)
            elif result["status"] == "不可计算" or result["interrupted"]:
                raise ValueError("Confirmation ended without a complete calculation; see end.json")
            print(directory, flush=True)
        manifest["status"] = "completed"
        print("completed", flush=True)
        return 0
    except Exception as exc:
        manifest.update(status="stopped", failed_step=step, error=dc._error_text(exc))
        if args.command == "run" and step in ("prepare_output", "verify_lock", "load_frozen", "open_control", "context"):
            _log_attempt(args.lock_sha256, step, exc)
        print("stopped", flush=True)
        print(manifest["error"], file=sys.stderr)
        return 1
    finally:
        if manifest_path is not None:
            manifest["finished_utc"] = dc._now()
            manifest["total_seconds"] = perf_counter() - start
            if args.command == "lock":
                manifest["outputs"] = {args.output.name: sha256_file(args.output)} if args.output.is_file() else {}
            else:
                manifest["outputs"] = dc._output_hashes(manifest_path.parent, excluded=("manifest.json",))
            dc._write_json(manifest_path, manifest)


def _build_open_control():
    tables = du.build_du_tables(du.DU_OPEN)
    _validate_open_control(tables)
    return tables


if __name__ == "__main__":
    raise SystemExit(main())
