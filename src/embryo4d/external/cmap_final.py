"""Independent reconstruction and verification of the CMap v2 lock."""

from __future__ import annotations

import math
import os
import re
import subprocess
import tempfile
from hashlib import sha256
from pathlib import Path
from statistics import stdev

from embryo4d.baselines.l0 import MIN_SAMPLES_FULL_COV
from embryo4d.baselines.l0_corr import LENGTH_GRID, SHARE_GRID
from embryo4d.eval.constants import P3_KNN_K, STAGES_MIN
from embryo4d.manifest import get_git_info, sha256_file

from . import cmap, cmap_run, cmap_synth, du_roll
from .cmap_version import V1, V2, V2_DEPENDENCIES
from .du_confirm import _canonical_json, _runtime_versions

B1_COMMIT = "aee185289d56d07f56b0a0889ca1b5bf2fc85ea6"
B2_FILES = (
    "src/embryo4d/external/cmap_final.py",
    "src/embryo4d/external/cmap_main.py",
    "src/embryo4d/external/cmap_fake_root.py",
    "scripts/run_cmap_v2_final.py",
    "tests/test_cmap_final.py",
    "tests/test_cmap_main.py",
)
B2_DEPENDENCIES = (*V2_DEPENDENCIES, *B2_FILES)
TEST_EXCLUSION = "tests/test_du_confirm.py::test_real_open_dry_run_uses_no_tested_models"
DEV_SEED_BASE = 20269991
HEX = re.compile(r"[0-9a-f]{64}")
ROUND = re.compile(r"b2_[A-Za-z0-9_-]+")
NUMERICAL = frozenset(cmap_run.STATUSES[:3])

# Exact inventory is checked against the pytest call reports.
_REQUIRED_CASES = {
    'tests/test_cmap_final.py': {
        'test_registered_git': (),
        'test_registered_ancestor': (),
        'test_registered_diff': ('modify', 'add', 'delete'),
        'test_registered_frozen_digest': ('dependency', 'protocol'),
        'test_registered_completion': ('missing', 'extra', 'digest'),
        'test_registered_strict_result': ('nan', 'duplicate', 'prerequisite'),
        'test_registered_rejudges_gate': ('null', 'b'),
        'test_registered_recovery': ('n', 'failures', 'boundary', 'unequal', 'unordered'),
        'test_registered_source': (),
        'test_registered_cross_checks': ('reference', 'sample04', 'source', 'baseline_seed', 'check_seed', 'result_seed', 'scenario_seed'),
        'test_registered_b2_evidence': ('failed', 'skipped', 'commit', 'dependencies'),
        'test_registered_hash_inventory': (),
        'test_registered_a_chain_changed': (),
        'test_registered_verify': ('sha', 'version', 'path', 'field', 'extra', 'missing', 'dev'),
        'test_registered_unopened': ('marker', 'run', 'ancestor'),
        'test_registered_write_once': (),
        'test_registered_roundtrip_without_coordinates': (),
    },
    'tests/test_cmap_main.py': {
        'test_no_access_on_invalid_lock': ('version', 'names', 'dependency', 'sha', 'other_path', 'existing_run', 'different_run', 'symlink'),
        'test_marker_version_boundaries': ('True', 'False'),
        'test_run_directory_appears_after_validation': (),
        'test_invalid_approval': ('missing', 'location', 'link', 'substring', 'wrong', 'duplicate'),
        'test_name_frames_change': (),
        'test_eligibility': ('axis-\\u65e0\\u6cd5\\u5b9a\\u8f74-None', 'chirality-\\u624b\\u6027\\u4e0d\\u5408\\u683c-None', 'stage-\\u9636\\u6bb5\\u8986\\u76d6\\u4e0d\\u5408\\u683c-None', 'partial_blank-\\u6280\\u672f\\u5f02\\u5e38-partial_blank', 'mother_with_coords-\\u6280\\u672f\\u5f02\\u5e38-mother_with_coords', 'duplicate_name-\\u6280\\u672f\\u5f02\\u5e38-duplicate_name', 'nonfinite-\\u6280\\u672f\\u5f02\\u5e38-nonfinite', 'mother_child_overlap-\\u6280\\u672f\\u5f02\\u5e38-mother_child_overlap', 'names-\\u6280\\u672f\\u5f02\\u5e38-name_mismatch', 'frames-\\u6280\\u672f\\u5f02\\u5e38-frame_mismatch'),
        'test_eligibility_interrupt': (),
        'test_commit_status': ('technical-\\u4e0d\\u53ef\\u8ba1\\u7b97-7-5', 'six-\\u4e0d\\u5b8c\\u6574-6-4', 'all_lower-\\u8fc7\\u5173-7-5', 'one_higher-\\u4e2d\\u95f4-7-5'),
        'test_fold_failure_summary': (),
        'test_interrupt_preserves_commits': ('before_summary', 'after_summary'),
        'test_commit_readback_invalid': ('score', 'reason'),
        'test_atomic_commit': (),
        'test_report_items_isolated': ('1', '2', '3', '4', '5', '6a', '6b', '7', '8'),
        'test_report_replay': ('none', 'score', 'exception'),
        'test_per_frame_rejected_names': ('names0-1', 'names1-2'),
        'test_leave_one_description': (),
        'test_energy_identity': (),
        'test_filtered_description_keeps_denominator': (),
        'test_reports_preserve_main_files': (),
        'test_report_protocol_text': (),
        'test_full_dev_chain': (),
    },
}
REQUIRED_TESTS = tuple(
    f"{file}::{test}{suffix}" for file, cases in _REQUIRED_CASES.items()
    for test, parameters in cases.items()
    for suffix in (tuple(f"[{value}]" for value in parameters) if parameters else ("",))
)


class LockError(ValueError):
    pass


def demand(condition, category):
    if not condition:
        raise LockError(category)


def json_record(raw, category):
    try:
        return cmap_run._json_record(raw)
    except (ValueError, TypeError, RecursionError):
        raise LockError(f"Invalid JSON: {category}") from None


def unlinked(path):
    """Resolve paths while rejecting symlinks, including dangling links and ancestors."""
    path = Path(os.path.abspath(path))
    demand(not any(p.is_symlink() for p in (path, *path.parents)), "linked path")
    resolved = path.resolve()
    demand(resolved == path, "linked path")
    demand(all(not p.exists() or p.is_dir() for p in path.parents), "invalid path ancestor")
    return resolved


def proper_path(path, *, under):
    lexical = Path(os.path.abspath(path))
    demand(lexical.is_relative_to(under), "path outside allowed directory")
    resolved = unlinked(lexical)
    demand(resolved.is_relative_to(under), "path outside allowed directory")
    return resolved


def dev_directory(config):
    base = Path(os.path.abspath(config.base_dir))
    home = Path(os.path.abspath(V2.dev_dir))
    demand(config is not V2 and config.name == "v2" and config.seed_base == DEV_SEED_BASE
           and config.groups == V2.groups and base.parent == home and ROUND.fullmatch(base.name),
           "invalid development configuration")
    return dev_path(base, base)


def dev_path(path, base):
    lexical = Path(os.path.abspath(path))
    protected = (cmap.RAW_DIR, cmap.SAMPLE04_DIR, V2.base_dir, V1.base_dir, *cmap.PROTECTED_RUNS, *V2.extra_protected)
    demand(not any(lexical.is_relative_to(p) for p in protected), "protected development path")
    result = proper_path(lexical, under=base)
    demand(not any(result.is_relative_to(p) for p in protected), "protected development path")
    return result


def sync_directory(directory):
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def exclusive_write(path, data):
    """Publish one fully flushed file without replacing a competing writer."""
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            os.link(temporary, path)
        finally:
            temporary.unlink()
    sync_directory(path.parent)


def dependencies():
    return {name: sha256_file(cmap.REPO_ROOT / name) for name in B2_DEPENDENCIES}


def _sample_seed_sha(config):
    seeds = cmap_run.seed_table(version=config)
    demand(len(seeds) == seeds.seed.nunique() == 512, "seed table")
    return sha256(seeds.to_csv(index=False).encode()).hexdigest()


def _constants(config, *, mode, commit_b1, commit_b2):
    registered = mode == "registered"
    base = config.base_dir.resolve()
    return {
        "version": "v2", "mode": mode, "commit_b1": commit_b1, "commit_b2": commit_b2,
        "embryos": {
            e: {"serial": cmap_run.SERIAL.get(e), "dt_e": cmap.DT[e], "group": V2.group_of.get(e),
                "role": "eval" if e in cmap.EVAL else "open"}
            for e in (*cmap.EVAL, *cmap.OPEN)
        },
        "grouping_basis": "同一日历日期 = 同一次成像（v2 第 1.1 节，作者修订）",
        "row_rule": cmap.ROW_RULE, "sampling_seed_sha256": _sample_seed_sha(config),
        "M": cmap_run.M, "blocks": list(cmap_run.BLOCKS), "seed_base": config.seed_base,
        "model": {"length_grid": list(LENGTH_GRID), "share_grid": SHARE_GRID.tolist(),
                  "min_samples_full_cov": MIN_SAMPLES_FULL_COV},
        "deroll": {name: getattr(du_roll, name) for name in ("RHO_EPS", "GAUGE_EPS", "CONVERGE_DEG", "MAX_ITER")},
        "frame_and_scale": {"voxel_um": cmap.VOXEL_UM, "tolerance": cmap.TOL_CMAP,
                            "dt_floor": cmap.DT_FLOOR, "stages_min": list(STAGES_MIN), "p3_knn_k": P3_KNN_K},
        "decision": {name: getattr(cmap_run, name) for name in
                     ("PASS_MEAN_UM", "MIN_LOWER", "MIN_NEGATIVE_BLOCKS", "MIN_N")},
        "statuses": list(cmap_run.STATUSES), "eligibility_results": list(cmap_run.ELIGIBILITY_RESULTS),
        "versions": _runtime_versions(), "marker_path": str(config.marker_path if registered else base / "dev-marker.json"),
        "run_root": str(base / "run"),
    }


def _manifest(root, *, real):
    path = cmap.MANIFEST if real else root.with_name(f"{root.name}.manifest.sha256")
    path = unlinked(path)
    if real:
        verified = cmap.verify_manifest(root, version=V2)
    raw = path.read_bytes()
    digest = sha256(raw).hexdigest()
    files = {}
    for line in raw.decode("utf-8").splitlines():
        fields = line.strip().split("  ")
        demand(len(fields) in (2, 3) and HEX.fullmatch(fields[0]), "manifest record")
        name = fields[1]
        demand(name and Path(name).as_posix() == name and not Path(name).is_absolute()
               and ".." not in Path(name).parts and name not in files, "manifest path")
        files[name] = fields[0]
    demand(files, "empty manifest")
    if real:
        demand(verified == digest, "manifest changed during verification")
    else:
        observed = {}
        for folder, directories, names in os.walk(root, followlinks=False):
            for name in directories:
                unlinked(Path(folder) / name)
            for name in names:
                p = unlinked(Path(folder) / name)
                demand(p.is_file(), "manifest file type")
                observed[p.relative_to(root).as_posix()] = sha256_file(p)
        demand(files == observed, "manifest file set or digest")
    return {"manifest_sha256": digest, "files_sha256": files}


def _git(*args):
    return subprocess.run(["git", *args], cwd=cmap.REPO_ROOT, capture_output=True, text=True, check=False)


def _check_git(baseline):
    git = get_git_info(cmap.REPO_ROOT)
    b1, b2 = baseline.get("commit"), git.get("commit")
    demand(git.get("dirty") is False and b2, "dirty or missing B2 commit")
    demand(baseline.get("clean") is True and b1 == B1_COMMIT, "invalid B1 baseline")
    demand(_git("merge-base", "--is-ancestor", b1, b2).returncode == 0, "B1 is not an ancestor")
    diff = _git("diff", "--name-status", "--no-renames", b1, b2)
    allowed = {"M\tREADME.md", *(f"A\t{name}" for name in B2_FILES)}
    demand(diff.returncode == 0 and set(diff.stdout.splitlines()) <= allowed, "unexpected git diff")
    return b1, b2


def _steps(config):
    fixed = (
        ("tests", (), "tests.json"), ("seed-check", ("tests.json",), "seed_check.json"),
        ("open", ("seed_check.json",), "open.json"), ("names", ("open.json",), "names.json"),
        ("source", ("names.json",), "source.json"), ("recovery", ("source.json",), "recovery.json"),
    )
    for step, prerequisites, path in fixed:
        yield step, path, None, prerequisites
    for series, previous in (("null", "recovery"), ("b", "null_summary"), ("a", "b_summary")):
        seeds = tuple(getattr(config, f"{series}_seeds"))
        paths = tuple(f"{series}/{seed}.json" for seed in seeds)
        for index, (seed, path) in enumerate(zip(seeds, paths, strict=True)):
            prerequisites = (f"{previous}.json", paths[0]) if series == "null" and index else (f"{previous}.json",)
            yield series, path, seed, prerequisites
        yield f"{series}-summary", f"{series}_summary.json", None, paths


def _check_tree(checks, config, baseline_sha):
    records, hashes = {}, {"v2_baseline.json": baseline_sha}
    steps = tuple(_steps(config))
    expected_completed = {f"{step}{f'-{seed}' if seed is not None else ''}.json"
                          for step, _, seed, _ in steps}
    completed = unlinked(checks / "completed")
    demand(completed.is_dir() and {path.name for path in completed.iterdir()} == expected_completed,
           "completion file set")
    for step, path, seed, prerequisites in steps:
        raw = unlinked(checks / path).read_bytes()
        records[path] = record = json_record(raw, path)
        hashes[path] = digest = sha256(raw).hexdigest()
        relative = f"completed/{step}{f'-{seed}' if seed is not None else ''}.json"
        completion_raw = unlinked(checks / relative).read_bytes()
        completion = json_record(completion_raw, relative)
        hashes[relative] = sha256(completion_raw).hexdigest()
        identity = {"step": step, "series": step if seed is not None else None, "seed": seed}
        demand(all(key in completion and completion[key] == value and type(completion[key]) is type(value)
                   for key, value in identity.items()) and completion.get("result_sha256") == digest,
               f"completion mismatch: {relative}")
        demand(all(key in record and record[key] == value and type(record[key]) is type(value)
                   for key, value in identity.items()) and record.get("version") == "v2"
               and record.get("mode") == "registered" and record.get("baseline_sha256") == baseline_sha,
               f"result identity: {path}")
        demand(record.get("prerequisite_sha256") == {name: hashes[name] for name in prerequisites},
               f"prerequisite mismatch: {path}")
    for relative in ("b2_tests_evidence.json", "b2_tests.json", "tests_evidence.json", "source_digest_v2.json",
                     "scenario_source/X.csv", "scenario_source/fit.json", "scenario_source/source.json",
                     "coordinator_reference_open_a1.json"):
        hashes[relative] = sha256_file(unlinked(checks / relative))
    return records, hashes


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _recovery(record, config):
    quantiles = [record["errors_deg"][key] for key in ("min", "q1", "median", "q3", "max")]
    worst = record["max_error_deg"]
    demand(record["passed"] is True and type(record["n"]) is int
           and record["n"] == len(cmap_synth.recovery_keys(version=config)) and record["failures"] == []
           and all(map(_finite, quantiles)) and quantiles == sorted(quantiles)
           and _finite(worst) and 0 <= quantiles[0] <= worst < .1 and quantiles[-1] == worst,
           "recovery summary")


def _gate(records, hashes, config, series):
    seeds = getattr(config, f"{series}_seeds")
    means, states, expected_hashes = [], [], {}
    category = f"{series} gate"
    for seed in seeds:
        path = f"{series}/{seed}.json"
        record = records[path]
        metric = record["local_um"]
        demand(record["passed"] is True and metric["n"] == len(cmap.EVAL)
               and _finite(metric["mean_diff"]) and type(metric["n_lower"]) is int
               and 0 <= metric["n_lower"] <= metric["n"]
               and metric["block_means"].keys() == {str(b) for b in cmap_run.BLOCKS}
               and all(map(_finite, metric["block_means"].values())), category)
        state = cmap_run.status(metric)
        demand(state in NUMERICAL and state == record["status"], category)
        states.append(state)
        means.append(metric["mean_diff"])
        expected_hashes[str(seed)] = hashes[path]
    summary = records[f"{series}_summary.json"]
    count = states.count("过关")
    demand(len(states) == 20 and summary["complete"] is True and summary["passed"] is True
           and type(summary["n_pass"]) is int and summary["n_pass"] == count
           and summary["datasets_sha256"] == expected_hashes, category)
    if series == "b":
        demand(count >= 16, category)
    else:
        mean = math.fsum(means) / len(means)
        se = stdev(means) / math.sqrt(len(means))
        lower = mean - 2 * se
        demand(count <= 1 and lower >= cmap_run.PASS_MEAN_UM, category)
        for key, expected in (("mean", mean), ("se", se), ("mean_minus_2se", lower)):
            demand(_finite(summary[key]) and abs(summary[key] - expected) <= 1e-12, category)


def _checks(records, hashes, checks, baseline, config, manifest, sample04):
    tests, seeds, opened, names, source = (records[f"{name}.json"] for name in
                                          ("tests", "seed_check", "open", "names", "source"))
    demand(tests["passed"] is True and type(tests["exit_code"]) is int and tests["exit_code"] == 0, "B1 tests")
    demand(seeds["passed"] is True and seeds["hits"] == [], "seed overlap")
    for record in (opened, names):
        demand(record["passed"] is True and record["row_rule"] == cmap.ROW_RULE
               and record["manifest_sha256"] == manifest["manifest_sha256"], "preflight")
    reference_sha = hashes["coordinator_reference_open_a1.json"]
    demand(reference_sha == config.reference_sha256 == opened["reference_sha256"], "reference digest")
    demand({frame: item["sha256"] for frame, item in opened["sample04"].items()} == sample04, "sample04 digest")
    scenario_hashes = {name: hashes[f"scenario_source/{name}"] for name in ("X.csv", "fit.json", "source.json")}
    source_digest = json_record((checks / "source_digest_v2.json").read_bytes(), "source_digest_v2.json")
    demand(source["passed"] is True and source_digest == scenario_hashes == source["source_files_sha256"]
           and {key: scenario_hashes[key] for key in ("X.csv", "fit.json")} == config.source_expected, "source digest")
    scenario = json_record((checks / "scenario_source/source.json").read_bytes(), "scenario source")
    seed_sha = _sample_seed_sha(config)
    demand(all(item.get("sampling_seed_sha256") == seed_sha for item in (baseline, seeds, source, scenario)),
           "sampling seed digest")
    _recovery(records["recovery.json"], config)
    for series in ("null", "b"):
        _gate(records, hashes, config, series)
    stages = {e: names["embryos"][e]["stages"] for e in cmap.EVAL}
    for table in stages.values():
        demand(table.keys() == {str(stage) for stage in STAGES_MIN} and all(
            row.keys() == {"frame", "t_min", "n_cells"} and type(row["frame"]) is int and row["frame"] > 0
            and _finite(row["t_min"]) and type(row["n_cells"]) is int and row["n_cells"] > 0
            for row in table.values()), "name frame table")
    return stages


def required_tests(outcomes=None):
    if outcomes is None:
        return REQUIRED_TESTS
    observed = {node: outcomes.get(node, "missing") for node in REQUIRED_TESTS}
    demand(all(result == "passed" for result in observed.values()), "B2 tests required outcomes")
    return observed


def check_test_evidence(value):
    outcomes = value["outcomes"]
    demand(type(value["collected"]) is int and value["collected"] > 0
           and type(value["collection_errors"]) is int and value["collection_errors"] == 0
           and len(outcomes) == value["collected"] and type(value["exit_code"]) is int
           and value["exit_code"] == 0 and not value.get("interrupted", False), "B2 tests collection/result")
    platform = {"tests/test_cmap_run.py::test_open_once_token_does_not_survive_fork"} if not hasattr(os, "fork") else set()
    demand(all(result == "passed" or (result == "skipped" and node in platform)
               for node, result in outcomes.items()), "B2 tests nonpassing outcome")
    return required_tests(outcomes)


def _check_b2(checks, hashes, commit, deps):
    value = json_record((checks / "b2_tests.json").read_bytes(), "B2 tests summary")
    original = json_record((checks / "b2_tests_evidence.json").read_bytes(), "B2 tests evidence")
    required = check_test_evidence(value)
    demand(value["passed"] is True and value["clean"] is True and value["commit"] == commit
           and value["dependencies_sha256"] == deps and value["evidence_sha256"] == hashes["b2_tests_evidence.json"]
           and value["required"] == required and all(value[field] == original[field]
               for field in ("collected", "collection_errors", "outcomes")), "B2 tests evidence or provenance")


def build_lock(*, config=V2, root=cmap.RAW_DIR):
    """Rebuild the registered lock from its independent on-disk inputs."""
    try:
        raw_path = Path(os.path.abspath(root))
        real = raw_path == cmap.RAW_DIR
        demand(real and config is V2 or not real and all(
            not config.base_dir.is_relative_to(p) for p in (V1.base_dir, V2.base_dir)), "registered root/config mismatch")
        demand(real or not raw_path.is_relative_to(cmap.RAW_DIR), "registered root/config mismatch")
        root = unlinked(raw_path)
        checks = unlinked(config.checks_dir)
        baseline_raw = unlinked(checks / "v2_baseline.json").read_bytes()
        baseline = json_record(baseline_raw, "v2_baseline.json")
        b1, b2 = _check_git(baseline)
        deps = dependencies()
        demand(baseline["dependencies_sha256"] == {name: deps[name] for name in V2_DEPENDENCIES},
               "frozen dependency digest")
        protocols = {name: sha256_file(cmap.REPO_ROOT / name) for name in config.protocols}
        demand(protocols == dict(config.protocols) == baseline["protocol_sha256"], "protocol digest")
        manifest = _manifest(root, real=real)
        sample04 = {str(frame): sha256_file(unlinked(cmap.SAMPLE04_DIR / cmap._filename("Sample04", frame)))
                    for frame in (5, 30)}
        records, hashes = _check_tree(checks, config, sha256(baseline_raw).hexdigest())
        stages = _checks(records, hashes, checks, baseline, config, manifest, sample04)
        _check_b2(checks, hashes, b2, deps)
        return dict(_constants(config, mode="registered", commit_b1=b1, commit_b2=b2), **manifest,
                    dependencies_sha256=deps, protocol_sha256=protocols, sample04_sha256=sample04,
                    checks_sha256=hashes, name_frames=stages)
    except LockError:
        raise
    except (OSError, ValueError, RuntimeError, TypeError, KeyError, AttributeError, OverflowError) as error:
        raise LockError(f"registered lock input: {type(error).__name__}") from None


def build_dev_lock(*, config, root):
    from .cmap_main import name_frame_tables

    try:
        base = dev_directory(config)
        root = dev_path(root, base)
        demand(root != base and root.is_dir(), "invalid development root")
        manifest = _manifest(root, real=False)
        return dict(_constants(config, mode="dev", commit_b1=None, commit_b2=None), **manifest,
                    dependencies_sha256=dependencies(), name_frames=name_frame_tables(root, config=config))
    except LockError:
        raise
    except (OSError, ValueError, RuntimeError, TypeError, KeyError) as error:
        raise LockError(f"development lock input: {type(error).__name__}") from None


def write_lock(lock, *, config=V2):
    try:
        base = unlinked(V2.base_dir) if config is V2 else dev_directory(config)
        target = unlinked(base / "lock.json")
        demand(lock.get("mode") == ("registered" if config is V2 else "dev"), "lock mode")
        data = _canonical_json(lock)
        exclusive_write(target, data)
        return sha256(data).hexdigest()
    except LockError:
        raise
    except (OSError, ValueError, TypeError) as error:
        raise LockError(f"lock write: {type(error).__name__}") from None


def verify_lock(path, expected_sha256, *, version=V2, root=cmap.RAW_DIR, require_unopened=True, config=None):
    try:
        demand(version is V2, "lock version")
        raw_path = Path(os.path.abspath(root))
        real = raw_path == cmap.RAW_DIR
        if config is None:
            base = unlinked(V2.base_dir)
            demand(real and base.is_dir(), "registered root/config mismatch")
            path = unlinked(path)
            demand(path == base / "lock.json", "registered lock path")
            if require_unopened:
                demand(not os.path.lexists(V2.marker_path) and not os.path.lexists(base / "run"),
                       "registered marker or run already exists")
        else:
            base = dev_directory(config)
            root = dev_path(root, base)
            path = dev_path(path, base)
            demand(path == base / "lock.json", "development lock path")
        raw = path.read_bytes()
        demand(HEX.fullmatch(expected_sha256) and sha256(raw).hexdigest() == expected_sha256, "lock SHA-256")
        lock = json_record(raw, "lock")
        demand(lock.get("mode") == ("registered" if config is None else "dev"), "lock mode")
        current = build_lock(config=V2, root=root) if config is None else build_dev_lock(config=config, root=root)
        demand(lock.keys() == current.keys(), "lock keys")
        for key, value in current.items():
            demand(_canonical_json(lock[key]) == _canonical_json(value), f"lock field changed: {key}")
        return lock
    except LockError:
        raise
    except (OSError, ValueError, RuntimeError, TypeError, KeyError, AttributeError) as error:
        raise LockError(f"lock verification: {type(error).__name__}") from None
