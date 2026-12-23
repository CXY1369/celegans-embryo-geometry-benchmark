"""Registered lock validation against an independent, disposable B1 tree."""

import json
import subprocess
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import pytest

from embryo4d.external import cmap, cmap_final as final, cmap_run, cmap_synth
from embryo4d.external.cmap_version import V1, V2, V2_DEPENDENCIES
from embryo4d.external.du_confirm import _canonical_json


B2_FILES = (
    "src/embryo4d/external/cmap_final.py",
    "src/embryo4d/external/cmap_main.py",
    "src/embryo4d/external/cmap_fake_root.py",
    "scripts/run_cmap_v2_final.py",
    "tests/test_cmap_final.py",
    "tests/test_cmap_main.py",
)
SERIES = {"null": range(20261711, 20261731), "b": range(20261731, 20261751), "a": range(20261751, 20261756)}
BASE_STEPS = dict(zip(("tests", "seed_check", "open", "names", "source", "recovery"),
                      (None, "tests", "seed_check", "open", "names", "source"), strict=True))


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_canonical_json(value))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def edit(path, **changes):
    value = json.loads(path.read_bytes())
    value.update(changes)
    write(path, value)
    return value


def git(repo, *args):
    return subprocess.check_output(
        ["git", "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid",
         "-c", "commit.gpgsign=false", "-c", "core.hooksPath=/dev/null", *args],
        cwd=repo, text=True, stderr=subprocess.PIPE,
    ).strip()


def b1_steps():
    for step, prerequisite in BASE_STEPS.items():
        yield step, None, (() if prerequisite is None else (f"{prerequisite}.json",))
    for series, seeds in SERIES.items():
        prereq = {"null": "recovery.json", "b": "null_summary.json", "a": "b_summary.json"}[series]
        paths = []
        for seed in seeds:
            extra = (paths[0],) if series == "null" and paths else ()
            yield series, seed, (prereq, *extra)
            paths.append(f"{series}/{seed}.json")
        yield f"{series}_summary", None, tuple(paths)


@pytest.fixture
def registered(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-q")
    (repo / ".gitignore").write_text("/runs/\n/data/\n")
    for rel in (*V2_DEPENDENCIES, *V2.protocols, "README.md"):
        path = repo / rel
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(f"frozen {rel}\n")
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "B1")
    b1 = git(repo, "rev-parse", "HEAD")
    for rel in B2_FILES:
        (repo / rel).write_text(f"added {rel}\n")
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "B2")
    b2 = git(repo, "rev-parse", "HEAD")
    cfg = replace(
        V2, base_dir=repo / "runs/registered", dev_dir=repo / "runs/cmap_dev_v2",
        extra_protected=(repo / "runs/old",), protocols={p: digest(repo / p) for p in V2.protocols},
        source_expected={p: sha256(p.encode()).hexdigest() for p in ("X.csv", "fit.json")},
        reference_sha256=sha256(b"reference").hexdigest(),
    )
    monkeypatch.setattr(final, "B1_COMMIT", b1)
    monkeypatch.setattr(cmap, "REPO_ROOT", repo)
    checks = cfg.checks_dir
    checks.mkdir(parents=True)
    files = ("source.json", "X.csv", "fit.json")
    for p in files:
        path = checks / "scenario_source" / p
        path.parent.mkdir(exist_ok=True)
        path.write_text(p)
    seed_sha = sha256(cmap_run.seed_table(version=cfg).to_csv(index=False).encode()).hexdigest()
    write(checks / "scenario_source/source.json", {"sampling_seed_sha256": seed_sha})
    source_sha = {p: digest(checks / "scenario_source" / p) for p in files}
    write(checks / "source_digest_v2.json", source_sha)
    root = repo / "data/fake"
    root.mkdir(parents=True)
    (root / "tiny.csv").write_text("fixture")
    manifest = root.parent / f"{root.name}.manifest.sha256"
    manifest.write_text(f"{digest(root / 'tiny.csv')}  tiny.csv\n")
    sample04_dir = repo / "data/sample04"
    sample04_dir.mkdir()
    sample04 = {}
    for frame in (5, 30):
        p = sample04_dir / cmap._filename("Sample04", frame)
        p.write_text(str(frame))
        sample04[str(frame)] = {"sha256": digest(p)}
    monkeypatch.setattr(cmap, "SAMPLE04_DIR", sample04_dir)
    reference = checks / "coordinator_reference_open_a1.json"
    reference.write_bytes(b"reference")
    name_frames = {e: {str(s): {"frame": s, "t_min": float(s), "n_cells": 6}
                       for s in cmap_run.STAGES_MIN} for e in cmap.EVAL}
    write(checks / "v2_baseline.json", {
        "commit": b1, "clean": True, "dependencies_sha256": {p: digest(repo / p) for p in V2_DEPENDENCIES},
        "protocol_sha256": dict(cfg.protocols), "sampling_seed_sha256": seed_sha,
    })
    baseline = digest(checks / "v2_baseline.json")
    payloads = {
        "tests": {"exit_code": 0},
        "seed_check": {"hits": [], "sampling_seed_sha256": seed_sha},
        "open": {"row_rule": cmap.ROW_RULE, "reference_sha256": digest(reference),
                 "manifest_sha256": digest(manifest), "sample04": sample04},
        "names": {"row_rule": cmap.ROW_RULE, "manifest_sha256": digest(manifest),
                  "embryos": {e: {"stages": table} for e, table in name_frames.items()}},
        "source": {"source_files_sha256": source_sha, "sampling_seed_sha256": seed_sha},
        "recovery": {"n": 960, "failures": [], "max_error_deg": .05,
                     "errors_deg": dict(min=0., q1=.01, median=.02, q3=.03, max=.05)},
    }
    for step, seed, prerequisites in b1_steps():
        if seed is not None:
            mean = -.04 if step == "b" else .01
            payload = {"status": "过关" if step == "b" else "不过",
                       "local_um": {"mean_diff": mean, "n_lower": 8 if step == "b" else 0,
                                    "n": 8, "block_means": {str(b): mean for b in cmap_run.BLOCKS}}}
        elif step in payloads:
            payload = payloads[step]
        else:
            payload = {"datasets_sha256": {str(n): digest(checks / p)
                                          for n, p in zip(SERIES[step.split("_")[0]], prerequisites)}}
            if step == "null_summary":
                payload.update(complete=True, n_pass=0, mean=.01, se=0., mean_minus_2se=.01)
            elif step == "b_summary":
                payload.update(complete=True, n_pass=20)
        identity = {"step": step.replace("_", "-"), "series": step if seed is not None else None, "seed": seed}
        rel = f"{step}/{seed}.json" if seed is not None else f"{step}.json"
        path = checks / rel
        write(path, dict(payload, **identity, version="v2", mode="registered", passed=True,
                         baseline_sha256=baseline, prerequisite_sha256={p: digest(checks / p) for p in prerequisites}))
        completion = f"{step}-{seed}" if seed is not None else step.replace("_", "-")
        write(checks / "completed" / f"{completion}.json", dict(identity, result_sha256=digest(path)))
    write(checks / "tests_evidence.json", {"fixture": True})
    outcomes = {p: "passed" for p in final.required_tests()}
    evidence = {"outcomes": outcomes, "collected": len(outcomes), "collection_errors": 0}
    write(checks / "b2_tests_evidence.json", evidence)
    write(checks / "b2_tests.json", dict(evidence, exit_code=0, passed=True, commit=b2, clean=True,
          required=outcomes, evidence_sha256=digest(checks / "b2_tests_evidence.json"),
          dependencies_sha256={p: digest(repo / p) for p in (*V2_DEPENDENCIES, *B2_FILES)}))
    return SimpleNamespace(repo=repo, cfg=cfg, root=root, checks=checks, manifest=manifest, b1=b1, b2=b2,
                           name_frames=name_frames)


def real_mapping(monkeypatch, r):
    """Map formal constants and bound root defaults to disposable paths."""
    monkeypatch.setattr(cmap, "RAW_DIR", r.root)
    monkeypatch.setattr(cmap, "MANIFEST", r.manifest)
    monkeypatch.setattr(cmap, "MANIFEST_SHA256", digest(r.manifest))
    monkeypatch.setattr(cmap, "V2", r.cfg)
    monkeypatch.setattr(final, "V2", r.cfg)
    monkeypatch.setitem(cmap.open_once.__kwdefaults__, "root", r.root)
    monkeypatch.setitem(final.build_lock.__kwdefaults__, "root", r.root)
    monkeypatch.setitem(final.build_lock.__kwdefaults__, "config", r.cfg)
    monkeypatch.setitem(final.write_lock.__kwdefaults__, "config", r.cfg)
    monkeypatch.setitem(final.verify_lock.__kwdefaults__, "root", r.root)
    monkeypatch.setitem(final.verify_lock.__kwdefaults__, "version", r.cfg)


def replace_result(r, rel, **changes):
    """Maintain B1 framing so business-value tests reach the intended check."""
    checks = r.checks
    edit(checks / rel, **changes)
    for step, seed, prerequisites in b1_steps():
        name = f"{step}/{seed}.json" if seed is not None else f"{step}.json"
        path = checks / name
        edit(path, prerequisite_sha256={p: digest(checks / p) for p in prerequisites})
        stem = f"{step}-{seed}" if seed is not None else step.replace("_", "-")
        edit(checks / "completed" / f"{stem}.json", result_sha256=digest(path))


def test_registered_git(registered):
    r = registered
    (r.repo / "dirty.txt").write_text("dirty")
    with pytest.raises(final.LockError, match="dirty"):
        final.build_lock(config=r.cfg, root=r.root)


def test_registered_ancestor(registered, monkeypatch):
    r = registered
    git(r.repo, "checkout", "-q", "--orphan", "unrelated")
    git(r.repo, "commit", "-qm", "unrelated")
    with pytest.raises(final.LockError, match="ancestor"):
        final.build_lock(config=r.cfg, root=r.root)


@pytest.mark.parametrize("kind", ["modify", "add", "delete"])
def test_registered_diff(registered, kind):
    r = registered
    path = r.repo / V2_DEPENDENCIES[0]
    if kind == "modify":
        path.write_text("modified")
    elif kind == "delete":
        path.unlink()
    else:
        (r.repo / "extra.txt").write_text("extra")
    git(r.repo, "add", "-A")
    git(r.repo, "commit", "-qm", kind)
    with pytest.raises(final.LockError, match="diff"):
        final.build_lock(config=r.cfg, root=r.root)


@pytest.mark.parametrize("kind", ["dependency", "protocol"])
def test_registered_frozen_digest(registered, kind):
    r = registered
    field = "dependencies_sha256" if kind == "dependency" else "protocol_sha256"
    value = json.loads((r.checks / "v2_baseline.json").read_bytes())[field]
    value[next(iter(value))] = "0" * 64
    edit(r.checks / "v2_baseline.json", **{field: value})
    with pytest.raises(final.LockError, match=kind):
        final.build_lock(config=r.cfg, root=r.root)


@pytest.mark.parametrize("defect", ["missing", "extra", "digest"])
def test_registered_completion(registered, defect):
    r = registered
    p = r.checks / "completed/tests.json"
    if defect == "missing":
        p.unlink()
    elif defect == "extra":
        (p.parent / "extra.json").write_bytes(p.read_bytes())
    else:
        edit(p, result_sha256="0" * 64)
    with pytest.raises(final.LockError, match="completion"):
        final.build_lock(config=r.cfg, root=r.root)


@pytest.mark.parametrize("defect", ["nan", "duplicate", "prerequisite"])
def test_registered_strict_result(registered, defect):
    r = registered
    p = r.checks / "names.json"
    if defect == "prerequisite":
        edit(p, prerequisite_sha256={})
    else:
        insert = b'"other":NaN,' if defect == "nan" else b'"passed":true,'
        p.write_bytes(b"{" + insert + p.read_bytes()[1:])
    edit(r.checks / "completed/names.json", result_sha256=digest(p))
    with pytest.raises(final.LockError, match="JSON|prerequisite"):
        final.build_lock(config=r.cfg, root=r.root)


@pytest.mark.parametrize("series", ["null", "b"])
def test_registered_rejudges_gate(registered, series):
    r = registered
    seeds = list(SERIES[series])
    changed = seeds[:2] if series == "null" else seeds[:5]
    mean = -.05 if series == "null" else .02
    status = "过关" if series == "null" else "不过"
    for seed in changed:
        replace_result(r, f"{series}/{seed}.json", status=status, local_um={
            "n": 8, "mean_diff": mean, "n_lower": 8 if series == "null" else 0,
            "block_means": {str(b): mean for b in cmap_run.BLOCKS},
        })
    replace_result(r, f"{series}_summary.json", datasets_sha256={
        str(n): digest(r.checks / f"{series}/{n}.json") for n in seeds
    })
    with pytest.raises(final.LockError, match=f"{series} gate"):
        final.build_lock(config=r.cfg, root=r.root)


@pytest.mark.parametrize("defect", ["n", "failures", "boundary", "unequal", "unordered"])
def test_registered_recovery(registered, defect):
    r = registered
    changes = {
        "n": {"n": 959}, "failures": {"failures": ["synthetic"]},
        "boundary": {"max_error_deg": .1}, "unequal": {"max_error_deg": .06},
        "unordered": {"errors_deg": dict(min=0., q1=.02, median=.01, q3=.03, max=.05)},
    }
    replace_result(r, "recovery.json", **changes[defect])
    with pytest.raises(final.LockError, match="recovery"):
        final.build_lock(config=r.cfg, root=r.root)


def test_registered_source(registered):
    r = registered
    (r.checks / "scenario_source/X.csv").write_text("changed")
    with pytest.raises(final.LockError, match="source"):
        final.build_lock(config=r.cfg, root=r.root)


@pytest.mark.parametrize("defect", ["reference", "sample04", "source",
                                  "baseline_seed", "check_seed", "result_seed", "scenario_seed"])
def test_registered_cross_checks(registered, defect):
    r = registered
    if defect == "reference":
        path = r.checks / "coordinator_reference_open_a1.json"
        old = path.read_bytes()
        path.write_bytes(b"R" + old[1:])
    elif defect == "sample04":
        sample = json.loads((r.checks / "open.json").read_bytes())["sample04"]
        sample["5"]["sha256"] = "0" * 64
        replace_result(r, "open.json", sample04=sample)
    elif defect == "source":
        hashes = json.loads((r.checks / "source.json").read_bytes())["source_files_sha256"]
        hashes["source.json"] = "0" * 64
        replace_result(r, "source.json", source_files_sha256=hashes)
    elif defect == "baseline_seed":
        baseline = r.checks / "v2_baseline.json"
        edit(baseline, sampling_seed_sha256="0" * 64)
        for step, seed, _ in b1_steps():
            name = f"{step}/{seed}.json" if seed is not None else f"{step}.json"
            replace_result(r, name, baseline_sha256=digest(baseline))
    elif defect == "scenario_seed":
        path = r.checks / "scenario_source/source.json"
        edit(path, sampling_seed_sha256="0" * 64)
        hashes = edit(r.checks / "source_digest_v2.json", **{"source.json": digest(path)})
        replace_result(r, "source.json", source_files_sha256=hashes)
    else:
        name = "seed_check.json" if defect == "check_seed" else "source.json"
        replace_result(r, name, sampling_seed_sha256="0" * 64)
    with pytest.raises(final.LockError, match="reference|sample04|source|seed"):
        final.build_lock(config=r.cfg, root=r.root)


@pytest.mark.parametrize("defect", ["failed", "skipped", "commit", "dependencies"])
def test_registered_b2_evidence(registered, defect):
    r = registered
    path = r.checks / "b2_tests.json"
    if defect in {"failed", "skipped"}:
        evidence = r.checks / "b2_tests_evidence.json"
        outcomes = json.loads(evidence.read_bytes())["outcomes"]
        outcomes[next(iter(outcomes))] = defect
        edit(evidence, outcomes=outcomes)
        edit(path, outcomes=outcomes, required=outcomes, evidence_sha256=digest(evidence))
    elif defect == "commit":
        edit(path, commit=r.b1)
    else:
        edit(path, dependencies_sha256={})
    with pytest.raises(final.LockError, match="B2 tests"):
        final.build_lock(config=r.cfg, root=r.root)


def test_registered_hash_inventory(registered):
    r = registered
    results = {f"{step}/{seed}.json" if seed is not None else f"{step}.json"
               for step, seed, _ in b1_steps()}
    completions = {f"completed/{step}-{seed}.json" if seed is not None
                   else f"completed/{step.replace('_', '-')}.json" for step, seed, _ in b1_steps()}
    extras = {"v2_baseline.json", "b2_tests.json", "b2_tests_evidence.json", "tests_evidence.json",
              "source_digest_v2.json", "coordinator_reference_open_a1.json",
              "scenario_source/X.csv", "scenario_source/fit.json", "scenario_source/source.json"}
    expected = {p: digest(r.checks / p) for p in results | completions | extras}
    assert len(results) == len(completions) == 54
    lock = final.build_lock(config=r.cfg, root=r.root)
    assert lock["checks_sha256"] == expected
    assert lock["name_frames"] == r.name_frames


def test_registered_a_chain_changed(registered, monkeypatch):
    r = registered
    real_mapping(monkeypatch, r)
    lock = final.build_lock()
    path = r.cfg.base_dir / "lock.json"
    sha = final.write_lock(lock)
    replace_result(r, "a/20261751.json", report_only_note="changed")
    replace_result(r, "a_summary.json", datasets_sha256={
        str(seed): digest(r.checks / f"a/{seed}.json") for seed in SERIES["a"]
    })
    assert final.build_lock()["checks_sha256"] != lock["checks_sha256"]
    with pytest.raises(final.LockError, match="checks_sha256"):
        final.verify_lock(path, sha)


@pytest.mark.parametrize("defect", ["sha", "version", "path", "field", "extra", "missing", "dev"])
def test_registered_verify(registered, monkeypatch, defect):
    r = registered
    real_mapping(monkeypatch, r)
    lock = final.build_lock()
    path = r.cfg.base_dir / "lock.json"
    if defect == "path":
        path = r.cfg.base_dir / "other.json"
    elif defect == "field":
        lock["commit_b2"] = r.b1
    elif defect == "extra":
        lock["extra"] = 0
    elif defect == "missing":
        del lock["commit_b2"]
    elif defect == "dev":
        lock = {"mode": "dev", "name_frames": r.name_frames}
    write(path, lock)
    with pytest.raises(final.LockError):
        final.verify_lock(path, "0" * 64 if defect == "sha" else digest(path),
                          version=V1 if defect == "version" else r.cfg)


@pytest.mark.parametrize("present", ["marker", "run", "ancestor"])
def test_registered_unopened(registered, monkeypatch, present):
    r = registered
    real_mapping(monkeypatch, r)
    sha = final.write_lock(final.build_lock())
    base = r.cfg.base_dir
    if present == "marker":
        r.cfg.marker_path.touch()
    elif present == "run":
        (base / "run").mkdir()
    else:
        alias = base.parent / "alias"
        alias.symlink_to(base.parent, target_is_directory=True)
        r.cfg = replace(r.cfg, base_dir=alias / base.name)
        monkeypatch.setattr(final, "V2", r.cfg)
    path = r.cfg.base_dir / "lock.json"
    with pytest.raises(final.LockError):
        final.verify_lock(path, sha, version=r.cfg)
    if present == "ancestor":
        with pytest.raises(final.LockError):
            final.verify_lock(path, sha, version=r.cfg, require_unopened=False)
    else:
        assert final.verify_lock(path, sha, version=r.cfg, require_unopened=False)["mode"] == "registered"


def test_registered_write_once(registered, monkeypatch):
    r = registered
    real_mapping(monkeypatch, r)
    lock = final.build_lock()
    sha = final.write_lock(lock)
    with pytest.raises((final.LockError, FileExistsError)):
        final.write_lock(dict(lock, mode="dev"))
    assert digest(r.cfg.base_dir / "lock.json") == sha


def test_registered_roundtrip_without_coordinates(registered, monkeypatch):
    r = registered
    real_mapping(monkeypatch, r)
    original = cmap._read_file

    def prohibited(*args, **kwargs):
        pytest.fail("coordinates requested while locking")

    def names_only(*args, **kwargs):
        if kwargs.get("coordinates"):
            prohibited()
        return original(*args, **kwargs)

    monkeypatch.setattr(cmap, "read_coordinates", prohibited)
    monkeypatch.setattr(cmap, "_read_file", names_only)
    one, two = final.build_lock(), final.build_lock()
    assert _canonical_json(one) == _canonical_json(two)
    sha = final.write_lock(one)
    assert final.verify_lock(r.cfg.base_dir / "lock.json", sha) == one
