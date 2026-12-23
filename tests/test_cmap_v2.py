from dataclasses import replace
from hashlib import sha256

import pandas as pd

from embryo4d.eval.constants import STAGES_MIN
from embryo4d.external import cmap, cmap_run, cmap_synth as synth
from embryo4d.external.du_confirm import _canonical_json

_REAL_RUN_DATASET = synth.run_dataset
_REAL_RECOVERY = synth._recover

def fixture():
    points = {"ABa": (3, 2, 0), "ABp": (1, 2, 1), "ABal": (3, 2, 0), "ABar": (3, -2, 0),
              "ABpl": (1, 2, 1), "ABpr": (1, -2, 1), "EMS": (-4, 0, -2), "P2": (-6, 0, 1)}
    first = ("ABa", "ABp", "EMS", "P2")
    later = ("ABal", "ABar", "ABpl", "ABpr", "EMS", "P2")
    frames = {1: first, **{1 + time: later for time in STAGES_MIN}}
    rows = [(i, cell, j, *xyz) for i in range(1, 11) for j in (0, 100) for cell, xyz in points.items()]
    source = synth.Source(pd.DataFrame(rows, columns=synth.X_COLUMNS), {"fit": {"global_iso_std": .7}})
    items = {e: synth.Skeleton(e, i, cmap_run.GROUP_OF[e], 1., 1, frames)
             for i, e in enumerate(cmap.EVAL, 1)}
    dataset = synth.make_null(784, source, items, noise=False)
    axes = {}
    for i, (name, embryo) in enumerate(dataset.axes.items()):
        traj = embryo.traj_df.copy()
        traj[cmap.BODY] *= 1. + i / 10
        axes[name] = replace(embryo, traj_df=traj)
    return replace(dataset, axes=axes)

def stable(value):
    if isinstance(value, dict):
        return {k: stable(v) for k, v in value.items() if k not in ('seconds', 'model_seconds')}
    if isinstance(value, list):
        return [stable(v) for v in value]
    return value

import importlib
from pathlib import Path

import pytest


V1_SEED_SHA = "c41a119c8c871ea32bac5e8cd7db494befc027c43fe399dcb675124d99941ddb"
V1_OUTPUT = Path(__file__).with_name("fixtures") / "cmap_v1_dataset.json"
GROUPS_V2 = {
    "H1": ("WT_Sample1", "WT_Sample8"),
    "H2": ("WT_Sample4", "WT_Sample5"),
    "H3": ("WT_Sample2",), "H4": ("WT_Sample3",),
    "H5": ("WT_Sample6",), "H6": ("WT_Sample7",),
}


def versions():
    name = "embryo4d.external.cmap_version"
    assert importlib.util.find_spec(name), "CMap version configuration is missing"
    module = importlib.import_module(name)
    return module.V1, module.V2


def scores(**kwargs):
    return synth.run_dataset(fixture(), dt=dict.fromkeys(cmap.EVAL, 1.), **kwargs)


def assert_v1_result(result):
    assert result["status"] in synth.TERMINAL
    assert set(result["fold_fit"]) == set(cmap.GROUPS)
    assert _canonical_json(stable(result)) == V1_OUTPUT.read_bytes()


def test_v1_baseline(monkeypatch):
    assert sha256(cmap_run.seed_table().to_csv(index=False).encode()).hexdigest() == V1_SEED_SHA
    assert_v1_result(scores())
    result = scores()
    result["local_um"]["mean_diff"] += .1
    with pytest.raises(AssertionError):
        assert_v1_result(result)
    monkeypatch.setattr(cmap_run, "SEED_BASE", 20261502)
    assert sha256(cmap_run.seed_table().to_csv(index=False).encode()).hexdigest() != V1_SEED_SHA


def test_versions():
    v1, v2 = versions()
    assert v1.groups == cmap.GROUPS
    assert v1.group_of == cmap_run.GROUP_OF
    assert v1.checks_dir == synth.CHECKS_DIR
    assert v1.marker_path == cmap.MARKER_PATH
    assert v1.dev_dir == synth.DEV_DIR
    assert v1.seed_base == cmap_run.SEED_BASE
    assert v1.recovery_seed == synth.RECOVERY_SEED
    assert v1.null_seeds == synth.NULL_SEEDS
    assert v1.b_seeds == synth.B_SEEDS
    assert v1.a_seeds == synth.A_SEEDS
    assert v1.protocols == synth.PROTOCOLS
    assert v2.groups == GROUPS_V2
    assert sorted(e for group in v2.groups.values() for e in group) == sorted(cmap.EVAL)
    assert tuple(v1.expected_folds.values()) == (5, 6, 7, 7, 7)
    assert tuple(v2.expected_folds.values()) == (6, 6, 7, 7, 7, 7)


def test_explicit_v1_and_version_isolation():
    v1, v2 = versions()
    assert sha256(cmap_run.seed_table(version=v1).to_csv(index=False).encode()).hexdigest() == V1_SEED_SHA
    assert_v1_result(scores(version=v1))
    result = scores(version=v2)
    assert result["status"] in synth.TERMINAL
    assert set(result["fold_fit"]) == set(GROUPS_V2)
    assert result["local_um"]["k"] == 6
    assert_v1_result(scores(version=v1))


@pytest.mark.parametrize(("excluded", "n_folds", "h1_donors", "scored"), [
    ("WT_Sample2", 5, 5, ("WT_Sample1", "WT_Sample8")),
    ("WT_Sample1", 6, 6, ("WT_Sample8",)),
])
def test_missing_embryo(excluded, n_folds, h1_donors, scored):
    _, v2 = versions()
    eligible = set(cmap.EVAL) - {excluded}
    folds = cmap_run.folds(eligible, version=v2)
    assert len(folds) == n_folds
    assert len(folds[0].donors) == h1_donors
    assert folds[0].scored == scored
    cmap_run.check_folds(folds, eligible, v2)


@pytest.mark.parametrize("defect", ["missing", "duplicate", "in_group", "old_groups"])
def test_bad_folds(defect):
    v1, v2 = versions()
    folds = cmap_run.folds(cmap.EVAL, version=v2)
    if defect == "missing":
        folds.pop()
    elif defect == "duplicate":
        folds.append(folds[0])
    elif defect == "in_group":
        folds[0] = replace(folds[0], donors=(*folds[0].donors[1:], folds[0].scored[0]))
    else:
        folds = cmap_run.folds(cmap.EVAL, version=v1)
    with pytest.raises(ValueError, match="fold|donor"):
        cmap_run.check_folds(folds, cmap.EVAL, v2)


@pytest.mark.parametrize("defect", ["missing", "swapped", "duplicate_donor", "wrong_donor"])
def test_aggregate_validates_folds(defect):
    _, v2 = versions()
    records = [dict(group=f.group, scored=f.scored, donors=f.donors)
               for f in cmap_run.folds(cmap.EVAL, version=v2)]
    if defect == "missing":
        records.pop()
    elif defect == "swapped":
        records[0]["scored"], records[1]["scored"] = records[1]["scored"], records[0]["scored"]
    elif defect == "duplicate_donor":
        records[0]["donors"] = (records[0]["donors"][1], *records[0]["donors"][1:])
    else:
        records[0]["donors"] = (records[0]["scored"][0], *records[0]["donors"][1:])
    with pytest.raises(ValueError, match="fold|scored|donor"):
        cmap_run.aggregate(records, eligible=cmap.EVAL, version=v2)


@pytest.mark.parametrize("defect", ["valid", "missing", "wrong_key", "repeat", "nan", "inf", "boundary"])
def test_recovery_keys(defect):
    v1, v2 = versions()
    assert len(synth.recovery_keys(version=v1)) == 800
    assert len(synth.recovery_keys(version=v2)) == 960
    records = [(g, s, e, .01) for g in GROUPS_V2 for s in STAGES_MIN for e in cmap.EVAL]
    if defect == "missing":
        records.pop()
    elif defect == "wrong_key":
        records[-1] = ("wrong", *records[-1][1:])
    elif defect == "repeat":
        records.append(records[0])
    elif defect != "valid":
        records[-1] = (*records[-1][:3], {"nan": float("nan"), "inf": float("inf"), "boundary": .1}[defect])
    assert synth.validate_recovery(records, version=v2)["passed"] is (defect == "valid")


def test_sampling_table_size():
    for version in versions():
        assert len(cmap_run.seed_table(version=version)) == len(cmap.EVAL) * len(cmap_run.BLOCKS) * cmap_run.M == 512


@pytest.mark.parametrize("output", [True, False])
def test_protected_path(tmp_path, output):
    protected = tmp_path / "old"
    protected.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(protected, target_is_directory=True)
    for location in (protected, alias):
        with pytest.raises(cmap.CmapFormatError, match="protected_path"):
            cmap.checked_path(location / "artifact", output=output, extra_protected=(protected,))


def test_seed_overlap_v2():
    _, version = versions()
    report = cmap_run.check_seed_overlap_v2(version=version)
    assert report["hits"] == []
    assert report["passed"] is True
    assert report["expanded_prior"]["size"] == 6_438_912


@pytest.mark.parametrize("kind", ["seed_base", "recovery_seed", "known", "internal"])
def test_seed_collision(kind):
    _, version = versions()
    changes = {
        "seed_base": {"seed_base": 20261501},
        "recovery_seed": {"recovery_seed": 20261510},
        "known": {"recovery_seed": 20261124},
        "internal": {"b_seeds": (version.null_seeds[0],)},
    }
    with pytest.raises(cmap_run.SeedOverlapError) as error:
        cmap_run.check_seed_overlap_v2(version=replace(version, **changes[kind]))
    assert error.value.report["passed"] is False
    assert error.value.report["hits"]


@pytest.mark.parametrize("defect", ["archive", "extra", "missing", "track", "X.csv", "fit.json", None])
def test_source_build_and_inputs(tmp_path, monkeypatch, defect):
    _, version = versions()
    du = synth.du_uncompressed
    root = tmp_path / "du"
    tracks = root / "extracted"
    tracks.mkdir(parents=True)
    archive = root / "WT-uncompressed.7z"
    archive.write_bytes(b"fake archive")
    archive_digest = sha256(archive.read_bytes()).hexdigest()
    monkeypatch.setattr(du, "ARCHIVE_SHA256", archive_digest if defect != "archive" else "0" * 64)
    members = {}
    for embryo in du.ALL:
        track = tracks / f"{embryo}.txt"
        track.write_text(embryo)
        members[track.name] = sha256(track.read_bytes()).hexdigest()
    if defect == "extra":
        members["extra.txt"] = "0" * 64
    if defect == "missing":
        members.pop(next(iter(members)))
    if defect == "track":
        next(tracks.iterdir()).write_text("mismatch")
    monkeypatch.setattr(du, "archive_member_hashes", lambda path: members)
    expected = {name: sha256(name.encode()).hexdigest() for name in ("X.csv", "fit.json")}
    version = replace(version, base_dir=tmp_path / "registered", dev_dir=tmp_path / "dev", source_expected=expected)
    out = version.dev_dir / "r01" / "scenario_source"
    out.parent.mkdir(parents=True)
    calls = []

    def build(out_dir, *, root, embryos):
        calls.append((root, embryos))
        for name in expected:
            (out_dir / name).write_text(name if name != defect else "changed")
        return {}

    def forbidden(*args, **kwargs):
        pytest.fail("v1 source entry point called")

    monkeypatch.setattr(synth, "_build_source", build)
    for name in ("build_source", "run_source", "_check_source_digest"):
        monkeypatch.setattr(synth, name, forbidden)
    monkeypatch.setattr(synth, "_v2_source_provenance", lambda version: {})
    result = synth.build_source_v2(out, root=root, version=version)
    if defect in ("archive", "extra", "missing", "track"):
        assert calls == []
    else:
        assert calls == [(root, du.ALL)]
    assert result["passed"] is (defect is None)
    if defect is None:
        assert result["input_sha256"] == members
        assert result["files"] == expected


def test_v2_cli_forbids_checks_dir(tmp_path):
    name = "scripts.run_cmap_v2"
    assert importlib.util.find_spec(name), "Missing v2 CLI"
    cli = importlib.import_module(name)
    with pytest.raises(SystemExit) as error:
        cli.main(["dev-open", "r01", "--checks-dir", str(tmp_path)])
    assert error.value.code == 2


def _cli():
    return importlib.import_module("scripts.run_cmap_v2")


@pytest.mark.parametrize("case", ["pass", "null_failure", "b_failure", "budget", "a_unavailable", "a_skip"])
def test_registration_chain(tmp_path, monkeypatch, case):
    cli = _cli()
    assert hasattr(cli, "Registration"), "Missing bound v2 registration chain"
    version, root, du_root = _registration_fixture(tmp_path, monkeypatch, case)
    job = cli.Registration(version=version, root=root, du_root=du_root)
    for step in ("tests", "seed-check", "open", "names", "source", "recovery"):
        assert _registration_result(job, step)["passed"]
    first, second = version.null_seeds
    record = _registration_result(job, "null", first)
    if case in ("null_failure", "budget"):
        assert not record["passed"]
        assert bool(record.get("budget_stop")) is (case == "budget")
        with pytest.raises(ValueError, match="prerequisite"):
            job.run("null", second)
        with pytest.raises(ValueError, match="prerequisite"):
            job.run("b", version.b_seeds[0])
        return
    assert record["passed"]
    assert _registration_result(job, "null", second)["passed"]
    assert _registration_result(job, "null-summary")["passed"]
    for seed in version.b_seeds:
        record = _registration_result(job, "b", seed)
        if case == "b_failure":
            assert not record["passed"]
            with pytest.raises(ValueError, match="prerequisite"):
                job.run("a", version.a_seeds[0])
            return
        assert record["passed"]
    assert _registration_result(job, "b-summary")["passed"]
    for seed in version.a_seeds:
        record = _registration_result(job, "a", seed)
        if case == "a_unavailable" and seed == version.a_seeds[0]:
            assert not record["passed"] and record["status"] == "不可用" and record["error"]
            assert "private-field" not in record["error"]
        elif case == "a_skip":
            assert record["passed"] and record["skipped"]
        else:
            assert record["passed"] and record["status"] in synth.TERMINAL
    assert _registration_result(job, "a-summary")["passed"]


@pytest.mark.parametrize("defect", [
    "missing", "failed", "missing_test", "skipped_test", "xfailed_test", "already_started",
    "dependency", "old_open", "names", "source", "swapped_seeds", "protocol_sha",
    "missing_protocol", "names_business_field",
])
def test_registration_refuses_invalid_prerequisites(tmp_path, monkeypatch, defect):
    cli = _cli()
    assert hasattr(cli, "Registration"), "Missing registration prerequisite validation"
    _check_registration_refusal(cli, tmp_path, monkeypatch, defect)


def test_registration_exclusive_start(tmp_path):
    cli = _cli()
    assert hasattr(cli, "_exclusive_start"), "Missing exclusive registration record"
    from concurrent.futures import ThreadPoolExecutor

    _, v2 = versions()
    path = tmp_path / "started.json"

    def start():
        try:
            cli._exclusive_start(path, {"step": "tests"}, version=v2)
            return True
        except FileExistsError:
            return False

    with ThreadPoolExecutor(max_workers=2) as workers:
        assert sorted(workers.map(lambda _: start(), range(2))) == [False, True]


@pytest.mark.parametrize("defect", [
    "ok", "bad_csv_hash", "short_csv", "wrong_embryo", "wrong_group", "wrong_result",
    "invalid_json", "wrong_n", "wrong_k", "wrong_eligible", "extra_status",
    "missing_status", "wrong_priority", "bad_stage", "missing_stage",
    "eligible_terminal", "missing_fold", "bad_fold_hash", "bad_eligibility_hash",
    "bad_donors", "bad_scored", "bad_scale", "bad_edge", "bad_stage_row", "bad_delta",
    "bad_mean", "bad_embryo_stat", "bad_block_stat", "bad_count", "bad_status",
    "failure_subset", "failure_bad_subset", "failure_missing_reason", "failure_with_stats",
])
def test_commit_points(defect):
    assert hasattr(cmap_run, "validate_commit_points"), "Missing pure commit-point validation"
    _check_commit_point(defect)


def _registration_fixture(tmp_path, monkeypatch, case="pass"):
    cli = _cli()
    _, v2 = versions()
    root, du_root = tmp_path / "cmap", tmp_path / "du"
    tracks = du_root / "extracted"
    tracks.mkdir(parents=True)
    archive = du_root / "WT-uncompressed.7z"
    archive.write_bytes(b"fixture archive")
    du = synth.du_uncompressed
    monkeypatch.setattr(du, "ARCHIVE_SHA256", sha256(archive.read_bytes()).hexdigest())
    for embryo in du.ALL:
        (tracks / f"{embryo}.txt").write_text(embryo)
    members = {path.name: sha256(path.read_bytes()).hexdigest() for path in tracks.iterdir()}
    monkeypatch.setattr(du, "archive_member_hashes", lambda path: members)
    science = {
        "X.csv": b"source,cell,j,ap,lr,dv\n1,ABa,0,1,2,3\n",
        "fit.json": _canonical_json(dict(all_zero=case == "a_skip")),
    }
    version = replace(v2, base_dir=tmp_path / "registered", dev_dir=tmp_path / "dev",
                      null_seeds=(11, 12), b_seeds=(21, 22), a_seeds=(31, 32), recovery_seed=10,
                      source_expected={name: sha256(data).hexdigest() for name, data in science.items()})

    def build(out, *, root, embryos):
        for name, data in science.items():
            (out / name).write_bytes(data)
        return {}

    commit = synth._git("rev-parse", "HEAD")
    monkeypatch.setattr(cli, "_repo_state", lambda: dict(commit=commit, clean=True))
    monkeypatch.setattr(synth, "_build_source", build)
    monkeypatch.setattr(cli, "_run_tests", lambda checks: _fake_tests(cli))
    monkeypatch.setattr(cmap_run, "check_seed_overlap_v2", lambda **kw: dict(passed=True, hits=[]))
    monkeypatch.setattr(cli.run_cmap, "_check_open", lambda *a, **kw: None)
    monkeypatch.setattr(cli.run_cmap, "_check_names", lambda *a, **kw: None)
    monkeypatch.setattr(synth, "skeleton", lambda **kw: {})
    monkeypatch.setattr(synth, "_recover", lambda *a, **kw: dict(passed=True))
    if case == "budget":
        from itertools import count
        ticks = count(step=16_000)
        monkeypatch.setattr(cli, "perf_counter", lambda: next(ticks))

    def builder(seed, source, structure, *, version):
        if case == "a_unavailable" and seed == version.a_seeds[0]:
            raise ValueError("private-field")
        return synth.Dataset({}, {}, dict(case_seed=seed))

    def scoring(dataset, *, version):
        seed = dataset.notes["case_seed"]
        if ((case == "null_failure" and seed == version.null_seeds[0])
                or (case == "b_failure" and seed == version.b_seeds[0])):
            return dict(status="不可计算")
        return dict(status="过关" if seed in version.b_seeds else "中间", local_um={"mean_diff": -.01},
                    local_normalized={"mean_diff": -.001}, fold_fit={})

    for name in ("make_null", "make_b", "make_a"):
        monkeypatch.setattr(synth, name, builder)
    monkeypatch.setattr(synth, "run_dataset", scoring)
    return version, root, du_root


def _fake_tests(cli):
    return dict(collected=len(cli.REQUIRED_TESTS), collection_errors=0, exit_code=0,
                outcomes=dict.fromkeys(cli.REQUIRED_TESTS, "passed"), command=["pytest"])


def _registration_result(job, step, seed=None):
    return synth._read_json(job.run(step, seed), version=job.version)


def _check_registration_refusal(cli, tmp_path, monkeypatch, defect):
    version, root, du_root = _registration_fixture(tmp_path, monkeypatch)
    dependency = tmp_path / "depends.py"
    dependency.write_text("frozen")
    monkeypatch.setattr(synth, "V2_DEPENDENCIES", (*synth.V2_DEPENDENCIES, str(dependency)))
    job = cli.Registration(version=version, root=root, du_root=du_root)
    checks = version.checks_dir
    if defect in ("failed", "missing_test", "skipped_test", "xfailed_test"):
        test = _fake_tests(cli)
        example = next(node for node in cli.REQUIRED_TESTS if "test_bad_folds[missing]" in node)
        if defect == "failed":
            test["outcomes"][example] = "failed"
            test["exit_code"] = 1
        elif defect == "missing_test":
            del test["outcomes"][example]
            test["collected"] -= 1
        else:
            test["outcomes"][example] = {"skipped_test": "skipped", "xfailed_test": "xfail_or_xpass"}[defect]
        monkeypatch.setattr(cli, "_run_tests", lambda checks: test)
        assert not _registration_result(job, "tests")["passed"]
        with pytest.raises(ValueError, match="Failed prerequisite tests"):
            job.run("seed-check")
        return
    if defect == "missing":
        with pytest.raises(ValueError, match="baseline unavailable"):
            job.run("seed-check")
        assert not (checks / "started").exists()
        return

    assert _registration_result(job, "tests")["passed"]
    if defect == "already_started":
        with pytest.raises(FileExistsError, match="tests"):
            job.run("tests")
        return
    if defect == "dependency":
        dependency.write_text("tampered")
        with pytest.raises(ValueError, match="baseline changed"):
            job.run("seed-check")
        return
    if defect in ("protocol_sha", "missing_protocol"):
        original = synth._digests

        def changed(folder, names, **kwargs):
            if names == version.protocols:
                if defect == "missing_protocol":
                    raise FileNotFoundError("v2 protocol")
                return dict(version.protocols, **{next(reversed(version.protocols)): "0" * 64})
            return original(folder, names, **kwargs)

        monkeypatch.setattr(synth, "_digests", changed)
        with pytest.raises(ValueError, match="protocol (digest mismatch|missing)"):
            job.run("seed-check")
        return

    for step in ("seed-check", "open", "names"):
        assert _registration_result(job, step)["passed"]
    if defect == "old_open":
        target = checks / "open.json"
        target.write_bytes(_canonical_json(dict(passed=True, version="v1")))
        with pytest.raises(ValueError, match="completion digest mismatch for open"):
            job.run("source")
    elif defect in ("names", "names_business_field"):
        target = checks / "names.json"
        names = synth._read_json(target)
        names["row_rule" if defect == "names" else "embryos"] = "changed"
        target.write_bytes(_canonical_json(names))
        monkeypatch.setattr(synth, "build_source_v2", lambda *a, **kw: pytest.fail("Constructed source"))
        with pytest.raises(ValueError, match="completion digest mismatch for names"):
            job.run("source")
    elif defect == "source":
        assert _registration_result(job, "source")["passed"]
        target = checks / "scenario_source/source.json"
        record = synth._read_json(target)
        target.write_bytes(_canonical_json(dict(record, seconds=0.)))
        with pytest.raises(ValueError, match="Frozen scenario source digest mismatch"):
            job.run("recovery")
    elif defect == "swapped_seeds":
        for step in ("source", "recovery"):
            assert _registration_result(job, step)["passed"]
        left, right = version.null_seeds
        assert _registration_result(job, "null", left)["passed"]
        assert _registration_result(job, "null", right)["passed"]
        left_path, right_path = (checks / f"null/{seed}.json" for seed in (left, right))
        left_bytes, right_bytes = left_path.read_bytes(), right_path.read_bytes()
        left_path.write_bytes(right_bytes)
        right_path.write_bytes(left_bytes)
        with pytest.raises(ValueError, match=f"completion digest mismatch for null-{left}"):
            job.run("null-summary")


def _check_commit_point(defect):
    _, v2 = versions()
    groups = v2.group_of
    states = dict.fromkeys(cmap.EVAL, "合格")
    if defect in ("missing_status", "wrong_priority", "eligible_terminal"):
        states["WT_Sample1"] = "技术异常"
    if defect == "wrong_priority":
        states["WT_Sample2"] = "无法定轴"
    eligible = sorted(e for e in states if states[e] == "合格")
    stage_table = {e: {s: {"frame": s, "t_min": s, "n_cells": 10} for s in STAGES_MIN} for e in states}
    lines = [(e, groups[e], result) for e, result in states.items()]
    if defect == "short_csv":
        lines.pop()
    elif defect == "wrong_embryo":
        lines[-1] = ("outside", *lines[-1][1:])
    elif defect == "wrong_group":
        lines[-1] = (lines[-1][0], "H6", lines[-1][2])
    elif defect == "wrong_result":
        lines[-1] = (*lines[-1][:2], "invalid")
    csv = ("embryo,group,result\n" + "\n".join(",".join(values) for values in lines)).encode()
    folds = cmap_run.folds(eligible, version=v2)
    first = dict(n=len(eligible), k=len(folds), eligible=eligible, stages=stage_table,
                 csv_sha256=sha256(csv).hexdigest())
    if defect == "bad_csv_hash":
        first["csv_sha256"] = "bad"
    elif defect in ("wrong_n", "wrong_k"):
        first[defect[-1]] += 1
    elif defect == "wrong_eligible":
        first["eligible"] = eligible[:-1]
    elif defect in ("extra_status", "wrong_priority"):
        first["status"] = "不完整"
    elif defect == "eligible_terminal":
        first["status"] = "不可计算"
    elif defect == "missing_stage":
        first["stages"] = {e: stage_table[e] for e in eligible[:-1]}
    elif defect == "bad_stage":
        import copy
        first["stages"] = copy.deepcopy(stage_table)
        first["stages"][eligible[0]][10]["frame"] += 1
    first_data = _canonical_json(first)
    if defect == "invalid_json":
        first_data = b'{"n":8,"n":8}'

    records = {}
    stages = dict.fromkeys(STAGES_MIN, 30.)
    template = {s: {"ABa": [0., 0., 0.]} for s in STAGES_MIN}
    for fold in folds:
        angles = cmap_run.GroupAngles(
            {e: dict.fromkeys(STAGES_MIN, 0.) for e in fold.donors},
            {e: dict.fromkeys(STAGES_MIN, 0.) for e in fold.scored},
            None, None, None,
        )
        rows = [
            dict(embryo=e, block=b, generator=arm, p3_local_by_stage=dict.fromkeys(STAGES_MIN, delta),
                 p3_full_by_stage=dict.fromkeys(STAGES_MIN, delta * 2), M=16, edges_sha256="a" * 64,
                 n_edges_by_stage=dict.fromkeys(STAGES_MIN, 6))
            for e in fold.scored for b in cmap_run.BLOCKS for arm, delta in zip(cmap_run.ARMS, (.004, .001))
        ]
        record = cmap_run.fold_record(fold, rows, stages.copy(), dict(ell=10., share=dict.fromkeys(STAGES_MIN, .5)),
                                      None, angles)
        records[f"fold_{fold.group}.json"] = dict(record, templates=template)
    stats = cmap_run.aggregate(records.values(), eligible=eligible, version=v2)
    second = {key: stats[key] for key in ("local_um", "local_normalized")}
    second.update(status=cmap_run.status(stats["local_um"]), n=len(eligible), k=len(folds),
                  eligibility_sha256=sha256(first_data).hexdigest())
    example = next(iter(records.values()))
    if defect == "bad_donors":
        example["donors"][0] = example["scored"][0]
    elif defect == "bad_scored":
        example["scored"].pop()
    elif defect == "bad_scale":
        example["r_s_centered_um"][10] = 0.
    elif defect == "bad_edge":
        example["rows"][0]["edges_sha256"] = "b" * 64
    elif defect == "bad_stage_row":
        example["rows"][0]["p3_local_by_stage"].pop(10)
    elif defect == "bad_delta":
        example["deltas"][0]["local_um"] += 1
    files = {name: _canonical_json(record) for name, record in records.items()}
    manifest = {name: sha256(data).hexdigest() for name, data in files.items()}
    if defect == "missing_fold":
        manifest.pop(next(iter(manifest)))
    elif defect == "bad_fold_hash":
        manifest[next(iter(manifest))] = "bad"
    elif defect == "bad_eligibility_hash":
        second["eligibility_sha256"] = "bad"
    elif defect == "bad_mean":
        second["local_um"]["mean_diff"] += .1
    elif defect == "bad_embryo_stat":
        second["local_um"]["by_embryo"][eligible[0]] += .1
    elif defect == "bad_block_stat":
        second["local_um"]["block_means"][10] += .1
    elif defect == "bad_count":
        second["local_um"]["n_lower"] -= 1
    elif defect == "bad_status":
        second["status"] = "不过"
    elif defect.startswith("failure_"):
        second["status"] = "不可计算"
        second["error"] = "template_failure" if defect != "failure_missing_reason" else " "
        if defect != "failure_with_stats":
            del second["local_um"], second["local_normalized"]
        manifest = {next(iter(manifest)): next(iter(manifest.values()))}
        if defect == "failure_bad_subset":
            manifest["fold_X.json"] = "bad"
    second["folds_sha256"] = manifest
    decision = cmap_run.validate_commit_points(csv, first_data, _canonical_json(second), files, stage_table,
                                               version=v2)
    invalid_first = {"bad_csv_hash", "short_csv", "wrong_embryo", "wrong_group", "wrong_result",
                     "invalid_json", "wrong_n", "wrong_k", "wrong_eligible", "extra_status",
                     "missing_status", "wrong_priority", "bad_stage", "missing_stage"}
    assert decision["eligibility_valid"] is (defect not in invalid_first)
    assert decision["summary_valid"] is (defect in {"ok", "failure_subset"})
    assert decision["status"] == ("过关" if defect == "ok" else "不可计算")


def test_nucloc_sentinels(tmp_path, capsys, caplog):
    import csv
    from dataclasses import asdict
    from test_cmap import row, write

    _, version = versions()
    embryo = cmap.OPEN[0]
    path = write(tmp_path, embryo, 1, [row("ABa"), row("ABp")])
    baseline = path.read_bytes()
    before = (cmap.read_names(embryo, root=tmp_path, version=version),
              cmap.read_coordinates(embryo, root=tmp_path, version=version))
    markers = ("volume-ignored-599a", "surface-ignored-86be")
    with path.open(newline="") as stream:
        rows = list(csv.reader(stream))
    for values in rows[1:]:
        values[5:7] = markers
    with path.open("w", newline="") as stream:
        csv.writer(stream).writerows(rows)
    updated = path.read_bytes()
    assert sha256(updated).hexdigest() == cmap.sha256_file(path)
    assert sha256(updated).digest() != sha256(baseline).digest()
    after = (cmap.read_names(embryo, root=tmp_path, version=version),
             cmap.read_coordinates(embryo, root=tmp_path, version=version))
    for old, new in zip(before, after, strict=True):
        pd.testing.assert_frame_equal(old.kept, new.kept)
        assert old.counts == new.counts and old.anomalies == new.anomalies
    result = [dict(asdict(item), kept=item.kept.to_dict("records")) for item in after]
    artifact = synth._write_json(tmp_path / "parsed.json", result, version=version)
    with path.open("a") as stream:
        stream.write(",".join(markers) + "\n")
    with pytest.raises(cmap.CmapFormatError) as error:
        cmap.read_coordinates(embryo, root=tmp_path, version=version)
    capture = capsys.readouterr()
    no_leak = artifact.read_text() + repr(result) + capture.out + capture.err + caplog.text + str(error.value)
    assert all(marker not in no_leak for marker in markers)


def test_v2_seed_delivery(tmp_path, monkeypatch):
    from embryo4d.eval.constants import make_sample_seeds

    _, v2 = versions()
    cli = _cli()
    dataset = fixture()
    version, root, du_root = _registration_fixture(tmp_path, monkeypatch)
    job = cli.Registration(root=root, du_root=du_root, version=version)
    calls = []
    make_null, make_b, make_a = synth.make_null, synth.make_b, synth.make_a

    def record(name, build):
        def wrapped(seed, *args, **kwargs):
            calls.append((name, seed))
            return build(seed, *args, **kwargs)
        return wrapped

    for name, build in (("make_null", make_null), ("make_b", make_b), ("make_a", make_a)):
        monkeypatch.setattr(synth, name, record(name, build))
    for command in ("tests", "seed-check", "open", "names", "source", "recovery"):
        assert _registration_result(job, command)["passed"]
    for command, series in (("null", (11, 12)), ("b", (21, 22)), ("a", (31, 32))):
        for seed in series:
            assert _registration_result(job, command, seed)["passed"]
        assert _registration_result(job, f"{command}-summary")["passed"]
    assert calls == [("make_null", 11), ("make_null", 12), ("make_b", 21), ("make_b", 22),
                     ("make_a", 31), ("make_a", 32)]
    original = cmap_run.sample_arms
    real_score = _REAL_RUN_DATASET
    sampled = []

    def capture(arms, inputs, seeds, times):
        sampled.append((inputs.embryo, seeds))
        return original(arms, inputs, seeds, times)

    monkeypatch.setattr(cmap_run, "sample_arms", capture)
    result = real_score(dataset, dt=dict.fromkeys(cmap.EVAL, 1.), version=v2)
    assert result["status"] in synth.TERMINAL
    for embryo in cmap.EVAL:
        expected = [make_sample_seeds(20261701, int(embryo.removeprefix("WT_Sample")), block, 16)
                    for block in (10, 11, 12, 13)]
        seen = [seeds for name, seeds in sampled if name == embryo]
        assert seen == [dict.fromkeys(("L0_causal", "L0_corr"), seeds) for seeds in expected]
    from types import SimpleNamespace
    original_items = {e: synth.Skeleton(e, i, v2.group_of[e], 1., 1, {})
                      for i, e in enumerate(cmap.EVAL, 1)}

    def see_recovery(seed, *args, **kwargs):
        calls.append(("recovery", seed))
        return SimpleNamespace(axes={}, theta={}, notes={})

    monkeypatch.setattr(synth, "make_null", see_recovery)
    _REAL_RECOVERY(None, original_items, version=v2)
    assert calls[-1] == ("recovery", 20261710)
