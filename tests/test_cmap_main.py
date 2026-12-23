"""First-phase tests. Every CMap input created here is synthetic."""

import csv
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from embryo4d.external import cmap, cmap_fake_root, cmap_final as final, cmap_main as main, cmap_run
from embryo4d.external.cmap_version import V1, V2
from embryo4d.external.du_confirm import _canonical_json
from test_cmap_final import digest, real_mapping, registered, write


UTC = "20261219T120000Z"
SENTINEL = "COORD-DO-NOT-PRINT"


def forbid(*args, **kwargs):
    pytest.fail("unexpected access")


def attempt(root, cfg, sha, approval, *, config=None, run_dir=None, lock=None):
    return main.execute(lock_path=lock or cfg.base_dir / "lock.json", lock_sha256=sha,
                        approval_path=approval, run_dir=run_dir or cfg.base_dir / "run" / UTC,
                        root=root, config=config)


@pytest.fixture
def invocation(registered, monkeypatch):
    r = registered
    real_mapping(monkeypatch, r)
    monkeypatch.setattr(main, "V2", r.cfg)
    monkeypatch.setattr(cmap, "MARKER_PATH", r.cfg.extra_protected[0] / "UNSEALED.json")
    r.lock = r.cfg.base_dir / "lock.json"
    r.sha = final.write_lock(final.build_lock())
    r.approval = r.repo / "docs/plans/2026-12-19-cmap-v2-unsealing-approval-claude.md"
    r.approval.parent.mkdir(parents=True, exist_ok=True)
    r.approval.write_text(f"lock_sha256: {r.sha}\n")
    # The approval is a docs/ artifact in the real repository.
    gitignore = r.repo / ".git/info/exclude"
    with gitignore.open("a") as stream:
        stream.write("/docs/plans/*-cmap-v2-unsealing-approval-claude.md\n")
    r.run = r.cfg.base_dir / "run" / UTC
    monkeypatch.setattr(main, "name_frame_tables", lambda *a, **kw: r.name_frames)
    monkeypatch.setattr(cmap, "read_coordinates", forbid)
    return r


@pytest.mark.parametrize("defect", ["version", "names", "dependency", "sha", "other_path",
                                  "existing_run", "different_run", "symlink"])
def test_no_access_on_invalid_lock(invocation, monkeypatch, defect):
    r = invocation
    lock, sha, version = r.lock, r.sha, r.cfg
    if defect == "version":
        value = json.loads(lock.read_bytes())
        value["version"] = "v1"
        write(lock, value)
        sha = digest(lock)
        version = V1
    elif defect == "names":
        path = r.checks / "names.json"
        path.write_bytes(path.read_bytes() + b" ")
    elif defect == "dependency":
        p = r.repo / final.B2_DEPENDENCIES[0]
        p.write_bytes(p.read_bytes() + b" ")
    elif defect == "sha":
        sha = "0" * 64
    elif defect == "other_path":
        alternate = lock.with_name("other.json")
        alternate.write_bytes(lock.read_bytes())
        lock = alternate
    elif defect in {"existing_run", "different_run"}:
        path = r.run if defect == "existing_run" else r.run.with_name("20261219T120001Z")
        path.mkdir(parents=True)
    else:
        alias = lock.parent / "alias"
        alias.symlink_to(lock.parent, target_is_directory=True)
        lock = alias / lock.name
    issued = len(cmap._ISSUED)
    with pytest.raises(final.LockError):
        final.verify_lock(lock, sha, version=version)
    with pytest.raises(cmap.StartupFailure):
        cmap.open_once(lock, sha, version=r.cfg)
    assert len(cmap._ISSUED) == issued
    assert not r.cfg.marker_path.exists()


@pytest.mark.parametrize("fake", [True, False])
def test_marker_version_boundaries(invocation, fake):
    r = invocation
    issued = len(cmap._ISSUED)
    root = r.repo / "data/other" if fake else r.root
    marker = r.cfg.marker_path if fake else cmap.MARKER_PATH
    with pytest.raises((cmap.StartupFailure, cmap.CmapFormatError)):
        cmap.open_once(r.lock, r.sha, root=root, version=r.cfg, marker_path=marker)
    assert len(cmap._ISSUED) == issued
    assert not marker.exists()
    assert not r.cfg.marker_path.exists()


def test_run_directory_appears_after_validation(invocation, monkeypatch):
    r = invocation
    seen = []
    lock = json.loads(r.lock.read_bytes())

    def verify(*a, **kw):
        seen.append("lock")
        return lock

    def name_tables(*a, **kw):
        assert seen == ["lock"]
        r.run.mkdir(parents=True)
        return r.name_frames

    monkeypatch.setattr(final, "verify_lock", verify)
    monkeypatch.setattr(main, "name_frame_tables", name_tables)
    monkeypatch.setattr(cmap, "open_once", forbid)
    with pytest.raises((FileExistsError, ValueError), match="run"):
        attempt(r.root, r.cfg, r.sha, r.approval)
    assert not r.cfg.marker_path.exists()


@pytest.mark.parametrize("defect", ["missing", "location", "link", "substring", "wrong", "duplicate"])
def test_invalid_approval(invocation, monkeypatch, defect):
    r = invocation
    path = r.approval
    if defect == "missing":
        path.unlink()
    elif defect in {"location", "link"}:
        other = r.cfg.base_dir / path.name
        path.rename(other)
        if defect == "link":
            path.symlink_to(other)
        else:
            path = other
    else:
        lines = {"substring": f"prefix lock_sha256: {r.sha}\n",
                 "wrong": f"lock_sha256: {'0' * 64}\n",
                 "duplicate": f"lock_sha256: {r.sha}\nlock_sha256: {r.sha}\n"}
        path.write_text(lines[defect])
    monkeypatch.setattr(cmap, "open_once", forbid)
    with pytest.raises((ValueError, OSError), match="approval"):
        attempt(r.root, r.cfg, r.sha, path)
    assert not r.cfg.marker_path.exists()


def test_name_frames_change(invocation, monkeypatch):
    r = invocation
    monkeypatch.setattr(main, "name_frame_tables", lambda *a, **kw: {})
    monkeypatch.setattr(cmap, "open_once", forbid)
    with pytest.raises(ValueError, match="name"):
        attempt(r.root, r.cfg, r.sha, r.approval)
    assert not r.cfg.marker_path.exists()


XYZ = {
    "ABa": (-4, 0, -1), "ABp": (0, 0, 2), "EMS": (0, 0, -2), "P2": (4, 0, -1),
    "ABal": (-3, -2, 0), "ABar": (-3, 2, 0), "ABpl": (-1, -2, 1), "ABpr": (-1, 2, 1),
}
EARLY = ("ABa", "ABp", "EMS", "P2")
LATER = ("ABal", "ABar", "ABpl", "ABpr", "EMS", "P2")


def frame_csv(root, e, frame, rows):
    directory = root / e
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / cmap._filename(e, frame)).open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(cmap.HEADER)
        writer.writerows((i, name, *xyz, "vol", "surface", note)
                         for i, (name, xyz, note) in enumerate(rows))


def small_root(root, embryo, defect=None):
    early = [(name, XYZ[name], "") for name in EARLY if not (defect == "axis" and name == "P2")]
    frame_csv(root, embryo, 1, early)
    for stage in cmap_run.STAGES_MIN:
        if stage == 10 and defect == "stage":
            continue
        rows = [(name, (x, -y if defect == "chirality" else y, z), "")
                for name in LATER for x, y, z in [XYZ[name]]]
        if stage == 10:
            changes = {
                "partial_blank": ("ABal", (1, "", 1), ""),
                "mother_with_coords": ("ABal", (1, 1, 1), "mother"),
                "duplicate_name": rows[0], "mother_child_overlap": ("ABa", XYZ["ABa"], ""),
            }
            if defect in changes:
                rows.append(changes[defect])
            if defect == "nonfinite":
                rows[0] = ("ABal", (SENTINEL, 1, 1), "")
        frame_csv(root, embryo, 1 + round(stage / cmap.DT[embryo]), rows)


@pytest.mark.parametrize("defect,result,reason", [
    ("axis", "无法定轴", None), ("chirality", "手性不合格", None),
    ("stage", "阶段覆盖不合格", None), ("partial_blank", "技术异常", "partial_blank"),
    ("mother_with_coords", "技术异常", "mother_with_coords"),
    ("duplicate_name", "技术异常", "duplicate_name"), ("nonfinite", "技术异常", "nonfinite"),
    ("mother_child_overlap", "技术异常", "mother_child_overlap"), ("names", "技术异常", "name_mismatch"),
    ("frames", "技术异常", "frame_mismatch"),
])
def test_eligibility(tmp_path, monkeypatch, capsys, defect, result, reason):
    e = cmap.EVAL[0]
    root = tmp_path / "root"
    small_root(root, e, defect)
    access = cmap.open_once(None, "a" * 64, root=root, marker_path=tmp_path / "marker", version=V2)
    names = cmap.read_names(e, root=root, version=V2)
    table = {} if defect == "axis" else main._stages(e, cmap.name_frames(e, names)[1])
    if defect == "frames":
        table["10"]["t_min"] += .001
    elif defect == "names":
        adjusted = replace(names, kept=names.kept.iloc[1:].copy())
        monkeypatch.setattr(cmap, "read_names", lambda *a, **kw: adjusted)
    elif defect == "nonfinite":
        got = cmap.read_coordinates(e, root=root, access=access, version=V2)
        assert not names.anomalies
        assert got.kept[["frame", "cell"]].equals(names.kept[["frame", "cell"]])
        monkeypatch.setattr(cmap, "axes", forbid)
    row, _, _ = main.check_eligibility(e, root=root, access=access, name_table={e: table}, config=V2)
    assert row["result"] == result
    if reason is not None:
        assert row["reason"] == reason
    captured = capsys.readouterr()
    assert SENTINEL not in repr(row) + captured.out + captured.err


def test_eligibility_interrupt(tmp_path, monkeypatch):
    def interrupt(*a, **kw):
        raise KeyboardInterrupt

    monkeypatch.setattr(cmap, "read_coordinates", interrupt)
    with pytest.raises(KeyboardInterrupt):
        main.check_eligibility(cmap.EVAL[0], root=tmp_path, access=None, name_table={}, config=V2)


def scored_fold(fold, *, positive=()):
    axes = cmap_run.GroupAngles({e: dict.fromkeys(cmap_run.STAGES_MIN, 0.) for e in fold.donors},
                                {e: dict.fromkeys(cmap_run.STAGES_MIN, 0.) for e in fold.scored}, None, None, None)
    rows = [
        dict(embryo=e, block=b, generator=arm, p3_local_by_stage=dict.fromkeys(cmap_run.STAGES_MIN, score),
             p3_full_by_stage=dict.fromkeys(cmap_run.STAGES_MIN, score * 2), M=cmap_run.M, edges_sha256="a" * 64,
             n_edges_by_stage=dict.fromkeys(cmap_run.STAGES_MIN, 6))
        for e in fold.scored for b in cmap_run.BLOCKS
        for arm, score in zip(cmap_run.ARMS, (.004, .005 if e in positive else .001), strict=True)
    ]
    record = cmap_run.fold_record(fold, rows, dict.fromkeys(cmap_run.STAGES_MIN, 30.),
                                  dict(ell=16., share=dict.fromkeys(cmap_run.STAGES_MIN, .5)), None, axes)
    record["templates"] = {s: {"ABa": [0., 0., 0.]} for s in cmap_run.STAGES_MIN}
    return cmap_run.FoldResult(record, {})


@pytest.fixture
def staged(tmp_path, monkeypatch):
    dev_dir = tmp_path.resolve() / "dev"
    monkeypatch.setattr(final, "V2", replace(V2, dev_dir=dev_dir))
    cfg = replace(V2, dev_dir=dev_dir, base_dir=dev_dir / "b2_commits", seed_base=20269991)
    cfg.base_dir.mkdir(parents=True)
    root = cfg.base_dir / "root"
    root.mkdir()
    stages = {e: {str(s): dict(frame=s, t_min=float(s), n_cells=6) for s in cmap_run.STAGES_MIN} for e in cmap.EVAL}
    write(cfg.base_dir / "lock.json", {"name_frames": stages, "commit_b2": None})
    sha = digest(cfg.base_dir / "lock.json")
    approval = cfg.base_dir / "approval.md"
    approval.write_text(f"lock_sha256: {sha}\n")
    monkeypatch.setattr(final, "verify_lock", lambda *a, **kw: {"name_frames": stages, "commit_b2": None})
    monkeypatch.setattr(main, "name_frame_tables", lambda *a, **kw: stages)
    states = dict.fromkeys(cmap.EVAL, "合格")
    positive = set()
    calls = []

    def eligible(e, **kw):
        return dict(embryo=e, serial=cmap_run.SERIAL[e], group=V2.group_of[e], result=states[e], reason=""), e, None

    def run_fold(fold, axes, **kw):
        calls.append(fold.group)
        return scored_fold(fold, positive=positive)

    monkeypatch.setattr(main, "check_eligibility", eligible)
    monkeypatch.setattr(cmap_run, "run_fold", run_fold)
    monkeypatch.setattr(main, "report_only", lambda *a, **kw: {})
    return SimpleNamespace(cfg=cfg, root=root, run=cfg.base_dir / "run" / UTC, sha=sha, approval=approval,
                           states=states, positive=positive, calls=calls, stages=stages)


@pytest.mark.parametrize("case,state,n,k", [("technical", "不可计算", 7, 5), ("six", "不完整", 6, 4),
                                           ("all_lower", "过关", 7, 5), ("one_higher", "中间", 7, 5)])
def test_commit_status(staged, case, state, n, k):
    r = staged
    e = "WT_Sample2"
    r.states[e] = "技术异常" if case == "technical" else "无法定轴"
    if case == "six":
        r.states["WT_Sample3"] = "手性不合格"
    if case == "one_higher":
        r.positive.add(cmap.EVAL[0])
    end = attempt(r.root, r.cfg, r.sha, r.approval, config=r.cfg)
    assert end["status"] == state
    assert end["commit_check"]["eligibility_valid"]
    assert (r.run / "report.md").is_file()
    first = json.loads((r.run / "eligibility.json").read_bytes())
    assert (first["n"], first["k"]) == (n, k)
    if case in {"technical", "six"}:
        assert first["status"] == state
        assert not (r.run / "summary.json").exists()
        assert not r.calls and not list(r.run.glob("fold_*.json"))
        assert not end["commit_check"]["summary_valid"]
    else:
        second = json.loads((r.run / "summary.json").read_bytes())
        assert end["commit_check"]["summary_valid"]
        assert second["local_um"]["n_lower"] == (7 if case == "all_lower" else 6)


def test_fold_failure_summary(staged, monkeypatch):
    r = staged

    def fail(*a, **kw):
        raise cmap_run.FoldFailure("fit", reason=SENTINEL)

    monkeypatch.setattr(cmap_run, "run_fold", fail)
    monkeypatch.setattr(main, "report_only", forbid)
    end = attempt(r.root, r.cfg, r.sha, r.approval, config=r.cfg)
    second = json.loads((r.run / "summary.json").read_bytes())
    assert second.keys() == {"status", "n", "k", "eligibility_sha256", "folds_sha256", "error"}
    assert second["error"] and SENTINEL not in repr(second)
    assert end["status"] == "不可计算" and end["commit_check"]["summary_valid"]


@pytest.mark.parametrize("point", ["before_summary", "after_summary"])
def test_interrupt_preserves_commits(staged, monkeypatch, point):
    r = staged
    original = cmap_run.run_fold

    def interrupt(*a, **kw):
        raise KeyboardInterrupt

    def after_two(*a, **kw):
        return interrupt() if len(r.calls) == 2 else original(*a, **kw)

    if point == "before_summary":
        monkeypatch.setattr(cmap_run, "run_fold", after_two)
    else:
        monkeypatch.setattr(main, "report_only", interrupt)
    with pytest.raises(KeyboardInterrupt):
        attempt(r.root, r.cfg, r.sha, r.approval, config=r.cfg)
    assert (r.cfg.base_dir / "dev-marker.json").is_file() and r.run.is_dir()
    if point == "before_summary":
        assert len(list(r.run.glob("fold_*.json"))) == 2
        assert not (r.run / "summary.json").exists()
    else:
        decision = main.read_commits(r.run, r.stages)
        assert decision["summary_valid"] and decision["status"] == "过关"
    with pytest.raises((ValueError, FileExistsError)):
        attempt(r.root, r.cfg, r.sha, r.approval, config=r.cfg)


@pytest.mark.parametrize("defect", ["score", "reason"])
def test_commit_readback_invalid(staged, monkeypatch, defect):
    r = staged
    if defect == "reason":
        def fail(*a, **kw):
            raise cmap_run.FoldFailure("fit")
        monkeypatch.setattr(cmap_run, "run_fold", fail)
    attempt(r.root, r.cfg, r.sha, r.approval, config=r.cfg)
    path = r.run / "summary.json"
    value = json.loads(path.read_bytes())
    if defect == "score":
        value["local_um"]["mean_diff"] += 1e-9
    else:
        del value["error"]
    write(path, value)
    assert not main.read_commits(r.run, r.stages)["summary_valid"]


def test_atomic_commit(tmp_path, monkeypatch):
    events = []
    replace_file, sync = main.os.replace, main.os.fsync

    def rename(source, target):
        assert Path(source).parent == Path(target).parent
        events.append("rename")
        replace_file(source, target)

    def fsync(fd):
        events.append("fsync")
        sync(fd)

    monkeypatch.setattr(main.os, "replace", rename)
    monkeypatch.setattr(main.os, "fsync", fsync)
    destination = tmp_path / "atomic"
    main.atomic_write(destination, b"abc")
    assert destination.read_bytes() == b"abc"
    assert events == ["fsync", "rename", "fsync"]


@pytest.mark.parametrize("item", ["1", "2", "3", "4", "5", "6a", "6b", "7", "8"])
def test_report_items_isolated(tmp_path, monkeypatch, item):
    def fail(data):
        raise ValueError(SENTINEL)

    monkeypatch.setattr(main, "_p0", lambda data: None)
    for key, name, _ in main.REPORT_ITEMS:
        monkeypatch.setattr(main, name, fail if key == item else lambda data: {"synthetic": True})
    data = SimpleNamespace(run_dir=tmp_path)
    outcomes = main.report_only(data)
    assert outcomes == {key: key != item for key, _, _ in main.REPORT_ITEMS}
    assert SENTINEL not in (tmp_path / "report_only" / f"{item}.json").read_text()


@pytest.mark.parametrize("defect", ["none", "score", "exception"])
def test_report_replay(tmp_path, monkeypatch, defect):
    e = cmap.EVAL[0]
    fold = cmap_run.folds(cmap.EVAL, version=V2)[0]
    record = scored_fold(fold).record
    record_file = json.loads(_canonical_json(record))

    def replay(*a, **kw):
        if defect == "exception":
            raise ValueError("fixture")
        if defect == "score":
            record["rows"][0]["p3_local_by_stage"][10] += 1e-8
        return cmap_run.FoldResult(record, {})

    monkeypatch.setattr(cmap_run, "run_fold", replay)
    for _, name, _ in main.REPORT_ITEMS:
        monkeypatch.setattr(main, name, lambda data: {"synthetic": True})
    data = SimpleNamespace(run_dir=tmp_path, folds=[fold], records={fold.group: record_file}, axes={e: None},
                           seeds=None, config=V2, replay={})
    outcomes = main.report_only(data)
    assert outcomes == {key: defect == "none" or key not in {"3", "4", "6b", "7"}
                        for key, _, _ in main.REPORT_ITEMS}


@pytest.mark.parametrize("names,expected", [
    ((("XX", "XX"), ("YY", "YY")), 1),
    ((("XX", "XY"), ("YY", "XY")), 2),
])
def test_per_frame_rejected_names(tmp_path, names, expected):
    e = cmap.EVAL[0]
    for frame, rejected in zip((10, 20), names, strict=True):
        frame_csv(tmp_path, e, frame, [(name, (1, 2, 3), "") for name in rejected])
    filtered = cmap.read_names(e, root=tmp_path, version=V2)
    data = SimpleNamespace(root=tmp_path, config=V2, filtered={e: filtered},
                           stages={e: {"10": {"frame": 10}, "20": {"frame": 20}}})
    assert [main._row_counts(data, e, s)["rejected_names"] for s in (10, 20)] == [expected, expected]
    assert [main._row_counts(data, e, s)["rejected_rows"] for s in (10, 20)] == [2, 2]


def test_leave_one_description():
    eligible = set(cmap.EVAL) - {"WT_Sample2"}
    records = {fold.group: scored_fold(fold).record for fold in cmap_run.folds(eligible, version=V2)}
    observed = main._describe_1(SimpleNamespace(records=records, config=V2))
    assert observed["WT_Sample3"]["k"] == 4
    assert observed["WT_Sample1"]["k"] == 5
    assert all(row["status"] == "不完整" for row in observed.values())


def test_energy_identity():
    truth = {"a": np.array([1., 0., 0.]), "b": np.zeros(3)}
    samples = np.array([[[1., 0., 0.], [0., 0., 0.]],
                        [[4., 0., 0.], [0., 0., 0.]],
                        [[5., 1., 0.], [0., 0., 0.]]])
    e, a = main._energy_components(samples, truth, [("a", "b")])
    from embryo4d.eval.metrics import compute_local_knn_p3_stage
    p3 = compute_local_knn_p3_stage([dict(zip(truth, draw)) for draw in samples], truth, [("a", "b")], 3.)
    assert e - a / 2 == pytest.approx(3 * p3, abs=1e-9)


def test_filtered_description_keeps_denominator(tmp_path, monkeypatch):
    e = cmap.EVAL[0]
    small_root(tmp_path, e)
    access = cmap.open_once(None, "f" * 64, root=tmp_path, marker_path=tmp_path.parent / f"{tmp_path.name}.marker",
                            version=V2)
    material = cmap.read_coordinates(e, root=tmp_path, access=access, version=V2)
    removed_all = replace(material, kept=material.kept.assign(note_kind="Filtered"))
    monkeypatch.setattr(cmap_run, "run_fold", forbid)
    data = SimpleNamespace(axes={e: None}, filtered={e: removed_all}, config=V2, stages={},
                           records={}, folds=[], seeds=None)
    with pytest.raises(main.DescriptionUnavailable, match=e):
        main._describe_8(data)
    assert len(removed_all.kept) == len(material.kept) > 0
    tables = cmap.tables(cmap.axes(e, material))
    tables.cells_df.loc[tables.cells_df.cell.eq("ABar"), "birth_t_min"] = np.nan
    monkeypatch.setattr(cmap, "tables", lambda axis: tables)
    data.filtered[e] = material
    with pytest.raises(main.DescriptionUnavailable, match="nonfinite_birth"):
        main._describe_8(data)


def test_reports_preserve_main_files(tmp_path, monkeypatch):
    files = {}

    def snapshot(data):
        files.update({p: p.read_bytes() for p in [*tmp_path.glob("eligibility.*"),
                                                  *tmp_path.glob("fold_*.json"), tmp_path / "summary.json"]})
        return {"fixture": True}

    for name in ("eligibility.csv", "eligibility.json", "fold_H1.json", "summary.json"):
        (tmp_path / name).write_bytes(name.encode())
    monkeypatch.setattr(main, "_p0", lambda data: None)
    for _, name, _ in main.REPORT_ITEMS:
        monkeypatch.setattr(main, name, snapshot)
    assert all(main.report_only(SimpleNamespace(run_dir=tmp_path)).values())
    assert len(files) == 4 and all(p.read_bytes() == raw for p, raw in files.items())


def test_report_protocol_text(staged):
    r = staged
    attempt(r.root, r.cfg, r.sha, r.approval, config=r.cfg)
    report = (r.run / "report.md").read_text()
    protocol = next(Path(p) for p in V2.protocols if p.endswith("protocol-v2-final-claude.md"))
    disclosures = protocol.read_text().split("## 4. 披露", 1)[1].split("## 5.", 1)[0]
    bullets = [line for line in disclosures.splitlines() if line.startswith("- ")]
    assert len(bullets) == 7 and all(line in report for line in bullets[:6])
    for text in ("Du 压片外部确认", "不过", "Du 未压片组内", "过关", "Zenodo 50 未检验",
                 "冻结前未读这 8 个 CMap 评测胚的坐标数值。"):
        assert text in report
    assert "从未读过" not in report
    assert "成像组按帧间隔推断；同间隔可能跨场" not in report
    assert "留出 G1 的折只有 5 个供体，最容易" not in report


def test_full_dev_chain(tmp_path, monkeypatch):
    dev_dir = tmp_path.resolve()
    local = replace(V2, dev_dir=dev_dir)
    monkeypatch.setattr(final, "V2", local)
    monkeypatch.setattr(main, "V2", local)
    original = main.report_only

    def check_report_bytes(data):
        paths = [*data.run_dir.glob("eligibility.*"), *data.run_dir.glob("fold_*.json"),
                 data.run_dir / "summary.json"]
        before = {p: p.read_bytes() for p in paths}
        outcome = original(data)
        assert len(before) == 9
        assert all(p.read_bytes() == raw for p, raw in before.items())
        return outcome

    monkeypatch.setattr(main, "report_only", check_report_bytes)
    result = cmap_fake_root.dev_run("pytest", dev_dir=dev_dir)
    assert result["ok"] and result["eligible"] == 8
    assert result["coordinate_max_um"] < 1e-9
    assert result["main_max_difference"] <= 1e-12
    assert all(result["report_only"].values()), result["report_only"]
