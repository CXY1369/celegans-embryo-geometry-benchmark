"""Du confirmation tests. All simulated unseals use temporary synthetic files."""
from dataclasses import replace
import hashlib
from hashlib import sha256
import importlib
import json
from pathlib import Path
import pickle
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy.stats import t as student_t

from embryo4d.baselines.l0_causal import L0CausalGenerator
from embryo4d.baselines.l0_corr import L0CorrGenerator
from embryo4d.baselines.reference_r import ReferenceRGenerator
from embryo4d.eval.constants import STAGES_MIN, make_sample_seeds, select_eval_frames
from embryo4d.eval.membrane_free import Arm, SourceTables, score_samples
from embryo4d.events.lineage import build_embryo_cells_and_events
from embryo4d.external import du2019 as du
from embryo4d.external import du_confirm as confirm

ACTIVE = ("ABal", "ABar", "ABpl", "ABpr", "MS", "E", "C", "P3")


def synthetic_du_file(root, embryo, *, flipped=False, collinear=False, last=162):
    """Write stable eight-cell tracks with between-embryo shape variation."""
    n = int(embryo[3:])
    founders = {"ABa": (-20, 0, 0), "ABp": (0, 0, 8), "EMS": (0, 0, -8), "P2": (20, 0, 0)}
    if collinear:
        founders.update(ABp=(-5, 0, 0), EMS=(5, 0, 0))
    daughters = {
        "ABal": (-20, -10 - n, 4), "ABar": (-20, 10 + n, 4),
        "ABpl": (-5, -12, 8), "ABpr": (-5, 12, 8),
        "MS": (5, -5, -8), "E": (5, 5, -8), "C": (20, -10, 0), "P3": (20, 10, 1),
    }
    if flipped:
        daughters["ABal"], daughters["ABar"] = daughters["ABar"], daughters["ABal"]
    path = root / "extracted" / f"WT-{embryo}.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        stream.write("\t".join(du.HEADER) + "\n")
        for frame in range(1, last + 1):
            for cell, (x, y, z) in (founders if frame == 1 else daughters).items():
                stream.write(f"{frame}\t{cell}\t{x}\t{y}\t{z}\n")


class TrackedDummy:
    def __init__(self, scale, sink, label, sample=None, fit=None):
        self.dummy = confirm.DummyGenerator(scale)
        self.sink, self.label = sink, label
        self.on_sample, self.on_fit = sample, fit

    def fit(self, train, registration, mode, frame):
        self.sink.append(("fit", self.label, train))
        if self.on_fit:
            self.on_fit()

    def sample(self, inputs, M, seeds):
        self.sink.append(("sample", self.label, inputs.embryo, M, tuple(seeds)))
        result = self.dummy.sample(inputs, M, seeds)
        return self.on_sample(result) if self.on_sample else result


@pytest.fixture
def experiment(tmp_path, monkeypatch):
    root = tmp_path / "synthetic"
    monkeypatch.setattr(du, "RAW_DIR", root)
    embryos = du.DU_EVAL
    open_embryos = ("EMB01", "EMB02")
    for embryo in (*embryos, *open_embryos):
        synthetic_du_file(root, embryo)
    synthetic_du_file(root, "EMB25", last=154)
    open_tables = du.build_du_tables(open_embryos)
    marker = tmp_path / "synthetic-permit.json"
    permission = du.issue_unsealed("test", marker)
    calls = []
    points = {cell: np.array([i, i ** 2, 0.0]) for i, cell in enumerate(ACTIVE)}
    plan = confirm.Plan("synthetic", embryos, ("EMB25",), open_embryos, du.DU_FOLDS, confirm.BLOCKS, 0.8)
    context = confirm.Context(
        control=Arm(confirm.ARMS[0], TrackedDummy(5, calls, "control"), confirm.M),
        test=Arm(confirm.ARMS[1], TrackedDummy(4, calls, "test"), confirm.M),
        r_src=Arm("R_src", TrackedDummy(2, calls, "r_src"), 3),
        graph_means=dict.fromkeys(STAGES_MIN, points),
        real_nn_p01=dict.fromkeys(STAGES_MIN, 1.0),
        rs_map=dict.fromkeys(STAGES_MIN, 3.0),
        known_cells=set(ACTIVE),
        fold_arm_factory=lambda: (TrackedDummy(5, calls, "fold-control"), TrackedDummy(4, calls, "fold-test")),
        open_tables=open_tables,
        unsealed=permission,
    )
    return SimpleNamespace(root=root, plan=plan, context=context, out=tmp_path / "run", calls=calls)


def read_record(directory, name):
    return json.loads((directory / name).read_text())


def narrow_experiment(experiment, n=3):
    embryos = experiment.plan.eval_embryos[:n]
    folds = {key: tuple(e for e in values if e in embryos) for key, values in experiment.plan.folds.items()}
    experiment.plan = replace(experiment.plan, eval_embryos=embryos, folds=folds)


def score_row(embryo, block, arm, local, full=0.0):
    return {"embryo": embryo, "block": block, "generator": arm,
            "p3_local_by_stage": {s: local(s) for s in STAGES_MIN},
            "p3_full_by_stage": dict.fromkeys(STAGES_MIN, full)}


@pytest.mark.parametrize("mean,full,neg,expected", [
    (-0.005, 0.005, 3, "过关"), (0.0, 0.0, 4, "不过"), (-1e-12, 0.0, 4, "中间"),
    (-0.006, 0.0050001, 4, "中间"), (-0.006, 0.0, 2, "中间"), (0.01, 0.0, 3, "不过"),
])
def test_verdict_conditions(mean, full, neg, expected):
    summary = dict(mean=mean, full_mean=full, threshold=15, by_block=dict.fromkeys(confirm.BLOCKS, 0),
                   n_blocks_negative=neg, n_lower=15)
    assert confirm.verdict(summary) == expected


@pytest.mark.parametrize("n,threshold", [(21, 15), (20, 15), (19, 14), (18, 13)])
def test_verdict_threshold_edges(n, threshold):
    rows = [score_row(embryo, block, arm,
                      lambda _: -0.01 if embryo < threshold and arm == confirm.ARMS[1] else 0.0)
            for embryo in range(n) for block in confirm.BLOCKS for arm in confirm.ARMS]
    summary = confirm.summarize_main(rows)
    assert summary["threshold"] == summary["n_lower"] == threshold
    assert confirm.verdict(summary) == "过关"
    assert confirm.verdict(dict(summary, n_lower=threshold - 1)) == "中间"


@pytest.mark.parametrize("field,value", [("mean", np.nan), ("full_mean", np.inf),
                                         ("threshold", None), ("by_block", {10: 0})])
def test_verdict_rejects_invalid_summary(field, value):
    summary = dict(mean=-0.01, full_mean=0.0, threshold=15, by_block=dict.fromkeys(confirm.BLOCKS, -1),
                   n_blocks_negative=4, n_lower=15)
    with pytest.raises(ValueError, match=field):
        confirm.verdict(dict(summary, **{field: value}))


def test_asymmetric_summary_and_window_arithmetic():
    offsets = [[-3, 4, -9, 8], [0, 0, 0, 0], [7, 2, 3, 0]]
    rows = [
        score_row(e, b, name, lambda s: 100 + (offsets[e][i] * s / 10 if name == confirm.ARMS[1] else 0))
        for e in range(3) for i, b in enumerate(confirm.BLOCKS) for name in confirm.ARMS
    ]
    summary = confirm.summarize_main(rows)
    assert summary["by_embryo"] == {0: 0.0, 1: 0.0, 2: 31.5}
    assert summary["by_block"] == {10: 14.0, 11: 21.0, 12: -21.0, 13: 28.0}
    assert summary["mean"] == 10.5
    assert summary["n_lower"] == 0
    assert summary["n_blocks_negative"] == 1
    assert list(summary["windows"].values()) == [2.5, 7.0, 15.0]
    assert summary["t_upper_95"] == pytest.approx(10.5 + student_t.ppf(0.95, 2) * 10.5)
    assert confirm.embryo_block_delta(rows, "p3_local_by_stage", confirm.STAGES_19)[(2, 10)] == 70.0
    single = confirm.summarize_main([r for r in rows if r["embryo"] == 2])
    assert single["sd"] is single["t_upper_95"] is None


def test_execute_order_artifacts_and_paired_seeds(experiment, monkeypatch):
    exp = experiment
    narrow_experiment(exp)
    orig_read, orig_build = du.read_du_coordinates, du.tables_from_axes

    def read(*args, **kwargs):
        assert (exp.out / "start.json").is_file()
        assert not (exp.out / "eligibility.json").exists()
        return orig_read(*args, **kwargs)

    def build(*args, **kwargs):
        assert (exp.out / "eligibility.csv").is_file()
        assert (exp.out / "eligibility.json").is_file()
        return orig_build(*args, **kwargs)

    def assert_eligible(df=None):
        assert (exp.out / "eligibility.csv").is_file()
        assert (exp.out / "eligibility.json").is_file()
        return df

    monkeypatch.setattr(du, "read_du_coordinates", read)
    monkeypatch.setattr(du, "tables_from_axes", build)
    exp.context.test.generator.on_sample = assert_eligible
    original_fit = confirm.ReferenceRGenerator.fit

    def fit(*args, **kwargs):
        assert_eligible()
        return original_fit(*args, **kwargs)

    monkeypatch.setattr(confirm.ReferenceRGenerator, "fit", fit)
    result = confirm.execute(exp.plan, exp.context, exp.out)
    assert result["status"] == "不完整（n < 18）"
    assert "verdict" not in read_record(exp.out, "summary.json")
    ctrl = [c[2:] for c in exp.calls if c[0:2] == ("sample", "control")]
    test = [c[2:] for c in exp.calls if c[0:2] == ("sample", "test")]
    assert ctrl == test
    r = [c[2:] for c in exp.calls if c[0:2] == ("sample", "r_src")]
    assert len(r) == 3
    assert {c[0] for c in r} == set(exp.plan.eval_embryos)
    assert {c[1] for c in r} == {3}
    assert all(c[2] == tuple(confirm.block_seeds(c[0], confirm.BLOCKS[0], c[1])) for c in r)
    summary = read_record(exp.out, "summary.json")
    expected = ["eligibility.csv", "eligibility.json", *(f"main_block_{b}.json" for b in confirm.BLOCKS)]
    assert set(summary["input_sha256"]) == set(expected)
    for name, digest in summary["input_sha256"].items():
        assert sha256((exp.out / name).read_bytes()).hexdigest() == digest
    end = read_record(exp.out, "end.json")
    assert "end.json" not in end["outputs"]
    assert (exp.out / "report.md").read_text().splitlines()[0].startswith(result["status"])
    assert len(list((exp.out / "report_only").glob("*.json"))) == 8


@pytest.mark.parametrize("flips,geometry,technical,n_run,status", [
    (3, 0, 0, 4, "无效（手性）"), (3, 1, 0, 4, "无效（手性）"),
    (3, 0, 1, 4, "不可计算"), (0, 2, 0, 2, "不完整（n < 18）"),
    (0, 0, 1, 3, "不可计算"), (0, 0, 3, 21, "不可计算"),
    (2, 1, 0, 4, "不完整（n < 18）"),
])
def test_eligibility_priority(experiment, monkeypatch, flips, geometry, technical, n_run, status):
    exp = experiment
    narrow_experiment(exp, n_run)
    embryos = exp.plan.eval_embryos
    for embryo in embryos[:flips]:
        synthetic_du_file(exp.root, embryo, flipped=True)
    for embryo in embryos[flips:flips + geometry]:
        synthetic_du_file(exp.root, embryo, collinear=True)
    original = du.axes_from_coordinates

    def axes(embryo, data):
        if embryo in embryos[flips + geometry:flips + geometry + technical]:
            raise ValueError("unexpected axis implementation error")
        return original(embryo, data)

    monkeypatch.setattr(du, "axes_from_coordinates", axes)
    result = confirm.execute(exp.plan, exp.context, exp.out)
    assert result["status"] == status
    for name in ("start.json", "eligibility.csv", "eligibility.json", "report.md", "end.json"):
        assert (exp.out / name).is_file()
    records = pd.read_csv(exp.out / "eligibility.csv")
    eval_rows = records.loc[records.group == "eval"]
    counts = eval_rows.result.value_counts()
    assert counts.get("手性不通过", 0) == flips
    assert counts.get("无法定轴", 0) == geometry
    assert counts.get("技术异常", 0) == technical
    if status != "不完整（n < 18）" or n_run == geometry:
        assert not exp.calls
        assert not list(exp.out.glob("main_block_*.json"))
        assert not (exp.out / "summary.json").exists()
        assert not (exp.out / "report_only").exists()
    assert (exp.out / "error.json").exists() == bool(technical)
    for block_path in exp.out.glob("main_block_*.json"):
        keys = {r["embryo"] for r in json.loads(block_path.read_text())["rows"]}
        assert keys == set(eval_rows.loc[eval_rows.result == "通过", "embryo"])


@pytest.mark.parametrize("fault", [OSError("read error"), ValueError("parse error")])
def test_read_failures_are_technical(experiment, monkeypatch, fault):
    exp = experiment
    narrow_experiment(exp, 1)
    orig_read = du.read_du_coordinates

    def broken(embryo, **kw):
        if embryo == exp.plan.eval_embryos[0]:
            raise fault
        return orig_read(embryo, **kw)

    monkeypatch.setattr(du, "read_du_coordinates", broken)
    result = confirm.execute(exp.plan, exp.context, exp.out)
    assert result["status"] == "不可计算"
    assert "技术异常" in (exp.out / "eligibility.csv").read_text()
    assert not exp.calls


@pytest.mark.parametrize("fault", ["nan", "edge_swap", "empty", "row_swap"])
def test_primary_failures_remain_not_computable_on_small_n(experiment, monkeypatch, fault):
    exp = experiment
    narrow_experiment(exp)
    original = confirm.main_rows

    def broken(*args, **kwargs):
        rows, samples = original(*args, **kwargs)
        if fault == "edge_swap":
            rows[1]["edges_sha256"] = "different edge endpoints"
        if fault == "row_swap":
            rows[0]["embryo"] = "EMB99"
        return rows, samples

    def nonfinite(df):
        if sum(c[:2] == ("sample", "test") for c in exp.calls) > len(exp.plan.eval_embryos):
            df.loc[0, "lr"] = np.nan
        return df

    if fault == "nan":
        exp.context.test.generator.on_sample = nonfinite
    elif fault == "empty":
        exp.context.graph_means = {**exp.context.graph_means, 10: {}}
    else:
        monkeypatch.setattr(confirm, "main_rows", broken)
    result = confirm.execute(exp.plan, exp.context, exp.out)
    assert result["status"] == "不可计算"
    assert (exp.out / "error.json").is_file()
    assert not (exp.out / "summary.json").exists()
    if fault == "nan":
        assert (exp.out / "main_block_10.json").exists()
        assert sum(c[:2] == ("sample", "test") for c in exp.calls) == len(exp.plan.eval_embryos) + 1


def test_primary_matches_frozen_scoring_path(experiment):
    exp = experiment
    embryo = exp.plan.eval_embryos[0]
    tables = du.build_du_embryo(embryo, unsealed=exp.context.unsealed)
    query = confirm._prepare_query(tables, exp.context.graph_means)
    main, samples = confirm.main_rows(exp.plan, exp.context, embryo, tables, 10, query=query)
    secondary = score_samples(samples, query.truth, query.edges, exp.context.rs_map,
                              exp.context.real_nn_p01, query.n_cells, embryo=embryo)
    for primary, description in zip(main, secondary, strict=True):
        for name in ("p3_local_by_stage", "p3_full_by_stage"):
            assert primary[name] == description[name]


@pytest.mark.parametrize("status,n", [("过关", 21), ("中间", 21), ("不过", 21),
                                      ("过关", 20), ("过关", 19), ("过关", 18)])
def test_full_decision_path(experiment, monkeypatch, status, n):
    exp = experiment
    exp.plan = replace(exp.plan, extra_embryos=())
    for index, embryo in enumerate(exp.plan.eval_embryos[n:]):
        synthetic_du_file(exp.root, embryo, flipped=index == 0, collinear=index > 0)
    original = confirm.main_rows

    def controlled(*args, **kw):
        rows, samples = original(*args, **kw)
        delta = {"过关": -0.006, "中间": -0.001, "不过": 0.0}[status]
        for row, val in zip(rows, (0.01, 0.01 + delta), strict=True):
            row["p3_local_by_stage"] = dict.fromkeys(STAGES_MIN, val)
            row["p3_full_by_stage"] = dict.fromkeys(STAGES_MIN, 0.01)
        return rows, samples

    monkeypatch.setattr(confirm, "main_rows", controlled)
    result = confirm.execute(exp.plan, exp.context, exp.out)
    assert result["status"] == status
    summary = read_record(exp.out, "summary.json")
    assert summary["n"] == n
    assert summary["threshold"] == confirm.THRESHOLD_BY_N[n]
    assert summary["verdict"] == status
    assert "只报告" in (exp.out / "report.md").read_text()


def test_atomic_json_has_no_partial_on_replace_failure(tmp_path, monkeypatch):
    path = tmp_path / "summary.json"
    seen = []

    def fail(source, destination):
        assert Path(destination) == path
        seen.append(json.loads(Path(source).read_text()))
        raise OSError("injected rename failure")

    monkeypatch.setattr(confirm.os, "replace", fail)
    with pytest.raises(OSError, match="rename failure"):
        confirm._write_json(path, {"complete": True})
    assert seen == [{"complete": True}]
    assert not path.exists()


@pytest.mark.parametrize("fault", ["occupancy", "write", "lock", "bundle", "open_error", "open_last_bit"])
def test_run_preflight_failures_do_not_unseal(experiment, monkeypatch, fault):
    from scripts import run_du_confirmation as cli

    exp = experiment
    # An earlier test-only token cannot be mistaken for the CLI marker.
    marker = exp.out.parent / "UNSEALED.json"
    monkeypatch.setattr(confirm, "MARKER_PATH", marker)
    monkeypatch.setattr(confirm, "get_git_info", lambda _: {"dirty": False, "commit": "synthetic"})
    monkeypatch.setattr(du, "DU_OPEN", exp.plan.open_embryos)
    monkeypatch.setattr(confirm, "verify_lock", lambda *_: {"frozen": {"bundle_sha256": "bundle"}})
    monkeypatch.setattr(confirm, "load_frozen", lambda *_: {})
    old_read = du.read_du_coordinates

    def open_only(embryo, **kwargs):
        assert embryo in du.DU_OPEN
        return old_read(embryo, **kwargs)

    monkeypatch.setattr(du, "read_du_coordinates", open_only)
    monkeypatch.setattr(confirm, "unseal", lambda *_: pytest.fail("unexpected unseal"))

    expected = {e: du.chirality_pairs(v.traj_df) for e, v in exp.context.open_tables.embryos.items()}
    if fault == "open_last_bit":
        pair = expected[exp.plan.open_embryos[0]]
        pair["aba_diff"] = np.nextafter(pair["aba_diff"], np.inf).item()
    archive = exp.out.parent / "open.json"
    archive.write_text(json.dumps({"chirality_pairs": expected}))
    monkeypatch.setattr(confirm, "OPEN_VALIDATION_PATH", archive)

    def fail(*args):
        raise OSError(fault)

    if fault == "occupancy":
        exp.out.mkdir()
    elif fault == "write":
        monkeypatch.setattr(cli, "_probe_output", fail)
    elif fault == "lock":
        monkeypatch.setattr(confirm, "verify_lock", fail)
    elif fault == "bundle":
        monkeypatch.setattr(confirm, "load_frozen", fail)
    elif fault == "open_error":
        monkeypatch.setattr(du, "build_du_tables", fail)

    assert cli.main(["run", "--lock", str(exp.out.parent / "lock.json"), "--lock-sha256", "synthetic",
                     "--output-dir", str(exp.out)]) == 1
    assert not marker.exists()
    attempts = (marker.parent / "attempts.jsonl").read_text().splitlines()
    assert len(attempts) == 1
    entry = json.loads(attempts[0])
    assert entry["lock_sha256"] == "synthetic"
    assert entry["error"]
    assert entry["step"] in ("prepare_output", "verify_lock", "load_frozen", "open_control")



def test_published_primary_is_retained_if_execution_is_interrupted(experiment, monkeypatch):
    exp = experiment
    narrow_experiment(exp)
    sync = confirm._sync_dir
    interrupted = False

    def interrupt_at_commit(directory):
        nonlocal interrupted
        if directory == exp.out and (exp.out / "summary.json").exists() and not interrupted:
            interrupted = True
            raise KeyboardInterrupt("interrupted after atomic replacement")
        sync(directory)

    monkeypatch.setattr(confirm, "_sync_dir", interrupt_at_commit)
    result = confirm.execute(exp.plan, exp.context, exp.out)
    assert interrupted
    assert result["status"] == "不完整（n < 18）"
    assert result["interrupted"]
    assert (exp.out / "error.json").exists()
    summary = read_record(exp.out, "summary.json")
    for name, digest in summary["input_sha256"].items():
        assert sha256((exp.out / name).read_bytes()).hexdigest() == digest
    assert not (exp.out / "report_only").exists()

def test_run_parser_has_only_registered_options():
    import argparse
    from scripts import run_du_confirmation as cli

    parser = cli.make_parser()
    subcommands, = (a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
    run = subcommands.choices["run"]
    assert {a.dest for a in run._actions} == {"help", "lock", "lock_sha256", "output_dir"}


def test_synthetic_cli_run_only_unseals_after_preflight(du_lock_files, monkeypatch, capsys, tmp_path):
    import re
    from scripts import run_du_confirmation as cli

    protocol, lock_path, _ = du_lock_files
    open_embryos = ("EMB01", "EMB02")
    eval_embryos = ("EMB07", "EMB08", "EMB09")
    monkeypatch.setattr(du, "DU_OPEN", open_embryos)
    monkeypatch.setattr(du, "DU_EVAL", eval_embryos)
    monkeypatch.setattr(du, "DU_EXTRA", ())
    monkeypatch.setattr(du, "DU_FOLDS", dict(zip("ABC", [(e,) for e in eval_embryos], strict=True)))
    for embryo in (*open_embryos, *eval_embryos):
        synthetic_du_file(du.RAW_DIR, embryo)
    control = du.build_du_tables(open_embryos)
    confirm.OPEN_VALIDATION_PATH.write_text(json.dumps({"chirality_pairs": {
        e: du.chirality_pairs(record.traj_df) for e, record in control.embryos.items()
    }}))
    digest = confirm.write_lock(confirm.build_lock(protocol), lock_path)
    points = {c: np.array([i, i ** 2, 0.0]) for i, c in enumerate(ACTIVE)}
    bundle = {
        "models": {"R_src": confirm.DummyGenerator(2), **{a: confirm.DummyGenerator(3) for a in confirm.ARMS}},
        "graph_means": dict.fromkeys(STAGES_MIN, points), "rs_map": dict.fromkeys(STAGES_MIN, 3.0),
        "real_nn_p01": dict.fromkeys(STAGES_MIN, 1.0), "cell_mu_mid": points,
    }
    monkeypatch.setattr(confirm, "load_frozen", lambda *_: bundle)
    monkeypatch.setattr(cli, "_new_real_arms", lambda: (confirm.DummyGenerator(5), confirm.DummyGenerator(4)))

    out = tmp_path / "cli-run"
    old_issue, old_read = du.issue_unsealed, du.read_du_coordinates
    issued = []

    def issue(*args):
        assert out.is_dir()
        assert not confirm.MARKER_PATH.exists()
        token = old_issue(*args)
        issued.append(token)
        return token

    def read(embryo, **kwargs):
        if embryo in eval_embryos:
            assert confirm.MARKER_PATH.is_file()
            assert (out / "start.json").is_file()
            assert kwargs["unsealed"] is issued[0]
        else:
            assert not confirm.MARKER_PATH.exists()
        return old_read(embryo, **kwargs)

    monkeypatch.setattr(du, "issue_unsealed", issue)
    monkeypatch.setattr(du, "read_du_coordinates", read)
    args = ["run", "--lock", str(lock_path), "--lock-sha256", digest, "--output-dir"]
    assert cli.main([*args, str(out)]) == 0
    assert confirm.MARKER_PATH.is_file()
    assert read_record(out, "end.json")["status"] == "不完整（n < 18）"
    lines = capsys.readouterr().out.splitlines()
    assert lines
    assert all(re.fullmatch(r"(?:prepare_output|verify_lock|load_frozen|open_control|context|unseal|execute)"
                            r"(?: [0-9]+\.[0-9]+ s)?|completed|不完整（n < 18）|/[^\r\n]+", line)
               for line in lines)
    # Actual unseal is globally one-shot even after the first output directory is complete.
    monkeypatch.setattr(du, "issue_unsealed", old_issue)
    with pytest.raises((FileExistsError, ValueError)):
        confirm.unseal(lock_path, digest)


def test_descriptive_failure_keeps_committed_primary_bytes(experiment, monkeypatch):
    from embryo4d.eval import membrane_free

    exp = experiment
    narrow_experiment(exp)
    baseline = exp.out.parent / "baseline"
    confirm.execute(exp.plan, exp.context, baseline)

    def broken(*args):
        raise ValueError("descriptive overlap failure")

    monkeypatch.setattr(membrane_free, "compute_overlap_rate", broken)
    confirm.execute(exp.plan, exp.context, exp.out)
    for name in ("summary.json", *(f"main_block_{b}.json" for b in confirm.BLOCKS)):
        if name == "summary.json":
            # Eligibility files record identical content in both run directories.
            assert read_record(baseline, name)["input_sha256"] == read_record(exp.out, name)["input_sha256"]
        assert (baseline / name).read_bytes() == (exp.out / name).read_bytes()
    result = read_record(exp.out, "end.json")
    assert result["report_only"]["secondary_metrics"] == "failed"


def test_real_open_dry_run_uses_no_tested_models(tmp_path, monkeypatch):
    from scripts import run_du_confirmation as cli

    frozen_file = confirm.FROZEN_DIR / "bundle.pkl"
    if not frozen_file.is_file() or not all(du._track_path(e).is_file() for e in du.DU_OPEN):
        pytest.skip("Formal freeze artifact or open Du files are unavailable")
    summary = read_record(confirm.FROZEN_DIR, "frozen_summary.json")

    def forbid(*args, **kwargs):
        pytest.fail("tested model invoked in dry run")

    for cls in (confirm.L0CausalGenerator, confirm.L0CorrGenerator):
        monkeypatch.setattr(cls, "fit", forbid)
        monkeypatch.setattr(cls, "sample", forbid)
    out = tmp_path / "cd1"
    assert cli.main(["dry-run", "--frozen-sha256", summary["bundle_sha256"], "--output-dir", str(out)]) == 0
    result = read_record(out, "end.json")
    assert result["status"] == "不完整（n < 18）"
    assert len(result["report_only"]) == 8
    assert set(result["report_only"].values()) == {"success"}


@pytest.fixture
def du_frozen():
    return importlib.import_module("embryo4d.external.du_confirm")


def test_cf1_registered_seed_streams(du_frozen):
    assert du_frozen.block_seeds("EMB07", 10, 16) == make_sample_seeds(20261209, 7, 10, 16)
    names = sorted((*du_frozen.du.DU_EVAL, *du_frozen.du.DU_EXTRA))
    table = du_frozen.seed_table(names)
    assert list(table) == ["embryo", "block", "sample", "seed"]
    assert len(table) == 1408
    assert table.seed.is_unique
    first = table[(table.embryo == "EMB07") & (table.block == 10)]
    assert first["sample"].tolist() == list(range(16))
    assert first["seed"].tolist() == du_frozen.block_seeds("EMB07", 10, 16)


@pytest.fixture
def synthetic_frozen_source(du_frozen, tmp_path, monkeypatch):
    names = ["Source01", "Source02", "Source03", "Source04"]
    monkeypatch.setattr(du_frozen, "CV_I0", tuple(names))
    monkeypatch.setattr(du_frozen, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(du_frozen, "get_git_info", lambda _: {"commit": "synthetic", "dirty": False})

    founder_cells = ("ABa", "ABp", "EMS", "P2")
    daughters = ("ABal", "ABar", "ABpl", "ABpr", "MS", "E", "C", "P3")
    positions = np.array([
        [-20, 1, 1], [-20, -1, -1], [-18, 1, -1], [-18, -1, 1],
        [18, 1, 1], [18, -1, -1], [20, 1, -1], [20, -1, 1],
    ], dtype=float)
    trajectories, cells, events = [], [], []
    for index, embryo in enumerate(names):
        rows = []
        for frame in range(1, 148):
            t_min = (frame - 3) * 1.390
            offset = np.r_[np.ones(4), -np.ones(4)][:, None] * (index - 1.5)
            offset = offset * np.array([1.0, 0.4, 0.7])
            xyz = positions + offset
            active = founder_cells if frame <= 3 else daughters
            for cell, point in zip(active, xyz[:len(active)], strict=True):
                rows.append((embryo, cell, frame, t_min, *point))
        traj = pd.DataFrame(rows, columns=["embryo", "cell", "frame", "t_min", "ap", "lr", "dv"])
        built = build_embryo_cells_and_events(embryo, traj, 3, 1.390)
        trajectories.append(traj)
        cells.append(built.cells_df)
        events.append(built.events_df)

    traj, cells_df, events_df = (pd.concat(parts, ignore_index=True)
                                 for parts in (trajectories, cells, events))
    input_paths = [tmp_path / name for name in ("trajectories.csv", "cells.csv", "events.csv", "m1_registration.yaml")]
    for path in input_paths:
        path.write_text("synthetic fixture", encoding="utf-8")
    return SourceTables(traj, cells_df, events_df, select_eval_frames(traj),
                        dict.fromkeys(STAGES_MIN, 1.0), input_paths)


def test_cf3_cf5_real_freeze_round_trip_without_du_reads(
    du_frozen, synthetic_frozen_source, tmp_path, monkeypatch,
):
    def forbidden(*args, **kwargs):
        pytest.fail("freeze must not read Du")

    for name in ("read_du_names", "read_du_coordinates", "build_du_embryo", "build_du_tables"):
        monkeypatch.setattr(du_frozen.du, name, forbidden)
    bundle = du_frozen.fit_frozen(synthetic_frozen_source)
    generator = bundle["models"]["L0_corr"]
    assert any(s > 0 for s in generator.corr_params["share"].values())
    inputs = bundle["_selfcheck_inputs"]
    assert inputs.embryo == "SELFCHECK"
    reference = bundle["models"]["R_src"]
    assert inputs.embryo not in reference.train_embryos
    assert len(inputs.eval_schedule) == 20
    assert set(inputs.eval_schedule[-1][3]) - set(generator.cell_mu) == {"ABala"}
    assert inputs.cell_lifespans["ABala"]["mother"] == "ABal"
    assert inputs.cell_lifespans["ABala"]["generation"] == inputs.cell_lifespans["ABal"]["generation"] + 1

    directory = tmp_path / "frozen"
    summary = du_frozen.save_frozen(bundle, directory)
    loaded = du_frozen.load_frozen(directory, summary["bundle_sha256"])
    assert loaded["models"]["L0_corr"].audit is None
    assert reference.n_ancestor_fallbacks > 0
    assert set(loaded) == {"models", "graph_means", "real_nn_p01", "rs_map", "cell_mu_mid", "fit"}
    assert summary["selfcheck"]["status"] == "passed"
    r_loaded = loaded["models"]["R_src"]
    seeds = list(range(len(reference.train_embryos)))
    pd.testing.assert_frame_equal(
        reference.sample(inputs, M=len(seeds), seeds=seeds),
        r_loaded.sample(inputs, M=len(seeds), seeds=seeds), check_exact=True,
    )


def test_cf4_rejects_before_pickle_deserialization(du_frozen, tmp_path, monkeypatch):
    (tmp_path / "bundle.pkl").write_bytes(b"untrusted bytes")
    monkeypatch.setattr(pickle, "load", lambda *_: pytest.fail("pickle.load called before hash validation"))
    with pytest.raises(ValueError, match="bundle.pkl.*SHA-256"):
        du_frozen.load_frozen(tmp_path, "0" * 64)


def test_cf6_selfcheck_failure_never_publishes(du_frozen, synthetic_frozen_source, tmp_path, monkeypatch):
    bundle = du_frozen.fit_frozen(synthetic_frozen_source)
    original = du_frozen.load_frozen

    def changed_load(directory, expected_sha256):
        loaded = original(directory, expected_sha256)
        generator = loaded["models"]["L0_causal"]
        for values in generator.cell_mu.values():
            values[:, 0] += 1.0
        return loaded

    monkeypatch.setattr(du_frozen, "load_frozen", changed_load)
    directory = tmp_path / "frozen"
    with pytest.raises(ValueError, match="selfcheck.*L0_causal"):
        du_frozen.save_frozen(bundle, directory)
    assert not directory.exists()
    assert len(list(tmp_path.glob(".frozen.*"))) == 0


def test_cf7_content_hash_domains_include_keys_and_dtype(du_frozen):
    values = np.array([1.0, 2.0, 3.0])
    payload = {10: {"ABa": values, "ABp": values}, 20: {"ABa": values}}
    expected = du_frozen.content_sha256(payload)
    assert expected == du_frozen.content_sha256({20: {"ABa": values}, 10: {"ABp": values, "ABa": values}})
    assert expected != du_frozen.content_sha256({10: {"ABa": values, "ABpr": values}, 20: {"ABa": values}})
    assert expected != du_frozen.content_sha256({10: {"ABa": values.astype("float32"), "ABp": values}, 20: {"ABa": values}})
    assert expected != du_frozen.content_sha256({10: {"ABa": values.reshape(1, 3), "ABp": values}, 20: {"ABa": values}})


@pytest.fixture
def du_lock_files(du_frozen, tmp_path, monkeypatch):
    module = du_frozen
    monkeypatch.setattr(module, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(module, "FROZEN_DIR", tmp_path / "frozen")
    monkeypatch.setattr(module, "MARKER_PATH", tmp_path / "UNSEALED.json")
    monkeypatch.setattr(module, "OPEN_VALIDATION_PATH", tmp_path / "validation_2.json")
    git = {"commit": "frozen-commit", "dirty": False}
    monkeypatch.setattr(module, "get_git_info", lambda _: git.copy())
    raw_dir = tmp_path / "raw"
    monkeypatch.setattr(module.du, "RAW_DIR", raw_dir)
    inputs = [
        *(raw_dir / "extracted" / f"WT-{e}.txt" for e in module.du.DU_ALL),
        raw_dir / "WT-compressed.7z",
        *module._source_paths(),
    ]
    for path in inputs:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"synthetic fixture {path.name}", encoding="utf-8")
    monkeypatch.setattr(module.du, "ARCHIVE_SHA256", module.sha256_file(raw_dir / "WT-compressed.7z"))
    protocol = tmp_path / "protocol.md"
    protocol.write_text("synthetic protocol", encoding="utf-8")
    module.OPEN_VALIDATION_PATH.write_text("{}", encoding="utf-8")
    module.FROZEN_DIR.mkdir()
    bundle = module.FROZEN_DIR / "bundle.pkl"
    bundle.write_bytes(b"not really a pickle")
    summary = module.FROZEN_DIR / "frozen_summary.json"
    summary.write_text(json.dumps({
        "bundle_sha256": module.sha256_file(bundle), "commit": git["commit"],
        "versions": module._runtime_versions(), "embryos": sorted(module.CV_I0),
        "real_nn_p01": dict.fromkeys(STAGES_MIN, 1.0),
        "input_sha256": {str(path.relative_to(tmp_path)): module.sha256_file(path)
                         for path in module._source_paths()},
    }), encoding="utf-8")
    return protocol, tmp_path / "lock.json", git


@pytest.mark.parametrize(("defect", "error_key"), [
    ("lock hash", "lock.*SHA-256"),
    ("commit", "commit"),
    ("protocol", "protocol"),
    ("input", "input"),
    ("bundle", "bundle"),
    ("summary", "summary"),
    ("versions", "versions"),
    ("embryos", "embryos"),
    ("lr_coefficient", "lr_coefficient"),
    ("seed_sha256", "seed_sha256"),
    ("threshold_by_n", "threshold_by_n"),
    ("enable_secondary", "enable_secondary"),
    ("missing", "overlap_um"),
])
def test_cl1_lock_rechecks_every_field(du_frozen, du_lock_files, defect, error_key):
    protocol, path, git = du_lock_files
    lock = du_frozen.build_lock(protocol)
    sha256 = du_frozen.write_lock(lock, path)
    assert du_frozen.verify_lock(path, sha256)["commit"] == git["commit"]
    if defect == "lock hash":
        sha256 = "0" * 64
    elif defect == "commit":
        git["commit"] = "new-module-commit"
    elif defect == "protocol":
        protocol.write_text("edited protocol", encoding="utf-8")
    elif defect == "input":
        (du_frozen.du.RAW_DIR / "extracted/WT-EMB07.txt").write_text("edited bytes", encoding="utf-8")
    elif defect == "bundle":
        (du_frozen.FROZEN_DIR / "bundle.pkl").write_bytes(b"changed")
    elif defect == "summary":
        summary = du_frozen.FROZEN_DIR / "frozen_summary.json"
        summary.write_text(summary.read_text(encoding="utf-8") + " ", encoding="utf-8")
    else:
        if defect == "missing":
            lock.pop("overlap_um")
        else:
            lock[defect] = "wrong"
        path.write_text(json.dumps(lock), encoding="utf-8")
        sha256 = du_frozen.sha256_file(path)
    with pytest.raises(ValueError, match=error_key):
        du_frozen.verify_lock(path, sha256)


def test_cl5_lock_never_parses_inputs_and_cl7_no_overwrite(du_frozen, du_lock_files, monkeypatch):
    protocol, path, _ = du_lock_files
    def forbidden(*args, **kwargs):
        pytest.fail("parsing input during lock was forbidden")
    monkeypatch.setattr(du_frozen.du, "read_du_coordinates", forbidden)
    monkeypatch.setattr(du_frozen.du, "read_du_names", forbidden)
    monkeypatch.setattr(pd, "read_csv", forbidden)
    monkeypatch.setattr(pickle, "load", forbidden)
    lock = du_frozen.build_lock(protocol)
    sha256 = du_frozen.write_lock(lock, path)
    payload = path.read_bytes()
    assert du_frozen.verify_lock(path, sha256)["enable_secondary"] is False
    with pytest.raises(FileExistsError):
        du_frozen.write_lock({"invalid": True}, path)
    assert path.read_bytes() == payload


def test_cl2_unseal_uses_fixed_single_use_marker(du_frozen, du_lock_files):
    protocol, path, _ = du_lock_files
    sha256 = du_frozen.write_lock(du_frozen.build_lock(protocol), path)
    result = du_frozen.unseal(path, sha256)
    assert result.marker_path == du_frozen.MARKER_PATH
    assert result.lock_sha256 == sha256
    assert json.loads(result.marker_path.read_text(encoding="utf-8"))["lock_sha256"] == sha256
    with pytest.raises(FileExistsError):
        du_frozen.unseal(path, sha256)


@pytest.fixture
def desc_module():
    from embryo4d.external import du_confirm
    return du_confirm


def _desc_tables(embryo, *, last_stage=200):
    """Eight-cell synthetic track with two early frames and uneven per-embryo shapes."""
    number = int(embryo.removeprefix("EMB"))
    founders = ("ABa", "ABp", "EMS", "P2")
    daughters = ("ABal", "ABar", "ABpl", "ABpr", "MS", "E", "C", "P3")
    rows = []
    for frame in range(1, last_stage * 4 // 5 + 4):
        cells = founders if frame <= 3 else daughters
        for index, cell in enumerate(cells, start=1):
            ap = index * (0.6 + number * 0.1) + frame * 0.03
            lr = index**2 * 0.11 + np.sin(index + number) * 0.4 + frame * index * 0.01
            dv = np.cos(index - number / 5) + frame * (index % 3) * 0.015
            rows.append((embryo, cell, frame, (frame - 3) * 1.25, ap, lr, dv))
    traj = pd.DataFrame(rows, columns=("embryo", "cell", "frame", "t_min", "ap", "lr", "dv"))
    lineage = build_embryo_cells_and_events(embryo, traj, 3, 1.25)
    return du.DuEmbryo(embryo, 3, [1, 2, 3], np.eye(3), traj, lineage.cells_df, lineage.events_df, {})


def _desc_axes(dc, embryo, *, last_stage=200):
    table = _desc_tables(embryo, last_stage=last_stage)
    return dc.du.DuAxes(
        embryo=embryo, frame_t0=table.frame_t0, axis_frames=table.axis_frames,
        rotation_3x3=table.rotation_3x3, traj_df=table.traj_df,
    )


@pytest.fixture
def desc_experiment(desc_module):
    dc = desc_module
    opened = ("EMB01", "EMB02")
    evaluation = ("EMB03", "EMB04", "EMB05", "EMB07")
    arms = (Arm(dc.ARMS[0], dc.DummyGenerator(5.0), 16), Arm(dc.ARMS[1], dc.DummyGenerator(4.0), 16))
    graph = dict.fromkeys(STAGES_MIN, {name: np.array([index, 0.0, 0.0]) for index, name in enumerate(
        ("ABal", "ABar", "ABpl", "ABpr", "MS", "E", "C", "P3"),
    )})
    plan = dc.Plan("synthetic", evaluation, ("EMB06",), opened,
                   {"A": ("EMB03", "EMB07"), "B": ("EMB04",), "C": ("EMB05",)}, dc.BLOCKS, 0.75)
    context = dc.Context(
        *arms, Arm("R_src", dc.DummyGenerator(2.0), 13), graph, dict.fromkeys(STAGES_MIN, 0.5),
        dict.fromkeys(STAGES_MIN, 4.0), set(graph[10]),
        lambda: (dc.DummyGenerator(5.0), dc.DummyGenerator(4.0)),
        du.concat_du([_desc_tables(name) for name in opened]), None,
    )
    return dc, plan, context


def _desc_evaluate(dc, plan, context, embryos=None):
    evaluated = {}
    rows = []
    for embryo in plan.eval_embryos if embryos is None else embryos:
        table = _desc_tables(embryo)
        query = dc._prepare_query(table, context.graph_means)
        by_block = {block: dc._sample_main(context, query, block) for block in plan.blocks}
        evaluated[embryo] = dc._Evaluated(table, query, by_block)
        for block, samples in by_block.items():
            rows.extend(dc._score_main(context, query, block, samples))
    return evaluated, rows


def test_desc_reference_sampled_once_per_embryo(desc_experiment, monkeypatch):
    dc, plan, context = desc_experiment
    evaluated, _ = _desc_evaluate(dc, plan, context, ("EMB03",))
    calls = []
    src_sample = context.r_src.generator.sample

    def record_source(inputs, M, seeds):
        calls.append(("R_src", inputs.embryo, M, seeds))
        return src_sample(inputs, M, seeds)

    open_sample = ReferenceRGenerator.sample

    def record_open(self, inputs, M, seeds):
        calls.append(("R_open", inputs.embryo, M, seeds))
        return open_sample(self, inputs, M, seeds)

    monkeypatch.setattr(context.r_src.generator, "sample", record_source)
    monkeypatch.setattr(ReferenceRGenerator, "sample", record_open)
    scored = dc.descriptive_rows(plan, context, evaluated)
    assert {row["generator"] for row in scored} == {*dc.ARMS, "R_src", "R_open"}
    assert len(scored) == 4 * len(plan.blocks)
    assert calls == [
        (name, "EMB03", donors, dc.block_seeds("EMB03", plan.blocks[0], donors))
        for name, donors in (("R_src", 13), ("R_open", 2))
    ]


@pytest.mark.parametrize("missing_final_frame", (False, True))
def test_desc_stages_19_reuses_eval_and_samples_extra(desc_experiment, monkeypatch, missing_final_frame):
    dc, plan, context = desc_experiment
    evaluated, _ = _desc_evaluate(dc, plan, context, ("EMB03",))
    calls = []
    for arm in (context.control, context.test):
        original = arm.generator.sample

        def record(inputs, M, seeds, original=original, name=arm.name):
            calls.append((name, inputs.embryo, len(inputs.eval_schedule)))
            return original(inputs, M, seeds)

        monkeypatch.setattr(arm.generator, "sample", record)
    extras = {"EMB06": _desc_axes(dc, "EMB06", last_stage=180 if missing_final_frame else 190)}
    if missing_final_frame:
        with pytest.raises(ValueError, match="EMB06"):
            dc.stages_19(plan, context, evaluated, extras, {})
        assert calls == []
    else:
        outcome = dc.stages_19(plan, context, evaluated, extras, {})
        assert outcome["n"] == 2
        assert calls == [(arm, "EMB06", 19) for _ in plan.blocks for arm in dc.ARMS]


def test_desc_known_only_removes_exact_edges(desc_experiment):
    dc, plan, context = desc_experiment
    evaluated, main_rows = _desc_evaluate(dc, plan, context, ("EMB03",))
    same = dc.known_only(plan, context, evaluated, main_rows)
    assert same["mean"].hex() == dc.summarize_main(main_rows)["mean"].hex()
    assert same["removed_edges"]["EMB03"][10] == 0
    incident = sum("ABal" in pair for pair in evaluated["EMB03"].query.edges[10])
    reduced = replace(context, known_cells=context.known_cells - {"ABal"})
    assert dc.known_only(plan, reduced, evaluated, main_rows)["removed_edges"]["EMB03"][10] == incident
    empty = dc.known_only(plan, replace(context, known_cells={"ABal"}), evaluated, main_rows)
    assert empty["status"] == "incomplete"
    assert empty["mean"] is None
    assert empty["missing_stages"]["EMB03"][10]


def test_desc_lr_scaling_is_scored_from_an_independent_copy(desc_experiment, monkeypatch):
    dc, plan, context = desc_experiment
    evaluated, _ = _desc_evaluate(dc, plan, context, ("EMB03",))
    parent = evaluated["EMB03"]
    old_traj, old_events = parent.tables.traj_df.copy(), parent.tables.events_df.copy()
    fields = ["mother_end_lr", "d1_birth_lr", "d2_birth_lr"]
    build = dc._prepare_query
    score = dc._score_main
    observed = []

    def audited_build(tables, graph_means, *args, **kwargs):
        np.testing.assert_array_equal(tables.traj_df.lr, old_traj.lr * plan.lr_coefficient)
        np.testing.assert_array_equal(tables.traj_df[["ap", "dv"]], old_traj[["ap", "dv"]])
        np.testing.assert_array_equal(tables.events_df[fields], old_events[fields] * plan.lr_coefficient)
        return build(tables, graph_means, *args, **kwargs)

    def audited_score(ctx, query, block, samples, *args, **kwargs):
        observed.append(block)
        assert query.edges is parent.query.edges
        for cell, actual in query.inputs.t0_state.items():
            expected = parent.query.inputs.t0_state[cell] * [1, plan.lr_coefficient, 1]
            np.testing.assert_allclose(actual, expected, rtol=1e-14, atol=1e-14)
        for stage, points in query.truth.items():
            for cell, actual in points.items():
                expected = parent.query.truth[stage][cell] * [1, plan.lr_coefficient, 1]
                np.testing.assert_array_equal(actual, expected)
        return score(ctx, query, block, samples, *args, **kwargs)

    monkeypatch.setattr(dc, "_prepare_query", audited_build)
    monkeypatch.setattr(dc, "_score_main", audited_score)
    assert dc.lr_rescaled(plan, context, evaluated)["n"] == 1
    assert observed == list(plan.blocks)
    pd.testing.assert_frame_equal(parent.tables.traj_df, old_traj)
    pd.testing.assert_frame_equal(parent.tables.events_df, old_events)


def test_desc_cv_uses_registered_membership_and_embryo_macro(desc_experiment, monkeypatch):
    dc, plan, context = desc_experiment
    original = dc._score_main
    evaluated, _ = _desc_evaluate(dc, plan, context)
    plan = replace(plan, folds={**plan.folds, "A": (*plan.folds["A"], "EMB08")})
    deltas = {"EMB03": 1.0, "EMB07": 3.0, "EMB04": 5.0, "EMB05": 7.0}

    def imposed_scores(ctx, query, block, samples, *args, **kwargs):
        rows = original(ctx, query, block, samples, *args, **kwargs)
        for row in rows:
            delta = deltas[query.inputs.embryo] if row["generator"] == ctx.test.name else 0.0
            for field in ("p3_local_by_stage", "p3_full_by_stage"):
                row[field] = dict.fromkeys(STAGES_MIN, delta)
        return rows

    fit_calls = []

    class Tracked(dc.DummyGenerator):
        def fit(self, train_tables, *args, **kwargs):
            fit_calls.append((set(train_tables.trajectories.embryo), train_tables.dt_min))
            return super().fit(train_tables, *args, **kwargs)

    monkeypatch.setattr(dc, "_score_main", imposed_scores)
    context = replace(context, fold_arm_factory=lambda: (Tracked(5.0), Tracked(4.0)))
    score = dc.fold_cv(plan, context, evaluated)
    assert score["mean"] == 4.0
    for idx, (fold, holdout) in enumerate(plan.folds.items()):
        train = (set(plan.eval_embryos) - set(holdout)) | set(plan.open_embryos)
        assert fit_calls[2 * idx:2 * idx + 2] == [(train, 1.25)] * 2
        assert score["folds"][fold]["n_holdout"] == len(set(holdout) & set(plan.eval_embryos))

    with pytest.raises(ValueError, match="empty holdout"):
        dc.fold_cv(plan, context, {e: v for e, v in evaluated.items() if e != "EMB04"})


def test_desc_cv_true_fits_on_synthetic_tables(desc_experiment):
    dc, plan, context = desc_experiment
    plan = replace(plan, eval_embryos=plan.eval_embryos[:3], folds={"A": ("EMB03",), "B": ("EMB04",), "C": ("EMB05",)})
    evaluated, _ = _desc_evaluate(dc, plan, context)
    built = []

    def true_models():
        pair = (L0CausalGenerator(deterministic_mean=False), L0CorrGenerator(structure="kernel"))
        built.extend(pair)
        return pair

    score = dc.fold_cv(plan, replace(context, fold_arm_factory=true_models), evaluated)
    assert len(built) == 6 and score["n"] == 3
    assert all(gen.dt_min == 1.25 and gen.t0_birth for gen in built)
    for fold in score["folds"].values():
        assert fold["ell"] > 0
        assert set(fold["share"]) == set(STAGES_MIN)


def test_desc_p3_mismatch_cannot_replace_main(desc_experiment):
    dc, plan, context = desc_experiment
    evaluated, primary = _desc_evaluate(dc, plan, context, ("EMB03",))
    baseline = dc.descriptive_rows(plan, context, evaluated)
    dc._check_descriptive_p3(baseline, primary)
    baseline[0]["p3_full_by_stage"][10] = -1.0
    with pytest.raises(ValueError, match="P3 mismatch"):
        dc._check_descriptive_p3(baseline, primary)
    assert all(row["p3_full_by_stage"][10] >= 0 for row in primary)


@pytest.mark.parametrize("command", ["lock", "dry-run", "run"])
@pytest.mark.parametrize("child", [False, True])
def test_cli_output_cannot_occupy_unseal_marker(tmp_path, monkeypatch, command, child):
    from scripts import run_du_confirmation as cli

    marker = tmp_path / "UNSEALED.json"
    monkeypatch.setattr(confirm, "MARKER_PATH", marker)
    monkeypatch.setattr(confirm, "get_git_info", lambda _: {"dirty": False, "commit": "synthetic"})
    target = marker / "nested" if child else marker
    args = {
        "lock": ["--protocol", "synthetic.md", "--output"],
        "dry-run": ["--frozen-sha256", "synthetic", "--output-dir"],
        "run": ["--lock", "synthetic.json", "--lock-sha256", "synthetic", "--output-dir"],
    }
    assert cli.main([command, *args[command], str(target)]) == 1
    assert not marker.exists()


@pytest.mark.parametrize("change", [None, "registered_loss", "missing_loss", "ell"])
def test_freeze_checks_registered_losses_and_accepts_complete_grid(change):
    losses = {8.0: 7.6497, 12.0: 7.6281, 16.0: 7.6544, 24.0: 7.7275, 32.0: 7.7947,
              48.0: 7.8902, 64.0: 7.946, 96.0: 7.9999}
    fit = {"ell": 12.0, "loss_by_ell": losses}
    if change is None:
        confirm.verify_frozen_fit({"fit": fit})
        return
    if change == "registered_loss":
        losses[8.0] += 0.01
    elif change == "missing_loss":
        del losses[16.0]
    elif change == "ell":
        fit["ell"] = 8.0
    with pytest.raises(ValueError, match="Freeze reference mismatch"):
        confirm.verify_frozen_fit({"fit": fit})
