"""CMap precheck contracts using generated inputs only."""
import csv
import hashlib
import importlib
import json
from pathlib import Path
import pickle

import numpy as np
import pandas as pd
import pytest

from embryo4d.audit import km
from embryo4d.baselines.base import prepare_train_tables
from embryo4d.baselines.l0_causal import L0CausalGenerator
from embryo4d.baselines.l0_corr import L0CorrGenerator
from embryo4d.eval.constants import FRAME_TOL_MIN, STAGES_MIN, select_eval_frames
from embryo4d.events.lineage import build_embryo_cells_and_events
from embryo4d.external.du2019 import DuAxes, DuEmbryo
from embryo4d.external.du_confirm import _prepare_query

WT = "WT_Sample1"
OPEN = "MT_lag-1_Sample1"
HEADER = ("nucleus_label", "nucleus_name", "x_256", "y_356", "z_214", "volume", "surface", "note")
FOUNDERS = ("ABa", "ABp", "EMS", "P2")
SENTINEL = "SENTINEL_7f3a"


@pytest.fixture
def cmap():
    return importlib.import_module("embryo4d.external.cmap")


@pytest.fixture
def cli(cmap):
    return importlib.import_module("scripts.run_cmap")


def row(name, xyz=("2", "3", "4"), note=""):
    return ("", name, *xyz, "", "", note)


def write(root, embryo, frame, rows, header=HEADER):
    directory = root / embryo
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{embryo}_{frame:03d}_nucLoc.csv"
    with path.open("w", newline="") as stream:
        csv.writer(stream).writerows([header, *rows])
    return path


@pytest.mark.parametrize("bad_header", [True, False])
def test_structure(cmap, tmp_path, bad_header):
    path = write(tmp_path, WT, 1, [("", "ABa")], ("bad",) if bad_header else HEADER)
    with pytest.raises(cmap.CmapFormatError) as error:
        cmap.read_names(WT, root=tmp_path)
    assert path.name in str(error.value)
    assert error.value.line == (1 if bad_header else 2)


def test_row_rule_precedence(cmap, tmp_path):
    write(tmp_path, WT, 1, [
        row("ABa", ("", " ", ""), "mother"), row("junk", ("", "", ""), "Filtered"),
        row("junk", ("", "2", "3"), "mother"), row("junk", note="mother"),
        row("junk", note="other"), row("ABa", note=" Filtered "),
        row("ABp", note="child of AB"), row("EMS", note="lost"), row("P2", note="other"),
    ])
    result = cmap.read_names(WT, root=tmp_path)
    assert result.kept.note_kind.tolist() == ["Filtered", "child of *", "lost", "other"]
    assert result.rejected == {"junk": 1}
    assert result.counts[1]["rejected_rows"] == 1
    assert result.counts[1]["blank_by_note"] == {"mother": 1, "Filtered": 1}
    assert [reason for _, _, reason in result.anomalies] == ["partial_blank", "mother_with_coords"]


@pytest.mark.parametrize("mother, child, duplicates, expected", [
    (1, 1, True, ["duplicate_name", "mother_child_overlap"]),
    (3, 1, False, ["mother_child_overlap"]),
    (1, 3, False, []),
    (None, 3, False, []),
])
def test_cross_row_rules(cmap, tmp_path, mother, child, duplicates, expected):
    frames = {child: [row("ABal")] * (2 if duplicates else 1)}
    if mother:
        frames.setdefault(mother, []).append(row("ABa"))
    for frame, rows in frames.items():
        write(tmp_path, WT, frame, rows)
    result = cmap.read_names(WT, root=tmp_path)
    assert [x[2] for x in result.anomalies] == expected
    assert bool(result.overlaps) == ("mother_child_overlap" in expected)


def test_names_never_parse_and_preserve_empty_mask(cmap, tmp_path, monkeypatch, capsys, caplog):
    calls = []

    def forbidden(strings):
        calls.append(True)
        pytest.fail("names mode called the coordinate parser")

    monkeypatch.setattr(cmap, "_parse_xyz", forbidden)
    for frame in (1, 8):
        write(tmp_path, WT, frame, [row(c) for c in FOUNDERS])
    baseline = cmap.read_names(WT, root=tmp_path)
    stages = cmap.frame_table(WT, cmap.name_frames(WT, baseline)[1])
    for frame in (1, 8):
        write(tmp_path, WT, frame, [row(c, (SENTINEL, "NaN", SENTINEL)) for c in FOUNDERS])
    result = cmap.read_names(WT, root=tmp_path)
    pd.testing.assert_frame_equal(baseline.kept, result.kept, check_exact=True)
    assert baseline.counts == result.counts
    assert stages == cmap.frame_table(WT, cmap.name_frames(WT, result)[1])
    write(tmp_path, WT, 8, [row("ABal", (SENTINEL, "", SENTINEL)), row("ABp", (SENTINEL,) * 3, "mother"),
                            row("bad", (SENTINEL,) * 3), row("ABa"), row("ABa"), row("ABal")])
    assert cmap.read_names(WT, root=tmp_path).anomalies
    write(tmp_path, WT, 8, [(SENTINEL,)])
    with pytest.raises(cmap.CmapFormatError) as error:
        cmap.read_names(WT, root=tmp_path)
    assert not calls
    assert SENTINEL not in str(error.value) + caplog.text + "".join(capsys.readouterr())


@pytest.mark.parametrize("access", [None, object()])
def test_sealed_and_unknown_fail_before_open(cmap, tmp_path, monkeypatch, access):
    def forbidden(*args, **kwargs):
        pytest.fail("unauthorized file open")

    monkeypatch.setattr(Path, "open", forbidden)
    with pytest.raises(cmap.SealedDataError):
        cmap.read_coordinates(WT, root=tmp_path, access=access)
    with pytest.raises(cmap.CmapFormatError):
        cmap.read_names("../unknown", root=tmp_path)
    with pytest.raises(cmap.SealedDataError):
        cmap.read_coordinates("../unknown", root=tmp_path)


def test_readers_match_and_coordinates_are_scaled(cmap, tmp_path):
    write(tmp_path, OPEN, 1, [row("ABa"), row("junk", ("abc",) * 3),
                              row("other", ("", "", ""), "Filtered")])
    names = cmap.read_names(OPEN, root=tmp_path)
    coords = cmap.read_coordinates(OPEN, root=tmp_path)
    pd.testing.assert_frame_equal(names.kept, coords.kept[names.kept.columns])
    assert names.counts == coords.counts
    assert names.rejected == coords.rejected == {"junk": 1}
    assert coords.counts[1]["blank_by_note"] == {"Filtered": 1}
    assert not coords.anomalies
    np.testing.assert_array_equal(coords.kept[["seg_x", "seg_y", "seg_z"]].iloc[0], np.array([2, 3, 4]) * .18)


@pytest.mark.parametrize("invalid", ["NaN", "inf", "abc"])
def test_nonfinite_coordinate(cmap, tmp_path, invalid):
    write(tmp_path, OPEN, 1, [row("ABa", (invalid, "2", "3"))])
    assert [x[2] for x in cmap.read_coordinates(OPEN, root=tmp_path).anomalies] == ["nonfinite"]


def test_clock_and_event_midpoint(cmap, tmp_path):
    write(tmp_path, WT, 7, [row(c) for c in FOUNDERS])
    write(tmp_path, WT, 8, [row(c) for c in ("ABal", "ABar", "EMS", "P2")])
    t0, traj = cmap.name_frames(WT, cmap.read_names(WT, root=tmp_path))
    assert t0 == 7
    assert set(traj.t_min) == {0, cmap.DT[WT]}
    tables = cmap.tables(DuAxes(WT, t0, [], np.eye(3), traj.assign(ap=0., lr=0., dv=0.)))
    midpoint = (7 + .5 - t0) * cmap.DT[WT]
    assert tables.events_df.set_index("mother").loc["ABa", "t_div_min"] == midpoint
    cells = tables.cells_df.set_index("cell")
    assert cells.loc["ABa", "div_t_min"] == midpoint
    assert cells.loc["ABal", "birth_t_min"] == midpoint


def trajectory(embryo, times, cells=FOUNDERS):
    return pd.DataFrame([(embryo, f, c, t, float(i), float(i*i), 0.)
                         for f, t in enumerate(times, 1) for i, c in enumerate(cells)],
                        columns=["embryo", "frame", "cell", "t_min", "ap", "lr", "dv"])


def test_fit_tolerance():
    traj = trajectory("E1", [0., 10.72])
    built = build_embryo_cells_and_events("E1", traj, 1, dt_min=1.)
    train = prepare_train_tables(traj, built.cells_df, built.events_df, ["E1"])
    with pytest.raises(ValueError, match="nearest frame exceeds tolerance"):
        select_eval_frames(traj, stages=(10,))
    assert select_eval_frames(traj, stages=(10,), tol_min=.75).iloc[0].frame == 2
    with pytest.raises(ValueError, match="nearest frame exceeds tolerance"):
        L0CorrGenerator("kernel", stages=(10,)).fit(train, {}, "B2", "centered")
    audit = []
    model = L0CorrGenerator("kernel", stages=(10,), tol_min=.75, audit=audit)
    model.fit(train, {}, "B2", "centered")
    assert audit[-1]["diagnostics"]["n_pairs_by_stage"][10] == 6


def test_query_tolerance():
    traj = trajectory("E1", [0., 10.72])
    built = build_embryo_cells_and_events("E1", traj, 1, dt_min=1.)
    tables = DuEmbryo("E1", 1, [], np.eye(3), traj, built.cells_df, built.events_df, {})
    with pytest.raises(ValueError, match="nearest frame exceeds tolerance"):
        _prepare_query(tables, {}, stages=(10,), edges={})
    assert _prepare_query(tables, {}, stages=(10,), edges={}, tol_min=.75).n_cells == {10: 4}


@pytest.mark.parametrize("state", [{}, {"tol_min": .75}])
def test_pickle_restores_tolerance(state):
    if state:
        model = L0CorrGenerator("kernel", **state)
    else:
        model = L0CorrGenerator("kernel")
        model.__dict__.pop("tol_min", None)
    loaded = pickle.loads(pickle.dumps(model))
    assert loaded.tol_min == state.get("tol_min", FRAME_TOL_MIN)


@pytest.fixture
def divisions():
    trajectories, cells, events = [], [], []
    for embryo in ("E1", "E2"):
        traj = pd.concat([trajectory(embryo, [0.]),
                          trajectory(embryo, [1., 2., 3.], ("ABal", "ABar", "ABp", "EMS", "P2"))
                          .assign(frame=lambda d: d.frame + 1)], ignore_index=True)
        built = build_embryo_cells_and_events(embryo, traj, 1, dt_min=1.)
        trajectories.append(traj)
        cells.append(built.cells_df)
        events.append(built.events_df)
    return tuple(pd.concat(parts, ignore_index=True) for parts in (trajectories, cells, events))


def test_censor_clock_records_and_km(divisions):
    _, cells, events = divisions
    args = (cells, events, {"E1": 4, "E2": 4})
    scalar = 1.44
    equal = {"E1": scalar, "E2": scalar}
    pd.testing.assert_frame_equal(km.prepare_cell_survival_records(*args, dt_min=scalar),
                                  km.prepare_cell_survival_records(*args, dt_min=scalar, dt_by_embryo=equal),
                                  check_exact=True)
    assert km.compute_training_km_cycles(*args, dt_min=scalar) == km.compute_training_km_cycles(
        *args, dt_min=scalar, dt_by_embryo=equal)
    mapping = {"E1": 1.25, "E2": 2.}
    result = km.prepare_cell_survival_records(*args, dt_by_embryo=mapping)
    daughters = result[result.cell.isin(["ABal", "ABar"])]
    assert len(daughters) == 4
    for record in daughters.itertuples():
        assert record.km_duration_min == (record.end_frame - record.birth_frame + .5) * mapping[record.embryo]
    with pytest.raises(KeyError, match="E2"):
        km.prepare_cell_survival_records(*args, dt_by_embryo={"E1": 1.25})


def test_censor_clock_reaches_l0(divisions):
    traj, cells, events = divisions
    mapping = {"E1": 1.25, "E2": 2.}
    train = prepare_train_tables(traj, cells, events, list(mapping), dt_min=1.44, dt_by_embryo=mapping)
    assert train.dt_by_embryo is mapping
    model = L0CausalGenerator()
    model.fit(train, {}, "B2", "centered")
    assert model.cell_obs_dur["ABal"] == 2.5 * (1.25 + 2.) / 2


def test_protected_paths(cmap):
    for path in cmap.PROTECTED_RUNS:
        with pytest.raises(cmap.CmapFormatError):
            cmap.checked_path(path / "never-create.json", output=True)


def test_open_symlink_cannot_read_wt(cmap, tmp_path, monkeypatch):
    wt = write(tmp_path, WT, 1, [row("ABa", (SENTINEL,) * 3)])
    target = tmp_path / OPEN
    target.mkdir()
    (target / f"{OPEN}_001_nucLoc.csv").symlink_to(wt)

    def forbidden(*args, **kwargs):
        pytest.fail("opened file before validating identity")

    monkeypatch.setattr(Path, "open", forbidden)
    with pytest.raises(cmap.CmapFormatError):
        cmap.read_coordinates(OPEN, root=tmp_path)


def test_sample04_is_fixed_and_does_not_change_wt_header(cmap, tmp_path, monkeypatch):
    monkeypatch.setattr(cmap, "SAMPLE04_DIR", tmp_path)
    header = (*HEADER[:2], "x_184", "y_256", "z_114", *HEADER[5:])
    for frame in (5, 30):
        (tmp_path / f"Sample04_{frame:03d}_nucLoc.csv").write_text(
            ",".join(header) + "\n" + ",".join(row("ABa")) + "\n")
        assert cmap.read_sample04(frame).kept.seg_x.tolist() == [.5]
    with pytest.raises(cmap.CmapFormatError):
        cmap.read_sample04(6)
    write(tmp_path, WT, 5, [row("ABa")], header)
    with pytest.raises(cmap.CmapFormatError):
        cmap.read_names(WT, root=tmp_path)


@pytest.mark.parametrize("change", ["extra", "missing", "hash"])
def test_manifest(cmap, tmp_path, monkeypatch, change):
    root = tmp_path / "inputs"
    data = write(root, WT, 1, [row("ABa")])
    manifest = tmp_path / "manifest"
    digest = hashlib.sha256(data.read_bytes()).hexdigest()
    manifest.write_text(f"{digest}  {data.relative_to(root)}\n")
    monkeypatch.setattr(cmap, "MANIFEST", manifest)
    cmap.verify_manifest(root)
    if change == "extra":
        write(root, WT, 2, [row("ABp")])
    elif change == "missing":
        data.unlink()
    else:
        write(root, WT, 1, [row("ABp")])
    with pytest.raises(cmap.CmapFormatError):
        cmap.verify_manifest(root)


def test_stage_table_only_downgrades_tolerance(cmap, monkeypatch):
    result = cmap.frame_table(OPEN, trajectory(OPEN, [0, *STAGES_MIN[:-1]]))
    assert sum("frame" in record for record in result.values()) == 19
    assert result[200] == {"error": "out_of_tolerance"}

    def fail(*args, **kwargs):
        raise ValueError("unexpected selection error")

    monkeypatch.setattr(cmap, "select_eval_frames", fail)
    with pytest.raises(ValueError, match="unexpected selection error"):
        cmap.frame_table(OPEN, trajectory(OPEN, [0, 10]))


@pytest.mark.parametrize("issue", ["structure", "tolerance", "missing_open", "failed_open", "exists"])
def test_names_cli_failure_is_safe(cli, tmp_path, capsys, caplog, issue):
    root = tmp_path / "inputs"
    checks = tmp_path / "checks"
    checks.mkdir()
    provenance = cli.provenance()
    result_path = checks / "names.json"
    if issue != "missing_open":
        (checks / "open.json").write_text(json.dumps({**provenance, "passed": issue != "failed_open"}))
    if issue == "exists":
        result_path.write_text("original")
    for e in cli.cmap.EVAL:
        write(root, e, 1, [(SENTINEL,)] if issue == "structure" else
              [row(c, (SENTINEL,) * 3) for c in FOUNDERS])
    assert cli.run_check("names", root=root, checks_dir=checks) != 0
    payload = result_path.read_text()
    assert SENTINEL not in payload + caplog.text + "".join(capsys.readouterr())
    if issue == "exists":
        assert payload == "original"
    else:
        result = json.loads(payload, parse_constant=lambda x: pytest.fail(f"invalid JSON {x}"))
        assert result["passed"] is False
        assert result["errors"]
    if issue == "structure":
        with pytest.raises(cli.cmap.CmapFormatError) as error:
            cli.cmap.read_names(WT, root=root)
        exc = error.value
        while exc is not None:
            assert SENTINEL not in str(exc)
            exc = exc.__cause__


def test_fold_boundaries_and_exclusion(cli):
    same = {"A", "B", "C"}
    groups = {"G1": ("e1",), "G2": ("e2", "e3", "e4"), "G3": ("e5",)}
    names = {e: {10: set(same)} for group in groups.values() for e in group}
    result = cli.fold_checks(names, groups=groups)
    assert result["passed"]
    assert result["folds"]["G1"]["min_common"] == {"a": 3, "b": 3, "c": 3}
    names["e2"][10] = {"A", "B", "X"}
    names["e3"][10] = {"A", "B", "Y"}
    names["e4"][10] = {"A", "B", "Z"}
    fold = cli.fold_checks(names, groups=groups)["folds"]["G1"]
    assert fold["min_common"] == {"a": 2, "b": 2, "c": 3}
    assert not fold["passed"]
    result = cli.fold_checks(names, groups=groups, excluded="e5")
    assert result["folds"]["G3"]["skipped"]
    assert result["folds"]["G1"]["n_donors"] == 3
    assert result["folds"]["G1"]["thresholds"] == {"a": 1, "b": 2}


def test_birth_check_uses_all_frames(cli):
    traj = trajectory(WT, [0., 1., 2.])
    traj = traj.loc[(traj.frame == 1) | (traj.cell != "ABa")]
    daughters = trajectory(WT, [0., 1., 2.], ("ABal", "ABar"))
    daughters = daughters.loc[(daughters.frame == 2) | ((daughters.frame == 3) & (daughters.cell == "ABal"))]
    traj = pd.concat([traj, daughters], ignore_index=True)
    assert cli.missing_births(WT, 1, traj, {10: {"frame": 3}}) == {}
    assert cli.missing_births(WT, 1, traj[traj.cell != "ABar"], {10: {"frame": 3}}) == {10: ["ABal"]}
