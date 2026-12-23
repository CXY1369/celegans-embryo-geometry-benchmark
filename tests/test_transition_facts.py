"""Tests for the transition facts audit and its fixed run boundary."""

from hashlib import sha256
from importlib import import_module, util
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/run_transition_facts.py"
DEV = ["--out", "runs/transition_facts_dev", "--embryo", "Sample04", "--max-birth-frame", "30"]
RECORDED = ["gain", "gain", "loss", "same_yes", "same_yes", "same_yes"]
DEVICE = ["gain", "same_yes", "same_yes", "gain", "same_yes", "same_yes"]
SCORE_COLUMNS = (
    "post_window stage range n_total n_excluded_recorded n_device_unavailable n_rows "
    "n_rec_gain n_dev_gain tp_gain prec_gain rec_gain f1_gain n_rec_loss n_dev_loss tp_loss "
    "prec_loss rec_loss f1_loss n_rec_same n_false_transition false_transition_rate n_rec_unstable "
    "n_unstable_to_change n_divisions n_divisions_tp n_divisions_false"
)
SUPPORT_KEYS = "post_window stage cut eligibility"
SUPPORT_COUNTS = "n_divisions n_divisions_decided n_decided n_gain n_loss n_same_yes n_same_no n_unstable"


def facts():
    module = "embryo4d.audit.transition_facts"
    assert util.find_spec(module) is not None, "The transition_facts module has not been implemented"
    return import_module(module)


@pytest.fixture(scope="module")
def runner():
    return load_runner


def load_runner():
    assert SCRIPT.is_file(), "The transition_facts runner has not been implemented"
    spec = util.spec_from_file_location("run_transition_facts", SCRIPT)
    module = util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_device_frame_state_is_unordered():
    state = facts().device_frame_state
    assert state({("A", "B")}, "A", "B") == "yes"
    assert state({("A", "B")}, "B", "A") == "yes"
    assert state({("A", "B")}, "A", "C") == "no"


@pytest.mark.parametrize(("pre", "post", "expected"), [
    ([set(), set()], [{("D1", "J")}, {("D1", "J")}], ("no,no|yes,yes", "gain")),
    ([{("J", "M")}, {("J", "M")}], [set(), set()], ("yes,yes|no,no", "loss")),
    ([{("J", "M")}, {("J", "M")}], [{("D2", "J")}, {("D1", "J")}], ("yes,yes|yes,yes", "same_yes")),
    ([{("J", "M")}, set()], [set(), set()], ("yes,no|no,no", "unstable")),
    ([set(), set()], [{("D1", "J")}, set()], ("no,no|yes,no", "unstable")),
])
def test_device_outcome(pre, post, expected):
    assert facts().device_outcome(pre, post, "M", "D1", "D2", "J") == expected


@pytest.mark.parametrize(("label", "expected"), [
    ("gain", "gain"), ("loss", "loss"), ("same_yes", "other"), ("same_no", "other"),
    ("unstable", "other"), ("undecidable", None), ("not_observable", None), ("device_unavailable", None),
])
def test_three_class(label, expected):
    assert facts().three_class(label) == expected


def test_class_scores_retains_undefined_precision_and_zero_recall():
    scores = facts().class_scores(RECORDED, DEVICE)
    assert {key: scores[key] for key in (
        "n_rec_gain", "n_dev_gain", "tp_gain", "prec_gain", "rec_gain", "f1_gain",
        "n_rec_loss", "n_dev_loss", "tp_loss", "rec_loss", "f1_loss",
        "n_rec_same", "n_false_transition", "false_transition_rate",
        "n_rec_unstable", "n_unstable_to_change",
    )} == pytest.approx(dict(
        n_rec_gain=2, n_dev_gain=2, tp_gain=1, prec_gain=.5, rec_gain=.5, f1_gain=.5,
        n_rec_loss=1, n_dev_loss=0, tp_loss=0, rec_loss=0, f1_loss=0,
        n_rec_same=3, n_false_transition=1, false_transition_rate=1 / 3,
        n_rec_unstable=0, n_unstable_to_change=0,
    ))
    assert np.isnan(scores["prec_loss"])


def test_class_scores_keeps_unstable_in_precision_but_not_false_transition_baseline():
    m = facts()
    changed = m.class_scores([*RECORDED[:3], "unstable", *RECORDED[4:]], DEVICE)
    original = m.class_scores(RECORDED, DEVICE)
    keys = [name for name in original if name.endswith(("_gain", "_loss"))]
    np.testing.assert_equal([changed[name] for name in keys], [original[name] for name in keys])
    assert changed["n_rec_same"] == 2
    assert changed["n_false_transition"] == changed["false_transition_rate"] == 0
    assert changed["n_rec_unstable"] == changed["n_unstable_to_change"] == 1


def test_confusion5_completes_grid():
    mat = facts().confusion_long(RECORDED, DEVICE)
    assert len(mat) == 25 and mat["n"].sum() == 6
    assert mat.loc[mat["n"].gt(0)].set_index(["recorded", "device"])["n"].to_dict() == {
        ("gain", "gain"): 1, ("gain", "same_yes"): 1, ("loss", "same_yes"): 1,
        ("same_yes", "gain"): 1, ("same_yes", "same_yes"): 2,
    }


def test_confusion3_completes_grid_and_keeps_direction_error():
    m = facts()
    mat = m.confusion3_long(RECORDED, DEVICE)
    assert len(mat) == 9 and mat["n"].sum() == 6
    assert mat.loc[mat["n"].gt(0)].set_index(["recorded3", "device3"])["n"].to_dict() == {
        ("gain", "gain"): 1, ("gain", "other"): 1, ("loss", "other"): 1,
        ("other", "gain"): 1, ("other", "other"): 2,
    }
    other = m.confusion3_long(["gain", "loss"], ["loss", "gain"]).set_index(["recorded3", "device3"])
    assert other.at[("gain", "loss"), "n"] == other.at[("loss", "gain"), "n"] == 1


@pytest.mark.parametrize(("birth", "window", "init", "within", "extended"), [
    (51, "B", 1, True, True), (52, "B", 1, False, True), (54, "B", 1, False, True),
    (55, "B", 1, False, False), (52, "A", 1, True, True), (9, "B", 8, False, False),
    (10, "B", 8, True, True),
])
def test_range_flags_includes_cutoff_and_requires_the_pre_window(birth, window, init, within, extended):
    assert facts().range_flags(birth, window, init, 54) == dict(in_f50=within, in_f50p3=extended)


@pytest.mark.parametrize(("label", "expected"), [
    (3, ("own", "A")), (4, ("other", "B")), (9, ("unnamed", None)), (0, ("background", None)),
])
def test_label_class(label, expected):
    assert facts().label_class(label, "A", {3: "A", 4: "B"}) == expected


def test_label_voxel_outside_is_reported(runner):
    m = runner()
    labels = np.ones((3, 3, 3), dtype=int) * 4
    names = {4: "B"}
    assert m.classify_nucleus([-1, 0, 0], "A", labels, np.eye(3), np.zeros(3), names, {"B"}) == (
        "outside", None, None
    )
    assert m.classify_nucleus([0, 0, 0], "A", labels, np.eye(3), np.zeros(3), names, {"B"}) == (
        "other", "B", True
    )


def test_lookup_support_counts_other_embryos_once_and_only_for_five_classes():
    rows = pd.DataFrame({
        "embryo": ["E1", "E2", "E3", "E4", "E5", "E1", "E1"],
        "mother": ["M"] * 6 + ["N"], "j": ["J"] * 7,
        "recorded_outcome": ["gain", "same_no", "unstable", "undecidable", "not_observable", "loss", "gain"],
    })
    assert facts().lookup_support(rows).tolist() == [2, 2, 2, 3, 3, 2, 0]


def test_voronoi_labels_map_to_sorted_names_without_incrementing_again(runner):
    m = runner()
    from embryo4d.audit.eval_facts import body_grid
    grid = body_grid([-4, -2, -2], [4, 2, 2], .5)
    points = np.array([[2, 0, 0], [-2, 0, 0], [0, 50, 0]])
    pairs, n_empty = m.voronoi_named_pairs(grid, np.ones(grid.shape[:-1], dtype=bool), ["J", "M", "Z"], points)
    assert facts().device_frame_state(pairs, "J", "M") == "yes"
    assert n_empty == 1
    pairs, _ = m.voronoi_named_pairs(grid, np.abs(grid[..., 0]) >= 1, ["J", "M", "Z"], points)
    assert facts().device_frame_state(pairs, "J", "M") == "no"


def test_cli_accepts_only_prescribed_arguments(runner):
    m = runner()
    assert m.parse_args([]) == (Path("runs/transition_facts"), False)
    assert m.parse_args(DEV) == (Path("runs/transition_facts_dev"), True)
    for argv in (["--help"], DEV[:3] + ["Sample05"] + DEV[4:], DEV[:-1] + ["31"], DEV[:-2]):
        with pytest.raises(SystemExit) as exc:
            m.parse_args(argv)
        assert exc.value.code != 0


@pytest.mark.parametrize(("folder", "args"), [("transition_facts", []), ("transition_facts_dev", DEV)])
def test_cli_refuses_an_existing_empty_output(runner, tmp_path, folder, args):
    runner()
    output = tmp_path / "runs" / folder
    output.mkdir(parents=True)
    result = subprocess.run([sys.executable, SCRIPT, *args], cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode != 0 and "输出目录已存在" in result.stderr
    assert not list(output.iterdir())


@pytest.mark.parametrize("changed", ["events.csv", "divisions.csv"])
def test_each_input_hash_is_checked_before_output_creation(runner, tmp_path, monkeypatch, changed):
    m = runner()
    monkeypatch.chdir(tmp_path)
    locked = tmp_path / "runs" / "eval_facts"
    locked.mkdir(parents=True)
    correct = {name: f"synthetic {name}\n".encode() for name in ("events.csv", "divisions.csv")}
    for name, content in correct.items():
        (locked / name).write_bytes(content if name != changed else b"corrupted\n")
    monkeypatch.setattr(m, "SOURCE_SHA256", {name: sha256(data).hexdigest() for name, data in correct.items()})
    monkeypatch.setattr(m, "load_config", lambda: SimpleNamespace(repo_root=tmp_path))
    with pytest.raises(SystemExit, match=rf"{changed}.*SHA-256"):
        m.main(DEV)
    assert not (tmp_path / "runs" / "transition_facts_dev").exists()


def test_output_schemas_and_all_own_filters_neighbors_before_counting_divisions(runner, tmp_path):
    m = runner()
    core = dict(embryo="E", mother="M", daughter_1="D1", daughter_2="D2", birth_frame=4, stage="4–11",
                post_window="A", in_f50=True, in_f50p3=True, in_replay24=True, strict=True,
                ref=False, passed_L1=True, recorded_outcome="gain")
    rows = pd.DataFrame([dict(core, j=cell) for cell in ("J1", "J2")])
    devices = {
        ("E", frame): m.DeviceFrame(set() if frame < 4 else {("D1", "J1"), ("D2", "J2")}, set())
        for frame in (2, 3, 5, 6)
    }
    lookup = {}
    for row in rows.itertuples(index=False):
        for frame, roles in m.event_locations(row):
            for _, cell in roles:
                lookup["E", frame, cell] = {"class": "other" if (frame, cell) == (2, "J2") else "own"}
    event_table = m.build_device_events(rows, devices, lookup)
    scores = m.score_tables(event_table, ["E"])
    support = m.support_tables(rows, pd.DataFrame([core]), ["E"])
    tables = {"device_events": event_table, **scores, **support}
    m.write_tables(tmp_path, tables)

    expected = {
        "device_events": "embryo mother daughter_1 daughter_2 j birth_frame stage post_window in_f50 in_f50p3 in_replay24 strict ref passed_L1 recorded_outcome device_states device_outcome n_cells_outside n_cells_checked n_cells_not_own",
        "device_frames": "embryo frame n_nuc device_ok reason n_pairs n_empty_sites n_sites_outside seconds",
        "confusion5": "post_window stage range recorded device n",
        "confusion3": "post_window stage range recorded3 device3 n",
        "scores_by_range": SCORE_COLUMNS,
        "scores_by_embryo": "embryo " + SCORE_COLUMNS,
        "scores_embryo_summary": "post_window stage range metric median min max n_embryos",
        "position_frames_24_49": "embryo init_frame f24 f50 landmark frame n_nuc t_min",
        "position_folds_24_49": "fold m_min landmark n_names n_edges_knn n_edges_kept n_isolated n_edges_eval B_train_um B_eval_um Bcell_train_um Bcell_eval_um heldout_edge_cov heldout_name_cov heldout_extra_names train_n_nuc_min train_n_nuc_max name_jaccard_median n_train_same_set reason",
        "position_edges_24_49": "fold m_min landmark u v m kept in_heldout B_e_um mean_len_um",
        "support_by_embryo": f"embryo {SUPPORT_KEYS} {SUPPORT_COUNTS}",
        "support_by_range": f"{SUPPORT_KEYS} {SUPPORT_COUNTS} n_embryos_both n_embryos_any n_dec_div_min n_dec_div_median n_dec_div_max",
        "lookup_support_rows": "embryo mother birth_frame j post_window stage cut eligibility recorded_outcome n_train",
        "lookup_support": f"{SUPPORT_KEYS} subset n_rows n_0 n_1_3 n_4_7 n_8_11 n_12_16 frac_zero",
        "lookup_support_by_embryo": f"embryo {SUPPORT_KEYS} subset n_rows n_0 frac_zero",
        "nucleus_label": "embryo frame cell n_nuc class label_name kin",
        "nucleus_label_summary": "stage post_window role n_checked n_own n_other n_other_kin n_unnamed n_background n_outside frac_own",
    }
    assert {f.stem for f in tmp_path.glob("*.csv")} == expected.keys()
    for name, columns in expected.items():
        assert pd.read_csv(tmp_path / f"{name}.csv").columns.tolist() == columns.split()

    readback = pd.read_csv(tmp_path / "device_events.csv")
    assert readback["device_states"].tolist() == ["no,no|yes,yes"] * 2
    assert '"no,no|yes,yes"' in (tmp_path / "device_events.csv").read_text()
    assert readback["n_cells_checked"].tolist() == [10, 10]
    assert readback["n_cells_not_own"].tolist() == [0, 1]
    group = pd.read_csv(tmp_path / "scores_by_range.csv").query(
        "stage == '4–11' and post_window == 'A'"
    ).set_index("range")
    cols = ["n_total", "n_rows", "n_divisions"]
    assert group.loc["all", cols].tolist() == [2, 2, 1]
    assert group.loc["all & all_own", cols].tolist() == [1, 1, 1]
    assert np.isnan(group.loc["all", "rec_loss"])
    assert len(scores["scores_by_range"]) == 128
    assert len(scores["confusion5"]) == 128 * 25
    assert len(scores["confusion3"]) == 128 * 9
    assert len(scores["scores_embryo_summary"]) == 128 * 7
    zero = pd.read_csv(tmp_path / "support_by_embryo.csv").query("post_window == 'B'")
    assert len(zero) == 12 and zero["n_divisions"].eq(0).all()
