"""Unit and synthetic output checks for the CShaper facts audit."""

from importlib import import_module, util
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from embryo4d.audit.envelope import envelope_normalized_radius
from embryo4d.audit.seg_facts import Coverage


ROOT = Path(__file__).resolve().parents[1]
DEV_ARGS = ["--out", "runs/eval_facts_dev", "--embryo", "Sample04", "--max-birth-frame", "30"]


def facts():
    name = "embryo4d.audit.eval_facts"
    assert util.find_spec(name) is not None, "The eval_facts module has not been implemented"
    return import_module(name)


def runner():
    path = ROOT / "scripts/run_eval_facts.py"
    assert path.is_file(), "The eval_facts runner has not been implemented"
    spec = util.spec_from_file_location("run_eval_facts", path)
    module = util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(("value", "adj", "expected"), [
    (2.5, True, "yes"), (0.0, False, "no"), (np.nan, False, "no"), (None, False, "no"),
    (2.5, False, "conflict"), (0.0, True, "conflict"), (np.nan, True, "conflict"),
    (None, True, "conflict"), (np.inf, True, "conflict"),
])
def test_pair_state(value, adj, expected):
    assert facts().pair_state(value, adj) == expected


@pytest.mark.parametrize(("first", "second", "expected"), [
    ("yes", "conflict", "yes"), ("conflict", "yes", "yes"), ("no", "no", "no"),
    ("no", "conflict", "conflict"), ("conflict", "conflict", "conflict"),
])
def test_post_frame_state(first, second, expected):
    assert facts().post_frame_state(first, second) == expected


@pytest.mark.parametrize(("first", "second", "expected"), [
    ("yes", "yes", "yes"), ("no", "no", "no"), ("yes", "no", "unstable"),
    ("yes", "conflict", "undecidable"),
])
def test_window_state(first, second, expected):
    assert facts().window_state(first, second) == expected


@pytest.mark.parametrize(("pre", "post", "expected"), [
    ("no", "yes", "gain"), ("yes", "no", "loss"), ("yes", "yes", "same_yes"),
    ("no", "no", "same_no"), ("unstable", "yes", "unstable"),
    ("undecidable", "unstable", "undecidable"),
])
def test_transition(pre, post, expected):
    assert facts().transition(pre, post) == expected


def test_lower_median_frame():
    m = facts()
    assert m.lower_median_frame([5, 6, 7, 8]) == 6
    assert m.lower_median_frame([7, 5, 6]) == 6
    with pytest.raises(ValueError):
        m.lower_median_frame([])


def test_pairwise_half_mean():
    m = facts()
    assert m.pairwise_half_mean([[0, 0, 0], [2, 0, 0], [0, 2, 0]]) == pytest.approx(
        1.1380712, abs=1e-6
    )
    with pytest.raises(ValueError):
        m.pairwise_half_mean([[0, 0, 0]])


def positions(**coords):
    return {name: np.array([x, 0, 0], dtype=float) for name, x in coords.items()}


def test_fold_scale_uses_training_vectors_and_heldout_name_membership():
    train = {
        "1": positions(A=0, B=1, C=6, D=9),
        "2": positions(A=0, B=2, C=6, D=9),
        "3": positions(A=0, B=3, C=6),
    }
    edges, names = facts().fold_scale(train, {"A", "B"}, 3)
    assert set(names["cell"]) == {"A", "B", "C"}
    assert edges["kept"].all() and edges["m"].eq(3).all()
    values = edges.set_index(["u", "v"])["B_e_um"]
    assert values.to_dict() == pytest.approx({("A", "B"): 2 / 3, ("A", "C"): 0, ("B", "C"): 2 / 3})
    assert values.mean() == pytest.approx(4 / 9)
    assert edges.loc[edges["in_heldout"], "B_e_um"].mean() == pytest.approx(2 / 3)
    assert names.set_index("cell").at["A", "B_c_um"] > 0


def test_fold_scale_edge_requires_joint_support():
    train = {
        "1": positions(A=0, C=5), "2": positions(A=0, B=2, C=5),
        "3": positions(A=0, B=2, C=5), "4": positions(B=2, C=5),
    }
    edges, names = facts().fold_scale(train, {"A", "B"}, 3)
    assert set(names["cell"]) == {"A", "B", "C"}
    ab = edges.set_index(["u", "v"]).loc[("A", "B")]
    assert ab["m"] == 2
    assert not ab["kept"]
    assert np.isnan(ab["B_e_um"])
    assert ab["mean_len_um"] == 2


@pytest.mark.parametrize(("axes", "expected"), [
    (np.eye(3), [3, 2, 1]),
    ([[0, -1, 0], [1, 0, 0], [0, 0, 1]], [2, 3, 1]),
    (np.array([[1, -1, 0], [1, 1, 0], [0, 0, np.sqrt(2)]]) / np.sqrt(2),
     [2.5495098, 2.5495098, 1]),
    ([[0, 0, 1], [1, 0, 0], [0, 1, 0]], [1, 3, 2]),
])
def test_axis_half_widths_and_principal_endpoints(axes, expected):
    t0 = {"axes_body": axes, "semi_axes_um": [3, 2, 1], "center_body_um": [0, 0, 0]}
    np.testing.assert_allclose(facts().axis_half_widths(t0), expected)
    endpoints = (np.asarray(axes) * t0["semi_axes_um"]).T
    np.testing.assert_allclose(envelope_normalized_radius(endpoints, t0), np.ones(3))


def test_oob_stats_counts_only_strict_excess():
    m = facts()
    radius = m.normalized_radius([[0, 0, 0], [3, 0, 0], [0, 1.5, 0], [1, 0, 0]], [2, 1, 1])
    np.testing.assert_array_equal(radius, [0, 1.5, 1.5, 0.5])
    assert m.oob_stats(radius) == {"n_out": 2, "frac_out": 0.5, "mean_excess": 0.25, "r_max": 1.5}
    assert m.oob_stats([1.0])["n_out"] == 0


def test_voronoi_reserves_zero_for_outside_and_counts_empty_sites():
    m = facts()
    grid = m.body_grid([-4, -2, -2], [4, 2, 2], 0.5)
    sites = np.array([[-2, 0, 0], [2, 0, 0], [0, 50, 0]])
    assert m.voronoi_pairs(grid, np.ones(grid.shape[:-1], dtype=bool), sites) == ({(1, 2)}, 1)
    assert m.voronoi_pairs(grid, np.abs(grid[..., 0]) >= 1, sites) == (set(), 1)


def test_body_grid_keeps_global_grid_phase():
    grid = facts().body_grid([-0.6, 0, 0], [0.6, 0, 0], 0.5)
    assert grid.shape == (3, 1, 1, 3)
    np.testing.assert_array_equal(grid[:, 0, 0, 0], [-0.5, 0, 0.5])


@pytest.mark.parametrize(("other_outcomes", "support", "yes"), [
    (["same_yes"] * 8, 8, 8), (["gain"] * 7 + ["undecidable"], 7, 7), (["same_no"] * 8, 8, 0),
])
def test_reference_flags_count_only_other_embryos_with_decided_outcomes(other_outcomes, support, yes):
    m = facts()
    rows = pd.DataFrame({
        "embryo": list(range(9)), "mother": "M", "j": "J", "post_window": "A",
        "pre_state": "yes", "outcome": ["same_no", *other_outcomes],
    })
    for heldout_outcome in ("same_no", "gain", "undecidable"):
        rows.at[0, "outcome"] = heldout_outcome
        result = m.reference_flags(rows).iloc[0]
        assert (result["ref_support"], result["ref_yes"], result["j_in_ref"]) == (support, yes, yes >= 8)


@pytest.mark.parametrize("extreme", [1000, 0.001])
def test_nested_widths_exclude_both_embryos(extreme):
    widths = {str(width): [width, width, width] for width in range(1, 16)}
    widths.update(f=[extreme] * 3, g=[extreme] * 3)
    np.testing.assert_array_equal(facts().median_widths(widths, {"f", "g"}), [8, 8, 8])


def test_cli_accepts_only_formal_or_prescribed_development_arguments():
    m = runner()
    assert m.parse_args([]) == (Path("runs/eval_facts"), False)
    assert m.parse_args(DEV_ARGS) == (Path("runs/eval_facts_dev"), True)
    for argv in (["--help"], ["--embryo", "Sample04"], ["--out", "somewhere"], DEV_ARGS[:-1] + ["31"]):
        with pytest.raises(SystemExit) as exc:
            m.parse_args(argv)
        assert exc.value.code != 0


@pytest.mark.parametrize(("directory", "args"), [("eval_facts", []), ("eval_facts_dev", DEV_ARGS)])
def test_cli_refuses_existing_empty_output_directory(tmp_path, directory, args):
    runner()
    out = tmp_path / "runs" / directory
    out.mkdir(parents=True)
    proc = subprocess.run(
        [sys.executable, ROOT / "scripts/run_eval_facts.py", *args],
        cwd=tmp_path, capture_output=True, text=True,
    )
    assert proc.returncode != 0
    assert "输出目录已存在" in proc.stderr
    assert list(out.iterdir()) == []


def test_divisions_keep_early_missing_frames_and_divisions_without_neighbors():
    m = runner()
    cells = {1: ["M"], 2: ["D1", "D2", "P"], 3: ["D1", "D2", "P"]}
    cells.update({frame: ["D1", "D2", "P1", "P2"] for frame in range(4, 8)})
    # The second division has D1/D2 missing only in the first A follow-up frame.
    cells[5] = ["P1", "P2"]
    events = pd.DataFrame([
        {"mother": "M", "daughter_1": "D1", "daughter_2": "D2", "birth_frame": 2},
        {"mother": "P", "daughter_1": "P1", "daughter_2": "P2", "birth_frame": 4},
    ])
    accessed = []

    def lookup(frame):
        accessed.append(frame)
        names = set(cells[frame])
        return Coverage({"pass_10": True, "excluded_fg_frac": 0}, names, dict.fromkeys(names), {}), set()

    divisions, event_rows = m.division_rows(
        "E", {f: set(names) for f, names in cells.items()}, events, set(cells), lookup, {}, 1, 7
    )
    assert 0 not in accessed
    early = [row for row in divisions if row["birth_frame"] == 2]
    assert [row["post_window"] for row in early] == ["A", "B"]
    assert all(row["division_fail_reason"] == "pre_before_first_frame" for row in early)
    assert all(not row["frames_exist"] and np.isnan(row["n_j_union"]) for row in early)
    assert all(row["mother_seg_in_post"] is False and np.isnan(row["daughter_seg_in_pre"]) for row in early)
    assert len(divisions) == 4
    assert all(row["n_j_L0"] == 0 for row in divisions)
    assert [row["n_j_gap"] for row in divisions if row["birth_frame"] == 4] == [0, 2]
    assert event_rows == []


def test_synthetic_csv_schemas_and_independent_reference_and_frame_groups(tmp_path):
    m = runner()
    events = [
        dict(embryo=f"E{i}", mother="M", j="J", birth_frame=4, stage="4–11",
             post_window=window, in_replay=i != 8, frames_pass10=True,
             passed_L1=True, outcome="gain" if window == "A" else "same_no")
        for i in range(9) for window in ("A", "B")
    ]
    divisions = [
        dict(embryo=e["embryo"], mother="M", birth_frame=4, stage="4–11", post_window=e["post_window"],
             in_replay=e["in_replay"], frames_pass10=True, n_j_gap=0)
        for e in events
    ]
    divisions.append(dict(embryo="E0", mother="other", birth_frame=6, stage="4–11",
                          post_window="B", in_replay=False, frames_pass10=False, n_j_gap=0))
    table1 = m.event_tables(divisions, events, [f"E{i}" for i in range(9)], development=False)
    vf = pd.DataFrame([dict(
        embryo="E0", frame=9, stage="4–11", in_all_pass=True, in_formal_102=True,
        domain="own_ell", truth="stat_pos", status="ok", n_true=1, f1=0.5,
    )])
    vs = m.summarize_voronoi(vf.reindex(columns=m.SCHEMAS["voronoi_frames"]), development=False)
    tables = {**table1, "voronoi_frames": vf, "voronoi_by_stage": vs}
    m.write_tables(tmp_path, tables)
    expected = {
        "events": "embryo mother j birth_frame stage post_window in_replay frames_pass10 passed_L1 fail_reasons first_fail pre_state post_state n_yes_with_conflict outcome ref_support ref_yes j_in_ref ref_support_replay ref_yes_replay j_in_ref_replay",
        "divisions": "embryo mother daughter_1 daughter_2 birth_frame stage post_window frames_exist division_fail_reason frames_pass10 in_replay replay_fail nuclei_ok n_j_union n_j_gap mother_seg_in_post daughter_seg_in_pre max_excluded_fg_frac "
                     + " ".join(f"n_j_{item}{suffix}" for suffix in ("", "_ref_all", "_ref_replay") for item in
                                ("L0", "L1", "decided", "gain", "loss", "same_yes", "same_no", "undecidable", "unstable", "not_observable")),
        "events_by_embryo": "embryo stage post_window range scope n_divisions n_frames_pass10 n_local_decidable n_both n_changed n_j_gain n_j_loss n_j_same_yes n_j_same_no n_j_undecidable n_j_unstable n_j_not_observable",
        "events_by_stage": "stage post_window range scope n_divisions n_frames_pass10 n_local_decidable n_both n_changed n_j_gain n_j_loss n_j_same_yes n_j_same_no n_j_undecidable n_j_unstable n_j_not_observable n_local_min n_local_median n_local_max n_embryos_gain_and_loss n_embryos_gain_or_loss",
        "position_frames": "embryo init_frame end_frame stage frame n_nuc t_min",
        "position_folds": "fold m_min stage n_names n_edges_knn n_edges_kept n_isolated n_edges_eval B_train_um B_eval_um Bcell_train_um Bcell_eval_um heldout_edge_cov heldout_name_cov heldout_extra_names train_n_nuc_min train_n_nuc_max name_jaccard_median n_train_same_set reason",
        "position_edges": "fold m_min stage u v m kept in_heldout B_e_um mean_len_um",
        "voronoi_frames": "embryo frame stage n_nuc n_common in_all_pass in_formal_102 domain truth status reason precision recall f1 jaccard n_true n_pred n_shared n_empty_sites n_sites_outside n_points seconds",
        "voronoi_by_stage": "frame_set stage domain truth n_embryos n_frames n_skipped n_empty_truth precision_q25 precision_median precision_q75 recall_q25 recall_median recall_q75 f1_q25 f1_median f1_q75 jaccard_q25 jaccard_median jaccard_q75",
        "ellipsoid_widths": "embryo w_ap w_lr w_dv fold_w_ap fold_w_lr fold_w_dv init_frame first4_frame init_minus_first4 init4_centroid_offset_um",
        "oob_frames": "embryo frame stage in_replay n_nuc ref n_out frac_out mean_excess r_max",
        "oob_by_stage": "stage ref n_embryos " + " ".join(
            f"{metric}_median {metric}_max n_embryos_{metric}_nonzero"
            for metric in ("n_out", "frac_out", "mean_excess", "r_max")
        ),
        "oob_nested": "fold stage n_valid n_missing max_frac_out median_frac_out max_mean_excess median_mean_excess",
    }
    assert {path.stem for path in tmp_path.glob("*.csv")} == set(expected)
    for name, cols in expected.items():
        assert pd.read_csv(tmp_path / f"{name}.csv").columns.tolist() == cols.split()

    e0 = pd.read_csv(tmp_path / "events_by_embryo.csv").query(
        "embryo == 'E0' and stage == '4–11' and scope == 'ref'"
    ).set_index(["range", "post_window"])
    assert e0.at[("all", "A"), "n_j_gain"] == 1
    assert e0.at[("replay", "A"), "n_j_gain"] == 0
    assert e0.at[("all", "B"), "n_j_gain"] == 0
    assert e0.at[("all", "B"), "n_divisions"] == 2
    assert e0.at[("replay_both", "B"), "n_divisions"] == 1
    both_sets = pd.read_csv(tmp_path / "voronoi_by_stage.csv").query("n_frames > 0")
    assert dict(zip(both_sets["frame_set"], both_sets["n_frames"])) == {"all_pass": 1, "formal_102": 1}
