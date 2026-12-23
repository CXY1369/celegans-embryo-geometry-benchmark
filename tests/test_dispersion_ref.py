import json
import math
from importlib import util
from itertools import combinations, product
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from embryo4d.audit.eval_facts import pairwise_half_mean
from embryo4d.manifest import sha256_file


ROOT = Path(__file__).resolve().parents[1]
LANDMARKS = ("early", "late")
NAMES = tuple("ABCDEFG")


@pytest.fixture
def terms():
    from embryo4d.audit import dispersion_ref

    return dispersion_ref


@pytest.mark.parametrize(
    ("vectors", "obs", "expected"),
    [([[0], [2], [4]], [1], (8 / 3, 5 / 3)),
     ([(0, 0, 0), (3, 4, 0), (0, 0, 12)], [0, 0, 0], (10, 17 / 3))],
)
def test_true_terms_hand_calculation(terms, vectors, obs, expected):
    assert terms.true_terms(np.array(vectors), np.array(obs)) == pytest.approx(expected)


def test_true_dispersion_is_twice_half_mean(terms):
    vectors = np.random.default_rng(41).normal(size=(12, 3))
    assert terms.true_terms(vectors, np.zeros(3))[0] == pytest.approx(2 * pairwise_half_mean(vectors))


def test_true_terms_requires_two_vectors(terms):
    with pytest.raises(ValueError):
        terms.true_terms(np.zeros((1, 3)), np.zeros(3))


def test_mean_terms_hand_calculation(terms):
    vectors = np.array([(0, 0, 0), (2, 0, 0)])
    assert terms.mean_terms(vectors, np.array([1, 3, 4])) == (0.0, 5.0)


def test_mean_terms_requires_one_vector(terms):
    with pytest.raises(ValueError):
        terms.mean_terms(np.empty((0, 3)), np.zeros(3))


@pytest.mark.parametrize(("a", "e"), [([0], [0]), ([1], [0]), ([], []), ([], [1]), ([1], [])])
def test_ratio_undefined(terms, a, e):
    assert math.isnan(terms.ratio(a, e))


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_ratio_rejects_nonfinite_terms(terms, bad):
    assert math.isnan(terms.ratio([1, bad], [2, 3]))
    assert math.isnan(terms.ratio([2, 3], [1, bad]))


@pytest.mark.parametrize(("a", "e"), [([1], [1e308, 1e308]), ([1e308], [1e-308])])
def test_ratio_rejects_aggregation_overflow(terms, a, e):
    assert math.isnan(terms.ratio(a, e))


@pytest.mark.parametrize("first_landmarks", [LANDMARKS, ("early",)])
def test_total_ratio_weights_folds_equally_before_dividing(terms, first_landmarks):
    table = pd.DataFrame(
        [("A", t, 1, 1) for t in first_landmarks] + [("B", t, 1, 3) for t in LANDMARKS],
        columns=["fold", "landmark", "a", "e"],
    )
    assert terms.total_ratio(table) == 0.5


def test_total_ratio_keeps_zero_error_group(terms):
    table = pd.DataFrame([("A", "early", 2, 0), ("B", "early", 2, 4)],
                         columns=["fold", "landmark", "a", "e"])
    assert terms.total_ratio(table) == 1.0
    assert math.isnan(terms.total_ratio(table.assign(e=0)))


@pytest.mark.parametrize("column", ["a", "e"])
@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_total_ratio_rejects_nonfinite_terms(terms, column, bad):
    table = pd.DataFrame([("A", "early", 1.0, 1.0), ("A", "late", 1.0, 1.0)],
                         columns=["fold", "landmark", "a", "e"])
    table.loc[1, column] = bad
    assert math.isnan(terms.total_ratio(table))


def test_total_ratio_rejects_empty_and_duplicate_keys(terms):
    table = pd.DataFrame([("A", "early", 1, 1)], columns=["fold", "landmark", "a", "e"])
    assert math.isnan(terms.total_ratio(table.iloc[:0]))
    assert math.isnan(terms.total_ratio(pd.concat([table, table], ignore_index=True)))


@pytest.mark.parametrize(
    ("negative", "true", "expected"),
    [(0, 0.5, "consistent"), (0, 0.49, "pause"), (0.5, 1, "pause"),
     (np.nan, 1, "pause"), (0, np.nan, "pause"), (0, np.inf, "pause"), (-np.inf, 1, "pause")],
)
def test_verdict(terms, negative, true, expected):
    assert terms.verdict(negative, true) == expected


@pytest.fixture
def runner():
    spec = util.spec_from_file_location("run_dispersion_ref", ROOT / "scripts/run_dispersion_ref.py")
    script = util.module_from_spec(spec)
    spec.loader.exec_module(script)
    return script


@pytest.fixture
def make_inputs(runner, tmp_path, monkeypatch):
    def make(*, pause=False):
        cfg = SimpleNamespace(repo_root=tmp_path, derived_dir=tmp_path / "derived",
                              runs_dir=tmp_path / "runs", embryos=tuple(reversed(NAMES)))
        transition = cfg.repo_root / "frozen"
        paths = {"trajectories": cfg.derived_dir / "nuclei.csv", "frames": transition / "frames.csv",
                 "edges": transition / "edges.csv", "scales": transition / "scales.csv"}
        cfg.derived_dir.mkdir()
        cfg.runs_dir.mkdir()
        transition.mkdir(parents=True)

        # Write the expected signed vectors independently from the coordinate rows.
        # Z-A always has six donors. Z-B excludes G, where Z is present but B is absent.
        za = {"early": dict(zip(NAMES, [2, 4, 6, 8, 10, 12, 14])),
              "late": dict(zip(NAMES, [7, 10, 13, 16, 19, 22, 25]))}
        zb = {"early": dict(zip(NAMES[:-1], [20, 24, 28, 32, 36, 40])),
              "late": dict(zip(NAMES[:-1], [16, 22, 28, 34, 40, 46]))}
        if pause:
            # Each fold uses its own edge, with held-out difference 10 and donor mean 10.
            signed = {t: {(f"Z{fold}", f"A{fold}"): dict(zip(
                [fold, *(name for name in NAMES if name != fold)], [10, 4, 6, 8, 12, 14, 16],
            )) for fold in NAMES} for t in LANDMARKS}
        else:
            signed = {t: {("Z", "A"): za[t], ("Z", "B"): zb[t]} for t in LANDMARKS}

        frames, nuclei, edges, scales, expected = [], [], [], [], {}
        for index, (fold, t) in enumerate(product(NAMES, LANDMARKS)):
            frame = 100 + 2 * index
            cells = {}
            for (u, v), by_name in signed[t].items():
                cells[u] = (90, 5, 7)
                if fold in by_name:
                    cells[v] = (90 - by_name[fold], 5, 7)
            frames.append((fold, 1, frame, frame + 1, t, frame, len(cells), index / 2))
            nuclei.extend((fold, frame, name, *point) for name, point in cells.items())
            nuclei.extend((fold, frame + 1, name, -point[0], *point[1:]) for name, point in cells.items())

            scored = [((f"Z{fold}", f"A{fold}"), signed[t][f"Z{fold}", f"A{fold}"])] if pause else [
                (edge, by_name) for edge, by_name in signed[t].items() if fold in by_name
            ]
            edge_scales = []
            for (u, v), by_name in scored:
                donors = tuple(name for name in by_name if name != fold)
                if pause:
                    # The only name out of order in by_name is the removed fold.
                    assert donors == tuple(sorted(donors))
                vectors = tuple((by_name[name], 0, 0) for name in donors)
                obs = (by_name[fold], 0, 0)
                expected[fold, t, u, v] = donors, vectors, obs
                distances = [math.dist(left, right) for left, right in combinations(vectors, 2)]
                half_mean = sum(distances) / (2 * len(distances))
                edge_scales.append(half_mean)
                edges.append((fold, 5, t, u, v, len(donors), True, True, half_mean, 0))
            scales.append((fold, 5, t, len(edge_scales), sum(edge_scales) / len(edge_scales)))

        edges.extend([("A", 8, "early", "junk", "junk8", 88, True, True, -1, 0),
                      ("A", 5, "early", "junk", "unkept", 0, False, True, -1, 0),
                      ("A", 5, "early", "junk", "unheld", 5, True, False, -1, 0)])
        scales.append(("A", 8, "early", 0, -1))
        pd.DataFrame(frames, columns="embryo init_frame f24 f50 landmark frame n_nuc t_min".split()).to_csv(
            paths["frames"], index=False)
        pd.DataFrame(nuclei, columns="embryo frame cell ap lr dv".split()).assign(unused="ignored").to_csv(
            paths["trajectories"], index=False)
        pd.DataFrame(edges, columns="fold m_min landmark u v m kept in_heldout B_e_um mean_len_um".split()).to_csv(
            paths["edges"], index=False)
        pd.DataFrame(scales, columns="fold m_min landmark n_edges_eval B_eval_um".split()).to_csv(
            paths["scales"], index=False)

        monkeypatch.setattr(runner, "load_config", lambda: cfg)
        monkeypatch.setattr(runner, "get_git_info", lambda _: {"commit": "fake", "dirty": True})
        monkeypatch.setattr(runner, "TRANSITION_DIR", Path("frozen"))
        monkeypatch.setattr(runner, "INPUT_FILENAMES", {key: path.name for key, path in paths.items()})
        monkeypatch.setattr(runner, "EXPECTED_SHA256", {key: sha256_file(path) for key, path in paths.items()})
        monkeypatch.setattr(runner, "EXPECTED_EMBRYOS", len(NAMES))
        monkeypatch.setattr(runner, "EXPECTED_FRAMES", len(frames))
        monkeypatch.setattr(runner, "EXPECTED_EDGES", len(expected))
        code_file = tmp_path / "fake.py"
        code_file.write_text("# fake code fixture\n", encoding="utf-8")
        monkeypatch.setattr(runner, "CODE_PATHS", (code_file.name,))
        return paths, cfg.runs_dir / "dispersion_ref", expected

    return make


def test_script_uses_signed_vectors_selected_frames_and_equal_edges(runner, make_inputs, monkeypatch):
    _, out, expected = make_inputs()
    seen = {}
    original = runner.edge_vectors

    def capture(coords, embryos, fold, landmark, u, v):
        donors, obs = original(coords, embryos, fold, landmark, u, v)
        key = fold, landmark, u, v
        assert key not in seen
        seen[key] = tuple(donors), tuple(map(tuple, donors.values())), tuple(obs)
        return donors, obs

    monkeypatch.setattr(runner, "edge_vectors", capture)
    with pytest.raises(SystemExit) as exit_info:
        runner.main([])
    assert exit_info.value.code == 0
    assert seen == expected
    names, vectors, obs = seen["A", "early", "Z", "B"]
    assert names == ("B", "C", "D", "E", "F")
    assert obs == (20, 0, 0)  # The equally populated decoy has the opposite sign.
    right = runner.true_terms(np.array(vectors), np.array(obs))[1]
    wrong = runner.true_terms(np.array(vectors), -np.array(obs))[1]
    assert right == 12
    assert wrong == 52

    by_fold = pd.read_csv(out / "by_fold.csv")
    summary = pd.read_csv(out / "summary.csv")
    assert by_fold.columns.tolist() == "ref fold landmark n_edges m_min_edge m_max_edge A_um E_um B_eval_um a e".split()
    assert summary.columns.tolist() == "ref scope key R n_valid".split()
    assert len(by_fold) == 4 * len(NAMES)
    assert len(summary) == 2 * (len(NAMES) + 3)
    assert not by_fold.duplicated(["ref", "fold", "landmark"]).any()
    assert not summary.duplicated(["ref", "scope", "key"]).any()
    for (fold, t), group in by_fold.groupby(["fold", "landmark"]):
        expected_edges = [values for key, values in expected.items() if key[:2] == (fold, t)]
        counts = [len(donors) for donors, _, _ in expected_edges]
        pair_means, true_errors, mean_errors = [], [], []
        for _, z, y in expected_edges:
            distances = [math.dist(left, right) for left, right in combinations(z, 2)]
            pair_means.append(sum(distances) / len(distances))
            true_errors.append(sum(math.dist(vector, y) for vector in z) / len(z))
            mean_errors.append(abs(sum(vector[0] for vector in z) / len(z) - y[0]))
        scale = sum(pair_means) / (2 * len(pair_means))
        for row in group.itertuples(index=False):
            a = 0 if row.ref == "mean_only" else 2 * scale
            errors = mean_errors if row.ref == "mean_only" else true_errors
            e = sum(errors) / len(errors)
            assert (row.n_edges, row.m_min_edge, row.m_max_edge) == (len(counts), min(counts), max(counts))
            assert (row.A_um, row.E_um, row.B_eval_um, row.a, row.e) == pytest.approx((a, e, scale, a / scale, e / scale))
    for row in summary.itertuples(index=False):
        group = by_fold.loc[by_fold.ref.eq(row.ref)]
        if row.scope == "embryo":
            group = group.loc[group.fold.eq(row.key)]
        elif row.scope == "landmark":
            group = group.loc[group.landmark.eq(row.key)]
        assert row.R == pytest.approx(sum(group.a) / sum(group.e))
        assert row.n_valid == len(group)
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["verdict"] == "consistent"
    assert manifest["threshold"] == 0.5
    assert "consistent" in (out / "summary.md").read_text(encoding="utf-8")


def assert_technical_failure(runner, out, reason, argv=()):
    with pytest.raises(SystemExit, match=reason) as exit_info:
        runner.main(argv)
    assert exit_info.value.code != 0
    assert not out.exists()
    assert not list(out.parent.glob(f"{out.name}.tmp-*"))


@pytest.mark.parametrize(
    ("source", "change", "reason"),
    [("frames", lambda df: df.iloc[:-1], "帧表.*缺键"),
     ("frames", lambda df: pd.concat([df, df.iloc[:1]]), "帧表.*重复键"),
     ("frames", lambda df: df.assign(n_nuc=df.n_nuc + 1), "n_nuc"),
     ("edges", lambda df: df.assign(B_e_um=df.B_e_um + 1), "B_e_um"),
     ("edges", lambda df: df.assign(m=df.m + 1), "支持数 m"),
     ("scales", lambda df: df.assign(B_eval_um=df.B_eval_um + 1), "B_eval_um"),
     ("scales", lambda df: df.assign(n_edges_eval=df.n_edges_eval + 1), "n_edges_eval")],
)
def test_script_rejects_structural_mismatch(runner, make_inputs, source, change, reason):
    paths, out, _ = make_inputs()
    path = paths[source]
    change(pd.read_csv(path)).to_csv(path, index=False)
    runner.EXPECTED_SHA256[source] = sha256_file(path)
    assert_technical_failure(runner, out, reason)


def test_script_rejects_failed_self_check(runner, make_inputs, monkeypatch):
    _, out, _ = make_inputs()
    original = runner.true_terms

    def inaccurate(vectors, obs):
        a, e = original(vectors, obs)
        return a + 0.01, e

    monkeypatch.setattr(runner, "true_terms", inaccurate)
    assert_technical_failure(runner, out, "a.*自检")


@pytest.mark.parametrize("source", ["trajectories", "frames", "edges", "scales"])
def test_script_rejects_each_wrong_hash(runner, make_inputs, source):
    paths, out, _ = make_inputs()
    runner.EXPECTED_SHA256[source] = "0" * 64
    assert_technical_failure(runner, out, f"SHA-256.*{paths[source].name}")


def test_script_checks_all_paths_before_hashing(runner, make_inputs, monkeypatch):
    paths, out, _ = make_inputs()
    paths["scales"].unlink()

    def unexpected_hash(_):
        pytest.fail("No file should be hashed when one of the four paths is missing")

    monkeypatch.setattr(runner, "sha256_file", unexpected_hash)
    assert_technical_failure(runner, out, "缺失.*scales.csv")


def test_script_rejects_args(runner, make_inputs):
    _, out, _ = make_inputs()
    assert_technical_failure(runner, out, "不接受参数", ["--anything"])


def test_script_preserves_existing_output(runner, make_inputs):
    _, out, _ = make_inputs()
    out.mkdir()
    sentinel = out / "sentinel.txt"
    sentinel.write_bytes(b"keep me\n")
    with pytest.raises(SystemExit, match="输出目录已存在") as exit_info:
        runner.main([])
    assert exit_info.value.code != 0
    assert list(out.iterdir()) == [sentinel]
    assert sentinel.read_bytes() == b"keep me\n"


def test_script_writes_complete_pause_with_zero_negative_denominator(runner, make_inputs):
    _, out, _ = make_inputs(pause=True)
    with pytest.raises(SystemExit) as exit_info:
        runner.main([])
    assert exit_info.value.code == 0
    assert {path.name for path in out.iterdir()} == {"by_fold.csv", "summary.csv", "summary.md", "manifest.json"}
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["verdict"] == "pause"
    by_fold = pd.read_csv(out / "by_fold.csv")
    assert by_fold.loc[by_fold.ref.eq("mean_only"), "e"].eq(0).all()
    summary = pd.read_csv(out / "summary.csv")
    negative = summary.loc[summary.ref.eq("mean_only")]
    assert negative.R.isna().all() and negative.n_valid.eq(0).all()
    assert "pause" in (out / "summary.md").read_text(encoding="utf-8")


def test_script_cleans_temp_output_when_second_write_fails(runner, make_inputs, monkeypatch):
    _, out, _ = make_inputs()
    original = pd.DataFrame.to_csv
    calls = []

    def fail_second(table, path, *args, **kwargs):
        calls.append(path)
        if len(calls) == 2:
            assert calls[0].is_file()
            assert not out.exists()
            raise OSError("simulated second write failure")
        return original(table, path, *args, **kwargs)

    monkeypatch.setattr(pd.DataFrame, "to_csv", fail_second)
    assert_technical_failure(runner, out, "simulated second write failure")
    assert [path.name for path in calls] == ["by_fold.csv", "summary.csv"]
