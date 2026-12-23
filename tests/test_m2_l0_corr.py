from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy.linalg import block_diag
from scipy.spatial.distance import cdist

from embryo4d.baselines.base import B2TestInputs, SAMPLE_COLUMNS, TrainTables
from embryo4d.baselines.l0 import resolve_phase
from embryo4d.baselines.l0_causal import L0CausalGenerator
from embryo4d.eval.constants import STAGES_MIN
from embryo4d.events.lineage import parse_cell_name

XYZ = ["ap", "lr", "dv"]
KNOWN = ("ABa", "ABp")
SEEDS = [11, 22, 33, 44]
LARGE_M = 20_000


def _module():
    # Import inside the tests so every behavior reaches its red check.
    from embryo4d.baselines import l0_corr

    return l0_corr


def _lifespan(cell, birth=-4.0, division=36.0):
    info = parse_cell_name(cell)
    return {
        "birth_t_min": birth, "div_t_min": division,
        "founder": info.founder, "generation": info.generation,
    }


def _training_tables():
    trajectories, cells, events = [], [], []
    last_frames = {}
    rng = np.random.default_rng(321)
    for index in range(9):
        embryo = f"Train{index}"
        last_frames[embryo] = 45
        roster = KNOWN if index < 2 else KNOWN[:1]
        for cell in roster:
            cells.append({
                "embryo": embryo, "cell": cell, **_lifespan(cell),
                "birth_frame": 1, "end_frame": 40, "end_reason": "divided", "cycle_min": 40.0,
            })
            shift = rng.normal(size=3)
            sign = 1 if cell == "ABa" else -1
            for time in range(-4, 36):
                xyz = sign * np.array([2.0 + time / 10, time / 8, 1.0]) + shift + rng.normal(0, 0.2, 3)
                trajectories.append({
                    "embryo": embryo, "cell": cell, "frame": time + 5, "t_min": float(time),
                    **dict(zip(XYZ, xyz, strict=True)),
                })
            events.append({
                "embryo": embryo, "mother": cell, "birth_frame": 41,
                "late_unconfirmed_2f": False, "daughter_1": cell + "a", "daughter_2": cell + "p",
                **dict.fromkeys(["mother_end_ap", "mother_end_lr", "mother_end_dv",
                                 "d1_birth_ap", "d1_birth_lr", "d1_birth_dv",
                                 "d2_birth_ap", "d2_birth_lr", "d2_birth_dv"], 0.0),
            })
    return TrainTables(pd.DataFrame(trajectories), pd.DataFrame(cells), pd.DataFrame(events), last_frames, 1.0)


def _inputs(schedule=None):
    if schedule is None:
        schedule = ((20, 21, 20.6, ("ABp", "D", "ABa")), (30, 31, 30.0, ("D", "ABa", "ABp")))
    return B2TestInputs(
        embryo="HeldOut", t0_state={cell: np.zeros(3) for cell in KNOWN},
        eval_schedule=schedule, lineage_events=(),
        cell_lifespans={**{cell: _lifespan(cell, -99.0, 22.0) for cell in KNOWN},
                        "D": _lifespan("D", 10.0, 26.0)},
    )


def _fit(gen, tables):
    gen.fit(tables, {}, "B2", "centered")
    return gen


def _corr(tables, structure, share=0.0, *, inflate=False, audit=None):
    shares = dict.fromkeys(STAGES_MIN, share) if np.isscalar(share) else {
        **dict.fromkeys(STAGES_MIN, 0.0), **share,
    }
    return _fit(_module().L0CorrGenerator(
        structure, inflate=inflate, audit=audit,
        fixed_params={"share": shares, "ell": 16.0 if structure == "kernel" else None},
    ), tables)


@pytest.fixture(scope="module")
def train():
    return _training_tables()


def _assert_bits(actual, expected):
    pd.testing.assert_frame_equal(actual, expected, check_exact=True)
    assert np.array_equal(actual[XYZ].to_numpy().view(np.uint64), expected[XYZ].to_numpy().view(np.uint64))


def _lookup(gen, inputs, time, cell):
    ls = inputs.cell_lifespans[cell]
    birth = gen.t0_birth.get(cell, 0.0) if cell in inputs.t0_state else ls["birth_t_min"]
    phase = resolve_phase(
        time, birth, np.nan, cell, ls["founder"], ls["generation"],
        gen.cell_km, gen.fg_km, gen.cell_obs_dur, gen.gen_obs_dur, gen.dt_min,
    )
    return gen._lookup_mu_chol_at_phi(cell, phase, ls["founder"], ls["generation"])


def _positions(samples, time, cell):
    return samples.loc[(samples.t_min == time) & (samples.cell_key == cell), XYZ].to_numpy()


def _latent(samples, gen, inputs, time, cell):
    mu, chol = _lookup(gen, inputs, time, cell)
    return np.linalg.solve(chol, (_positions(samples, time, cell) - mu).T).T


def _cross_moment(left, right):
    return float(np.mean(left * right))


def _set_geometry(gen, *, coincident=False):
    # At the first query the directions are opposite. Later the first direction
    # turns through a known angle determined by interpolation on the phase grid.
    phase = np.linspace(0.0, 1.0, 11)
    first = np.column_stack((4 + phase, 12 * (phase - 0.615), np.ones(11)))
    gen.cell_mu["ABa"] = first
    gen.cell_mu["ABp"] = first.copy() if coincident else -first
    gen.cell_chol["ABa"] = np.repeat([[[1.5, 0., 0.], [0.2, 0.8, 0.], [0.1, -0.3, 2.]]], 11, axis=0)
    gen.cell_chol["ABp"] = np.repeat([[[0.6, 0., 0.], [0.5, 1.7, 0.], [0., 0.3, 0.9]]], 11, axis=0)


def _large_sample(gen, inputs):
    return gen.sample(inputs, LARGE_M, list(range(30_000, 30_000 + LARGE_M)))


def test_lk1_none_is_bitwise_causal(train):
    inputs = _inputs()
    audit, causal_audit = [], []
    corr = _corr(train, "none", audit=audit)
    causal = _fit(L0CausalGenerator(audit=causal_audit), train)
    actual = corr.sample(inputs, len(SEEDS), SEEDS)
    expected = causal.sample(inputs, len(SEEDS), SEEDS)
    _assert_bits(actual, expected)
    assert tuple(actual.columns) == SAMPLE_COLUMNS
    assert actual.dtypes.astype(str).tolist() == ["int64", str(expected.cell_key.dtype), *["float64"] * 4]
    assert list(actual[["sample_id", "cell_key", "t_min"]].itertuples(index=False, name=None)) == [
        (m, cell, time) for m in range(len(SEEDS)) for _, _, time, roster in inputs.eval_schedule for cell in roster
    ]
    assert [entry["event"] for entry in audit] == ["fit", "corr_fit", "sample"]
    assert audit[0] == causal_audit[0] and audit[-1] == causal_audit[-1]


@pytest.mark.parametrize("structure", ["kernel", "linear"])
def test_lk2_zero_share_is_bitwise_causal(train, structure):
    inputs = _inputs()
    actual = _corr(train, structure).sample(inputs, len(SEEDS), SEEDS)
    expected = _fit(L0CausalGenerator(), train).sample(inputs, len(SEEDS), SEEDS)
    _assert_bits(actual, expected)


def test_lk3_zero_query_and_unseen_preserve_epsilon(train):
    inputs = _inputs()
    actual = _corr(train, "kernel", {30: 0.5}).sample(inputs, len(SEEDS), SEEDS)
    expected = _fit(L0CausalGenerator(), train).sample(inputs, len(SEEDS), SEEDS)
    same = (actual.t_min == 20.6) | (actual.cell_key == "D")
    _assert_bits(actual.loc[same], expected.loc[same])
    assert not np.any(np.all(actual.loc[~same, XYZ].to_numpy() == expected.loc[~same, XYZ].to_numpy(), axis=1))


def test_lk3b_all_unseen_kernel_is_bitwise_causal(train, monkeypatch):
    inputs = _inputs(((20, 21, 20.6, ("D",)), (30, 31, 30., ("D",))))
    corr = _corr(train, "kernel", 0.5)
    expected = _fit(L0CausalGenerator(), train).sample(inputs, len(SEEDS), SEEDS)

    def no_factor(*args, **kwargs):
        pytest.fail("the all-unseen query must not build a kernel factor")

    monkeypatch.setattr(np.linalg, "cholesky", no_factor)
    _assert_bits(corr.sample(inputs, len(SEEDS), SEEDS), expected)


def _stage_case():
    return _inputs(((20, 21, 20.6, KNOWN), (None, 25, 25.0, KNOWN), (30, 31, 30.0, KNOWN)))


def test_lk4_only_unlabelled_queries_interpolate(train):
    inputs = _stage_case()
    gen = _corr(train, "kernel", {20: 0.0, 30: 0.8})
    causal = _fit(L0CausalGenerator(), train)
    _set_geometry(gen)
    _set_geometry(causal)
    scores = _large_sample(gen, inputs)
    control = _large_sample(causal, inputs)
    _assert_bits(scores.loc[scores.t_min == 20.6], control.loc[control.t_min == 20.6])
    distance = np.linalg.norm(gen.cell_mu["ABa"][5] - gen.cell_mu["ABp"][5])
    z = [_latent(scores, gen, inputs, 25.0, cell) for cell in KNOWN]
    assert _cross_moment(*z) == pytest.approx(0.4 * np.exp(-distance / 16) / (1 + 1e-10), abs=0.05)


@pytest.mark.parametrize("structure", ["kernel", "linear"])
def test_lk5_marginal_mean_and_covariance_at_each_query(train, structure):
    inputs = _inputs()
    gen = _corr(train, structure, 0.6)
    _set_geometry(gen)
    samples = _large_sample(gen, inputs)
    for _, _, time, _ in inputs.eval_schedule:
        for cell in KNOWN:
            values = _positions(samples, time, cell)
            mu, chol = _lookup(gen, inputs, time, cell)
            target = chol @ chol.T
            assert np.all(np.abs(values.mean(axis=0) - mu) < 4 * np.sqrt(target.diagonal() / LARGE_M))
            assert np.linalg.norm(np.cov(values.T) - target) / np.linalg.norm(target) < 0.06


@pytest.mark.parametrize("structure", ["kernel", "linear"])
def test_lk6_injected_cross_moments(train, structure):
    inputs = _inputs(((20, 21, 20.6, KNOWN),))
    gen = _corr(train, structure, 0.6)
    _set_geometry(gen)
    samples = _large_sample(gen, inputs)
    z = [_latent(samples, gen, inputs, 20.6, cell) for cell in KNOWN]
    if structure == "kernel":
        distance = np.linalg.norm(gen.cell_mu["ABa"][5] - gen.cell_mu["ABp"][5])
        expected = 0.6 * np.exp(-distance / 16) / (1 + 1e-10)
    else:
        mu = [_lookup(gen, inputs, 20.6, cell)[0] for cell in KNOWN]
        expected = 0.6 * np.dot(*mu) / np.prod([np.linalg.norm(x) for x in mu])
        assert expected < -0.59
        control = _fit(L0CausalGenerator(), train)
        _set_geometry(control)
        epsilon = _latent(_large_sample(control, inputs), control, inputs, 20.6, "ABa")
        field = (z[0] - np.sqrt(0.4) * epsilon) / np.sqrt(0.6)
        np.testing.assert_allclose(np.var(field, axis=0, ddof=1), 1.0, rtol=0, atol=0.04)
    assert _cross_moment(*z) == pytest.approx(expected, abs=0.03)


@pytest.mark.parametrize("structure", ["kernel", "linear"])
def test_lk6b_shared_draw_is_reused_across_queries(train, structure):
    inputs = _inputs(((20, 21, 20.6, KNOWN), (30, 31, 30.0, KNOWN)))
    gen = _corr(train, structure, 0.5 if structure == "kernel" else {20: 0.4, 30: 0.8})
    _set_geometry(gen)
    samples = _large_sample(gen, inputs)
    a, b = (_latent(samples, gen, inputs, time, "ABa") for time in (20.6, 30.0))
    if structure == "kernel":
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-9)
        for axis in range(3):
            assert np.corrcoef(a[:, axis], b[:, axis])[0, 1] == pytest.approx(1, abs=1e-9)
    else:
        mu = [_lookup(gen, inputs, time, "ABa")[0] for time in (20.6, 30.0)]
        cosine = np.dot(*mu) / np.prod([np.linalg.norm(x) for x in mu])
        assert cosine < 0.9
        expected = np.sqrt(0.6 * 0.2) + np.sqrt(0.4 * 0.8) * cosine
        assert _cross_moment(a, b) == pytest.approx(expected, abs=0.03)


def test_lk7_coincident_reference_points_share_unit_variance(train):
    inputs = _inputs(((20, 21, 20.6, KNOWN),))
    gen = _corr(train, "kernel", 0.5)
    control = _fit(L0CausalGenerator(), train)
    for model in (gen, control):
        _set_geometry(model, coincident=True)
    actual, independent = (_large_sample(model, inputs) for model in (gen, control))
    field = []
    for cell in KNOWN:
        z = _latent(actual, gen, inputs, 20.6, cell)
        epsilon = _latent(independent, control, inputs, 20.6, cell)
        u = (z - np.sqrt(0.5) * epsilon) / np.sqrt(0.5)
        np.testing.assert_allclose(np.var(u, axis=0, ddof=1), 1.0, rtol=0, atol=0.04)
        field.append(u)
    assert np.corrcoef(field[0].ravel(), field[1].ravel())[0, 1] > 0.999


def test_lk8_inflation_uses_cell_count_and_preserves_unseen(train):
    inputs = _inputs()
    corr = _corr(train, "none", inflate=True)
    causal = _fit(L0CausalGenerator(), train)
    assert [corr.cell_n[c] for c in KNOWN] == [9, 2] and "D" not in corr.cell_n
    actual, control = (model.sample(inputs, len(SEEDS), SEEDS) for model in (corr, causal))
    for _, _, time, _ in inputs.eval_schedule:
        for cell, n in zip(KNOWN, (9, 2), strict=True):
            mu, _ = _lookup(causal, inputs, time, cell)
            np.testing.assert_allclose(
                _positions(actual, time, cell) - mu,
                np.sqrt(1 + 1 / n) * (_positions(control, time, cell) - mu), rtol=1e-12, atol=0,
            )
    _assert_bits(actual.loc[actual.cell_key == "D"], control.loc[control.cell_key == "D"])


def _synthetic_training(structure, targets, n_embryos=180, weak_stage=None):
    rng = np.random.default_rng(8872)
    cells = [f"Cell{i:02d}" for i in range(20)]
    index = {cell: i for i, cell in enumerate(cells)}
    positions = rng.uniform(-19, 19, size=(20, 3))
    chols = np.tril(rng.uniform(-0.35, 0.35, size=(20, 3, 3)), k=-1)
    chols[:, range(3), range(3)] = rng.uniform(0.5, 2.0, size=(20, 3))
    gen = SimpleNamespace(
        cell_mu={cell: np.repeat(positions[i][None, :], 11, axis=0) for cell, i in index.items()},
        cell_chol={cell: np.repeat(chols[i][None, :, :], 11, axis=0) for cell, i in index.items()},
        t0_birth={}, cell_km={}, fg_km={}, cell_obs_dur={}, gen_obs_dur={},
        dt_min=1.0, n_unseen_fallbacks=0,
        _lookup_mu_chol_at_phi=lambda cell, *_: (positions[index[cell]], chols[index[cell]]),
    )
    kernel = np.exp(-cdist(positions, positions) / 16)
    if structure == "kernel":
        shared = (kernel + 1e-10 * np.eye(20)) / (1 + 1e-10)
    else:
        directions = positions / np.linalg.norm(positions, axis=1, keepdims=True)
        shared = directions @ directions.T
    rows, metadata = [], []
    for e in range(n_embryos):
        embryo = f"Synthetic{e:03d}"
        for cell in cells:
            metadata.append({"embryo": embryo, "cell": cell, "birth_t_min": 0.0, "div_t_min": 99.0,
                             "founder": "AB", "generation": 3})
        for frame, stage in enumerate((0, *STAGES_MIN)):
            if stage in targets and (stage != weak_stage or e > 0):
                count = 14 + e % 7
                roster = np.sort(rng.choice(20, count, replace=False))
                cov = (1 - targets[stage]) * np.eye(count) + targets[stage] * shared[np.ix_(roster, roster)]
                z = np.linalg.cholesky(cov) @ rng.standard_normal((count, 3))
            else:
                roster = np.array([0, 1])
                z = rng.standard_normal((2, 3))
            observed = positions[roster] + (chols[roster] @ z[..., None])[..., 0]
            for i, xyz in zip(roster, observed, strict=True):
                rows.append({"embryo": embryo, "cell": cells[i], "frame": frame,
                             "t_min": float(stage), **dict(zip(XYZ, xyz, strict=True))})
    return gen, TrainTables(pd.DataFrame(rows), pd.DataFrame(metadata), pd.DataFrame(columns=["embryo"]), {}, 1.0)


def test_lk9_fit_recovers_synthetic_kernel():
    corr = _module()
    targets = {20: 0.0, 80: 0.3, 150: 0.7}
    gen, tables = _synthetic_training("kernel", targets)
    params, diag = corr.estimate_corr_params(gen, tables, "kernel")
    assert params["ell"] == 16
    assert [params["share"][s] for s in targets] == pytest.approx(list(targets.values()), abs=0.10)
    assert set(params["share"]) == set(STAGES_MIN)
    assert all(diag["n_units_by_stage"][s] == 180 for s in targets)


def _explicit_moments(chols, covariance):
    n = len(chols)
    d = block_diag(*chols)
    h = np.eye(n) - np.ones((n, n)) / n
    t = np.linalg.solve(d, np.kron(h, np.eye(3)) @ d)
    sigma = t @ np.kron(covariance, np.eye(3)) @ t.T
    return np.einsum("iaja->ij", sigma.reshape(n, 3, n, 3)) / 3


def test_lk9b_projected_blocks_and_stage_scales_match_explicit_t():
    corr = _module()
    rng = np.random.default_rng(120)
    share = 0.37
    empirical, models, expected_empirical, expected_models = [], [], [], []
    for n in (3, 5):
        chols = np.tril(rng.uniform(-0.4, 0.4, size=(n, 3, 3)), k=-1)
        chols[:, range(3), range(3)] = rng.uniform(0.6, 2.0, size=(n, 3))
        residuals = rng.normal(size=(n, 3)) * n
        directions = rng.normal(size=(n, 3))
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)
        endpoint = directions @ directions.T
        actual = (1 - share) * corr._project_moments(chols, np.eye(n)) + share * corr._project_moments(chols, endpoint)
        exact = _explicit_moments(chols, (1 - share) * np.eye(n) + share * endpoint)
        np.testing.assert_allclose(actual[0, 1], exact[0, 1], rtol=1e-10, atol=0)
        models.append(actual)
        expected_models.extend(exact.diagonal())
        empirical.append(corr._empirical_moments(chols, residuals))
        d = block_diag(*chols)
        centered = np.kron(np.eye(n) - np.ones((n, n)) / n, np.eye(3)) @ residuals.ravel()
        white = np.linalg.solve(d, centered).reshape(n, 3)
        expected_empirical.extend(np.sum(white**2, axis=1) / 3)
    assert corr._stage_scale(models) == pytest.approx(np.mean(expected_models), rel=1e-10, abs=0)
    assert corr._stage_scale(empirical) == pytest.approx(np.mean(expected_empirical), rel=1e-10, abs=0)


def test_lk10_fit_recovers_linear_and_counts_small_unit_before_skipping():
    corr = _module()
    gen, tables = _synthetic_training("linear", {30: 0.0, 100: 0.4, 160: 0.7}, weak_stage=160)
    params, diag = corr.estimate_corr_params(gen, tables, "linear")
    assert params["ell"] is None
    assert [params["share"][30], params["share"][100]] == pytest.approx([0.0, 0.4], abs=0.10)
    assert diag["n_units_by_stage"][160] == 179
    assert params["share"][160] == 0.0
    assert "12" in diag["zero_reason_by_stage"][160]


def test_lk11_whitened_moments_ignore_translation_but_detect_cell_shift():
    corr = _module()
    gen, tables = _synthetic_training("kernel", {80: 0.3}, n_embryos=2)
    source = tables.trajectories
    e = source.embryo == "Synthetic000"

    def units(traj):
        return corr._collect_stage_units(gen, replace(tables, trajectories=traj), "kernel")[80]

    translated = source.copy()
    translated.loc[e, XYZ] += np.array([7.25, -4.5, 2.125])
    original, shifted = units(source), units(translated)
    for a, b in zip(original, shifted, strict=True):
        np.testing.assert_allclose(a.empirical, b.empirical, rtol=0, atol=1e-12)
    assert corr._stage_scale([u.empirical for u in original]) == pytest.approx(
        corr._stage_scale([u.empirical for u in shifted]), rel=0, abs=1e-12,
    )

    moved = source.copy()
    one = moved.loc[e & (moved.t_min == 80)].sort_values("cell").index[0]
    moved.loc[one, "ap"] += 13.5
    changed = units(moved)
    for trajectory, actual in ((source, original[0]), (moved, changed[0])):
        frame = trajectory.loc[e & (trajectory.t_min == 80)].sort_values("cell")
        means = np.array([gen.cell_mu[c][5] for c in frame.cell])
        residual = frame[XYZ].to_numpy() - means
        residual -= residual.mean(axis=0)
        white = np.array([np.linalg.solve(gen.cell_chol[c][5], r) for c, r in zip(frame.cell, residual, strict=True)])
        expected = (white[0] @ white[1]) / 3
        assert actual.empirical[0, 1] == pytest.approx(expected, rel=0, abs=1e-12)
    assert abs(original[0].empirical[0, 1] - changed[0].empirical[0, 1]) > 1e-3


def test_lk11b_estimator_reads_only_supplied_tables(monkeypatch):
    from embryo4d.eval import harness_m2

    corr = _module()
    gen, tables = _synthetic_training("kernel", {80: 0.3}, n_embryos=2)
    copies = [frame.copy(deep=True) for frame in (tables.trajectories, tables.cells, tables.events)]

    def deny(*args, **kwargs):
        pytest.fail("the estimator must not read any external data")

    monkeypatch.setattr(harness_m2, "load_harness_data", deny)
    monkeypatch.setattr(corr, "load_harness_data", deny, raising=False)
    monkeypatch.setattr(pd, "read_csv", deny)
    corr.estimate_corr_params(gen, tables, "kernel")
    assert all(frame.equals(before) for frame, before in zip(
        (tables.trajectories, tables.cells, tables.events), copies, strict=True,
    ))
    assert gen.n_unseen_fallbacks == 0


def test_lk12_empty_pair_stage_has_zero_share_and_reason():
    corr = _module()
    gen, tables = _synthetic_training("kernel", {}, n_embryos=3)
    params, diag = corr.estimate_corr_params(gen, tables, "kernel")
    assert params == {"share": dict.fromkeys(STAGES_MIN, 0.0), "ell": 8.0}
    assert all(diag["zero_reason_by_stage"].values())
    assert list(diag["n_pairs_by_stage"].values()) == [0] * len(STAGES_MIN)
    assert list(diag["near_fit_by_stage"].values()) == [None] * len(STAGES_MIN)


def test_lk13_rejects_bad_structure_and_missing_stage(train):
    cls = _module().L0CorrGenerator
    with pytest.raises(ValueError, match="structure"):
        cls("bad")
    gen = cls("kernel", fixed_params={"share": dict.fromkeys(STAGES_MIN[:-1], 0.0), "ell": 16.0})
    with pytest.raises(ValueError, match="STAGES_MIN"):
        _fit(gen, train)


def _probe():
    from scripts import run_m2_l0_corr_probe

    return run_m2_l0_corr_probe


def test_lk4_report_uses_same_stage_labels(train):
    probe = _probe()
    gen = _corr(train, "kernel", {20: 0.0, 30: 0.8})
    _set_geometry(gen)
    inputs = _stage_case()
    edges = {frame: [KNOWN] for _, frame, _, _ in inputs.eval_schedule}
    stats = probe.injection_by_query(gen, inputs, edges, "kernel", gen.corr_params)
    distance = np.linalg.norm(gen.cell_mu["ABa"][5] - gen.cell_mu["ABp"][5])
    correlation = np.exp(-distance / 16) / (1 + 1e-10)
    assert stats[0]["mean_injected"] == 0.0
    assert stats[1]["mean_injected"] == pytest.approx(0.4 * correlation, abs=1e-14, rel=0)
    assert stats[2]["mean_injected"] == pytest.approx(0.8 * correlation, abs=1e-14, rel=0)


def test_lk14_paired_blocks_and_equal_stage_weights():
    probe = _probe()
    deltas = {2: {"A": -0.25, "B": -0.125, "C": 0.125}, 3: {"A": 0.25, "B": -0.25, "C": 0.0}}
    control_stages = {10: 0.25, 20: 0.5, 30: 0.75, 40: np.nan}
    arm_stages = {10: 0.125, 20: np.nan, 30: 0.875, 40: 0.875}
    rows = {}
    for block, by_embryo in deltas.items():
        rows[block] = [
            {"embryo": embryo, "generator": name, "p3_local_macro": score,
             "p3_local_by_stage": stages, "n_cells_by_stage": {10: 4, 20: 30, 30: 120, 40: 160},
             **dict.fromkeys(probe.METRICS[1:], 0.0)}
            for embryo, delta in by_embryo.items()
            for name, score, stages in (
                ("L0_causal", 0.5, control_stages), ("L0_corr", 0.5 + delta, arm_stages),
            )
        ]
    result = probe.summarize_arm(rows, "L0_corr")
    local = result["metrics"]["p3_local_macro"]
    assert local["by_embryo"] == {"A": 0.0, "B": -0.1875, "C": 0.0625}
    assert local["n_lower"] == 1
    assert local["mean"] == pytest.approx(-1 / 24, abs=1e-15, rel=0)
    assert local["by_block"] == pytest.approx({2: -1 / 12, 3: 0.0}, abs=1e-15, rel=0)
    assert result["windows"]["10-20"]["mean"] == -0.125
    assert result["windows"]["10-40"]["mean"] == 0.0


def test_lk15_frozen_decision_boundaries():
    probe = _probe()
    pass_values = [-0.01] * 9 + [-0.04] + [0.0] * 3

    def summarize(values, *, first=None, second=None, full=0.005, early=0.005):
        block_values = {
            block: {f"E{index:02d}": value for index, value in enumerate(data)}
            for block, data in ((2, values if first is None else first), (3, values if second is None else second))
        }
        return {
            "metrics": {
                "p3_local_macro": probe.paired_deltas(block_values),
                "p3_full_macro": {"mean": full},
            },
            "windows": {"10-40": {"mean": early}},
        }

    baseline = summarize(pass_values)
    local = baseline["metrics"]["p3_local_macro"]
    assert local["mean"] == -0.010 and local["n_lower"] == 10
    assert set(local["by_embryo"].values()) == {-0.01, -0.04, 0.0}
    assert probe.verdict(baseline) == "pass"
    low_count = summarize([-0.01] * 8 + [-0.05] + [0.0] * 4)
    assert low_count["metrics"]["p3_local_macro"]["mean"] == -0.010
    assert low_count["metrics"]["p3_local_macro"]["n_lower"] == 9
    nonnegative_block = summarize(pass_values, first=[2 * v for v in pass_values], second=[0.0] * 13)
    assert nonnegative_block["metrics"]["p3_local_macro"]["by_embryo"] == local["by_embryo"]
    for name, case in (
        ("count", low_count), ("block", nonnegative_block), ("full", summarize(pass_values, full=0.006)),
        ("early", summarize(pass_values, early=0.006),), ("fail boundary", summarize([-0.005] * 13)),
    ):
        assert probe.verdict(case) == "middle", name
    assert probe.verdict(summarize([-0.0049] * 13)) == "fail"
