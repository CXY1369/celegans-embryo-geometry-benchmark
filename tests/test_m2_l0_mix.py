from dataclasses import replace
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy.spatial.distance import cdist

from embryo4d.baselines import l0_corr
from embryo4d.baselines.base import TrainTables
from embryo4d.baselines.l0_causal import L0CausalGenerator
from embryo4d.eval.constants import STAGES_MIN
from test_m2_l0_corr import (
    KNOWN,
    LARGE_M,
    SEEDS,
    XYZ,
    _assert_bits,
    _corr,
    _fit,
    _inputs,
    _large_sample,
    _latent,
    _lookup,
    _set_geometry,
    train,
)


def _mix_module():
    from embryo4d.baselines import l0_mix

    return l0_mix


def _probe():
    from scripts import run_m2_l0_mix_probe

    return run_m2_l0_mix_probe


def _shares(values=0.0):
    if np.isscalar(values):
        return dict.fromkeys(STAGES_MIN, values)
    return {**dict.fromkeys(STAGES_MIN, 0.0), **values}


def _mix(tables, alpha, beta, ell=16.0, mode="joint"):
    return _fit(_mix_module().L0MixGenerator(
        mode, fixed_params={"alpha": _shares(alpha), "beta": _shares(beta), "ell": ell},
    ), tables)


def _small_sample(gen, inputs):
    return gen.sample(inputs, len(SEEDS), SEEDS)


def _assert_endpoint(train, structure, values, mode="joint"):
    alpha, beta, ell = (values, 0.0, 16.0) if structure == "kernel" else (0.0, values, None)
    inputs = _inputs()
    gen = _mix(train, alpha, beta, ell, mode)
    actual = _small_sample(gen, inputs)
    _assert_bits(actual, _small_sample(_corr(train, structure, values), inputs))
    if any(_shares(values).values()):
        assert any(l0_corr.query_share(_shares(values), stage, time) > 0
                   for stage, _, time, _ in inputs.eval_schedule)
        causal = _small_sample(_fit(L0CausalGenerator(), train), inputs)
        assert not np.array_equal(actual[XYZ].to_numpy(), causal[XYZ].to_numpy())


@pytest.mark.parametrize("values", [0.0, {20: 0.3}, {30: 0.9}])
def test_mx1_kernel_endpoint(train, values):
    _assert_endpoint(train, "kernel", values)


@pytest.mark.parametrize("values", [0.0, {20: 0.3}, {30: 0.9}])
def test_mx2_linear_endpoint(train, values):
    _assert_endpoint(train, "linear", values)


def _synthetic_mix(alpha=0.34, beta=0.24, *, invalid_direction=False, weak_count=None):
    """Use paired opposite columns of a covariance factor for exact second moments."""
    rng = np.random.default_rng(731)
    n = 14
    names = [f"Cell{i:02d}" for i in range(n)]
    reference = rng.uniform(-12, 12, size=(n, 3))
    reference[:3] = [[5, 0, 0], [-5, 0, 0], [6, 2, 0]]
    means = reference.copy()
    if invalid_direction:
        means[0] = 0.0
    norms = np.linalg.norm(means, axis=1, keepdims=True)
    directions = np.divide(means, norms, out=np.zeros_like(means), where=norms != 0)
    distance = cdist(reference, reference)
    eye = np.eye(n)
    kernel = (np.exp(-distance / 16) + l0_corr.KERNEL_JITTER * eye) / (1 + l0_corr.KERNEL_JITTER)
    linear = directions @ directions.T
    np.fill_diagonal(linear, 1.0)
    root = np.linalg.cholesky((1 - alpha - beta) * eye + alpha * kernel + beta * linear)
    index = {cell: i for i, cell in enumerate(names)}
    gen = SimpleNamespace(
        cell_mu={cell: np.repeat(reference[i][None, :], 11, axis=0) for cell, i in index.items()},
        t0_birth={}, cell_km={}, fg_km={}, cell_obs_dur={}, gen_obs_dur={},
        dt_min=1.0, n_unseen_fallbacks=0,
        _lookup_mu_chol_at_phi=lambda cell, *_: (means[index[cell]], np.eye(3)),
    )
    rows, metadata = [], []
    for e in range(2 * n + (weak_count is not None)):
        embryo = f"Synthetic{e:03d}"
        roster = names + ["Unknown"]
        for cell in roster:
            metadata.append({"embryo": embryo, "cell": cell, "birth_t_min": 0.0,
                             "div_t_min": 250.0, "founder": "AB", "generation": 3})
        xyz = means.copy()
        if e < 2 * n:
            xyz[:, 0] += (-1) ** e * np.sqrt(3 * n) * root[:, e // 2]
        for frame, stage in enumerate((0, *STAGES_MIN)):
            if stage == 80 and e < 2 * n:
                active = names
            elif stage == 80 and weak_count:
                active = names[:weak_count]
            else:
                active = ["Unknown"]
            for cell in active:
                position = xyz[index[cell]] if cell in index else np.zeros(3)
                rows.append({"embryo": embryo, "cell": cell, "frame": frame,
                             "t_min": float(stage), **dict(zip(XYZ, position, strict=True))})
    return gen, TrainTables(pd.DataFrame(rows), pd.DataFrame(metadata),
                            pd.DataFrame(columns=["embryo"]), {}, 1.0)


def _array_bits(actual, expected):
    if expected is None:
        assert actual is None
        return
    assert (actual.shape, actual.dtype, actual.tobytes()) == (
        expected.shape, expected.dtype, expected.tobytes(),
    )


@pytest.mark.parametrize("invalid_direction", [True, False])
def test_mx3_collector_keeps_kernel_roster(invalid_direction):
    mix = _mix_module()
    gen, tables = _synthetic_mix(invalid_direction=invalid_direction)
    actual = mix._collect_mix_units(gen, tables)
    kernel = l0_corr._collect_stage_units(gen, tables, "kernel")
    for stage in STAGES_MIN:
        for unit, old in zip(actual[stage], kernel[stage], strict=True):
            for attr in ("chols", "distances", "empirical"):
                _array_bits(getattr(unit, attr), getattr(old, attr))
    if invalid_direction:
        for unit in actual[80]:
            assert unit.valid.dtype == bool
            assert unit.valid.tolist() == [False, *([True] * 13)]
            _array_bits(unit.directions[0], np.zeros(3))
    else:
        linear = l0_corr._collect_stage_units(gen, tables, "linear")
        for unit, old in zip(actual[80], linear[80], strict=True):
            assert unit.valid.all()
            _array_bits(unit.directions, old.directions)


@pytest.mark.parametrize("all_unseen", [False, True])
def test_mx4_without_effective_sharing_is_causal(train, all_unseen):
    inputs = _inputs(((20, 21, 20.6, ("D",)), (30, 31, 30.0, ("D",)))) if all_unseen else _inputs()
    value = 0.3 if all_unseen else 0.0
    _assert_bits(_small_sample(_mix(train, value, value), inputs),
                 _small_sample(_fit(L0CausalGenerator(deterministic_mean=False), train), inputs))


@pytest.fixture(scope="module")
def mixed_samples(train):
    alpha, beta = {20: 0.28, 30: 0.46}, {20: 0.50, 30: 0.38}
    gen = _mix(train, alpha, beta)
    _set_geometry(gen)
    inputs = _inputs()
    return gen, inputs, _large_sample(gen, inputs)


def test_mx5_shared_draws_reused_at_both_queries(mixed_samples):
    gen, inputs, samples = mixed_samples
    times = (20.6, 30.0)
    cell = "ABa"
    z1, z2 = (_latent(samples, gen, inputs, time, cell) for time in times)
    mu1, mu2 = (_lookup(gen, inputs, time, cell)[0] for time in times)
    cosine = (mu1 @ mu2) / (np.linalg.norm(mu1) * np.linalg.norm(mu2))
    assert 0.0 < cosine < 0.9
    a1, a2 = (gen.mix_params["alpha"][s] for s in (20, 30))
    b1, b2 = (gen.mix_params["beta"][s] for s in (20, 30))
    expected = np.sqrt((1 - a1 - b1) * (1 - a2 - b2)) + np.sqrt(a1 * a2) + np.sqrt(b1 * b2) * cosine
    assert np.mean(z1 * z2) == pytest.approx(expected, abs=0.03)


def test_mx6_every_query_has_unit_marginals(mixed_samples):
    gen, inputs, samples = mixed_samples
    for _, _, time, roster in inputs.eval_schedule:
        for cell in roster:
            z = _latent(samples, gen, inputs, time, cell)
            assert np.all(np.abs(z.mean(axis=0)) < 4 / np.sqrt(LARGE_M))
            assert np.linalg.norm(np.cov(z.T) - np.eye(3)) / np.sqrt(3) < 0.06


def test_mx7_full_cross_moment(mixed_samples):
    gen, inputs, samples = mixed_samples
    time = 20.6
    z1, z2 = (_latent(samples, gen, inputs, time, cell) for cell in KNOWN)
    distance = np.linalg.norm(gen.cell_mu["ABa"][5] - gen.cell_mu["ABp"][5])
    mu1, mu2 = (_lookup(gen, inputs, time, cell)[0] for cell in KNOWN)
    cosine = (mu1 @ mu2) / (np.linalg.norm(mu1) * np.linalg.norm(mu2))
    assert cosine < -0.99
    expected = 0.28 * np.exp(-distance / 16) / (1 + l0_corr.KERNEL_JITTER) + 0.50 * cosine
    np.testing.assert_allclose(z1.T @ z2 / len(z1), expected * np.eye(3), atol=0.03, rtol=0)


@pytest.mark.parametrize("alpha,beta", [(0.4, 0.5), (0.4, 0.5000000000001), (0.4, 0.55)])
def test_mx8_share_cap(train, alpha, beta):
    _mix_module()
    if alpha + beta > 0.90 + 1e-12:
        with pytest.raises(ValueError):
            _mix(train, alpha, beta)
    else:
        assert np.isfinite(_small_sample(_mix(train, alpha, beta), _inputs())[XYZ]).all().all()


def test_mx9_invalid_direction_uses_only_kernel(train, monkeypatch):
    mix = _mix_module()
    inputs = _inputs()
    mixed, kernel = _mix(train, 0.3, 0.4), _mix(train, 0.3, 0.0)
    for gen in (mixed, kernel):
        _set_geometry(gen)
        gen.cell_mu["ABa"][:] = 0.0
    actual, expected = (_small_sample(gen, inputs) for gen in (mixed, kernel))
    _assert_bits(actual.loc[actual.cell_key == "ABa"], expected.loc[expected.cell_key == "ABa"])
    assert not np.array_equal(actual.loc[actual.cell_key == "ABp", XYZ].to_numpy(),
                              expected.loc[expected.cell_key == "ABp", XYZ].to_numpy())

    gen, tables = _synthetic_mix(invalid_direction=True)
    calls = []

    def project(chols, covariance):
        calls.append(covariance.copy())
        return l0_corr._project_moments(chols, covariance)

    monkeypatch.setattr(mix, "_project_moments", project)
    mix.estimate_mix_params(gen, tables, _shares(0.3), 16.0, _shares(0.4), "joint")
    linear = [matrix for matrix in calls if matrix[1, 2] < 0.0]
    assert len(linear) == 28
    for matrix in linear:
        np.testing.assert_array_equal(matrix[0], np.eye(14)[0])
        np.testing.assert_array_equal(matrix[:, 0], np.eye(14)[:, 0])


@pytest.mark.parametrize("weak_count", [11, 0])
def test_mx10_one_weak_unit_forbids_beta_without_skipping(weak_count):
    mix = _mix_module()
    gen, tables = _synthetic_mix(0.46, 0.0, weak_count=weak_count)
    units = mix._collect_mix_units(gen, tables)[80]
    assert [int(unit.valid.sum()) for unit in units] == [14] * 28 + [weak_count]
    params, diag = mix.estimate_mix_params(gen, tables, _shares(), 16.0, _shares(), "joint")
    assert params["beta"][80] == 0.0
    assert params["alpha"][80] > 0
    assert diag["total_loss"] == diag["stages"][80]["loss"] > 0
    assert 80 in diag["beta_forced_zero"]
    assert 80 not in diag["skipped_stages"]


def test_mx11_recovers_independent_combination():
    mix = _mix_module()
    gen, tables = _synthetic_mix()
    units = mix._collect_mix_units(gen, tables)[80]
    assert (units[0].distances < 8).any() and (units[0].distances >= 8).any()
    assert units[0].directions[0] @ units[0].directions[1] == -1.0
    params, diag = mix.estimate_mix_params(gen, tables, _shares(), 16.0, _shares(), "joint")
    assert (params["alpha"][80], params["beta"][80]) == pytest.approx((0.34, 0.24), abs=0.02)
    assert diag["stages"][80]["neighbor_gap"] > 0


def test_mx12_joint_ties_sort_beta_then_alpha():
    assert _mix_module()._select_joint(
        [(0.06, 0.04), (0.10, 0.02), (0.02, 0.04), (0.08, 0.02), (0.0, 0.0)],
        [1.0, 1.0, 1.0, 1.0, 2.0],
    ) == (0.08, 0.02)


@pytest.mark.parametrize("linear_stage", [True, False])
def test_mx13_mix_preserves_kernel_without_linear_share(linear_stage):
    mix = _mix_module()
    gen, tables = _synthetic_mix()
    a, b = _shares({20: 0.3, 80: 0.52}), _shares({80: 0.48} if linear_stage else 0.0)
    params, diag = mix.estimate_mix_params(gen, tables, a, 16.0, b, "mix")
    assert params["alpha"][20] == 0.3 and params["beta"][20] == 0.0
    if linear_stage:
        assert diag["lambda"] > 0
        assert params["alpha"][80] == (1 - diag["lambda"]) * a[80]
        assert params["beta"][80] == diag["lambda"] * b[80]
    else:
        assert diag["lambda"] == 0
        assert len(diag["loss_by_lambda"]) == 21
        assert diag["loss_by_lambda"] == [diag["kernel_only_loss"]] * 21
        assert params["alpha"] == a and params["beta"] == b


def test_mx13_lambda_zero_is_bitwise_kernel(train):
    frozen_linear_shares = _shares({20: 0.6})
    kernel_shares = _shares({20: 0.3, 30: 0.9})
    assert frozen_linear_shares[20] > 0
    _assert_endpoint(train, "kernel", kernel_shares, mode="mix")


def test_mx14_estimator_only_reads_passed_tables(monkeypatch):
    from embryo4d.eval import harness_m2

    mix = _mix_module()
    gen, tables = _synthetic_mix()
    frames = (tables.trajectories, tables.cells, tables.events)
    before = [frame.copy(deep=True) for frame in frames]

    def deny(*args, **kwargs):
        pytest.fail("must use supplied tables only")

    monkeypatch.setattr(harness_m2, "load_harness_data", deny)
    monkeypatch.setattr(mix, "load_harness_data", deny, raising=False)
    monkeypatch.setattr(pd, "read_csv", deny)
    mix.estimate_mix_params(gen, tables, _shares(), 16.0, _shares(), "joint")
    for frame, original in zip(frames, before, strict=True):
        pd.testing.assert_frame_equal(frame, original)
    assert gen.n_unseen_fallbacks == 0


@pytest.mark.parametrize("change,expected", [
    ({"delta": -0.003}, "pass"), ({"delta": -0.0029999}, "middle"),
    ({"delta": -0.001}, "middle"), ({"delta": -0.0009999}, "fail"),
    ({"count": 9}, "middle"), ({"count": 10}, "pass"),
    ({"negative_blocks": 2}, "middle"), ({"negative_blocks": 3}, "pass"),
    ({"full": 0.003}, "pass"), ({"full": 0.0030001}, "middle"),
    ({"early": 0.005}, "pass"), ({"early": 0.0050001}, "middle"),
    ({"delta": None}, None),
])
def test_mx15_verdict_boundaries(change, expected):
    probe = _probe()
    values = {"delta": -0.004, "count": 11, "negative_blocks": 4, "full": 0.002, "early": 0.004}
    values.update(change)
    arm = {
        "metrics": {
            "p3_local_macro": {
                "mean": values["delta"], "n_lower": values["count"],
                "by_block": {b: -0.01 if i < values["negative_blocks"] else 0.0
                             for i, b in enumerate(probe.BLOCKS)},
            },
            "p3_full_macro": {"mean": values["full"]},
        },
        "windows": {"10-40": {"mean": values["early"]}},
    }
    if expected is None:
        with pytest.raises(ValueError, match="missing"):
            probe.verdict(arm)
    else:
        assert probe.verdict(arm) == expected


def test_mx15_summary_pairs_with_explicit_control():
    probe = _probe()
    deltas = {2: (-0.25, -0.125, 0.125), 3: (0.25, -0.25, 0.0),
              7: (-0.5, 0.0, 0.25), 8: (0.25, -0.125, 0.25)}
    rows = {
        block: [
            {"embryo": embryo, "generator": name, "p3_local_macro": control + offset,
             "p3_local_by_stage": stages, **dict.fromkeys(probe.METRICS[1:], 0.0)}
            for index, (embryo, delta) in enumerate(zip("ABC", values, strict=True))
            for control in (2.0 + index + block,)
            for name, offset, stages in (
                ("L0_corr", 0.0, {10: 0.25, 20: 0.5, 30: 0.75, 40: np.nan}),
                ("L0_joint", delta, {10: 0.125, 20: np.nan, 30: 0.875, 40: 0.875}),
                ("L0_causal", 1.0, {}),
            )
        ]
        for block, values in deltas.items()
    }
    result = probe.summarize_arm(rows, "L0_joint", "L0_corr")
    local = result["metrics"]["p3_local_macro"]
    assert local["by_embryo"] == {"A": -0.0625, "B": -0.125, "C": 0.15625}
    assert local["n_lower"] == 2
    assert local["mean"] == pytest.approx(-1 / 96)
    assert local["by_block"] == pytest.approx({2: -1 / 12, 3: 0.0, 7: -1 / 12, 8: 0.125})
    assert local["standard_error"] == pytest.approx(np.std([-0.0625, -0.125, 0.15625], ddof=1) / np.sqrt(3))
    assert local["old_block_mean"] == pytest.approx(-1 / 24)
    assert local["new_block_mean"] == pytest.approx(1 / 48)
    assert result["windows"]["10-20"]["mean"] == -0.125
    assert result["windows"]["10-40"]["mean"] == 0.0


@pytest.mark.parametrize("case,path", [
    ("same", None), ("numeric_key", None), ("missing_null", "details.nullable"),
    ("last_bit", "details.series[0]"), ("missing_row", "missing"),
    ("duplicate", "duplicate"),
])
def test_mx16_old_row_integrity(tmp_path, monkeypatch, case, path):
    probe = _probe()
    key = (1, "Fixture", "L0")
    old = {"fold_id": key[0], "embryo": key[1], "generator": key[2],
           "details": {"nullable": None, "series": [1.0], "stages": {"10": 0.5}}}
    (tmp_path / "block_2.json").write_text(json.dumps({"seed_index": 2, "rows": [old]}))
    monkeypatch.setattr(probe, "OLD_RUN", tmp_path)
    new = json.loads(json.dumps(old))
    if case == "numeric_key":
        new["details"]["stages"] = {10: 0.5}
    if case == "missing_null":
        del new["details"]["nullable"]
    if case == "last_bit":
        new["details"]["series"][0] = np.nextafter(1.0, 2.0)
    rows = [] if case == "missing_row" else [new, new] if case == "duplicate" else [new]
    if path is None:
        probe.check_against_old_run(rows, 2)
    else:
        with pytest.raises(ValueError) as error:
            probe.check_against_old_run(rows, 2)
        assert repr(key) in str(error.value) and path in str(error.value)


@pytest.mark.parametrize("block", [2, 3, 7, 8])
def test_mx16_specs_use_registered_block_seeds(block):
    probe = _probe()
    specs = probe._specs(block, {name: [] for name in ("L0_corr", "L0_lin", *probe.NEW_ARMS)})
    assert [spec.name for spec in specs] == ["L0", "L0_causal", "L0_corr", "L0_lin", "L0_mix", "L0_joint"]
    assert all(spec.seed_index == block and spec.M == 16 for spec in specs)


@pytest.mark.parametrize("case", ["complete", "missing", "duplicate"])
def test_mx16_row_coverage(case):
    probe = _probe()
    units = [{"fold_id": 1, "eval_embryos": ["Fixture"]}]
    rows = [{"fold_id": 1, "embryo": "Fixture", "generator": name}
            for name in ("R", "L0", "L0_causal", "L0_corr", "L0_lin", "L0_mix", "L0_joint")]
    if case == "complete":
        probe._validate_rows(rows, units, 7)
    else:
        rows = rows[:-1] if case == "missing" else [*rows, rows[-1]]
        with pytest.raises(ValueError, match=case):
            probe._validate_rows(rows, units, 7)


@pytest.mark.parametrize("mode", ["mix", "joint"])
def test_mx17_nonfixed_fit_preserves_mix_mode(train, mode):
    mix = _mix_module()
    tail = train.trajectories.loc[train.trajectories.t_min == 35.0]
    tables = replace(train, trajectories=pd.concat([
        train.trajectories,
        *(tail.assign(t_min=float(stage), frame=stage + 5) for stage in STAGES_MIN if stage > 35),
    ], ignore_index=True))
    audit = []
    gen = _fit(mix.L0MixGenerator(mode, audit=audit), tables)
    fit = next(event for event in audit if event["event"] == "mix_fit")
    assert gen.mode == "B2"
    assert fit["mode"] == mode and fit["base"]
    if mode == "mix":
        assert len(fit["diagnostics"]["loss_by_lambda"]) == 21
    else:
        grid = set(np.arange(46) / 50)
        assert set(gen.mix_params["alpha"].values()) <= grid
        assert set(gen.mix_params["beta"].values()) <= grid
