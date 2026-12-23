"""U22 checks for the bond precision, its marginals, and calibration."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import scipy.linalg


def test_m2_noise_prior_NB01_two_cell_precision():
    from embryo4d.models.noise_prior import bond_precision

    expected = np.array([
        [2, 0, 0, -1, 0, 0],
        [0, 1, 0, 0, 0, 0],
        [0, 0, 1, 0, 0, 0],
        [-1, 0, 0, 2, 0, 0],
        [0, 0, 0, 0, 1, 0],
        [0, 0, 0, 0, 0, 1],
    ])
    actual = bond_precision(2, np.array([[0, 1]]), np.array([0.8]), np.array([[1.0, 0.0, 0.0]]), 4.0)
    np.testing.assert_array_equal(actual, expected)


def _standard_normal_draws(transform, rng, count):
    for _ in range(count // 1000):
        yield rng.standard_normal((1000, len(transform))) @ transform.T


def test_m2_noise_prior_NB02_correlations_and_axis_marginals():
    from embryo4d.models.noise_prior import bond_precision, unit_correlated

    rng = np.random.default_rng(31)
    pos = rng.normal(size=(50, 3))
    pairs = np.argwhere(np.triu(np.ones((50, 50), dtype=bool), k=1))
    diff = pos[pairs[:, 0]] - pos[pairs[:, 1]]
    norm = np.linalg.norm(diff, axis=1)
    precision = np.eye(3 * len(pos))
    for (i, j), distance, direction in zip(pairs, norm, diff / norm[:, None], strict=True):
        bond = np.zeros_like(pos)
        bond[i], bond[j] = direction, -direction
        weight = max(1 - distance / 1.6, 0) ** 2
        precision += 10.0 * weight * np.outer(bond.ravel(), bond.ravel())

    actual_precision = bond_precision(len(pos), pairs, norm, diff / norm[:, None], 10.0)
    transform = np.column_stack([
        unit_correlated(actual_precision, basis.reshape(len(pos), 3)).ravel()
        for basis in np.eye(len(precision))
    ])
    covariance = np.linalg.inv(precision)
    sd = np.sqrt(covariance.diagonal())
    correlation = covariance / np.outer(sd, sd)
    np.testing.assert_allclose(transform @ transform.T, correlation, rtol=0, atol=1e-10)

    sigma = np.tile([0.5, 1.0, 2.0], len(pos))
    n_samples = 100_000
    sums, sums_sq = np.zeros(len(sigma)), np.zeros(len(sigma))
    for sample in _standard_normal_draws(transform, np.random.default_rng(20261202), n_samples):
        scaled = sample * sigma
        sums += scaled.sum(axis=0)
        sums_sq += np.square(scaled).sum(axis=0)
    variance = sums_sq / n_samples - (sums / n_samples) ** 2
    np.testing.assert_allclose(variance, sigma**2, rtol=0.02, atol=0)


@pytest.mark.parametrize(("moving", "lam"), [([0, 1], 0.0), ([0], 10.0), ([0, 2], 10.0)])
def test_m2_noise_prior_NB03_independent_cases_skip_cholesky(monkeypatch, moving, lam):
    from embryo4d.models.noise_prior import bond_noise

    pos = np.array([[0., 0., 0.], [1., 0., 0.], [0., 0., 0.]])
    eps = np.random.default_rng(17).normal(size=(len(moving), 3))
    sigma = np.array([0.5, 1.0, 2.0])
    calls = []

    def spy(original):
        def wrapped(*args, **kwargs):
            calls.append(original)
            return original(*args, **kwargs)
        return wrapped

    monkeypatch.setattr(np.linalg, "cholesky", spy(np.linalg.cholesky))
    monkeypatch.setattr(scipy.linalg, "cholesky", spy(scipy.linalg.cholesky))
    actual = bond_noise(pos, np.array(moving), sigma, lam, eps)
    np.testing.assert_array_equal(actual, eps * sigma)
    assert calls == []


def test_m2_noise_prior_NB04_whole_frame_graph_and_nearest_neighbor_median():
    from embryo4d.models.noise_prior import bond_graph

    x = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 4.0, 4.2, 4.4, 4.6, 4.8, 5.0, 5.2]
    pos = np.column_stack((x, np.zeros((len(x), 2))))
    pairs, scaled, units = bond_graph(pos, np.array([0, 7]))
    assert pairs.shape == (0, 2)
    assert scaled.shape == (0,) and units.shape == (0, 3)

    pairs, scaled, units = bond_graph(pos, np.array([7, 2, 0]))
    np.testing.assert_array_equal(pairs, [[2, 1]])
    # Seven nearest-neighbour distances are 0.1, and seven are 0.2.
    np.testing.assert_allclose(scaled, [0.2 / (0.5 * (0.1 + 0.2))], rtol=0, atol=1e-14)
    np.testing.assert_array_equal(units, [[-1.0, 0.0, 0.0]])


def test_m2_noise_prior_NB05_analytic_eta_matches_empirical_eta_at_unequal_axis_scales():
    from embryo4d.models.noise_prior import analytic_eta, bond_noise

    pos = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [1.0, 1.0, 1.0]])
    moving = np.arange(4)
    sigma = np.array([0.5, 1.0, 2.0])
    lam = 10.0
    transform = np.column_stack([
        bond_noise(pos, moving, sigma, lam, basis.reshape(4, 3)).ravel()
        for basis in np.eye(12)
    ])
    rng = np.random.default_rng(20261202)
    radial_sum = tangential_sum = 0.0
    count = 20_000
    for draw in _standard_normal_draws(transform, rng, count):
        diff = np.diff(draw.reshape(-1, 4, 3), axis=1)
        radial = np.diagonal(diff, axis1=1, axis2=2)
        radial_sum += np.square(radial).sum()
        tangential_sum += 0.5 * (np.square(diff).sum() - np.square(radial).sum())

    par, perp, n_pairs = analytic_eta(pos, moving, sigma, lam)
    assert n_pairs == 3
    normalizer = 2.0 * np.mean(sigma**2) * n_pairs
    analytic = np.array([par, perp]) / normalizer
    empirical = np.array([radial_sum, tangential_sum]) / (normalizer * count)
    np.testing.assert_allclose(analytic, empirical, rtol=0.03, atol=0)


def _calibration_data():
    from embryo4d.models.features import CellAttrs, FrameState

    pos = np.column_stack((np.arange(4, dtype=float), np.zeros((4, 2))))
    attrs = CellAttrs(("A", "B", "C", "D"), np.zeros(4, int), np.zeros(4), np.ones(4, bool))
    state = FrameState("syn", 23, 100.0, attrs, pos)
    migration = SimpleNamespace(frame_idx=np.zeros(4, dtype=np.int64), cell_idx=np.array([3, 1, 2, 0]))
    training = SimpleNamespace(frames=(state,), migration=migration)
    residual = np.array([[2., 0., 1.], [1., 2., 0.], [99., 99., 99.], [0., 0., 0.]])
    deviation = SimpleNamespace(delta_d=residual, supervised=np.array([True, True, False, True]), sigma_z=np.ones(3))
    return training, deviation, {0: np.arange(4)}


@pytest.mark.parametrize(("ratios", "target", "winner"), [
    ([0.9, 0.8, 0.7, 0.6, 0.55, 0.5], 0.68, 5.0),
    ([1.0, 0.875, 0.625, 0.5, 0.4, 0.3], 0.75, 2.0),
])
def test_m2_noise_prior_NB07_lambda_selection_and_tie_break(monkeypatch, ratios, target, winner):
    from embryo4d.eval import cv_diagnostics
    from embryo4d.models import noise_prior

    training, deviation, moving = _calibration_data()
    curve = dict(zip((0.0, 2.0, 5.0, 10.0, 20.0, 40.0), ratios, strict=True))
    original_graph = noise_prior.bond_graph
    graph_calls = []

    def record_graph(*args, **kwargs):
        graph_calls.append(1)
        return original_graph(*args, **kwargs)

    def target_eta(states, q, movers, *, whiten, graphs):
        assert len(states) == 1 and states[0] is training.frames[0] and not whiten
        np.testing.assert_array_equal(q[0], deviation.delta_d[[3, 1, 0]])
        np.testing.assert_array_equal(movers[0], [0, 1, 3])
        np.testing.assert_array_equal(graphs[0][0], [[0, 1]])
        return {"eta_par": target, "eta_perp": 1.0, "ratio": target, "n_pairs": 1, "n_states": 1, "n_skipped": 0}

    def analytic_eta(pos, movers, sigma, lam, *, graph, band_mask):
        np.testing.assert_array_equal(movers, [0, 1, 2, 3])
        np.testing.assert_array_equal(graph[0][band_mask], [[0, 1]])
        return curve[lam], 1.0, 1

    monkeypatch.setattr(noise_prior, "bond_graph", record_graph)
    monkeypatch.setattr(cv_diagnostics, "eta_fingerprint", target_eta)
    monkeypatch.setattr(noise_prior, "analytic_eta", analytic_eta)
    actual = noise_prior.fit_lambda(training, deviation, moving)
    assert actual == {
        "lambda": winner, "rho_target": target, "curve": curve, "n_frames": 1, "n_pairs": 1,
        "n_zero_variance_frames": 0,
    }
    assert len(graph_calls) == 1


def test_m2_noise_prior_NB07_zero_pairs_or_variance_stop_calibration():
    from embryo4d.models.noise_prior import NoisePriorStop, fit_lambda

    training, deviation, moving = _calibration_data()
    with pytest.raises(NoisePriorStop, match="pairs"):
        fit_lambda(training, deviation, {0: np.array([0, 3])})
    deviation.delta_d[:] = 0.0
    with pytest.raises(NoisePriorStop, match=r"zero residual variance.*skipped 1"):
        fit_lambda(training, deviation, moving)


def test_m2_noise_prior_NB07_calibrates_from_real_residuals_and_precision():
    from embryo4d.models.noise_prior import fit_lambda

    training, deviation, moving = _calibration_data()
    state = training.frames[0]
    pos = state.pos.copy()
    pos[:, 0] = [0.0, 1.0, 6.0, 7.0]
    training.frames = (replace(state, pos=pos),)
    deviation.supervised[:] = True
    # Two independent x-axis bonds with normalized length 1. Their analytic
    # radial-to-transverse variance ratio is 1 / (1 + lambda * w).
    w = (1.0 - 1.0 / 1.6) ** 2
    target_ratio = 1.0 / (1.0 + 5.0 * w)
    a = np.sqrt(target_ratio)
    # Migration rows are ordered by cells [3, 1, 2, 0].
    deviation.delta_d[:] = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [-a, 1.0, 1.0], [a, 1.0, 1.0]]

    result = fit_lambda(training, deviation, moving)
    assert result["lambda"] == 5.0
    assert result["rho_target"] == pytest.approx(target_ratio)
    assert result["n_pairs"] == 2 and result["n_frames"] == 1
    for lam, ratio in result["curve"].items():
        assert ratio == pytest.approx(1.0 / (1.0 + lam * w))


def test_m2_noise_prior_R1_calibrates_with_all_movers_and_supervised_contacts():
    from embryo4d.models.features import CellAttrs, FrameState
    from embryo4d.models.noise_prior import fit_lambda

    pos = np.column_stack((np.arange(6, dtype=float), np.zeros((6, 2))))
    attrs = CellAttrs(tuple("ABCDEF"), np.zeros(6, int), np.zeros(6), np.ones(6, bool))
    state = FrameState("syn", 23, 100.0, attrs, pos)
    migration = SimpleNamespace(frame_idx=np.zeros(5, dtype=np.int64), cell_idx=np.array([3, 1, 4, 2, 0]))
    training = SimpleNamespace(frames=(state,), migration=migration)
    deviation = SimpleNamespace(
        delta_d=np.array([[1., 0., 0.], [1., 2., 0.], [0., 0., 2.], [np.nan, np.nan, np.nan], [0., 0., 0.]]),
        supervised=np.array([True, True, True, False, True]),
        sigma_z=np.array([1.0, 1.2, 1.46]),
    )

    result = fit_lambda(training, deviation, {0: np.array([2, 4, 0, 3, 1])})

    # Unit-spaced cells A–E move, C is unsupervised, and F is stationary.
    # The x precision uses all four adjacent bonds. The y and z axes stay independent.
    laplacian_x = np.array([
        [1., -1., 0., 0., 0.],
        [-1., 2., -1., 0., 0.],
        [0., -1., 2., -1., 0.],
        [0., 0., -1., 2., -1.],
        [0., 0., 0., -1., 1.],
    ])
    w = (1.0 - 1.0 / 1.6) ** 2
    sx, sy, sz = deviation.sigma_z
    expected_curve = {}
    for lam in (0.0, 2.0, 5.0, 10.0, 20.0, 40.0):
        cov_x = np.linalg.inv(np.eye(5) + lam * w * laplacian_x)
        sd_x = np.sqrt(cov_x.diagonal())
        corr_ab = cov_x[0, 1] / (sd_x[0] * sd_x[1])
        corr_de = cov_x[3, 4] / (sd_x[3] * sd_x[4])
        expected_curve[lam] = sx**2 * (2.0 - corr_ab - corr_de) / (sy**2 + sz**2)

    # Removing C leaves two independent x bonds, each with correlation λw / (1 + λw).
    reduced_ratio = 2.0 * sx**2 / ((1.0 + 10.0 * w) * (sy**2 + sz**2))
    assert abs(expected_curve[10.0] - reduced_ratio) > 0.02
    assert result["curve"] == pytest.approx(expected_curve, rel=1e-12)
    # A–B and D–E have radial residuals (+1, -1) and transverse moments (2, 2).
    assert result["rho_target"] == pytest.approx(0.5)
    assert result["n_pairs"] == 2
    assert result["lambda"] == 2.0


def test_m2_noise_prior_NB09_reports_zero_variance_frames_skipped_in_calibration():
    from embryo4d.models.noise_prior import fit_lambda

    training, deviation, moving = _calibration_data()
    expected = fit_lambda(training, deviation, moving)
    state = training.frames[0]
    training.frames = (state, replace(state, t_min=105.0), replace(state, t_min=95.0))
    training.migration.frame_idx = np.repeat([0, 1, 2], 4)
    training.migration.cell_idx = np.tile(training.migration.cell_idx, 3)
    deviation.delta_d = np.vstack((deviation.delta_d, np.zeros((8, 3))))
    deviation.supervised = np.tile(deviation.supervised, 3)

    result = fit_lambda(training, deviation, {i: moving[0] for i in range(3)})

    assert result.get("n_zero_variance_frames") == 1
    assert result == dict(expected, n_zero_variance_frames=1)
