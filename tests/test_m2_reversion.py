"""U25 tests for lagged-IV reversion and residual targets."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from embryo4d.models.anchor import DeviationSet, SyntheticAnchor
from embryo4d.models.features import CellAttrs, DivisionSamples, FrameState, MigrationSamples, TrainingSet
from embryo4d.models.repulsion import RepulsionParams


def _state(frame, time, keys, pos, *, is_t0=None, birth=None):
    return FrameState(
        "syn", frame, time,
        CellAttrs(
            keys, np.full(len(keys), 2),
            np.asarray(birth) if birth is not None else np.full(len(keys), np.nan),
            np.asarray(is_t0) if is_t0 is not None else np.ones(len(keys), bool),
        ),
        np.asarray(pos, dtype=np.float64),
    )


def _training(frames, migration=None):
    if migration is None:
        migration = MigrationSamples(np.empty(0, dtype=int), np.empty(0, dtype=int), np.empty((0, 3)))
    division = DivisionSamples(np.empty(0, dtype=int), np.empty(0, dtype=int), np.empty((0, 3)), np.empty((0, 3)))
    return TrainingSet("B2", "centered", ("syn",), tuple(frames), migration, division, np.ones(3), np.ones(3))


def test_rv01_lagged_iv_corrects_the_measurement_error_bias() -> None:
    from embryo4d.eval.cv_inner import load_cv_rules
    from embryo4d.models.reversion import iv_beta

    rules = load_cv_rules()["reversion"]
    limits = {key: rules[key] for key in ("min_strength", "min_samples")}
    rng = np.random.default_rng(20261202)
    state = np.empty((2000, 3, 3))
    state[:, 0] = rng.normal(size=(2000, 3))
    innovations = rng.normal(scale=0.6, size=(2000, 2, 3))
    for k in (1, 2):
        state[:, k] = 0.8 * state[:, k - 1] + innovations[:, k - 1]
    observed = state + rng.normal(scale=0.5, size=state.shape)
    rows = [{"d_prev": prev, "d_curr": curr, "d_next": next_} for prev, curr, next_ in observed]
    result = iv_beta(rows, **limits)
    assert -0.23 <= result["beta"] <= -0.17
    assert result["strength"] > 0.3
    assert result["n"] == 2000 and not result["weak"]
    ols = np.sum((observed[:, 2] - observed[:, 1]) * observed[:, 1]) / np.sum(observed[:, 1] ** 2)
    assert ols < -0.3
    assert iv_beta(rows, dd_next=0.5 * observed[:, 1], **limits)["beta"] == pytest.approx(0.5)
    weak = iv_beta([{"d_prev": np.zeros(3), "d_curr": np.ones(3), "d_next": np.ones(3)}], **limits)
    assert np.isnan(weak["beta"]) and weak["weak"]


def test_rv02_triples_align_keys_membership_layers_and_windows() -> None:
    from embryo4d.models.reversion import deviation_triples

    keys = ("ABa", "ABp", "EMS", "P2", "ABal")
    pos = dict(zip(keys, ([4, 7, 9], [4, 6, 4], [-4, 0, 6], [12, 0, 4], [1, 12, 3]), strict=True))
    raw = np.asarray([[2, 0, 0], [0, -3, 0], [0, 0, 1], [1, 0, -6], [-3, 3, 5]], dtype=np.float64)
    raw_by_key = dict(zip(keys, raw, strict=True))
    orders = (
        ("EMS", "ABa", "ABp", "P2"),
        ("ABal", "ABp", "ABa", "P2", "EMS"),
        ("ABa", "P2", "ABal", "EMS", "ABp"),
    )
    frames = []
    anchor_values = {}
    for start, time in ((10, 20.), (100, 180.)):
        for i, order in enumerate(orders):
            frame = start + i
            positions = (i + 1) * np.array([pos[key] for key in order]) + [8, -2, 5]
            birth = [np.nan if key == "ABa" else {"ABp": 10., "EMS": 0., "P2": 12., "ABal": 20.}[key] for key in order]
            frames.append(_state(frame, time + (i - 1) * 1.39, order, positions, is_t0=[key == "ABa" for key in order], birth=birth))
            anchor_values[frame] = raw
    # A gap in the original frame indexes prevents all three from forming a triple.
    for frame, time in ((201, 59.), (203, 60.), (204, 61.)):
        frames.append(_state(frame, time, keys, list(pos.values())))
        anchor_values[frame] = raw

    class PartialSyntheticAnchor(SyntheticAnchor):
        def raw(self, state):
            values, in_table = super().raw(state)
            if state.frame in (12, 102):
                in_table[state.attrs.keys.index("P2")] = False
            return values, in_table

    anchor = PartialSyntheticAnchor(anchor_values, keys)
    rows = deviation_triples({"syn": tuple(reversed(frames))}, {"syn": anchor}.__getitem__)
    by_frame_key = {(row["frame"], row["key"]): row for row in rows}
    assert len(rows) == 6
    assert set(by_frame_key) == {(frame, key) for frame in (11, 101) for key in ("ABa", "ABp", "EMS")}
    for (frame, key), row in by_frame_key.items():
        assert row["t_min"] == (20. if frame == 11 else 180.)
        assert row["window"] == ((20., 40.) if frame == 11 else (100., 180.))
        assert row["layer"] == ("t0" if key == "ABa" else "newborn" if frame == 11 and key == "ABp" else "other")
        for i, column in enumerate(("d_prev", "d_curr", "d_next")):
            order = orders[i]
            centered_pos = (i + 1) * (np.array(pos[key]) - np.mean([pos[k] for k in order], axis=0))
            centered_anchor = raw_by_key[key] - np.mean([raw_by_key[k] for k in order], axis=0)
            np.testing.assert_allclose(row[column], centered_pos - centered_anchor, rtol=0, atol=1e-12)


def test_rv03_kappa_fit_interpolates_at_window_midpoints_and_clips() -> None:
    from embryo4d.eval.cv_inner import load_cv_rules
    from embryo4d.models.reversion import fit_kappa, reversion_displacement

    rules = load_cv_rules()["reversion"]
    keys = ("ABa", "ABp")
    frames = []
    anchors = {}
    pos = np.array([[1., 2., 3.], [-1., -2., -3.]])
    for j, (time, beta) in enumerate(zip((10., 30., 70., 140.), (-0.2, -0.05, 0.03, -0.01), strict=True)):
        for dt, scale in enumerate((1., 1., 1. + beta)):
            frame = 5 * j + dt
            frames.append(_state(frame, time + dt - 1, keys, scale * pos))
            anchors[frame] = np.zeros((2, 3))
    result = fit_kappa(_training(frames), {"syn": SyntheticAnchor(anchors, keys)}, reversion_rules=rules)
    expected = {10.: 0.2, 30.: 0.05, 70.: 0., 140.: 0.01}
    assert result["kappa_table"] == pytest.approx(expected)
    assert result["weak_windows"] == ["0-20", "20-40", "40-100", "100-180"]
    assert [result["beta"][label]["n"] for label in result["weak_windows"]] == [2, 2, 2, 2]
    empty = fit_kappa(_training(frames[:3]), {"syn": SyntheticAnchor(anchors, keys)}, reversion_rules=rules)
    assert empty["beta"]["20-40"]["n"] == 0 and np.isnan(empty["beta"]["20-40"]["beta"])
    assert empty["kappa_table"][30.] == 0.0
    for t, kappa in ((5., 0.2), (20., 0.125), (170., 0.01)):
        got = reversion_displacement(pos + [8., -2., 1.], np.zeros((2, 3)), t, np.array([1]), result["kappa_table"], 100.)
        np.testing.assert_allclose(got, [[0., 0., 0.], -kappa * pos[1]], rtol=0, atol=1e-12)
    got = reversion_displacement(pos, np.zeros((2, 3)), 20., np.array([0, 1]), result["kappa_table"], 0.5)
    np.testing.assert_allclose(got, -0.25 * pos / np.sqrt(14), rtol=0, atol=1e-12)


def test_r4_iv_weak_flag_uses_supplied_strength_and_sample_limits():
    from embryo4d.models.reversion import iv_beta

    rows = [{"d_prev": [1., 0., 0.], "d_curr": [4., 3., 0.], "d_next": [3., 3., 0.]}] * 2
    assert iv_beta(rows, min_strength=0.79, min_samples=2) == {
        "beta": -0.25, "strength": pytest.approx(0.8), "n": 2, "weak": False,
    }
    assert iv_beta(rows, min_strength=0.81, min_samples=2)["weak"]
    assert iv_beta(rows, min_strength=0.79, min_samples=3)["weak"]


@pytest.mark.parametrize("previous_det", [False, True])
def test_rv04_residual_accumulates_reversion_and_refits_supervised_scale(previous_det) -> None:
    from embryo4d.models.reversion import reversion_residual

    keys = ("ABa", "ABp", "EMS")
    initial_pos = np.array([[7., 0., 4.], [4., 2., 2.], [-5., 10., 0.]])
    frames = (_state(9, 20., keys, initial_pos), _state(10, 70., keys, -initial_pos))
    raw = {
        9: np.array([[0., 0., 1.], [4., 1., 0.], [-4., -1., 5.]]),
        10: np.array([[1., 1., 0.], [-2., 1., 3.], [1., 1., -3.]]),
    }
    centered = tuple(raw[f.frame] - raw[f.frame].mean(axis=0) for f in frames)
    frame_idx = np.array([1, 0, 0, 1])
    cell_idx = np.array([0, 2, 0, 1])
    q = np.array([[1., 2., 3.], [70., -20., -90.], [3., 2., 8.], [5., 6., 1.]])
    supervised = np.array([True, False, True, True])
    initial_det = np.arange(12, dtype=np.float64).reshape(4, 3) / 10 if previous_det else None
    delta_a = np.full_like(q, 0.75)
    deviation = DeviationSet(centered, q.copy(), supervised, np.std(q[supervised], axis=0), {"other": 1}, delta_a, initial_det)
    train = _training(frames, MigrationSamples(frame_idx, cell_idx, q + 47.0))
    kappa = {10.: 0.2, 30.: 0.05, 70.: 0.01, 140.: 0.}
    rep = RepulsionParams(0.5, np.array([20., 70.]), np.array([0.8, 3.]))
    result = reversion_residual(train, deviation, kappa, {"syn": SyntheticAnchor(raw, keys)}, rep)
    expected_disp = []
    for frame, cell in zip(frame_idx, cell_idx, strict=True):
        k, limit = ((0.125, 0.4), (0.01, 1.5))[frame]
        x = frames[frame].pos
        drift = -k * (x[cell] - x.mean(axis=0) - centered[frame][cell])
        expected_disp.append(drift * min(1.0, limit / np.linalg.norm(drift)))
    expected_disp = np.asarray(expected_disp)
    expected_q = q - expected_disp
    np.testing.assert_allclose(result.delta_d, expected_q, rtol=0, atol=1e-12)
    np.testing.assert_allclose(result.det_disp, expected_disp + (initial_det if previous_det else 0.), rtol=0, atol=1e-12)
    np.testing.assert_allclose(result.sigma_z, np.std(expected_q[supervised], axis=0), rtol=0, atol=1e-12)
    np.testing.assert_array_equal(deviation.delta_d, q)
    assert result.delta_a is deviation.delta_a
    assert result.supervised is deviation.supervised
