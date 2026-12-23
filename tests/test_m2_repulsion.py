"""M2 3b-4 short-range repulsion and lag-IV regression tests."""

from __future__ import annotations

from dataclasses import replace
import json
from time import perf_counter

import numpy as np
import pandas as pd
import pytest

from embryo4d.models.anchor import DeviationSet, SyntheticAnchor
from embryo4d.models.features import CellAttrs, DivisionSamples, FrameState, MigrationSamples, TrainingSet
from embryo4d.models import repulsion


def _line(x):
    return np.column_stack((x, np.zeros((len(x), 2))))


def _constant_params(alpha=0.8):
    return repulsion.RepulsionParams(alpha, np.array([0., 200.]), np.array([4., 4.]))


def _constant_table():
    return np.array([0., 200.]), np.array([4., 4.])


def test_m2_repulsion_R1_pair_hand_calculation():
    force, coincident = repulsion.unit_forces(_line([0., 2., 10.]), 4.)
    np.testing.assert_array_equal(force, _line([-0.25, 0.25, 0.]))
    assert coincident == 0


def test_m2_repulsion_R2_undirected_union_counts_each_pair_once():
    pos = np.random.default_rng(927).normal(size=(20, 3))
    distance = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=-1)
    np.fill_diagonal(distance, np.inf)
    neighbors = np.argsort(distance, axis=1)[:, :6]
    pairs = {tuple(sorted((i, int(j)))) for i, row in enumerate(neighbors) for j in row}
    expected = np.zeros_like(pos)
    for i, j in sorted(pairs):
        r = distance[i, j]
        if r < 4.:
            vector = (1. - r / 4.) ** 2 * (pos[i] - pos[j]) / r
            expected[i] += vector
            expected[j] -= vector
    force, _ = repulsion.unit_forces(pos, 4.)
    np.testing.assert_allclose(force, expected, rtol=0, atol=1e-14)
    np.testing.assert_allclose(force.sum(axis=0), 0., rtol=0, atol=1e-14)


@pytest.mark.parametrize("distance, count", [(1e-7, 1), (1e-6, 1), (1e-6 + 1e-9, 0)])
def test_m2_repulsion_R3_coincident_cutoff_is_inclusive(distance, count):
    force, n_coincident = repulsion.unit_forces(_line([0., distance]), 4.)
    assert n_coincident == count
    if count:
        np.testing.assert_array_equal(force, 0.)
    else:
        assert force[0, 0] < 0 and force[1, 0] > 0


def test_m2_repulsion_R4_clip_after_summing_pair_forces():
    pos = _line([0., 0.5, 0.6, 10., 12.])
    alpha = 1.8
    disp, stats = repulsion.repulsion_displacement(pos, 10., np.array([0, 3]), _constant_params(alpha))
    expected_single = -alpha * (1. - 2. / 4.) ** 2
    np.testing.assert_allclose(disp, _line([-2., 0., 0., expected_single, 0.]), rtol=0, atol=1e-14)
    assert stats == {"n_coincident": 0, "n_clipped": 1, "n_active_pairs": 4}


def test_m2_repulsion_R5_fixed_cell_still_exerts_force():
    disp, stats = repulsion.repulsion_displacement(_line([0., 2.]), 10., np.array([1]), _constant_params())
    np.testing.assert_array_equal(disp, _line([0., 0.2]))
    assert stats["n_active_pairs"] == 1


def test_m2_repulsion_R6_r0_bins_and_interpolation():
    rows = [(20. * i + 5., np.array([2. + i, 6. + i])) for i in range(9)]
    rows += [(20., np.array([0.5])), (180., np.array([5., 10.])), (200.16, np.array([1.])), (200.17, np.array([0.]))]
    mid, r0 = repulsion.r0_table(rows)
    expected = [np.percentile([i + 2., i + 6.], 10) for i in range(9)]
    expected[1] = np.percentile([0.5, 3., 7.], 10)
    expected.append(np.percentile([1., 5., 10.], 10))
    np.testing.assert_array_equal(mid, [10., 30., 50., 70., 90., 110., 130., 150., 170., 190.08])
    np.testing.assert_allclose(r0, expected, rtol=0, atol=1e-14)
    params = repulsion.RepulsionParams(1., mid, r0)
    assert repulsion.r0_at(params, 0.) == expected[0]
    assert repulsion.r0_at(params, 20.) == pytest.approx((expected[0] + expected[1]) / 2)
    assert repulsion.r0_at(params, 250.) == expected[-1]
    with pytest.raises(ValueError):
        repulsion.r0_table(rows[1:])


def _single_lag_fixture():
    keys = tuple("abcdef")
    frames = []
    distances = [
        [0., 1., 9., 10.5, 20., 22.],
        [0.3, 1.6, 9.5, 10.8, 20., 20.],
        [0.1, 1.8, 9.3, 11., 20.3, 22.],
        [0.4, 2.9, 9.1, 12.1, 20.1, 21.3],
        [0., 1.6, 9., 11., 21., 21.],
    ]
    anchors_b = [0., 0.2, 0.8, 0.4, 0.4]
    for i, t in enumerate([190., 195., 201., 205., 210.]):
        order = np.roll(np.arange(6), i)
        frame_keys = keys if i < 3 else tuple("abcgef")
        anchor = _line([0., anchors_b[i], 0., 0.1 * i, 0., 0.])
        ok = np.array([True, True, True, True, i != 1, True])
        frames.append(repulsion.FitFrame(
            "E", i, t, tuple(frame_keys[j] for j in order), _line(distances[i])[order], anchor[order], ok[order],
        ))
    sisters = frozenset({("E", frozenset({"c", "d"}))})
    return repulsion.FitInputs(tuple(frames), sisters, ("E",), "single")


def _independent_lag_estimate(inputs, *, instantaneous=False):
    def force(x):
        # Six cells means the undirected union for k=6 contains every pair.
        total = np.zeros_like(x)
        for i in range(len(x)):
            for j in range(i + 1, len(x)):
                direction = x[i] - x[j]
                r = np.linalg.norm(direction)
                if 1e-6 < r < 4.:
                    w = (1. - r / 4.) ** 2 * direction / r
                    total[i] += w
                    total[j] -= w
        return total

    dropped = dict.fromkeys(("missing", "sister", "anchor", "coincident", "far"), 0)
    numerator = denominator = 0.
    count = 0
    for older, middle, later in zip(inputs.frames, inputs.frames[1:], inputs.frames[2:]):
        if older.t_min > 200.16:
            continue
        ref = middle if instantaneous else older
        r = np.linalg.norm(ref.pos[:, None, :] - ref.pos[None, :, :], axis=-1)
        np.fill_diagonal(r, np.inf)
        pair_names = {tuple(sorted((key, ref.keys[j]))) for key, j in zip(ref.keys, r.argmin(axis=1))}
        for left, right in sorted(pair_names):
            if any(key not in frame.keys for key in (left, right) for frame in (middle, later)):
                dropped["missing"] += 1
                continue
            if (ref.embryo, frozenset((left, right))) in inputs.sisters:
                dropped["sister"] += 1
                continue
            i0, j0 = (ref.keys.index(key) for key in (left, right))
            i1, j1 = (middle.keys.index(key) for key in (left, right))
            i2, j2 = (later.keys.index(key) for key in (left, right))
            if not (middle.anchor_ok[i1] and middle.anchor_ok[j1] and later.anchor_ok[i2] and later.anchor_ok[j2]):
                dropped["anchor"] += 1
            elif r[i0, j0] <= 1e-6:
                dropped["coincident"] += 1
            elif r[i0, j0] >= 4.:
                dropped["far"] += 1
            else:
                u = (ref.pos[i0] - ref.pos[j0]) / r[i0, j0]
                x1 = middle.pos - middle.anchor
                x2 = later.pos - later.anchor
                y = ((x2[i2] - x2[j2]) - (x1[i1] - x1[j1])) @ u
                z = (force(ref.pos)[i0] - force(ref.pos)[j0]) @ u
                x = (force(middle.pos)[i1] - force(middle.pos)[j1]) @ u
                numerator += z * y
                denominator += z * x
                count += 1
    return numerator / denominator, denominator, count, dropped


def test_m2_repulsion_R7_lag_iv_pair_selection_and_projection():
    inputs = _single_lag_fixture()
    expected_alpha, expected_denominator, expected_n, expected_dropped = _independent_lag_estimate(inputs)
    fitted = repulsion.fit_repulsion(inputs, n_boot=2, r0_override=_constant_table())
    assert fitted.alpha == pytest.approx(expected_alpha)
    assert fitted.iv_denominator == pytest.approx(expected_denominator)
    assert fitted.n_pairs == expected_n == 2
    assert fitted.dropped == expected_dropped
    assert fitted.dropped["coincident"] == 1
    assert fitted.n_coincident == 1
    instant_alpha, _, instant_count, _ = _independent_lag_estimate(inputs, instantaneous=True)
    instant = fitted.sensitivities["inst_multiforce_nonsister"]
    assert instant["n"] == instant_count
    assert instant["alpha"] == pytest.approx(instant_alpha)


def _binned_frames(embryo, scale=1., anchor_drift=0., missing_bin=None):
    keys = tuple(f"c{i:02}" for i in range(12))
    frames = []
    for f in range(51):
        t = float(4 * f)
        if missing_bin is not None and missing_bin <= t < missing_bin + 20.:
            continue
        # Two short distances per bin, surrounded by enough repeats of the
        # baseline distance for the P10 to stay fixed if all frames repeat.
        spacing = [2., 2., 1.3, 1.42, 2.][f % 5]
        pos = scale * _line(np.r_[0., spacing, 15. * np.arange(1, 11)])
        anchor = np.zeros_like(pos)
        anchor[1, 0] = anchor_drift * f
        frames.append(repulsion.FitFrame(embryo, f, t, keys, pos, anchor, np.ones(12, dtype=bool)))
    return tuple(frames)


def _fit_data(*embryo_frames):
    frames = tuple(frame for frames in embryo_frames for frame in frames)
    return repulsion.FitInputs(frames, frozenset(), tuple(sorted({frame.embryo for frame in frames})), "binned")


def test_m2_repulsion_R8_bootstrap_reestimates_r0_with_multiplicity():
    a = _binned_frames("A")
    b = _binned_frames("B", scale=0.75)
    only_a = repulsion.fit_repulsion(_fit_data(a), n_boot=2)
    only_b = repulsion.fit_repulsion(_fit_data(b), n_boot=2)
    both = repulsion.fit_repulsion(_fit_data(a, b), n_boot=40, seed=4)
    assert only_a.r0_um[0] == pytest.approx(2.)
    assert only_b.r0_um[0] == both.r0_um[0] == pytest.approx(1.5)
    assert both.alpha != pytest.approx(only_a.alpha)
    rng = np.random.default_rng(4)
    draws = [tuple(sorted(rng.choice(["A", "B"], size=2, replace=True))) for _ in range(40)]
    assert set(draws) == {("A", "A"), ("A", "B"), ("B", "B")}
    expected = {("A", "A"): only_a.alpha, ("A", "B"): both.alpha, ("B", "B"): only_b.alpha}
    np.testing.assert_allclose(both.boot_alphas, [expected[draw] for draw in draws], rtol=1e-12)


def _residual_fixture():
    pos = _line([0., 1., 2.5, 10.])
    keys = ("AB", "P1", "EMS", "P2")
    attrs = CellAttrs(keys, np.full(4, 2), np.full(4, np.nan), np.ones(4, dtype=bool))
    state = FrameState("E", 0, 10., attrs, pos - pos.mean(axis=0))
    rows = MigrationSamples(np.zeros(3, dtype=np.int64), np.array([3, 0, 1]), np.zeros((3, 3)))
    div = DivisionSamples(np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64), np.empty((0, 3)), np.empty((0, 3)))
    training = TrainingSet("B2", "centered", ("E",), (state,), rows, div, np.ones(3), np.ones(3))
    deviation = DeviationSet(
        (np.zeros_like(pos),), np.array([[1., 2., 3.], [3., 4., 5.], [6., 7., 8.]]),
        np.array([True, False, True]), np.ones(3), {"other": 1},
    )
    return training, deviation


def test_m2_repulsion_R9_roundtrip_and_training_input_hash():
    train, deviation = _residual_fixture()
    sources = {"E": SyntheticAnchor({0: deviation.anchor_cen[0]}, train.frames[0].attrs.keys)}
    events = pd.DataFrame([{"embryo": "E", "daughter_1": "AB", "daughter_2": "P1"}])
    inputs = repulsion.fit_inputs(train, sources, events)
    pos = train.frames[0].pos.copy()
    pos[3, 2] += 1e-9
    shifted = replace(train, frames=(replace(train.frames[0], pos=pos),))
    assert inputs.input_sha256 != repulsion.fit_inputs(shifted, sources, events).input_sha256
    assert inputs.input_sha256 != repulsion.fit_inputs(train, sources, events.iloc[:0]).input_sha256
    fitted = repulsion.RepulsionFit(
        r0_mid_t=(10., 30.), r0_um=(5., 4.), alpha=0.8, alpha_ci=(0.4, 1.2),
        iv_denominator=219., n_pairs=600, dropped={"far": 5}, n_coincident=2,
        sensitivities={"window_0_60": {"alpha": 0.9, "n": 100}}, boot_alphas=(0.5, 1.1),
        n_boot=2, boot_seed=3, train_embryos=inputs.train_embryos, input_sha256=inputs.input_sha256,
        stop_reasons=(),
    )
    assert repulsion.RepulsionFit.from_json(json.loads(json.dumps(fitted.to_json()))) == fitted


def test_m2_repulsion_R10_residual_and_supervised_scale():
    train, deviation = _residual_fixture()
    q = repulsion.residual_deviation(train, deviation, _constant_params())
    # Moving cells, in migration-row order: isolated cell, leftmost, middle.
    disp = _line([0., -0.8 * (0.75**2 + 0.375**2), 0.8 * (0.75**2 - 0.625**2)])
    expected = deviation.delta_d - disp
    np.testing.assert_allclose(q.delta_d, expected, rtol=0, atol=1e-14)
    np.testing.assert_allclose(q.sigma_z, np.abs(expected[2] - expected[0]) / 2, rtol=0, atol=1e-14)
    assert q.anchor_cen is deviation.anchor_cen
    assert q.supervised is deviation.supervised
    assert q.dropped_by_window is deviation.dropped_by_window


def test_m2_repulsion_R11_alpha_and_pair_count_stop_reasons():
    a = _binned_frames("A")
    b = _binned_frames("B", anchor_drift=2.)
    negative = repulsion.fit_repulsion(_fit_data(b), n_boot=2)
    assert negative.alpha < 0
    assert "alpha_nonpositive" in negative.stop_reasons
    mixed = repulsion.fit_repulsion(_fit_data(a, b), n_boot=20, seed=4)
    assert mixed.alpha_ci[0] < 0 < mixed.alpha_ci[1]
    assert "ci_includes_zero" in mixed.stop_reasons
    assert "n_pairs_lt_500" in mixed.stop_reasons


def test_m2_repulsion_R11_empty_primary_bin_is_scientific_stop():
    data = _fit_data(_binned_frames("B", missing_bin=80.))
    stopped = repulsion.fit_repulsion(data, n_boot=20)
    assert stopped.stop_reasons == ("r0_empty_bin",)
    assert stopped.r0_mid_t == stopped.r0_um == stopped.boot_alphas == ()
    assert np.isnan([stopped.alpha, stopped.iv_denominator, *stopped.alpha_ci]).all()
    assert stopped.n_pairs == stopped.n_coincident == 0
    assert stopped.dropped == stopped.sensitivities == {}
    assert stopped.n_boot == 20
    assert stopped.train_embryos == data.train_embryos
    assert stopped.input_sha256 == data.input_sha256
    payload = stopped.to_json()
    assert json.dumps(repulsion.RepulsionFit.from_json(payload).to_json()) == json.dumps(payload)


def test_m2_repulsion_R11_keeps_every_bootstrap_draw_with_empty_bin():
    data = _fit_data(_binned_frames("A"), _binned_frames("B", missing_bin=80.))
    fitted = repulsion.fit_repulsion(data, n_boot=20, seed=4)
    rng = np.random.default_rng(4)
    expected = [np.all(rng.choice(["A", "B"], size=2, replace=True) == "B") for _ in range(20)]
    assert any(expected) and not all(expected)
    np.testing.assert_array_equal(np.isnan(fitted.boot_alphas), expected)
    assert np.isfinite(np.array(fitted.boot_alphas)[~np.array(expected)]).all()
    assert "bootstrap_nonfinite" in fitted.stop_reasons


def test_m2_repulsion_R11_bootstrap_checks_time_after_each_draw(monkeypatch):
    from types import SimpleNamespace

    ticks = iter([0., 1800.01])
    monkeypatch.setattr(repulsion, "time", SimpleNamespace(perf_counter=lambda: next(ticks)))
    with pytest.raises(TimeoutError, match="bootstrap.*1800"):
        repulsion.fit_repulsion(_single_lag_fixture(), n_boot=2, r0_override=_constant_table())


def test_m2_repulsion_R12_crowded_line_with_fixed_endpoint():
    pos = _line([0., 1., 2.5])
    disp, _ = repulsion.repulsion_displacement(pos, 10., np.array([1, 2]), _constant_params())
    np.testing.assert_allclose(disp, _line([0., 0.1375, 0.425]), rtol=0, atol=1e-14)
    np.testing.assert_allclose(np.diff((pos + disp)[:, 0]), [1.1375, 1.7875], rtol=0, atol=1e-14)


@pytest.mark.parametrize("n", [0, 1, 2, 4])
def test_m2_repulsion_R13_pairs_ignore_padding(n):
    pos = _line(np.arange(n, dtype=float))
    expected_pairs = np.array([(i, j) for i in range(n) for j in range(i + 1, n)], dtype=np.int64).reshape(-1, 2)
    pairs = repulsion.undirected_knn_pairs(pos)
    np.testing.assert_array_equal(pairs, expected_pairs)
    assert pairs.dtype == np.int64
    force, _ = repulsion.unit_forces(pos, 4.)
    expected_x = {0: [], 1: [0.], 2: [-0.5625, 0.5625], 4: [-0.875, -0.25, 0.25, 0.875]}
    np.testing.assert_array_equal(force, _line(expected_x[n]))


def _simulate_embryo(rng, embryo, alpha, sigma_obs):
    # Keep the order and shapes of the random draws in the accompanying simulation.
    n_frames, n_cells = 60, 40
    direction = rng.normal(size=(n_cells, 3))
    direction /= np.linalg.norm(direction, axis=1)[:, None]
    pos = direction * 15. * rng.uniform(size=(n_cells, 1)) ** (1. / 3.)
    pos -= pos.mean(axis=0)
    names = [f"c{i}" for i in range(n_cells)]
    next_name = n_cells
    c, s = np.cos(0.01), np.sin(0.01)
    rotation = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
    params = _constant_params(alpha)
    anchor = np.zeros_like(pos)
    frames = []
    for k in range(n_frames):
        t = k * 200. / 59
        frames.append((tuple(names), pos.copy(), anchor.copy(), t))
        fixed = rng.choice(n_cells, 2, replace=False)
        moving = np.ones(n_cells, dtype=bool)
        moving[fixed] = False
        drift = pos @ rotation.T - pos
        drift[~moving] = 0.
        disp, _ = repulsion.repulsion_displacement(pos, t, np.flatnonzero(moving), params)
        next_pos = pos + drift + disp + rng.normal(0., 0.3, pos.shape) * moving[:, None]
        next_pos -= next_pos.mean(axis=0)
        anchor = anchor + drift
        for i in fixed:
            names[i] = f"c{next_name}"
            anchor[i] = next_pos[i]
            next_name += 1
        pos = next_pos
    return tuple(
        repulsion.FitFrame(
            embryo, k, t, names, true_pos + rng.normal(0., sigma_obs, true_pos.shape),
            anchor, np.ones(n_cells, dtype=bool),
        )
        for k, (names, true_pos, anchor, t) in enumerate(frames)
    )


def _synthetic_inputs(dataset, alpha, sigma_obs):
    rng = np.random.default_rng(1000 + dataset)
    return _fit_data(*(_simulate_embryo(rng, f"E{i:02}", alpha, sigma_obs) for i in range(13)))


def _synthetic_fit_table(alpha, sigma_obs, n_boot):
    fits = [
        repulsion.fit_repulsion(_synthetic_inputs(i, alpha, sigma_obs), n_boot=n_boot, r0_override=_constant_table())
        for i in range(20)
    ]
    primary = np.array([fit.alpha for fit in fits])
    instant = np.array([fit.sensitivities["inst_multiforce_nonsister"]["alpha"] for fit in fits])
    ci_contains_zero = sum(fit.alpha_ci[0] <= 0 <= fit.alpha_ci[1] for fit in fits)
    within_25 = int(np.count_nonzero(np.abs(primary - alpha) <= 0.25 * alpha))
    print(json.dumps({
        "alpha_true": alpha, "sigma_obs": sigma_obs, "mean": primary.mean(),
        "range": [primary.min(), primary.max()], "instant_mean": instant.mean(), "within_25": within_25,
        "instant_over_lag_mean": (instant / primary).mean(), "ci_contains_zero": ci_contains_zero,
    }))
    return primary, instant, within_25, ci_contains_zero


def test_m2_repulsion_Y1_positive_alpha_recovery():
    start = perf_counter()
    primary, instant, within_25, _ = _synthetic_fit_table(0.8, 0.25, n_boot=200)
    _synthetic_fit_table(0.8, 0.5, n_boot=200)
    inferred_r0 = repulsion.fit_repulsion(_synthetic_inputs(0, 0.8, 0.25), n_boot=200)
    print(json.dumps({"estimated_r0_alpha": inferred_r0.alpha, "elapsed_seconds": perf_counter() - start}))
    assert primary.mean() == pytest.approx(0.8, rel=0.10)
    assert within_25 >= 16
    assert instant.mean() > primary.mean()


def test_m2_repulsion_Y2_null_alpha_bootstrap_coverage():
    start = perf_counter()
    covered = [_synthetic_fit_table(0., sigma_obs, n_boot=2000)[3] for sigma_obs in (0.25, 0.5)]
    print(json.dumps({"elapsed_seconds": perf_counter() - start}))
    assert all(n >= 17 for n in covered), covered


def test_m2_repulsion_Y3_rollout_separates_close_pairs_without_oscillation():
    first = 10. * np.arange(8)
    second = first + np.linspace(0.45, 0.9, num=8)
    pos = _line(np.column_stack((first, second)).ravel())
    pos -= pos.mean(axis=0)
    moving = np.setdiff1d(np.arange(16), [0, 2])
    params = _constant_params()
    distance_history = [np.diff(pos[:, 0])[::2]]
    for k in range(40):
        disp, _ = repulsion.repulsion_displacement(pos, float(k), moving, params)
        assert np.linalg.norm(disp, axis=1).max() <= 2. + 1e-12
        pos += disp
        pos -= pos.mean(axis=0)
        assert np.isfinite(pos).all()
        assert np.linalg.norm(pos.mean(axis=0)) < 1e-12
        distance_history.append(np.diff(pos[:, 0])[::2])
    distances = np.array(distance_history)
    # Each pair is confined to its own interval, so both cells have the same nearest neighbor distance.
    counts = 2 * np.count_nonzero(distances < 2., axis=1)
    assert np.all(np.diff(counts[1:]) <= 0)
    assert counts[-1] < counts[0]
    signs = np.sign(np.diff(distances, axis=0))
    assert not np.any((signs[:-2] == signs[2:]) & (signs[:-2] * signs[1:-1] < 0))
    print(json.dumps({"overlap_initial": counts[0] / 16, "overlap_final": counts[-1] / 16}))
