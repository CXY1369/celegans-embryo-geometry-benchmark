"""U21 checks for the short-range exclusion map and its step ordering."""

import numpy as np
import pandas as pd
import pytest
import torch
from types import SimpleNamespace

from embryo4d.models import migration
from embryo4d.models.features import CellAttrs, DivisionRecord, FrameState, encode_frame
from embryo4d.models.generator import M2Generator
from embryo4d.models.networks import collate_frames
from embryo4d.models.repulsion import RepulsionFit


def _line(x):
    points = np.column_stack((x, np.zeros((len(x), 2))))
    return points - points.mean(axis=0) if len(points) else points


def _params(radius=2.0):
    from embryo4d.models.exclusion import ExclusionParams

    return ExclusionParams(np.array([10.0]), np.array([radius]))


def _state(x, frame=17, keys=("P1", "EMS", "ABa", "ABp")):
    attrs = CellAttrs(keys, np.full(len(keys), 2), np.zeros(len(keys)), np.ones(len(keys), dtype=bool))
    return FrameState("syn", frame, float(frame), attrs, _line(x))


def test_m2_exclusion_PI01_each_cell_moves_one_quarter_of_the_gap():
    from embryo4d.models.exclusion import apply_exclusion

    out, stats = apply_exclusion(_line([0.0, 1.0]), 10.0, _params())
    np.testing.assert_array_equal(out, _line([0.0, 1.5]))
    np.testing.assert_array_equal(out.mean(axis=0), np.zeros(3))
    assert stats == {
        "n_active_pairs": 1, "n_moved_cells": 2, "n_clipped": 0,
        "n_skipped_pairs": 0, "n_skip_listed": 0, "disp_rms": 0.25, "disp_p99": 0.25,
    }


def test_m2_exclusion_PI02_clips_the_accumulated_push_before_recentering():
    from embryo4d.models.exclusion import apply_exclusion

    # A ring of six neighbours pushes the first point in the -x direction.
    x, radius = 0.79, 0.71
    angles = np.arange(6) * np.pi / 3
    radial = np.column_stack((np.cos(angles), np.sin(angles)))
    pos = np.vstack((np.zeros(3), np.column_stack((np.full(6, x), radius * radial))))
    pos -= pos.mean(axis=0)
    distance = np.hypot(x, radius)
    pair_push = 0.25 * (2.0 - distance)
    ring_x = pair_push * x / distance
    ring_sines = np.sin(np.arange(1, 6) * np.pi / 6)
    ring_push = np.sum(0.25 * (2.0 - 2.0 * radius * ring_sines) * ring_sines)
    ring_radius = pair_push * radius / distance + ring_push
    assert 6 * ring_x > 1.0 and np.hypot(ring_x, ring_radius) < 1.0

    # Only the first point clips. The other six recover the original shift and
    # direction independently of the final recentering.
    want_disp = np.vstack(([-1.0, 0.0, 0.0], np.column_stack((np.full(6, ring_x), ring_radius * radial))))
    want = pos + want_disp - want_disp.mean(axis=0)
    out, stats = apply_exclusion(pos, 10.0, _params())
    np.testing.assert_allclose(out, want, rtol=0, atol=1e-14)
    np.testing.assert_allclose(out.mean(axis=0), 0.0, rtol=0, atol=1e-14)
    assert stats["n_clipped"] == 1
    assert stats["disp_p99"] == pytest.approx(np.percentile(np.linalg.norm(want_disp, axis=1), 99))


def test_m2_exclusion_PI03_birth_sisters_skip_only_their_own_active_edge():
    from embryo4d.models.exclusion import apply_exclusion

    pos = _line([0.0, 1.0, 8.0, 9.0])
    skip = np.array([[1, 0]])
    skipped, stats = apply_exclusion(pos, 10.0, _params(), skip)
    np.testing.assert_array_equal(skipped, pos + _line([0.0, 0.0, -0.25, 0.25]))
    assert stats["n_skipped_pairs"] == stats["n_skip_listed"] == 1
    assert stats["n_active_pairs"] == 1
    restored, _ = apply_exclusion(pos, 11.0, _params(), None)
    np.testing.assert_array_equal(restored, pos + _line([-0.25, 0.25, -0.25, 0.25]))
    only_sisters = _line([0.0, 1.0])
    out, stats = apply_exclusion(only_sisters, 10.0, _params(), skip)
    np.testing.assert_array_equal(out, only_sisters)
    assert stats["n_skipped_pairs"] == stats["n_skip_listed"] == 1
    assert stats["n_active_pairs"] == stats["n_moved_cells"] == 0

    for empty_graph in (_line([]), _line([1.0]), _line([0.0, 2.0]), _line([0.0, 1e-6])):
        out, stats = apply_exclusion(empty_graph, 10.0, _params(), np.empty((0, 2), dtype=int))
        np.testing.assert_array_equal(out, empty_graph)
        assert out is not empty_graph
        assert not any(stats.values())


def test_m2_exclusion_PI04_finds_newborn_pairs_by_original_frame_number():
    from embryo4d.models.exclusion import (
        birth_sister_pairs_sampled, birth_sister_pairs_truth, sisters_by_train_frame,
    )

    state = _state([0.0, 1.0, 8.0, 9.0])
    later = _state([0.0, 1.0, 8.0, 9.0], frame=18)
    events = pd.DataFrame(
        [
            ("syn", 16, 0.0, "P1", "EMS"),
            ("syn", 17, 0.0, "P1", "EMS"),
            ("syn", 17, 16.3, "ABp", "ABa"),
            ("syn", 17, 16.3, "MS", "E"),
            ("another", 17, 16.3, "P1", "EMS"),
        ],
        columns=["embryo", "birth_frame", "t_div_min", "daughter_1", "daughter_2"],
    )
    np.testing.assert_array_equal(birth_sister_pairs_sampled(5, 2), [[5, 6], [7, 8]])
    assert birth_sister_pairs_sampled(5, 0).shape == (0, 2)
    by_embryo = dict(tuple(events.groupby("embryo")))
    pairs = birth_sister_pairs_truth(state, by_embryo)
    np.testing.assert_array_equal(np.sort(pairs, axis=1), [[2, 3]])
    assert birth_sister_pairs_truth(later, by_embryo).shape == (0, 2)
    by_frame = sisters_by_train_frame(SimpleNamespace(frames=(state, later)), SimpleNamespace(events=events))
    assert set(by_frame) == {0}
    np.testing.assert_array_equal(by_frame[0], pairs)


def test_m2_exclusion_PI05_reuses_training_radius_table_and_endpoint_values():
    from embryo4d.models.exclusion import apply_exclusion, exclusion_params_from_fit

    fit = RepulsionFit(
        r0_mid_t=(10.0, 30.0), r0_um=(2.0, 4.0), alpha=0.6, alpha_ci=(0.5, 0.7),
        iv_denominator=1.0, n_pairs=10, dropped={}, n_coincident=0, sensitivities={},
        boot_alphas=(), n_boot=0, boot_seed=19, train_embryos=("syn",), input_sha256="", stop_reasons=(),
    )
    params = exclusion_params_from_fit(fit)
    np.testing.assert_array_equal(params.r0_mid_t, fit.r0_mid_t)
    np.testing.assert_array_equal(params.r0_um, fit.r0_um)
    assert params.metadata() == {
        "form": "short_range_exclusion_v1", "percentile": 10, "relax": 0.5, "cap_frac": 0.5,
        "knn": 6, "iters": 1, "skip_newborn_sisters": True,
        "r_table": {"mid_t_min": [10.0, 30.0], "d_um": [2.0, 4.0]},
    }
    for time, distance in [(0.0, 1.5), (20.0, 2.0), (50.0, 2.5)]:
        out, _ = apply_exclusion(_line([0.0, 1.0]), time, params)
        np.testing.assert_array_equal(out, _line([0.0, distance]))


@pytest.mark.parametrize("sigma_aug", [0.5, 0.0])
def test_m2_exclusion_PI06_augmented_migration_features_change_targets_and_rng_do_not(monkeypatch, sigma_aug):
    from embryo4d.models.anchor import DeviationSet
    from embryo4d.models.exclusion import apply_exclusion
    from embryo4d.models.features import DivisionSamples, MigrationSamples, TrainingSet

    state = _state([0.0, 0.5, 8.0, 8.5])
    cells = np.arange(4)
    delta = np.arange(12, dtype=np.float64).reshape(4, 3) / 10.0
    sigma_z = np.array([0.5, 1.0, 2.0])
    axes = np.array([20.0, 15.0, 12.0])
    no_i, no_v = np.empty(0, dtype=np.int64), np.empty((0, 3))
    train = TrainingSet(
        "B2", "centered", ("syn",), (state,), MigrationSamples(np.zeros(4, dtype=np.int64), cells, delta),
        DivisionSamples(no_i, no_i, no_v, no_v), axes, sigma_z,
    )
    anchors = np.zeros_like(state.pos)
    deviation = DeviationSet((anchors,), delta, np.ones(4, dtype=bool), sigma_z, {})
    params = _params(radius=3.0)
    skip = np.array([[2, 3]])
    calls = []

    def record_encode(*args, pos, **kwargs):
        calls.append(pos.copy())
        return encode_frame(*args, pos=pos, **kwargs)

    monkeypatch.setattr(migration, "encode_frame", record_encode)
    old_rng, pi_rng, independent_rng = (np.random.default_rng(11) for _ in range(3))
    old = migration.make_migration_batch(train, np.array([0]), "C2", sigma_aug, old_rng, deviation=deviation)
    projected = migration.make_migration_batch(
        train, np.array([0]), "C2", sigma_aug, pi_rng, deviation=deviation,
        exclusion=params, sisters_by_frame={0: skip},
    )
    noise = independent_rng.normal(0.0, sigma_aug, size=state.pos.shape) if sigma_aug else 0.0
    raw = state.pos + noise
    centered = raw - raw.mean(axis=0)
    want, stats = apply_exclusion(centered, state.t_min, params, skip)
    np.testing.assert_array_equal(calls[1], want)
    assert stats["n_skipped_pairs"] == stats["n_moved_cells"] / 2 == 1
    assert np.max(np.abs(want - centered)) > 0.0
    np.testing.assert_array_equal(projected[3].numpy(), old[3].numpy())

    # Independently construct the old one-frame batch, including calls to its RNG.
    features = encode_frame(state, "C2", axes, pos=raw)
    tau = torch.full((4,), independent_rng.uniform(0.0, 1.0), dtype=torch.float32)
    z = torch.as_tensor(independent_rng.normal(size=(4, 3)) * sigma_z, dtype=torch.float32)
    target = torch.as_tensor(delta, dtype=torch.float32)
    y = ((1.0 - tau[:, None]) * z + tau[:, None] * target) / torch.as_tensor(sigma_z, dtype=torch.float32)
    extra = torch.cat((
        y, tau[:, None], torch.ones((4, 1)), torch.as_tensor(features.x_rel / 10.0, dtype=torch.float32),
    ), dim=1)
    for name, value in vars(collate_frames([features])).items():
        actual = getattr(old[0], name)
        if value is None:
            assert actual is None
        else:
            assert torch.equal(actual, value)
    for actual, expected in zip(old[1:], (extra, torch.arange(4), target, tau, z), strict=True):
        assert torch.equal(actual, expected)
    assert old_rng.bit_generator.state == pi_rng.bit_generator.state == independent_rng.bit_generator.state


def test_m2_exclusion_PI07_step_projects_after_birth_and_restores_sister_push(monkeypatch):
    from embryo4d.models.exclusion import apply_exclusion

    frame = _state([0.0, 1.0, 5.5], frame=0, keys=("P1", "EMS", "AB"))
    gen = M2Generator("C2", "m2", "m2", 0, 56, ["syn"], base_c=50)
    gen.envelope_axes = np.ones(3) * 10
    gen.migration_op = SimpleNamespace(sample=lambda features, kept_idx, rng, **kwargs: np.zeros((len(kept_idx), 3)))
    daughters = np.array([[5.0, 0.0, 0.0], [6.0, 0.0, 0.0]]) - np.array([6.5 / 3.0, 0.0, 0.0])
    monkeypatch.setattr(gen, "_sample_m2_divisions", lambda *args, **kwargs: (daughters[:1], daughters[1:]))
    divisions = [DivisionRecord(0.5, "AB", ("ABa", "ABp"))]

    base = gen._step(frame, divisions, [], gen._make_rngs(31))
    gen.pi_params = _params()
    projected = gen._step(frame, divisions, [], gen._make_rngs(31))
    expected, _ = apply_exclusion(base.pos, base.t_min, gen.pi_params, np.array([[2, 3]]))
    assert projected.attrs.keys == ("P1", "EMS", "ABa", "ABp")
    np.testing.assert_array_equal(projected.pos, expected)
    np.testing.assert_allclose(projected.pos, base.pos + _line([-0.25, 0.25, 0.0, 0.0]), atol=1e-14, rtol=0)
    assert projected.pos[3, 0] - projected.pos[2, 0] == pytest.approx(1.0)

    after_birth = gen._step(projected, [], [], gen._make_rngs(32))
    np.testing.assert_allclose(
        after_birth.pos, projected.pos + _line([-0.125, 0.125, -0.25, 0.25]), atol=1e-14, rtol=0,
    )
