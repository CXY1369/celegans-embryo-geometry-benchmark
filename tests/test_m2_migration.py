"""3b-1 tests for conditional-flow migration."""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from embryo4d.models.features import (
    CellAttrs,
    DivisionSamples,
    FrameState,
    MigrationSamples,
    TrainingSet,
    encode_frame,
    torch_frame_features,
)
from embryo4d.models.anchor import DeviationSet
from embryo4d.models.anchor import SyntheticAnchor, build_deviation_set
from embryo4d.baselines.base import TrainTables
from embryo4d.models.division import DivisionNet
from embryo4d.models.migration import (
    C_MIGRATION_BATCH_FRAMES,
    MIGRATION_BATCH_SIZE,
    MigrationNet,
    MigrationOperator,
    make_migration_batch,
)
from embryo4d.models.networks import TorchFeatures, collate_frames


def _train(group: str, n_frames: int = 6) -> TrainingSet:
    keys = (
        ("AB", "P1", "EMS", "P2", "ABa", "ABp", "ABal", "ABar")
        if group in {"B2", "C2"}
        else ("ABa", "ABp", "EMS", "P2", "ABa.c0", "ABa.c1", "ABp.c0", "ABp.c1")
    )
    attrs = CellAttrs(
        keys,
        np.asarray([2] * 4 + [3] * 4, dtype=np.int64),
        np.asarray([np.nan] * 4 + [5.0] * 4),
        np.asarray([True] * 4 + [False] * 4),
    )
    rng = np.random.default_rng(7)
    frames = []
    frame_idx = []
    cell_idx = []
    delta = []
    for frame in range(n_frames):
        pos = rng.normal(size=(8, 3)) + frame * np.array([0.1, -0.04, 0.02])
        pos -= pos.mean(axis=0)
        frames.append(FrameState("syn", frame, float(frame), attrs, pos))
        if frame + 1 < n_frames:
            for cell in range(8):
                frame_idx.append(frame)
                cell_idx.append(cell)
                delta.append([0.1 + 0.01 * cell, -0.05 + 0.005 * cell, 0.02 + 0.003 * cell])
    delta_a = np.asarray(delta, dtype=np.float64)
    empty_i = np.empty(0, dtype=np.int64)
    empty_v = np.empty((0, 3), dtype=np.float64)
    return TrainingSet(
        "B2" if group in {"B2", "C2"} else "B1",
        "centered",
        ("syn",),
        tuple(frames),
        MigrationSamples(np.asarray(frame_idx), np.asarray(cell_idx), delta_a),
        DivisionSamples(empty_i, empty_i, empty_v, empty_v),
        np.asarray([20.0, 15.0, 12.0]),
        delta_a.std(axis=0, ddof=0),
    )


def test_m2_migration_01_batch_order_and_c_frame_tau() -> None:
    train = _train("A")
    batch = np.asarray([16, 0, 9, 1], dtype=np.int64)
    tf, extra, moving_rows, target, tau, z = make_migration_batch(
        train, batch, "A", 0.0, np.random.default_rng(11)
    )
    ordered = np.asarray([0, 1, 9, 16])
    expected = train.migration.delta[ordered]
    np.testing.assert_allclose(target.numpy(), expected, rtol=0.0, atol=1e-7)
    np.testing.assert_array_equal(moving_rows.numpy(), np.arange(4))
    expected_x = np.vstack([
        encode_frame(train.frames[0], "A", train.envelope_axes).x_rel[[0, 1]],
        encode_frame(train.frames[1], "A", train.envelope_axes).x_rel[[1]],
        encode_frame(train.frames[2], "A", train.envelope_axes).x_rel[[0]],
    ])
    np.testing.assert_allclose(tf.x_rel.numpy(), expected_x, atol=1e-6)
    assert extra.shape == (4, 4)
    assert tau.shape == (4,)
    assert z.shape == (4, 3)

    ctrain = _train("C2")
    ctf, cextra, crows, _, ctau, _ = make_migration_batch(
        ctrain, np.asarray([1, 0]), "C2", 0.0, np.random.default_rng(11)
    )
    assert ctf.nbr is not None and cextra.shape[1] == 5
    assert crows.shape == (16,)
    assert torch.all(ctau[:8] == ctau[0])
    assert torch.all(ctau[8:] == ctau[8])
    assert float(ctau[0]) != float(ctau[8])
    for group in ("A", "B1"):
        train = _train(group)
        _, _, _, _, tau, _ = make_migration_batch(
            train, np.asarray([0, 1, 2, 3]), group, 0.0, np.random.default_rng(11)
        )
        assert not torch.all(tau == tau[0])


def test_m2_migration_02_torch_features_match_numpy_features_off_origin() -> None:
    train = _train("C2")
    state = train.frames[0]
    pos = torch.as_tensor(state.pos + np.array([5.0, -3.0, 2.0]), dtype=torch.float32)
    got = torch_frame_features(state.attrs, state.t_min, pos, "C2", train.envelope_axes)
    want = collate_frames([encode_frame(state, "C2", train.envelope_axes, pos=pos.numpy())])
    for name in ("x_rel", "scalars", "b2_root", "b2_letters", "b2_special", "nbr"):
        torch.testing.assert_close(getattr(got, name), getattr(want, name), rtol=0.0, atol=1e-6)


def test_m2_migration_03_mean_path_still_consumes_z() -> None:
    class ZeroNet(torch.nn.Module):
        def forward(self, tf, extra):
            return torch.zeros((tf.x_rel.shape[0], 3), dtype=torch.float32)

    train = _train("A")
    op = MigrationOperator("A")
    op.net = ZeroNet()
    op.sigma_z = train.sigma_z.copy()
    feat = encode_frame(train.frames[0], "A", train.envelope_axes)
    a_gen = torch.Generator().manual_seed(12)
    b_gen = torch.Generator().manual_seed(12)
    np.testing.assert_array_equal(op.sample(feat, np.arange(8), a_gen, z_scale=0.0), np.zeros((8, 3)))
    assert not np.array_equal(op.sample(feat, np.arange(8), b_gen, z_scale=1.0), np.zeros((8, 3)))
    torch.testing.assert_close(a_gen.get_state(), b_gen.get_state())


def test_m2_migration_04_fit_is_deterministic_and_checks_is_moving() -> None:
    train = _train("A")
    a = MigrationOperator("A", hidden=8)
    b = MigrationOperator("A", hidden=8)
    assert a.fit(train, 0.0, 2, seed=19) == b.fit(train, 0.0, 2, seed=19)
    assert a.net is not None and b.net is not None
    for key, value in a.net.state_dict().items():
        torch.testing.assert_close(value, b.net.state_dict()[key], rtol=0.0, atol=0.0)
    bad = dataclasses.replace(
        train,
        migration=MigrationSamples(
            train.migration.frame_idx[:-1],
            train.migration.cell_idx[:-1],
            train.migration.delta[:-1],
        ),
    )
    with pytest.raises(ValueError, match="syn frame"):
        MigrationOperator("A", hidden=8).fit(bad, 0.0, 1, seed=19)


def _sixteen_cell_state(group: str) -> FrameState:
    if group in {"B2", "C2"}:
        keys = (
        "AB", "P1", "EMS", "P2", "MS", "C", "D", "P3",
            "P4", "E", "ABa", "ABp", "ABaa", "ABap", "ABpa", "ABpp",
        )
    else:
        keys = tuple(f"cell{i}" for i in range(16))
    rng = np.random.default_rng(17)
    pos = rng.normal(size=(16, 3))
    pos -= pos.mean(axis=0)
    attrs = CellAttrs(
        keys,
        np.zeros(16, dtype=np.int64),
        np.zeros(16, dtype=np.float64),
        np.ones(16, dtype=bool),
    )
    return FrameState("syn", 0, 0.0, attrs, pos)


def _fit_training_set(group: str, kind: str, n_frames: int = 400) -> TrainingSet:
    state = _sixteen_cell_state(group)
    rng = np.random.default_rng(20261220 + (0 if kind == "constant" else 1))
    frames = []
    frame_idx = []
    cell_idx = []
    deltas = []
    beta = np.asarray([-0.2, -0.2, -0.2], dtype=np.float64)
    noise_std = np.asarray([0.3, 0.3, 0.3], dtype=np.float64)
    if kind == "constant":
        base_positions = rng.normal(0.0, 2.0, size=(16, 3))
        base_positions -= base_positions.mean(axis=0, keepdims=True)
        positions = np.repeat(base_positions[None, :, :], n_frames, axis=0)
        step_mean = np.asarray([0.5, -0.4, 0.3], dtype=np.float64)
        step_noise = rng.normal(0.0, [0.4, 0.3, 0.2], size=(n_frames - 1, 16, 3))
        step_values = step_mean + step_noise
    else:
        positions = np.empty((n_frames, 16, 3), dtype=np.float64)
        positions[0] = rng.normal(0.0, 0.75, size=(16, 3))
        positions[0] -= positions[0].mean(axis=0, keepdims=True)
        step_values = np.empty((n_frames - 1, 16, 3), dtype=np.float64)
        for frame in range(n_frames - 1):
            next_pos = positions[frame] + beta * positions[frame] + rng.normal(0.0, noise_std, size=(16, 3))
            next_pos -= next_pos.mean(axis=0, keepdims=True)
            step_values[frame] = next_pos - positions[frame]
            positions[frame + 1] = next_pos
    for frame in range(n_frames):
        frames.append(FrameState("syn", frame, float(frame), state.attrs, positions[frame]))
        if frame + 1 < n_frames:
            for cell in range(16):
                frame_idx.append(frame)
                cell_idx.append(cell)
                deltas.append(step_values[frame, cell])
    delta = np.asarray(deltas, dtype=np.float64)
    return TrainingSet(
        "B2" if group in {"B2", "C2"} else "B1",
        "centered",
        ("syn",),
        tuple(frames),
        MigrationSamples(np.asarray(frame_idx), np.asarray(cell_idx), delta),
        DivisionSamples(np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64), np.empty((0, 3)), np.empty((0, 3))),
        np.asarray([10.0, 11.0, 12.0]),
        delta.std(axis=0, ddof=0),
    )


@pytest.mark.parametrize("group", ["A", "C2"])
def test_m2_migration_05_synthetic_constant_velocity_mean_and_variance(group: str) -> None:
    state = _sixteen_cell_state(group)
    feats = encode_frame(state, group, np.asarray([10.0, 11.0, 12.0]))
    mean = np.asarray([0.2, -0.1, 0.05], dtype=np.float64)
    sigma = np.asarray([0.4, 0.3, 0.2], dtype=np.float64)

    class ConstantVelocity(torch.nn.Module):
        def forward(self, tf, extra):
            return torch.as_tensor(mean / sigma, dtype=torch.float32).expand(tf.x_rel.shape[0], -1)

    op = MigrationOperator(group, hidden=8)
    op.net = ConstantVelocity()
    op.sigma_z = sigma
    samples = np.stack(
        [op.sample(feats, np.arange(16), torch.Generator().manual_seed(seed)) for seed in range(512)],
        axis=0,
    )
    np.testing.assert_allclose(samples.mean(axis=(0, 1)), mean, atol=0.08)
    np.testing.assert_allclose(samples.std(axis=(0, 1), ddof=0), sigma, atol=0.08)


def test_m2_migration_06_sigma_z_is_population_std_of_training_rows() -> None:
    train = _train("A")
    op = MigrationOperator("A", hidden=8)
    op.fit(train, 0.0, 1, seed=13)
    np.testing.assert_array_equal(op.sigma_z, train.migration.delta.std(axis=0, ddof=0))
    assert not np.array_equal(op.sigma_z, train.migration.delta.std(axis=0, ddof=1))


@pytest.mark.parametrize("group", ["A", "C2"])
def test_m2_migration_07_synthetic_ou_response_is_in_range(group: str) -> None:
    state = _sixteen_cell_state(group)
    envelope_axes = np.asarray([10.0, 11.0, 12.0])
    beta = np.asarray([-0.0426, -0.0456, -0.0235], dtype=np.float64)
    sigma = np.ones(3, dtype=np.float64)

    class OUNet(torch.nn.Module):
        def forward(self, tf, extra):
            out = torch.zeros((tf.x_rel.shape[0], 3), dtype=torch.float32)
            return out + tf.x_rel * torch.as_tensor(beta, dtype=torch.float32)

    op = MigrationOperator(group, hidden=8)
    op.net = OUNet()
    op.sigma_z = sigma
    moving = np.arange(16, dtype=np.int64)
    slope = np.zeros(3, dtype=np.float64)
    for direction in range(3):
        plus = state.pos.copy()
        minus = state.pos.copy()
        plus[0, direction] += 1.0
        minus[0, direction] -= 1.0
        plus_value = op.sample(
            encode_frame(state, group, envelope_axes, pos=plus), moving,
            torch.Generator().manual_seed(5), z_scale=0.0,
        )[0]
        minus_value = op.sample(
            encode_frame(state, group, envelope_axes, pos=minus), moving,
            torch.Generator().manual_seed(5), z_scale=0.0,
        )[0]
        slope[direction] = (plus_value[direction] - minus_value[direction]) / 2.0
    assert np.all(slope >= np.minimum(0.6 * beta, 1.4 * beta))
    assert np.all(slope <= np.maximum(0.6 * beta, 1.4 * beta))


def _d7_deviation_training(group: str = "B2", n_frames: int = 400) -> tuple[TrainingSet, SyntheticAnchor]:
    state = _sixteen_cell_state(group)
    rng = np.random.default_rng(20261130)
    n_cells = len(state.attrs.keys)
    mu0 = rng.normal(0.0, 2.0, size=(n_cells, 3))
    mu0 -= mu0.mean(axis=0, keepdims=True)
    velocity = rng.normal(0.0, 0.05, size=(n_cells, 3))
    velocity -= velocity.mean(axis=0, keepdims=True)
    beta = np.full(3, -0.2, dtype=np.float64)
    frames: list[FrameState] = []
    frame_idx: list[int] = []
    cell_idx: list[int] = []
    deltas: list[np.ndarray] = []
    mu_table: dict[int, np.ndarray] = {}
    deviation = rng.normal(0.0, 0.8, size=(n_cells, 3))
    deviation -= deviation.mean(axis=0, keepdims=True)
    positions: list[np.ndarray] = []
    for frame in range(n_frames):
        mu = mu0 + velocity * (frame - 200)
        mu -= mu.mean(axis=0, keepdims=True)
        mu_table[frame] = mu.copy()
        position = mu + deviation
        position -= position.mean(axis=0, keepdims=True)
        positions.append(position.copy())
        frames.append(FrameState("syn", frame, float(frame), state.attrs, position.copy()))
        if frame + 1 < n_frames:
            next_deviation = deviation + beta[None, :] * deviation + rng.normal(0.0, 0.3, size=(n_cells, 3))
            next_mu = mu0 + velocity * (frame + 1 - 200)
            next_mu -= next_mu.mean(axis=0, keepdims=True)
            next_position = next_mu + next_deviation
            next_position -= next_position.mean(axis=0, keepdims=True)
            for cell in range(n_cells):
                frame_idx.append(frame)
                cell_idx.append(cell)
                deltas.append(next_position[cell] - position[cell])
            deviation = next_deviation
    delta = np.asarray(deltas, dtype=np.float64)
    train = TrainingSet(
        "B2", "centered", ("syn",), tuple(frames),
        MigrationSamples(np.asarray(frame_idx), np.asarray(cell_idx), delta),
        DivisionSamples(np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64), np.empty((0, 3)), np.empty((0, 3))),
        np.asarray([25.0, 17.0, 15.0]), delta.std(axis=0, ddof=0),
    )
    return train, SyntheticAnchor(mu_table, tuple(state.attrs.keys))


@pytest.mark.slow
@pytest.mark.parametrize("group", ["B2", "C2"])
def test_m2_migration_D7_deviation_fit_recovers_reply_response(group: str) -> None:
    train, anchor = _d7_deviation_training(group)
    deviation = build_deviation_set(train, {"syn": anchor})
    operator = MigrationOperator(group, hidden=64, deviation_input=True)
    epochs = 600 if group == "B2" else 100
    if group == "B2":
        steps = math.ceil(len(train.migration.delta) / MIGRATION_BATCH_SIZE) * epochs
        assert steps >= 1000
    else:
        n_frames = len(np.unique(train.migration.frame_idx))
        steps = math.ceil(n_frames / C_MIGRATION_BATCH_FRAMES) * epochs
        assert steps >= 4000
    losses = operator.fit(train, 0.0, epochs, seed=20261231, deviation=deviation)
    assert operator.net is not None
    beta = np.full(3, -0.2, dtype=np.float64)
    rng = np.random.default_rng(20270101)
    slopes: list[np.ndarray] = []
    attrs = train.frames[0].attrs

    def sample_many(state: FrameState, cell: int, pos: np.ndarray, seed: int) -> np.ndarray:
        features = encode_frame(state, group, train.envelope_axes, pos=pos)
        anchor_raw = anchor.table[frame]
        anchor_one = anchor_raw - anchor_raw.mean(axis=0, keepdims=True)
        if group == "C2":
            tf = collate_frames([features] * 64)
            moving_idx = np.asarray([offset * len(attrs.keys) + cell for offset in range(64)], dtype=np.int64)
            anchor_batch = torch.as_tensor(np.tile(anchor_one, (64, 1)), dtype=torch.float32)
        else:
            selected = features.x_rel[[cell]]
            selected_scalars = features.scalars[[cell]]
            tf_one = collate_frames([
                type(features)(
                    selected,
                    selected_scalars,
                    None if features.b1_ancestor is None else features.b1_ancestor[[cell]],
                    None if features.b2_root is None else features.b2_root[[cell]],
                    None if features.b2_letters is None else features.b2_letters[[cell]],
                    None if features.b2_special is None else features.b2_special[[cell]],
                    None,
                )
            ])
            tf = TorchFeatures(
                x_rel=tf_one.x_rel.repeat((64, 1)),
                scalars=tf_one.scalars.repeat((64, 1)),
                b1_ancestor=None if tf_one.b1_ancestor is None else tf_one.b1_ancestor.repeat((64, 1)),
                b2_root=None if tf_one.b2_root is None else tf_one.b2_root.repeat(64),
                b2_letters=None if tf_one.b2_letters is None else tf_one.b2_letters.repeat((64, 1)),
                b2_special=None if tf_one.b2_special is None else tf_one.b2_special.repeat(64),
                nbr=None,
            )
            moving_idx = np.arange(64, dtype=np.int64)
            anchor_batch = torch.as_tensor(np.repeat(anchor_one[[cell]], 64, axis=0), dtype=torch.float32)
        with torch.no_grad():
            return operator._sample_torch(
                tf, moving_idx, torch.Generator().manual_seed(seed), anchor_cen=anchor_batch
            ).detach().cpu().numpy()

    for axis in range(3):
        slopes.clear()
        for sample_no in range(64):
            frame = 350 + (sample_no % 50)
            mu = anchor.table[frame]
            d = rng.normal(0.0, 0.8, size=(len(attrs.keys), 3))
            pos = mu + d
            pos -= pos.mean(axis=0, keepdims=True)
            state = FrameState("new", frame, float(frame), attrs, pos)
            cell = sample_no % len(attrs.keys)
            plus = pos.copy()
            minus = pos.copy()
            plus[cell, axis] += 0.5
            minus[cell, axis] -= 0.5
            plus_value = sample_many(state, cell, plus, 7000 + sample_no)
            minus_value = sample_many(state, cell, minus, 7000 + sample_no)
            slopes.append((plus_value[:, axis].mean() - minus_value[:, axis].mean()) / (2.0 * 0.5 * (1.0 - 1.0 / len(attrs.keys))))
        estimated = np.asarray(slopes)
        slope = float(np.mean(estimated))
        assert min(0.6 * beta[axis], 1.4 * beta[axis]) <= slope <= max(0.6 * beta[axis], 1.4 * beta[axis]), (
            f"group={group} axis={axis} beta_hat={slope} steps={steps} "
            f"losses_first_last={losses[0], losses[-1]}"
        )


def _position_probe_batches(train: TrainingSet, group: str) -> list[tuple[FrameState, int, np.ndarray]]:
    attrs = train.frames[0].attrs
    rng = np.random.default_rng(20270101)
    result = []
    for sample_no in range(64):
        frame = 400 + (sample_no % 50)
        pos = rng.normal(0.0, 0.8, size=(len(attrs.keys), 3))
        pos -= pos.mean(axis=0, keepdims=True)
        result.append((FrameState("new", frame, float(frame), attrs, pos), sample_no % len(attrs.keys), pos))
    return result


def _sample_position_many(operator: MigrationOperator, state: FrameState, group: str, cell: int, pos: np.ndarray, seed: int) -> np.ndarray:
    features = encode_frame(state, group, np.asarray([10.0, 11.0, 12.0]), pos=pos)
    if group == "C2":
        tf = collate_frames([features] * 64)
        moving = np.asarray([offset * len(state.attrs.keys) + cell for offset in range(64)], dtype=np.int64)
    else:
        selected = features.x_rel[[cell]]
        tf_one = collate_frames([type(features)(
            selected,
            features.scalars[[cell]],
            None if features.b1_ancestor is None else features.b1_ancestor[[cell]],
            None if features.b2_root is None else features.b2_root[[cell]],
            None if features.b2_letters is None else features.b2_letters[[cell]],
            None if features.b2_special is None else features.b2_special[[cell]],
            None,
        )])
        tf = TorchFeatures(
            x_rel=tf_one.x_rel.repeat((64, 1)),
            scalars=tf_one.scalars.repeat((64, 1)),
            b1_ancestor=None if tf_one.b1_ancestor is None else tf_one.b1_ancestor.repeat((64, 1)),
            b2_root=None if tf_one.b2_root is None else tf_one.b2_root.repeat(64),
            b2_letters=None if tf_one.b2_letters is None else tf_one.b2_letters.repeat((64, 1)),
            b2_special=None if tf_one.b2_special is None else tf_one.b2_special.repeat(64),
            nbr=None,
        )
        moving = np.arange(64, dtype=np.int64)
    with torch.no_grad():
        return operator._sample_torch(tf, moving, torch.Generator().manual_seed(seed), z_scale=0.0).detach().cpu().numpy()


@pytest.mark.slow
@pytest.mark.parametrize("group", ["A", "C2"])
def test_m2_migration_M4_synthetic_ou_fit_recovers_reply_response(group: str) -> None:
    train = _fit_training_set(group, "ou")
    epochs = 100 if group == "C2" else 600
    steps = math.ceil(len(np.unique(train.migration.frame_idx)) / C_MIGRATION_BATCH_FRAMES) * epochs if group == "C2" else math.ceil(len(train.migration.delta) / MIGRATION_BATCH_SIZE) * epochs
    assert steps >= (4000 if group == "C2" else 1000)
    operator = MigrationOperator(group, hidden=64)
    losses = operator.fit(train, 0.0, epochs, seed=20261231)
    assert operator.net is not None
    beta = -0.2
    probes = _position_probe_batches(train, group)
    estimates = []
    for axis in range(3):
        slopes = []
        for sample_no, (state, cell, pos) in enumerate(probes):
            plus = pos.copy()
            minus = pos.copy()
            plus[cell, axis] += 0.5
            minus[cell, axis] -= 0.5
            plus_value = _sample_position_many(operator, state, group, cell, plus, 7000 + sample_no)
            minus_value = _sample_position_many(operator, state, group, cell, minus, 7000 + sample_no)
            slopes.append((plus_value[:, axis].mean() - minus_value[:, axis].mean()) / (2.0 * 0.5 * (1.0 - 1.0 / 16.0)))
        estimates.append(float(np.mean(slopes)))
    assert np.all(np.asarray(estimates) >= min(0.6 * beta, 1.4 * beta)), (group, estimates, steps, losses[0], losses[-1])
    assert np.all(np.asarray(estimates) <= max(0.6 * beta, 1.4 * beta)), (group, estimates, steps, losses[0], losses[-1])


@pytest.mark.slow
@pytest.mark.parametrize("group", ["A", "C2"])
def test_m2_migration_M4b_noisy_current_uses_augmented_response(group: str) -> None:
    train = _fit_training_set(group, "ou")
    epochs = 100 if group == "C2" else 600
    steps = math.ceil(len(np.unique(train.migration.frame_idx)) / C_MIGRATION_BATCH_FRAMES) * epochs if group == "C2" else math.ceil(len(train.migration.delta) / MIGRATION_BATCH_SIZE) * epochs
    assert steps >= (4000 if group == "C2" else 1000)
    noisy = MigrationOperator(group, hidden=64)
    clean = MigrationOperator(group, hidden=64)
    noisy.fit(train, 0.5, epochs, seed=20261231, target_mode="noisy_current")
    clean.fit(train, 0.5, epochs, seed=20261231, target_mode="clean")
    assert noisy.net is not None and clean.net is not None
    beta = np.full(3, -0.2)
    sigma_eq_sq = np.asarray([np.concatenate([state.pos[:, axis] for state in train.frames]).var(ddof=0) for axis in range(3)])
    beta_a = (beta * sigma_eq_sq - 0.5**2) / (sigma_eq_sq + 0.5**2)
    estimates = []
    clean_estimates = []
    probes = _position_probe_batches(train, group)
    for axis in range(3):
        noisy_slopes = []
        clean_slopes = []
        for sample_no, (state, cell, pos) in enumerate(probes):
            plus = pos.copy()
            minus = pos.copy()
            plus[cell, axis] += 0.5
            minus[cell, axis] -= 0.5
            noisy_slopes.append((_sample_position_many(noisy, state, group, cell, plus, 7000 + sample_no)[:, axis].mean() - _sample_position_many(noisy, state, group, cell, minus, 7000 + sample_no)[:, axis].mean()) / (2.0 * 0.5 * (1.0 - 1.0 / 16.0)))
            clean_slopes.append((_sample_position_many(clean, state, group, cell, plus, 7000 + sample_no)[:, axis].mean() - _sample_position_many(clean, state, group, cell, minus, 7000 + sample_no)[:, axis].mean()) / (2.0 * 0.5 * (1.0 - 1.0 / 16.0)))
        estimates.append(float(np.mean(noisy_slopes)))
        clean_estimates.append(float(np.mean(clean_slopes)))
    estimates = np.asarray(estimates)
    clean_estimates = np.asarray(clean_estimates)
    assert np.all(estimates >= np.minimum(0.5 * beta_a, 1.5 * beta_a)), (group, estimates, beta_a)
    assert np.all(estimates <= np.maximum(0.5 * beta_a, 1.5 * beta_a)), (group, estimates, beta_a)
    assert np.all(np.abs(estimates) > 2.0 * np.abs(clean_estimates)), (group, estimates, clean_estimates)


@pytest.mark.slow
def test_m2_migration_M5_finetune_uses_only_migration_and_reduces_fixed_rollout_loss(monkeypatch) -> None:
    import embryo4d.models.migration as migration_module

    tables = TrainTables(trajectories=pd.DataFrame(), cells=pd.DataFrame(), events=pd.DataFrame(), last_frames={"syn": 9}, mode="B1")
    train = _fit_training_set("A", "constant", n_frames=10)
    operator = MigrationOperator("A", hidden=8)
    operator.fit(train, 0.0, 1, seed=20261231)
    division = _finetune_division_stub()
    division_before = {key: value.detach().clone() for key, value in division.net.state_dict().items()}
    legal, _ = operator._legal_starts(train, tables)
    starts = legal[:4]
    assert len(starts) == 4

    def rollout_loss() -> float:
        generator = torch.Generator().manual_seed(20261231)
        return float(np.mean([operator._rollout_window(train, tables, start, division, generator)[0].item() for start in starts]))

    before = rollout_loss()
    real_adamw = migration_module.AdamW
    captured: dict[str, set[int]] = {}

    def recording_adamw(parameters, *args, **kwargs):
        params = list(parameters)
        captured["ids"] = {id(parameter) for parameter in params}
        return real_adamw(params, *args, **kwargs)

    monkeypatch.setattr(migration_module, "AdamW", recording_adamw)
    op_before = {key: value.detach().clone() for key, value in operator.net.state_dict().items()}
    result = operator.finetune(tables, train, division, steps=200, n_start=4, horizon=4, seed=20261231)
    after = rollout_loss()
    assert len(result["losses"]) == 200
    assert captured["ids"] == {id(parameter) for parameter in operator.net.parameters()}
    assert all(not parameter.requires_grad for parameter in division.net.parameters())
    assert all(torch.equal(division_before[key], value) for key, value in division.net.state_dict().items())
    assert any(not torch.equal(op_before[key], value) for key, value in operator.net.state_dict().items())
    assert after < before


@pytest.mark.parametrize("group", ["A", "C2"])
def test_m2_migration_M1_real_fit_sampling_on_known_field(group: str, monkeypatch) -> None:
    import embryo4d.models.migration as migration_module

    monkeypatch.setattr(migration_module, "MIGRATION_BATCH_SIZE", 128)
    train = _fit_training_set(group, "constant")
    operator = MigrationOperator(group, hidden=64)
    operator.fit(train, 0.0, 20, seed=20261221)
    samples = []
    for frame_no in range(50):
        pos = train.frames[0].pos.copy()
        state = FrameState("new", frame_no, float(frame_no), train.frames[0].attrs, pos)
        features = encode_frame(state, group, train.envelope_axes)
        samples.append(np.stack([
            operator.sample(features, np.arange(16), torch.Generator().manual_seed(20261400 + frame_no * 512 + draw))
            for draw in range(512)
        ]))
    sampled = np.concatenate(samples, axis=0)
    np.testing.assert_allclose(sampled.mean(axis=(0, 1)), [0.5, -0.4, 0.3], atol=0.1)
    np.testing.assert_allclose(sampled.std(axis=(0, 1), ddof=0), [0.4, 0.3, 0.2], rtol=0.2)


def test_m2_migration_08_euler_uses_tau_i_equal_i_over_eight() -> None:
    train = _train("A")
    feats = encode_frame(train.frames[0], "A", train.envelope_axes)

    class TauNet(torch.nn.Module):
        def forward(self, tf, extra):
            return extra[:, 3:4].expand(-1, 3)

    op = MigrationOperator("A", hidden=8)
    op.net = TauNet()
    op.sigma_z = np.ones(3, dtype=np.float64)
    got = op.sample(feats, np.arange(8), torch.Generator().manual_seed(3), z_scale=0.0)
    np.testing.assert_allclose(got, np.full((8, 3), 0.4375), rtol=0.0, atol=1e-6)


@pytest.mark.parametrize("group", ["A", "C2"])
def test_m2_migration_09_targets_ignore_input_noise_and_keep_row_alignment(group: str) -> None:
    train = _train(group)
    batch = np.asarray([17, 1, 9, 25, 3], dtype=np.int64) if group != "C2" else np.asarray([3, 1, 4], dtype=np.int64)
    zero = make_migration_batch(train, batch, group, 0.0, np.random.default_rng(22))
    noisy = make_migration_batch(train, batch, group, 2.0, np.random.default_rng(22))
    torch.testing.assert_close(zero[3], noisy[3], rtol=0.0, atol=0.0)
    if group != "C2":
        ordered = batch[np.lexsort((batch, train.migration.frame_idx[batch]))]
        np.testing.assert_array_equal(zero[2].numpy(), np.arange(len(batch)))
        np.testing.assert_allclose(zero[3].numpy(), train.migration.delta[ordered])


def _expected_ab_noise(train: TrainingSet, batch: np.ndarray, sigma: float, seed: int) -> np.ndarray:
    ordered = batch[np.lexsort((batch, train.migration.frame_idx[batch]))]
    frame_idx = train.migration.frame_idx[ordered]
    rng = np.random.default_rng(seed)
    rows = []
    for frame in np.unique(frame_idx):
        noise = rng.normal(0.0, sigma, size=train.frames[int(frame)].pos.shape)
        rows.append(noise[train.migration.cell_idx[ordered[frame_idx == frame]]])
    return np.concatenate(rows, axis=0)


def _expected_c_noise(train: TrainingSet, batch: np.ndarray, sigma: float, seed: int) -> np.ndarray:
    moving_by_frame = {}
    for frame, cell in zip(train.migration.frame_idx, train.migration.cell_idx, strict=True):
        moving_by_frame.setdefault(int(frame), set()).add(int(cell))
    rng = np.random.default_rng(seed)
    rows = []
    for frame in np.sort(batch):
        noise = rng.normal(0.0, sigma, size=train.frames[int(frame)].pos.shape)
        rows.append(noise[np.asarray(sorted(moving_by_frame[int(frame)]), dtype=np.int64)])
        rng.uniform(0.0, 1.0)
        rng.normal(0.0, 1.0, size=(len(rows[-1]), 3))
    return np.concatenate(rows, axis=0)


@pytest.mark.parametrize("group", ["A", "C2"])
def test_m2_migration_A1_noisy_current_aligns_noise_and_keeps_fit_sigma_z(group: str) -> None:
    train = _train(group)
    batch = np.asarray([17, 1, 9, 25, 3], dtype=np.int64) if group != "C2" else np.asarray([3, 1, 4], dtype=np.int64)
    seed = 1201
    clean = make_migration_batch(train, batch, group, 2.0, np.random.default_rng(seed), target_mode="clean")
    noisy = make_migration_batch(train, batch, group, 2.0, np.random.default_rng(seed), target_mode="noisy_current")
    assert clean[0].x_rel.numpy().tolist() == noisy[0].x_rel.numpy().tolist()
    torch.testing.assert_close(clean[4], noisy[4], rtol=0.0, atol=0.0)
    torch.testing.assert_close(clean[5], noisy[5], rtol=0.0, atol=0.0)
    noise = _expected_ab_noise(train, batch, 2.0, seed) if group != "C2" else _expected_c_noise(train, batch, 2.0, seed)
    np.testing.assert_allclose(clean[3].numpy() - noisy[3].numpy(), noise, rtol=0.0, atol=1e-6)
    expected_y = (1.0 - clean[4][:, None]) * clean[5] + clean[4][:, None] * noisy[3]
    expected_scaled = expected_y / torch.as_tensor(train.sigma_z, dtype=torch.float32).clamp(min=1e-12)[None, :]
    torch.testing.assert_close(noisy[1][:, :3], expected_scaled, rtol=0.0, atol=1e-6)
    clean_op = MigrationOperator(group, hidden=8)
    noisy_op = MigrationOperator(group, hidden=8)
    clean_op.fit(train, 2.0, 1, seed=1202, target_mode="clean")
    noisy_op.fit(train, 2.0, 1, seed=1202, target_mode="noisy_current")
    np.testing.assert_array_equal(clean_op.sigma_z, train.sigma_z)
    np.testing.assert_array_equal(noisy_op.sigma_z, train.sigma_z)


@pytest.mark.parametrize("group", ["A", "C2"])
def test_m2_migration_A2_zero_augmentation_does_not_consume_noise(group: str) -> None:
    train = _train(group)
    batch = np.asarray([17, 1, 9, 25, 3], dtype=np.int64) if group != "C2" else np.asarray([3, 1, 4], dtype=np.int64)
    clean_rng = np.random.default_rng(1203)
    noisy_rng = np.random.default_rng(1203)
    clean = make_migration_batch(train, batch, group, 0.0, clean_rng, target_mode="clean")
    noisy = make_migration_batch(train, batch, group, 0.0, noisy_rng, target_mode="noisy_current")
    assert clean_rng.bit_generator.state == noisy_rng.bit_generator.state
    torch.testing.assert_close(clean[1], noisy[1], rtol=0.0, atol=0.0)
    torch.testing.assert_close(clean[3], noisy[3], rtol=0.0, atol=0.0)
    torch.testing.assert_close(clean[4], noisy[4], rtol=0.0, atol=0.0)
    torch.testing.assert_close(clean[5], noisy[5], rtol=0.0, atol=0.0)
    expected_rng = np.random.default_rng(1203)
    if group == "C2":
        expected_tau = []
        for frame in np.sort(batch):
            expected_tau.append(expected_rng.uniform(0.0, 1.0))
            expected_rng.normal(0.0, 1.0, size=(8, 3))
        np.testing.assert_array_equal(clean[4].numpy()[::8], np.asarray(expected_tau, dtype=np.float32))
    else:
        expected_tau = expected_rng.uniform(0.0, 1.0, len(batch))
        expected_z = torch.as_tensor(expected_rng.normal(0.0, 1.0, size=(len(batch), 3)), dtype=torch.float32)
        expected_z = expected_z * torch.as_tensor(train.sigma_z, dtype=torch.float32).clamp(min=1e-12)[None, :]
        np.testing.assert_array_equal(clean[4].numpy(), expected_tau.astype(np.float32))
        torch.testing.assert_close(clean[5], expected_z, rtol=0.0, atol=0.0)


@pytest.mark.parametrize("group", ["A", "C2"])
def test_m2_migration_A3_rejects_unknown_target_mode(group: str) -> None:
    train = _train(group)
    batch = np.asarray([0], dtype=np.int64)
    with pytest.raises(ValueError, match="target_mode"):
        make_migration_batch(train, batch, group, 0.0, np.random.default_rng(1), target_mode="foo")
    with pytest.raises(ValueError, match="target_mode"):
        MigrationOperator(group, hidden=8).fit(train, 0.0, 1, seed=1, target_mode="foo")


def _finetune_division_stub() -> SimpleNamespace:
    return SimpleNamespace(net=torch.nn.Linear(1, 1), group="A")


def test_m2_migration_10_finetune_optimizer_freezes_division_and_updates_migration(monkeypatch) -> None:
    import embryo4d.models.migration as migration_module

    train = _train("A", n_frames=5)
    operator = MigrationOperator("A", hidden=8)
    operator.fit(train, 0.0, 1, seed=41)
    assert operator.net is not None
    before = {key: value.detach().clone() for key, value in operator.net.state_dict().items()}
    division = _finetune_division_stub()
    real_adamw = migration_module.AdamW
    captured: dict[str, set[int]] = {}

    def recording_adamw(parameters, *args, **kwargs):
        params = list(parameters)
        captured["ids"] = {id(parameter) for parameter in params}
        return real_adamw(params, *args, **kwargs)

    monkeypatch.setattr(migration_module, "AdamW", recording_adamw)
    result = operator.finetune(train_tables=TrainTables(
        trajectories=pd.DataFrame(), cells=pd.DataFrame(), events=pd.DataFrame(), last_frames={"syn": 7}, mode="B1"
    ), train=train, division_op=division, steps=8, n_start=1, seed=43)
    assert captured["ids"] == {id(parameter) for parameter in operator.net.parameters()}
    assert all(not parameter.requires_grad for parameter in division.net.parameters())
    assert any(not torch.equal(before[key], value) for key, value in operator.net.state_dict().items())
    assert result["losses"][-1] < result["losses"][0]


def test_m2_migration_11_finetune_same_seed_is_bitwise_reproducible() -> None:
    train = _train("A", n_frames=8)
    a = MigrationOperator("A", hidden=8)
    b = MigrationOperator("A", hidden=8)
    a.fit(train, 0.0, 1, seed=47)
    b.fit(train, 0.0, 1, seed=47)
    division_a = _finetune_division_stub()
    division_b = _finetune_division_stub()
    tables = TrainTables(trajectories=pd.DataFrame(), cells=pd.DataFrame(), events=pd.DataFrame(), last_frames={"syn": 7}, mode="B1")
    result_a = a.finetune(tables, train, division_a, steps=2, n_start=1, seed=53)
    torch.manual_seed(987654)
    np.random.seed(987654)
    result_b = b.finetune(tables, train, division_b, steps=2, n_start=1, seed=53)
    assert result_a["losses"] == result_b["losses"]
    assert a.net is not None and b.net is not None
    for key, value in a.net.state_dict().items():
        torch.testing.assert_close(value, b.net.state_dict()[key], rtol=0.0, atol=0.0)


def _late_division_fixture() -> tuple[TrainTables, TrainingSet]:
    keys0 = ("AB", "P1")
    keys1 = ("ABa", "ABp", "P1")
    attrs0 = CellAttrs(keys0, np.zeros(2, dtype=np.int64), np.zeros(2), np.ones(2, dtype=bool))
    attrs1 = CellAttrs(keys1, np.zeros(3, dtype=np.int64), np.zeros(3), np.ones(3, dtype=bool))
    frames = (
        FrameState("syn", 0, 0.0, attrs0, np.zeros((2, 3))),
        FrameState("syn", 1, 1.39, attrs1, np.asarray([[1000.0, 1000.0, 1000.0], [-1000.0, -1000.0, -1000.0], [0.0, 0.0, 0.0]])),
        FrameState("syn", 2, 2.78, attrs1, np.zeros((3, 3))),
        FrameState("syn", 3, 4.17, attrs1, np.zeros((3, 3))),
        FrameState("syn", 4, 5.56, attrs1, np.zeros((3, 3))),
    )
    empty_i = np.empty(0, dtype=np.int64)
    train = TrainingSet(
        "B2", "centered", ("syn",), frames,
        MigrationSamples(np.asarray([0, 0, 1, 1, 2, 2, 3, 3]), np.asarray([0, 1, 2, 2, 2, 2, 2, 2]), np.zeros((8, 3))),
        DivisionSamples(np.asarray([0]), np.asarray([0]), np.zeros((1, 3)), np.zeros((1, 3))),
        np.ones(3), np.ones(3),
    )
    events = pd.DataFrame([{
        "embryo": "syn", "mother": "AB", "daughter_1": "ABa", "daughter_2": "ABp",
        "mother_end_frame": 0, "birth_frame": 1, "t_div_min": 1.39,
        "late_unconfirmed_2f": True,
    }])
    tables = TrainTables(
        trajectories=pd.DataFrame(), cells=pd.DataFrame(), events=events,
        last_frames={"syn": 4}, mode="B2",
    )
    return tables, train


def test_m2_migration_12_late_unconfirmed_daughters_do_not_leak_true_positions() -> None:
    tables, train = _late_division_fixture()

    class ZeroMigration(torch.nn.Module):
        def forward(self, tf, extra):
            return torch.zeros((tf.x_rel.shape[0], 3), dtype=torch.float32)

    class SafeDivision:
        group = "B2"
        net = torch.nn.Linear(1, 1)

        def sample(self, feats, mother_idx, mother_pos, generator):
            return mother_pos + 0.1, mother_pos - 0.1

    operator = MigrationOperator("B2", hidden=8)
    operator.net = ZeroMigration()
    operator.sigma_z = np.ones(3, dtype=np.float64)
    _, generated = operator._rollout_window(train, tables, ("syn", 0), SafeDivision(), torch.Generator().manual_seed(3))
    assert all(np.all(np.abs(state.pos) < 10.0) for state in generated)


def _deviation_for(train: TrainingSet, supervised: np.ndarray | None = None) -> DeviationSet:
    mask = np.ones(len(train.migration.delta), dtype=bool) if supervised is None else np.asarray(supervised, dtype=bool)
    anchors = []
    for frame_no, state in enumerate(train.frames):
        anchor = np.arange(len(state.attrs.keys) * 3, dtype=np.float64).reshape(len(state.attrs.keys), 3) + frame_no
        anchors.append(anchor - anchor.mean(axis=0, keepdims=True))
    delta = train.migration.delta + np.asarray([0.3, -0.2, 0.1], dtype=np.float64)
    sigma_z = np.asarray([7.0, 8.0, 9.0], dtype=np.float64)
    return DeviationSet(
        tuple(anchors),
        delta,
        mask,
        sigma_z,
        {"10-40": 0, "50-90": int(np.count_nonzero(~mask)), "100-140": 0, "150-200": 0, "other": 0},
    )


@pytest.mark.parametrize("group", ["B2", "C2"])
def test_m2_migration_D4_deviation_batch_filters_targets_and_preserves_rng(group: str) -> None:
    train = _train(group)
    mask = np.ones(len(train.migration.delta), dtype=bool)
    mask[3] = False
    deviation = _deviation_for(train, mask)
    seed = 20261129
    ordinary_rng = np.random.default_rng(seed)
    deviation_rng = np.random.default_rng(seed)
    batch = np.asarray([17, 1, 9, 25, 3], dtype=np.int64) if group == "B2" else np.asarray([1, 0, 4], dtype=np.int64)
    ordinary = make_migration_batch(train, batch, group, 2.0, ordinary_rng)
    got = make_migration_batch(train, batch, group, 2.0, deviation_rng, deviation=deviation)
    assert ordinary_rng.bit_generator.state == deviation_rng.bit_generator.state
    assert np.any(np.abs(np.concatenate(deviation.anchor_cen)) > 0.0)
    if group == "B2":
        ordered = batch[np.lexsort((batch, train.migration.frame_idx[batch]))]
        sample_idx = ordered
        ordered_frames = train.migration.frame_idx[ordered]
        expected_cells = train.migration.cell_idx[ordered]
        expected_tau_cols = ordinary[4].numpy()
        np.testing.assert_allclose(got[1][:, 3].numpy(), expected_tau_cols, rtol=0.0, atol=0.0)
    else:
        ordered = np.sort(batch)
        sample_idx = np.concatenate([np.flatnonzero(train.migration.frame_idx == frame) for frame in ordered])
        ordered_frames = ordered
        expected_cells = np.concatenate([
            np.asarray(sorted(set(train.migration.cell_idx[train.migration.frame_idx == frame])), dtype=np.int64)
            for frame in ordered
        ])
        np.testing.assert_allclose(got[1][:, 3:5].numpy(), ordinary[1][:, 3:5].numpy(), rtol=0.0, atol=0.0)
    expected_rng = np.random.default_rng(seed)
    full_noise_by_frame = {}
    for frame in (np.unique(ordered_frames) if group == "B2" else ordered):
        full_noise_by_frame[int(frame)] = expected_rng.normal(0.0, 2.0, size=train.frames[int(frame)].pos.shape)
        if group == "C2":
            expected_rng.uniform(0.0, 1.0)
            expected_rng.normal(0.0, 1.0, size=(len(expected_cells) // len(ordered), 3))
    expected_d = []
    noise_offset = 0
    if group == "B2":
        frame_groups = [(int(frame), np.flatnonzero(ordered_frames == frame)) for frame in np.unique(ordered_frames)]
    else:
        frame_groups = [(int(frame), np.arange(np.count_nonzero(train.migration.frame_idx == frame))) for frame in ordered]
    for frame, local_rows in frame_groups:
        state = train.frames[frame]
        noisy_centered = state.pos + full_noise_by_frame[frame]
        noisy_centered -= noisy_centered.mean(axis=0, keepdims=True)
        expected_d.append((noisy_centered[expected_cells[local_rows]] - deviation.anchor_cen[frame][expected_cells[local_rows]]) / 10.0)
    expected_d = np.concatenate(expected_d, axis=0)
    np.testing.assert_allclose(got[1][:, -3:].numpy(), expected_d.astype(np.float32), rtol=0.0, atol=1e-6)
    keep = deviation.supervised[sample_idx]
    np.testing.assert_array_equal(got[2].numpy(), np.flatnonzero(keep))
    np.testing.assert_allclose(got[3].numpy(), deviation.delta_d[sample_idx][keep], rtol=0.0, atol=1e-7)
    np.testing.assert_allclose(got[4].numpy(), ordinary[4].numpy()[keep], rtol=0.0, atol=0.0)
    np.testing.assert_allclose(got[5].numpy() / deviation.sigma_z, ordinary[5].numpy()[keep] / train.sigma_z, rtol=0.0, atol=1e-6)
    with pytest.raises(ValueError, match="target_mode"):
        make_migration_batch(train, batch, group, 0.0, np.random.default_rng(1), target_mode="noisy_current", deviation=deviation)


def test_m2_migration_D5_deviation_dimensions() -> None:
    assert MigrationNet("B2", deviation_input=True).extra_dim == 7
    assert MigrationNet("C2", deviation_input=True).extra_dim == 8
    for left, right in (
        (MigrationNet("C2").backbone.encoder, MigrationNet("C2", deviation_input=True).backbone.encoder),
        (MigrationNet("B2").backbone.encoder, MigrationNet("B2", deviation_input=True).backbone.encoder),
    ):
        assert {key: tuple(value.shape) for key, value in left.state_dict().items()} == {
            key: tuple(value.shape) for key, value in right.state_dict().items()
        }
    weights = Path("runs/run_m2_probe_v2/weights_20261127_230000")
    for group in ("B2", "C2"):
        net = DivisionNet(group)
        net.load_state_dict(torch.load(weights / f"div_{group}_c50.pt", map_location="cpu"))


@pytest.mark.parametrize("group", ["B2", "C2"])
def test_m2_migration_D6_deviation_sample_requires_anchor_and_uses_network(group: str) -> None:
    train = _train(group)
    feats = encode_frame(train.frames[0], group, train.envelope_axes)
    tf = collate_frames([feats])
    anchor_cen = np.arange(len(feats.x_rel) * 3, dtype=np.float64).reshape(len(feats.x_rel), 3)
    anchor_cen -= anchor_cen.mean(axis=0, keepdims=True)
    moving = np.asarray([1, 3], dtype=np.int64)

    class Recorder(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.extras: list[torch.Tensor] = []

        def forward(self, tf, extra):
            del tf
            self.extras.append(extra.detach().clone())
            return torch.zeros((extra.shape[0], 3), dtype=torch.float32)

    op = MigrationOperator(group, hidden=8, deviation_input=True)
    recorder = Recorder()
    op.net = recorder
    op.sigma_z = np.asarray([2.0, 3.0, 4.0])
    with pytest.raises(ValueError, match="anchor_cen"):
        op.sample(feats, moving, torch.Generator().manual_seed(1))
    op._sample_torch(tf, moving, torch.Generator().manual_seed(2), z_scale=0.0, anchor_cen=anchor_cen)
    assert len(recorder.extras) == 8
    expected_d = (tf.x_rel.numpy() - anchor_cen) / 10.0
    for extra in recorder.extras:
        np.testing.assert_allclose(extra.numpy()[moving, -3:], expected_d[moving], rtol=0.0, atol=1e-6)
    assert np.any(np.abs(anchor_cen) > 0.0)

    torch.manual_seed(17)
    op._sample_torch(tf, moving, torch.Generator().manual_seed(3), anchor_cen=anchor_cen)
    after_deviation = torch.rand(1)
    position = MigrationOperator(group, hidden=8)
    position.net = Recorder()
    position.sigma_z = op.sigma_z.copy()
    torch.manual_seed(17)
    position._sample_torch(tf, moving, torch.Generator().manual_seed(3))
    after_position = torch.rand(1)
    torch.testing.assert_close(after_deviation, after_position, rtol=0.0, atol=0.0)

    with pytest.raises(ValueError, match="shape"):
        op.sample(feats, moving, torch.Generator().manual_seed(4), anchor_cen=anchor_cen[:-1])
    with pytest.raises(ValueError, match="finetune"):
        op.finetune(None, None, None)

    class Constant(torch.nn.Module):
        def forward(self, tf, extra):
            del tf
            return torch.full((extra.shape[0], 3), 0.37, dtype=torch.float32)

    op.net = Constant()
    got = op._sample_torch(tf, moving, torch.Generator().manual_seed(5), z_scale=0.0, anchor_cen=anchor_cen)
    np.testing.assert_allclose(got.numpy(), np.full((len(moving), 3), 0.37) * op.sigma_z, rtol=0.0, atol=1e-6)


def test_m2_migration_MF5_edge_deviation_fit_and_sample() -> None:
    train = _train("C2")
    deviation = _deviation_for(train)
    hidden = 8
    op = MigrationOperator("C2", hidden=hidden, deviation_input=True, edge_deviation=True)
    losses = op.fit(train, sigma_aug_um=0.5, epochs=1, seed=54, deviation=deviation)
    assert np.isfinite(losses).all()
    assert op.net.backbone.net.edge_mlps[0][0].in_features == 2 * hidden + 7
    feats = encode_frame(train.frames[0], "C2", train.envelope_axes)
    samples = op.sample(
        feats, np.array([0, 2]), torch.Generator().manual_seed(9), anchor_cen=deviation.anchor_cen[0]
    )
    assert samples.shape == (2, 3)
    assert np.isfinite(samples).all()
    with pytest.raises(ValueError, match="edge_deviation"):
        MigrationOperator("B2", deviation_input=True, edge_deviation=True)
    with pytest.raises(ValueError, match="edge_deviation"):
        MigrationNet("C2", edge_deviation=True)


def test_m2_migration_MF1_reports_only_supervised_rows_and_their_batch_frames() -> None:
    train = _train("C2", n_frames=4)
    rows = train.migration
    selected = rows.cell_idx < np.array([2, 3, 2])[rows.frame_idx]
    train = dataclasses.replace(train, migration=MigrationSamples(
        rows.frame_idx[selected], rows.cell_idx[selected], rows.delta[selected],
    ))
    deviation = _deviation_for(train, np.array([True, True, False, False, False, True, True]))
    batch = np.array([2, 0, 1])
    without_frame = make_migration_batch(train, batch, "C2", 0., np.random.default_rng(15), deviation=deviation)
    with_frame = make_migration_batch(
        train, batch, "C2", 0., np.random.default_rng(15), deviation=deviation, return_row_frame=True,
    )
    assert len(with_frame) == 7 and len(without_frame) == 6
    for field in dataclasses.fields(TorchFeatures):
        actual = getattr(with_frame[0], field.name)
        expected = getattr(without_frame[0], field.name)
        if expected is None:
            assert actual is None
        else:
            assert torch.equal(actual, expected)
    for actual, expected in zip(with_frame[1:6], without_frame[1:], strict=True):
        assert torch.equal(actual, expected)
    assert torch.equal(with_frame[2], torch.tensor([0, 1, 16, 17]))
    assert with_frame[6].dtype == torch.int64
    assert torch.equal(with_frame[6], torch.tensor([0, 0, 2, 2]))
    for group in ("A", "B2"):
        with pytest.raises(ValueError, match="row_frame"):
            make_migration_batch(
                _train(group), np.array([0]), group, 0., np.random.default_rng(1), return_row_frame=True,
            )


def test_m2_migration_MF2_frame_equal_weight_loss_skips_missing_supervision() -> None:
    from embryo4d.models.migration import _migration_loss

    velocity = torch.tensor([[1., 2., 3.], [0., 3., 0.], [2., 0., 0.], [0., 0., 4.]])
    delta = z = torch.full_like(velocity, 2.)
    frames = torch.tensor([0, 2, 2, 2])
    # Row squared sums are 14, 9, 4, and 16.
    expected_frame = (14 / 3 + (9 + 4 + 16) / 9) / 2
    expected_row = (14 + 9 + 4 + 16) / 12
    assert _migration_loss(velocity, delta, z, frames, "frame").item() == pytest.approx(expected_frame)
    assert _migration_loss(velocity, delta, z, None, "row").item() == pytest.approx(expected_row)
    assert expected_frame != expected_row


def test_m2_migration_MF3_fit_uses_same_residual_for_interpolation_and_supervision(monkeypatch) -> None:
    from embryo4d.models import migration

    train = _train("C2", n_frames=4)
    deviation = _deviation_for(train)
    hand_q = 5. + np.arange(len(deviation.delta_d) * 3, dtype=float).reshape(-1, 3) / 10.
    sent = dataclasses.replace(deviation, delta_d=hand_q)
    interpolate = migration._make_extra
    loss = migration._migration_loss
    seen_q = []
    seen_delta = []

    def wrap_interpolation(tau, z, delta, sigma_z, is_moving=None):
        seen_q.append(delta[is_moving].detach().clone())
        return interpolate(tau, z, delta, sigma_z, is_moving)

    def wrap_loss(velocity, delta, z, row_frame, weighting):
        seen_delta.append(delta.detach().clone())
        return loss(velocity, delta, z, row_frame, weighting)

    monkeypatch.setattr(migration, "_make_extra", wrap_interpolation)
    monkeypatch.setattr(migration, "_migration_loss", wrap_loss)
    MigrationOperator("C2", hidden=8, deviation_input=True, edge_deviation=True).fit(
        train, 0.5, 1, seed=55, deviation=sent,
    )
    expected = torch.tensor(hand_q, dtype=torch.float32)
    assert torch.equal(torch.cat(seen_q), expected)
    assert torch.equal(torch.cat(seen_delta), expected)
    assert not np.allclose(hand_q, deviation.delta_d)


def test_m2_migration_MF4_fit_uses_the_selected_weighting(monkeypatch) -> None:
    from embryo4d.models import migration

    train = _train("C2", n_frames=4)
    deviation = _deviation_for(train)
    original = migration._migration_loss
    seen = []

    def wrap_loss(velocity, delta, z, row_frame=None, weighting="row"):
        seen.append((weighting, row_frame))
        return original(velocity, delta, z, row_frame, weighting)

    monkeypatch.setattr(migration, "_migration_loss", wrap_loss)
    for weighting in ("frame", "row"):
        seen.clear()
        MigrationOperator("C2", hidden=8, deviation_input=True).fit(
            train, 0., 1, seed=56, deviation=deviation, loss_weighting=weighting,
        )
        assert seen and all(value == weighting for value, _ in seen)
        assert all((rows is None) == (weighting == "row") for _, rows in seen)
    with pytest.raises(ValueError, match="loss_weighting"):
        MigrationOperator("B2", hidden=8).fit(_train("B2"), 0., 1, seed=56, loss_weighting="frame")
    unsupervised = dataclasses.replace(deviation, supervised=np.zeros_like(deviation.supervised))
    with pytest.raises(ValueError, match="no supervised"):
        MigrationOperator("C2", hidden=8, deviation_input=True).fit(
            train, 0., 1, seed=56, deviation=unsupervised, loss_weighting="frame",
        )


def _t2_training():
    train = _train("C2", n_frames=21)
    times = [0.0, 19.0, 20.0, 22.0, 39.0, 40.0, 41.0, 55.0, 70.0, 99.0, *range(100, 110), 110.0]
    return dataclasses.replace(
        train, frames=tuple(dataclasses.replace(frame, t_min=t_min) for frame, t_min in zip(train.frames, times, strict=True)),
    )


def test_TW01_time_window_weights_are_static_and_equal_by_window():
    from embryo4d.models.migration import time_window_weights

    train = _t2_training()
    weights, table = time_window_weights(train)
    assert weights.dtype == np.float32
    np.testing.assert_array_equal(
        weights,
        np.array([2.5] * 2 + [5 / 3] * 3 + [1.0] * 5 + [0.5] * 10 + [0.0], dtype=np.float32),
    )
    assert table["n_frames"] == [2, 3, 5, 10]
    for rows in (slice(0, 2), slice(2, 5), slice(5, 10), slice(10, 20)):
        assert np.sum(weights[rows]) == pytest.approx(5.0)
    supervised = ~np.isin(train.migration.frame_idx, [2, 3, 4])
    with pytest.raises(ValueError, match="20.*40"):
        time_window_weights(train, _deviation_for(train, supervised))


def test_TW02_time_weights_of_one_match_frame_loss_exactly():
    from embryo4d.models.migration import _migration_loss

    v = torch.tensor([[1., 2., 3.], [0., 3., 0.], [2., 0., 0.], [0., 0., 4.]])
    q = torch.full_like(v, 2.)
    frames = torch.tensor([0, 2, 2, 2])
    zero = torch.zeros_like(v)
    usual = _migration_loss(v, q, zero, frames, "frame")
    updated = _migration_loss(v, q, zero, frames, "time_window_equal_v1", frame_weight=torch.ones(2))
    assert torch.equal(usual, updated)
    for mode in ("frame", "time_window_equal_v1"):
        with pytest.raises(ValueError, match="supervised"):
            _migration_loss(v[:0], q[:0], zero[:0], frames[:0], mode)


def test_TW03_time_weighted_loss_uses_sorted_frames_and_batch_size(monkeypatch):
    from embryo4d.models import migration

    q = torch.zeros((4, 3))
    v = torch.tensor([[1., 1., 1.], [2., 2., 2.], [3., 3., 3.], [4., 4., 4.]])
    frames = torch.tensor([0, 1, 1, 2])
    w = torch.tensor([2., 3., 5.])
    loss = migration._migration_loss(v, q, q, frames, "time_window_equal_v1", frame_weight=w)
    assert loss.item() == pytest.approx((2. * 1. + 3. * (4. + 9.) / 2. + 5. * 16.) / 3.)
    tail = migration._migration_loss(v[:1], q[:1], q[:1], frames[:1], "time_window_equal_v1", frame_weight=w[:1])
    assert tail.item() == 2.0

    train = _t2_training()
    supervised = train.migration.frame_idx != 11
    deviation = _deviation_for(train, supervised)
    expected = np.array([2.375] * 2 + [4.75 / 3] * 3 + [0.95] * 5 + [4.75 / 9] * 10 + [0.0], dtype=np.float32)
    expected[11] = 0.0
    batches = []
    used = []
    make_batch, compute_loss = migration.make_migration_batch, migration._migration_loss

    def record_batch(train, batch, *args, **kwargs):
        packed = make_batch(train, batch, *args, **kwargs)
        batches.append((batch.copy(), torch.unique(packed[6]).numpy()))
        return packed

    def record_loss(*args, **kwargs):
        used.append(kwargs["frame_weight"].detach().numpy().copy())
        return compute_loss(*args, **kwargs)

    monkeypatch.setattr(migration, "make_migration_batch", record_batch)
    monkeypatch.setattr(migration, "_migration_loss", record_loss)
    op = MigrationOperator("C2", hidden=8, deviation_input=True)
    loss = op.fit(train, 0.0, epochs=1, seed=8, deviation=deviation, loss_weighting="time_window_equal_v1")
    assert len(loss) == 1 and np.isfinite(loss[0])
    assert len(batches[-1][0]) < len(batches[0][0])
    assert any(not np.array_equal(batch, np.sort(batch)) for batch, _ in batches)
    for (batch, local), weight in zip(batches, used, strict=True):
        np.testing.assert_array_equal(weight, expected[np.sort(batch)][local])


def test_NB06_batch_and_sampling_use_the_same_bond_noise_without_legacy_draws(monkeypatch):
    import scipy.linalg
    from embryo4d.models import noise_prior

    train = _train("C2", n_frames=3)
    state = train.frames[0]
    cells = np.arange(len(state.pos))
    snapshot = []
    project = noise_prior.bond_noise

    def record_noise(pos, moving, sigma, lam, eps):
        assert lam > 0.0, "independent noise must bypass bond_noise"
        snapshot.append((np.asarray(pos).copy(), moving.copy(), np.asarray(eps).copy()))
        return project(pos, moving, sigma, lam, eps)

    used_cholesky = []
    for module in (np.linalg, scipy.linalg):
        original = module.cholesky

        def record_cholesky(*args, original=original, **kwargs):
            used_cholesky.append(True)
            return original(*args, **kwargs)

        monkeypatch.setattr(module, "cholesky", record_cholesky)
    monkeypatch.setattr(noise_prior, "bond_noise", record_noise)

    rng_old, rng_zero = [np.random.default_rng(20261202) for _ in range(2)]
    legacy = make_migration_batch(train, np.array([0]), "C2", 0., rng_old)
    zero = make_migration_batch(train, np.array([0]), "C2", 0., rng_zero, noise_lambda=0.)
    for left, right in zip(legacy[1:], zero[1:], strict=True):
        assert torch.equal(left, right)
    assert rng_old.bit_generator.state == rng_zero.bit_generator.state
    assert not used_cholesky and not snapshot

    rng_exp = np.random.default_rng(20261202)
    rng_exp.uniform(0., 1.)
    eps_train = rng_exp.normal(0., 1., size=(len(cells), 3))
    expected_train = project(state.pos, cells, train.sigma_z, 5., eps_train)
    adjusted = make_migration_batch(
        train, np.array([0]), "C2", 0., np.random.default_rng(20261202), noise_lambda=5.,
    )
    np.testing.assert_array_equal(adjusted[5].numpy(), expected_train.astype(np.float32))
    np.testing.assert_array_equal(snapshot[0][0], state.pos)
    np.testing.assert_array_equal(snapshot[0][1], cells)
    np.testing.assert_array_equal(snapshot[0][2], eps_train)

    class ZeroFlow(torch.nn.Module):
        def forward(self, tf, extra):
            return torch.zeros((len(tf.x_rel), 3), dtype=extra.dtype)

    op = MigrationOperator("C2", hidden=8)
    op.net = ZeroFlow()
    op.sigma_z = train.sigma_z.copy()
    tf = collate_frames([encode_frame(state, "C2", train.envelope_axes)])
    ref_rng = torch.Generator().manual_seed(993)
    eps_sample = torch.randn((len(cells), 3), generator=ref_rng, dtype=torch.float64)
    expected_old = eps_sample * torch.as_tensor(train.sigma_z)
    old_rng = torch.Generator().manual_seed(993)
    used_cholesky.clear()
    assert torch.equal(op._sample_torch(tf, cells, old_rng), expected_old)
    assert torch.equal(old_rng.get_state(), ref_rng.get_state())
    assert not used_cholesky

    op.noise_lambda = 5.
    expected_sample = project(state.pos, cells, train.sigma_z, 5., eps_sample.numpy())
    changed_rng = torch.Generator().manual_seed(993)
    actual = op._sample_torch(tf, cells, changed_rng, pos_full=state.pos)
    np.testing.assert_array_equal(actual.numpy(), expected_sample)
    assert torch.equal(changed_rng.get_state(), ref_rng.get_state())
    np.testing.assert_array_equal(snapshot[-1][0], state.pos)
    np.testing.assert_array_equal(snapshot[-1][2], eps_sample.numpy())
    with pytest.raises(ValueError, match="pos_full"):
        op._sample_torch(tf, cells, torch.Generator().manual_seed(993))


class _EndpointRng:
    def __init__(self, seed=41):
        self.rng = np.random.default_rng(seed)

    def uniform(self, *args):
        return 1.0

    def __getattr__(self, name):
        return getattr(self.rng, name)


def _de_endpoint_training():
    from embryo4d.baselines.base import prepare_train_tables

    train = _train("C2", n_frames=2)
    trajectories = pd.DataFrame([
        ("syn", key, frame.frame, frame.t_min, *point)
        for frame, offset in zip(train.frames, ([10., -2., 31.], [-3., 9., 11.]), strict=True)
        for key, point in zip(frame.attrs.keys, frame.pos + offset, strict=True)
    ], columns=["embryo", "cell", "frame", "t_min", "ap", "lr", "dv"])
    cells = pd.DataFrame({"embryo": ["syn"] * 8, "cell": train.frames[0].attrs.keys})
    events = pd.DataFrame({"embryo": pd.Series(dtype=str), "birth_frame": pd.Series(dtype=int)})
    tables = prepare_train_tables(trajectories, cells, events, ["syn"], "centered", "B2")
    clean = [
        table[["ap", "lr", "dv"]].to_numpy()
        for _, table in tables.trajectories.groupby("frame", sort=True)
    ]
    moving = np.arange(6)
    migration = MigrationSamples(np.zeros(len(moving), dtype=int), moving, clean[1][moving] - clean[0][moving])
    train = dataclasses.replace(
        train, frames=tuple(dataclasses.replace(frame, pos=xyz) for frame, xyz in zip(train.frames, clean, strict=True)),
        migration=migration, sigma_z=migration.delta.std(axis=0),
    )
    delta_a = np.arange(len(moving) * 3).reshape(-1, 3) / 40.0
    det_disp = np.tile([0.06, -0.2, 0.11], (len(moving), 1))
    supervision = np.array([True] * 5 + [False])
    deviation = DeviationSet(
        tuple(np.zeros_like(pos) for pos in clean), migration.delta - delta_a - det_disp,
        supervision, train.sigma_z, {}, delta_a=delta_a, det_disp=det_disp,
    )
    return train, clean, moving, deviation


@pytest.mark.parametrize("sigma_aug", [0., 0.5], ids=["DE03-no-augmentation", "DE04-augmentation"])
def test_DE03_DE04_proposal_at_endpoint_preserves_only_encoder_offset(sigma_aug):
    train, clean, moving, deviation = _de_endpoint_training()
    packed = make_migration_batch(
        train, np.array([0]), "C2", sigma_aug, _EndpointRng(),
        deviation=deviation, return_row_frame=True, dynamic_edges=True, return_edge_pos=True,
    )
    tf, _, supervised_rows, _, tau, _, row_frame, edge_pos = packed
    assert torch.equal(tau, torch.ones(5))
    assert torch.equal(row_frame, torch.zeros(5, dtype=torch.long))
    assert torch.equal(supervised_rows, torch.arange(5))
    jitter = np.random.default_rng(41).normal(0., sigma_aug, size=clean[0].shape) if sigma_aug else 0.
    encoder = clean[0] + jitter
    encoder -= encoder.mean(axis=0)
    expected = clean[1][moving] + encoder[moving] - clean[0][moving]
    np.testing.assert_allclose(tf.x_rel.numpy(), encoder, rtol=0., atol=2e-7)
    np.testing.assert_allclose(edge_pos.numpy()[moving], expected, rtol=0., atol=1e-6)
    assert edge_pos.dtype == torch.float32


def test_DE04b_DE05_proposals_include_pi_offsets_and_all_moving_cells():
    from embryo4d.models.exclusion import ExclusionParams

    train, clean, moving, deviation = _de_endpoint_training()
    args = (train, np.array([0]), "C2", 0., _EndpointRng())
    base = make_migration_batch(*args, deviation=deviation)[0]
    params = ExclusionParams(np.array([0., 10.]), np.array([5., 5.]))
    result = make_migration_batch(
        train, np.array([0]), "C2", 0., _EndpointRng(), deviation=deviation,
        exclusion=params, dynamic_edges=True, return_edge_pos=True,
    )
    tf, _, rows, _, _, _, proposal = result
    assert not torch.equal(tf.x_rel, base.x_rel)
    assert np.any(deviation.det_disp != 0.0)
    assert 5 not in rows
    expected = tf.x_rel.numpy()[moving] + clean[1][moving] - clean[0][moving]
    np.testing.assert_allclose(proposal.numpy()[moving], expected, rtol=0.0, atol=1e-6)
    assert torch.equal(tf.x_rel[6:], proposal[6:])
    assert not torch.equal(tf.x_rel[5], proposal[5])
    with pytest.raises(ValueError, match="delta_a"):
        make_migration_batch(
            train, np.array([0]), "C2", 0., _EndpointRng(),
            deviation=dataclasses.replace(deviation, delta_a=None), dynamic_edges=True,
        )


def test_DE02_batch_does_not_modify_encoded_node_positions(monkeypatch):
    from embryo4d.models import migration

    train, _, _, deviation = _de_endpoint_training()
    original = migration.encode_frame
    seen = []

    def snapshot(*args, **kwargs):
        features = original(*args, **kwargs)
        seen.append((features, features.x_rel.copy()))
        return features

    monkeypatch.setattr(migration, "encode_frame", snapshot)
    packed = make_migration_batch(
        train, np.array([0]), "C2", 0., _EndpointRng(), deviation=deviation,
        dynamic_edges=True, return_edge_pos=True,
    )
    features, positions = seen[0]
    np.testing.assert_array_equal(features.x_rel, positions)
    assert not torch.equal(packed[0].x_rel, packed[-1])


def test_DE06_dynamic_sampling_uses_float32_edges_and_float64_flow(monkeypatch):
    train = _train("C2", n_frames=2)
    moving = np.arange(len(train.frames[0].pos))
    deviation = dataclasses.replace(
        _deviation_for(train), delta_a=np.zeros_like(train.migration.delta),
        det_disp=np.zeros_like(train.migration.delta),
    )
    op = MigrationOperator("C2", hidden=8, deviation_input=True, edge_deviation=True)
    op.dynamic_edges = True
    losses = op.fit(train, 0., epochs=1, seed=30, deviation=deviation)
    assert len(losses) == 1 and np.isfinite(losses[0])
    frame = train.frames[0]
    tf = collate_frames([encode_frame(frame, "C2", train.envelope_axes)])
    offsets = np.zeros_like(frame.pos)
    offsets[moving] = np.tile([0.1, 0.2, -0.3], (len(moving), 1))
    original = op.net.forward
    edge_inputs = []

    def record(tf, extra, *, edge_pos=None):
        assert edge_pos.dtype == torch.float32
        edge_inputs.append(edge_pos.clone())
        return original(tf, extra, edge_pos=edge_pos)

    monkeypatch.setattr(op.net, "forward", record)
    opt = {"anchor_cen": deviation.anchor_cen[0], "base_disp": offsets}
    samples = op._sample_torch(tf, moving, torch.Generator().manual_seed(1), **opt)
    assert samples.dtype == torch.float64
    assert all(pos.dtype == torch.float32 for pos in edge_inputs)
    assert not torch.equal(edge_inputs[0], edge_inputs[-1])

    edge_pos = edge_inputs[0]
    translated = edge_pos + torch.tensor([10., -20., 30.])
    deformed = edge_pos.clone()
    deformed[0] += torch.tensor([12., -14., 18.])
    extra = torch.zeros((len(tf.x_rel), op.net.extra_dim), dtype=torch.float32)
    with torch.no_grad():
        reference = op.net(tf, extra, edge_pos=edge_pos)
        shifted = op.net(tf, extra, edge_pos=translated)
        changed = op.net(tf, extra, edge_pos=deformed)
    torch.testing.assert_close(reference, shifted, rtol=0.0, atol=1e-6)
    assert not torch.allclose(reference, changed, rtol=0.0, atol=1e-6)
