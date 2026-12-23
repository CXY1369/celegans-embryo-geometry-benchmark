"""F1-F9 tests for directed fixed-identity B1 divisions."""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from torch import nn

from embryo4d.eval.anonymize import FIXED_IDENTITY_DIVISIONS
from embryo4d.eval.harness_m2 import build_inner_split, build_unit_train_tables, load_harness_data
from embryo4d.models import division as division_module
from embryo4d.models.division import (
    DivisionOperator,
    DivisionParams,
    division_batches,
    division_log_prob,
    division_log_prob_parts,
    division_targets,
    fixed_identity_mask,
    vmf_log_prob,
    symmetric_vmf_log_prob,
)
from embryo4d.models.features import (
    CellAttrs,
    DivisionSamples,
    DivisionRecord,
    FrameState,
    GROUPS,
    MigrationSamples,
    TrainingSet,
    build_training_set,
    encode_frame,
)
from embryo4d.models.generator import M2Generator


_SCRIPT_SPEC = importlib.util.spec_from_file_location(
    "run_m2_division_check_fixed_identity",
    Path(__file__).resolve().parents[1] / "scripts" / "run_m2_division_check.py",
)
assert _SCRIPT_SPEC is not None and _SCRIPT_SPEC.loader is not None
_SCRIPT_MODULE = importlib.util.module_from_spec(_SCRIPT_SPEC)
_SCRIPT_SPEC.loader.exec_module(_SCRIPT_MODULE)


@pytest.fixture(scope="module")
def b1_train_bundle() -> dict[str, Any]:
    data = load_harness_data()
    _, train_embryos, _ = build_inner_split(0, data.embryos)
    _, train_tables = build_unit_train_tables(
        data.traj_df,
        data.cells_df,
        data.events_df,
        train_embryos,
        0,
        "centered",
        data.seeds["b1_anonymization_base"],
    )
    envelopes = {e: data.envelopes_by_embryo[e] for e in sorted(train_embryos)}
    return {
        "tables": train_tables,
        "train": build_training_set(train_tables, envelopes),
    }


def _params(n: int, *, mu: tuple[float, float, float] = (1.0, 0.0, 0.0), kappa: float = 5.0) -> DivisionParams:
    return DivisionParams(
        torch.zeros((n, 3), dtype=torch.float64),
        torch.zeros((n, 3), dtype=torch.float64),
        torch.zeros(n, dtype=torch.float64),
        torch.zeros(n, dtype=torch.float64),
        torch.tensor(mu, dtype=torch.float64).repeat(n, 1),
        torch.full((n,), kappa, dtype=torch.float64),
    )


class _FixedDivisionNet(nn.Module):
    def forward(self, tf, mother_rows):
        del tf
        return _params(len(mother_rows), kappa=1e4)


def _sample_features(group: str):
    keys = ("ABa", "EMS", "ABp")
    attrs = CellAttrs(
        keys,
        np.array([2, 2, 2], dtype=np.int64),
        np.full(3, np.nan),
        np.ones(3, dtype=bool),
    )
    state = FrameState("syn", 0, 0.0, attrs, np.array([[-2.0, 0.0, 0.0], [0.0, 1.0, 0.0], [2.0, 0.0, 0.0]]))
    return encode_frame(state, group, np.ones(3))


def _fixed_identity_train() -> TrainingSet:
    attrs = CellAttrs(
        ("EMS", "ABa"),
        np.array([2, 2], dtype=np.int64),
        np.array([np.nan, np.nan]),
        np.array([True, True]),
    )
    frame = FrameState("syn", 0, 0.0, attrs, np.array([[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]))
    d_first = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    d_second = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    return TrainingSet(
        mode="B1",
        frame_name="centered",
        embryos=("syn",),
        frames=(frame,),
        migration=MigrationSamples(np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64), np.empty((0, 3))),
        division=DivisionSamples(
            np.array([0, 0], dtype=np.int64),
            np.array([0, 1], dtype=np.int64),
            d_first,
            d_second,
        ),
        envelope_axes=np.ones(3),
        sigma_z=np.ones(3),
    )


def test_m2_fixed_identity_F1_mixed_likelihood_and_parts() -> None:
    p = _params(3)
    delta = torch.zeros((3, 3), dtype=torch.float64)
    log_s = torch.zeros(3, dtype=torch.float64)
    u = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float64)
    symmetric = torch.tensor([False, True, True])
    mixed = division_log_prob(p, delta, log_s, u, symmetric=symmetric)
    exchanged = division_log_prob(p, delta, log_s, -u, symmetric=symmetric)
    assert torch.equal(mixed[1:], exchanged[1:])
    assert not torch.equal(mixed[0], exchanged[0])
    assert mixed[0] > exchanged[0]

    bool_symmetric = division_log_prob(p, delta, log_s, u, symmetric=True)
    bool_parts = division_log_prob_parts(p, delta, log_s, u, symmetric=True)
    assert torch.equal(bool_symmetric, bool_parts["total"])
    parts = division_log_prob_parts(p, delta, log_s, u, symmetric=symmetric)
    expected_direction = torch.where(
        symmetric,
        symmetric_vmf_log_prob(u, p.mu, p.kappa),
        vmf_log_prob(u, p.mu, p.kappa),
    )
    torch.testing.assert_close(parts["u"], expected_direction, rtol=0.0, atol=0.0)
    torch.testing.assert_close(parts["total"], parts["delta"] + parts["log_s"] + parts["u"], rtol=0.0, atol=0.0)


def test_m2_fixed_identity_F2_mask_is_sorted_and_group_specific(b1_train_bundle: dict[str, Any]) -> None:
    train = b1_train_bundle["train"]
    n = len(train.division.frame_idx)
    idx = np.arange(n, dtype=np.int64)
    mask = fixed_identity_mask(train, idx, "B1")
    keys = [
        train.frames[int(train.division.frame_idx[i])].attrs.keys[int(train.division.mother_idx[i])]
        for i in idx
    ]
    assert set(key for key, fixed in zip(keys, mask) if fixed) == {"EMS", "P2", "P3"}
    assert int(mask.sum()) == sum(key in FIXED_IDENTITY_DIVISIONS for key in keys)
    assert "P4" in keys and not mask[keys.index("P4")]

    shuffled = np.random.default_rng(17).permutation(idx)
    expected = np.asarray([key in FIXED_IDENTITY_DIVISIONS for key in np.asarray(keys)[np.sort(shuffled)]])
    np.testing.assert_array_equal(fixed_identity_mask(train, shuffled, "B1"), expected)
    for group in ("B2", "C2"):
        assert not fixed_identity_mask(train, shuffled, group).any()


def test_m2_fixed_identity_F3_d_first_follows_sorted_daughter_key(b1_train_bundle: dict[str, Any]) -> None:
    train = b1_train_bundle["train"]
    events = b1_train_bundle["tables"].events
    mask = fixed_identity_mask(train, np.arange(len(train.division.frame_idx)), "B1")
    for i in np.flatnonzero(mask):
        frame = train.frames[int(train.division.frame_idx[i])]
        mother = frame.attrs.keys[int(train.division.mother_idx[i])]
        rows = events[
            (events["embryo"].astype(str) == frame.embryo)
            & (events["mother"].astype(str) == mother)
            & (events["mother_end_frame"].astype(int) == frame.frame)
            & (events["t_div_min"].astype(float) > 0.0)
            & (~events["late_unconfirmed_2f"].astype(bool))
        ]
        assert len(rows) == 1
        row = rows.iloc[0]
        birth = next(state for state in train.frames if state.embryo == frame.embryo and state.frame == int(row["birth_frame"]))
        first_key = min(str(row["daughter_1"]), str(row["daughter_2"]))
        expected = birth.pos[birth.attrs.keys.index(first_key)]
        np.testing.assert_allclose(train.division.d_first[i], expected, rtol=0.0, atol=1e-9)


def test_m2_fixed_identity_F4_sampling_does_not_flip_fixed_rows() -> None:
    fixed = np.array([False, True, False])
    features_by_group = {group: _sample_features(group) for group in ("A", "B1", "C1")}
    for group, features in features_by_group.items():
        operator = DivisionOperator(group)
        operator.net = _FixedDivisionNet()
        positive = []
        for seed in range(200):
            first, second = operator.sample(
                features,
                np.arange(3),
                np.zeros((3, 3)),
                torch.Generator().manual_seed(seed),
                fixed_identity=fixed,
            )
            signs = (second - first) @ np.array([1.0, 0.0, 0.0])
            assert signs[1] > 0.0
            positive.append(signs[[0, 2]] > 0.0)
        ratio = np.mean(np.asarray(positive), axis=0)
        assert np.all((ratio >= 0.35) & (ratio <= 0.65)), (group, ratio)


def test_m2_fixed_identity_F5_preserves_random_consumption() -> None:
    fixed = np.array([False, True, False])
    features = _sample_features("C1")
    operator = DivisionOperator("C1")
    operator.net = _FixedDivisionNet()
    for seed in range(200):
        old_rng = torch.Generator().manual_seed(seed)
        new_rng = torch.Generator().manual_seed(seed)
        old_first, old_second = operator.sample(features, np.arange(3), np.zeros((3, 3)), old_rng)
        new_first, new_second = operator.sample(
            features,
            np.arange(3),
            np.zeros((3, 3)),
            new_rng,
            fixed_identity=fixed,
        )
        np.testing.assert_array_equal(new_first[[0, 2]], old_first[[0, 2]])
        np.testing.assert_array_equal(new_second[[0, 2]], old_second[[0, 2]])
        if np.array_equal(old_first[1], new_first[1]):
            np.testing.assert_array_equal(old_second[1], new_second[1])
        else:
            np.testing.assert_array_equal(new_first[1], old_second[1])
            np.testing.assert_array_equal(new_second[1], old_first[1])
        torch.testing.assert_close(torch.rand(1, generator=old_rng), torch.rand(1, generator=new_rng), rtol=0.0, atol=0.0)

    b2 = DivisionOperator("B2")
    b2.net = _FixedDivisionNet()
    b2_features = _sample_features("B2")
    old_rng = torch.Generator().manual_seed(991)
    new_rng = torch.Generator().manual_seed(991)
    old = b2.sample(b2_features, np.arange(3), np.zeros((3, 3)), old_rng)
    new = b2.sample(b2_features, np.arange(3), np.zeros((3, 3)), new_rng, fixed_identity=fixed)
    for actual, expected in zip(new, old):
        np.testing.assert_array_equal(actual, expected)
    assert torch.equal(old_rng.get_state(), new_rng.get_state())


class _RecordingDivision:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def sample(self, feats, mother_idx, mother_pos, generator, **kwargs):
        del feats, mother_idx, generator
        self.calls.append(kwargs)
        pos = np.asarray(mother_pos, dtype=np.float64)
        return pos.copy(), pos.copy()


def _generator_frame(group: str) -> FrameState:
    keys = ("ABa", "EMS", "P2", "P3", "P4")
    attrs = CellAttrs(
        keys,
        np.array([2, 2, 3, 3, 4], dtype=np.int64),
        np.full(5, np.nan),
        np.ones(5, dtype=bool),
    )
    return FrameState(group, 0, 0.0, attrs, np.arange(15, dtype=np.float64).reshape(5, 3))


def test_m2_fixed_identity_F6_generator_passes_mask_on_all_b1_branches() -> None:
    divisions = [DivisionRecord(0.5, key, (f"{key}.c0", f"{key}.c1")) for key in ("EMS", "P2", "P3", "ABa", "P4")]
    expected = {"EMS": True, "P2": True, "P3": True, "ABa": False, "P4": False}
    for sampling_mode in ("full", "all_mean", "no_delta_g2_5"):
        generator = M2Generator("C1", "m2", "m2", 0, 50, (), sampling_mode=sampling_mode)
        stub = _RecordingDivision()
        generator.division_op = stub
        generator._sample_m2_divisions(
            _generator_frame("B1"),
            divisions,
            np.ones(3),
            torch.Generator().manual_seed(1),
        )
        mask = dict(zip((d.mother_key for d in divisions), stub.calls[-1]["fixed_identity"]))
        assert mask == expected

    generator = M2Generator("B2", "m2", "m2", 0, 50, (), sampling_mode="full")
    stub = _RecordingDivision()
    generator.division_op = stub
    generator._sample_m2_divisions(
        _generator_frame("B2"),
        [DivisionRecord(0.5, "EMS", ("EMS.c0", "EMS.c1"))],
        np.ones(3),
        torch.Generator().manual_seed(1),
    )
    assert "fixed_identity" not in stub.calls[-1]


def test_m2_fixed_identity_F7_fit_passes_per_batch_mask(b1_train_bundle: dict[str, Any], monkeypatch) -> None:
    train = b1_train_bundle["train"]
    original = division_module.division_log_prob
    recorded: dict[str, list[np.ndarray]] = {}

    def record(p, delta, log_s, u, symmetric):
        recorded.setdefault(current_group, []).append(symmetric.detach().cpu().numpy().copy())
        return original(p, delta, log_s, u, symmetric)

    monkeypatch.setattr(division_module, "division_log_prob", record)
    for index, group in enumerate(("A", "B1", "C1")):
        current_group = group
        operator = DivisionOperator(group)
        operator.fit(train, 0.0, epochs=1, seed=700 + index, batch_size=256)
        batches = division_batches(train, 256, np.random.default_rng(700 + index))
        expected = []
        reordered_counts = []
        for batch in batches:
            unsorted_keys = [
                train.frames[int(train.division.frame_idx[i])].attrs.keys[int(train.division.mother_idx[i])]
                for i in batch
            ]
            sorted_batch = np.sort(batch)
            sorted_keys = [
                train.frames[int(train.division.frame_idx[i])].attrs.keys[int(train.division.mother_idx[i])]
                for i in sorted_batch
            ]
            unsorted_fixed = np.asarray(
                [key in FIXED_IDENTITY_DIVISIONS for key in unsorted_keys], dtype=bool
            )
            sorted_fixed = np.asarray(
                [key in FIXED_IDENTITY_DIVISIONS for key in sorted_keys], dtype=bool
            )
            reordered_counts.append(int(np.count_nonzero(unsorted_fixed != sorted_fixed)))
            expected.append(GROUPS[group].symmetric & ~sorted_fixed)
        assert any(reordered_counts)
        assert len(recorded[group]) == len(expected)
        for actual, want in zip(recorded[group], expected):
            np.testing.assert_array_equal(actual, want)
        assert any(np.any(~want) for want in expected)


class _RecordingEvalOperator:
    def __init__(self, first: np.ndarray, second: np.ndarray) -> None:
        self.first = first
        self.second = second
        self.fixed: list[np.ndarray] = []

    def sample(self, feats, mother_idx, mother_pos, generator, **kwargs):
        del feats, mother_idx, mother_pos, generator
        self.fixed.append(np.asarray(kwargs["fixed_identity"], dtype=bool).copy())
        return self.first.copy(), self.second.copy()


def test_m2_fixed_identity_F8_check_script_uses_mixed_mask(monkeypatch) -> None:
    train = _fixed_identity_train()
    true_first = train.division.d_first.copy()
    true_second = train.division.d_second.copy()
    operator = _RecordingEvalOperator(true_second, true_first)
    metrics, _ = _SCRIPT_MODULE._evaluate_group(
        operator,
        "C1",
        train,
        train.frames,
        train.division,
        [7],
    )
    np.testing.assert_array_equal(operator.fixed[0], np.array([True, False]))
    assert metrics["rms_mean_um"] == pytest.approx(0.5)

    observed: list[torch.Tensor] = []
    original_parts = _SCRIPT_MODULE.division_log_prob_parts

    def record_parts(p, delta, log_s, u, symmetric):
        observed.append(symmetric.detach().clone())
        return original_parts(p, delta, log_s, u, symmetric)

    monkeypatch.setattr(_SCRIPT_MODULE, "division_log_prob_parts", record_parts)
    _SCRIPT_MODULE._mean_log_prob_parts(_FixedDivisionNet(), "C1", train, np.array([1, 0]))
    assert len(observed) == 1
    torch.testing.assert_close(observed[0], torch.tensor([False, True]))

    calibration = _SCRIPT_MODULE._calibration(_FixedDivisionNet(), "C1", train, np.arange(2))
    assert calibration["mean_u_dot_mu"] == pytest.approx(0.0, abs=1e-12)

    records = [
        {"true_first": true_first[0], "true_second": true_second[0]},
        {"true_first": true_first[1], "true_second": true_second[1]},
    ]
    mixed = _SCRIPT_MODULE._prediction_metrics(
        [(true_second, true_first)],
        records,
        unordered=False,
        fixed_identity=np.array([True, False]),
    )
    assert mixed["rms_mean_um"] == pytest.approx(0.5)


def test_m2_fixed_identity_F9_rejects_mask_shape_and_dtype() -> None:
    operator = DivisionOperator("C1")
    operator.net = _FixedDivisionNet()
    with pytest.raises(ValueError, match="fixed_identity"):
        operator.sample(_sample_features("C1"), np.arange(3), np.zeros((3, 3)), torch.Generator(), fixed_identity=np.array([True, False]))

    p = _params(2)
    delta = torch.zeros((2, 3), dtype=torch.float64)
    log_s = torch.zeros(2, dtype=torch.float64)
    u = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=torch.float64)
    with pytest.raises(ValueError, match="shape"):
        division_log_prob(p, delta, log_s, u, symmetric=torch.ones(1, dtype=torch.bool))
    with pytest.raises(ValueError, match="torch.bool"):
        division_log_prob_parts(p, delta, log_s, u, symmetric=torch.ones(2, dtype=torch.float32))
