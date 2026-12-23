"""T4 tests for the M2 B2 generator path."""

from __future__ import annotations

import dataclasses
import json
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch

from embryo4d.baselines.base import B2TestInputs, TrainTables, build_b2_test_inputs
from embryo4d.baselines.l2 import L2Generator
from embryo4d.eval.harness_m2 import build_inner_split, build_unit_train_tables, load_harness_data
from embryo4d.eval.runner import _validate_sample_output_completeness
from embryo4d.models.features import B2EventCursor, DT_MIN, CellAttrs, DivisionRecord, FrameState, apply_lineage_step, build_training_set, t0_attrs_b2
from embryo4d.models.anchor import CausalAnchor, centered_anchor, loo_causal_anchors
from embryo4d.models.generator import M2Generator
from embryo4d.models.division import DivisionOperator
from embryo4d.models.migration import MigrationNet, MigrationOperator


@pytest.fixture(scope="module")
def real_bundle() -> dict[str, Any]:
    data = load_harness_data()
    _, train_embryos, _ = build_inner_split(0, data.embryos)
    train_b2, _ = build_unit_train_tables(
        data.traj_df,
        data.cells_df,
        data.events_df,
        train_embryos,
        0,
        "centered",
        data.seeds["b1_anonymization_base"],
    )
    registration = {
        "train_embryos": sorted(train_embryos),
        "train_envelopes": {e: data.envelopes_by_embryo[e] for e in sorted(train_embryos)},
    }
    emb = "Sample08"
    et = data.traj_df[data.traj_df["embryo"] == emb]
    ec = data.cells_df[data.cells_df["embryo"] == emb]
    ee = data.events_df[data.events_df["embryo"] == emb]
    eval_frames = data.eval_frames_df[
        (data.eval_frames_df["embryo"] == emb) & (data.eval_frames_df["stage_min"] <= 50)
    ]
    schedule = [
        (int(row.stage_min), int(row.frame), float(row.t_min))
        for row in eval_frames.sort_values("t_min").itertuples(index=False)
    ]
    test_inputs = build_b2_test_inputs(emb, et, ec, ee, schedule, frame="centered")
    grid_inputs = build_b2_test_inputs(
        emb,
        et,
        ec,
        ee,
        [
            (None, int(et.loc[np.isclose(et["t_min"], k * DT_MIN), "frame"].iloc[0]), k * DT_MIN)
            for k in range(14)
        ],
        frame="centered",
    )
    return {
        "data": data,
        "train_tables": train_b2,
        "registration": registration,
        "test_inputs": test_inputs,
        "grid_inputs": grid_inputs,
        "train_embryos": sorted(train_embryos),
    }


class _StubDivision:
    def __init__(self, group: str) -> None:
        self.group = group
        self.calls: list[tuple[np.ndarray, np.ndarray]] = []
        self.outputs: list[tuple[np.ndarray, np.ndarray]] = []

    def sample(self, feats, mother_idx, mother_pos, generator):
        import torch

        idx = np.asarray(mother_idx, dtype=np.int64).copy()
        pos = np.asarray(mother_pos, dtype=np.float64).copy()
        self.calls.append((idx, pos))
        if len(pos) == 0:
            return pos.copy(), pos.copy()
        noise = torch.randn((len(pos), 3), dtype=torch.float64, generator=generator).numpy()
        first = pos + noise
        second = pos - noise
        self.outputs.append((first.copy(), second.copy()))
        return first, second


class _StubMigration:
    def __init__(self) -> None:
        self.calls: list[tuple[tuple[str, ...], np.ndarray]] = []

    def displacement(self, keys, cell_lifespans):
        key_tuple = tuple(str(k) for k in keys)
        out = np.asarray([[0.01 * (i + 1), 0.02 * (i + 1), -0.03 * (i + 1)] for i in range(len(key_tuple))])
        if len(out) == 0:
            out = np.empty((0, 3), dtype=np.float64)
        self.calls.append((key_tuple, out.copy()))
        return out


class _RecordedM2Migration:
    def __init__(self) -> None:
        self.calls: list[tuple[np.ndarray, bool, float]] = []
        self.zs: list[np.ndarray] = []

    def sample(self, feats, moving_idx, generator, *, z_scale=1.0):
        moving_idx = np.asarray(moving_idx, dtype=np.int64).copy()
        self.calls.append((moving_idx, feats.nbr is not None, float(z_scale)))
        self.zs.append(torch.randn((len(moving_idx), 3), generator=generator).numpy())
        return np.asarray(
            [[0.01 * (i + 1), 0.02 * (i + 1), -0.03 * (i + 1)] for i in range(len(moving_idx))],
            dtype=np.float64,
        )


class _StubL2:
    def _get_div_params(self, mother, founder, generation, letter_axis):
        return {
            "mu": np.asarray([1.0, 0.0, 0.0]),
            "kappa": 20.0,
            "dists": np.asarray([1.0]),
            "mid_offset": np.zeros(3),
        }


class _MeanDivision:
    group = "B2"

    def sample(self, feats, mother_idx, mother_pos, generator, *, mean=False, delta_noise_mask=None):
        del feats, mother_idx, generator, delta_noise_mask
        assert mean
        return mother_pos + 0.1, mother_pos - 0.1


def _stub_m2_generator(bundle: dict[str, Any], group: str, division: str, sampling_mode: str = "full"):
    gen = M2Generator(
        group, division, "m2", 0, 50, bundle["data"].embryos,
        epochs_div=1, base_c=50, sampling_mode=sampling_mode,
    )
    migration = _RecordedM2Migration()
    gen.migration_op = migration
    if division == "m2":
        gen.division_op = _StubDivision(group)
    else:
        gen.l2 = _StubL2()
    return gen, migration


def _fit_generator(bundle: dict[str, Any], division: str, group: str = "B2") -> M2Generator:
    gen = M2Generator(group, division, "l2_velocity", 0, 1, bundle["data"].embryos, epochs_div=1)
    gen.fit(bundle["train_tables"], bundle["registration"], "B2", "centered")
    return gen


def _expected_by_time(inputs: B2TestInputs) -> dict[float, tuple[str, ...]]:
    return {float(t): tuple(active) for _, _, t, active in inputs.eval_schedule}


def test_m2_generator_01_output_complete_m2_c2_l2(real_bundle) -> None:
    for group, division in (("B2", "m2"), ("C2", "m2"), ("B2", "l2")):
        gen = _fit_generator(real_bundle, division, group)
        out = gen.sample(real_bundle["test_inputs"], 1, [101])
        _validate_sample_output_completeness(
            out,
            _expected_by_time(real_bundle["test_inputs"]),
            generator=f"{division}-{group}",
            embryo="Sample08",
            frame="centered",
            mode="B2",
            n_samples=1,
        )


def test_m2_generator_02_lifespan_fields_do_not_pollute_rollout(real_bundle) -> None:
    polluted = dataclasses.replace(
        real_bundle["test_inputs"],
        cell_lifespans={
            key: {**value, "div_t_min": np.nan, "end_t_min": np.nan}
            for key, value in real_bundle["test_inputs"].cell_lifespans.items()
            if value.get("end_reason") == "no_daughters" or True
        },
    )
    for division in ("m2", "l2"):
        gen = _fit_generator(real_bundle, division)
        a = gen.sample(real_bundle["test_inputs"], 1, [102])
        b = gen.sample(polluted, 1, [102])
        pd.testing.assert_frame_equal(a, b, check_exact=True)


def test_m2_generator_03_truncation_is_prefix_stable(real_bundle) -> None:
    for limit in (15.0, 30.0, 45.0):
        truncated = dataclasses.replace(
            real_bundle["test_inputs"],
            eval_schedule=tuple(q for q in real_bundle["test_inputs"].eval_schedule if q[2] <= limit),
            lineage_events=tuple(ev for ev in real_bundle["test_inputs"].lineage_events if ev[0] <= limit),
        )
        gen = _fit_generator(real_bundle, "m2")
        full = gen.sample(real_bundle["test_inputs"], 1, [103])
        short = gen.sample(truncated, 1, [103])
        pd.testing.assert_frame_equal(full[full.t_min <= limit].reset_index(drop=True), short.reset_index(drop=True), check_exact=True)


def test_m2_generator_04_seeds_separate_m2_c2_l2(real_bundle) -> None:
    for group, division in (("B2", "m2"), ("C2", "m2"), ("B2", "l2")):
        gen = _fit_generator(real_bundle, division, group)
        a = gen.sample(real_bundle["test_inputs"], 1, [104])
        b = gen.sample(real_bundle["test_inputs"], 1, [104])
        c = gen.sample(real_bundle["test_inputs"], 1, [105])
        pd.testing.assert_frame_equal(a, b, check_exact=True)
        first_div_t = min(ev[0] for ev in real_bundle["test_inputs"].lineage_events)
        assert not np.array_equal(
            a.loc[a["t_min"] > first_div_t, ["ap", "lr", "dv"]].to_numpy(),
            c.loc[c["t_min"] > first_div_t, ["ap", "lr", "dv"]].to_numpy(),
        )


def test_m2_generator_05_one_step_cursor_and_positions(real_bundle, monkeypatch) -> None:
    import embryo4d.models.generator as generator_module

    gen = _fit_generator(real_bundle, "m2")
    gen.division_op = _StubDivision("B2")
    gen.migration_plug = _StubMigration()
    calls = []
    original_cursor = generator_module.B2EventCursor

    class RecordingCursor(original_cursor):
        def pop_until(self, t_hi):
            value = super().pop_until(t_hi)
            calls.append((float(t_hi), value))
            return value

    monkeypatch.setattr(generator_module, "B2EventCursor", RecordingCursor)
    out = gen.sample(real_bundle["grid_inputs"], 1, [106])
    assert len(calls) == 13
    assert len(gen.division_op.calls) == sum(bool(divs) for _, (divs, _) in calls)
    assert all(len(pos) == len(idx) for idx, pos in gen.division_op.calls)

    expected_event_calls = []
    for k in range(13):
        lo, hi = k * DT_MIN, (k + 1) * DT_MIN
        divisions = [
            (float(ev[0]), str(ev[1]), str(ev[2]), str(ev[3]))
            for ev in real_bundle["grid_inputs"].lineage_events
            if lo < ev[0] <= hi + 1e-9
        ]
        disappear = sorted(
            str(key)
            for key, lifespan in real_bundle["grid_inputs"].cell_lifespans.items()
            if lifespan.get("end_reason") == "no_daughters"
            and lo < float(lifespan["end_t_min"]) + 0.5 * DT_MIN <= hi + 1e-9
        )
        expected_event_calls.append((divisions, disappear))
    observed_event_calls = [
        (
            [(float(d.t_min), d.mother_key, d.daughter_keys[0], d.daughter_keys[1]) for d in divs],
            sorted(disappear),
        )
        for _, (divs, disappear) in calls
    ]
    assert observed_event_calls == expected_event_calls

    attrs, pos = t0_attrs_b2(real_bundle["grid_inputs"])
    pos = pos - pos.mean(axis=0, keepdims=True)
    reference_rng = torch.Generator().manual_seed(106)
    expected_by_grid = {0: {key: pos[i].copy() for i, key in enumerate(attrs.keys)}}
    for grid, (_, (divisions, disappear)) in enumerate(calls, start=1):
        if divisions:
            mothers = np.asarray([attrs.keys.index(d.mother_key) for d in divisions], dtype=np.int64)
            mother_pos = pos[mothers]
            noise = torch.randn((len(divisions), 3), dtype=torch.float64, generator=reference_rng).numpy()
            first, second = mother_pos + noise, mother_pos - noise
        else:
            first = np.empty((0, 3), dtype=np.float64)
            second = np.empty((0, 3), dtype=np.float64)
        new_attrs, kept_idx = apply_lineage_step(attrs, divisions, disappear)
        kept_keys = [attrs.keys[int(i)] for i in kept_idx]
        kept_pos = pos[kept_idx] + gen.migration_plug.displacement(kept_keys, real_bundle["grid_inputs"].cell_lifespans)
        daughters = np.stack([first, second], axis=1).reshape((-1, 3)) if divisions else np.empty((0, 3))
        pos = np.concatenate([kept_pos, daughters], axis=0)
        pos = pos - pos.mean(axis=0, keepdims=True)
        attrs = new_attrs
        expected_by_grid[grid] = {key: pos[i].copy() for i, key in enumerate(attrs.keys)}
    for grid, (_, _, t_min, active) in enumerate(real_bundle["grid_inputs"].eval_schedule):
        got = out[out["t_min"] == t_min].set_index("cell_key")
        assert set(got.index) == set(active)
        for key in active:
            np.testing.assert_allclose(
                got.loc[key, ["ap", "lr", "dv"]].to_numpy(dtype=np.float64),
                expected_by_grid[grid][key],
                rtol=0.0,
                atol=1e-9,
            )


def test_m2_generator_06_migration_plugin_matches_l2(real_bundle) -> None:
    gen = _fit_generator(real_bundle, "m2")
    l2 = L2Generator()
    l2.fit(real_bundle["train_tables"], real_bundle["registration"], "B2", "centered")
    keys = tuple(real_bundle["test_inputs"].t0_state)
    got = gen.migration_plug.displacement(keys, real_bundle["test_inputs"].cell_lifespans)
    want = np.stack(
        [
            l2._get_vel(
                key,
                real_bundle["test_inputs"].cell_lifespans[key]["founder"],
                real_bundle["test_inputs"].cell_lifespans[key]["generation"],
            )
            * DT_MIN
            for key in keys
        ]
    )
    np.testing.assert_allclose(got, want, rtol=0.0, atol=1e-12)


def test_m2_generator_07_off_grid_query_is_rejected(real_bundle) -> None:
    bad = dataclasses.replace(
        real_bundle["test_inputs"],
        eval_schedule=((None, 0, 0.5, tuple(real_bundle["test_inputs"].t0_state)),),
    )
    gen = _fit_generator(real_bundle, "m2")
    with pytest.raises(ValueError, match="grid"):
        gen.sample(bad, 1, [107])


def test_m2_generator_08_fit_checks(real_bundle, tmp_path) -> None:
    base = dict(
        group="B2", division="m2", migration="l2_velocity", fold_id=0, c=1,
        all_embryos=real_bundle["data"].embryos, epochs_div=1,
    )
    cases = [
        (dict(fold_id=1), "fold"),
        (dict(registration={"train_embryos": []}), "registration"),
        (dict(group="B1"), "group"),
        (dict(frame="fixed"), "frame"),
        (dict(migration="cfm"), "migration"),
        (dict(division="l2", group="C2"), "division"),
    ]
    for overrides, _ in cases:
        kwargs = dict(base)
        registration = real_bundle["registration"]
        kwargs.update({k: v for k, v in overrides.items() if k not in {"registration", "frame"}})
        gen = M2Generator(**kwargs)
        with pytest.raises(ValueError):
            gen.fit(real_bundle["train_tables"], overrides.get("registration", registration), "B2", overrides.get("frame", "centered"))

    metadata = tmp_path / "weights.json"
    metadata.write_text("{}\n", encoding="utf-8")
    gen = M2Generator(**base, division_weights=str(tmp_path / "weights.pt"))
    with pytest.raises(ValueError, match="metadata"):
        gen.fit(real_bundle["train_tables"], real_bundle["registration"], "B2", "centered")


def test_m2_generator_09_m2_migration_kept_cells_and_c2_graph(real_bundle) -> None:
    b2, b2_migration = _stub_m2_generator(real_bundle, "B2", "m2")
    c2, c2_migration = _stub_m2_generator(real_bundle, "C2", "l2")
    b2.rollout_trajectory(real_bundle["grid_inputs"], 201)
    c2.rollout_trajectory(real_bundle["grid_inputs"], 201)
    assert len(b2_migration.calls) == 13
    assert len(c2_migration.calls) == 13
    assert all(not has_graph for _, has_graph, _ in b2_migration.calls)
    assert all(has_graph for _, has_graph, _ in c2_migration.calls)
    for migration in (b2_migration, c2_migration):
        attrs, _ = t0_attrs_b2(real_bundle["grid_inputs"])
        cursor = B2EventCursor(real_bundle["grid_inputs"])
        expected_kept = []
        for grid in range(13):
            divisions, disappear = cursor.pop_until((grid + 1) * DT_MIN)
            attrs, kept_idx = apply_lineage_step(attrs, divisions, disappear)
            expected_kept.append(len(kept_idx))
        assert [len(idx) for idx, _, _ in migration.calls] == expected_kept


def test_m2_generator_10_m2_rollout_prefix_and_lifespan_fields_are_stable(real_bundle) -> None:
    full_inputs = real_bundle["grid_inputs"]
    short_inputs = dataclasses.replace(
        full_inputs,
        eval_schedule=tuple(q for q in full_inputs.eval_schedule if q[2] <= 10 * DT_MIN),
        lineage_events=tuple(ev for ev in full_inputs.lineage_events if ev[0] <= 10 * DT_MIN),
    )
    polluted = dataclasses.replace(
        full_inputs,
        cell_lifespans={key: {**value, "div_t_min": np.nan, "end_t_min": np.nan} for key, value in full_inputs.cell_lifespans.items()},
    )
    gen, _ = _stub_m2_generator(real_bundle, "B2", "m2")
    full = gen.sample(full_inputs, 1, [202])
    short = gen.sample(short_inputs, 1, [202])
    polluted_out = gen.sample(polluted, 1, [202])
    pd.testing.assert_frame_equal(full[full.t_min <= 10 * DT_MIN].reset_index(drop=True), short.reset_index(drop=True), check_exact=True)
    pd.testing.assert_frame_equal(full, polluted_out, check_exact=True)


def test_m2_generator_11_sample_is_projection_of_full_trajectory(real_bundle) -> None:
    gen, _ = _stub_m2_generator(real_bundle, "B2", "m2")
    trajectory = gen.rollout_trajectory(real_bundle["test_inputs"], 203)
    sampled = gen.sample(real_bundle["test_inputs"], 1, [203])
    rows = []
    for frame in trajectory:
        active = next((q[3] for q in real_bundle["test_inputs"].eval_schedule if q[2] == frame.t_min), ())
        for key in active:
            idx = frame.attrs.keys.index(key)
            rows.append((0, key, frame.t_min, *frame.pos[idx]))
    expected = pd.DataFrame(rows, columns=["sample_id", "cell_key", "t_min", "ap", "lr", "dv"])
    pd.testing.assert_frame_equal(sampled.reset_index(drop=True), expected.reset_index(drop=True), check_exact=True)


def test_m2_generator_12_all_mean_is_seed_independent(real_bundle) -> None:
    gen, _ = _stub_m2_generator(real_bundle, "B2", "l2", sampling_mode="all_mean")
    gen.division_op = _MeanDivision()
    a = gen.sample(real_bundle["test_inputs"], 1, [204])
    b = gen.sample(real_bundle["test_inputs"], 1, [205])
    pd.testing.assert_frame_equal(a, b, check_exact=True)


def test_m2_generator_13_c51_metadata_and_weighted_fit_contract() -> None:
    gen = M2Generator("B2", "m2", "m2", 0, 51, ["A", "B"], base_c=50, multistep=True)
    metadata = gen._expected_migration_metadata(["A", "B"], np.ones(3))
    assert metadata["multistep"] is True
    assert metadata["finetune"] == {
        "seed": gen._seed(51), "steps": 2000, "n_start": 4, "horizon": 4,
        "lr": 1e-4, "division_seed": gen._seed(50), "division_epochs": gen.epochs_div,
    }
    with pytest.raises(ValueError, match="base_c"):
        M2Generator("B2", "m2", "m2", 0, 51, ["A", "B"], base_c=50, multistep=False)._validate_fit(
            None, None, "B2", "centered"
        )


def test_m2_generator_14_migration_rng_is_independent_of_division_rng(real_bundle) -> None:
    m2, m2_migration = _stub_m2_generator(real_bundle, "B2", "m2")
    l2, l2_migration = _stub_m2_generator(real_bundle, "B2", "l2")
    m2.rollout_trajectory(real_bundle["grid_inputs"], 206)
    l2.rollout_trajectory(real_bundle["grid_inputs"], 206)
    assert len(m2_migration.calls) == len(l2_migration.calls)
    for (m2_idx, _, _), (l2_idx, _, _) in zip(m2_migration.calls, l2_migration.calls):
        np.testing.assert_array_equal(m2_idx, l2_idx)
    for m2_z, l2_z in zip(m2_migration.zs, l2_migration.zs):
        np.testing.assert_array_equal(m2_z, l2_z)


def test_m2_generator_GA1_c52_target_contract(real_bundle) -> None:
    kwargs = dict(
        group="B2", division="m2", migration="m2", fold_id=0, c=52,
        all_embryos=real_bundle["data"].embryos, base_c=50, epochs_div=1,
        migration_target="noisy_current",
    )
    gen = M2Generator(**kwargs)
    gen._validate_fit(real_bundle["train_tables"], real_bundle["registration"], "B2", "centered")
    assert gen.sigma_aug_mig_um == 0.5
    assert isinstance(gen.sigma_aug_mig_um, float)
    with pytest.raises(ValueError, match="base_c"):
        M2Generator(**{**kwargs, "migration_target": "clean"})._validate_fit(
            real_bundle["train_tables"], real_bundle["registration"], "B2", "centered"
        )
    with pytest.raises(ValueError, match="multistep"):
        M2Generator(**{**kwargs, "multistep": True})._validate_fit(
            real_bundle["train_tables"], real_bundle["registration"], "B2", "centered"
        )
    with pytest.raises(ValueError, match="migration_target"):
        M2Generator(**{**kwargs, "migration_target": "bad"})._validate_fit(
            real_bundle["train_tables"], real_bundle["registration"], "B2", "centered"
        )


def test_m2_generator_GA3_c52_self_training_calls_real_fits(real_bundle, monkeypatch) -> None:
    division_calls = []
    migration_calls = []
    from embryo4d.models.division import DivisionOperator

    real_division_fit = DivisionOperator.fit
    real_migration_fit = MigrationOperator.fit

    def record_division(self, *args, **kwargs):
        division_calls.append(dict(kwargs))
        return real_division_fit(self, *args, **kwargs)

    def record_migration(self, *args, **kwargs):
        migration_calls.append(dict(kwargs))
        return real_migration_fit(self, *args, **kwargs)

    monkeypatch.setattr(DivisionOperator, "fit", record_division)
    monkeypatch.setattr(MigrationOperator, "fit", record_migration)
    gen = M2Generator(
        "B2", "m2", "m2", 0, 52, real_bundle["data"].embryos,
        epochs_div=1, epochs_mig=1, hidden=8, base_c=50,
        migration_target="noisy_current", sigma_aug_mig_um=0.25,
    )
    gen.fit(real_bundle["train_tables"], real_bundle["registration"], "B2", "centered")
    assert len(division_calls) == 1 and len(migration_calls) == 1
    assert division_calls[0]["sigma_aug_um"] == 0.5
    assert division_calls[0]["seed"] == gen._seed(50)
    assert migration_calls[0]["sigma_aug_um"] == 0.25
    assert migration_calls[0]["target_mode"] == "noisy_current"
    assert migration_calls[0]["seed"] == gen._seed(50)
    assert gen.division_op is not None and gen.division_op.net is not None
    assert gen.migration_op is not None and gen.migration_op.net is not None
    assert len(gen.division_loss_curve) == 1
    assert len(gen.migration_loss_curve) == 1


def test_m2_generator_GA2_migration_metadata_target_and_legacy_default(real_bundle, tmp_path) -> None:
    training = build_training_set(real_bundle["train_tables"], real_bundle["registration"]["train_envelopes"])
    clean = M2Generator(
        "B2", "l2", "m2", 0, 50, real_bundle["data"].embryos,
        hidden=8, epochs_mig=1, migration_target="clean",
    )
    net_path = tmp_path / "mig.pt"
    torch.save(MigrationNet("B2", hidden=8).state_dict(), net_path)
    metadata = clean._expected_migration_metadata(real_bundle["train_embryos"], training.sigma_z)
    metadata.update({"loss_curve": [1.0], "v0_curve": [], "finetune_result": None})
    legacy = dict(metadata)
    legacy.pop("migration_target")
    net_path.with_suffix(".json").write_text(json.dumps(legacy), encoding="utf-8")
    clean_with_legacy = M2Generator(
        "B2", "l2", "m2", 0, 50, real_bundle["data"].embryos,
        hidden=8, epochs_mig=1, migration_weights=str(net_path), migration_target="clean",
    )
    clean_with_legacy.fit(real_bundle["train_tables"], real_bundle["registration"], "B2", "centered")
    bad_target = dict(metadata)
    bad_target["migration_target"] = "clean"
    net_path.with_suffix(".json").write_text(json.dumps(bad_target), encoding="utf-8")
    with pytest.raises(ValueError, match="migration_target"):
        M2Generator(
            "B2", "l2", "m2", 0, 52, real_bundle["data"].embryos,
            hidden=8, epochs_mig=1, base_c=50, migration_target="noisy_current",
            migration_weights=str(net_path),
        ).fit(real_bundle["train_tables"], real_bundle["registration"], "B2", "centered")
    bad_sigma = dict(metadata)
    bad_sigma["migration_target"] = "noisy_current"
    net_path.with_suffix(".json").write_text(json.dumps(bad_sigma), encoding="utf-8")
    with pytest.raises(ValueError, match="sigma_aug_um"):
        M2Generator(
            "B2", "l2", "m2", 0, 52, real_bundle["data"].embryos,
            hidden=8, epochs_mig=1, base_c=50, migration_target="noisy_current", sigma_aug_mig_um=0.25,
            migration_weights=str(net_path),
        ).fit(real_bundle["train_tables"], real_bundle["registration"], "B2", "centered")


def test_m2_generator_D8_c53_configuration_contract(real_bundle) -> None:
    valid = M2Generator("B2", "m2", "m2", 0, 53, real_bundle["data"].embryos, base_c=50, migration_input="anchor_deviation")
    valid._validate_fit(real_bundle["train_tables"], real_bundle["registration"], "B2", "centered")
    empty_b1 = TrainTables(
        trajectories=pd.DataFrame(), cells=pd.DataFrame(), events=pd.DataFrame(), last_frames={}, mode="B1"
    )
    empty_registration = {"train_embryos": [], "train_envelopes": {}}
    for group in ("A", "B1", "C1"):
        invalid = M2Generator(group, "m2", "m2", 0, 53, [], base_c=50, migration_input="anchor_deviation")
        with pytest.raises(ValueError, match="anchor_deviation"):
            invalid._validate_fit(empty_b1, empty_registration, "B1", "centered")
    for kwargs, message in (
        ({"group": "A"}, "group"),
        ({"multistep": True}, "multistep"),
        ({"migration_target": "noisy_current"}, "migration_target"),
        ({"migration": "l2_velocity"}, "migration"),
        ({"migration_input": "foo"}, "migration_input"),
    ):
        params = dict(group="B2", division="m2", migration="m2", fold_id=0, c=53, base_c=50, all_embryos=real_bundle["data"].embryos, migration_input="anchor_deviation")
        params.update(kwargs)
        with pytest.raises(ValueError, match=message):
            M2Generator(**params)._validate_fit(real_bundle["train_tables"], real_bundle["registration"], "B2", "centered")


def test_m2_generator_D9_c53_metadata_contract() -> None:
    gen = M2Generator("B2", "m2", "m2", 0, 53, ["A", "B"], base_c=50, migration_input="anchor_deviation")
    metadata = gen._expected_migration_metadata(["A", "B"], np.ones(3))
    assert metadata["migration_input"] == "anchor_deviation"
    assert metadata["extra_dim"] == 7
    assert metadata["anchor"] == {"kind": "l0_causal", "train": "leave_one_embryo_out", "inference": "full_table"}
    assert metadata["pos_scale_um"] == 10.0


def test_m2_generator_D9_legacy_position_metadata_and_nested_anchor_checks(real_bundle, tmp_path) -> None:
    gen = M2Generator(
        "B2", "l2", "m2", 0, 50, real_bundle["data"].embryos,
        hidden=8, epochs_mig=1, migration_target="clean",
    )
    path = tmp_path / "legacy.pt"
    torch.save(MigrationNet("B2", hidden=8).state_dict(), path)
    metadata = gen._expected_migration_metadata(real_bundle["train_embryos"], build_training_set(real_bundle["train_tables"], real_bundle["registration"]["train_envelopes"]).sigma_z)
    metadata.update({"loss_curve": [1.0], "v0_curve": [], "finetune_result": None})
    for key in ("migration_input", "extra_dim", "pos_scale_um", "anchor"):
        metadata.pop(key, None)
    path.with_suffix(".json").write_text(json.dumps(metadata), encoding="utf-8")
    gen = M2Generator(
        "B2", "l2", "m2", 0, 50, real_bundle["data"].embryos,
        hidden=8, epochs_mig=1, migration_weights=str(path), migration_target="clean",
    )
    gen.fit(real_bundle["train_tables"], real_bundle["registration"], "B2", "centered")


def test_m2_generator_D9_c53_metadata_mismatches_use_load_path(real_bundle, tmp_path) -> None:
    training = build_training_set(real_bundle["train_tables"], real_bundle["registration"]["train_envelopes"])
    deviation = __import__("embryo4d.models.anchor", fromlist=["build_deviation_set"]).build_deviation_set(
        training, loo_causal_anchors(real_bundle["train_tables"])
    )
    base_generator = M2Generator(
        "B2", "m2", "m2", 0, 53, real_bundle["data"].embryos,
        hidden=8, epochs_div=1, epochs_mig=1, base_c=50, migration_input="anchor_deviation",
    )
    metadata = base_generator._expected_migration_metadata(real_bundle["train_embryos"], deviation.sigma_z)
    metadata.update({"loss_curve": [1.0], "v0_curve": [], "finetune_result": None})
    weight_path = tmp_path / "c53.pt"
    torch.save(MigrationNet("B2", hidden=8, deviation_input=True).state_dict(), weight_path)

    mutations = {
        "missing_migration_input": lambda payload: payload.pop("migration_input"),
        "extra_dim": lambda payload: payload.__setitem__("extra_dim", payload["extra_dim"] + 1),
        "pos_scale_um": lambda payload: payload.__setitem__("pos_scale_um", payload["pos_scale_um"] + 1.0),
        "anchor_kind": lambda payload: payload["anchor"].__setitem__("kind", "wrong"),
        "anchor_train": lambda payload: payload["anchor"].__setitem__("train", "wrong"),
        "anchor_inference": lambda payload: payload["anchor"].__setitem__("inference", "wrong"),
        "anchor_extra": lambda payload: payload["anchor"].__setitem__("extra", True),
        "anchor_missing": lambda payload: payload.pop("anchor"),
        "migration_input": lambda payload: payload.__setitem__("migration_input", "position"),
    }
    for name, mutate in mutations.items():
        payload = json.loads(json.dumps(metadata))
        mutate(payload)
        weight_path.with_suffix(".json").write_text(json.dumps(payload), encoding="utf-8")
        gen = M2Generator(
            "B2", "m2", "m2", 0, 53, real_bundle["data"].embryos,
            hidden=8, epochs_div=1, epochs_mig=1, base_c=50, migration_input="anchor_deviation",
            migration_weights=str(weight_path),
        )
        with pytest.raises(ValueError, match="migration weight metadata mismatch"):
            gen.fit(real_bundle["train_tables"], real_bundle["registration"], "B2", "centered")

class _AnchorStepStub:
    def __init__(self) -> None:
        self.seen = []

    def raw(self, state):
        self.seen.append(state)
        values = np.asarray([
            [sum((index + 1) * ord(char) for index, char in enumerate(str(key))), len(str(key)) ** 2, float(index)]
            for index, key in enumerate(state.attrs.keys)
        ], dtype=np.float64)
        return values + state.t_min, np.ones(len(state.attrs.keys), dtype=bool)


class _DeviationStepMigration:
    def __init__(self) -> None:
        self.anchors = []

    def sample(self, feats, moving_idx, generator, *, z_scale=1.0, anchor_cen=None):
        self.anchors.append(np.asarray(anchor_cen).copy())
        return np.full((len(moving_idx), 3), 0.25)


def test_m2_generator_D10_step_uses_current_and_next_anchor() -> None:
    attrs = CellAttrs(("AB", "P1", "EMS", "P2"), np.zeros(4, dtype=np.int64), np.zeros(4), np.ones(4, dtype=bool))
    frame = FrameState("syn", 0, 0.0, attrs, np.arange(12, dtype=np.float64).reshape(4, 3))
    anchor = _AnchorStepStub()
    migration = _DeviationStepMigration()
    gen = M2Generator("B2", "m2", "m2", 0, 53, ["syn"], base_c=50, migration_input="anchor_deviation")
    gen.anchor = anchor
    gen.migration_op = migration
    gen.envelope_axes = np.ones(3) * 10
    gen.division_op = _StubDivision("B2")
    out = gen._step(
        frame,
        [DivisionRecord(0.5, "P2", ("C", "P3")), DivisionRecord(0.7, "AB", ("ABa", "ABp"))],
        ["EMS"],
        gen._make_rngs(7),
    )
    assert out.attrs.keys == ("P1", "C", "P3", "ABa", "ABp")
    raw0, _ = anchor.raw(frame)
    a0 = raw0 - raw0.mean(axis=0, keepdims=True)
    next_anchor_state = FrameState(
        "syn", 1, DT_MIN, out.attrs, np.zeros_like(out.pos),
    )
    raw1, _ = anchor.raw(next_anchor_state)
    a1 = raw1 - raw1.mean(axis=0, keepdims=True)
    first, second = gen.division_op.outputs[0]
    daughters = np.stack([first, second], axis=1).reshape((-1, 3))
    raw_expected = np.concatenate(
        [frame.pos[[1]] + (a1[:1] - a0[[1]]) + 0.25, daughters], axis=0,
    )
    expected = raw_expected - raw_expected.mean(axis=0, keepdims=True)
    np.testing.assert_array_equal(out.pos, expected)
    assert migration.anchors[0].shape == (4, 3)
    np.testing.assert_array_equal(migration.anchors[0], a0)
    assert anchor.seen[-1].frame == 1
    assert anchor.seen[-1].t_min == pytest.approx(DT_MIN)
    assert anchor.seen[-1].attrs.keys == out.attrs.keys
    for key, birth in zip(out.attrs.keys, out.attrs.birth_t_min, strict=True):
        if key in {"C", "P3", "ABa", "ABp"}:
            event = next(record for record in (DivisionRecord(0.5, "P2", ("C", "P3")), DivisionRecord(0.7, "AB", ("ABa", "ABp"))) if key in record.daughter_keys)
            assert birth == pytest.approx(event.t_min)


def test_m2_generator_D11_c53_self_training_uses_loo_anchor_and_seed(real_bundle, monkeypatch) -> None:
    calls = []
    division_calls = []
    real_fit = MigrationOperator.fit
    real_division_fit = DivisionOperator.fit

    def record_fit(self, *args, **kwargs):
        calls.append(dict(kwargs))
        return real_fit(self, *args, **kwargs)

    def record_division_fit(self, *args, **kwargs):
        division_calls.append(dict(kwargs))
        return real_division_fit(self, *args, **kwargs)

    monkeypatch.setattr(MigrationOperator, "fit", record_fit)
    monkeypatch.setattr(DivisionOperator, "fit", record_division_fit)
    gen = M2Generator(
        "B2", "m2", "m2", 0, 53, real_bundle["data"].embryos,
        epochs_div=1, epochs_mig=1, hidden=8, base_c=50, migration_input="anchor_deviation",
    )
    gen.fit(real_bundle["train_tables"], real_bundle["registration"], "B2", "centered")
    assert len(calls) == 1
    assert calls[0]["seed"] == gen._seed(53)
    assert calls[0]["sigma_aug_um"] == 0.5
    assert calls[0]["target_mode"] == "clean"
    assert calls[0]["deviation"] is not None
    assert len(division_calls) == 1
    assert division_calls[0]["seed"] == gen._seed(50)
    train = build_training_set(real_bundle["train_tables"], real_bundle["registration"]["train_envelopes"])
    loo = loo_causal_anchors(real_bundle["train_tables"])
    source = loo[real_bundle["train_embryos"][0]]
    state_index, state = next(
        (index, s) for index, s in enumerate(train.frames)
        if s.embryo == real_bundle["train_embryos"][0] and s.frame > 0
    )
    expected, _ = centered_anchor(source, state)
    actual = calls[0]["deviation"].anchor_cen[state_index]
    np.testing.assert_array_equal(actual, expected)
    full, _ = centered_anchor(CausalAnchor.fit(real_bundle["train_tables"]), state)
    assert np.max(np.abs(actual - full)) > 1e-6
    assert gen.anchor is not None
    assert gen.anchor.train_embryos == tuple(real_bundle["train_embryos"])


def test_m2_generator_D12_c53_rollout_is_finite_centered_and_reproducible(real_bundle) -> None:
    gen = M2Generator(
        "B2", "m2", "m2", 0, 53, real_bundle["data"].embryos,
        epochs_div=1, epochs_mig=1, hidden=8, base_c=50, migration_input="anchor_deviation",
    )
    gen.fit(real_bundle["train_tables"], real_bundle["registration"], "B2", "centered")
    first = gen.rollout_trajectory(real_bundle["grid_inputs"], 20261129)
    second = gen.rollout_trajectory(real_bundle["grid_inputs"], 20261129)
    assert len(first) == len(second)
    for left, right in zip(first, second, strict=True):
        assert np.all(np.isfinite(left.pos))
        np.testing.assert_allclose(left.pos.mean(axis=0), 0.0, atol=1e-9)
        np.testing.assert_array_equal(left.pos, right.pos)



@pytest.fixture
def repulsion_bundle():
    all_embryos = [f"synthetic_{i}" for i in range(6)]
    _, train_embryos, _ = build_inner_split(0, all_embryos)
    trajectories, cells, events = [], [], []
    founders = {"AB": "AB", "P1": "P1", "EMS": "EMS", "P2": "P2", "ABa": "AB", "ABp": "AB"}
    t_div = 1.5 * DT_MIN
    rng = np.random.default_rng(249)
    for embryo in train_embryos:
        positions_by_frame = []
        for frame_no in range(6):
            keys = ["AB", "P1", "EMS", "P2"] if frame_no < 2 else ["ABa", "ABp", "P1", "EMS", "P2"]
            x = np.column_stack((np.arange(len(keys), dtype=float), np.zeros((len(keys), 2))))
            x += 0.12 * rng.normal(size=x.shape)
            x -= x.mean(axis=0)
            positions_by_frame.append(dict(zip(keys, x, strict=True)))
            for key, (ap, lr, dv) in zip(keys, x, strict=True):
                trajectories.append(dict(embryo=embryo, cell=key, frame=frame_no, t_min=frame_no * DT_MIN,
                                         ap=ap, lr=lr, dv=dv))
        for key, founder in founders.items():
            daughter = key in {"ABa", "ABp"}
            cells.append(dict(
                embryo=embryo, cell=key, founder=founder, generation=3 if daughter else 2,
                birth_frame=2 if daughter else 0, birth_t_min=t_div if daughter else 0.,
                div_t_min=t_div if key == "AB" else np.nan, end_frame=1 if key == "AB" else 5,
                end_reason="divided" if key == "AB" else "recording_end", cycle_min=t_div if key == "AB" else np.nan,
            ))
        event = dict(embryo=embryo, mother="AB", daughter_1="ABa", daughter_2="ABp",
                     mother_end_frame=1, birth_frame=2, t_div_min=t_div, late_unconfirmed_2f=False)
        for prefix, coordinates in (
            ("mother_end", positions_by_frame[1]["AB"]),
            ("d1_birth", positions_by_frame[2]["ABa"]),
            ("d2_birth", positions_by_frame[2]["ABp"]),
        ):
            event.update({f"{prefix}_{axis}": value for axis, value in zip(("ap", "lr", "dv"), coordinates, strict=True)})
        events.append(event)
    tables = TrainTables(
        pd.DataFrame(trajectories), pd.DataFrame(cells), pd.DataFrame(events), dict.fromkeys(train_embryos, 5),
    )
    envelope = {"axes_body": np.eye(3).tolist(), "semi_axes_um": [20., 15., 12.]}
    registration = {"train_embryos": train_embryos, "train_envelopes": dict.fromkeys(train_embryos, envelope)}
    return all_embryos, tables, registration


def _repulsion_gen(bundle, c=55, **overrides):
    switches = {
        "edge_deviation": c >= 54,
        "repulsion": "pair_quadratic_v1" if c >= 55 else "none",
        "loss_weighting": "frame" if c == 56 else "row",
        "migration_input": "anchor_deviation", "epochs_mig": 1, "epochs_div": 1, "hidden": 8, "base_c": 50,
    }
    return M2Generator("C2", "m2", "m2", 0, c, bundle[0], **(switches | overrides))


def _fit_repulsion_gen(gen, bundle):
    gen.fit(bundle[1], bundle[2], "B2", "centered")
    return gen


def _fake_repulsion_fit(inputs, *, alpha=0.8, stop=()):
    from embryo4d.models.repulsion import RepulsionFit

    return RepulsionFit(
        r0_mid_t=(0., 200.), r0_um=(4., 4.), alpha=alpha, alpha_ci=(0.4, 1.2),
        iv_denominator=10., n_pairs=800, dropped={}, n_coincident=0, sensitivities={}, boot_alphas=(),
        n_boot=2000, boot_seed=20261231, train_embryos=inputs.train_embryos, input_sha256=inputs.input_sha256,
        stop_reasons=stop,
    )


def test_m2_generator_G1_repulsion_configuration_validation(repulsion_bundle):
    all_embryos, tables, registration = repulsion_bundle
    for c in (53, 54, 55, 56):
        _repulsion_gen(repulsion_bundle, c)._validate_fit(tables, registration, "B2", "centered")
    for c, overrides in (
        (54, {"migration_input": "position"}),
        (55, {"edge_deviation": False}),
        (54, {"loss_weighting": "frame"}),
        (54, {"repulsion_fit": "fixture.json"}),
    ):
        with pytest.raises(ValueError):
            _repulsion_gen(repulsion_bundle, c, **overrides)._validate_fit(tables, registration, "B2", "centered")
    b2 = M2Generator("B2", "m2", "m2", 0, 54, all_embryos, migration_input="anchor_deviation", edge_deviation=True)
    with pytest.raises(ValueError, match="edge_deviation"):
        b2._validate_fit(tables, registration, "B2", "centered")


def _expected_q_for_generator(training, baseline, params):
    from embryo4d.models.repulsion import repulsion_displacement

    q = baseline.delta_d.copy()
    for frame_idx in np.unique(training.migration.frame_idx):
        state = training.frames[frame_idx]
        rows = np.flatnonzero(training.migration.frame_idx == frame_idx)
        cells = training.migration.cell_idx[rows]
        disp, _ = repulsion_displacement(state.pos, state.t_min, cells, params)
        q[rows] -= disp[cells]
    return q


def test_m2_generator_G2_metadata_new_keys_enforced_and_legacy_c53_loads(repulsion_bundle, monkeypatch, tmp_path):
    from embryo4d.models import generator
    from embryo4d.models.anchor import build_deviation_set

    _, tables, registration = repulsion_bundle
    training = build_training_set(tables, registration["train_envelopes"])
    loo = loo_causal_anchors(tables)
    baseline = build_deviation_set(training, loo)
    fit = _fake_repulsion_fit(generator.fit_inputs(training, loo, tables.events))
    monkeypatch.setattr(generator, "fit_repulsion", _fake_repulsion_fit)
    q = _expected_q_for_generator(training, baseline, fit.params())
    q_sigma = np.std(q[baseline.supervised], axis=0, ddof=0)
    expected = {}
    for c in (53, 54, 55, 56):
        gen = _repulsion_gen(repulsion_bundle, c)
        expected[c] = gen._expected_migration_metadata(
            registration["train_embryos"], q_sigma if c >= 55 else baseline.sigma_z, fit if c >= 55 else None,
        )
        assert expected[c]["edge_deviation"] is (c >= 54)
        assert expected[c]["loss_weighting"] == ("frame" if c == 56 else "row")
        assert expected[c]["repulsion"] == (fit.metadata() if c >= 55 else None)

    weight_path = tmp_path / "migration.pt"
    torch.save(MigrationNet("C2", hidden=8, deviation_input=True).state_dict(), weight_path)
    old = {k: v for k, v in expected[53].items() if k not in {"edge_deviation", "loss_weighting", "repulsion"}}
    weight_path.with_suffix(".json").write_text(json.dumps(old))
    legacy = _fit_repulsion_gen(_repulsion_gen(repulsion_bundle, 53, migration_weights=str(weight_path)), repulsion_bundle)
    assert legacy.migration_op.net is not None

    for source, target, key in ((55, 54, "repulsion"), (56, 55, "loss_weighting")):
        # Match the seed and scale so each mismatch exercises the specific metadata key.
        metadata = expected[source] | {"seed": expected[target]["seed"], "sigma_z": expected[target]["sigma_z"]}
        weight_path.with_suffix(".json").write_text(json.dumps(metadata))
        with pytest.raises(ValueError, match=f"metadata mismatch for {key}"):
            _fit_repulsion_gen(_repulsion_gen(repulsion_bundle, target, migration_weights=str(weight_path)), repulsion_bundle)
    for c, key in ((55, "repulsion"), (54, "edge_deviation")):
        metadata = {k: v for k, v in expected[c].items() if k != key}
        weight_path.with_suffix(".json").write_text(json.dumps(metadata))
        with pytest.raises(ValueError, match=f"metadata mismatch for {key}"):
            _fit_repulsion_gen(_repulsion_gen(repulsion_bundle, c, migration_weights=str(weight_path)), repulsion_bundle)


@pytest.fixture
def record_repulsion_fit(monkeypatch):
    from embryo4d.models import generator

    original_fit = MigrationOperator.fit
    original_inputs = generator.fit_inputs
    received_fits, received_sources = [], []

    def capture_fit(self, training, **kwargs):
        received_fits.append((training, kwargs))
        return original_fit(self, training, **kwargs)

    def capture_inputs(training, sources, events):
        received_sources.append(sources)
        return original_inputs(training, sources, events)

    monkeypatch.setattr(MigrationOperator, "fit", capture_fit)
    monkeypatch.setattr(generator, "fit_inputs", capture_inputs)
    monkeypatch.setattr(generator, "fit_repulsion", _fake_repulsion_fit)
    return received_fits, received_sources


def test_m2_generator_G3_c55_self_training_uses_clean_residual_loo_and_c55_seed(repulsion_bundle, record_repulsion_fit):
    from embryo4d.models.anchor import build_deviation_set
    from embryo4d.models.features import GROUPS

    _, tables, _ = repulsion_bundle
    fits, sources = record_repulsion_fit
    ref_loo = loo_causal_anchors(tables)
    first = _fit_repulsion_gen(_repulsion_gen(repulsion_bundle, sigma_aug_mig_um=0.25), repulsion_bundle)
    second = _fit_repulsion_gen(_repulsion_gen(repulsion_bundle, sigma_aug_mig_um=1.0), repulsion_bundle)
    assert len(fits) == len(sources) == 2
    assert first.repulsion_fit_result is not None and second.repulsion_fit_result is not None
    for (training, kwargs), given_anchors in zip(fits, sources, strict=True):
        baseline = build_deviation_set(training, ref_loo)
        expected = _expected_q_for_generator(training, baseline, first.repulsion_fit_result.params())
        assert kwargs["seed"] == first._seed(55)
        assert kwargs["seed"] == 20261130 + 10000 * GROUPS["C2"].generator_idx + 55
        assert set(given_anchors) == set(training.embryos)
        assert all(e not in source.train_embryos for e, source in given_anchors.items())
        np.testing.assert_allclose(kwargs["deviation"].delta_d, expected, rtol=0, atol=1e-14)
        np.testing.assert_allclose(kwargs["deviation"].sigma_z, expected[baseline.supervised].std(axis=0), rtol=0, atol=1e-14)
    np.testing.assert_array_equal(fits[0][1]["deviation"].delta_d, fits[1][1]["deviation"].delta_d)
    assert not np.array_equal(expected, baseline.delta_d)


@pytest.fixture
def c55_step_bundle(repulsion_bundle, record_repulsion_fit):
    gen = _fit_repulsion_gen(_repulsion_gen(repulsion_bundle), repulsion_bundle)
    embryo = repulsion_bundle[2]["train_embryos"][0]
    attrs = CellAttrs(("AB", "P1", "EMS", "P2"), np.full(4, 2), np.zeros(4), np.ones(4, dtype=bool))
    pos = np.array([[0., 0., 0.], [0.35, 0., 0.], [0., 1.3, 0.], [8., 2., 1.]])
    return gen, FrameState(embryo, 1, DT_MIN, attrs, pos - pos.mean(axis=0))


@pytest.mark.parametrize("sampling_mode", ["full", "all_mean"], ids=["G4", "G5"])
def test_m2_generator_G4_G5_step_adds_repulsion_on_input_frame(c55_step_bundle, sampling_mode, monkeypatch):
    from embryo4d.models import generator

    gen, frame = c55_step_bundle
    gen.sampling_mode = sampling_mode
    divisions = [DivisionRecord(1.5 * DT_MIN, "AB", ("ABa", "ABp"))]
    kept = np.array([1, 2, 3])
    dd = np.array([[0.25, -0.1, 0.15], [0.2, 0.3, 0.4], [-0.15, 0.02, 0.1]])
    sample_calls, rep_calls, daughter_calls = [], [], []
    original_repulsion = generator.repulsion_displacement
    original_division = gen._sample_m2_divisions

    def sample(feats, moving_idx, rng, *, z_scale, anchor_cen):
        sample_calls.append((moving_idx.copy(), z_scale))
        return dd.copy()

    def record_repulsion(pos, t_min, indices, params):
        rep_calls.append((pos.copy(), indices.copy()))
        return original_repulsion(pos, t_min, indices, params)

    def record_daughters(*args, **kwargs):
        first, second = original_division(*args, **kwargs)
        daughter_calls.append(np.stack([first, second], axis=1).reshape(-1, 3))
        return first, second

    monkeypatch.setattr(gen.migration_op, "sample", sample)
    monkeypatch.setattr(generator, "repulsion_displacement", record_repulsion)
    monkeypatch.setattr(gen, "_sample_m2_divisions", record_daughters)
    out = gen._step(frame, divisions, [], gen._make_rngs(11))
    assert len(sample_calls) == len(rep_calls) == len(daughter_calls) == 1
    assert sample_calls[0][1] == (0. if sampling_mode == "all_mean" else 1.)
    np.testing.assert_array_equal(sample_calls[0][0], kept)
    np.testing.assert_array_equal(rep_calls[0][0], frame.pos)
    np.testing.assert_array_equal(rep_calls[0][1], kept)
    assert out.attrs.keys == ("P1", "EMS", "P2", "ABa", "ABp")
    anchor_k, _ = centered_anchor(gen.anchor, frame)
    anchor_next, _ = centered_anchor(gen.anchor, dataclasses.replace(out, pos=np.zeros_like(out.pos)))
    params = gen.repulsion_fit_result.params()
    rep, _ = original_repulsion(frame.pos, frame.t_min, kept, params)
    assert np.any(rep[kept] != 0.)
    np.testing.assert_array_equal(rep[0], 0.)
    without_mother, _ = original_repulsion(frame.pos[kept], frame.t_min, np.arange(3), params)
    assert not np.allclose(rep[kept], without_mother)
    expected_kept = frame.pos[kept] + (anchor_next[:3] - anchor_k[kept]) + dd + rep[kept]
    raw = np.concatenate((expected_kept, daughter_calls[0]))
    np.testing.assert_allclose(out.pos, raw - raw.mean(axis=0), rtol=0, atol=1e-14)


def test_m2_generator_G6_c54_c56_fit_real_flow_with_expected_settings(repulsion_bundle, record_repulsion_fit, monkeypatch):
    from embryo4d.models import migration

    fits, _ = record_repulsion_fit
    loss_weightings = []
    original = migration._migration_loss

    def record_loss(velocity, delta, z, row_frame=None, weighting="row"):
        loss_weightings.append((weighting, row_frame is not None))
        return original(velocity, delta, z, row_frame, weighting)

    monkeypatch.setattr(migration, "_migration_loss", record_loss)
    a = _fit_repulsion_gen(_repulsion_gen(repulsion_bundle, 54), repulsion_bundle)
    b = _fit_repulsion_gen(_repulsion_gen(repulsion_bundle, 56), repulsion_bundle)
    assert a.migration_op.net.backbone.net.edge_mlps[0][0].in_features == 2 * a.hidden + 7
    assert fits[0][1]["seed"] == a._seed(54)
    assert a._expected_migration_metadata(repulsion_bundle[2]["train_embryos"], a.migration_op.sigma_z)["edge_deviation"]
    assert fits[1][1]["seed"] == b._seed(56)
    assert fits[1][1]["loss_weighting"] == "frame"
    assert set(loss_weightings) == {("row", False), ("frame", True)}


def test_m2_generator_G7_scientific_stop_prevents_fit(repulsion_bundle, monkeypatch):
    from embryo4d.models import generator

    called = []
    original = MigrationOperator.fit

    def record(self, *args, **kwargs):
        called.append(True)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(MigrationOperator, "fit", record)
    monkeypatch.setattr(generator, "fit_repulsion", lambda inputs: _fake_repulsion_fit(inputs, stop=("ci_includes_zero",)))
    with pytest.raises(generator.RepulsionStop, match="ci_includes_zero"):
        _fit_repulsion_gen(_repulsion_gen(repulsion_bundle), repulsion_bundle)
    assert called == []


def test_m2_generator_G8_repulsion_file_hash_and_alpha(repulsion_bundle, monkeypatch, tmp_path):
    from embryo4d.models import generator

    _, tables, registration = repulsion_bundle
    train = build_training_set(tables, registration["train_envelopes"])
    inputs = generator.fit_inputs(train, loo_causal_anchors(tables), tables.events)
    result = _fake_repulsion_fit(inputs, alpha=0.91)
    path = tmp_path / "repulsion_fit_C2.json"
    calls = []

    def record(inputs):
        calls.append(inputs)
        return _fake_repulsion_fit(inputs)

    monkeypatch.setattr(generator, "fit_repulsion", record)
    path.write_text(json.dumps(result.to_json() | {"input_sha256": "changed"}))
    with pytest.raises(ValueError, match="input_sha256"):
        _fit_repulsion_gen(_repulsion_gen(repulsion_bundle, repulsion_fit=str(path)), repulsion_bundle)
    path.write_text(json.dumps(result.to_json()))
    gen = _fit_repulsion_gen(_repulsion_gen(repulsion_bundle, repulsion_fit=str(path)), repulsion_bundle)
    assert gen.repulsion_fit_result.alpha == 0.91
    assert calls == []


@pytest.mark.parametrize("switches", [
    {"pi": "short_range_exclusion_v1"},
    {"noise_prior": "bond_precision_v1"},
    {"edge_geometry": "dynamic_proposal_v1"},
    {"division_base": "anchor_midpoint_v1"},
    {"reversion": "kappa_piecewise_v1"},
    {"loss_weighting": "time_window_equal_v1"},
    {"t0_birth": "typo"},
])
def test_m2_generator_GN01_new_model_switches_require_ct0(repulsion_bundle, switches):
    _, tables, registration = repulsion_bundle
    with pytest.raises(ValueError, match="t0_birth"):
        _repulsion_gen(repulsion_bundle, 56, **switches)._validate_fit(tables, registration, "B2", "centered")
    if "t0_birth" not in switches:
        _repulsion_gen(repulsion_bundle, 56, t0_birth="median_beff_v1", **switches)._validate_fit(
            tables, registration, "B2", "centered",
        )


def test_m2_generator_GN01_ct0_whitelist_accepts_chains_and_requires_repulsion(repulsion_bundle, monkeypatch, tmp_path):
    _, tables, registration = repulsion_bundle
    ct0 = {"t0_birth": "median_beff_v1"}
    for switches in (
        {},
        {"noise_prior": "bond_precision_v1", "edge_geometry": "dynamic_proposal_v1", "pi": "short_range_exclusion_v1"},
        {"noise_prior": "bond_precision_v1", "division_base": "anchor_midpoint_sep_prior_v1"},
        {"pi": "short_range_exclusion_v1", "division_base": "anchor_midpoint_v1", "loss_weighting": "time_window_equal_v1"},
    ):
        _repulsion_gen(repulsion_bundle, 56, **ct0, **switches)._validate_fit(tables, registration, "B2", "centered")
    with pytest.raises(ValueError, match="repulsion"):
        _repulsion_gen(repulsion_bundle, 56, **ct0, pi="short_range_exclusion_v1", repulsion="none")._validate_fit(
            tables, registration, "B2", "centered",
        )
    from embryo4d.models import exclusion, generator

    # Reuse a checked U14 fixture. The short trajectories cannot fill U14's time bins.
    training = build_training_set(tables, registration["train_envelopes"])
    loo = loo_causal_anchors(tables, "median_beff_v1")
    repulsion = _fake_repulsion_fit(generator.fit_inputs(training, loo, tables.events))
    cache = tmp_path / "repulsion_fit.json"
    cache.write_text(json.dumps(repulsion.to_json()), encoding="utf-8")

    project = exclusion.apply_exclusion
    movements = []

    def record(pos, *args, **kwargs):
        output, stats = project(pos, *args, **kwargs)
        movements.append((stats["n_moved_cells"], np.max(np.abs(output - pos))))
        return output, stats

    monkeypatch.setattr(exclusion, "apply_exclusion", record)
    gen = _repulsion_gen(
        repulsion_bundle, 56, **ct0, pi="short_range_exclusion_v1", repulsion_fit=str(cache),
    )
    _fit_repulsion_gen(gen, repulsion_bundle)
    assert len(gen.migration_loss_curve) == len(gen.division_loss_curve) == 1
    assert any(count > 0 and distance > 1e-9 for count, distance in movements)
    weights = gen._expected_migration_metadata(registration["train_embryos"], gen.migration_op.sigma_z, repulsion)
    assert weights["pi"]["r_table"] == {"mid_t_min": [0., 200.], "d_um": [4., 4.]}
    assert "pi" not in gen._expected_weight_metadata(registration["train_embryos"])


@pytest.mark.parametrize(("controls", "migration_seed", "division_seed"), [
    ({"seed_config": 57}, 20261130 + 110000 + 57, 20261130 + 110000 + 50),
    ({"cv_seed_base": 20262202}, 20262203, 20262204),
])
def test_m2_generator_GN02_training_seed_controls(repulsion_bundle, monkeypatch, controls, migration_seed, division_seed):
    calls = {}
    original_division_fit = DivisionOperator.fit
    original_migration_fit = MigrationOperator.fit

    def record_division(self, *args, **kwargs):
        calls["division"] = kwargs["seed"]
        return original_division_fit(self, *args, **kwargs)

    def record_migration(self, *args, **kwargs):
        calls["migration"] = kwargs["seed"]
        return original_migration_fit(self, *args, **kwargs)

    monkeypatch.setattr(DivisionOperator, "fit", record_division)
    monkeypatch.setattr(MigrationOperator, "fit", record_migration)
    gen = _fit_repulsion_gen(_repulsion_gen(repulsion_bundle, 54, **controls), repulsion_bundle)
    assert calls == {"division": division_seed, "migration": migration_seed}
    trained = repulsion_bundle[2]["train_embryos"]
    migration = gen._expected_migration_metadata(trained, gen.migration_op.sigma_z)
    division = gen._expected_weight_metadata(trained)
    assert migration["seed"] == migration_seed
    assert division["seed"] == division_seed
    assert {key: migration[key] for key in controls} == controls
    if "seed_config" in controls:
        assert "seed_config" not in division
    else:
        assert division["cv_seed_base"] == controls["cv_seed_base"]


def test_m2_generator_GN02_seed_controls_are_mutually_exclusive(repulsion_bundle):
    with pytest.raises(ValueError, match="seed_config.*cv_seed_base"):
        _fit_repulsion_gen(
            _repulsion_gen(repulsion_bundle, 54, seed_config=57, cv_seed_base=20262202), repulsion_bundle,
        )


def test_m2_generator_GN02_bootstrap_seed_reaches_fit_and_validates_file(repulsion_bundle, monkeypatch, tmp_path):
    from embryo4d.models import generator

    original_fit = generator.fit_repulsion
    calls = []

    def record(inputs, **kwargs):
        result = original_fit(inputs, **kwargs)
        calls.append((kwargs.get("seed"), result))
        return result

    monkeypatch.setattr(generator, "fit_repulsion", record)
    controls = {"cv_seed_base": 20262202}
    # The short fixture lacks later r0 windows, so U14 records its seed on a scientific stop.
    with pytest.raises(generator.RepulsionStop, match="r0_empty_bin"):
        _fit_repulsion_gen(_repulsion_gen(repulsion_bundle, 56, **controls), repulsion_bundle)
    assert len(calls) == 1
    received_seed, result = calls[0]
    assert received_seed == result.boot_seed == 20262207

    path = tmp_path / "repulsion_fit.json"
    path.write_text(json.dumps(result.to_json() | {"boot_seed": 20261231}), encoding="utf-8")
    with pytest.raises(ValueError, match="repulsion_fit mismatch for boot_seed"):
        _fit_repulsion_gen(_repulsion_gen(repulsion_bundle, 56, repulsion_fit=str(path), **controls), repulsion_bundle)
    path.write_text(json.dumps(result.to_json()), encoding="utf-8")
    with pytest.raises(generator.RepulsionStop, match="r0_empty_bin"):
        _fit_repulsion_gen(_repulsion_gen(repulsion_bundle, 56, repulsion_fit=str(path), **controls), repulsion_bundle)
    assert len(calls) == 1


@pytest.fixture
def cv_generator_bundle(repulsion_bundle):
    _, tables, registration = repulsion_bundle
    embryos = ["Sample05", "Sample06"]
    names = dict(zip(registration["train_embryos"], embryos, strict=True))
    tables = dataclasses.replace(
        tables,
        trajectories=tables.trajectories.assign(embryo=tables.trajectories["embryo"].map(names)),
        cells=tables.cells.assign(embryo=tables.cells["embryo"].map(names)),
        events=tables.events.assign(embryo=tables.events["embryo"].map(names)),
        last_frames={names[key]: frame for key, frame in tables.last_frames.items()},
    )
    tables.cells.loc[tables.cells["birth_frame"] == 0, "birth_t_min"] = -5.0
    registration = {
        "train_embryos": embryos,
        "train_envelopes": {names[key]: value for key, value in registration["train_envelopes"].items()},
    }
    return embryos, tables, registration


def test_m2_generator_GN05_explicit_training_embryos_skip_inner_split(cv_generator_bundle, monkeypatch):
    from embryo4d.models import generator

    def unexpected_split(*args):
        pytest.fail("explicit training embryos must bypass build_inner_split")

    monkeypatch.setattr(generator, "build_inner_split", unexpected_split)
    embryos, tables, registration = cv_generator_bundle
    valid = _repulsion_gen(cv_generator_bundle, 54, expected_train_embryos=embryos[::-1])
    assert valid._validate_fit(tables, registration, "B2", "centered")[0] == embryos
    with pytest.raises(ValueError, match="training embryo sets do not match"):
        _repulsion_gen(cv_generator_bundle, 54, expected_train_embryos=embryos[:1])._validate_fit(
            tables, registration, "B2", "centered",
        )
    with pytest.raises(ValueError, match="CV_I0"):
        _repulsion_gen(cv_generator_bundle, 54, expected_train_embryos=["Sample04"])._validate_fit(
            tables, registration, "B2", "centered",
        )
    leaked_events = dataclasses.replace(tables, events=tables.events.assign(embryo="Sample07"))
    with pytest.raises(ValueError, match="training embryo sets do not match"):
        valid._validate_fit(leaked_events, registration, "B2", "centered")


@pytest.mark.parametrize("mode", ["legacy", "cv", "preview"])
def test_m2_generator_GN04_weight_metadata_and_legacy_extras(cv_generator_bundle, tmp_path, mode):
    from embryo4d.models import generator
    from embryo4d.models.anchor import build_deviation_set
    from embryo4d.models.division import DivisionNet
    from embryo4d.models.repulsion import residual_deviation

    embryos, tables, registration = cv_generator_bundle
    rule = "zero" if mode == "legacy" else "median_beff_v1"
    controls = {"expected_train_embryos": embryos, "t0_birth": rule}
    if mode == "cv":
        controls["cv_seed_base"] = 20262202
    elif mode == "preview":
        controls["seed_config"] = 57
    training = build_training_set(tables, registration["train_envelopes"])
    loo = loo_causal_anchors(tables, rule)
    fitted = _fake_repulsion_fit(generator.fit_inputs(training, loo, tables.events))
    if mode == "cv":
        fitted = dataclasses.replace(fitted, boot_seed=20262207)
    deviation = residual_deviation(training, build_deviation_set(training, loo), fitted.params())
    repulsion_path = tmp_path / "repulsion_fit.json"
    repulsion_path.write_text(json.dumps(fitted.to_json()), encoding="utf-8")
    division_path = tmp_path / "div_C2_c50.pt"
    migration_path = tmp_path / "mig_C2_c56.pt"
    torch.save(DivisionNet("C2", hidden=8).state_dict(), division_path)
    torch.save(MigrationNet("C2", hidden=8, deviation_input=True, edge_deviation=True).state_dict(), migration_path)
    generator_options = {
        **controls, "repulsion_fit": str(repulsion_path), "division_weights": str(division_path),
        "migration_weights": str(migration_path),
    }

    division = {
        "group": "C2", "seed": 20261130 + 110000 + 50, "epochs": 1, "sigma_aug_um": 0.5,
        "train_embryos": embryos, "hidden": 8,
    }
    migration = {
        "group": "C2", "seed": 20261130 + 110000 + 56, "epochs": 1, "sigma_aug_um": 0.5,
        "train_embryos": embryos, "hidden": 8, "sigma_z": deviation.sigma_z.tolist(),
        "multistep": False, "finetune": None, "migration_target": "clean", "migration_input": "anchor_deviation",
        "extra_dim": 8, "edge_deviation": True, "loss_weighting": "frame", "repulsion": fitted.metadata(),
        "pos_scale_um": 10.0, "anchor": {"kind": "l0_causal", "train": "leave_one_embryo_out", "inference": "full_table"},
    }
    anchor = CausalAnchor.fit(tables, rule)
    if rule != "zero":
        assert anchor.t0_birth == dict.fromkeys(["AB", "P1", "EMS", "P2"], -5.0)
        migration["t0_birth"] = {"rule": rule, "table": anchor.t0_birth, "info": anchor.t0_birth_info}
    if mode == "cv":
        division.update(seed=20262204, cv_seed_base=20262202)
        migration.update(seed=20262203, cv_seed_base=20262202)
    elif mode == "preview":
        migration.update(seed=20261130 + 110000 + 57, seed_config=57)
    legacy_extras = {"commit": "df0bccf", "loss_curve": [1.0], "train_seconds": 0.01}
    div_json = division_path.with_suffix(".json")
    mig_json = migration_path.with_suffix(".json")
    div_json.write_text(json.dumps(division | legacy_extras), encoding="utf-8")
    mig_json.write_text(json.dumps(migration | legacy_extras), encoding="utf-8")

    def load_weights():
        return _fit_repulsion_gen(_repulsion_gen(cv_generator_bundle, 56, **generator_options), cv_generator_bundle)

    schema_probe = _repulsion_gen(cv_generator_bundle, 56, **generator_options)
    schema_probe.anchor = anchor
    assert schema_probe._expected_weight_metadata(embryos) == division
    assert schema_probe._expected_migration_metadata(embryos, deviation.sigma_z, fitted) == migration
    try:
        gen = load_weights()
    except ValueError as exc:
        pytest.fail(f"valid {mode} weight metadata was rejected: {exc}", pytrace=False)
    assert gen.anchor.t0_birth == anchor.t0_birth
    for metadata_path, metadata, key, changed in (
        (div_json, division, "cv_seed_base", 12),
        (div_json, division, "seed_config", 12),
        (mig_json, migration, "cv_seed_base", 12),
        (mig_json, migration, "seed_config", 12),
        (mig_json, migration, "t0_birth", None),
    ):
        corrupted = metadata.copy()
        if key in corrupted:
            del corrupted[key]
            metadata_path.write_text(json.dumps(corrupted | legacy_extras), encoding="utf-8")
            with pytest.raises(ValueError, match=f"metadata mismatch for {key}"):
                load_weights()
        corrupted[key] = changed
        metadata_path.write_text(json.dumps(corrupted | legacy_extras), encoding="utf-8")
        with pytest.raises(ValueError, match=f"metadata mismatch for {key}"):
            load_weights()
        metadata_path.write_text(json.dumps(metadata | legacy_extras), encoding="utf-8")

    mig_json.write_text(json.dumps(migration | {"train_embryos": ["Sample05", "Sample07"]}), encoding="utf-8")
    with pytest.raises(ValueError, match="metadata mismatch for train_embryos"):
        load_weights()
    mig_json.write_text(json.dumps(migration | legacy_extras), encoding="utf-8")
    div_json.write_text(json.dumps(division | {"train_embryos": ["Sample05", "Sample07"]}), encoding="utf-8")
    with pytest.raises(ValueError, match="division weight metadata mismatch for train_embryos"):
        load_weights()


@pytest.mark.parametrize("operator", ["division", "migration"])
def test_m2_generator_GN04_stage_b_weight_metadata(cv_generator_bundle, tmp_path, operator):
    from embryo4d.models import generator

    embryos, tables, registration = cv_generator_bundle
    controls = {"expected_train_embryos": embryos, "t0_birth": "median_beff_v1"}
    if operator == "migration":
        # Populate the four weighting windows and leave a consecutive late pair for N1 calibration.
        times = DT_MIN * np.array([0, 1, 15, 30, 72, 73])
        tables = dataclasses.replace(tables, trajectories=tables.trajectories.assign(
            t_min=times[tables.trajectories["frame"].to_numpy()],
        ))
        training = build_training_set(tables, registration["train_envelopes"])
        loo = loo_causal_anchors(tables, controls["t0_birth"])
        repulsion = _fake_repulsion_fit(generator.fit_inputs(training, loo, tables.events))
        cache = tmp_path / "repulsion_fit.json"
        cache.write_text(json.dumps(repulsion.to_json()), encoding="utf-8")
        controls["repulsion_fit"] = str(cache)
        switches = {
            "pi": "short_range_exclusion_v1", "noise_prior": "bond_precision_v1",
            "edge_geometry": "dynamic_proposal_v1", "reversion": "kappa_piecewise_v1",
            "loss_weighting": "time_window_equal_v1",
        }
        keys = {"pi", "noise_prior", "edge_geometry", "reversion", "loss_weighting_table"}
    else:
        switches = {"division_base": "anchor_midpoint_sep_prior_v1"}
        keys = {"division_base", "head", "dropped"}

    bundle = embryos, tables, registration
    path = tmp_path / f"{operator}.pt"
    metadata_path = path.with_suffix(".json")

    def fit(*, weighted, stage_b):
        options = controls | (switches if stage_b else {})
        if weighted:
            options[f"{operator}_weights"] = str(path)
        gen = _repulsion_gen(bundle, 56, **options)
        gen.fit(tables, registration, "B2", "centered", fit_operators=frozenset({operator}))
        return gen

    def save(stage_b):
        gen = fit(weighted=False, stage_b=stage_b)
        op = getattr(gen, f"{operator}_op")
        torch.save(op.net.state_dict(), path)
        if operator == "division":
            return gen._expected_weight_metadata(embryos)
        return gen._expected_migration_metadata(embryos, op.sigma_z, gen.repulsion_fit_result)

    active = save(stage_b=True)
    assert not keys - active.keys()
    if operator == "division":
        changed = {"division_base": "mother_pos", "head": "vmf", "dropped": active["dropped"] + 1}
    else:
        changed = {
            "pi": active["pi"] | {"r_table": {"mid_t_min": [0., 200.], "d_um": [5., 5.]}},
            "noise_prior": active["noise_prior"] | {"lambda": active["noise_prior"]["lambda"] + 1},
            "edge_geometry": "static",
            "reversion": active["reversion"] | {"form": "none"},
            "loss_weighting_table": active["loss_weighting_table"] | {"weights": [0., 0., 0., 0.]},
        }

    metadata_path.write_text(json.dumps(active), encoding="utf-8")
    fit(weighted=True, stage_b=True)
    for key, value in changed.items():
        missing = active.copy()
        del missing[key]
        for corrupted in (missing, active | {key: value}):
            metadata_path.write_text(json.dumps(corrupted), encoding="utf-8")
            with pytest.raises(ValueError, match=f"{operator} weight metadata mismatch for {key}"):
                fit(weighted=True, stage_b=True)

    default = save(stage_b=False)
    assert not keys & default.keys()
    metadata_path.write_text(json.dumps(default), encoding="utf-8")
    fit(weighted=True, stage_b=False)
    for key in changed:
        metadata_path.write_text(json.dumps(default | {key: active[key]}), encoding="utf-8")
        with pytest.raises(ValueError, match=f"{operator} weight metadata mismatch for {key}: unexpected key"):
            fit(weighted=True, stage_b=False)


@pytest.mark.parametrize(("division_base", "head"), [
    pytest.param("anchor_midpoint_v1", "vmf", id="D1"),
    pytest.param("anchor_midpoint_sep_prior_v1", "sep_gauss", id="D2"),
])
def test_m2_generator_T1_division_head_round_trip(cv_generator_bundle, monkeypatch, tmp_path, division_base, head):
    from embryo4d.models import division

    embryos, tables, registration = cv_generator_bundle
    options = {
        "expected_train_embryos": embryos, "t0_birth": "median_beff_v1", "cv_seed_base": 20262202,
        "division_base": division_base,
    }
    batches = []
    make_batch = division.make_division_batch

    def record_batch(train, sample_idx, *args, **kwargs):
        batch = make_batch(train, sample_idx, *args, **kwargs)
        batches.append((train, np.sort(sample_idx), batch[2]))
        return batch

    monkeypatch.setattr(division, "make_division_batch", record_batch)
    fit_operators = frozenset({"division"})
    trained = _repulsion_gen(cv_generator_bundle, 56, **options)
    trained.fit(tables, registration, "B2", "centered", fit_operators=fit_operators)
    assert len(trained.division_loss_curve) == 1 and np.isfinite(trained.division_loss_curve[0])
    assert trained.division_op.net.head == head
    assert batches
    for train, rows, delta in batches:
        frame_ids, mother_ids = train.division.frame_idx[rows], train.division.mother_idx[rows]
        mother = np.stack([train.frames[f].pos[i] for f, i in zip(frame_ids, mother_ids, strict=True)])
        shift = trained.division_anchor_set.base_shift[rows]
        assert np.max(np.abs(shift)) > 1e-3
        midpoint = 0.5 * (
            torch.as_tensor(train.division.d_first[rows], dtype=torch.float32)
            + torch.as_tensor(train.division.d_second[rows], dtype=torch.float32)
        )
        expected = midpoint - torch.as_tensor(mother + shift, dtype=torch.float32)
        torch.testing.assert_close(delta, expected, rtol=0, atol=0)

    path = tmp_path / "division.pt"
    torch.save(trained.division_op.net.state_dict(), path)
    path.with_suffix(".json").write_text(json.dumps(trained._expected_weight_metadata(embryos)), encoding="utf-8")
    loaded = _repulsion_gen(cv_generator_bundle, 56, division_weights=str(path), **options)
    loaded.fit(tables, registration, "B2", "centered", fit_operators=fit_operators)
    assert loaded.division_op.net.head == head
    state = train.frames[frame_ids[0]]
    event = tables.events.loc[tables.events["embryo"] == state.embryo].iloc[0]
    divisions = [DivisionRecord(event.t_div_min, event.mother, (event.daughter_1, event.daughter_2))]
    trained_sample = trained.sample_divisions_from_state(state, divisions, seed=371)
    loaded_sample = loaded.sample_divisions_from_state(state, divisions, seed=371)
    for before, after in zip(trained_sample, loaded_sample, strict=True):
        assert np.isfinite(before).all()
        np.testing.assert_array_equal(before.view(np.uint64), after.view(np.uint64))


def test_GN06_trace_preserves_output_rng_and_copies_pi_geometry(repulsion_bundle):
    from embryo4d.models.exclusion import ExclusionParams

    gen = _fit_repulsion_gen(_repulsion_gen(repulsion_bundle, 53), repulsion_bundle)
    training = build_training_set(repulsion_bundle[1], repulsion_bundle[2]["train_envelopes"])
    state = next(frame for frame in training.frames if frame.frame == 0)
    seed = 781
    plain_rng, trace_rng = gen._make_rngs(seed), gen._make_rngs(seed)
    plain = gen._step(state, [], [], plain_rng)
    trace = {}
    captured = gen._step(state, [], [], trace_rng, trace=trace)
    np.testing.assert_array_equal(plain.pos, captured.pos)
    assert torch.equal(plain_rng.torch_rng.get_state(), trace_rng.torch_rng.get_state())
    assert torch.equal(plain_rng.mig_rng.get_state(), trace_rng.mig_rng.get_state())
    assert plain_rng.np_rng.bit_generator.state == trace_rng.np_rng.bit_generator.state
    assert set(trace) == {"kept_idx", "kept_new_idx", "z", "delta_a", "dd_flow", "dd_det",
                          "pos_pre_pi", "pos_post_pi", "pi_stats", "edge_miss"}
    np.testing.assert_array_equal(trace["pos_pre_pi"], trace["pos_post_pi"])
    assert trace["z"].shape == state.pos.shape and np.any(trace["z"])

    gen.pi_params = ExclusionParams(np.array([0., 10.]), np.array([5., 5.]))
    projected_trace = {}
    projected = gen._step(state, [], [], gen._make_rngs(seed), trace=projected_trace)
    assert projected_trace["pi_stats"]["n_moved_cells"] > 0
    np.testing.assert_array_equal(projected_trace["pos_post_pi"], projected.pos)
    np.testing.assert_array_equal(projected_trace["pos_pre_pi"], plain.pos)
    assert not np.array_equal(projected_trace["pos_pre_pi"], projected_trace["pos_post_pi"])
    saved = projected.pos.copy()
    projected.pos[:] += 100.
    np.testing.assert_array_equal(projected_trace["pos_post_pi"], saved)


def test_GN07_rollout_uses_grid_and_a_fresh_event_cursor_and_restores_mode(repulsion_bundle, monkeypatch):
    gen = _fit_repulsion_gen(_repulsion_gen(repulsion_bundle, 53), repulsion_bundle)
    keys = ("ABa", "ABp", "P1")
    pos = np.array([[5., 2., 0.], [1., 3., 2.], [2., 0., 4.]])
    attrs = CellAttrs(keys, np.full(3, 2), np.zeros(3), np.ones(3, dtype=bool))
    start = FrameState("syn", 20, 10 * DT_MIN, attrs, pos)
    inputs = B2TestInputs(
        "syn", {}, (),
        ((10 * DT_MIN, "AB", "ABa", "ABp", "ap"), (11 * DT_MIN, "P1", "EMS", "P2", "ap")),
        {key: {"end_reason": "recording_end"} for key in (*keys, "AB", "EMS", "P2")},
    )
    seed = 945
    rolled = gen.rollout_from(start, inputs, 1, seed)
    expected_start = FrameState("syn", 10, 10 * DT_MIN, attrs, pos - pos.mean(axis=0))
    np.testing.assert_array_equal(rolled[0].pos, expected_start.pos)
    assert rolled[0].frame == 10 and rolled[0].t_min == 10 * DT_MIN
    expected = gen._step(
        expected_start, [DivisionRecord(11 * DT_MIN, "P1", ("EMS", "P2"))], [], gen._make_rngs(seed), inputs,
    )
    np.testing.assert_array_equal(rolled[1].pos, expected.pos)
    assert rolled[1].attrs.keys == ("ABa", "ABp", "EMS", "P2")
    assert rolled[1].frame == 11 and rolled[1].t_min == 11 * DT_MIN

    def fail_step(*args):
        assert gen.sampling_mode == "all_mean"
        raise RuntimeError("rollout interrupted")

    monkeypatch.setattr(gen, "_step", fail_step)
    with pytest.raises(RuntimeError, match="rollout interrupted"):
        gen.rollout_from(start, inputs, 1, seed, sampling_mode="all_mean")
    assert gen.sampling_mode == "full"


def test_DV06_anchor_at_next_frame_precedes_division_and_preserves_daughter_order():
    old_keys = ("ABa", "ABp", "EMS")
    new_keys = ("EMS", "ABal", "ABar", "ABpl", "ABpr")
    attrs = CellAttrs(old_keys, np.array([2, 2, 2]), np.zeros(3), np.ones(3, dtype=bool))
    pos = np.asarray([[-3., 0., 0.], [1., 0., 0.], [2., 0., 0.]])
    state = FrameState("E", 0, 0., attrs, pos)
    a_0 = np.asarray([[-2., 0., 0.], [0., 0., 0.], [2., 0., 0.]])
    a_1 = np.asarray([[0., 0., 0.], [2., -1., 0.], [-2., -1., 0.], [1., 1., 2.], [-1., 1., -2.]])
    divisions = [
        DivisionRecord(0.5, "ABa", ("ABal", "ABar")), DivisionRecord(0.5, "ABp", ("ABpl", "ABpr")),
    ]
    calls = []

    class Source:
        def raw(self, frame):
            calls.append(("anchor", frame.frame, tuple(frame.attrs.keys)))
            xyz = a_0 if frame.frame == 0 else a_1
            return xyz, np.ones(len(xyz), dtype=bool)

    class Division:
        def sample(self, features, mothers, mother_pos, rng, *, sep_prior=None):
            assert calls[-1] == ("anchor", 1, new_keys)
            calls.append(("division", mothers.tolist()))
            np.testing.assert_array_equal(mother_pos, [[-1., -1., 0.], [1., 1., 0.]])
            np.testing.assert_array_equal(sep_prior, [[-4., 0., 0.], [-2., 0., -4.]])
            return mother_pos - 0.5 * sep_prior, mother_pos + 0.5 * sep_prior

    class Migration:
        def sample(self, features, kept, rng, **kwargs):
            return np.zeros((len(kept), 3))

    gen = M2Generator(
        "C2", "m2", "m2", 0, 57, [], migration_input="anchor_deviation",
        division_base="anchor_midpoint_sep_prior_v1",
    )
    gen.anchor, gen.division_op, gen.migration_op = Source(), Division(), Migration()
    result = gen._step(state, divisions, [], gen._make_rngs(13))
    assert calls == [("anchor", 0, old_keys), ("anchor", 1, new_keys), ("division", [0, 1])]
    assert result.attrs.keys == new_keys
    expected = np.asarray([[0., 0., 0.], [1., -1., 0.], [-3., -1., 0.], [2., 1., 2.], [0., 1., -2.]])
    expected -= expected.mean(axis=0)
    np.testing.assert_array_equal(result.pos, expected)


def _hand_deterministic_terms(pos, center_anchor, moving, kappa, r0, alpha):
    force = np.zeros_like(pos)
    # The test fixture has fewer than seven cells, so its full kNN(6) graph is complete.
    for i in range(len(pos)):
        for j in range(i + 1, len(pos)):
            dx = pos[i] - pos[j]
            r = np.linalg.norm(dx)
            if 1e-6 < r < r0:
                contribution = (1. - r / r0) ** 2 * dx / r
                force[i] += contribution
                force[j] -= contribution
    rep = alpha * force[moving]
    rev = -kappa * (pos[moving] - pos.mean(axis=0) - center_anchor[moving])
    for term in (rep, rev):
        size = np.linalg.norm(term, axis=1)
        over = size > r0 / 2.0
        term[over] *= (r0 / 2.0 / size[over])[:, None]
    return rep, rev


def test_RV05_DE07_real_fit_calibrates_n1_after_t1_and_adds_base_once(repulsion_bundle, monkeypatch, tmp_path):
    from embryo4d.models import generator, migration
    from embryo4d.models.anchor import build_deviation_set

    all_embryos, original_tables, reg = repulsion_bundle
    times = np.array([0, 1, 72, 73, 74, 75], dtype=float) * DT_MIN
    traj = original_tables.trajectories.copy()
    traj["t_min"] = times[traj["frame"].to_numpy()]
    axes = ["ap", "lr", "dv"]
    template = np.column_stack((np.arange(5.) - 2., np.zeros((5, 2))))
    shift = np.array([[-0.11, 0.14, 0.05], [0.08, 0.21, -0.15], [0.24, -0.13, 0.08],
                      [0.05, -0.05, 0.09], [-0.26, -0.17, -0.07]])
    events = original_tables.events.copy()
    for embryo_no, embryo in enumerate(reg["train_embryos"]):
        sign = 1. if embryo_no == 0 else -1.
        for frame_id in range(2, 6):
            select = (traj["embryo"] == embryo) & (traj["frame"] == frame_id)
            traj.loc[select, axes] = template + sign * 0.8 ** (frame_id - 2) * shift
        birth = traj[(traj["embryo"] == embryo) & (traj["frame"] == 2)].set_index("cell")
        for prefix, daughter in (("d1_birth", "ABa"), ("d2_birth", "ABp")):
            events.loc[events["embryo"] == embryo, [f"{prefix}_{axis}" for axis in axes]] = birth.loc[daughter, axes].to_numpy()
    tables = dataclasses.replace(original_tables, trajectories=traj, events=events)
    bundle = all_embryos, tables, reg
    training = build_training_set(tables, reg["train_envelopes"])
    loo = loo_causal_anchors(tables, "median_beff_v1")
    original = build_deviation_set(training, loo)
    cached = _fake_repulsion_fit(generator.fit_inputs(training, loo, tables.events))
    path = tmp_path / "u14.json"
    path.write_text(json.dumps(cached.to_json()), encoding="utf-8")
    calibrated = []
    batches = []
    fit_lambda, make_batch = generator.fit_lambda, migration.make_migration_batch

    def record_lambda(train, deviation, moving):
        calibrated.append(deviation)
        return fit_lambda(train, deviation, moving)

    def record_batch(*args, **kwargs):
        batches.append(kwargs["deviation"])
        return make_batch(*args, **kwargs)

    monkeypatch.setattr(generator, "fit_lambda", record_lambda)
    monkeypatch.setattr(migration, "make_migration_batch", record_batch)
    gen = _repulsion_gen(
        bundle, 56, t0_birth="median_beff_v1", repulsion_fit=str(path),
        edge_geometry="dynamic_proposal_v1", reversion="kappa_piecewise_v1", noise_prior="bond_precision_v1",
    )
    _fit_repulsion_gen(gen, bundle)
    assert len(gen.migration_loss_curve) == 1 and np.isfinite(gen.migration_loss_curve[0])
    assert len(calibrated) == 1 and batches
    nodes, values = zip(*sorted(gen.kappa_fit_result["kappa_table"].items()), strict=True)
    total = np.zeros_like(original.delta_d)
    t1 = np.zeros_like(total)
    for frame_id, state in enumerate(training.frames):
        rows = np.flatnonzero(training.migration.frame_idx == frame_id)
        if not len(rows):
            continue
        moving = training.migration.cell_idx[rows]
        raw = loo[state.embryo].raw(state)[0]
        anchor = raw - raw.mean(axis=0)
        rep, rev = _hand_deterministic_terms(state.pos, anchor, moving, np.interp(state.t_min, nodes, values), 4., cached.alpha)
        total[rows] = rep + rev
        t1[rows] = rev
    assert np.any(np.abs(t1) > 1e-9)
    for used in [*calibrated, *batches]:
        np.testing.assert_allclose(used.delta_d, original.delta_d - total, rtol=0., atol=1e-12)
        np.testing.assert_allclose(used.det_disp, total, rtol=0., atol=1e-12)

    true_state = next(frame for frame in training.frames if frame.frame == 4)
    state = dataclasses.replace(true_state, frame=74)
    moving = np.arange(len(state.pos))
    calls = []
    sample = gen.migration_op.sample

    def record_sample(*args, **kwargs):
        calls.append(kwargs["base_disp"].copy())
        return sample(*args, **kwargs)

    monkeypatch.setattr(gen.migration_op, "sample", record_sample)
    trace = {}
    actual = gen._step(state, [], [], gen._make_rngs(13), trace=trace)
    a0 = gen.anchor.raw(state)[0]
    n1 = FrameState(state.embryo, 75, 75 * DT_MIN, state.attrs, state.pos)
    a1 = gen.anchor.raw(n1)[0]
    anchor_delta = (a1 - a1.mean(axis=0)) - (a0 - a0.mean(axis=0))
    rep, rev = _hand_deterministic_terms(
        state.pos, a0 - a0.mean(axis=0), moving, np.interp(state.t_min, nodes, values), 4., cached.alpha,
    )
    np.testing.assert_allclose(calls[0], anchor_delta + rep + rev, rtol=0., atol=1e-12)
    np.testing.assert_allclose(trace["dd_det"], rep + rev, rtol=0., atol=1e-12)
    raw = state.pos + anchor_delta + trace["dd_flow"] + rep + rev
    np.testing.assert_allclose(actual.pos, raw - raw.mean(axis=0), rtol=0., atol=1e-12)


def test_cv_fit_can_train_each_head_with_real_epoch_callbacks(repulsion_bundle, tmp_path):
    _, tables, registration = repulsion_bundle
    never_read = tmp_path / "absent_repulsion_fit.json"
    div = _repulsion_gen(repulsion_bundle, 56, repulsion_fit=str(never_read), t0_birth="median_beff_v1")
    seen = []

    def callback(operator, epoch, net):
        assert all(torch.isfinite(parameter).all() for parameter in net.parameters())
        seen.append((operator, epoch))

    div.fit(tables, registration, "B2", "centered", fit_operators=frozenset({"division"}), on_epoch_end=callback)
    assert seen == [("division", 1)]
    assert div.migration_op is None and div.division_op is not None
    assert len(div.division_loss_curve) == 1
    assert not div.migration_loss_curve
    assert "division" in div.fit_stage_seconds and "repulsion" not in div.fit_stage_seconds

    seen.clear()
    mig = _repulsion_gen(repulsion_bundle, 53)
    mig.fit(tables, registration, "B2", "centered", fit_operators=frozenset({"migration"}), on_epoch_end=callback)
    assert seen == [("migration", 1)]
    assert mig.migration_op is not None and mig.division_op is None
    assert len(mig.migration_loss_curve) == 1
    assert not mig.division_loss_curve
    assert "migration" in mig.fit_stage_seconds and "division" not in mig.fit_stage_seconds
