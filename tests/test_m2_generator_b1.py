"""M2 B1 causal handler and B2 step-regression tests."""

from __future__ import annotations

import inspect
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch

from embryo4d.baselines.base import SAMPLE_COLUMNS, build_b2_test_inputs
from embryo4d.eval.anonymize import (
    FIXED_IDENTITY_DIVISIONS,
    CausalDivisionEvent,
    CausalDisappearEvent,
    CausalEvalQuery,
    anonymize_embryo,
    build_b1_causal_stream,
)
from embryo4d.eval.harness_m2 import build_inner_split, build_unit_train_tables, load_harness_data
from embryo4d.eval.runner import (
    _apply_b1_matching_to_samples,
    _expected_b1_output_times,
    _extract_true_stage_positions,
    _run_b1_push_generator,
    _samples_df_to_stage_dicts,
    _validate_sample_output_completeness,
)
from embryo4d.models.features import DT_MIN, FrameState, apply_lineage_step
from embryo4d.models.generator import M2Generator


ROOT = Path(__file__).resolve().parents[1]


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
    embryo = "Sample08"
    et = data.traj_df[data.traj_df["embryo"] == embryo]
    ec = data.cells_df[data.cells_df["embryo"] == embryo]
    ee = data.events_df[data.events_df["embryo"] == embryo]
    eval_frames = data.eval_frames_df[
        (data.eval_frames_df["embryo"] == embryo) & (data.eval_frames_df["stage_min"] <= 50)
    ]
    schedule = [
        (int(row.stage_min), int(row.frame), float(row.t_min))
        for row in eval_frames.sort_values("t_min").itertuples(index=False)
    ]
    test_inputs = build_b2_test_inputs(embryo, et, ec, ee, schedule, frame="centered")
    grid_inputs = build_b2_test_inputs(
        embryo,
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
        "embryo": embryo,
        "schedule": schedule,
    }


@pytest.fixture(scope="module")
def b1_bundle() -> dict[str, Any]:
    data = load_harness_data()
    _, train_embryos, _ = build_inner_split(0, data.embryos)
    _, train_b1 = build_unit_train_tables(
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
    embryo = "Sample08"
    et = data.traj_df[data.traj_df["embryo"] == embryo]
    ec = data.cells_df[data.cells_df["embryo"] == embryo]
    ee = data.events_df[data.events_df["embryo"] == embryo]
    eval_frames = data.eval_frames_df[
        (data.eval_frames_df["embryo"] == embryo) & (data.eval_frames_df["stage_min"] <= 50)
    ]
    schedule = [
        (int(row.stage_min), int(row.frame), float(row.t_min))
        for row in eval_frames.sort_values("t_min").itertuples(index=False)
    ]
    anon = anonymize_embryo(embryo, ee, base_seed=data.seeds["b1_anonymization_base"])
    t0_state, t0_generations, events = build_b1_causal_stream(
        embryo, et, ec, ee, schedule, anon, frame="centered"
    )
    return {
        "data": data,
        "train_tables": train_b1,
        "registration": registration,
        "embryo": embryo,
        "traj": et,
        "cells": ec,
        "events_df": ee,
        "anon": anon,
        "t0_state": t0_state,
        "t0_generations": t0_generations,
        "events": events,
        "schedule": schedule,
        "t_to_stage": {t: stage for stage, _, t in schedule},
        "stages": tuple(stage for stage, _, _ in schedule),
        "true_by_stage": {
            stage: _extract_true_stage_positions(data.traj_df, data.eval_frames_df)[(embryo, stage)]
            for stage, _, _ in schedule
        },
    }


@pytest.fixture(scope="module")
def trained_b1_generators(b1_bundle: dict[str, Any]) -> dict[str, M2Generator]:
    result = {}
    for group in ("A", "B1", "C1"):
        gen = M2Generator(
            group,
            "m2",
            "m2",
            0,
            50,
            b1_bundle["data"].embryos,
            epochs_div=1,
            epochs_mig=1,
        )
        gen.fit(b1_bundle["train_tables"], b1_bundle["registration"], "B1", "centered")
        result[group] = gen
    return result


class _StubDivision:
    def __init__(self, group: str) -> None:
        self.group = group
        self.calls: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []

    def sample(self, feats, mother_idx, mother_pos, generator, **kwargs):
        del kwargs
        idx = np.asarray(mother_idx, dtype=np.int64).copy()
        pos = np.asarray(mother_pos, dtype=np.float64).copy()
        self.calls.append((idx, pos, np.asarray(feats.x_rel, dtype=np.float64).copy()))
        if len(pos) == 0:
            return pos.copy(), pos.copy()
        noise = torch.randn((len(pos), 3), dtype=torch.float64, generator=generator).numpy()
        return pos + noise, pos - noise


class _FeatureM2Migration:
    def __init__(self) -> None:
        self.calls: list[tuple[np.ndarray, np.ndarray]] = []

    def sample(self, feats, moving_idx, generator, *, z_scale=1.0):
        moving_idx = np.asarray(moving_idx, dtype=np.int64).copy()
        x_rel = np.asarray(feats.x_rel, dtype=np.float64).copy()
        self.calls.append((moving_idx, x_rel))
        z = torch.randn((len(moving_idx), 3), dtype=torch.float64, generator=generator).numpy()
        return 0.01 * x_rel[moving_idx] + np.asarray([0.01, 0.02, -0.03]) + 0.1 * z_scale * z


def _stub_generator(bundle: dict[str, Any], group: str = "C1") -> tuple[M2Generator, _StubDivision, _FeatureM2Migration]:
    gen = M2Generator(group, "m2", "m2", 0, 50, bundle["data"].embryos, epochs_div=1, epochs_mig=1)
    division = _StubDivision(group)
    migration = _FeatureM2Migration()
    gen.division_op = division
    gen.migration_op = migration
    gen.envelope_axes = np.ones(3, dtype=np.float64)
    return gen, division, migration


def _push(gen: M2Generator, bundle: dict[str, Any], events=None, M: int = 2, seeds=None) -> pd.DataFrame:
    return _run_b1_push_generator(
        gen,
        bundle["t0_state"],
        bundle["t0_generations"],
        bundle["events"] if events is None else events,
        M,
        [101, 102] if seeds is None else seeds,
    )


def _snapshot(handler: Any) -> tuple[Any, ...]:
    return (
        handler._k,
        handler._last_t,
        list(handler._buffer_div),
        list(handler._buffer_dis),
        tuple(handler._frames[0].attrs.keys),
    )


def _fake_step_factory(calls: list[tuple[int, list[Any], list[str]]]):
    def fake_step(frame, divisions, disappear, rngs, test_inputs=None):
        del rngs, test_inputs
        calls.append((frame.frame, list(divisions), list(disappear)))
        attrs, kept_idx = apply_lineage_step(frame.attrs, divisions, disappear)
        pos = np.zeros((len(attrs.keys), 3), dtype=np.float64)
        pos[: len(kept_idx)] = frame.pos[kept_idx]
        return FrameState(frame.embryo, frame.frame + 1, (frame.frame + 1) * DT_MIN, attrs, pos)

    return fake_step


def test_m2_b1_HB0_b2_step_golden_is_bitwise_unchanged(real_bundle) -> None:
    fixture = json.loads((ROOT / "tests" / "fixtures" / "m2_b2_step_golden.json").read_text())

    class StubL2:
        def _get_div_params(self, mother, founder, generation, letter_axis):
            del mother, founder, generation, letter_axis
            return {"mu": np.asarray([1.0, 0.0, 0.0]), "kappa": 20.0, "dists": np.asarray([1.0]), "mid_offset": np.zeros(3)}

    for name, group, division in (("C2_m2", "C2", "m2"), ("B2_l2", "B2", "l2")):
        gen = M2Generator(group, division, "m2", 0, 50, real_bundle["data"].embryos, epochs_div=1)
        gen.migration_op = _FeatureM2Migration()
        if division == "m2":
            gen.division_op = _StubDivision(group)
        else:
            gen.l2 = StubL2()
        got = gen.sample(real_bundle["grid_inputs"], 2, [11, 12]).to_dict(orient="records")
        assert got == fixture[name]


def test_m2_b1_H1_mode_training_and_interface_contracts(b1_bundle, trained_b1_generators, tmp_path) -> None:
    for group, gen in trained_b1_generators.items():
        assert gen.division_op is not None and gen.division_op.net is not None
        assert gen.migration_op is not None and gen.migration_op.net is not None
        assert len(gen.division_loss_curve) == len(gen.migration_loss_curve) == 1

    for group in ("A", "B1", "C1"):
        gen = M2Generator(group, "m2", "m2", 0, 50, b1_bundle["data"].embryos, epochs_div=1, epochs_mig=1)
        with pytest.raises(ValueError, match="requires mode"):
            gen.fit(b1_bundle["train_tables"], b1_bundle["registration"], "B2", "centered")

    data = b1_bundle["data"]
    _, train_b2 = build_unit_train_tables(
        data.traj_df, data.cells_df, data.events_df,
        build_inner_split(0, data.embryos)[1], 0, "centered", data.seeds["b1_anonymization_base"],
    )
    with pytest.raises(ValueError, match="requires mode"):
        M2Generator("C2", "m2", "m2", 0, 50, data.embryos).fit(
            train_b2, b1_bundle["registration"], "B1", "centered"
        )
    for division, migration in (("l2", "m2"), ("m2", "l2_velocity")):
        with pytest.raises(ValueError, match="B1-mode groups require"):
            M2Generator("C1", division, migration, 0, 50, data.embryos)._validate_fit(
                b1_bundle["train_tables"], b1_bundle["registration"], "B1", "centered"
            )

    with pytest.raises(TypeError, match="B1-mode groups"):
        trained_b1_generators["C1"].sample(None, 1, [1])
    with pytest.raises(TypeError, match="B1-mode groups"):
        trained_b1_generators["C1"].rollout_trajectory(None, 1)
    with pytest.raises(TypeError, match="B1-mode"):
        M2Generator("C2", "m2", "m2", 0, 50, data.embryos).start_b1({}, {}, 1, [1])
    with pytest.raises(RuntimeError, match="fit must be called"):
        M2Generator("C1", "m2", "m2", 0, 50, data.embryos).start_b1({}, {}, 1, [1])

    assert trained_b1_generators["C1"]._seed(50) == 20261130 + 10000 * 10 + 50

    pt = tmp_path / "div.pt"
    meta = tmp_path / "div.json"
    torch.save({}, pt)
    meta.write_text(json.dumps({"group": "A"}))
    bad = M2Generator("C1", "m2", "m2", 0, 50, data.embryos, epochs_div=1, division_weights=str(pt))
    with pytest.raises(ValueError, match="division weight metadata mismatch"):
        bad.fit(b1_bundle["train_tables"], b1_bundle["registration"], "B1", "centered")


def test_m2_b1_H2_end_to_end_completeness_and_matching(b1_bundle, trained_b1_generators) -> None:
    for group, gen in trained_b1_generators.items():
        out = _push(gen, b1_bundle)
        _validate_sample_output_completeness(
            out,
            _expected_b1_output_times(b1_bundle["events"]),
            generator=group,
            embryo="Sample08",
            frame="centered",
            mode="B1",
            n_samples=2,
        )
        raw = _samples_df_to_stage_dicts(out, b1_bundle["t_to_stage"], 2)
        mapped, matches = _apply_b1_matching_to_samples(
            raw,
            b1_bundle["true_by_stage"],
            b1_bundle["anon"],
            stages=b1_bundle["stages"],
            rs_by_stage=b1_bundle["data"].rs_tables["r_s_centered_um"],
        )
        assert mapped and len(matches) == 2


def test_m2_b1_H3_handler_has_no_future_event_graph(b1_bundle, trained_b1_generators) -> None:
    handler = trained_b1_generators["C1"].start_b1(
        b1_bundle["t0_state"], b1_bundle["t0_generations"], 2, [101, 102]
    )

    def walk(obj, seen):
        if id(obj) in seen:
            return []
        seen.add(id(obj))
        if isinstance(obj, (CausalDivisionEvent, CausalDisappearEvent, CausalEvalQuery)):
            return [obj]
        if isinstance(obj, (torch.nn.Module, torch.Tensor, np.ndarray, pd.DataFrame)):
            return []
        if isinstance(obj, dict):
            values = list(obj.keys()) + list(obj.values())
        elif isinstance(obj, (list, tuple, set, frozenset)):
            values = list(obj)
        elif inspect.isfunction(obj) and obj.__closure__:
            values = [cell.cell_contents for cell in obj.__closure__]
        elif hasattr(obj, "__dict__"):
            values = list(vars(obj).values())
        else:
            values = []
        found = []
        for value in values:
            found.extend(walk(value, seen))
        return found

    for ev in b1_bundle["events"]:
        handler.on_event(ev)
        assert walk(handler, set()) == []


def test_m2_b1_H4_no_early_advance_and_H10_event_bucketing(b1_bundle) -> None:
    gen, _, _ = _stub_generator(b1_bundle)
    calls: list[tuple[int, list[Any], list[str]]] = []
    gen._step = _fake_step_factory(calls)
    handler = gen.start_b1(b1_bundle["t0_state"], b1_bundle["t0_generations"], 2, [101, 102])
    received_latest = 0.0
    for ev in b1_bundle["events"]:
        received_latest = max(received_latest, float(ev.t_min))
        before = len(calls)
        handler.on_event(ev)
        if isinstance(ev, (CausalDivisionEvent, CausalDisappearEvent)):
            assert handler._k * DT_MIN < ev.t_min <= (handler._k + 1) * DT_MIN + 1e-9
        for frame_no, divisions, disappear in calls[before:]:
            assert received_latest > (frame_no + 1) * DT_MIN or (isinstance(ev, CausalEvalQuery) and ev.frame >= frame_no + 1)
    assert [frame for frame, _, _ in calls] == [
        frame for frame in range(max(frame for frame, _, _ in calls) + 1) for _ in range(2)
    ]
    expected = []
    for ev in b1_bundle["events"]:
        if ev.t_min > max(q.t_min for q in b1_bundle["events"] if isinstance(q, CausalEvalQuery)):
            continue
        if isinstance(ev, CausalDivisionEvent):
            expected.append(("d", ev.t_min, ev.mother_key))
        elif isinstance(ev, CausalDisappearEvent):
            expected.append(("x", ev.t_min, ev.cell_key))
    observed = []
    disappear_times = {
        ev.cell_key: ev.t_min
        for ev in b1_bundle["events"]
        if isinstance(ev, CausalDisappearEvent)
    }
    for _, divisions, disappear in calls:
        observed.extend(("d", d.t_min, d.mother_key) for d in divisions)
        observed.extend(("x", disappear_times[key], key) for key in disappear)
    assert {(kind, float(t), key) for kind, t, key in observed} == {(kind, float(t), key) for kind, t, key in expected}


def test_m2_b1_H5_same_interval_divisions_read_frame_k(b1_bundle) -> None:
    gen, division, migration = _stub_generator(b1_bundle)
    handler = gen.start_b1(b1_bundle["t0_state"], b1_bundle["t0_generations"], 2, [101, 102])
    events = [
        CausalDivisionEvent(2.2 * DT_MIN, "ABa", ("ABa.c0", "ABa.c1"), False, 2, 3),
        CausalDivisionEvent(2.5 * DT_MIN, "ABp", ("ABp.c0", "ABp.c1"), False, 2, 3),
        CausalDivisionEvent(2.8 * DT_MIN, "EMS", ("E", "MS"), True, 2, 3),
        CausalEvalQuery(3 * DT_MIN, None, 3, ("P2", "ABa.c0", "ABa.c1", "ABp.c0", "ABp.c1", "E", "MS")),
    ]
    out = [handler.on_event(ev) for ev in events][-1]
    assert len(division.calls) == 2
    assert len(migration.calls) == 6
    np.testing.assert_array_equal(division.calls[-1][2], migration.calls[-1][1])
    assert len(out) == 14
    assert set(out.cell_key) == {"P2", "ABa.c0", "ABa.c1", "ABp.c0", "ABp.c1", "E", "MS"}
    for key, t_min in (
        ("ABa.c0", 2.2 * DT_MIN),
        ("ABa.c1", 2.2 * DT_MIN),
        ("ABp.c0", 2.5 * DT_MIN),
        ("ABp.c1", 2.5 * DT_MIN),
        ("E", 2.8 * DT_MIN),
        ("MS", 2.8 * DT_MIN),
    ):
        idx = handler._frames[0].attrs.keys.index(key)
        assert handler._frames[0].attrs.birth_t_min[idx] == t_min


def test_m2_b1_H6_truncation_is_prefix_stable(b1_bundle, trained_b1_generators) -> None:
    gen = trained_b1_generators["C1"]
    full = _push(gen, b1_bundle)
    queries = [ev for ev in b1_bundle["events"] if isinstance(ev, CausalEvalQuery)]
    for query in queries[1:7:2]:
        short_events = tuple(ev for ev in b1_bundle["events"] if ev.t_min <= query.t_min)
        short = _push(gen, b1_bundle, short_events)
        pd.testing.assert_frame_equal(
            full[full.t_min <= query.t_min].reset_index(drop=True),
            short.reset_index(drop=True),
            check_exact=True,
        )


def test_m2_b1_H7_seed_independence(b1_bundle, trained_b1_generators) -> None:
    gen = trained_b1_generators["C1"]
    a = _push(gen, b1_bundle, M=2, seeds=[101, 102])
    b = _push(gen, b1_bundle, M=2, seeds=[101, 102])
    c = _push(gen, b1_bundle, M=2, seeds=[103, 104])
    d = _push(gen, b1_bundle, M=1, seeds=[102])
    pd.testing.assert_frame_equal(a, b, check_exact=True)
    assert not np.array_equal(a.loc[a.sample_id == 0, ["ap", "lr", "dv"]], c.loc[c.sample_id == 0, ["ap", "lr", "dv"]])
    pd.testing.assert_frame_equal(
        a[a.sample_id == 1].drop(columns="sample_id").reset_index(drop=True),
        d.drop(columns="sample_id").reset_index(drop=True),
        check_exact=True,
    )


def test_m2_b1_H8_disappear_removes_cell_and_preserves_migration(b1_bundle) -> None:
    gen, _, migration = _stub_generator(b1_bundle)
    events = (
        CausalDisappearEvent(1.5 * DT_MIN, "P2"),
        CausalEvalQuery(2 * DT_MIN, None, 2, ("ABa", "ABp", "EMS")),
    )
    out = _push(gen, b1_bundle, events)
    assert "P2" not in set(out.cell_key)
    assert migration.calls[-1][0].tolist() == [0, 1, 2]
    handler = gen.start_b1(b1_bundle["t0_state"], b1_bundle["t0_generations"], 1, [101])
    handler.on_event(events[0])
    with pytest.raises(KeyError, match="P2"):
        handler.on_event(CausalEvalQuery(2 * DT_MIN, None, 2, ("P2",)))


def test_m2_b1_H9_event_stream_errors_are_transactional(b1_bundle) -> None:
    def new_handler():
        gen, _, _ = _stub_generator(b1_bundle)
        return gen.start_b1(b1_bundle["t0_state"], b1_bundle["t0_generations"], 1, [101])

    h = new_handler()
    h.on_event(CausalEvalQuery(1 * DT_MIN, None, 1, tuple(b1_bundle["t0_state"])))
    before = _snapshot(h)
    with pytest.raises(RuntimeError, match="non-monotonic"):
        h.on_event(CausalDisappearEvent(0.5 * DT_MIN, "P2"))
    assert _snapshot(h) == before

    h = new_handler()
    before = _snapshot(h)
    with pytest.raises(ValueError, match="grid"):
        h.on_event(CausalEvalQuery(2.3 * DT_MIN, None, 2, tuple(b1_bundle["t0_state"])))
    assert _snapshot(h) == before

    h = new_handler()
    h.on_event(CausalEvalQuery(3 * DT_MIN, None, 3, tuple(b1_bundle["t0_state"])))
    before = _snapshot(h)
    with pytest.raises(RuntimeError, match="already advanced"):
        h.on_event(CausalDisappearEvent(3 * DT_MIN, "P2"))
    assert _snapshot(h) == before

    h = new_handler()
    before = _snapshot(h)
    with pytest.raises(TypeError, match="Unknown causal event"):
        h.on_event(object())
    assert _snapshot(h) == before

    gen, _, _ = _stub_generator(b1_bundle)
    with pytest.raises(ValueError, match="Expected 2 seeds"):
        gen.start_b1(b1_bundle["t0_state"], b1_bundle["t0_generations"], 2, [101])

    for value in (float("nan"), float("inf"), -1.0):
        h = new_handler()
        before = _snapshot(h)
        with pytest.raises(ValueError, match="finite"):
            h.on_event(CausalDisappearEvent(value, "P2"))
        assert _snapshot(h) == before

    h = new_handler()
    h.on_event(CausalDivisionEvent(DT_MIN, "ABa", ("ABa.c0", "ABa.c1"), False, 2, 3))
    out = h.on_event(CausalEvalQuery(DT_MIN, None, 1, ("ABa.c0", "ABa.c1", "ABp", "EMS", "P2")))
    assert set(out.cell_key) == {"ABa.c0", "ABa.c1", "ABp", "EMS", "P2"}


def test_m2_b1_H11_same_interval_division_and_disappear(b1_bundle) -> None:
    gen, _, _ = _stub_generator(b1_bundle)
    calls: list[tuple[int, list[Any], list[str]]] = []
    gen._step = _fake_step_factory(calls)
    handler = gen.start_b1(b1_bundle["t0_state"], b1_bundle["t0_generations"], 1, [101])
    handler.on_event(CausalDivisionEvent(1.3 * DT_MIN, "ABa", ("ABa.c0", "ABa.c1"), False, 2, 3))
    handler.on_event(CausalDisappearEvent(1.6 * DT_MIN, "P2"))
    out = handler.on_event(CausalEvalQuery(2 * DT_MIN, None, 2, ("ABa.c0", "ABa.c1", "ABp", "EMS")))
    assert len(calls) == 2
    assert len(calls[1][1]) == 1 and calls[1][2] == ["P2"]
    assert set(out.cell_key) == {"ABa.c0", "ABa.c1", "ABp", "EMS"}


def test_m2_b1_H12_special_keys_and_zero_time(b1_bundle) -> None:
    gen, _, _ = _stub_generator(b1_bundle)
    handler = gen.start_b1(b1_bundle["t0_state"], b1_bundle["t0_generations"], 1, [101])
    out0 = handler.on_event(CausalEvalQuery(0.0, None, 0, ("ABa", "ABp", "EMS", "P2")))
    assert len(out0) == 4
    np.testing.assert_allclose(out0[["ap", "lr", "dv"]].mean().to_numpy(), 0.0, atol=1e-12)

    events = [
        CausalDivisionEvent(0.5 * DT_MIN, "EMS", ("E", "MS"), True, 2, 3),
        CausalDivisionEvent(0.6 * DT_MIN, "P2", ("C", "P3"), True, 2, 3),
        CausalEvalQuery(DT_MIN, None, 1, ("ABa", "ABp", "E", "MS", "C", "P3")),
        CausalDivisionEvent(1.5 * DT_MIN, "P3", ("D", "P4"), True, 3, 4),
        CausalEvalQuery(2 * DT_MIN, None, 2, ("ABa", "ABp", "E", "MS", "C", "D", "P4")),
        CausalDivisionEvent(2.5 * DT_MIN, "P4", ("P4.c0", "P4.c1"), False, 4, 5),
        CausalEvalQuery(3 * DT_MIN, None, 3, ("ABa", "ABp", "E", "MS", "C", "D", "P4.c0", "P4.c1")),
    ]
    out = None
    for ev in events:
        out = handler.on_event(ev)
    assert len(out) == 8
    assert set(out.cell_key) == {"ABa", "ABp", "E", "MS", "C", "D", "P4.c0", "P4.c1"}
    p4_i = handler._frames[0].attrs.keys.index("P4.c0")
    assert handler._frames[0].attrs.generation[p4_i] == 5


def test_m2_b1_H13_event_metadata_validation_is_transactional(b1_bundle) -> None:
    valid = CausalDivisionEvent(0.5 * DT_MIN, "ABa", ("ABa.c0", "ABa.c1"), False, 2, 3)
    invalid = [
        CausalDivisionEvent(0.5 * DT_MIN, "unknown", ("unknown.c0", "unknown.c1"), False, 2, 3),
        CausalDivisionEvent(0.5 * DT_MIN, "ABa", ("ABa.c0", "ABa.c1"), False, 9, 10),
        CausalDivisionEvent(0.5 * DT_MIN, "ABa", ("ABa.c0", "ABa.c1"), False, 2, 4),
        CausalDivisionEvent(0.5 * DT_MIN, "ABa", ("ABa.c0", "ABa.c1"), True, 2, 3),
        CausalDivisionEvent(0.5 * DT_MIN, "ABa", ("ABa.c1", "ABa.c0"), False, 2, 3),
        CausalDisappearEvent(0.5 * DT_MIN, "unknown"),
    ]
    for ev in invalid:
        gen, _, _ = _stub_generator(b1_bundle)
        h = gen.start_b1(b1_bundle["t0_state"], b1_bundle["t0_generations"], 1, [101])
        before = _snapshot(h)
        with pytest.raises(ValueError, match="event metadata"):
            h.on_event(ev)
        assert _snapshot(h) == before
        h.on_event(valid)

    gen, _, _ = _stub_generator(b1_bundle)
    h = gen.start_b1(b1_bundle["t0_state"], b1_bundle["t0_generations"], 1, [101])
    h.on_event(valid)
    before = _snapshot(h)
    with pytest.raises(ValueError, match="event metadata"):
        h.on_event(CausalDivisionEvent(0.6 * DT_MIN, "ABa", ("ABa.c0", "ABa.c1"), False, 2, 3))
    assert _snapshot(h) == before
    h.on_event(CausalDisappearEvent(0.7 * DT_MIN, "P2"))

    gen, _, _ = _stub_generator(b1_bundle)
    h = gen.start_b1(b1_bundle["t0_state"], b1_bundle["t0_generations"], 1, [101])
    h.on_event(CausalDisappearEvent(0.5 * DT_MIN, "ABa"))
    before = _snapshot(h)
    with pytest.raises(ValueError, match="event metadata"):
        h.on_event(CausalDivisionEvent(0.6 * DT_MIN, "ABa", ("ABa.c0", "ABa.c1"), False, 2, 3))
    assert _snapshot(h) == before
    h.on_event(CausalDisappearEvent(0.7 * DT_MIN, "P2"))
