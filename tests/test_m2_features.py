"""T3 tests for M2 feature encoding and training samples."""

from __future__ import annotations

import copy
import dataclasses
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from embryo4d.baselines.base import B2TestInputs, TrainTables, build_b2_test_inputs
from embryo4d.config import load_config
from embryo4d.eval.constants import DEFAULT_SEEDS, STAGES_MIN, select_eval_frames
from embryo4d.eval.harness_m2 import build_unit_train_tables
from embryo4d.models.features import (
    B1_ANCESTORS,
    B2_ROOTS,
    DT_MIN,
    CellAttrs,
    FrameState,
    B2EventCursor,
    DivisionRecord,
    GROUPS,
    KNN_K,
    apply_lineage_step,
    b1_identity,
    b2_identity,
    build_frames_and_samples,
    build_training_set,
    encode_frame,
    envelope_body_axes,
    knn_neighbors,
    t0_attrs_b2,
)


@pytest.fixture(scope="module")
def real_tables() -> dict[str, object]:
    cfg = load_config()
    traj = pd.read_csv(cfg.derived_dir / "trajectories.csv")
    cells = pd.read_csv(cfg.derived_dir / "cells.csv")
    events = pd.read_csv(cfg.derived_dir / "events.csv")
    embryos = ("Sample05", "Sample06", "Sample07", "Sample08", "Sample15")
    tables: dict[str, TrainTables] = {}
    envelopes: dict[str, dict] = {}
    for embryo in embryos:
        b2, b1 = build_unit_train_tables(
            traj, cells, events, [embryo], 0, "centered", DEFAULT_SEEDS["b1_anonymization_base"]
        )
        tables[embryo] = b2
        tables[f"{embryo}:B1"] = b1
        path = cfg.derived_dir / "m1" / "embryo_envelope" / f"{embryo}.json"
        envelopes[embryo] = json.loads(path.read_text(encoding="utf-8"))
    return {"traj": traj, "cells": cells, "events": events, "tables": tables, "envelopes": envelopes}


def _frame_signature(train) -> list[tuple]:
    return [
        (s.embryo, s.frame, s.t_min, s.attrs.keys, s.attrs.generation.copy(), s.attrs.birth_t_min.copy(), s.attrs.is_t0.copy(), s.pos.copy())
        for s in train.frames
    ]


def _assert_training_equal(a, b) -> None:
    assert a.mode == b.mode
    assert a.frame_name == b.frame_name
    assert a.embryos == b.embryos
    assert len(a.frames) == len(b.frames)
    for x, y in zip(a.frames, b.frames):
        assert (x.embryo, x.frame, x.t_min) == (y.embryo, y.frame, y.t_min)
        assert x.attrs.keys == y.attrs.keys
        np.testing.assert_array_equal(x.attrs.generation, y.attrs.generation)
        np.testing.assert_array_equal(x.attrs.birth_t_min, y.attrs.birth_t_min)
        np.testing.assert_array_equal(x.attrs.is_t0, y.attrs.is_t0)
        np.testing.assert_array_equal(x.pos, y.pos)
    for x, y in ((a.migration, b.migration), (a.division, b.division)):
        for field in x.__dataclass_fields__:
            np.testing.assert_array_equal(getattr(x, field), getattr(y, field))
    np.testing.assert_array_equal(a.envelope_axes, b.envelope_axes)
    np.testing.assert_array_equal(a.sigma_z, b.sigma_z)


def _swap_key(key: str, mother: str) -> str:
    prefix = mother + "."
    if key.startswith(prefix + "c0"):
        return prefix + "c1" + key[len(prefix + "c0"):]
    if key.startswith(prefix + "c1"):
        return prefix + "c0" + key[len(prefix + "c1"):]
    return key


def _swap_b1_tables(tables: TrainTables, mother: str) -> TrainTables:
    traj = tables.trajectories.copy()
    cells = tables.cells.copy()
    events = tables.events.copy()
    traj["cell"] = traj["cell"].astype(str).map(lambda x: _swap_key(x, mother))
    cells["cell"] = cells["cell"].astype(str).map(lambda x: _swap_key(x, mother))
    cells["mother"] = cells["mother"].astype(str).map(lambda x: _swap_key(x, mother))
    events["mother"] = events["mother"].astype(str).map(lambda x: _swap_key(x, mother))
    for i, row in events.iterrows():
        d1 = _swap_key(str(row.daughter_1), mother)
        d2 = _swap_key(str(row.daughter_2), mother)
        p1 = [float(row[f"d1_birth_{c}"]) for c in ("ap", "lr", "dv")]
        p2 = [float(row[f"d2_birth_{c}"]) for c in ("ap", "lr", "dv")]
        if d1 > d2:
            d1, d2, p1, p2 = d2, d1, p2, p1
        events.at[i, "daughter_1"] = d1
        events.at[i, "daughter_2"] = d2
        for c, value in zip(("ap", "lr", "dv"), p1):
            events.at[i, f"d1_birth_{c}"] = value
        for c, value in zip(("ap", "lr", "dv"), p2):
            events.at[i, f"d2_birth_{c}"] = value
    rng = np.random.default_rng(0)
    return TrainTables(
        trajectories=traj.sample(frac=1.0, random_state=0).reset_index(drop=True),
        cells=cells.sample(frac=1.0, random_state=1).reset_index(drop=True),
        events=events.sample(frac=1.0, random_state=2).reset_index(drop=True),
        last_frames=tables.last_frames,
        dt_min=tables.dt_min,
        frame=tables.frame,
        mode=tables.mode,
        holdout_descendants=tables.holdout_descendants,
    )


_C2_AXES = np.array([20.0, 15.0, 12.0])


def _simulate_b2(inputs: B2TestInputs, t_end: float = 200.16) -> list[tuple]:
    cursor = B2EventCursor(inputs)
    attrs, _ = t0_attrs_b2(inputs)
    steps = []
    k = 0
    while (k + 1) * DT_MIN <= t_end + 1e-9:
        t_next = (k + 1) * DT_MIN
        div, gone = cursor.pop_until(t_next)
        attrs, kept = apply_lineage_step(attrs, div, gone)
        pos = np.random.default_rng(k).normal(size=(len(attrs.keys), 3))
        state = FrameState(inputs.embryo, k + 1, t_next, attrs, pos)
        fb = encode_frame(state, "B2", _C2_AXES)
        fc = encode_frame(state, "C2", _C2_AXES)
        steps.append((
            t_next,
            [(d.t_min, d.mother_key, d.daughter_keys) for d in div],
            list(gone),
            attrs.keys,
            attrs.generation.copy(), attrs.birth_t_min.copy(), attrs.is_t0.copy(), kept.copy(),
            state.pos.copy(), fb.x_rel.copy(), fc.x_rel.copy(),
            fb.scalars.copy(), fb.b2_root.copy(), fb.b2_letters.copy(), fb.b2_special.copy(),
            fc.scalars.copy(), fc.nbr.copy(),
        ))
        k += 1
    return steps


def _steps_equal(a: tuple, b: tuple) -> bool:
    for x, y in zip(a, b, strict=True):
        if isinstance(x, np.ndarray):
            if not np.array_equal(x, y, equal_nan=(x.dtype.kind == "f")):
                return False
        elif x != y:
            return False
    return True


def _traj_migration_deltas(trajectories: pd.DataFrame, embryos) -> np.ndarray:
    """Consecutive-frame displacements computed straight from a trajectory table."""
    out = []
    for e in embryos:
        tr = trajectories[(trajectories["embryo"] == e) & (trajectories["t_min"] >= 0.0)]
        nxt = tr.assign(frame=tr["frame"] - 1)
        m = tr.merge(nxt, on=["embryo", "cell", "frame"], suffixes=("", "_n"))
        out.append(m[["ap_n", "lr_n", "dv_n"]].to_numpy() - m[["ap", "lr", "dv"]].to_numpy())
    return np.concatenate(out)


def _merged_b2_tables(real_tables, embryos) -> TrainTables:
    parts = [real_tables["tables"][e] for e in embryos]
    return TrainTables(
        pd.concat([x.trajectories for x in parts], ignore_index=True),
        pd.concat([x.cells for x in parts], ignore_index=True),
        pd.concat([x.events for x in parts], ignore_index=True),
        {e: parts[i].last_frames[e] for i, e in enumerate(embryos)},
        frame="centered",
        mode="B2",
    )


def _knn_reference(pos: np.ndarray, k: int = KNN_K) -> np.ndarray:
    pos = np.asarray(pos, dtype=np.float64)
    if pos.ndim != 2 or pos.shape[1] != 3:
        raise ValueError(f"positions must have shape (N, 3), got {pos.shape}")
    n = len(pos)
    out = np.full((n, k), -1, dtype=np.int64)
    k_eff = min(k, n - 1)
    if k_eff <= 0:
        return out
    diff = pos[None, :, :] - pos[:, None, :]
    d2 = diff[..., 0] ** 2 + diff[..., 1] ** 2 + diff[..., 2] ** 2
    idx = np.arange(n)
    for i in range(n):
        cand = idx[idx != i]
        order = np.lexsort((cand, pos[cand, 2], pos[cand, 1], pos[cand, 0], d2[i, cand]))
        out[i, :k_eff] = cand[order[:k_eff]]
    return out


def test_m2_features_01_b1_identity_and_generation(real_tables) -> None:
    assert b1_identity("ABa.c0.c1") == b1_identity("ABa.c1.c0")
    assert b1_identity("ABa.c0.c1")[1] == 2
    assert b1_identity("MS") == (B1_ANCESTORS.index("MS"), 0)
    with pytest.raises(ValueError):
        b1_identity("ABa.c0.c2")
    expected = {"ABa": 2, "ABp": 2, "EMS": 2, "P2": 2, "MS": 3, "E": 3, "C": 3, "P3": 3, "D": 4, "P4": 4}
    table = real_tables["tables"]["Sample05:B1"]
    for row in table.cells.itertuples(index=False):
        anc_idx, depth = b1_identity(str(row.cell))
        assert int(row.generation) == expected[B1_ANCESTORS[anc_idx]] + depth, str(row.cell)


def test_m2_features_02_b2_identity_all_names(real_tables) -> None:
    names = set(real_tables["cells"]["cell"].astype(str))
    for name in names:
        b2_identity(name)
    root, letters, special = b2_identity("ABala")
    assert root == B2_ROOTS.index("AB")
    np.testing.assert_array_equal(letters, np.array([0, 2, 0] + [-1] * 7))
    assert special == -1
    z2 = b2_identity("Z2")
    z3 = b2_identity("Z3")
    p4 = b2_identity("P4")
    assert z2[0] == z3[0] == p4[0] == B2_ROOTS.index("P4")
    assert z2[2] == 0 and z3[2] == 1 and p4[2] == -1
    with pytest.raises(ValueError):
        b2_identity("AB" + "a" * 11)


def test_m2_features_03_b1_c0_c1_invariance(real_tables) -> None:
    for embryo in ("Sample05", "Sample06"):
        original = real_tables["tables"][f"{embryo}:B1"]
        keys = set(original.cells["cell"].astype(str))
        mother = next(k for k in sorted(keys) if f"{k}.c0" in keys and f"{k}.c1" in keys and any(x.startswith(f"{k}.c0.") for x in keys))
        swapped = _swap_b1_tables(original, mother)
        env = {embryo: real_tables["envelopes"][embryo]}
        a = build_training_set(original, env)
        b = build_training_set(swapped, env)
        assert len(a.frames) == len(b.frames)
        for x, y in zip(a.frames, b.frames):
            assert (x.embryo, x.frame) == (y.embryo, y.frame)
            assert tuple(_swap_key(k, mother) for k in x.attrs.keys) == y.attrs.keys
            np.testing.assert_array_equal(x.pos, y.pos)
            np.testing.assert_array_equal(x.attrs.generation, y.attrs.generation)
            np.testing.assert_array_equal(x.attrs.is_t0, y.attrs.is_t0)
            for group in ("A", "B1", "C1"):
                fx = encode_frame(x, group, a.envelope_axes)
                fy = encode_frame(y, group, b.envelope_axes)
                np.testing.assert_array_equal(fx.x_rel, fy.x_rel)
                np.testing.assert_array_equal(fx.scalars, fy.scalars)
                np.testing.assert_array_equal(fx.b1_ancestor, fy.b1_ancestor)
                np.testing.assert_array_equal(fx.nbr, fy.nbr)
        np.testing.assert_array_equal(a.migration.frame_idx, b.migration.frame_idx)
        np.testing.assert_array_equal(a.migration.cell_idx, b.migration.cell_idx)
        np.testing.assert_array_equal(a.migration.delta, b.migration.delta)
        np.testing.assert_array_equal(a.division.frame_idx, b.division.frame_idx)
        np.testing.assert_array_equal(a.division.mother_idx, b.division.mother_idx)
        m_rows = [
            j for j in range(len(a.division.frame_idx))
            if a.frames[a.division.frame_idx[j]].attrs.keys[a.division.mother_idx[j]] == mother
        ]
        assert len(m_rows) == 1
        for j in range(len(a.division.frame_idx)):
            if j == m_rows[0]:
                np.testing.assert_array_equal(a.division.d_first[j], b.division.d_second[j])
                np.testing.assert_array_equal(a.division.d_second[j], b.division.d_first[j])
            else:
                np.testing.assert_array_equal(a.division.d_first[j], b.division.d_first[j])
                np.testing.assert_array_equal(a.division.d_second[j], b.division.d_second[j])


def test_m2_features_04_future_columns_do_not_change_training(real_tables) -> None:
    for key in ("Sample05", "Sample05:B1"):
        original = real_tables["tables"][key]
        mutated = copy.deepcopy(original)
        for col in ("div_t_min", "cycle_min"):
            if col in mutated.cells:
                mutated.cells[col] = np.nan
        for col in ("end_frame", "birth_frame"):
            if col in mutated.cells:
                mutated.cells[col] = -1
        for col in ("end_reason", "founder", "birth_axis", "mother"):
            if col in mutated.cells:
                mutated.cells[col] = "x"
        if "letter_axis" in mutated.events:
            mutated.events["letter_axis"] = "x"
        for col in ("cd_x", "cd_y", "cd_z"):
            if col in mutated.trajectories:
                mutated.trajectories[col] = np.nan
        for col in ("seg_lost", "in_seg"):
            if col in mutated.trajectories:
                mutated.trajectories[col] = ~mutated.trajectories[col].astype(bool)
        env = {"Sample05": real_tables["envelopes"]["Sample05"]}
        _assert_training_equal(build_training_set(original, env), build_training_set(mutated, env))


def test_m2_features_05_b2_cursor_cutoff_pollution_and_upper_bound(real_tables) -> None:
    e = "Sample08"
    et = real_tables["traj"][real_tables["traj"]["embryo"] == e]
    ec = real_tables["cells"][real_tables["cells"]["embryo"] == e]
    ee = real_tables["events"][real_tables["events"]["embryo"] == e]
    ef = select_eval_frames(et, stages=STAGES_MIN)
    ef_list = [(int(r.stage_min), int(r.frame), float(r.t_min)) for r in ef.itertuples(index=False)]
    full = build_b2_test_inputs(e, et, ec, ee, ef_list, frame="centered")
    ref = _simulate_b2(full)
    assert len(ref) == 144

    expected_events = [(t, m, (d1, d2)) for t, m, d1, d2, _ in full.lineage_events]
    ev_times = np.array([x[0] for x in expected_events])
    consumed = []
    for step in ref:
        t_next, divs = step[0], step[1]
        assert all(t <= t_next + 1e-9 for t, _, _ in divs), t_next
        consumed.extend(divs)
        n_due = int(np.sum(ev_times <= t_next + 1e-9))
        assert len(consumed) == n_due, t_next
        assert consumed == expected_events[:n_due], t_next

    for cut in (50.0, 100.0, 150.0):
        trunc = dataclasses.replace(
            full,
            eval_schedule=tuple(x for x in full.eval_schedule if x[2] <= cut),
            lineage_events=tuple(x for x in full.lineage_events if x[0] <= cut),
        )
        got = _simulate_b2(trunc)
        compared = 0
        for a, b in zip(ref, got):
            if a[0] > cut:
                break
            assert _steps_equal(a, b), (cut, a[0])
            compared += 1
        assert compared == int(np.floor(cut / DT_MIN + 1e-9))

    polluted_life = copy.deepcopy(full.cell_lifespans)
    for v in polluted_life.values():
        v["div_t_min"] = float("nan")
        if v["end_reason"] != "no_daughters":
            v["end_t_min"] = float("nan")
    got = _simulate_b2(dataclasses.replace(full, cell_lifespans=polluted_life))
    assert len(got) == len(ref)
    assert all(_steps_equal(a, b) for a, b in zip(ref, got))

    t0 = {k: np.array([i, 0.0, 0.0], dtype=np.float64) for i, k in enumerate(("ABa", "ABp", "EMS", "P2"))}
    life = {k: {"generation": 2, "end_reason": "divided" if k == "ABa" else "recording_end", "end_t_min": 30.0} for k in t0}
    life.update({"ABal": {"generation": 3, "end_reason": "no_daughters", "end_t_min": 20.85}, "ABar": {"generation": 3, "end_reason": "recording_end", "end_t_min": 30.0}})
    inputs = B2TestInputs("syn", t0, (), ((10.425, "ABa", "ABal", "ABar", "lr"),), life)
    cursor = B2EventCursor(inputs)
    seen = []
    for k in range(1, 23):
        div, gone = cursor.pop_until(k * DT_MIN)
        assert all(item.t_min <= k * DT_MIN + 1e-9 for item in div)
        seen.extend(div)
        if k * DT_MIN < 20.85 + 0.5 * DT_MIN:
            assert "ABal" not in gone
        elif k == 16:
            assert gone == ["ABal"]
        else:
            assert gone == []
    step_cursor = B2EventCursor(inputs)
    first_div, first_gone = step_cursor.pop_until(10.425)
    attrs, _ = t0_attrs_b2(inputs)
    attrs, _ = apply_lineage_step(attrs, first_div, first_gone)
    div, gone = step_cursor.pop_until(22.24)
    assert gone == ["ABal"]
    new_attrs, _ = apply_lineage_step(attrs, div, gone)
    assert "ABal" not in new_attrs.keys
    assert len(seen) == 1


def test_m2_features_06_age_uses_t0_rule(real_tables) -> None:
    for embryo in ("Sample07", "Sample15"):
        train = build_training_set(real_tables["tables"][embryo], {embryo: real_tables["envelopes"][embryo]})
        for state in train.frames:
            features = encode_frame(state, "B2", train.envelope_axes)
            np.testing.assert_array_equal(features.scalars[state.attrs.is_t0, 2], state.t_min / 10.0)
            np.testing.assert_array_equal(features.scalars[state.attrs.is_t0, 3], 1.0)
            assert np.all(np.isnan(state.attrs.birth_t_min[state.attrs.is_t0]))
        t0_state = next(s for s in train.frames if s.t_min == 0.0)
        assert int(t0_state.attrs.is_t0.sum()) == 4
        assert set(t0_state.attrs.keys) == {"ABa", "ABp", "EMS", "P2"}
        assert np.all(np.isnan(t0_state.attrs.birth_t_min))
        ev = real_tables["events"]
        row = ev[(ev["embryo"] == embryo) & (ev["mother"] == "ABa")].iloc[0]
        target_frame = int(row.birth_frame) + 2
        state = next(s for s in train.frames if s.frame == target_frame)
        i = state.attrs.keys.index(str(row.daughter_1))
        features = encode_frame(state, "B2", train.envelope_axes)
        assert not state.attrs.is_t0[i]
        assert features.scalars[i, 2] == pytest.approx((state.t_min - float(row.t_div_min)) / 10.0, abs=1e-12)


def test_m2_features_07_knn_effective_neighbor_counts() -> None:
    rng = np.random.default_rng(7)
    for n, expected in ((1, 0), (2, 1), (4, 3), (6, 5), (7, 6)):
        pos = rng.normal(size=(n, 3))
        nbr = knn_neighbors(pos)
        assert nbr.shape == (n, 6)
        assert np.all(nbr[:, :expected] >= 0)
        assert np.all(nbr[:, expected:] == -1)
        for i, row in enumerate(nbr):
            valid = row[row >= 0]
            assert i not in valid
            assert len(valid) == len(set(valid.tolist()))


def test_m2_features_08_knn_tie_breaking() -> None:
    pos = np.array([[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1], [2, 0, 0]], dtype=np.float64)
    nbr = knn_neighbors(pos, k=3)
    np.testing.assert_array_equal(pos[nbr[0]], np.array([[-1, 0, 0], [0, -1, 0], [0, 0, -1]], dtype=np.float64))
    perm = np.array([5, 0, 7, 2, 4, 1, 6, 3])
    shuffled = knn_neighbors(pos[perm], k=3)
    center = int(np.flatnonzero(perm == 0)[0])
    np.testing.assert_array_equal(pos[perm[shuffled[center]]], pos[nbr[0]])


def test_m2_features_09_knn_edges_invariant_to_c0_c1_swap() -> None:
    pos = np.array([[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1], [2, 0, 0]], dtype=np.float64)
    keys = np.array(["ABa", "ABa.c0", "ABa.c1", "EMS", "P2", "MS", "E", "C"])
    perm = np.array([5, 0, 7, 2, 4, 1, 6, 3])
    a = {(keys[i], keys[j]) for i, row in enumerate(knn_neighbors(pos)) for j in row if j >= 0}
    swapped_keys = np.array([_swap_key(k, "ABa") for k in keys])[perm]
    b = {(swapped_keys[i], swapped_keys[j]) for i, row in enumerate(knn_neighbors(pos[perm])) for j in row if j >= 0}
    assert {( _swap_key(x, "ABa"), _swap_key(y, "ABa")) for x, y in a} == b


def test_m2_features_10_mean_envelope_axes(real_tables) -> None:
    env_a = {"t0": {"axes_body": np.eye(3).tolist(), "semi_axes_um": [10, 20, 30]}}
    env_b = {"t0": {"axes_body": np.array([[1, 0, 0], [0, 0, 1], [0, 1, 0]]).tolist(), "semi_axes_um": [10, 20, 30]}}
    np.testing.assert_array_equal(envelope_body_axes(env_a), [10, 20, 30])
    np.testing.assert_array_equal(envelope_body_axes(env_b), [10, 30, 20])
    bad = {"t0": {"axes_body": [[1, 1, 0], [0, 0, 0], [0, 0, 1]], "semi_axes_um": [1, 2, 3]}}
    with pytest.raises(ValueError):
        envelope_body_axes(bad)
    two = _merged_b2_tables(real_tables, ("Sample05", "Sample06"))
    train = build_training_set(two, {"Sample05": env_a, "Sample06": env_b})
    np.testing.assert_allclose(train.envelope_axes, [10.0, 25.0, 25.0], rtol=0, atol=1e-12)
    one = build_training_set(real_tables["tables"]["Sample05"], {"Sample05": env_a})
    np.testing.assert_array_equal(one.envelope_axes, [10.0, 20.0, 30.0])
    with pytest.raises(ValueError):
        build_training_set(real_tables["tables"]["Sample05"], {"Sample05": env_a, "Sample06": env_b})


def test_m2_features_11_sigma_z_is_population_std(real_tables) -> None:
    sigmas = {}
    for embryos in (("Sample05",), ("Sample05", "Sample06")):
        tables = _merged_b2_tables(real_tables, embryos)
        train = build_training_set(tables, {e: real_tables["envelopes"][e] for e in embryos})
        np.testing.assert_allclose(train.sigma_z, np.std(train.migration.delta, axis=0, ddof=0))
        deltas = _traj_migration_deltas(tables.trajectories, embryos)
        assert len(deltas) == len(train.migration.delta)
        np.testing.assert_allclose(train.sigma_z, deltas.std(axis=0, ddof=0), rtol=1e-12, atol=0)
        sigmas[embryos] = train.sigma_z
    assert not np.allclose(sigmas[("Sample05",)], sigmas[("Sample05", "Sample06")])


def test_m2_features_12_training_sample_structure(real_tables) -> None:
    table = real_tables["tables"]["Sample05"]
    frames, migration, division = build_frames_and_samples(table)
    assert all(state.t_min >= 0 for state in frames)
    for state in frames:
        assert tuple(np.lexsort((state.pos[:, 2], state.pos[:, 1], state.pos[:, 0]))) == tuple(range(len(state.pos)))
    assert len(division.frame_idx) == int(((table.events["t_div_min"] > 0) & ~table.events["late_unconfirmed_2f"]).sum())
    assert len(migration.delta) > 0
    assert len(division.d_first) > 0
    tr = table.trajectories.set_index(["embryo", "frame", "cell"])
    rng = np.random.default_rng(0)
    for i in rng.choice(len(migration.delta), 5, replace=False):
        s = frames[migration.frame_idx[i]]
        c = s.attrs.keys[migration.cell_idx[i]]
        a = tr.loc[(s.embryo, s.frame, c), ["ap", "lr", "dv"]].to_numpy(dtype=np.float64)
        b = tr.loc[(s.embryo, s.frame + 1, c), ["ap", "lr", "dv"]].to_numpy(dtype=np.float64)
        assert np.array_equal(migration.delta[i], b - a), (s.embryo, s.frame, c)
    evx = table.events.set_index(["embryo", "mother"])
    for i in rng.choice(len(division.d_first), 5, replace=False):
        s = frames[division.frame_idx[i]]
        m = s.attrs.keys[division.mother_idx[i]]
        r = evx.loc[(s.embryo, m)]
        assert int(r.mother_end_frame) == s.frame, (s.embryo, s.frame, m)
        assert np.array_equal(division.d_first[i], r[["d1_birth_ap", "d1_birth_lr", "d1_birth_dv"]].to_numpy(dtype=np.float64)), (s.embryo, s.frame, m)
        assert np.array_equal(division.d_second[i], r[["d2_birth_ap", "d2_birth_lr", "d2_birth_dv"]].to_numpy(dtype=np.float64)), (s.embryo, s.frame, m)


def test_m2_features_13_knn_vectorized_matches_reference(real_tables) -> None:
    train = build_training_set(real_tables["tables"]["Sample05"], {"Sample05": real_tables["envelopes"]["Sample05"]})
    rng = np.random.default_rng(13)
    for state in train.frames:
        pos = state.pos + rng.normal(0.0, 0.5, size=state.pos.shape)
        np.testing.assert_array_equal(knn_neighbors(pos), _knn_reference(pos))

    random_rng = np.random.default_rng(14)
    for n in (1, 2, 3, 17, 180, 400):
        pos = random_rng.normal(size=(n, 3))
        np.testing.assert_array_equal(knn_neighbors(pos), _knn_reference(pos))
        rounded = np.round(pos / 0.5) * 0.5
        np.testing.assert_array_equal(knn_neighbors(rounded), _knn_reference(rounded))

    duplicate = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        dtype=np.float64,
    )
    actual = knn_neighbors(duplicate, k=3)
    np.testing.assert_array_equal(actual, _knn_reference(duplicate, k=3))
    assert actual[0, 0] == 2
    assert actual[2, 0] == 0
