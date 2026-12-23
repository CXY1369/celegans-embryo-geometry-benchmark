from copy import deepcopy
from dataclasses import replace
from itertools import combinations
import json

import numpy as np
import pandas as pd
import pytest

from embryo4d.audit.km import prepare_cell_survival_records
from embryo4d.baselines.base import B2TestInputs, TrainTables
from embryo4d.baselines.l0 import L0Generator, resolve_phase
from embryo4d.events.lineage import parse_cell_name
from embryo4d.models.anchor import CausalAnchor

T0_CELLS = ("ABa", "ABp", "EMS", "P2")
XYZ = ["ap", "lr", "dv"]
SEEDS = [11, 22, 33, 44]


def _lifespan(cell, birth, division):
    info = parse_cell_name(cell)
    return {
        "birth_t_min": birth, "div_t_min": division,
        "founder": info.founder, "generation": info.generation,
    }


def _training_tables():
    trajectories, cells, events = [], [], []
    last_frames = {}
    for index in range(5):
        embryo = f"Train{index + 1}"
        last_frames[embryo] = 17
        for cell, birth, division in [
            *((cell, -4, 8) for cell in T0_CELLS), ("D", 2, 10), ("Da", 10, None), ("Dp", 10, None),
        ]:
            lifespan = _lifespan(cell, birth, division if division is not None else np.nan)
            end = division - 1 if division is not None else 12
            cells.append({
                "embryo": embryo, "cell": cell, **lifespan, "birth_frame": birth + 5,
                "end_frame": end + 5, "end_reason": "divided" if division is not None else "recording_end",
                "cycle_min": division - birth if division is not None else np.nan,
            })
            for time in range(birth, end + 1):
                age = time - birth
                # Phase-dependent spread across embryos as well as a moving mean.
                trajectories.append({
                    "embryo": embryo, "cell": cell, "frame": time + 5, "t_min": float(time),
                    "ap": age * (1 + index / 8), "lr": index - 2.0, "dv": (index - 2.0) ** 2,
                })
            if division is not None:
                events.append({
                    "embryo": embryo, "mother": cell, "birth_frame": division + 5,
                    "late_unconfirmed_2f": False, "daughter_1": cell + "a", "daughter_2": cell + "p",
                    "mother_end_ap": 0., "mother_end_lr": 0., "mother_end_dv": 0.,
                    "d1_birth_ap": 0., "d1_birth_lr": 0., "d1_birth_dv": 0.,
                    "d2_birth_ap": 0., "d2_birth_lr": 0., "d2_birth_dv": 0.,
                })
    return TrainTables(pd.DataFrame(trajectories), pd.DataFrame(cells), pd.DataFrame(events), last_frames, 1.0)


def _inputs():
    return B2TestInputs(
        embryo="HeldOutA",
        t0_state={cell: np.zeros(3) for cell in T0_CELLS},
        eval_schedule=((None, 3, 2.0, T0_CELLS), (None, 5, 4.0, (*T0_CELLS, "D"))),
        lineage_events=(),
        cell_lifespans={
            **{cell: _lifespan(cell, -2.0, 8.0) for cell in T0_CELLS},
            "D": _lifespan("D", 2.0, 6.0), "AB": _lifespan("AB", float("nan"), -4.0),
        },
    )


def _fit(gen, tables):
    gen.fit(tables, {}, "B2", "centered")
    return gen


def _phase(gen, inputs, cell, time, birth, division):
    ls = inputs.cell_lifespans[cell]
    return resolve_phase(
        time, birth, division, cell, ls["founder"], ls["generation"],
        gen.cell_km, gen.fg_km, gen.cell_obs_dur, gen.gen_obs_dur, gen.dt_min,
    )


def _lookup(gen, inputs, cell, phase):
    ls = inputs.cell_lifespans[cell]
    return gen._lookup_mu_chol_at_phi(cell, phase, ls["founder"], ls["generation"])


def _queries(inputs):
    return [(time, cell) for _, _, time, active in inputs.eval_schedule for cell in active]


def _test_birth(inputs, cell):
    return inputs.cell_lifespans[cell]["birth_t_min"]


def _with_lifespans(inputs, changes):
    lifespans = {cell: {**ls, **changes.get(cell, {})} for cell, ls in inputs.cell_lifespans.items()}
    return replace(inputs, cell_lifespans=lifespans)


@pytest.fixture
def phase_case():
    tables = _training_tables()
    inputs = _inputs()
    # Check the fixture against the independent anchor, so mutations of the
    # diagnostic implementation are caught by the individual tests.
    anchor = CausalAnchor.fit(tables, "median_beff_v1")
    l0 = anchor.l0
    assert tables.trajectories["embryo"].nunique() >= 5  # 4.0.1
    for cell in (*T0_CELLS, "D"):
        mu025, chol025 = _lookup(l0, inputs, cell, 0.25)
        mu050, chol050 = _lookup(l0, inputs, cell, 0.5)
        assert np.linalg.norm(mu025 - mu050) >= 0.1  # 4.0.2
        assert l0.cell_n[cell] >= 5  # 4.0.8
        if cell == "D":
            assert not np.array_equal(chol025, chol050)  # 4.0.3
    assert set(anchor.t0_birth) == set(T0_CELLS)
    assert all(anchor.t0_birth[cell] < -2.0 for cell in T0_CELLS)  # 4.0.4
    assert l0.cell_km["D"] == 8.0  # 4.0.5
    assert any(0 < _phase(l0, inputs, cell, t, anchor.t0_birth[cell], np.nan) < 1
               for t, cell in _queries(inputs) if cell in inputs.t0_state)  # 4.0.6
    assert any(0 < _phase(l0, inputs, cell, t, _test_birth(inputs, cell), np.nan) < 1
               for t, cell in _queries(inputs) if cell == "D")
    assert "AB" not in inputs.t0_state and all(cell != "AB" for _, cell in _queries(inputs))  # 4.0.7
    assert np.isnan(_test_birth(inputs, "AB")) and inputs.cell_lifespans["AB"]["div_t_min"] < 0
    assert l0.cell_n["D"] == 5  # 4.0.8
    d = tables.cells.query("cell == 'D'")
    assert d.groupby("embryo").size().to_dict() == dict.fromkeys(tables.last_frames, 1)
    assert d["cycle_min"].eq(8.0).all() and d["end_reason"].eq("divided").all()
    assert np.isfinite(d["birth_t_min"]).all()
    d_events = tables.events.query("mother == 'D'")
    assert d_events.groupby("embryo").size().to_dict() == dict.fromkeys(tables.last_frames, 1)
    assert (d_events["birth_frame"] < d_events["embryo"].map(tables.last_frames) - 1).all()
    assert not d_events["late_unconfirmed_2f"].any()
    survival = prepare_cell_survival_records(tables.cells, tables.events, tables.last_frames, tables.dt_min)
    assert survival.query("cell == 'D'")["km_event"].all()
    zero_frames = tables.trajectories.query("t_min == 0.0").groupby("embryo")["frame"].nunique()
    assert zero_frames.to_dict() == dict.fromkeys(tables.last_frames, 1)
    for _, group in tables.trajectories.groupby("cell"):
        if group["cell"].iloc[0] in (*T0_CELLS, "D"):
            scatter = group.groupby("t_min")["ap"].std()
            assert scatter.max() > scatter.min()
    for cell in T0_CELLS:  # 4.0.9
        means = [
            _lookup(l0, inputs, cell, _phase(l0, inputs, cell, 4.0, birth, np.nan))[0]
            for birth in (anchor.t0_birth[cell], 0.0, _test_birth(inputs, cell))
        ]
        assert all(np.linalg.norm(a - b) > 0.1 for a, b in combinations(means, 2))
    return tables, inputs, anchor


def _causal_generator(tables, **kwargs):
    from embryo4d.baselines.l0_causal import L0CausalGenerator

    return _fit(L0CausalGenerator(**kwargs), tables)


def test_lc1_anchor_phase_and_mean(phase_case):
    tables, inputs, anchor = phase_case
    gen = _causal_generator(tables, deterministic_mean=True)
    assert gen.t0_birth == anchor.t0_birth
    assert all(gen.t0_birth[cell] != _test_birth(inputs, cell) for cell in inputs.t0_state)
    assert _test_birth(inputs, "D") == 2.0 and inputs.cell_lifespans["D"]["div_t_min"] == 6.0
    assert _phase(anchor.l0, inputs, "D", 4.0, 2.0, np.nan) == 0.25
    assert _phase(anchor.l0, inputs, "D", 4.0, 2.0, 6.0) == 0.5
    assert np.linalg.norm(_lookup(anchor.l0, inputs, "D", 0.25)[0]
                          - _lookup(anchor.l0, inputs, "D", 0.5)[0]) > 0.1
    out = gen.sample(inputs, M=1, seeds=[0]).set_index(["t_min", "cell_key"])
    t0_changed = False
    for time, cell in _queries(inputs):
        ls = inputs.cell_lifespans[cell]
        birth = anchor.t0_birth.get(cell, 0.0) if cell in inputs.t0_state else ls["birth_t_min"]
        phase = _phase(anchor.l0, inputs, cell, time, birth, np.nan)
        expected, _ = _lookup(anchor.l0, inputs, cell, phase)
        assert np.array_equal(out.loc[(time, cell), XYZ].to_numpy(), expected), (time, cell, phase)
        if cell in inputs.t0_state:
            raw_phase = _phase(anchor.l0, inputs, cell, time, ls["birth_t_min"], ls["div_t_min"])
            raw_mu, _ = _lookup(anchor.l0, inputs, cell, raw_phase)
            t0_changed |= phase != raw_phase and np.linalg.norm(expected - raw_mu) > 0.1
    assert t0_changed


def test_lc2_ignores_future_and_held_out_t0_birth(phase_case):
    tables, inputs, _ = phase_case
    changed = _with_lifespans(inputs, {
        **{c: {"birth_t_min": -99.0, "div_t_min": inputs.cell_lifespans[c]["div_t_min"] + 5.0}
           for c in inputs.t0_state},
        "D": {"div_t_min": 3.0},
    })
    gen = _causal_generator(tables)
    pd.testing.assert_frame_equal(gen.sample(inputs, 4, SEEDS), gen.sample(changed, 4, SEEDS), check_exact=True)
    raw = _fit(L0Generator(), tables)
    assert not raw.sample(inputs, 4, SEEDS).equals(raw.sample(changed, 4, SEEDS))


def test_lc3_leaves_input_untouched(phase_case):
    tables, inputs, _ = phase_case
    original = inputs.cell_lifespans
    snapshot = deepcopy(original)
    _causal_generator(tables).sample(inputs, M=1, seeds=[0])
    assert inputs.cell_lifespans is original
    assert original.keys() == snapshot.keys()
    for cell, ls in original.items():
        assert ls.keys() == snapshot[cell].keys()
        for field, actual in ls.items():
            expected = snapshot[cell][field]
            if isinstance(expected, float) and np.isnan(expected):
                assert np.isnan(actual), (cell, field)
            else:
                assert actual == expected, (cell, field)
    assert original["D"]["div_t_min"] == 6.0


def test_lc4a_queried_non_t0_requires_birth(phase_case):
    tables, inputs, _ = phase_case
    missing = _with_lifespans(inputs, {"D": {"birth_t_min": np.nan}})
    with pytest.raises(ValueError, match=r"\bD\b"):
        _causal_generator(tables).sample(missing, M=1, seeds=[0])


def test_lc4b_unqueried_ancestor_is_ignored(phase_case):
    tables, inputs, _ = phase_case
    gen = _causal_generator(tables)
    without_ab = replace(inputs, cell_lifespans={c: ls for c, ls in inputs.cell_lifespans.items() if c != "AB"})
    pd.testing.assert_frame_equal(gen.sample(inputs, 1, [0]), gen.sample(without_ab, 1, [0]), check_exact=True)


def _same_phase_inputs(gen, inputs):
    changes = {"D": {"birth_t_min": 2.0, "div_t_min": 10.0}}
    for cell in inputs.t0_state:
        ls = inputs.cell_lifespans[cell]
        duration = max(
            gen.cell_km.get(cell) or gen.fg_km.get((ls["founder"], ls["generation"]))
            or gen.cell_obs_dur.get(cell) or gen.gen_obs_dur.get(ls["generation"]) or 30.0,
            gen.dt_min,
        )
        birth = gen.t0_birth[cell]
        changes[cell] = {"birth_t_min": birth, "div_t_min": birth + duration}
    return _with_lifespans(inputs, changes)


def test_lc5_same_phase_and_seeds_match_l0(phase_case):
    tables, inputs, _ = phase_case
    gen = _causal_generator(tables, deterministic_mean=False)
    inputs = _same_phase_inputs(gen, inputs)
    raw = _fit(L0Generator(deterministic_mean=False), tables)
    for time, cell in _queries(inputs):
        ls = inputs.cell_lifespans[cell]
        assert _phase(raw, inputs, cell, time, ls["birth_t_min"], ls["div_t_min"]) == _phase(
            gen, inputs, cell, time, gen.t0_birth.get(cell, ls["birth_t_min"]), np.nan,
        )
    out = gen.sample(inputs, M=4, seeds=SEEDS)
    assert (out.groupby(["cell_key", "t_min"])[XYZ].std().to_numpy() > 0.0).any()
    pd.testing.assert_frame_equal(out, raw.sample(inputs, 4, SEEDS), check_exact=True)


def test_lc6_uses_phase_specific_cholesky_and_shared_draws(phase_case):
    tables, inputs, _ = phase_case
    gen = _causal_generator(tables, deterministic_mean=False)
    inputs = _with_lifespans(_same_phase_inputs(gen, inputs), {"D": {"div_t_min": 6.0}})
    out = gen.sample(inputs, 4, SEEDS)
    raw = _fit(L0Generator(deterministic_mean=False), tables).sample(inputs, 4, SEEDS)
    pd.testing.assert_frame_equal(out.query("cell_key != 'D'"), raw.query("cell_key != 'D'"), check_exact=True)
    causal_d = out.query("cell_key == 'D' and t_min == 4.0").set_index("sample_id")
    raw_d = raw.query("cell_key == 'D' and t_min == 4.0").set_index("sample_id")
    assert len(causal_d) == len(raw_d) == 4
    assert not np.array_equal(causal_d[XYZ].to_numpy(), raw_d[XYZ].to_numpy())
    mu, chol = _lookup(gen, inputs, "D", 0.25)
    names = sorted({cell for _, cell in _queries(inputs)})
    assert names.index("D") > 0
    for m, seed in enumerate(SEEDS):
        rng = np.random.default_rng(seed)
        draws = {cell: rng.standard_normal(3) for cell in names}
        np.testing.assert_array_equal(causal_d.loc[m, XYZ].to_numpy(), mu + chol @ draws["D"])


def test_lc11_fit_and_query_audit(phase_case):
    tables, inputs, _ = phase_case
    audit = []
    gen = _causal_generator(tables, audit=audit)
    gen.sample(inputs, 1, [0])
    second = replace(inputs, embryo="HeldOutB", eval_schedule=((None, 5, 4.0, ("ABa", "D")),))
    gen.sample(second, 1, [0])
    assert len(audit) == 3
    assert audit[0]["event"] == "fit"
    assert audit[0]["train_embryos"] == sorted(tables.last_frames)
    assert audit[0]["t0_birth"] == gen.t0_birth
    assert audit[0]["t0_birth_info"] == gen.t0_birth_info
    assert audit[1:] == [
        {"event": "sample", "embryo": "HeldOutA", "n_queries": 9, "n_t0_queries": 8},
        {"event": "sample", "embryo": "HeldOutB", "n_queries": 2, "n_t0_queries": 1},
    ]
    assert not _causal_generator(tables, audit=None).sample(inputs, 1, [0]).empty


@pytest.fixture
def diag():
    from scripts import run_m2_l0_causal_diag

    return run_m2_l0_causal_diag


def test_lc7_exact_t7_comparison(diag):
    original = {
        "fold_id": 3, "embryo": "A", "generator": "L0", "seed_block": 1, "p3_local_macro": 0.51,
        "p1_delta_vs_R_by_stage": {"10": 0.125, "20": 0.25}, "b1_counts": None,
    }
    current = {key: deepcopy(value) for key, value in original.items() if key != "seed_block"}
    current["p3_local_by_stage"] = {10: 0.6, 20: 0.4}
    diag.compare_t7_row(original, current)
    diag.compare_t7_row(
        {**original, "p3_local_macro": float("nan")}, {**current, "p3_local_macro": float("nan")},
    )
    diag.compare_t7_row({**original, "p3_local_macro": None}, {**current, "p3_local_macro": float("nan")})
    diag.compare_t7_row(original, {**current, "p1_delta_vs_R_by_stage": {10: 0.125, 20: 0.25}})
    with pytest.raises(ValueError, match="p3_local_macro"):
        diag.compare_t7_row(original, {**current, "p3_local_macro": 0.51 + 1e-12})
    with pytest.raises(ValueError, match="extra"):
        diag.compare_t7_row(original, {**current, "extra": 0.0})
    with pytest.raises(ValueError, match="b1_counts"):
        diag.compare_t7_row(original, {key: value for key, value in current.items() if key != "b1_counts"})
    with pytest.raises(ValueError, match="p1_delta_vs_R_by_stage.*20"):
        diag.compare_t7_row(original, {**current, "p1_delta_vs_R_by_stage": {10: 0.125}})


def test_lc7_duplicate_or_missing_row_keys(diag):
    embryos = ("A", "B", "C")
    rows = [
        {"fold_id": 3, "embryo": embryo, "generator": generator}
        for embryo in embryos for generator in ("R", "L0", "L0_causal")
    ]
    diag.validate_row_keys(rows, 3, embryos)
    with pytest.raises(ValueError, match="row keys"):
        diag.validate_row_keys([*rows[:-1], rows[0]], 3, embryos)
    with pytest.raises(ValueError, match="row keys"):
        diag.validate_row_keys(rows[:-1], 3, embryos)


def _metric_row(fold, embryo, generator, p3, block=None):
    row = {
        "fold_id": fold, "embryo": embryo, "generator": generator, "p3_local_macro": p3,
        "p3_full_macro": 0.7, "coverage_90_macro": 0.85, "width_90_um_macro": 2.0,
        "overlap_lt_p01_real_macro": 0.1, "envelope_oob_macro": 0.2, "p1_delta_vs_R_macro": 0.3,
    }
    if block is None:
        row["p3_local_by_stage"] = dict.fromkeys(range(10, 201, 10), p3)
    else:
        row["seed_block"] = block
    return row


def test_lc8_four_unit_summary_arithmetic(diag):
    folds, gate = {}, {}
    cases = [
        (0, "A", 0.50, 0.51, (0.50, 0.52)), (0, "B", 0.52, 0.52, (0.53, 0.53)),
        (1, "A", 0.54, 0.56, (0.55, 0.55)), (1, "B", 0.56, 0.56, (0.60, 0.56)),
    ]
    for fold, embryo, raw, causal, blocks in cases:
        record = folds.setdefault(fold, {"rows": [], "queries": {}})
        record["rows"].extend(
            _metric_row(fold, embryo, gen, p3) for gen, p3 in (("R", 0.49), ("L0", raw), ("L0_causal", causal))
        )
        record["queries"][embryo] = {"n_queries": 9, "n_t0_queries": 8}
        gate.setdefault(fold, {"rows": []})["rows"].extend(
            _metric_row(fold, embryo, "c60", p3, block) for block, p3 in enumerate(blocks, 1)
        )
    summary = diag.summarize(folds, gate)
    expected = {
        "p3_L0": 0.53, "p3_L0_causal": 0.5375, "p3_c60": 0.5425, "phase_rule_delta": 0.0075,
        "c60_minus_L0": 0.0125, "c60_minus_L0_causal": 0.005, "c60_minus_L0_causal_block1": 0.0075,
        "c60_minus_L0_causal_block2": 0.0025,
    }
    for key, value in expected.items():
        assert summary[key] == pytest.approx(value, abs=1e-12, rel=0), key
    assert summary["n_units_c60_lower"] == 1
    assert summary["n_folds_c60_lower"] == 0
    assert [u["c60_minus_L0_causal"] for u in summary["units"]] == pytest.approx(
        [0.0, 0.01, -0.01, 0.02], abs=1e-12, rel=0,
    )


def test_lc9_windows_use_joint_stages_and_equal_unit_weight(diag):
    stages = range(10, 201, 10)
    a = dict(zip(stages, [0.8, 0.6, 0.9, 0.7] + [0.5] * 5 + [0.4] * 11, strict=True))
    b = dict(zip(stages, [0.2, 0.4, 0.6, 0.8] + [0.3] * 5 + [0.1] * 11, strict=True))
    unit_a = {"R": a, "L0": a, "L0_causal": {**a, 30: np.nan}}
    unit_b = {"R": b, "L0": b, "L0_causal": b}
    for unit, expected, skipped in [
        (unit_a, (0.7, 0.7, 0.5, 0.4), (0, 1, 0, 0)),
        (unit_b, (0.3, 0.5, 0.3, 0.1), (0, 0, 0, 0)),
    ]:
        for (lo, hi), value, n_skipped in zip(diag.WINDOWS, expected, skipped, strict=True):
            scores, skipped_stages = diag.unit_window(unit, lo, hi)
            assert scores == pytest.approx(dict.fromkeys(unit, value), abs=1e-12, rel=0)
            assert skipped_stages == n_skipped
    windows = diag.summarize_windows([unit_a, unit_b])
    for window, expected, skipped in zip(windows, (0.5, 0.6, 0.4, 0.25), (0, 1, 0, 0), strict=True):
        for gen in unit_a:
            assert window[f"p3_{gen}"] == pytest.approx(expected, abs=1e-12, rel=0)
        assert window["phase_rule_delta"] == pytest.approx(0.0, abs=1e-12, rel=0)
        assert window["n_units"] == 2 and window["n_missing_units"] == 0
        assert window["n_skipped_stages"] == skipped
    pooled = (0.8 + 0.6 + 0.7 + 0.2 + 0.4 + 0.6 + 0.8) / 7
    independent_r = ((0.8 + 0.6 + 0.9 + 0.7) / 4 + (0.2 + 0.4 + 0.6 + 0.8) / 4) / 2
    assert pooled == pytest.approx(4.1 / 7, abs=1e-12, rel=0)
    assert independent_r == pytest.approx(0.625, abs=1e-12, rel=0)
    assert windows[1]["p3_R"] != pytest.approx(pooled)
    assert windows[1]["p3_R"] != pytest.approx(independent_r)
    missing = {**unit_b, "L0_causal": dict.fromkeys(stages, np.nan)}
    missing_window = diag.summarize_windows([unit_a, missing])[1]
    assert missing_window["n_units"] == missing_window["n_missing_units"] == 1
    assert missing_window["n_skipped_stages"] == 5
    assert missing_window["p3_R"] == pytest.approx(0.7)


@pytest.mark.parametrize(
    ("c60", "delta", "expected"),
    [
        (0.541000, +0.001000, "c60 的局部 P3（0.541000）大于这个查表：c60 − L0_causal = +0.001000。T7 判定不变。"),
        (0.539000, -0.001000, "c60 的局部 P3（0.539000）小于这个查表：c60 − L0_causal = -0.001000。T7 判定不变。"),
        (0.540000, 0, "c60 的局部 P3（0.540000）等于这个查表。T7 判定不变。"),
    ],
    ids=["positive", "negative", "zero"],
)
def test_lc10_fixed_summary_wording(diag, c60, delta, expected):
    summary = {
        "p3_R": 0.4958, "p3_L0": 0.543341, "p3_L0_causal": 0.540000, "p3_c60": c60,
        "phase_rule_delta": -0.003341, "c60_minus_L0_causal": delta,
        "secondary": {}, "by_embryo": [], "windows": [],
    }
    markdown = diag.render_summary(summary)
    assert markdown.splitlines()[:4] == [
        "描述性诊断：因果相位版 L0。不改 T7 判定，不用于选型。",
        "把 L0 的相位规则换成 c60 锚点的规则后，查表的局部 P3 由 0.543341 变为 0.540000（变化 -0.003341；P3 越小越好）。",
        expected,
        "51 个内部验证单元的真值因 L0_causal 又被评分一次。c60 沿用 T7 的封存行。不用于选型，不改判定。",
    ]
    assert all(word not in markdown for word in ("通过", "过线", "翻盘", "显著", "明显"))


@pytest.fixture
def paused_run(diag, tmp_path, monkeypatch):
    gate = tmp_path / "gate"
    output = tmp_path / "run"
    gate.mkdir()
    data = object()
    calls, loads = [], []

    def fake_load(config):
        assert config is None
        loads.append(data)
        return data

    def fake_score(loaded, fold, frozen):
        assert loaded is data
        assert frozen["unit"]["fold_id"] == fold
        calls.append(fold)
        embryos = frozen["unit"]["eval_embryos"]
        return {
            "unit": frozen["unit"], "split_kind": "inner",
            "rows": [
                _metric_row(fold, embryo, gen, p3)
                for embryo in embryos for gen, p3 in (("R", 0.4958), ("L0", 0.54334056), ("L0_causal", 0.54))
            ],
            "t0_birth": {}, "t0_birth_info": {},
            "queries": {e: {"n_queries": 9, "n_t0_queries": 8} for e in embryos},
            "birth_check": {"n_keys": 3, "n_unmatched": 0, "max_abs_diff": 0.0},
        }

    for fold in range(17):
        embryos = [f"E{(fold + step) % 17:02d}" for step in range(3)]
        record = {
            "unit": {"fold_id": fold, "train_embryos": [], "eval_embryos": embryos, "outer_test_embryo": "O"},
            "rows": [_metric_row(fold, e, "c60", 0.5467961978, b) for e in embryos for b in (1, 2)],
        }
        (gate / f"fold_{fold}.json").write_text(json.dumps(record), encoding="utf-8")

    clock = iter([0.0, 213.0] + [float(i) for i in range(214, 248)])
    monkeypatch.setattr(diag, "get_git_info", lambda root: {"commit": "test-head", "dirty": False})
    monkeypatch.setattr(diag, "load_harness_data", fake_load)
    monkeypatch.setattr(diag, "score_fold", fake_score)
    monkeypatch.setattr(diag, "perf_counter", lambda: next(clock))
    monkeypatch.setattr(diag, "TIMING_LIMIT_SECONDS", 3600)
    argv = ["--gate-dir", str(gate), "--output-dir", str(output)]
    assert diag.main(argv) == 3
    assert calls == [3] and len(loads) == 1
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["status"] == "paused_after_timing"
    assert manifest["timing"]["estimated_seconds"] == 3621.0
    assert not (output / "summary.json").exists() and not (output / "summary.md").exists()
    return gate, output, argv, calls, loads, manifest


def test_lc12_resume_paused_run_without_rescoring_fold3(diag, paused_run):
    _, output, argv, calls, loads, paused = paused_run
    assert diag.main([*argv, "--resume"]) == 0
    assert calls == [3, 0, 1, 2, *range(4, 17)]
    assert len(set(calls)) == 17 and len(loads) == 2
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["status"] == "completed"
    assert manifest["timing"] == paused["timing"]
    assert manifest["outputs"]["fold_3.json"] == paused["outputs"]["fold_3.json"]
    assert len(manifest["outputs"]) == 17
    assert (output / "summary.json").is_file() and (output / "summary.md").is_file()


@pytest.mark.parametrize(
    ("damage", "error"),
    [
        ("running", "running"),
        ("output_checksum", "output sha256"),
        ("extra_fold", "fold files"),
        ("input_checksum", "input sha256"),
    ],
)
def test_lc12_resume_refuses_invalid_snapshot(diag, paused_run, damage, error):
    gate, output, argv, calls, loads, manifest = paused_run
    manifest_file = output / "manifest.json"
    fold_3 = output / "fold_3.json"
    if damage == "running":
        manifest["status"] = "running"
        manifest_file.write_text(json.dumps(manifest), encoding="utf-8")
    elif damage == "output_checksum":
        contents = fold_3.read_bytes()
        changed = contents.replace(b'"split_kind": "inner"', b'"split_kind": "Inner"', 1)
        assert len(contents) == len(changed) and sum(a != b for a, b in zip(contents, changed, strict=True)) == 1
        assert json.loads(changed)["split_kind"] == "Inner"
        fold_3.write_bytes(changed)
    elif damage == "extra_fold":
        (output / "fold_5.json").write_text("{}", encoding="utf-8")
    else:
        gate_0 = gate / "fold_0.json"
        gate_0.write_bytes(gate_0.read_bytes() + b"\n")

    def artifacts():
        return {p.name: p.read_bytes() for p in output.iterdir()}

    snapshot = artifacts()
    with pytest.raises(ValueError, match=error):
        diag.main([*argv, "--resume"])
    assert calls == [3] and len(loads) == 1
    assert artifacts() == snapshot
