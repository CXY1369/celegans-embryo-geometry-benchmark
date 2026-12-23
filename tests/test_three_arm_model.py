import ast
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from embryo4d.baselines.l2 import L2Generator
from embryo4d.events.lineage import parse_cell_name
from embryo4d.models.features import DT_MIN
from embryo4d.models.repulsion import r0_table

XYZ = ["ap", "lr", "dv"]
EVENT_XYZ = [f"{prefix}_{axis}" for prefix in ("mother_end", "d1_birth", "d2_birth") for axis in XYZ]
ROOTS = ("ABa", "ABp", "EMS", "P2")
SPECIAL = {"EMS": ("MS", "E"), "P2": ("C", "P3"), "P3": ("D", "P4"), "P4": ("Z2", "Z3")}


def synthetic_tables(n_embryos=7, *, shift_schedule=False):
    trajectory, cells, events, widths = [], [], [], {}
    stages = {1: 4, 3: 8, 5: 16, 8: 12, 11: 6}
    if shift_schedule:
        stages = {1: 4, 4: 8, 6: 16, 9: 12, 12: 5, 13: 2}
    for i in range(n_embryos):
        embryo = f"Fake{i:02d}"
        rng = np.random.default_rng(400 + i)
        initial = 2 + i % 3
        alive = dict(zip(ROOTS, np.array([[-3., 0, 0], [1., 1, 0], [2., -2, 1], [0., 2., -2]])))
        for name in alive:
            alive[name] = alive[name] + rng.normal(0, 0.18, 3)
        birth = dict.fromkeys(ROOTS, 0)
        widths[embryo] = {"axes_body": np.eye(3).tolist(), "semi_axes_um": [18+i, 24+i, 30+i]}

        def record_cell(name, step, divides):
            meta = parse_cell_name(name)
            cells.append(dict(embryo=embryo, cell=name, mother=meta.inferred_mother,
                              founder=meta.founder, generation=meta.generation, birth_axis=meta.birth_axis,
                              birth_frame=initial + birth[name], end_frame=initial + step,
                              birth_t_min=birth[name] * DT_MIN, div_t_min=(step + .5) * DT_MIN if divides else np.nan,
                              cycle_min=(step + .5 - birth[name]) * DT_MIN if divides else np.nan,
                              end_reason="division" if divides else "movie_end"))

        for step in range(145):
            for name, point in sorted(alive.items()):
                trajectory.append((embryo, initial + step, name, step * DT_MIN, *point))
            if step not in stages:
                continue
            ordered = sorted(alive, key=lambda name: (parse_cell_name(name).generation, name))
            for j, mother in enumerate(ordered[:stages[step]]):
                record_cell(mother, step, True)
                d1, d2 = SPECIAL.get(mother, (mother + "a", mother + "p"))
                point = alive.pop(mother)
                delta = rng.normal(0, 0.09, 3)
                delta[j % 3] += (1.15 + i * .035) * (1 - .06 * parse_cell_name(mother).generation)
                p1, p2 = point + delta / 2, point - delta / 2
                alive[d1], alive[d2] = p1, p2
                birth[d1] = birth[d2] = step + 1
                events.append(dict(embryo=embryo, mother=mother, daughter_1=d1, daughter_2=d2,
                                   mother_end_frame=initial+step, birth_frame=initial+step+1,
                                   t_div_min=(step+.5)*DT_MIN, letter_axis="none" if mother in SPECIAL else "ap",
                                   **dict(zip(EVENT_XYZ, [*point, *p1, *p2]))))
        for name in alive:
            record_cell(name, 144, False)
    return (pd.DataFrame(trajectory, columns=["embryo", "frame", "cell", "t_min", *XYZ]),
            pd.DataFrame(cells), pd.DataFrame(events), widths)


@pytest.fixture(scope="module")
def tables():
    return synthetic_tables()


@pytest.fixture
def model():
    # Import inside a test fixture so missing production code yields a feature assertion.
    from importlib.util import find_spec
    assert find_spec("embryo4d.models.three_arm") is not None, "three-arm model is missing"
    from embryo4d.models import three_arm
    return three_arm


def make_fit(model, *, rep=0., adh=0., radius=2., p10=1.5, widths=(20., 20., 20.)):
    gen = L2Generator()
    gen.global_div_params = dict(mu=np.array([1., 0., 0.]), kappa=200.,
                                 dists=np.array([.3, .45, .55]), mid_offset=np.array([.1, .2, .3]), n=3)
    return model.SharedFit((), gen, {}, np.array([10.]), np.array([p10]), np.array([radius]),
                           np.array(widths), rep, adh, {})


def test_event_rng(model):
    key = (3, "Fake03", 19, "ABa", "axis")
    answer = model.event_rng(*key).random()
    assert answer == model.event_rng(*key).random() == 0.7564096429571029
    for i, replacement in enumerate((4, "Fake04", 20, "ABp", "dist")):
        assert model.event_rng(*key[:i], replacement, *key[i+1:]).random() != answer
    with pytest.raises(ValueError):
        model.event_rng(*key[:-1], "other")


def test_l0_seeds(model):
    seeds = model.l0_causal_seeds("Fake01")
    assert len(seeds) == 32 and all(type(seed) is int for seed in seeds)
    assert seeds == model.l0_causal_seeds("Fake01")
    assert seeds != model.l0_causal_seeds("Fake02")


def test_radius_tables(model):
    nn = [(20.*i, np.array([i+1., i+5., i+9.])) for i in range(10)]
    mid, p10, p50 = model.radius_tables(nn)
    assert mid.tobytes() == r0_table(nn)[0].tobytes()
    assert p10.tobytes() == r0_table(nn)[1].tobytes()
    assert_array_equal(p50, np.arange(5., 15.))
    assert model.radius_at(mid, p50, -5.) == p50[0]
    assert model.radius_at(mid, p50, 20.) == 5.5
    for bad in (nn[:-1], [(0., np.zeros(5)), *nn[1:]], [(0., np.full(5, np.nan)), *nn[1:]]):
        with pytest.raises(model.FitStop):
            model.radius_tables(bad)


@pytest.mark.parametrize("distance,rep,adh", [(1.5, .5, 0), (2.6, 0, -.3), (2., 0, 0),
                                             (3.2, 0, 0), (8., 0, 0), (1e-6, 0, 0)])
def test_two_cell_columns(model, distance, rep, adh):
    pos = np.array([[distance, 0., 0.], [0., 0., 0.]])
    a, g = model.unit_columns(pos, 2., None)
    assert_allclose(a, [[rep, 0, 0], [-rep, 0, 0]], atol=1e-14)
    assert_allclose(g, [[adh, 0, 0], [-adh, 0, 0]], atol=1e-14)
    assert_array_equal(model.unit_columns(pos, 2., np.array([[1, 0]])), np.zeros((2, 2, 3)))
    if distance >= 2.:
        assert_array_equal(model.substep_displacement(pos, 2., 1., 0., .1, None), np.zeros_like(pos))


def independent_columns(pos, r, skipped=()):
    rep, adh = np.zeros_like(pos), np.zeros_like(pos)
    for i, j in combinations(range(len(pos)), 2):
        dx = pos[i] - pos[j]
        d = np.linalg.norm(dx)
        if (i, j) in skipped or d <= 1e-6 or d >= 1.6*r:
            continue
        if d < r:
            col, factor = rep, r - d
        else:
            col, factor = adh, -(d-r) * (1 - (d-r)/(.6*r))
        col[i] += factor * dx/d
        col[j] -= factor * dx/d
    return rep, adh


def test_multicell_columns(model):
    pos = np.array([[0., 0., 0.], [.4, .1, 0.], [1.1, .3, 0.], [2.6, .1, 0.]])
    original = pos.copy()
    got = model.unit_columns(pos, 2., np.array([[1, 0]]))
    assert_allclose(got, independent_columns(pos, 2., [(0, 1)]), atol=1e-15)
    assert_allclose(np.sum(got, axis=1), 0., atol=1e-15)
    assert np.linalg.norm(got[0][0]) > 0
    assert_array_equal(pos, original)


def test_cap_then_center(model):
    pos = np.array([[0., 0., 0.], [.1, 0., 0.], [.2, .1, 0.], [.32, .15, .02]])
    r, h = 2., DT_MIN/8
    a, g = independent_columns(pos, r)
    raw = h * (a + .8*g)
    limit = .5*r*h/DT_MIN
    norm = np.linalg.norm(raw, axis=1)
    assert (norm > limit).any()
    capped = raw * np.minimum(1., limit/norm)[:, None]
    actual = model.capped_displacement(pos, r, 1., .8, h, None)
    assert np.all(np.linalg.norm(actual, axis=1) <= limit + 1e-15)
    assert_allclose(actual, capped, atol=1e-15)
    disp = model.substep_displacement(pos, r, 1., .8, h, None)
    assert_allclose(disp, capped - capped.mean(axis=0), atol=1e-15)
    assert_allclose(disp.mean(axis=0), 0., atol=1e-15)
    assert_array_equal(model.substep_displacement(pos, r, 0., 0., h, None), np.zeros_like(pos))
    with pytest.raises(model.Divergence) as error:
        model.substep_displacement(np.array([[np.nan, 0., 0.]]), r, 1., 1., h, None)
    assert error.value.reason == "nonfinite"


@pytest.mark.parametrize("d0", [1.8, 2.001, 2.6, 3.199])
def test_isolated_pair_recurrence(model, d0):
    r, h = 2., DT_MIN / 8
    rep = .2 if d0 < r else 0.
    adh = model.K_MAX if d0 > r else 0.
    pos = np.array([[0., 0., 0.], [d0, 0., 0.]])
    gap = d0-r
    for _ in range(8):
        gap *= 1 - 2*h*(rep if d0 < r else adh*(1-gap/(.6*r)))
        pos += model.substep_displacement(pos, r, rep, adh, h, None)
        d = np.linalg.norm(pos[1]-pos[0])
        assert (d < r) == (d0 < r)
        assert d == pytest.approx(r+gap, abs=1e-14)
    if d0 < r:
        assert r-d == pytest.approx((r-d0)*(1-2*h*rep)**8)


@pytest.mark.parametrize("matrix,target,raw,rank", [
    (np.eye(2), [1., -1.], [1., 0.], 2),
    ([[1., 1.], [2., 2.]], [1., 2.], [.5, .5], 1),
    ([[1., -1.], [2., -2.]], [1., 2.], [1., 0.], 1),
    ([[1., -1.], [2., -2.]], [-1., -2.], [0., 1.], 1),
    ([[1., 0.], [2., 0.]], [-1., -2.], [0., 0.], 1),
    ([[1., 0.], [2., 0.]], [1., 2.], [1., 0.], 1),
    (np.zeros((2, 2)), [1., 2.], [0., 0.], 0),
    (np.eye(2), [10., 1.], [10., 1.], 2),
    ([[1., 1e-17], [2., -3e-17]], [-1., -2.], [0., 0.], 1),
    ([[1., -1e-10], [2., -2e-10]], [-1., -2.], [0., 1e10], 1),
])
def test_solve_stiffness_cases(model, matrix, target, raw, rank):
    matrix, target, raw = map(np.asarray, (matrix, target, raw))
    sol = model.solve_stiffness(matrix, target)
    used = np.minimum(raw, model.K_MAX)
    assert sol["rank"] == rank and sol["n_rows"] == len(target)
    assert_allclose(sol["raw"], raw, atol=1e-14)
    assert_allclose(sol["used"], used, atol=1e-14)
    assert_array_equal(sol["clipped"], raw > model.K_MAX)
    assert_array_equal(sol["is_zero"], used == 0)
    assert sol["cond"] == pytest.approx(np.linalg.cond(matrix) if rank == 2 else np.inf)
    assert sol["rss_ratio"] == pytest.approx(np.sum((matrix @ used-target)**2)/np.sum(target**2))


@pytest.mark.parametrize("scale,swap", [(1., False), (1., True), (1e6, False)])
def test_amendment_zeroes_retained_rank_one_component(model, scale, swap):
    tau = 2*np.finfo(float).eps
    m = np.array([[1., -.8*tau], [0., .8*tau]])
    assert np.linalg.norm(m[:, 1]) > tau
    sol = model.solve_stiffness(scale*(m[:, ::-1] if swap else m), scale*np.array([-1., 0.]))
    assert sol["rank"] == 1
    assert_array_equal(sol["raw"], np.zeros(2))


def test_rank_threshold_and_stops(model, monkeypatch):
    eps = np.finfo(float).eps
    for multiplier, expected in [(3., 1), (16., 2)]:
        m = np.array([[1., 1.], [0., multiplier*eps]])
        assert model.solve_stiffness(m, m[:, 0])["rank"] == expected
    assert np.isnan(model.solve_stiffness(np.eye(2), np.zeros(2))["rss_ratio"])
    for m, b in [(np.eye(2), [np.inf, 0.]), (np.empty((0, 2)), []), ([[np.nan, 0.]], [0.])]:
        with pytest.raises(model.FitStop):
            model.solve_stiffness(np.asarray(m), np.asarray(b))
    def fail(*_):
        raise RuntimeError("synthetic solver failure")
    monkeypatch.setattr(model, "nnls", fail)
    with pytest.raises(model.FitStop):
        model.solve_stiffness(np.eye(2), np.ones(2))


def regression_fixture(conflict=True):
    rows, expected_m, expected_b = [], [], []
    r = 2.
    true_k = np.array([.025, .035])
    velocity = dict(zip("ABCD", np.array([[.01, .02, .0], [.02, .01, .0], [.03, .02, .01], [.02, .03, .02]])))

    def pair(emb, frame, names, start, count):
        start = np.asarray(start, dtype=float)
        rep, adh = independent_columns(start, r)
        rep *= DT_MIN
        adh *= DT_MIN
        columns = np.column_stack(((rep-rep.mean(axis=0)).ravel(), (adh-adh.mean(axis=0)).ravel()))
        target = (columns @ true_k).reshape(-1, 3)
        if conflict:
            target += (2 if emb == "F1" else -1)*np.arange(len(names))[:, None]*np.array([.03, -.02, .01])
        end = start + DT_MIN*np.array([velocity[c] for c in names]) + target + [.2, -.1, .3]
        weight = np.sqrt(1/(2*count*len(names)))
        expected_m.append(weight*columns)
        expected_b.append(weight*(target-target.mean(axis=0)).ravel())
        for fr, points in [(frame, start), (frame+1, end)]:
            for c, point in reversed(list(zip(names, points))):
                rows.append((emb, fr, c, fr*DT_MIN, *point))

    pair("F1", 0, "ABC", [[0, 0, 0], [.8, 0, 0], [0, 2.4, 0]], 2)
    pair("F1", 2, "ABCD", [[0, 0, 0], [.9, .1, 0], [0, 2.6, .2], [1., 2., 0]], 2)
    pair("F2", 0, "AB", [[0, 0, 0], [2.6, 0, 0]], 1)
    for emb, fr in [("F1", 4), ("F2", 2)]:
        rows.extend((emb, fr, f"x{i}", fr*DT_MIN, i, 0., 0.) for i in range(50))
    df = pd.DataFrame(rows, columns=["embryo", "frame", "cell", "t_min", *XYZ]).iloc[::-1]
    return df, velocity.__getitem__, np.vstack(expected_m), np.concatenate(expected_b), true_k


def test_regression_weights_and_steps(model):
    traj, vel, m, b, _ = regression_fixture()
    actual_m, actual_b, info = model.regression_system(traj, vel, [0.], [2.])
    assert_allclose(actual_m, m, atol=1e-15)
    assert_allclose(actual_b, b, atol=1e-15)
    assert info == {"n_steps": 3, "n_rows": 27, "steps_by_embryo": {"F1": 2, "F2": 1}}
    with pytest.raises(model.FitStop):
        model.regression_system(traj[~((traj.embryo == "F2") & (traj.frame == 1))], vel, [0.], [2.])
    with pytest.raises(model.FitStop):
        model.regression_system(traj[~((traj.embryo == "F2") & (traj.frame == 2))], vel, [0.], [2.])


def test_regression_recovers_independent_coefficients(model):
    traj, vel, _, _, true_k = regression_fixture(conflict=False)
    sol = model.solve_stiffness(*model.regression_system(traj, vel, [0.], [2.])[:2])
    assert sol["rank"] == 2
    assert_allclose(sol["raw"], true_k, rtol=1e-8, atol=0)
    assert_array_equal(sol["raw"], sol["used"])


def test_shell_strict_and_nonfinite(model):
    model.check_state(np.array([[10., 0., 0.]]), np.array([2., 3., 4.]), "free")
    for value, reason in [(np.nextafter(10., np.inf), "shell"), (np.nan, "nonfinite")]:
        with pytest.raises(model.Divergence) as error:
            model.check_state(np.array([[value, 0., 0.]]), np.array([2., 3., 4.]), "free")
        assert (error.value.where, error.value.reason) == ("free", reason)


def test_shared_fit_order_meta_widths_and_pre_t0(model, tables):
    traj, cells, events, widths = tables
    embryos = tuple(sorted(widths))
    fit = model.fit_shared(traj, cells, events, embryos, widths)
    pre = traj[traj.t_min.eq(0)].assign(t_min=-DT_MIN, ap=1e5)
    pre["frame"] -= 1
    scrambled = model.fit_shared(pd.concat([pre, traj]), cells, events.sample(frac=1., random_state=0),
                                 embryos, widths)
    for mother, params in fit.gen.mother_params.items():
        assert_array_equal(params["dists"], scrambled.gen.mother_params[mother]["dists"])
    for name in fit.meta:
        assert_array_equal(model.velocity(fit, name), model.velocity(scrambled, name))
    assert_array_equal(fit.half_widths, [21., 27., 33.])
    assert all(len(x) > 0 for _, x in model.nearest_samples(traj))
    wrong = cells.copy()
    wrong.loc[wrong.cell.eq("ABa") & wrong.embryo.eq(embryos[0]), "founder"] = "C"
    with pytest.raises(model.FitStop):
        model.fit_shared(traj, wrong, events, embryos, widths)
    zero_widths = {e: {**v, "semi_axes_um": [0., 2., 3.]} for e, v in widths.items()}
    with pytest.raises(model.FitStop):
        model.fit_shared(traj, cells, events, embryos, zero_widths)
    with pytest.raises((ValueError, AssertionError)):
        model.fit_shared(traj, cells, events, embryos[:-1], widths)
    with pytest.raises(model.FitStop):
        model.fit_shared(traj, cells, pd.concat([events, events.iloc[:1]]), embryos, widths)


def test_fallback_levels_follow_generator(model):
    fit = make_fit(model)
    gen = fit.gen
    founder, generation = model.lookup_meta(fit, "ABa")
    for level, mapping, key in [
        ("global", {}, None), ("generation", gen.gen_vel, generation),
        ("founder_generation", gen.fg_vel, (founder, generation)), ("cell", gen.cell_vel, "ABa"),
    ]:
        if key is not None:
            mapping[key] = np.array([0., 0., len(level)])
        assert model.velocity_level(fit, "ABa") == level
        assert model.velocity(fit, "ABa") is gen._get_vel("ABa", founder, generation)
    for level, mapping, key, n in [
        ("global", {}, None, 0), ("generation", gen.gen_div_params, generation, 1),
        ("founder_generation_axis_small", gen.fga_div_params, (founder, generation, "ap"), 1),
        ("founder_generation", gen.fg_div_params, (founder, generation), 1),
        ("founder_generation_axis", gen.fga_div_params, (founder, generation, "ap"), 5),
        ("mother", gen.mother_params, "ABa", 5),
    ]:
        if key is not None:
            mapping[key] = {**gen.global_div_params, "n": n}
            assert gen._get_div_params("ABa", founder, generation, "ap") is mapping[key]
        assert model.division_level(fit, "ABa", "ap") == level


BATCH = [("ABa", "ABaa", "ABap", "ap"), ("ABp", "ABpa", "ABpp", "ap")]


def test_division_positions_and_order(model):
    fit = make_fit(model)
    for j, name in enumerate(["ABa", "ABp", "ABaa", "ABap", "ABpa", "ABpp"]):
        fit.gen.cell_vel[name] = np.array([.03*j, .05, -.02*j])
    prop = model.Propagator(fit, "N")
    states = []
    for batch in (BATCH, BATCH[::-1]):
        state = prop.start(["ABa", "ABp"], [[0., 0., 0.], [1., 0., 0.]])
        prop.substeps(state, DT_MIN, 4)
        prop.divide(state, batch, "Fake", 2, 3)
        prop.substeps(state, DT_MIN, 4)
        prop.finish_step(state, DT_MIN)
        states.append(state)
    assert states[0].pos.tobytes() == states[1].pos.tobytes()
    params = fit.gen.global_div_params
    for i, (mother, d1, d2, _) in enumerate(BATCH):
        u = model.sample_vmf_3d(params["mu"], params["kappa"], model.event_rng(3, "Fake", 2, mother, "axis"))
        d = params["dists"][model.event_rng(3, "Fake", 2, mother, "dist").integers(3)]
        mid = np.array([float(i), 0., 0.]) + params["mid_offset"]
        for daughter, sign in [(d1, -1), (d2, 1)]:
            assert_allclose(states[0].pos[states[0].names.index(daughter)], mid+sign*d*u/2, atol=1e-9)


@pytest.mark.parametrize("bad", [[BATCH[0], ("missing", "Ca", "Cp", "ap")],
                                 [BATCH[0], ("ABp", "ABaa", "ABpp", "ap")]])
def test_division_validation_is_atomic(model, bad):
    prop = model.Propagator(make_fit(model), "P")
    state = prop.start(["ABa", "ABp"], [[0., 0., 0.], [1., 0., 0.]])
    before = state.pos.tobytes(), state.names.copy(), state.newborn.copy()
    with pytest.raises(ValueError):
        prop.divide(state, bad, "Fake", 2, 3)
    assert (state.pos.tobytes(), state.names, state.newborn) == before


def test_newborn_sisters_resume_next_step_p_and_skip_projection_s(model):
    fit = make_fit(model, rep=1.)
    for arm in ("P", "S"):
        prop = model.Propagator(fit, arm)
        state = prop.start(["ABa"], [[0., 0., 0.]])
        prop.substeps(state, DT_MIN, 4)
        prop.divide(state, BATCH[:1], "Fake", 2, 3)
        after_birth = state.pos.copy()
        prop.substeps(state, DT_MIN, 4)
        prop.finish_step(state, DT_MIN)
        assert_allclose(state.pos, after_birth, atol=1e-15)
        prop.substeps(state, 2*DT_MIN, 8)
        prop.finish_step(state, 2*DT_MIN)
        assert np.linalg.norm(state.pos[1]-state.pos[0]) > np.linalg.norm(after_birth[1]-after_birth[0])


def test_p_newborn_interact_with_other_families_and_third_cells(model):
    prop = model.Propagator(make_fit(model, rep=.15), "P")
    state = prop.start(["ABa", "ABp", "EMS"], [[0., 0., 0.], [.9, .2, 0.], [1.3, .6, 0.]])
    prop.divide(state, BATCH, "Fake", 2, 3)
    pos = state.pos.copy()
    a, _ = independent_columns(pos, 2., [(0, 1), (2, 3)])
    assert np.linalg.norm(a[-1]) > 0
    assert np.linalg.norm(independent_columns(pos[:4], 2., [(0, 1), (2, 3)])[0]) > 0
    prop.substeps(state, DT_MIN, 1)
    assert_allclose(state.pos-pos, (DT_MIN/8)*.15*a, atol=1e-15)


@pytest.mark.parametrize("interact,zero", [(False, False), (True, True)])
def test_disabled_p_matches_n_at_all_boundaries(model, monkeypatch, interact, zero):
    fit = make_fit(model, rep=0. if zero else model.K_MAX, adh=0. if zero else .3)
    probes = set()
    original = model.substep_displacement
    def measured(pos, r, k1, k2, h, skipped):
        a, g = model.unit_columns(pos, r, skipped)
        probes.add(bool(np.any(np.linalg.norm(h*(k1*a+k2*g), axis=1) > .5*r*h/DT_MIN)))
        out = original(pos, r, k1, k2, h, skipped)
        probes.add("nonzero" if np.any(out != 0.) else "zero")
        return out
    monkeypatch.setattr(model, "substep_displacement", measured)
    n, p = model.Propagator(fit, "N"), model.Propagator(fit, "P", interact=interact)
    names, xyz = ["ABp", "ABa", "EMS"], [[.2, 0., 0.], [-0., 0., 0.], [.09, .05, 0.]]
    states = [prop.start(names, xyz) for prop in (n, p, n, p)]
    def check():
        assert states[0].pos.tobytes() == states[1].pos.tobytes()
    for fr in (2, 3):
        t = (fr-1)*DT_MIN
        for half in range(2):
            for _ in range(4):
                n.substeps(states[0], t, 1)
                p.substeps(states[1], t, 1)
                check()
            n.substeps(states[2], t, 4)
            p.substeps(states[3], t, 4)
            assert len({s.pos.tobytes() for s in states}) == 1
            if half == 0 and fr == 2:
                for prop, state in zip((n, p, n, p), states):
                    prop.divide(state, BATCH, "Fake", fr, 2)
                check()
        for prop, state in zip((n, p, n, p), states):
            prop.finish_step(state, t)
        assert len({s.pos.tobytes() for s in states}) == 1
    assert (True in probes and "nonzero" in probes) if not zero else probes == {False, "zero"}

    from embryo4d.eval.three_arm_driver import Schedule, replay
    before = tuple(sorted(names))
    after = ("ABaa", "ABap", "ABpa", "ABpp", "EMS")
    sched = Schedule("Fake", 2, 4, tuple(names), np.asarray(xyz), {2: tuple(BATCH)},
                     {2: before, 3: after, 4: after})
    baseline, disabled = replay(n, sched, 2), replay(p, sched, 2)
    assert {fr: pts.tobytes() for fr, pts in baseline.items()} == {
        fr: pts.tobytes() for fr, pts in disabled.items()
    }


def test_s_projection_cap_and_fit_uses_p10(model):
    fit = make_fit(model, p10=2., radius=3.)
    prop = model.Propagator(fit, "S")
    pos = np.array([[0., 0., 0.], [.08, .02, 0.], [.16, .08, .01], [.21, .07, .03],
                    [.35, .02, .05], [.42, .12, .04], [.54, .13, .02]]) + [2., -1., .3]
    names = list("abcdefg")
    state = prop.start(names, pos)
    a, _ = independent_columns(pos, 2.)
    disp = .25*a
    norms = np.linalg.norm(disp, axis=1)
    assert np.any(norms > 1.)
    disp *= np.minimum(1., 1./norms)[:, None]
    assert np.linalg.norm(disp.mean(axis=0)) > 1e-3
    prop.finish_step(state, DT_MIN)
    assert_allclose(state.pos, pos+disp-disp.mean(axis=0), atol=1e-12, rtol=0)
    for d0 in (.4, 2.5):
        state = prop.start(["a", "b"], [[.2, .1, 0.], [.2+d0, .1, 0.]])
        start = state.pos.copy()
        prop.finish_step(state, DT_MIN)
        assert np.linalg.norm(state.pos[1]-state.pos[0]) == pytest.approx(d0+.5*max(2.-d0, 0))
        if d0 > 2.:
            assert_allclose(state.pos, start, atol=1e-12, rtol=0)


def test_dense_8_and_16_substeps(model):
    rng = np.random.default_rng(2026)
    pos = rng.normal(size=(50, 3))
    pos *= (rng.uniform(.02, 3., size=50)/np.linalg.norm(pos, axis=1))[:, None]
    assert len(np.unique(pos, axis=0)) == 50
    assert np.any(model.unit_columns(pos, 1.3, None)[0] != 0)
    results = []
    for n in (8, 16):
        x = pos.copy()
        for _ in range(n):
            x += model.substep_displacement(x, 1.3, model.K_MAX, model.K_MAX, DT_MIN/n, None)
            model.check_state(x, np.full(3, 10.), "interact")
        results.append(x)
    print(f"合成密集夹具 8/16 子步最大末位置差 {np.linalg.norm(results[0]-results[1], axis=1).max():.12g} µm")


def test_model_has_no_data_or_driver_dependencies(model):
    source = Path(model.__file__).read_text()
    imports = [ast.unparse(node) for node in ast.walk(ast.parse(source))
               if isinstance(node, (ast.Import, ast.ImportFrom))]
    assert not any("three_arm_driver" in line or "three_arm_score" in line for line in imports)
    assert all(token not in source for token in ("open(", "read_csv", "load("))


def test_model_exists():
    from importlib.util import find_spec
    assert find_spec("embryo4d.models.three_arm") is not None
