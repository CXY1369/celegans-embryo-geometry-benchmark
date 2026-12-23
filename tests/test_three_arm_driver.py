import inspect
from dataclasses import fields, is_dataclass, replace
from importlib.util import find_spec
from types import FunctionType

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_array_equal

from test_three_arm_model import EVENT_XYZ, XYZ, make_fit, model, synthetic_tables


def test_driver_exists():
    assert find_spec("embryo4d.eval.three_arm_driver") is not None


@pytest.fixture
def driver():
    from embryo4d.eval import three_arm_driver
    return three_arm_driver


@pytest.fixture(scope="module")
def input_tables():
    return synthetic_tables(1)[:3]


def get_parts(traj, events):
    embryo = traj.embryo.iloc[0]
    t0 = int(traj.loc[traj.t_min.eq(0), "frame"].iloc[0])
    f50 = int(traj.groupby("frame").size().loc[lambda n: n.ge(50)].index[0])
    return embryo, traj, events, t0, f50


@pytest.fixture
def schedule(driver, input_tables):
    traj, _, events = input_tables
    return driver.build_schedule(*get_parts(traj, events))


def reachable(obj, seen=None):
    seen = set() if seen is None else seen
    if id(obj) in seen:
        return
    seen.add(id(obj))
    yield obj
    if isinstance(obj, dict):
        children = (part for pair in obj.items() for part in pair)
    elif isinstance(obj, (list, tuple, set, frozenset)):
        children = iter(obj)
    elif isinstance(obj, np.ndarray):
        children = iter(obj.ravel().tolist())
    elif is_dataclass(obj):
        children = (getattr(obj, field.name) for field in fields(obj))
    elif hasattr(obj, "__dict__") and not isinstance(obj, (pd.DataFrame, FunctionType)):
        children = vars(obj).values()
    else:
        return
    for child in children:
        yield from reachable(child, seen)


def test_schedule_discards_future_and_event_coordinates(driver, input_tables):
    traj, _, events = input_tables
    traj, events = traj.copy(), events.copy()
    traj.loc[traj.t_min.gt(0), XYZ] = 12345.678
    events[EVENT_XYZ] = 12345.678
    sched = driver.build_schedule(*get_parts(traj, events))
    assert sched.t0_names == tuple(sorted(traj.loc[traj.t_min.eq(0), "cell"]))
    assert not any(type(value) is float and value == 12345.678 for value in reachable(sched))


@pytest.mark.parametrize("defect", ["loss", "wrong_daughter", "duplicate_daughter", "birth",
                                    "missing_frame", "duplicate_name", "f50"])
def test_check_clock_rejects_each_invalid_condition(driver, input_tables, defect):
    traj, _, events = input_tables
    _, _, _, t0, f50 = get_parts(traj, events)
    names = traj.groupby("frame").cell.agg(list).to_dict()
    events = events.loc[:, list(driver.EVENT_COLUMNS)].copy()
    if defect == "loss":
        names[t0+1].pop()
    elif defect == "wrong_daughter":
        events.loc[0, "daughter_1"] = "ABal"
    elif defect == "duplicate_daughter":
        events.loc[0, "daughter_1"] = events.loc[0, "daughter_2"]
    elif defect == "birth":
        events.loc[0, "birth_frame"] += 1
    elif defect == "missing_frame":
        del names[t0+1]
    elif defect == "duplicate_name":
        names[t0+1].append(names[t0+1][0])
    else:
        f50 += 1
    with pytest.raises(driver.ClockMismatch):
        driver.check_clock(names, events, t0, f50)


def test_replay_outputs_all_frames_in_name_order(model, driver, schedule):
    seen = []
    class Observe(model.Propagator):
        def finish_step(self, state, t_next):
            super().finish_step(state, t_next)
            seen.append((tuple(state.names), state.pos.copy()))
    result = driver.replay(Observe(make_fit(model), "N"), schedule, 1)
    assert list(result) == list(range(schedule.frame_t0, schedule.f50+1))
    assert_array_equal(result[schedule.frame_t0], schedule.t0_pos)
    for fr, (names, points) in zip(list(result)[1:], seen, strict=True):
        assert names == schedule.names_by_frame[fr]
        assert result[fr].shape == (len(names), 3)
        assert_array_equal(result[fr], points)


def test_heldout_coordinates_have_no_effect(model, driver, input_tables):
    traj, _, events = input_tables
    poisoned, poisoned_events = traj.copy(), events.copy()
    poisoned.loc[poisoned.t_min.gt(0), XYZ] = np.nan
    poisoned_events[EVENT_XYZ] = np.nan
    prop = model.Propagator(make_fit(model, rep=.2, adh=.1), "P")
    clean = driver.replay(prop, driver.build_schedule(*get_parts(traj, events)), 1)
    changed = driver.replay(prop, driver.build_schedule(*get_parts(poisoned, poisoned_events)), 1)
    assert {f: pts.tobytes() for f, pts in clean.items()} == {f: pts.tobytes() for f, pts in changed.items()}


def spy_draws(monkeypatch, model, fit):
    keys, draws = [], []
    event_rng, sample_vmf = model.event_rng, model.sample_vmf_3d
    def watch_key(*key):
        keys.append(key)
        return event_rng(*key)
    def watch_axis(*args):
        axis = sample_vmf(*args)
        draws.append(("axis", axis.tobytes()))
        return axis
    class Distances:
        def __init__(self, arr):
            self.arr = arr
        def __len__(self):
            return len(self.arr)
        def __getitem__(self, index):
            value = self.arr[index]
            draws.append(("dist", float(value)))
            return value
    monkeypatch.setattr(model, "event_rng", watch_key)
    monkeypatch.setattr(model, "sample_vmf_3d", watch_axis)
    fit.gen.global_div_params["dists"] = Distances(fit.gen.global_div_params["dists"])
    return keys, draws


def test_future_events_and_stopping_frame_have_no_effect_before_delivery(model, driver, schedule, monkeypatch):
    other_traj, _, other_events, _ = synthetic_tables(1, shift_schedule=True)
    other = driver.build_schedule(*get_parts(other_traj, other_events))
    assert schedule.f50 != other.f50
    assert sum(map(len, schedule.batches.values())) != sum(map(len, other.batches.values()))
    first_different = next(f for f in range(schedule.frame_t0, schedule.f50)
                           if schedule.batches.get(f) != other.batches.get(f))
    n_steps = first_different - schedule.frame_t0
    fit = make_fit(model, rep=.2, adh=.1)
    keys, draws = spy_draws(monkeypatch, model, fit)
    states = []
    class SingleSubsteps(model.Propagator):
        def substeps(self, state, t_next, n):
            for _ in range(n):
                super().substeps(state, t_next, 1)
                states.append((state.pos.tobytes(), tuple(keys), tuple(draws)))
    prefixes = []
    for sched in (schedule, other):
        driver.replay(SingleSubsteps(fit, "P"), sched, 9)
        prefixes.append(states[:n_steps*8+4])
        states.clear()
        keys.clear()
        draws.clear()
    assert prefixes[0][-1][1] and prefixes[0][-1][2]
    assert prefixes[0] == prefixes[1]


def test_propagator_interface_and_reachable_objects(model, driver, schedule):
    signatures = {
        "__init__": ("self", "fit", "arm", "interact"),
        "start": ("self", "names", "pos"),
        "substeps": ("self", "state", "t_next", "n"),
        "divide": ("self", "state", "batch", "embryo", "frame", "traj_id"),
        "finish_step": ("self", "state", "t_next"),
    }
    for meth, names in signatures.items():
        assert tuple(inspect.signature(getattr(model.Propagator, meth)).parameters) == names
    offset = 345678
    new_end = schedule.f50 + offset
    new_name = "ABalrlrlrlra"
    last = schedule.f50 - 1
    mother, d1, d2, ax = schedule.batches[last][0]
    shifted = replace(schedule, frame_t0=schedule.frame_t0+offset, f50=new_end,
                      batches={f+offset: b if f != last else ((mother, new_name, d2, ax), *b[1:])
                               for f, b in schedule.batches.items()},
                      names_by_frame={f+offset: ns if f != schedule.f50 else
                                      tuple(sorted(new_name if n == d1 else n for n in ns))
                                      for f, ns in schedule.names_by_frame.items()})
    fit = make_fit(model)
    def inspect_live(prop, state):
        assert set(vars(prop)) == {"fit", "arm", "c_arm", "h"}
        for value in reachable((prop, state)):
            assert not isinstance(value, (driver.Schedule, pd.DataFrame, FunctionType))
            assert not (type(value) is int and value == new_end)
            if new_name not in state.names:
                assert not (type(value) is str and value == new_name)
            assert not (isinstance(value, (tuple, list)) and value and
                        isinstance(value[0], (tuple, list)) and len(value[0]) == 4)
    class Inspect(model.Propagator):
        def divide(self, state, batch, *args):
            inspect_live(self, state)
            super().divide(state, batch, *args)
        def substeps(self, state, *args):
            inspect_live(self, state)
            super().substeps(state, *args)
        def finish_step(self, state, *args):
            inspect_live(self, state)
            super().finish_step(state, *args)
    driver.replay(Inspect(fit, "N"), shifted, 1)


def test_arms_pair_actual_draws_and_ignore_initial_row_order(model, driver, schedule, monkeypatch):
    fit = make_fit(model, rep=.1, adh=.05)
    keys, draws = spy_draws(monkeypatch, model, fit)
    ref = None
    reversed_start = replace(schedule, t0_names=schedule.t0_names[::-1], t0_pos=schedule.t0_pos[::-1])
    for arm, sched in [("N", schedule), ("S", schedule), ("P", reversed_start)]:
        driver.replay(model.Propagator(fit, arm), sched, 3)
        count = sum(map(len, sched.batches.values()))
        assert len(keys) == len(draws) == 2*count
        assert [kind for kind, _ in draws] == ["axis", "dist"]*count
        if ref is None:
            ref = keys.copy(), draws.copy()
        assert (keys, draws) == ref
        keys.clear()
        draws.clear()
    driver.replay(model.Propagator(fit, "N"), schedule, 4)
    assert [key[1:] for key in keys] == [key[1:] for key in ref[0]]
    assert all(k[0] == 4 and r[0] == 3 for k, r in zip(keys, ref[0], strict=True))


def test_initial_divergence_has_exact_location(model, driver, schedule):
    fit = make_fit(model, widths=(.01, .01, .01))
    with pytest.raises(driver.ReplayDivergence) as error:
        driver.replay(model.Propagator(fit, "P"), schedule, 8)
    exc = error.value
    assert (exc.arm, exc.embryo, exc.traj_id, exc.frame, exc.substep, exc.where, exc.reason) == (
        "P", schedule.embryo, 8, schedule.frame_t0, 0, "init", "shell")


def test_first_out_of_shell_substep_stops_even_if_later_positions_would_return(model, driver, schedule, monkeypatch):
    fit = make_fit(model, widths=(1., 1., 1.))
    fit.gen.global_vel[:] = [20., 0., 0.]
    calls = []
    def interaction(pos, *args):
        calls.append(pos.copy())
        return np.broadcast_to([-20.*model.DT_MIN/8, 0., 0.], pos.shape)
    assert np.linalg.norm(schedule.t0_pos, axis=1).max() < 5
    assert np.linalg.norm(schedule.t0_pos + [20.*model.DT_MIN/8, 0., 0.], axis=1).max() > 5
    monkeypatch.setattr(model, "substep_displacement", interaction)
    with pytest.raises(driver.ReplayDivergence) as error:
        driver.replay(model.Propagator(fit, "P"), schedule, 8)
    assert (error.value.frame, error.value.substep, error.value.where) == (schedule.frame_t0, 1, "free")
    assert calls == []


def test_divide_value_error_becomes_clock_mismatch(model, driver, schedule):
    broken = replace(schedule, batches={schedule.frame_t0: (("missing", "Ca", "Cp", "ap"),)})
    with pytest.raises(driver.ClockMismatch):
        driver.replay(model.Propagator(make_fit(model), "N"), broken, 2)
