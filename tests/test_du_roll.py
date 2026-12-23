import math

import numpy as np
import pandas as pd
import pytest

from embryo4d.external import du_roll as roll


def points(rows):
    return {str(i): np.array(row, dtype=float) for i, row in enumerate(rows)}


Y = points([(0, 1, 0), (1, 0, 2), (2, -1, -2)])
M90 = points([(0, 0, 1), (1, -2, 0), (2, 2, -1)])


def test_r1_wrap():
    assert roll.wrap(-180) == 180
    np.testing.assert_array_equal(roll.wrap(np.array([-180, 180, 540, -190])), [180, 180, 180, 170])


def test_r2_sign():
    np.testing.assert_allclose(roll.rotate(np.array(list(Y.values())), 90), list(M90.values()), atol=1e-12)
    assert roll.roll_angle(Y, M90).angle == pytest.approx(90, abs=1e-9)


def test_r3_degrees():
    c = math.sqrt(3) / 2
    m = points([(0, c, .5), (1, -1, 2*c), (2, 1-c, -2*c-.5)])
    assert roll.roll_angle(Y, m).angle == pytest.approx(30, abs=1e-9)


def test_r4_least_squares():
    m = points([(0, .1, .9), (1, -2.1, .3), (2, 1.8, -1.1)])
    y = np.array(list(Y.values()))
    target = np.array(list(m.values()))
    y -= y.mean(axis=0)
    target -= target.mean(axis=0)

    def loss(angle):
        return np.sum((roll.rotate(y, angle) - target) ** 2)

    angle = roll.roll_angle(Y, m).angle
    assert loss(angle) <= min(loss(angle + .01), loss(angle - .01))


def test_r5_inestimable_never_calls_atan2(monkeypatch):
    square = points([(0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)])
    reflected = points([(0, 1, 0), (0, -1, 0), (0, 0, -1), (0, 0, 1)])
    near = {**reflected, "0": np.array([0., 1. + 1e-13, 1e-13])}
    calls = []

    def counted(b, a):
        calls.append((b, a))
        return math.atan2(b, a)

    monkeypatch.setattr(roll, "atan2", counted)
    for y, m in [
        (dict(list(Y.items())[:2]), M90),
        ({**Y, "0": np.array([np.nan, 1, 1])}, M90),
        (points([(0, 0, 0), (1, 0, 0), (2, 0, 0)]), M90),
        (square, reflected),
        (square, near),
    ]:
        assert roll.roll_angle(y, m).angle is None
    assert calls == []
    assert roll.roll_angle(Y, M90).angle is not None
    assert len(calls) == 1


def test_r6_common_centroid():
    shifted = {name: xyz + [100, -30, 80] for name, xyz in Y.items()}
    assert roll.roll_angle(shifted, M90).angle == pytest.approx(90, abs=1e-9)


def test_r7_template_majority():
    donors = {str(i): {"a": np.ones(3)} if i < 2 else {} for i in range(5)}
    assert "a" not in roll.template(donors, dict.fromkeys(donors, 0))
    del donors["4"]
    np.testing.assert_array_equal(roll.template(donors, dict.fromkeys(donors, 0))["a"], np.ones(3))


def injected(angles):
    return {
        str(i): dict(zip(Y, roll.rotate(np.array(list(Y.values())), angle), strict=True))
        for i, angle in enumerate(angles)
    }


def assert_recovery(angles):
    fit = roll.fit_stage_template(injected(angles))
    got = list(fit.angles.values())
    for inc, angle in zip(angles, got, strict=True):
        assert abs(roll.wrap(angle - got[0] + inc - angles[0])) < .05
    resultant = np.exp(1j * np.radians(got)).mean()
    assert np.degrees(np.angle(resultant)) == pytest.approx(0, abs=1e-9)


def test_r8_inverse_angles():
    assert_recovery([-15, -9, 4, 20, 35])


def test_r9_simultaneous_round():
    donors = injected([0, 20, 60])
    fits = roll._absolute_fits(donors, dict.fromkeys(donors, 0))
    # For identical shapes, the zero-angle leave-one mean has the
    # orientation halfway between the two remaining injections.
    assert [v.angle for v in fits.values()] == pytest.approx([40, 10, -50])
    sequential_second = np.degrees(np.angle(np.exp(1j*np.radians([40, 60])).mean())) - 20
    assert fits["1"].angle != pytest.approx(sequential_second)


def test_r10_leave_one_excludes_recipient(monkeypatch):
    donors = injected([0, 20, 60])
    observed = []
    original = roll.roll_angle

    def record(y, m):
        observed.append({k: v.copy() for k, v in m.items()})
        return original(y, m)

    monkeypatch.setattr(roll, "roll_angle", record)
    angles = dict.fromkeys(donors, 0.)
    roll._absolute_fits(donors, angles)
    roll._absolute_fits({**donors, "0": {k: v * 1e5 for k, v in donors["0"].items()}}, angles)
    for name in observed[0]:
        np.testing.assert_array_equal(observed[0][name], observed[3][name])


def test_r11_template_failure_modes(monkeypatch):
    with pytest.raises(roll.TemplateFailure, match="inestimable"):
        roll.fit_stage_template({"0": Y, "1": {}})
    monkeypatch.setattr(roll, "MAX_ITER", 1)
    with pytest.raises(roll.TemplateFailure, match="not_converged"):
        roll.fit_stage_template(injected([0, 20, 60]))
    monkeypatch.setattr(roll, "_absolute_fits", lambda donors, _: {
        name: roll.RollFit(angle, 1., 3, None)
        for name, angle in zip(donors, [0., 120., -120.], strict=True)
    })
    with pytest.raises(roll.TemplateFailure, match="gauge"):
        roll.fit_stage_template(injected([0, 20, 60]))


def test_r12_unwrap_nodes():
    np.testing.assert_array_equal(roll.unwrap_nodes([10, 20], [170, -170]), [170, 190])
    np.testing.assert_array_equal(roll.unwrap_nodes([10, 20], [-180, 0]), [180, 360])


def test_r13_interpolation():
    np.testing.assert_allclose(
        roll.frame_angles(np.array([-1, 0, 5, 10, 15, 20, 30]), [10, 20], [60, 90]),
        [0, 0, 30, 60, 75, 90, 90],
    )


def test_r14_deroll_preserves_input():
    traj = pd.DataFrame({"cell": ["Z", "A"], "dv": [0., 2.], "t_min": [10., 0.],
                         "ap": [8., 9.], "lr": [1., 3.]}, index=[8, 2])
    original = traj.copy()
    actual = roll.deroll_trajectory(traj, [10], [90])
    pd.testing.assert_frame_equal(traj, original)
    pd.testing.assert_index_equal(actual.columns, traj.columns)
    pd.testing.assert_index_equal(actual.index, traj.index)
    pd.testing.assert_series_equal(actual.ap, traj.ap)
    np.testing.assert_allclose(actual[["lr", "dv"]], [[0, 1], [3, 2]], atol=1e-12)


def test_r15_wrap_boundary_and_post_gauge_convergence(monkeypatch):
    assert_recovery([175, -175, 178, -172, 180])
    monkeypatch.setattr(roll, "MAX_ITER", 1)
    monkeypatch.setattr(roll, "_absolute_fits", lambda donors, _: {
        name: roll.RollFit(179.99, 1., 3, None) for name in donors
    })
    result = roll.fit_stage_template(injected([0, 20, 60]))
    assert result.n_iter == 1
    assert all(abs(angle) < 1e-9 for angle in result.angles.values())
