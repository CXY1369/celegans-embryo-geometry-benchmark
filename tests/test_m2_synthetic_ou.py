"""Tests for the direction-A synthetic OU precheck."""

from __future__ import annotations

import importlib.util
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from embryo4d.models.features import CellAttrs, FrameState, TrainingSet, encode_frame
from embryo4d.models.migration import _assert_is_moving_consistent
from embryo4d.models.synthetic_ou import (
    D2_BETA,
    D2_NOISE_STD,
    D2S_BETA,
    D2S_NOISE_STD,
    OU_BETA,
    OU_NOISE_STD,
    calibrate_kernel_length,
    canonical_at,
    kernel_nn_score,
    make_canonical,
    make_ou_training_set,
    synthetic_anchor_tables,
    synthetic_keys,
)


ROOT = Path(__file__).resolve().parents[1]


def _load_ou_script():
    spec = importlib.util.spec_from_file_location("run_m2_ou_sigma_aug_test", ROOT / "scripts" / "run_m2_ou_sigma_aug.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _canonical() -> tuple[tuple[str, ...], np.ndarray, np.ndarray]:
    keys = synthetic_keys(7)
    mu0, velocity = make_canonical(keys, np.asarray([0.84, 0.13, 0.59]), np.asarray([4.0, 3.0, 2.0]), np.asarray([0.1, 0.08, 0.06]), 17)
    return keys, mu0, velocity


def test_m2_ou_o1_small_data_is_centered_and_delta_aligned() -> None:
    keys, mu0, velocity = _canonical()
    train, deviations = make_ou_training_set(
        "C2", keys, mu0, velocity, OU_BETA, OU_NOISE_STD, n_embryos=3, n_frames=20, seed=19
    )
    for state in train.frames:
        np.testing.assert_allclose(state.pos.mean(axis=0), 0.0, atol=1e-9)
        np.testing.assert_allclose(state.pos, state.pos - state.pos.mean(axis=0), atol=0.0)
    for row, (frame_idx, cell_idx) in enumerate(zip(train.migration.frame_idx, train.migration.cell_idx, strict=True)):
        state = train.frames[int(frame_idx)]
        next_state = train.frames[int(frame_idx) + 1]
        assert next_state.embryo == state.embryo
        np.testing.assert_allclose(train.migration.delta[row], next_state.pos[int(cell_idx)] - state.pos[int(cell_idx)])
        k = int(state.frame)
        mu = canonical_at(mu0, velocity, k)
        mu -= mu.mean(axis=0)
        np.testing.assert_allclose(deviations[int(state.embryo[-2:]), k, int(cell_idx)], state.pos[int(cell_idx)] - mu[int(cell_idx)])
    _assert_is_moving_consistent(train)


def test_m2_ou_o1_large_data_recovers_beta() -> None:
    keys, mu0, velocity = _canonical()
    train, deviations = make_ou_training_set(
        "B2", keys, mu0, velocity, OU_BETA, OU_NOISE_STD, n_embryos=13, n_frames=145, seed=23
    )
    x = deviations[:, :-1].reshape((-1, len(keys), 3))
    y = (deviations[:, 1:] - deviations[:, :-1]).reshape((-1, len(keys), 3))
    for axis, beta in enumerate(OU_BETA):
        slope = float(np.dot(x[..., axis].ravel(), y[..., axis].ravel()) / np.dot(x[..., axis].ravel(), x[..., axis].ravel()))
        assert slope == pytest.approx(float(beta), rel=0.20)
    assert len(train.frames) == 13 * 145


def test_m2_ou_o2_keys_features_and_canonical_r2() -> None:
    keys = synthetic_keys(7)
    assert len(keys) == 128
    assert len(set(keys)) == 128
    attrs = CellAttrs(keys, np.zeros(128, dtype=np.int64), np.zeros(128), np.ones(128, dtype=bool))
    state = FrameState("syn00", 0, 0.0, attrs, np.arange(128 * 3, dtype=np.float64).reshape(128, 3))
    for group in ("B2", "C2"):
        features = encode_frame(state, group, np.asarray([25.0, 17.0, 15.0]))
        assert features.b2_letters is not None
        assert np.any(features.b2_letters >= 0)

    for r2, expected in ((1.0, (0.999, 1.001)), (0.5, (0.4, 0.6))):
        mu0, velocity = make_canonical(keys, np.full(3, r2), np.ones(3), np.ones(3), 29)
        root = np.zeros((128, 1 + 10 + 6 * 7), dtype=np.float64)
        for i, key in enumerate(keys):
            root[i, 0] = 1.0
            root[i, 1 + 0] = 1.0
            for depth, letter in enumerate(key[2:]):
                root[i, 1 + 10 + depth * 6 + (0 if letter == "a" else 1)] = 1.0
        fitted = root @ np.linalg.lstsq(root, mu0, rcond=None)[0]
        r2_axis = 1.0 - np.sum((mu0 - fitted) ** 2, axis=0) / np.sum((mu0 - mu0.mean(axis=0)) ** 2, axis=0)
        assert np.all((r2_axis > expected[0]) & (r2_axis < expected[1]))
        np.testing.assert_allclose(velocity.mean(axis=0), 0.0, atol=1e-12)


def _candidate(group: str, target: str, sigma: float, ratios: list[float], score: float | None = None) -> dict:
    result = {"group": group, "target": target, "sigma_aug_mig_um": sigma, "ratios": ratios}
    if score is not None:
        result["score"] = score
    return result


@pytest.mark.parametrize(
    ("results", "selected", "stop_reasons", "notes"),
    [
        (
            [_candidate("B2", "clean", 0.5, [1.0, 1.3, 0.9], 0.2), _candidate("B2", "noisy_current", 0.15, [0.95, 1.05, 1.0], 0.05), _candidate("B2", "noisy_current", 0.25, [0.97, 1.04, 1.0], 0.02), _candidate("B2", "noisy_current", 0.5, [0.8, 0.9, 1.0], 0.1)],
            0.25,
            [],
            [],
        ),
        (
            [_candidate("B2", "clean", 0.5, [1.0, 1.3, 0.9], 0.2), _candidate("B2", "noisy_current", 0.15, [1.0, 1.0, 1.0], 0.05), _candidate("B2", "noisy_current", 0.25, [1.0, 1.0, 1.0], 0.05)],
            0.15,
            [],
            ["boundary_best_lower"],
        ),
        (
            [_candidate("C2", "clean", 0.5, [1.0, 1.3, 0.9], 0.2), _candidate("C2", "noisy_current", 0.15, [0.69, 0.71, 1.0], 0.05), _candidate("C2", "noisy_current", 0.25, [0.8, 0.9, 1.0], 0.1), _candidate("C2", "noisy_current", 0.5, [0.85, 0.9, 1.0], 0.12)],
            0.15,
            ["best_out_of_range"],
            ["boundary_best_lower"],
        ),
        (
            [_candidate("C2", "clean", 0.5, [1.0, 1.1, 1.25], 0.2), _candidate("C2", "noisy_current", 0.15, [1.0, 1.0, 1.0], 0.05), _candidate("C2", "noisy_current", 0.25, [1.0, 1.0, 1.0], 0.06), _candidate("C2", "noisy_current", 0.5, [1.0, 1.0, 1.0], 0.07)],
            0.15,
            ["clean_not_reproduced"],
            ["boundary_best_lower"],
        ),
        (
            [_candidate("C2", "clean", 0.5, [1.0, 1.3, 0.9], 0.05), _candidate("C2", "noisy_current", 0.15, [1.0, 1.0, 1.0], 0.05), _candidate("C2", "noisy_current", 0.25, [1.0, 1.0, 1.0], 0.06), _candidate("C2", "noisy_current", 0.5, [1.0, 1.0, 1.0], 0.07)],
            0.15,
            ["noisy_not_better"],
            ["boundary_best_lower"],
        ),
        (
            [_candidate("C2", "clean", 0.5, [1.0, 1.3, 0.9], 0.2), _candidate("C2", "noisy_current", 0.15, [1.1, 1.1, 1.1], 0.3), _candidate("C2", "noisy_current", 0.25, [1.1, 1.1, 1.1], 0.25), _candidate("C2", "noisy_current", 0.5, [1.0, 1.0, 1.0], 0.05)],
            0.5,
            ["boundary_best_upper"],
            [],
        ),
    ],
)
def test_m2_ou_o3_selection_rules(results, selected, stop_reasons, notes) -> None:
    module = _load_ou_script()
    result = module.select_sigma_aug(results)
    assert result["selected"] == selected
    assert result["stop_reasons"] == stop_reasons
    assert result["notes"] == notes


def test_m2_ou_o9_estimate_uses_i0_only(monkeypatch) -> None:
    module = _load_ou_script()
    keys = ("AB", "ABa", "ABp")
    attrs = CellAttrs(keys, np.zeros(3, dtype=np.int64), np.zeros(3), np.ones(3, dtype=bool))
    positions = {
        "I0a": np.asarray([[0.0, 0.0, 0.0], [1.0, 2.0, 3.0], [-1.0, -2.0, -3.0]]),
        "I0b": np.asarray([[0.0, 0.0, 0.0], [3.0, 1.0, 2.0], [-3.0, -1.0, -2.0]]),
        "I0c": np.asarray([[0.0, 0.0, 0.0], [5.0, 4.0, 1.0], [-5.0, -4.0, -1.0]]),
    }
    ref_grids = [round(t / 1.39) for t in module.T_REF]
    frames = []
    frame_idx = []
    cell_idx = []
    deltas = []
    for embryo, position in positions.items():
        for frame_no, grid in enumerate(ref_grids):
            frames.append(FrameState(embryo, frame_no, float(grid) * 1.39, attrs, position))
            frame_idx.extend([len(frames) - 1] * 3)
            cell_idx.extend(range(3))
            deltas.extend([[0.0, 0.0, 0.0], [1.0, 2.0, 3.0], [-1.0, -2.0, -3.0]])
    frame_idx = np.asarray(frame_idx, dtype=np.int64)
    cell_idx = np.asarray(cell_idx, dtype=np.int64)
    delta = np.asarray(deltas, dtype=np.float64)
    tables = SimpleNamespace(mode="B2")
    train = TrainingSet(
        "B2", "centered", tuple(positions), tuple(frames),
        SimpleNamespace(frame_idx=frame_idx, cell_idx=cell_idx, delta=delta),
        SimpleNamespace(frame_idx=np.empty(0, dtype=np.int64), mother_idx=np.empty(0, dtype=np.int64), d_first=np.empty((0, 3)), d_second=np.empty((0, 3))),
        np.asarray([25.0, 17.0, 15.0]), np.ones(3),
    )
    monkeypatch.setattr(module, "_inner_train_v0_embryos", lambda data: (list(positions), ["V0"]))
    monkeypatch.setattr(module, "build_unit_train_tables", lambda *args: (tables, None))
    monkeypatch.setattr(module, "build_training_set", lambda *args: train)
    data = SimpleNamespace(
        traj_df=None,
        cells_df=None,
        events_df=None,
        seeds={"b1_anonymization_base": 1},
        envelopes_by_embryo={embryo: {} for embryo in positions},
    )
    result = module.estimate_canonical_structure(data)
    assert result["train_embryos"] == sorted(positions)
    assert result["v0_embryos"] == ["V0"]
    assert len(result["reference_times"]) == 3

    monkeypatch.setattr(module, "_inner_train_v0_embryos", lambda data: (["I0a", "V0"], ["V0"]))
    with pytest.raises(AssertionError, match="I_0 and V_0"):
        module.estimate_canonical_structure(data)


def _small_known_anchor_run(module, output_dir: Path) -> dict:
    return module.run_precheck(
        None,
        output_dir,
        max_workers=1,
        anchor="known",
        combos=[("B2", "clean", 0.5)],
        overrides={"train_embryos": 2, "train_frames": 5, "roll_embryos": 2, "roll_steps": 2, "epochs": 1, "probe_cells": 8, "probe_z": 8},
    )


def test_m2_ou_o10_known_anchor_skips_real_data_and_uses_zero_anchor(monkeypatch, tmp_path) -> None:
    module = _load_ou_script()

    def fail(*args, **kwargs):
        raise AssertionError("known anchor must not access real-data helpers")

    monkeypatch.setattr(module, "load_harness_data", fail)
    monkeypatch.setattr(module, "estimate_canonical_structure", fail)
    payload = _small_known_anchor_run(module, tmp_path)

    assert payload["constants"]["anchor"] == "known"
    assert not (tmp_path / "canonical_structure.json").exists()
    combo_paths = list(tmp_path.glob("combo_*.json"))
    assert len(combo_paths) == 1
    combo = json.loads(combo_paths[0].read_text(encoding="utf-8"))
    np.testing.assert_allclose(combo["params"]["r2"], np.ones(3))
    np.testing.assert_allclose(combo["params"]["scale"], np.zeros(3))
    np.testing.assert_allclose(combo["params"]["sigma_v"], np.zeros(3))


def test_m2_ou_o11_combo_json_records_commit_anchor_and_constants(tmp_path) -> None:
    module = _load_ou_script()
    _small_known_anchor_run(module, tmp_path)
    combo_paths = list(tmp_path.glob("combo_*.json"))
    assert len(combo_paths) == 1
    combo = json.loads(combo_paths[0].read_text(encoding="utf-8"))
    assert combo["commit"] == module.get_git_info(Path.cwd())["commit"]
    assert combo["anchor"] == "known"
    params = combo["params"]
    assert params["group"] == "B2"
    assert params["target"] == "clean"
    assert params["sigma"] == pytest.approx(0.5)
    expected = {
        "n_letters": module.N_LETTERS,
        "train_embryos": 2,
        "train_frames": 5,
        "roll_embryos": 2,
        "roll_steps": 2,
        "canon_seed": module.CANON_SEED,
        "train_seed": module.TRAIN_SEED,
        "roll_seed": module.ROLL_SEED,
        "fit_seed": module.FIT_SEED,
        "hidden": module.HIDDEN,
        "epochs": 1,
        "candidate_sigmas": list(module.CANDIDATE_SIGMAS),
    }
    for key, value in expected.items():
        assert params[key] == value
    np.testing.assert_allclose(params["beta"], module.OU_BETA)
    np.testing.assert_allclose(params["noise_std"], module.OU_NOISE_STD)
    np.testing.assert_allclose(params["envelope_axes"], module.SYN_ENVELOPE_AXES)


def test_m2_ou_o12_slope_ratios_use_their_declared_denominators() -> None:
    module = _load_ou_script()
    result = {
        "response_slope": {
            "measured": [0.1, -0.2, 0.3],
            "formula": [0.5, 0.4, -0.6],
        }
    }
    module.add_slope_ratios(result)
    np.testing.assert_allclose(result["slope_ratio_to_beta"], np.asarray([0.1, -0.2, 0.3]) / module.OU_BETA)
    np.testing.assert_allclose(result["slope_ratio_to_formula"], np.asarray([0.1, -0.2, 0.3]) / np.asarray([0.5, 0.4, -0.6]))


def test_m2_ou_O13_spatial_kernel_and_correlated_noise() -> None:
    rng = np.random.default_rng(20261231)
    base = rng.normal(size=(20, 3))
    velocity = rng.normal(scale=0.15, size=(20, 3))
    mu_cen_frames = []
    for frame_no in range(6):
        mu = base + frame_no * velocity
        mu_cen_frames.append(mu - mu.mean(axis=0, keepdims=True))
    beta = np.asarray([-0.08, -0.12, -0.04])
    length = 7.3
    distances = [
        np.linalg.norm(frame[:, None, :] - frame[None, :, :], axis=2)
        for frame in mu_cen_frames
    ]
    neighbors = []
    for distance in distances:
        distance = distance.copy()
        np.fill_diagonal(distance, np.inf)
        neighbors.append(np.argpartition(distance, 6, axis=1)[:, :6])
    sigma0 = np.exp(-distances[0] / length)
    np.fill_diagonal(sigma0, 1.0)
    sigma = np.repeat(sigma0[None, :, :], 3, axis=0)
    manual_scores = [[] for _ in range(3)]
    for frame_no in range(6):
        if frame_no > 0:
            kernel = np.exp(-distances[frame_no] / length)
            np.fill_diagonal(kernel, 1.0)
            sigma = (1.0 + beta)[:, None, None] ** 2 * sigma + (1.0 - (1.0 + beta) ** 2)[:, None, None] * kernel
        covariance = []
        for axis in range(3):
            covariance.append(sigma[axis] - sigma[axis].mean(axis=1, keepdims=True) - sigma[axis].mean(axis=0, keepdims=True) + sigma[axis].mean())
        covariance = np.asarray(covariance)
        diagonal = np.diagonal(covariance, axis1=1, axis2=2)
        correlation = covariance / np.sqrt(diagonal[:, :, None] * diagonal[:, None, :])
        for axis in range(3):
            manual_scores[axis].append(float(np.mean(correlation[axis][np.arange(20)[:, None], neighbors[frame_no]])))
    np.testing.assert_allclose(kernel_nn_score(mu_cen_frames, length, beta, range(6)), np.mean(manual_scores, axis=1), atol=1e-6)
    with pytest.raises(ValueError, match="outside kernel score range"):
        calibrate_kernel_length(mu_cen_frames, beta, range(6), target=0.99)

    keys = synthetic_keys(7)
    mu0, velocity = make_canonical(keys, np.asarray([0.84, 0.13, 0.59]), np.asarray([4.0, 3.0, 2.0]), np.asarray([0.1, 0.08, 0.06]), 20261201)
    mu_cen_frames = []
    for frame_no in range(145):
        mu = canonical_at(mu0, velocity, frame_no)
        mu_cen_frames.append(mu - mu.mean(axis=0, keepdims=True))
    length = calibrate_kernel_length(mu_cen_frames, D2_BETA, range(72, 145))
    assert length == pytest.approx(21.846, abs=0.05)
    theoretical = kernel_nn_score(mu_cen_frames, length, D2_BETA, range(72, 145))
    assert float(np.mean(theoretical)) == pytest.approx(0.5, abs=0.002)
    np.testing.assert_allclose(theoretical, [0.515, 0.541, 0.444], atol=0.002)
    train, deviations = make_ou_training_set(
        "C2", keys, mu0, velocity, D2_BETA, D2_NOISE_STD, 13, 145, 20261202,
        kernel_length_um=length,
    )
    assert abs(length) > 0.0
    assert all(np.allclose(state.pos.mean(axis=0), 0.0, atol=1e-9) for state in train.frames)
    by_frame = {(state.embryo, state.frame): state for state in train.frames}
    for row, (frame_idx, cell_idx) in enumerate(zip(train.migration.frame_idx, train.migration.cell_idx, strict=True)):
        state = train.frames[int(frame_idx)]
        next_state = by_frame[(state.embryo, state.frame + 1)]
        np.testing.assert_array_equal(train.migration.delta[row], next_state.pos[int(cell_idx)] - state.pos[int(cell_idx)])

    left_blocks = [[] for _ in range(3)]
    right_blocks = [[] for _ in range(3)]
    for frame_no in range(72, 145):
        mu = canonical_at(mu0, velocity, frame_no)
        mu -= mu.mean(axis=0, keepdims=True)
        distances = np.linalg.norm(mu[:, None, :] - mu[None, :, :], axis=2)
        np.fill_diagonal(distances, np.inf)
        neighbors = np.argpartition(distances, 6, axis=1)[:, :6]
        for axis in range(3):
            left_blocks[axis].append(np.repeat(deviations[:, frame_no, :, axis][:, :, None], 6, axis=2).reshape(-1))
            right_blocks[axis].append(deviations[:, frame_no, neighbors, axis].reshape(-1))
    measured = [float(np.corrcoef(np.concatenate(left), np.concatenate(right))[0, 1]) for left, right in zip(left_blocks, right_blocks, strict=True)]
    assert np.all((np.asarray(measured) >= 0.4) & (np.asarray(measured) <= 0.6)), measured


def test_m2_ou_O14_synthetic_anchor_tables_are_full_and_loo_means() -> None:
    keys = synthetic_keys(2)
    mu0 = np.arange(len(keys) * 3, dtype=np.float64).reshape(len(keys), 3)
    mu0 -= mu0.mean(axis=0, keepdims=True)
    velocity = np.zeros_like(mu0)
    train, _ = make_ou_training_set("B2", keys, mu0, velocity, OU_BETA, OU_NOISE_STD, 3, 4, 20261203)
    full, loo = synthetic_anchor_tables(train)
    for frame in range(4):
        states = [state for state in train.frames if state.frame == frame]
        expected_full = np.mean(np.stack([state.pos for state in states]), axis=0)
        got_full, _ = full.raw(states[0])
        np.testing.assert_array_equal(got_full, expected_full)
        for embryo in train.embryos:
            state = next(state for state in states if state.embryo == embryo)
            expected_loo = np.mean(np.stack([other.pos for other in states if other.embryo != embryo]), axis=0)
            got_loo, _ = loo[embryo].raw(state)
            np.testing.assert_array_equal(got_loo, expected_loo)


def test_m2_ou_O15_deviation_combo_reports_declared_beta_and_true_rollout(tmp_path) -> None:
    module = _load_ou_script()
    payload = module.run_precheck(
        None, tmp_path, max_workers=1, anchor="known", model="deviation", noise="iid", beta_set="window",
        combos=[("C2", "clean", 0.5)],
        overrides={"n_letters": 2, "hidden": 8, "train_embryos": 2, "train_frames": 5, "roll_embryos": 2, "roll_steps": 2, "epochs": 1, "probe_cells": 8, "probe_z": 8},
    )
    combo = json.loads((tmp_path / "combo_C2_clean_0p5_deviation_iid_window.json").read_text())
    np.testing.assert_allclose(combo["params"]["beta"], D2_BETA)
    assert combo["params"]["model"] == "deviation"
    np.testing.assert_allclose(combo["slope_ratio_to_beta"], np.asarray(combo["response_slope"]["measured"]) / D2_BETA)
    np.testing.assert_array_equal(combo["s_roll"], combo["s_roll_true_mu"])
    assert combo["s_roll_inference_anchor"] is not None
    assert not np.allclose(combo["s_roll_true_mu"], combo["s_roll_inference_anchor"])
    assert payload["constants"]["model"] == "deviation"


def test_m2_ou_O18_deviation_stop_boundaries_and_nonfinite() -> None:
    module = _load_ou_script()

    def result(ratios=(0.8, 1.25, 1.0), stationary=(1.0, 1.15, 1.0), slope=(0.5, 1.4, 1.0)):
        return {
            "ratios": list(ratios),
            "roll_std_by_step": {"100": [1.0, 1.0, 1.0], "140": list(stationary)},
            "slope_ratio_to_beta": list(slope),
        }

    assert module.d_precheck_decision(result())["stop"] is False
    assert module.d_precheck_decision(result(ratios=(0.8, 1.25, 1.0)))["stop"] is False
    assert module.d_precheck_decision(result(ratios=(0.8 - 1e-9, 1.0, 1.0)))["stop"] is True
    assert module.d_precheck_decision(result(ratios=(1.25 + 1e-9, 1.0, 1.0)))["stop"] is True
    assert module.d_precheck_decision(result(stationary=(1.0, 1.15, 1.0)))["stop"] is False
    assert module.d_precheck_decision(result(stationary=(1.0, 1.15 + 1e-9, 1.0)))["stop"] is True
    assert module.d_precheck_decision(result(slope=(0.5, 1.4, 1.0)))["stop"] is False
    assert module.d_precheck_decision(result(slope=(0.5 - 1e-9, 1.0, 1.0)))["stop"] is True
    assert module.d_precheck_decision(result(slope=(1.4 + 1e-9, 1.0, 1.0)))["stop"] is True
    for field in ("ratios", "slope_ratio_to_beta"):
        for bad_value in (np.nan, np.inf, -np.inf):
            bad = result()
            bad[field][0] = bad_value
            assert module.d_precheck_decision(bad)["stop"] is True
    for bad_value in (np.nan, np.inf, -np.inf):
        bad = result()
        bad["roll_std_by_step"]["140"][0] = bad_value
        assert module.d_precheck_decision(bad)["stop"] is True


def test_m2_ou_O16_resume_validates_commit_and_complete_params(monkeypatch, tmp_path) -> None:
    module = _load_ou_script()
    calls = []

    def fake_combo(task):
        calls.append(task)
        group, target, sigma, r2, scale, sigma_v, keys, anchor, values, commit, model, noise, beta_set, kernel = task
        return {
            "group": group,
            "target": target,
            "sigma_aug_mig_um": sigma,
            "commit": commit,
            "params": module._combo_params(group, target, sigma, r2, scale, sigma_v, anchor, values, model=model, noise=noise, beta_set=beta_set, kernel_length_um=kernel),
            "ratios": [1.0, 1.0, 1.0],
            "response_slope": {"measured": [0.0, 0.0, 0.0], "formula": [1.0, 1.0, 1.0]},
            "slope_ratio_to_beta": [0.0, 0.0, 0.0],
            "slope_ratio_to_formula": [0.0, 0.0, 0.0],
            "roll_std_by_step": {"100": [1.0, 1.0, 1.0], "140": [1.0, 1.0, 1.0]},
        }

    monkeypatch.setattr(module, "_combo_task", fake_combo)
    kwargs = dict(
        config=None, max_workers=1, anchor="known", model="deviation", noise="iid", beta_set="window",
        combos=[("B2", "clean", 0.5), ("C2", "clean", 0.5)],
    )
    module.run_precheck(None, tmp_path, **{key: value for key, value in kwargs.items() if key != "config"})
    assert len(calls) == 2
    assert {call[0] for call in calls} == {"B2", "C2"}
    calls.clear()
    module.run_precheck(None, tmp_path, **{key: value for key, value in kwargs.items() if key != "config"})
    assert calls == []

    path = tmp_path / "combo_B2_clean_0p5_deviation_iid_window.json"
    original = json.loads(path.read_text())
    for field, value in (("commit", "0000000"), ("beta", [0.0, 0.0, 0.0]), ("noise_std", [0.0, 0.0, 0.0]), ("kernel_length_um", 1.0), ("beta_set", "all_time")):
        payload = json.loads(json.dumps(original))
        if field == "commit":
            payload[field] = value
        else:
            payload["params"][field] = value
        path.write_text(json.dumps(payload), encoding="utf-8")
        calls.clear()
        module.run_precheck(None, tmp_path, **{key: value for key, value in kwargs.items() if key != "config"})
        assert len(calls) == 1
        assert calls[0][0] == "B2"


@pytest.mark.slow
def test_m2_ou_O17_position_combo_matches_golden_and_none_is_bitwise_legacy(tmp_path) -> None:
    module = _load_ou_script()
    result = module.run_precheck(
        None, tmp_path, max_workers=1, anchor="known", model="position", noise="iid", beta_set="window",
        combos=[("C2", "clean", 0.5)],
        overrides={"train_embryos": 2, "train_frames": 5, "roll_embryos": 2, "roll_steps": 2, "epochs": 1, "probe_cells": 8, "probe_z": 8},
    )
    got = json.loads((tmp_path / "combo_C2_clean_0p5.json").read_text())
    golden = json.loads((ROOT / "tests" / "fixtures" / "m2_ou_precheck_golden.json").read_text())
    got.pop("train_seconds", None)
    golden.pop("train_seconds", None)
    got.pop("commit", None)
    golden.pop("commit", None)
    legacy_pos_sha256 = golden.pop("legacy_none_pos_sha256")
    legacy_delta_sha256 = golden.pop("legacy_none_delta_sha256")
    assert got == golden
    keys, mu0, velocity = _canonical()
    first, _ = make_ou_training_set("C2", keys, mu0, velocity, OU_BETA, OU_NOISE_STD, 2, 5, 20261202, kernel_length_um=None)
    second, _ = make_ou_training_set("C2", keys, mu0, velocity, OU_BETA, OU_NOISE_STD, 2, 5, 20261202)
    for left, right in zip(first.frames, second.frames, strict=True):
        np.testing.assert_array_equal(left.pos, right.pos)
    np.testing.assert_array_equal(first.migration.delta, second.migration.delta)
    pos_sha256 = hashlib.sha256(np.ascontiguousarray(np.asarray([state.pos for state in first.frames])).tobytes()).hexdigest()
    delta_sha256 = hashlib.sha256(np.ascontiguousarray(first.migration.delta).tobytes()).hexdigest()
    assert pos_sha256 == legacy_pos_sha256
    assert delta_sha256 == legacy_delta_sha256
    assert result["constants"]["model"] == "position"
