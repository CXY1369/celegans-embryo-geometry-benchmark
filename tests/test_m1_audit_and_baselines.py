"""Unit tests for T1 sigma_loc_proxy, T2 solid ellipsoid envelope, 3D vMF, and all 6 baseline generators."""

from __future__ import annotations

import nibabel as nib
import numpy as np
import pandas as pd
import pytest

from embryo4d.audit.envelope import (
    envelope_out_of_bounds,
    envelope_signed_distance,
    fit_ellipsoid_from_segcell,
)
from embryo4d.audit.stereotypy import compute_sigma_loc_proxy
from embryo4d.baselines.ancestor import AncestorExtrapolationGenerator
from embryo4d.baselines.base import (
    SAMPLE_COLUMNS,
    build_b2_test_inputs,
    prepare_train_tables,
)
from embryo4d.baselines.l0 import L0Generator
from embryo4d.baselines.l1 import L1Generator
from embryo4d.baselines.l2 import L2Generator, a3_func, fit_vmf_3d, sample_vmf_3d
from embryo4d.baselines.reference_r import ReferenceRGenerator
from embryo4d.eval.anonymize import (
    anonymize_embryo,
    anonymize_training_tables,
    build_b1_causal_stream,
)
from embryo4d.audit.flags import flag_division_events


def test_sigma_loc_proxy_exact_recovery_and_filtering() -> None:
    """Linear drift + i.i.d. N(0, sigma^2) white noise -> 2nd diff annihilates drift and recovers sigma."""
    rng = np.random.default_rng(101)
    sigma_true = 0.25
    traj_rows = []
    cell_rows = []

    # 30 trajectories of length 40 in gen 8 (with huge outlier on first/last 2 frames & seg_lost frame)
    for idx in range(30):
        cell = f"C{idx}"
        n_f = 40
        v = rng.uniform(-2.0, 2.0, size=3)  # linear drift
        p0 = rng.uniform(-10.0, 10.0, size=3)
        noise = rng.normal(0.0, sigma_true, size=(n_f, 3))
        pts = p0[None, :] + np.arange(n_f)[:, None] * v[None, :] + noise
        # Inject massive artifacts on trimmed ends (0, 1, 38, 39) and on seg_lost frame 20
        pts[0] += 50.0
        pts[1] -= 50.0
        pts[38] += 50.0
        pts[39] -= 50.0
        pts[20] += 100.0
        for fr in range(1, n_f + 1):
            traj_rows.append(
                {
                    "embryo": "E1",
                    "cell": cell,
                    "frame": fr,
                    "t_min": float(fr),
                    "ap": pts[fr - 1, 0],
                    "lr": pts[fr - 1, 1],
                    "dv": pts[fr - 1, 2],
                    "seg_lost": (fr == 21),
                }
            )
        cell_rows.append({"embryo": "E1", "cell": cell, "generation": 8})

    # Short trajectory (< 8 frames) with giant noise MUST be skipped by mid-trajectory filter
    for fr in range(1, 7):
        traj_rows.append(
            {
                "embryo": "E1",
                "cell": "SHORT",
                "frame": fr,
                "t_min": float(fr),
                "ap": fr * 100.0 * ((-1) ** fr),
                "lr": 0.0,
                "dv": 0.0,
                "seg_lost": False,
            }
        )
    cell_rows.append({"embryo": "E1", "cell": "SHORT", "generation": 8})

    res = compute_sigma_loc_proxy(pd.DataFrame(traj_rows), pd.DataFrame(cell_rows))
    mid = res["primary_mid_trajectory"]
    assert mid["n_trajectories_skipped_short"] == 1
    assert mid["n_frames_dropped_seg_lost"] == 30
    steady = mid["steady_ge_gen7"]
    assert abs(steady["sigma_loc_proxy_um"] - sigma_true) < 0.015
    assert abs(steady["sigma_loc_proxy_mad_um"] - sigma_true) < 0.015


def test_solid_ellipsoid_envelope_recovery(tmp_path) -> None:
    """Voxelized uniform solid ellipsoid with semi-axes (15, 10, 6) um -> a_i = sqrt(5*lambda_i) recovers exact axes."""
    voxel_um = 0.5
    shape = (80, 60, 40)
    center_vox = np.array([40.0, 30.0, 20.0])
    semi_true = np.array([15.0, 10.0, 6.0])  # um

    ii, jj, kk = np.indices(shape, dtype=np.float64)
    dx = (ii - center_vox[0]) * voxel_um
    dy = (jj - center_vox[1]) * voxel_um
    dz = (kk - center_vox[2]) * voxel_um
    mask = (dx / semi_true[0]) ** 2 + (dy / semi_true[1]) ** 2 + (dz / semi_true[2]) ** 2 <= 1.0
    labels = mask.astype(np.int16)

    nii_path = tmp_path / "test_segCell.nii.gz"
    nib.save(nib.Nifti1Image(labels, affine=np.eye(4)), str(nii_path))

    origin_um = center_vox * voxel_um
    rot = np.eye(3, dtype=np.float64)
    fit = fit_ellipsoid_from_segcell(nii_path, rot, origin_um, voxel_um=voxel_um)

    np.testing.assert_allclose(fit["semi_axes_um"], semi_true, atol=0.2)
    np.testing.assert_allclose(fit["center_body_um"], [0.0, 0.0, 0.0], atol=1e-6)

    # Inside point, boundary outside point, signed distance check
    pts = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [16.0, 0.0, 0.0]], dtype=np.float64)
    oob = envelope_out_of_bounds(pts, {"t0": fit})
    sdist = envelope_signed_distance(pts, {"t0": fit})
    assert oob.tolist() == [False, False, True]
    assert sdist[0] == pytest.approx(fit["mean_semi_axis_um"], abs=1e-6)
    assert sdist[1] > 0.0
    assert sdist[2] < 0.0


def test_vmf_3d_fit_and_sample_exactness() -> None:
    """Exact 3D vMF sampler reproduces mean direction and theoretical A_3(kappa) concentration."""
    rng = np.random.default_rng(2026)
    mu_true = np.array([0.6, -0.48, 0.64], dtype=np.float64)
    mu_true /= np.linalg.norm(mu_true)
    kappa_true = 15.0

    samples = sample_vmf_3d(mu_true, kappa_true, rng, size=8000)
    norms = np.linalg.norm(samples, axis=1)
    np.testing.assert_allclose(norms, 1.0, atol=1e-12)

    mu_hat, kappa_hat = fit_vmf_3d(samples)
    assert float(np.dot(mu_hat, mu_true)) > 0.999
    assert abs(a3_func(kappa_hat) - a3_func(kappa_true)) < 0.01
    assert abs(kappa_hat - kappa_true) / kappa_true < 0.1


def test_all_six_generators_conform_to_interface() -> None:
    """Smoke-test all 6 generators (L0, L0_mean, L1, L2, ancestor, R) on synthetic multi-embryo dataset."""
    import importlib.util
    from pathlib import Path

    helper_path = Path(__file__).parent / "test_m1_eval_suite.py"
    spec = importlib.util.spec_from_file_location("test_m1_eval_suite_helper", helper_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _make_synthetic_embryo_with_all_division_types = mod._make_synthetic_embryo_with_all_division_types

    base_traj, base_cells, base_events = _make_synthetic_embryo_with_all_division_types()
    rng = np.random.default_rng(555)

    # Create 7 synthetic embryos (6 train + 1 test) with slight jitter
    trajs, cells_l, evs = [], [], []
    for k in range(7):
        emb = f"Emb{k:02d}"
        t_k = base_traj.copy()
        t_k["embryo"] = emb
        noise = rng.normal(0.0, 0.3, size=(len(t_k), 3))
        t_k[["ap", "lr", "dv"]] = t_k[["ap", "lr", "dv"]].to_numpy() + noise
        trajs.append(t_k)

        c_k = base_cells.copy()
        c_k["embryo"] = emb
        cells_l.append(c_k)

        pos_idx = t_k.set_index(["cell", "frame"])[["ap", "lr", "dv"]]
        e_k = base_events.copy()
        e_k["embryo"] = emb
        for idx, r in e_k.iterrows():
            mp = pos_idx.loc[(r["mother"], int(r["mother_end_frame"]))].to_numpy()
            p1 = pos_idx.loc[(r["daughter_1"], int(r["birth_frame"]))].to_numpy()
            p2 = pos_idx.loc[(r["daughter_2"], int(r["birth_frame"]))].to_numpy()
            e_k.loc[idx, ["mother_end_ap", "mother_end_lr", "mother_end_dv"]] = mp
            e_k.loc[idx, ["d1_birth_ap", "d1_birth_lr", "d1_birth_dv"]] = p1
            e_k.loc[idx, ["d2_birth_ap", "d2_birth_lr", "d2_birth_dv"]] = p2
        evs.append(e_k)

    traj_all = pd.concat(trajs, ignore_index=True)
    cells_all = pd.concat(cells_l, ignore_index=True)
    ev_all = pd.concat(evs, ignore_index=True)

    train_embs = [f"Emb{k:02d}" for k in range(1, 7)]
    test_emb = "Emb00"
    et = traj_all[traj_all["embryo"] == test_emb]
    ec = cells_all[cells_all["embryo"] == test_emb]
    ee = ev_all[ev_all["embryo"] == test_emb]
    eval_frames = [(10, 8, 7 * 1.39), (20, 15, 14 * 1.39), (30, 22, 21 * 1.39)]

    train_b2 = prepare_train_tables(traj_all, cells_all, ev_all, train_embs, frame="centered", mode="B2")
    b2_test = build_b2_test_inputs(test_emb, et, ec, ee, eval_frames, frame="centered")

    # L0, L0_mean, L2
    for gen in (L0Generator(False), L0Generator(True), L2Generator()):
        gen.fit(train_b2, {}, mode="B2", frame="centered")
        out1 = gen.sample(b2_test, M=4, seeds=[1, 2, 3, 4])
        out2 = gen.sample(b2_test, M=4, seeds=[1, 2, 3, 4])
        assert list(out1.columns) == list(SAMPLE_COLUMNS)
        assert not out1[["ap", "lr", "dv"]].isna().any().any()
        pd.testing.assert_frame_equal(out1, out2)
        if gen.name == "L0_mean":
            s0 = out1[out1["sample_id"] == 0][["ap", "lr", "dv"]].to_numpy()
            s1 = out1[out1["sample_id"] == 1][["ap", "lr", "dv"]].to_numpy()
            np.testing.assert_allclose(s0, s1)

    # R (M == len(train_embs) == 6, no duplication)
    gen_r = ReferenceRGenerator()
    gen_r.fit(train_b2, {}, mode="B2", frame="centered")
    out_r = gen_r.sample(b2_test, M=6, seeds=[0] * 6)
    assert list(out_r.columns) == list(SAMPLE_COLUMNS)
    assert out_r["sample_id"].nunique() == 6
    with pytest.raises(ValueError):
        gen_r.sample(b2_test, M=12, seeds=[0] * 12)  # refuses duplication!

    # Ancestor extrapolation with holdout branch MS -> {MSa, MSp}
    train_ho = prepare_train_tables(
        traj_all, cells_all, ev_all, train_embs, frame="centered", mode="B2", drop_descendants={"MSa", "MSp"}
    )
    gen_anc = AncestorExtrapolationGenerator()
    gen_anc.fit(train_ho, {}, mode="B2", frame="centered")
    out_anc = gen_anc.sample(b2_test, M=4, seeds=[10, 11, 12, 13])
    assert list(out_anc.columns) == list(SAMPLE_COLUMNS)
    assert not out_anc[["ap", "lr", "dv"]].isna().any().any()
    assert {"MSa", "MSp"}.issubset(set(out_anc["cell_key"].unique()))

    # L1 (B1 mode with causal reveal)
    b1_t, b1_c, b1_e, _ = anonymize_training_tables(train_b2.trajectories, train_b2.cells, train_b2.events, base_seed=99)
    b1_e = flag_division_events(b1_e, train_b2.last_frames, last_n_frames=2)
    train_b1 = prepare_train_tables(b1_t, b1_c, b1_e, train_embs, frame="fixed", mode="B1")
    anon_test = anonymize_embryo(test_emb, ee, base_seed=99)
    b1_t0_state, b1_t0_generations, b1_events = build_b1_causal_stream(
        test_emb, et, ec, ee, eval_frames, anon_test, frame="centered"
    )
    gen_l1 = L1Generator(k=4)
    gen_l1.fit(train_b1, {}, mode="B1", frame="centered")
    handler = gen_l1.start_b1(b1_t0_state, b1_t0_generations, M=4, seeds=[21, 22, 23, 24])
    out_parts = [out for ev in b1_events if (out := handler.on_event(ev)) is not None]
    out_l1 = pd.concat(out_parts, ignore_index=True)
    assert list(out_l1.columns) == list(SAMPLE_COLUMNS)
    assert not out_l1[["ap", "lr", "dv"]].isna().any().any()


def test_l1_fast_interp_and_topk_exact_equivalence() -> None:
    """Fast vectorized L1 helpers match np.interp and mergesort argsort bit-for-bit."""
    rng = np.random.default_rng(777)

    # 1. _eval_interphase_pos vs 3x np.interp (including duplicate rel_t[0]==rel_t[1]==0.0 and boundaries)
    rel_t = np.array([0.0, 0.0, 1.39, 2.78, 5.56, 8.34], dtype=np.float64)
    rel_d = np.vstack((np.zeros((2, 3)), rng.normal(0.0, 3.0, size=(4, 3))))
    bpos = np.array([1.2, -3.4, 5.6], dtype=np.float64)
    for t_now in (-1.0, 0.0, 0.5, 1.39, 2.0, 4.17, 8.34, 15.0):
        got = L1Generator._eval_interphase_pos(bpos, 10.0, rel_t, rel_d, 10.0 + t_now)
        tau = max(0.0, t_now)
        exp = bpos + np.array([np.interp(tau, rel_t, rel_d[:, ax]) for ax in range(3)], dtype=np.float64)
        np.testing.assert_allclose(got, exp, atol=1e-13, rtol=0.0)

    # 2. _top_k_stable_indices vs np.argsort(..., kind='mergesort')[:k] including exact ties at boundary
    for dists in (
        rng.uniform(0.0, 10.0, size=500),
        np.array([2.0, 1.0, 2.0, 0.5, 2.0, 2.0, 3.0, 1.0, 2.0, 0.5, 2.0], dtype=np.float64),
    ):
        for k_eff in (1, 3, 5, 10, len(dists)):
            got = L1Generator._top_k_stable_indices(dists, k_eff)
            exp = np.argsort(dists, kind="mergesort")[:k_eff]
            np.testing.assert_array_equal(got, exp)


def test_calibrate_db_vectorized_matches_bruteforce() -> None:
    """Vectorized sorted TP/FP calibration matches naive set-comprehension sweep bit-for-bit."""
    from embryo4d.eval.constants import DB_GRID_UM
    from embryo4d.eval.metrics import calibrate_db_for_fold, contact_f1_jaccard

    rng = np.random.default_rng(123)
    stage_cache = {}
    embs = ["E1", "E2", "E3"]
    stages = (10, 50, 120)
    bins = {10: "<16", 50: "16-64", 120: "64-180"}
    for emb in embs:
        for s in stages:
            veval_lens = {(f"c{i}", f"c{j}"): float(rng.uniform(2.0, 15.0)) for i in range(12) for j in range(i + 1, 12)}
            ref_edges = {e for e, d in veval_lens.items() if d < 6.5 or (d < 8.5 and rng.random() < 0.3)}
            tp_d = np.asarray(sorted(d for e, d in veval_lens.items() if e in ref_edges), dtype=np.float64)
            fp_d = np.asarray(sorted(d for e, d in veval_lens.items() if e not in ref_edges), dtype=np.float64)
            stage_cache[(emb, s)] = {
                "cell_bin": bins[s],
                "true_delaunay_veval_edge_lengths": veval_lens,
                "ref_edges_by_thr": {1.0: ref_edges},
                "sorted_tp_fp_by_thr": {1.0: (tp_d, fp_d, len(ref_edges))},
            }

    fast = calibrate_db_for_fold(embs, stage_cache, threshold_um2=1.0, stages=stages, db_grid=DB_GRID_UM)
    for b_name in ("<16", "16-64", "64-180"):
        entries = [stage_cache[(e, s)] for e in embs for s in stages if stage_cache[(e, s)]["cell_bin"] == b_name]
        best_f1, best_d = -1.0, float(DB_GRID_UM[0])
        for d in DB_GRID_UM:
            f1s = [
                contact_f1_jaccard({e for e, dist in ent["true_delaunay_veval_edge_lengths"].items() if dist <= d}, ent["ref_edges_by_thr"][1.0])[0]
                for ent in entries
            ]
            m = float(np.mean(f1s))
            if m > best_f1 + 1e-12:
                best_f1, best_d = m, float(d)
        assert fast["db_by_bin"][b_name] == pytest.approx(best_d, abs=1e-12)
        assert fast["train_mean_f1_by_bin"][b_name] == pytest.approx(best_f1, abs=1e-12)


def test_reference_r_no_self_leakage_across_all_17_folds() -> None:
    """v1.0.1 mandatory test: test embryo NEVER appears in its own R sources, and R's 16 sources
    are EXACTLY the other 16 embryos; accidental leakage raises ValueError."""
    import importlib.util
    from pathlib import Path
    from embryo4d.eval.constants import build_loocv_folds

    helper_path = Path(__file__).parent / "test_m1_eval_suite.py"
    spec = importlib.util.spec_from_file_location("test_m1_eval_suite_helper_r", helper_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    base_traj, base_cells, base_events = mod._make_synthetic_embryo_with_all_division_types()

    all_17 = [f"Sample{k:02d}" for k in range(4, 21)]
    trajs, cells_l, evs = [], [], []
    for idx, emb in enumerate(all_17):
        t_k = base_traj.copy()
        t_k["embryo"] = emb
        # Give each embryo a distinct constant AP shift so sources are uniquely identifiable!
        t_k["ap"] = t_k["ap"] + float(idx) * 0.1
        trajs.append(t_k)
        c_k = base_cells.copy()
        c_k["embryo"] = emb
        cells_l.append(c_k)
        e_k = base_events.copy()
        e_k["embryo"] = emb
        evs.append(e_k)

    traj_all = pd.concat(trajs, ignore_index=True)
    cells_all = pd.concat(cells_l, ignore_index=True)
    ev_all = pd.concat(evs, ignore_index=True)

    folds = build_loocv_folds(all_17)
    assert len(folds) == 17
    eval_frames = [(10, 8, 7 * 1.39)]

    for fold in folds:
        test_e = fold["test_embryo"]
        train_es = fold["train_embryos"]
        assert test_e not in train_es
        assert len(train_es) == 16
        assert set(train_es) == set(all_17) - {test_e}

        train_b2 = prepare_train_tables(traj_all, cells_all, ev_all, train_es, frame="centered", mode="B2")
        gen_r = ReferenceRGenerator()
        gen_r.fit(train_b2, {}, mode="B2", frame="centered")

        assert test_e not in gen_r.train_embryos
        assert len(gen_r.train_embryos) == 16
        assert set(gen_r.train_embryos) == set(all_17) - {test_e}
        assert set(gen_r.source_trajs.keys()) == set(all_17) - {test_e}

        # Smoke-verify sampling on first and last fold
        if fold["fold_id"] in (0, 16):
            et = traj_all[traj_all["embryo"] == test_e]
            ec = cells_all[cells_all["embryo"] == test_e]
            ee = ev_all[ev_all["embryo"] == test_e]
            b2_test = build_b2_test_inputs(test_e, et, ec, ee, eval_frames, frame="centered")
            out = gen_r.sample(b2_test, M=16, seeds=[0] * 16)
            assert out["sample_id"].nunique() == 16

    # Verify explicit runtime leakage guard rejects a train table containing the test embryo
    leaked_train = prepare_train_tables(traj_all, cells_all, ev_all, all_17[:16], frame="centered", mode="B2")
    gen_leak = ReferenceRGenerator()
    gen_leak.fit(leaked_train, {}, mode="B2", frame="centered")
    e0 = all_17[0]
    b2_e0 = build_b2_test_inputs(
        e0,
        traj_all[traj_all["embryo"] == e0],
        cells_all[cells_all["embryo"] == e0],
        ev_all[ev_all["embryo"] == e0],
        eval_frames,
        frame="centered",
    )
    with pytest.raises(ValueError, match="Data leakage"):
        gen_leak.sample(b2_e0, M=16, seeds=[0] * 16)


def test_feasibility_check_1_v101_logic() -> None:
    """Verify v1.0.1 Check 1 splitting into 1a, 1b-i (centered [0.95, 1.10], fixed report-only),
    and 1b-ii (both centered and fixed [0.85, 1.10])."""
    from embryo4d.eval.runner import evaluate_feasibility_checks_v101

    def _make_stub(
        p_l0: float = 1e-5,
        raw_c_min: float = 0.96,
        raw_f_min: float = 0.92,
        r_c_min: float = 0.89,
        r_f_min: float = 0.87,
    ) -> dict:
        res_by_frame = {
            "centered": {
                "P1": {
                    "L0": {
                        "delta_vs_R_ci": {"mean": 0.03},
                        "delta_vs_R_wilcoxon_by_delta": {"0.25": {"p_value": p_l0}},
                    },
                    "R": {"stage_median_rmse_over_rs": {10: r_c_min, 100: 1.02}},
                },
                "P2": {
                    "R": {
                        "diff_vs_ancestor_ci": {"mean": -1.5},
                        "wilcoxon_less_vs_ancestor": {"p_value": 1e-5},
                        "cohen_d_vs_ancestor": 5.0,
                    }
                },
                "P3": {
                    "R": {
                        "local_wilcoxon_less_vs_L0": {"p_value": 1e-5},
                        "full_wilcoxon_less_vs_L0": {"p_value": 1e-5},
                        "local_diff_vs_L0_ci": {"mean": -0.04},
                        "local_cohen_d_vs_L0": 2.5,
                        "full_cohen_d_vs_L0": 2.5,
                    },
                    "L0_mean": {
                        "local_diff_vs_L0_ci": {"mean": 0.17},
                        "local_wilcoxon_greater_vs_L0": {"p_value": 1e-5},
                        "full_wilcoxon_greater_vs_L0": {"p_value": 1e-5},
                    },
                },
                "P4": {
                    "R": {
                        "1.0": {
                            "f1_wilcoxon_greater_vs_L0": {"p_value": 1e-5},
                            "f1_diff_vs_L0_ci": {"mean": 0.055},
                        }
                    }
                },
            },
            "fixed": {
                "P1": {"R": {"stage_median_rmse_over_rs": {10: r_f_min, 100: 1.03}}},
            },
        }
        raw_loo = {
            "centered": {"min_stage_median": raw_c_min, "max_stage_median": 1.06},
            "fixed": {"min_stage_median": raw_f_min, "max_stage_median": 1.05},
        }
        p4_ora = {"E1": {"1.0": {"oracle_f1_macro": 0.87}}}
        return evaluate_feasibility_checks_v101(res_by_frame, p4_ora, raw_loo, ["E1"])

    # Baseline valid case: fixed raw_LOO < 0.95 (report-only) STILL PASSES; phase R >= 0.85 PASSES
    ok = _make_stub(raw_c_min=0.9566, raw_f_min=0.9435, r_c_min=0.8899, r_f_min=0.8690)
    assert ok["check_1_p1_baseline_and_R_sanity"]["passed"] is True
    assert ok["all_5_passed"] is True

    # 1b-i fails if centered raw_LOO < 0.95
    bad_1bi = _make_stub(raw_c_min=0.949)
    assert bad_1bi["check_1_p1_baseline_and_R_sanity"]["check_1b_i_raw_loo_centered_passed"] is False
    assert bad_1bi["check_1_p1_baseline_and_R_sanity"]["passed"] is False

    # 1b-ii fails if EITHER centered OR fixed phase R < 0.85
    bad_1bii_c = _make_stub(r_c_min=0.849)
    assert bad_1bii_c["check_1_p1_baseline_and_R_sanity"]["check_1b_ii_r_phase_passed"] is False
    bad_1bii_f = _make_stub(r_f_min=0.849)
    assert bad_1bii_f["check_1_p1_baseline_and_R_sanity"]["check_1b_ii_r_phase_passed"] is False
    assert bad_1bii_f["all_5_passed"] is False
