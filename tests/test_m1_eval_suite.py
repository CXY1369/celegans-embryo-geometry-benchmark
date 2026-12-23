"""T4 mandatory known-answer unit tests (#1-#10):
1. Fair energy score (analytical expectation, translation increase, M=16 vs M=32 invariance, mean-collapse penalty);
2. B1 tree DP matching (artificial swaps on a/p, l/r, d/v, and P4->Z2/Z3 -> exact 0 error, no cross-frame label switch, tie->no swap);
3. B1 non-leakage (only §2.5 known names + c0/c1; no future t_div > t in causal stream);
4. Basic functions (F1, Jaccard, k-NN graph excluding missing training cells, held-out spline exactness);
5. P1 degenerate case (model == R -> Delta == 0);
6. P4 operation order (Delaunay on ALL cells -> filter d_b -> restrict to V_eval vs wrong order delete-then-Delaunay);
7. B1 missing-cell penalty and stage coverage;
8. exact raw-output completeness;
9. causal push handler has no future-event graph;
10. fixed-frame R uses exactly the other 16 embryos with no self leakage.
"""

from __future__ import annotations

import copy
import json
import math
import inspect
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from embryo4d.eval.anonymize import (
    CausalDivisionEvent,
    CausalDisappearEvent,
    CausalEvalQuery,
    anonymize_embryo,
    anonymize_training_tables,
    build_b1_causal_stream,
    is_valid_b1_key,
)
from embryo4d.eval.matching import compute_b1_padded_cost, pooled_coverage, solve_b1_tree_dp
from embryo4d.baselines.base import build_b2_test_inputs, prepare_train_tables
from embryo4d.baselines.reference_r import ReferenceRGenerator
from embryo4d.eval.constants import B1_UNMATCHED_PREFIX, STAGES_MIN, select_eval_frames
from embryo4d.eval.runner import (
    _apply_b1_matching_to_samples,
    _map_b1_sample_stage,
    _run_b1_push_generator,
    _samples_df_to_stage_dicts,
    _validate_sample_output_completeness,
    compute_p1_delta,
)
import embryo4d.eval.runner as runner_module
from embryo4d.eval.metrics import (
    build_training_knn_graph,
    compute_stage_rmse_sample_vs_sample,
    contact_f1_jaccard,
    delaunay_contact_edges,
    evaluate_heldout_frames,
    fair_energy_score,
)


def test_1_fair_energy_score_properties() -> None:
    """T4 unit test #1:
    - Samples and obs from N(0, I_3) match analytical expectation E[ES] = 2 / sqrt(pi) ~= 1.128379;
    - Shifting samples strictly increases expected ES;
    - M=16 and M=32 have identical expectation;
    - Point-mass mean collapse scores strictly worse than true distribution.
    """
    rng = np.random.default_rng(20261124)
    n_trials = 2500
    d = 3
    # Analytical E[ES(N(0, I_3), N(0, I_3))] = Gamma((d+1)/2) / Gamma(d/2) = 2 / sqrt(pi)
    expected_es = 2.0 / math.sqrt(math.pi)

    es_m16 = []
    es_m32 = []
    es_shifted = []
    es_mean_collapse = []
    shift = np.array([1.5, 0.0, 0.0])
    for _ in range(n_trials):
        y = rng.standard_normal(d)
        x16 = rng.standard_normal((16, d))
        x32 = rng.standard_normal((32, d))
        es_m16.append(fair_energy_score(x16, y))
        es_m32.append(fair_energy_score(x32, y))
        es_shifted.append(fair_energy_score(x32 + shift, y))
        es_mean_collapse.append(fair_energy_score(np.zeros((32, d)), y))

    m16 = float(np.mean(es_m16))
    m32 = float(np.mean(es_m32))
    m_sh = float(np.mean(es_shifted))
    m_mc = float(np.mean(es_mean_collapse))

    assert abs(m16 - expected_es) < 0.03
    assert abs(m32 - expected_es) < 0.03
    assert abs(m16 - m32) < 0.03  # Unbiased across M=16 and M=32
    assert m_sh > m32 + 0.4       # Translation strictly increases ES
    assert m_mc > m32 + 0.35      # Mean collapse strictly penalized (E[||Y||] = 2*sqrt(2/pi) ~= 1.596 > 1.128)


def _make_synthetic_embryo_with_all_division_types() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Synthetic embryo starting at t0={ABa, ABp, EMS, P2} containing:
      - Fixed divisions: EMS->(E, MS), P2->(C, P3), P3->(D, P4)
      - Directional divisions of EVERY axis:
          * l/r: ABa -> (ABal, ABar)
          * a/p: ABal -> (ABala, ABalp), ABar -> (ABara, ABarp), MS -> (MSa, MSp)
          * d/v: ABala -> (ABalad, ABalav) [synthetic d/v test], plus P4 -> (Z2, Z3)!
    """
    # Tree of divisions (mother, d1, d2, axis, t_div, mother_end_f, birth_f)
    divs = [
        ("ABa", "ABal", "ABar", "lr", 2.0, 1, 2),
        ("EMS", "E", "MS", "none", 4.0, 3, 4),
        ("P2", "C", "P3", "none", 6.0, 5, 6),
        ("P3", "D", "P4", "none", 8.0, 7, 8),
        ("ABal", "ABala", "ABalp", "ap", 15.0, 11, 12),
        ("ABar", "ABara", "ABarp", "ap", 15.0, 11, 12),
        ("MS", "MSa", "MSp", "ap", 16.0, 12, 13),
        ("ABala", "ABalad", "ABalav", "dv", 25.0, 18, 19),
        ("P4", "Z2", "Z3", "none", 26.0, 19, 20),
    ]
    # Assign distinct non-symmetric positions to every cell so swaps are strictly identifiable
    rng = np.random.default_rng(777)
    all_cells = ["ABa", "ABp", "EMS", "P2"]
    for _, d1, d2, _, _, _, _ in divs:
        all_cells.extend([d1, d2])
    base_pos = {c: rng.uniform(-15.0, 15.0, size=3) for c in all_cells}
    vel = {c: rng.uniform(-0.05, 0.05, size=3) for c in all_cells}

    # Build frame ranges (frames 1..30, frame_t0=1, dt=1.39)
    dt = 1.39
    birth_f_map = {"ABa": 1, "ABp": 1, "EMS": 1, "P2": 1}
    end_f_map = {c: 30 for c in all_cells}
    mother_map = {c: "" for c in all_cells}
    birth_t_map = {c: np.nan for c in all_cells}
    div_t_map = {c: np.nan for c in all_cells}
    gen_map = {"ABa": 2, "ABp": 2, "EMS": 2, "P2": 2}
    founder_map = {"ABa": "AB", "ABp": "AB", "EMS": "", "P2": ""}
    axis_map = {c: "none" for c in all_cells}

    for mom, d1, d2, ax, td, mef, bf in divs:
        end_f_map[mom] = mef
        div_t_map[mom] = (mef + 0.5 - 1) * dt
        for d in (d1, d2):
            birth_f_map[d] = bf
            mother_map[d] = mom
            birth_t_map[d] = div_t_map[mom]
            gen_map[d] = gen_map[mom] + 1
            axis_map[d] = ax
            if d in ("MS", "E", "C", "D", "P4"):
                founder_map[d] = d
            elif d in ("Z2", "Z3"):
                founder_map[d] = "P4"
            elif d == "P3":
                founder_map[d] = ""
            else:
                founder_map[d] = founder_map[mom]

    traj_rows = []
    for c in all_cells:
        for fr in range(birth_f_map[c], end_f_map[c] + 1):
            t_min = (fr - 1) * dt
            pos = base_pos[c] + vel[c] * t_min
            traj_rows.append(
                {
                    "embryo": "Syn01",
                    "cell": c,
                    "frame": fr,
                    "t_min": t_min,
                    "ap": pos[0],
                    "lr": pos[1],
                    "dv": pos[2],
                    "cd_x": 0.0,
                    "cd_y": 0.0,
                    "cd_z": 0.0,
                    "seg_lost": False,
                    "in_seg": True,
                }
            )
    traj_df = pd.DataFrame(traj_rows)

    cell_rows = []
    for c in all_cells:
        cyc = div_t_map[c] - birth_t_map[c] if (np.isfinite(div_t_map[c]) and np.isfinite(birth_t_map[c])) else np.nan
        cell_rows.append(
            {
                "embryo": "Syn01",
                "cell": c,
                "mother": mother_map[c],
                "founder": founder_map[c],
                "generation": gen_map[c],
                "birth_axis": axis_map[c],
                "birth_frame": birth_f_map[c],
                "end_frame": end_f_map[c],
                "birth_t_min": birth_t_map[c],
                "div_t_min": div_t_map[c],
                "cycle_min": cyc,
                "end_reason": "divided" if np.isfinite(div_t_map[c]) else "recording_end",
            }
        )
    cells_df = pd.DataFrame(cell_rows)

    ev_rows = []
    pos_idx = traj_df.set_index(["cell", "frame"])[["ap", "lr", "dv"]]
    for mom, d1, d2, ax, _, mef, bf in divs:
        mp = pos_idx.loc[(mom, mef)].to_numpy()
        p1 = pos_idx.loc[(d1, bf)].to_numpy()
        p2 = pos_idx.loc[(d2, bf)].to_numpy()
        ev_rows.append(
            {
                "embryo": "Syn01",
                "mother": mom,
                "daughter_1": d1,
                "daughter_2": d2,
                "letter_axis": ax,
                "mother_end_frame": mef,
                "birth_frame": bf,
                "t_div_min": (mef + 0.5 - 1) * dt,
                "mother_end_ap": mp[0],
                "mother_end_lr": mp[1],
                "mother_end_dv": mp[2],
                "d1_birth_ap": p1[0],
                "d1_birth_lr": p1[1],
                "d1_birth_dv": p1[2],
                "d2_birth_ap": p2[0],
                "d2_birth_lr": p2[1],
                "d2_birth_dv": p2[2],
            }
        )
    events_df = pd.DataFrame(ev_rows)
    return traj_df, cells_df, events_df


def test_2_b1_tree_dp_recovers_all_swappable_classes_zero_error() -> None:
    """T4 unit test #2: artificially swap l/r (ABa), a/p (ABal, MS), d/v (ABala), and P4->Z2/Z3
    simultaneously on the true trajectory -> DP recovers exact 0.0 error and global time-consistent pi."""
    traj_df, _, events_df = _make_synthetic_embryo_with_all_division_types()
    anon = anonymize_embryo("Syn01", events_df, base_seed=42)

    stages = [10, 20, 30, 40]  # frames 8, 15, 22, 30
    stage_frames = {10: 8, 20: 15, 30: 22, 40: 30}

    # Build true stage dicts
    true_by_s: dict[int, dict[str, np.ndarray]] = {}
    for s, fr in stage_frames.items():
        sub = traj_df[traj_df["frame"] == fr]
        true_by_s[s] = {
            str(r.cell): np.array([r.ap, r.lr, r.dv], dtype=np.float64)
            for r in sub.itertuples(index=False)
        }

    # Artificially swap at 4 divisions covering ALL swappable classes:
    # lr: ABa, ap: ABal & MS, dv: ABala, and P4 -> Z2/Z3!
    swap_mothers_true = {"ABa", "ABal", "MS", "ABala", "P4"}
    swap_mothers_anon = {anon.true_to_anon[m] for m in swap_mothers_true}

    def _corrupt_anon_key(ak: str) -> str:
        # Walk prefixes of ak; flip the next .c0/.c1 whenever prefix is in swap_mothers_anon
        parts = ak.split(".")
        cur = parts[0]
        for step in parts[1:]:
            if cur in swap_mothers_anon:
                step = "c1" if step == "c0" else "c0"
            cur = f"{cur}.{step}"
        return cur

    # Build artificially swapped sample (also add arbitrary per-stage translation to verify centering!)
    sample_by_s: dict[int, dict[str, np.ndarray]] = {}
    for s, tdict in true_by_s.items():
        shift = np.array([3.0 * s, -2.0 * s, 1.0 * s], dtype=np.float64)
        sample_by_s[s] = {
            _corrupt_anon_key(anon.true_to_anon[c]): (p + shift) for c, p in tdict.items()
        }

    # Reconstruct corrupted anon_children matching the swapped sample's tree
    corrupted_anon_children = {}
    for m_a, (c0, c1) in anon.anon_children.items():
        cm = _corrupt_anon_key(m_a)
        corrupted_anon_children[cm] = tuple(sorted((_corrupt_anon_key(c0), _corrupt_anon_key(c1))))

    res = solve_b1_tree_dp(
        sample_by_stage=sample_by_s,
        true_by_stage=true_by_s,
        anon_children=corrupted_anon_children,
        true_children=anon.true_children,
        swappable_true_mothers=anon.swappable_true_mothers,
        anon_to_true_orig=anon.anon_to_true,
        stages=stages,
        rs_by_stage={int(s): 1.0 for s in stages},
    )

    assert res.total_sq_err_centered == pytest.approx(0.0, abs=1e-10)
    assert res.matched_fraction == pytest.approx(1.0)
    # Check global label consistency: each anonymous key maps to ONE unique true name across all frames
    for s in stages:
        for ak, pos in sample_by_s[s].items():
            true_c = res.anon_to_true[ak]
            assert true_c in true_by_s[s]

    # Fixed-identity divisions MUST NEVER be swapped even if coordinates were swapped
    assert res.anon_to_true["E"] == "E"
    assert res.anon_to_true["MS"] == "MS"
    assert res.anon_to_true["C"] == "C"
    assert res.anon_to_true["P3"] == "P3"
    assert res.anon_to_true["D"] == "D"
    assert res.anon_to_true["P4"] == "P4"

    # Tie-breaking test: identical daughter positions -> DP MUST choose "no swap" (0 swaps)
    zero_sample = {s: {anon.true_to_anon[c]: np.zeros(3) for c in td} for s, td in true_by_s.items()}
    zero_true = {s: {c: np.zeros(3) for c in td} for s, td in true_by_s.items()}
    res_tie = solve_b1_tree_dp(
        sample_by_stage=zero_sample,
        true_by_stage=zero_true,
        anon_children=anon.anon_children,
        true_children=anon.true_children,
        swappable_true_mothers=anon.swappable_true_mothers,
        anon_to_true_orig=anon.anon_to_true,
        stages=stages,
        rs_by_stage={int(s): 1.0 for s in stages},
    )
    assert res_tie.n_swaps == 0
    assert res_tie.anon_to_true == anon.anon_to_true


def test_3_b1_no_leakage_keys_and_causal_stream() -> None:
    """T4 unit test #3:
    - B1 inputs contain ONLY §2.5 known names and c0/c1 suffixes (zero direction letters or Z2/Z3);
    - At every moment t in CausalRevealSession, yielded event exposes zero future division times > t.
    """
    traj_df, cells_df, events_df = _make_synthetic_embryo_with_all_division_types()

    # Check B1 training tables anonymization
    b1_traj, b1_cells, b1_events, anon_maps = anonymize_training_tables(
        traj_df, cells_df, events_df, base_seed=123
    )
    for col_vals in (
        b1_traj["cell"].unique(),
        b1_cells["cell"].unique(),
        b1_events["mother"].unique(),
        b1_events["daughter_1"].unique(),
        b1_events["daughter_2"].unique(),
    ):
        for k in col_vals:
            assert is_valid_b1_key(str(k)), f"Forbidden B1 key leaked: {k!r}"

    # Direction letter columns stripped
    assert set(b1_cells["birth_axis"].unique()) == {"anonymous"}
    assert set(b1_events["letter_axis"].unique()).issubset({"fixed", "anonymous"})

    # Check CausalRevealSession strict causality & key validity
    eval_frames = [(10, 8, 7 * 1.39), (20, 15, 14 * 1.39), (30, 22, 21 * 1.39), (40, 30, 29 * 1.39)]
    t0_state, t0_generations, events = build_b1_causal_stream(
        "Syn01", traj_df, cells_df, events_df, eval_frames, anon_maps["Syn01"], frame="centered"
    )
    for k in t0_state:
        assert is_valid_b1_key(k)

    prev_t = 0.0
    for ev in events:
        assert ev.t_min >= prev_t - 1e-12
        prev_t = ev.t_min
        if isinstance(ev, CausalDivisionEvent):
            assert is_valid_b1_key(ev.mother_key)
            for dk in ev.daughter_keys:
                assert is_valid_b1_key(dk)
            # Event contains NO future timestamps beyond ev.t_min
            for field_val in ev.__dict__.values():
                if isinstance(field_val, (int, float)):
                    assert field_val <= max(ev.t_min, 20)  # generation <= 20, timestamp == ev.t_min
        elif isinstance(ev, CausalEvalQuery):
            for ak in ev.active_keys:
                assert is_valid_b1_key(ak)


def test_4_basic_metrics_f1_jaccard_knn_and_heldout_spline() -> None:
    """T4 unit test #4: hand-checked F1, Jaccard, k-NN graph exclusion rule, and held-out cubic spline."""
    pred = {("A", "B"), ("B", "C"), ("C", "D")}
    ref = {("A", "B"), ("B", "C"), ("A", "D"), ("D", "E")}
    # tp=2, fp=1, fn=2 -> F1 = 4/7, Jaccard = 2/5
    f1, jac, tp, fp, fn = contact_f1_jaccard(pred, ref)
    assert (tp, fp, fn) == (2, 1, 2)
    assert f1 == pytest.approx(4.0 / 7.0)
    assert jac == pytest.approx(2.0 / 5.0)

    # k-NN graph: cell "MISSING" absent from training mean coords MUST be excluded
    train_means = {
        "A": np.array([0.0, 0.0, 0.0]),
        "B": np.array([1.0, 0.0, 0.0]),
        "C": np.array([5.0, 0.0, 0.0]),
    }
    edges = build_training_knn_graph(train_means, ["A", "B", "C", "MISSING"], k=1)
    assert edges == [("A", "B"), ("B", "C")]
    assert all("MISSING" not in e for e in edges)

    # Held-out frames spline: exact cubic trajectory -> spline RMSE == 0.0
    frames = np.arange(1, 17)
    t_vals = (frames - 1) * 1.39
    rows = []
    for c_idx, cell in enumerate(["C0", "C1"]):
        for fr, t in zip(frames, t_vals):
            ap = (c_idx + 1) * (0.01 * t**3 - 0.1 * t**2 + t)
            lr = 0.5 * t + c_idx * 5.0
            dv = -0.2 * t**2 + c_idx * 3.0
            rows.append({"embryo": "E1", "cell": cell, "frame": int(fr), "t_min": float(t), "ap": ap, "lr": lr, "dv": dv})
    traj = pd.DataFrame(rows)
    # Perfect generator prediction on held-out frames
    ho = traj[(traj["frame"] > 1) & (((traj["frame"] - 1) % 4) == 2)]
    pred_df = pd.DataFrame(
        {
            "sample_id": 0,
            "cell_key": ho["cell"].to_numpy(),
            "t_min": ho["t_min"].to_numpy(),
            "ap": ho["ap"].to_numpy(),
            "lr": ho["lr"].to_numpy(),
            "dv": ho["dv"].to_numpy(),
        }
    )
    res = evaluate_heldout_frames(traj, frame_t0=1, pred_samples_df=pred_df, frame="fixed")
    assert res["n_heldout_frames_evaluated"] == 4
    assert res["spline_mean_rmse_um"] == pytest.approx(0.0, abs=1e-10)
    assert res["generator_mean_rmse_um"] == pytest.approx(0.0, abs=1e-10)


def test_5_p1_formula_hand_calculation_and_degenerate_case() -> None:
    """T4 unit test #5: runner's two-stage, R_s-normalized P1 Delta matches hand calculation."""
    true_by_stage = {
        10: {"A": np.array([0.0, 0.0, 0.0]), "B": np.array([2.0, 0.0, 0.0])},
        20: {"A": np.array([0.0, 0.0, 0.0]), "B": np.array([4.0, 0.0, 0.0])},
    }
    model_by_stage = {
        10: [{"A": np.array([0.0, 0.0, 0.0]), "B": np.array([3.0, 0.0, 0.0])}],
        20: [{"A": np.array([0.0, 0.0, 0.0]), "B": np.array([5.0, 0.0, 0.0])}],
    }
    reference_by_stage = {
        10: [{"A": np.array([0.0, 0.0, 0.0]), "B": np.array([2.5, 0.0, 0.0])}],
        20: [{"A": np.array([0.0, 0.0, 0.0]), "B": np.array([4.5, 0.0, 0.0])}],
    }
    model_rmse = {
        s: compute_stage_rmse_sample_vs_sample(model_by_stage[s], true_by_stage[s], frame="fixed")[0]
        for s in (10, 20)
    }
    reference_rmse = {
        s: compute_stage_rmse_sample_vs_sample(reference_by_stage[s], true_by_stage[s], frame="fixed")[0]
        for s in (10, 20)
    }
    delta = compute_p1_delta(model_rmse, reference_rmse, {10: 2.0, 20: 4.0}, {10: 2, 20: 2}, (10, 20))
    expected_stage = np.sqrt(0.5) - np.sqrt(0.125)
    assert delta["by_stage"] == pytest.approx({10: expected_stage / 2.0, 20: expected_stage / 4.0})
    assert delta["macro"] == pytest.approx((expected_stage / 2.0 + expected_stage / 4.0) / 2.0)

    # Retain the degenerate identity check as an additional assertion.
    rmse_m, _ = compute_stage_rmse_sample_vs_sample(reference_by_stage[10], true_by_stage[10], frame="centered")
    rmse_r, _ = compute_stage_rmse_sample_vs_sample(reference_by_stage[10], true_by_stage[10], frame="centered")
    assert (rmse_m - rmse_r) == pytest.approx(0.0)


def test_7_b1_missing_penalty_preserves_mapping_and_reports_stage_counts() -> None:
    """T4 unit test #7: 4*R_s^2 prevents a topology-inconsistent swap and reaches RMSE."""
    roots = ("ABa", "ABp", "EMS", "P2")
    true_by_stage = {
        10: {
            **{c: np.zeros(3) for c in roots if c != "ABa"},
            "ABal": np.array([0.0, 0.0, 0.0]),
            "ABar": np.array([2.0, 0.0, 0.0]),
        },
        20: {
            **{c: np.zeros(3) for c in roots if c != "ABa"},
            "ABar": np.array([2.0, 0.0, 0.0]),
            "ABala": np.array([0.0, 0.0, 0.0]),
            "ABalp": np.array([0.0, 1.0, 0.0]),
        },
    }
    sample_by_stage = {
        10: {
            **{c: np.zeros(3) for c in roots if c != "ABa"},
            "ABa.c0": np.array([1.75, 0.0, 0.0]),
            "ABa.c1": np.array([0.25, 0.0, 0.0]),
        },
        20: {
            **{c: np.zeros(3) for c in roots if c != "ABa"},
            "ABa.c1": np.array([2.0, 0.0, 0.0]),
            "ABa.c0.c0": np.array([0.0, 0.0, 0.0]),
            "ABa.c0.c1": np.array([0.0, 1.0, 0.0]),
        },
    }
    anon_children = {
        "ABa": ("ABa.c0", "ABa.c1"),
        "ABa.c0": ("ABa.c0.c0", "ABa.c0.c1"),
        "ABa.c1": ("ABa.c1.c0", "ABa.c1.c1"),
    }
    true_children = {"ABa": ("ABal", "ABar"), "ABal": ("ABala", "ABalp")}
    anon_to_true = {
        "ABa": "ABa", "ABa.c0": "ABal", "ABa.c1": "ABar",
        "ABa.c0.c0": "ABala", "ABa.c0.c1": "ABalp",
        "ABa.c1.c0": "ABala", "ABa.c1.c1": "ABalp",
        "ABp": "ABp", "EMS": "EMS", "P2": "P2",
    }
    kwargs = dict(
        sample_by_stage=sample_by_stage,
        true_by_stage=true_by_stage,
        anon_children=anon_children,
        true_children=true_children,
        swappable_true_mothers=frozenset({"ABa", "ABal"}),
        anon_to_true_orig=anon_to_true,
        stages=(10, 20),
        rs_by_stage={10: 2.0, 20: 2.0},
    )
    res = solve_b1_tree_dp(**kwargs)
    assert res.n_swaps == 0
    assert res.matched_true_cells_by_stage == {10: 5, 20: 6}
    assert res.unmatched_true_cells_by_stage == {10: 0, 20: 0}
    assert res.dynamic_programming_coverage_by_stage == {10: pytest.approx(1.0), 20: pytest.approx(1.0)}
    with pytest.raises(ValueError, match="missing evaluation stages"):
        solve_b1_tree_dp(**{**kwargs, "rs_by_stage": {10: 2.0}})

    # Deliberately remove the missing-cell penalty: the spatially preferred but topologically wrong swap wins.
    no_penalty = solve_b1_tree_dp(**{**kwargs, "rs_by_stage": {10: 1e-9, 20: 1e-9}})
    assert no_penalty.n_swaps > 0

    rmse, _ = compute_stage_rmse_sample_vs_sample(
        sample_dicts=[{"ABa": np.zeros(3)}],
        true_dict={"ABa": np.zeros(3), "ABp": np.zeros(3)},
        frame="fixed",
        missing_penalty_r_s=2.0,
    )
    assert rmse == pytest.approx(np.sqrt(8.0))


def test_8_output_completeness_rejects_missing_and_extra_cells() -> None:
    """T4 unit test #8: raw output is checked before B1 matching."""
    expected = {10.0: ("A", "B")}
    good = pd.DataFrame(
        [(0, "A", 10.0, 0.0, 0.0, 0.0), (0, "B", 10.0, 0.0, 0.0, 0.0)],
        columns=["sample_id", "cell_key", "t_min", "ap", "lr", "dv"],
    )
    _validate_sample_output_completeness(good, expected, generator="dummy", embryo="E", frame="centered", mode="B2")
    for cells in (("A",), ("A", "B", "C")):
        bad = pd.DataFrame(
            [(0, c, 10.0, 0.0, 0.0, 0.0) for c in cells],
            columns=list(good.columns),
        )
        with pytest.raises(ValueError, match="generator=dummy.*embryo=E.*missing=.*extra="):
            _validate_sample_output_completeness(
                bad, expected, generator="dummy", embryo="E", frame="centered", mode="B2"
            )


def test_9_causal_push_has_no_future_event_graph() -> None:
    """T4 unit test #9: a probe cannot discover future test events through handler state."""
    traj_df, cells_df, events_df = _make_synthetic_embryo_with_all_division_types()
    t0_state, t0_generations, events = build_b1_causal_stream(
        "Syn01", traj_df, cells_df, events_df,
        [(10, 8, 7 * 1.39), (20, 15, 14 * 1.39), (30, 22, 21 * 1.39), (40, 30, 29 * 1.39)],
        anonymize_embryo("Syn01", events_df, base_seed=123), frame="centered"
    )

    probe_events = tuple(events) + (
        CausalDisappearEvent(t_min=max(ev.t_min for ev in events) + 1.0, cell_key=next(iter(t0_state))),
    )

    class ProbeHandler:
        def __init__(self, *args):
            self.received_args = args

        def on_event(self, ev):
            def walk(obj, seen):
                oid = id(obj)
                if oid in seen:
                    return []
                seen.add(oid)
                found = []
                if isinstance(obj, (CausalDivisionEvent, CausalDisappearEvent, CausalEvalQuery)):
                    found.append(obj)
                if isinstance(obj, dict):
                    vals = list(obj.keys()) + list(obj.values())
                elif isinstance(obj, (list, tuple, set, frozenset)):
                    vals = list(obj)
                elif inspect.isfunction(obj) and obj.__closure__:
                    vals = [cell.cell_contents for cell in obj.__closure__]
                elif inspect.isgenerator(obj) and obj.gi_frame is not None:
                    vals = list(obj.gi_frame.f_locals.values())
                elif hasattr(obj, "__dict__"):
                    vals = list(vars(obj).values())
                else:
                    vals = []
                for value in vals:
                    found.extend(walk(value, seen))
                return found

            future = [other for other in walk(self, set()) if other is not ev and other.t_min > ev.t_min]
            assert not future
            return None

    class ProbeGenerator:
        def start_b1(self, *args):
            return ProbeHandler(*args)

    result = _run_b1_push_generator(ProbeGenerator(), t0_state, t0_generations, probe_events, 1, [1])
    assert result.empty


def test_6_p4_delaunay_order_prevents_cross_hole_spurious_edge() -> None:
    """T4 unit test #6: missing central nucleus separates two opposite nuclei (`L` and `R`).
    - Correct order (Delaunay on ALL cells -> filter d_b -> restrict to V_eval): NO edge (L, R);
    - Wrong order (drop missing cell first -> Delaunay): creates spurious cross-hole edge (L, R)!
    """
    # Octahedron + central nucleus M at (0,0,0) blocking L=(-2,0,0) from R=(+2,0,0)
    pts_all = np.array(
        [
            [0.0, 0.0, 0.0],   # M (missing from V_eval, e.g., seg_lost)
            [-2.0, 0.0, 0.0],  # L
            [2.0, 0.0, 0.0],   # R
            [0.0, 2.0, 0.0],   # A
            [0.0, -2.0, 0.0],  # B
            [0.0, 0.0, 2.0],   # C
            [0.0, 0.0, -2.0],  # D
        ],
        dtype=np.float64,
    )
    names_all = ["M", "L", "R", "A", "B", "C", "D"]
    v_eval = {"L", "R", "A", "B", "C", "D"}  # M is excluded from V_eval
    d_b = 5.0  # > distance(L, R) = 4.0

    # Correct order implemented by suite: M blocks the (L, R) edge in 3D Delaunay!
    edges_correct = delaunay_contact_edges(pts_all, names_all, d_b=d_b, v_eval=v_eval)
    assert ("L", "R") not in edges_correct

    # Wrong order (deleting M BEFORE Delaunay): creates a cross-hole edge across the cavity!
    # Perturb slightly along x so the L-R diagonal is strictly shortest across the octahedron
    pts_all_2 = pts_all.copy()
    pts_all_2[1, 0] = -1.5  # L closer to origin
    pts_all_2[2, 0] = 1.5   # R closer to origin (L-R = 3.0 < A-B = 4.0 and C-D = 4.0)
    edges_correct_2 = delaunay_contact_edges(pts_all_2, names_all, d_b=d_b, v_eval=v_eval)
    edges_wrong_order = delaunay_contact_edges(pts_all_2[1:], names_all[1:], d_b=d_b, v_eval=v_eval)

    assert ("L", "R") not in edges_correct_2
    assert ("L", "R") in edges_wrong_order
    assert edges_correct_2 != edges_wrong_order


def test_b1_non_leakage_and_dp_on_real_sample04() -> None:
    """Real-data verification on Sample04 (skipped in fresh clone without derived CSVs)."""
    from pathlib import Path
    from embryo4d.eval.constants import STAGES_MIN, select_eval_frames

    traj_p = Path("data/derived/trajectories.csv")
    if not traj_p.is_file():
        pytest.skip("Derived M0 tables not generated yet")

    traj = pd.read_csv(traj_p)
    cells = pd.read_csv("data/derived/cells.csv")
    events = pd.read_csv("data/derived/events.csv")

    et = traj[traj["embryo"] == "Sample04"]
    ec = cells[cells["embryo"] == "Sample04"]
    ee = events[events["embryo"] == "Sample04"]
    ef = select_eval_frames(et, stages=STAGES_MIN)
    eval_frames = [(int(r.stage_min), int(r.frame), float(r.t_min)) for r in ef.itertuples(index=False)]

    anon = anonymize_embryo("Sample04", ee, base_seed=20261125)
    _, _, events = build_b1_causal_stream("Sample04", et, ec, ee, eval_frames, anon, frame="centered")

    prev_t = 0.0
    for ev in events:
        assert ev.t_min >= prev_t - 1e-12
        prev_t = ev.t_min
        if isinstance(ev, CausalDivisionEvent):
            assert is_valid_b1_key(ev.mother_key)
            for dk in ev.daughter_keys:
                assert is_valid_b1_key(dk)
        elif isinstance(ev, CausalEvalQuery):
            for ak in ev.active_keys:
                assert is_valid_b1_key(ak)

    # Verify DP on uncorrupted real Sample04 trajectory gives exact 0 error and 0 swaps
    true_by_s = {}
    sample_by_s = {}
    for s, fr, _ in eval_frames:
        sub = et[et["frame"] == fr]
        true_by_s[s] = {
            str(r.cell): np.array([r.ap, r.lr, r.dv], dtype=np.float64)
            for r in sub.itertuples(index=False)
        }
        sample_by_s[s] = {
            anon.true_to_anon[c]: p.copy() for c, p in true_by_s[s].items()
        }
    res = solve_b1_tree_dp(
        sample_by_stage=sample_by_s,
        true_by_stage=true_by_s,
        anon_children=anon.anon_children,
        true_children=anon.true_children,
        swappable_true_mothers=anon.swappable_true_mothers,
        anon_to_true_orig=anon.anon_to_true,
        stages=STAGES_MIN,
        rs_by_stage={int(s): 1.0 for s in STAGES_MIN},
    )
    assert res.total_sq_err_centered == pytest.approx(0.0, abs=1e-9)
    assert res.n_swaps == 0
    assert res.matched_fraction == pytest.approx(1.0)


def test_10_reference_r_fixed_frame_exact_other_16_no_self_leakage() -> None:
    """T4 unit test #10: fixed-frame R is fitted on exactly the other 16 embryos."""
    from pathlib import Path

    traj_p = Path("data/derived/trajectories.csv")
    if not traj_p.is_file():
        pytest.skip("Derived M0 tables not generated yet")

    traj = pd.read_csv(traj_p)
    cells = pd.read_csv("data/derived/cells.csv")
    events = pd.read_csv("data/derived/events.csv")
    embryos = sorted(traj["embryo"].astype(str).unique())
    test_embryo = "Sample04"
    assert len(embryos) == 17

    train_embryos = [e for e in embryos if e != test_embryo]
    train = prepare_train_tables(traj, cells, events, train_embryos, frame="fixed", mode="B2")
    generator = ReferenceRGenerator()
    generator.fit(train, {}, mode="B2", frame="fixed")

    assert generator.train_embryos == train_embryos
    assert len(generator.train_embryos) == 16
    assert test_embryo not in generator.train_embryos
    assert set(generator.source_trajs) == set(train_embryos)

    test_traj = traj[traj["embryo"] == test_embryo]
    test_cells = cells[cells["embryo"] == test_embryo]
    test_events = events[events["embryo"] == test_embryo]
    eval_frames = select_eval_frames(test_traj, stages=STAGES_MIN)
    eval_schedule = [(int(r.stage_min), int(r.frame), float(r.t_min)) for r in eval_frames.itertuples(index=False)]
    test_inputs = build_b2_test_inputs(test_embryo, test_traj, test_cells, test_events, eval_schedule, frame="fixed")
    samples = generator.sample(test_inputs, M=16, seeds=list(range(16)))
    assert sorted(samples["sample_id"].unique().tolist()) == list(range(16))
    expected_rows_per_sample = sum(len(active) for _, _, _, active in test_inputs.eval_schedule)
    assert all(len(g) == expected_rows_per_sample for _, g in samples.groupby("sample_id"))


def test_11_b1_leaf_vs_internal_subtree_penalty_and_cost_consistency() -> None:
    """T4 unit test #11: true descendants are penalized when the sample subtree is absent."""
    stages = (10, 20)
    rs_by_stage = {10: 2.0, 20: 2.0}
    roots = ("ABp", "EMS", "P2")
    true_children = {"ABa": ("ABal", "ABar"), "ABal": ("ABala", "ABalp")}
    anon_children = {
        "ABa": ("ABa.c0", "ABa.c1"),
        "ABa.c0": ("ABa.c0.c0", "ABa.c0.c1"),
    }
    anon_to_true = {
        "ABa": "ABa", "ABa.c0": "ABal", "ABa.c1": "ABar",
        "ABa.c0.c0": "ABala", "ABa.c0.c1": "ABalp",
        "ABp": "ABp", "EMS": "EMS", "P2": "P2",
    }
    true_by_stage = {
        10: {
            **{c: np.zeros(3) for c in roots},
            "ABal": np.array([0.0, 0.0, 0.0]),
            "ABar": np.array([2.0, 0.0, 0.0]),
        },
        20: {
            **{c: np.zeros(3) for c in roots},
            "ABar": np.array([2.0, 0.0, 0.0]),
            "ABala": np.array([0.0, 0.0, 0.0]),
            "ABalp": np.array([0.0, 1.0, 0.0]),
        },
    }
    sample_by_stage = {
        10: {
            **{c: np.zeros(3) for c in roots},
            "ABa.c0": np.array([2.0, 0.0, 0.0]),
            "ABa.c1": np.array([0.0, 0.0, 0.0]),
        },
        20: {
            **{c: np.zeros(3) for c in roots},
            "ABa.c1": np.array([-2.0, 0.0, 0.0]),
            "ABa.c0.c0": np.array([2.0, 0.0, 0.0]),
            "ABa.c0.c1": np.array([2.0, 1.0, 0.0]),
        },
    }
    kwargs = dict(
        sample_by_stage=sample_by_stage,
        true_by_stage=true_by_stage,
        anon_children=anon_children,
        true_children=true_children,
        swappable_true_mothers=frozenset({"ABa", "ABal"}),
        anon_to_true_orig=anon_to_true,
        stages=stages,
        rs_by_stage=rs_by_stage,
    )
    res = solve_b1_tree_dp(**kwargs)
    assert res.n_swaps == 0
    assert res.total_sq_err_centered == pytest.approx(32.0)

    no_swap_pi = anon_to_true
    only_al_swap_pi = {
        **no_swap_pi,
        "ABa.c0.c0": "ABalp",
        "ABa.c0.c1": "ABala",
    }
    only_ab_a_swap_pi = {
        "ABa": "ABa", "ABa.c0": "ABar", "ABa.c1": "ABal",
        "ABp": "ABp", "EMS": "EMS", "P2": "P2",
    }
    enumerated = [
        compute_b1_padded_cost(sample_by_stage, true_by_stage, pi, rs_by_stage, stages)
        for pi in (no_swap_pi, only_al_swap_pi, only_ab_a_swap_pi)
    ]
    assert enumerated == [(32.0, 11), (34.0, 11), (48.0, 8)]
    assert res.total_sq_err_centered == pytest.approx(min(cost for cost, _ in enumerated))
    assert res.anon_to_true == no_swap_pi
    assert res.dynamic_programming_coverage_pooled == pytest.approx(res.matched_fraction)


def test_12_pooled_coverage_differs_from_stage_macro() -> None:
    """T4 unit test #12: pooled coverage uses pooled numerators and denominators."""
    pooled = pooled_coverage({10: 4, 20: 6}, {10: 4, 20: 12})
    stage_macro = (4 / 4 + 6 / 12) / 2
    assert pooled == pytest.approx(10 / 16)
    assert pooled != pytest.approx(stage_macro)


def test_13_b1_all_cell_centering_matches_dp_cost() -> None:
    roots = ("ABp", "EMS", "P2")
    true_children = {"ABa": ("ABal", "ABar"), "ABal": ("ABala", "ABalp")}
    anon_children = {"ABa": ("ABa.c0", "ABa.c1")}
    anon_to_true = {
        "ABa": "ABa", "ABa.c0": "ABal", "ABa.c1": "ABar", "ABp": "ABp", "EMS": "EMS", "P2": "P2"
    }
    true_by_stage = {
        10: {**{c: np.zeros(3) for c in roots}, "ABal": np.array([0.0, 0, 0]), "ABar": np.array([2.0, 0, 0])},
        20: {**{c: np.zeros(3) for c in roots}, "ABar": np.array([2.0, 0, 0]),
             "ABala": np.array([0.0, 0, 0]), "ABalp": np.array([0.0, 1, 0])},
    }
    sample_by_stage = {
        10: {**{c: np.zeros(3) for c in roots}, "ABa.c0": np.array([0.5, 0, 0]), "ABa.c1": np.array([2.0, 0, 0])},
        20: {**{c: np.zeros(3) for c in roots}, "ABa.c0": np.array([0.0, 4, 0]), "ABa.c1": np.array([2.0, 0, 0])},
    }
    rs = {10: 2.0, 20: 2.0}
    res = solve_b1_tree_dp(
        sample_by_stage=sample_by_stage, true_by_stage=true_by_stage, anon_children=anon_children,
        true_children=true_children, swappable_true_mothers=frozenset({"ABa", "ABal"}),
        anon_to_true_orig=anon_to_true, stages=(10, 20), rs_by_stage=rs,
    )
    assert res.n_swaps == 0
    assert res.unmatched_true_cells_by_stage == {10: 0, 20: 2}
    assert res.total_sq_err_centered == pytest.approx(33.82222222222222)

    total = 0.0
    for s in (10, 20):
        mapped = _map_b1_sample_stage(sample_by_stage[s], res.anon_to_true)
        r, _ = compute_stage_rmse_sample_vs_sample(
            [mapped], true_by_stage[s], frame="centered", missing_penalty_r_s=2.0,
            center_each_side_on_all_cells=True,
        )
        total += r ** 2 * len(true_by_stage[s])
    assert total == pytest.approx(res.total_sq_err_centered, rel=1e-12)

    old_total = 0.0
    for s in (10, 20):
        mapped = _map_b1_sample_stage(sample_by_stage[s], res.anon_to_true)
        r, _ = compute_stage_rmse_sample_vs_sample(
            [mapped], true_by_stage[s], frame="centered", missing_penalty_r_s=2.0,
        )
        old_total += r ** 2 * len(true_by_stage[s])
    assert old_total == pytest.approx(32.2)
    assert old_total != pytest.approx(res.total_sq_err_centered)


def test_14_b1_zero_match_sample_counts_as_fully_missing() -> None:
    r, _ = compute_stage_rmse_sample_vs_sample(
        [{"x": np.zeros(3)}, {"A": np.zeros(3), "B": np.zeros(3)}],
        {"A": np.zeros(3), "B": np.zeros(3)}, frame="fixed", missing_penalty_r_s=2.0,
    )
    assert r == pytest.approx(2.0)

    r, _ = compute_stage_rmse_sample_vs_sample(
        [{"A": np.zeros(3), "x": np.ones(3)}],
        {"A": np.zeros(3), "Ea": np.zeros(3), "Ep": np.zeros(3)}, frame="centered",
        subset_cells={"Ea", "Ep"}, missing_penalty_r_s=2.0, center_each_side_on_all_cells=True,
    )
    assert r == pytest.approx(4.0)
    assert not np.isnan(r)

    r, _ = compute_stage_rmse_sample_vs_sample(
        [{"x": np.zeros(3)}, {"A": np.zeros(3), "B": np.zeros(3)}],
        {"A": np.zeros(3), "B": np.zeros(3)}, frame="fixed",
    )
    assert r == pytest.approx(0.0)


def test_15_fixed_identity_missing_true_child_penalized() -> None:
    true_by_stage = {10: {"ABa": np.zeros(3), "ABp": np.zeros(3), "P2": np.zeros(3), "E": np.zeros(3), "MS": np.array([1.0, 0, 0])}}
    sample_by_stage = {10: {"ABa": np.zeros(3), "ABp": np.zeros(3), "P2": np.zeros(3), "E": np.zeros(3)}}
    kw = dict(
        sample_by_stage=sample_by_stage, true_by_stage=true_by_stage, anon_children={"EMS": ("E",)},
        true_children={"EMS": ("E", "MS")}, swappable_true_mothers=frozenset(),
        anon_to_true_orig={"ABa": "ABa", "ABp": "ABp", "P2": "P2", "E": "E", "EMS": "EMS"}, stages=(10,),
    )
    res = solve_b1_tree_dp(**kw, rs_by_stage={10: 2.0})
    assert res.total_sq_err_centered == pytest.approx(16.16)
    assert res.unmatched_true_cells_by_stage == {10: 1}


def test_16_b1_matching_uses_given_rs_and_runner_uses_centered_table() -> None:
    true_by_stage = {10: {"ABa": np.zeros(3), "ABp": np.zeros(3), "P2": np.zeros(3), "E": np.zeros(3), "MS": np.array([1.0, 0, 0])}}
    sample_by_stage = {10: {"ABa": np.zeros(3), "ABp": np.zeros(3), "P2": np.zeros(3), "E": np.zeros(3)}}
    kw = dict(
        sample_by_stage=sample_by_stage, true_by_stage=true_by_stage, anon_children={"EMS": ("E",)},
        true_children={"EMS": ("E", "MS")}, swappable_true_mothers=frozenset(),
        anon_to_true_orig={"ABa": "ABa", "ABp": "ABp", "P2": "P2", "E": "E", "EMS": "EMS"}, stages=(10,),
    )
    assert solve_b1_tree_dp(**kw, rs_by_stage={10: 3.0}).total_sq_err_centered == pytest.approx(36.16)
    anon = types.SimpleNamespace(
        anon_children={"EMS": ("E",)}, true_children={"EMS": ("E", "MS")},
        swappable_true_mothers=frozenset(),
        anon_to_true={"ABa": "ABa", "ABp": "ABp", "P2": "P2", "E": "E", "EMS": "EMS"},
    )
    raw_stage_dicts = {10: [sample_by_stage[10]]}
    assert _apply_b1_matching_to_samples(raw_stage_dicts, true_by_stage, anon, stages=(10,), rs_by_stage={10: 2.0})[1][0].total_sq_err_centered == pytest.approx(16.16)
    assert _apply_b1_matching_to_samples(raw_stage_dicts, true_by_stage, anon, stages=(10,), rs_by_stage={10: 3.0})[1][0].total_sq_err_centered == pytest.approx(36.16)
    src = inspect.getsource(runner_module._run_single_fold_frame)
    assert "rs_by_stage=rs_map" not in src
    assert src.count('rs_by_stage=rs_tables["r_s_centered_um"]') == 3


def test_17_unmatched_generated_cells_are_kept_with_sentinel() -> None:
    true_by_stage = {10: {"ABa": np.zeros(3), "ABp": np.zeros(3), "P2": np.zeros(3), "E": np.zeros(3), "MS": np.array([1.0, 0, 0])}}
    sample_stage = {"ABa": np.zeros(3), "ABp": np.zeros(3), "P2": np.zeros(3), "E": np.zeros(3), "EMS.extra": np.ones(3)}
    anon = types.SimpleNamespace(
        anon_children={"EMS": ("E",)}, true_children={"EMS": ("E", "MS")}, swappable_true_mothers=frozenset(),
        anon_to_true={"ABa": "ABa", "ABp": "ABp", "P2": "P2", "E": "E", "EMS": "EMS"},
    )
    mapped, _ = _apply_b1_matching_to_samples(
        {10: [sample_stage]}, true_by_stage, anon, stages=(10,), rs_by_stage={10: 2.0}
    )
    assert sorted(mapped[10][0]) == ["ABa", "ABp", "E", "P2", f"{B1_UNMATCHED_PREFIX}EMS.extra"]
    assert set(_map_b1_sample_stage({"a": np.zeros(3), "b": np.ones(3)}, {"a": "ABa"})) == {
        "ABa", f"{B1_UNMATCHED_PREFIX}b"
    }


def test_18_output_completeness_rejects_nan_bad_ids_and_duplicates() -> None:
    expected = {10.0: ("A", "B")}
    good = pd.DataFrame(
        [(0, "A", 10.0, 0.0, 0.0, 0.0), (0, "B", 10.0, 0.0, 0.0, 0.0)],
        columns=["sample_id", "cell_key", "t_min", "ap", "lr", "dv"],
    )
    bad = good.copy()
    bad.loc[0, "ap"] = np.nan
    with pytest.raises(ValueError, match="non_finite_coordinates"):
        _validate_sample_output_completeness(bad, expected, generator="dummy", embryo="E", frame="centered", mode="B2")

    bad = pd.concat([good, good.assign(sample_id=-1)], ignore_index=True)
    with pytest.raises(ValueError, match="sample_id_out_of_range"):
        _validate_sample_output_completeness(bad, expected, generator="dummy", embryo="E", frame="centered", mode="B2", n_samples=1)

    bad = good.astype({"sample_id": float})
    bad.loc[0, "sample_id"] = 0.5
    with pytest.raises(ValueError, match="non_integer_sample_id"):
        _validate_sample_output_completeness(bad, expected, generator="dummy", embryo="E", frame="centered", mode="B2")

    bad = pd.concat([good, good.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate_cell"):
        _validate_sample_output_completeness(bad, expected, generator="dummy", embryo="E", frame="centered", mode="B2")

    shifted = good.copy()
    shifted["t_min"] = 10.0 + 1e-8
    bad = pd.concat([good, shifted], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate_cell"):
        _validate_sample_output_completeness(bad, expected, generator="dummy", embryo="E", frame="centered", mode="B2")

    with pytest.raises(ValueError):
        _samples_df_to_stage_dicts(good.assign(sample_id=-1), {10.0: 10}, 1)


def test_19_b1_push_passes_t0_state_copy() -> None:
    traj_df, cells_df, events_df = _make_synthetic_embryo_with_all_division_types()
    t0_state, t0_generations, events = build_b1_causal_stream(
        "Syn01", traj_df, cells_df, events_df,
        [(10, 8, 7 * 1.39), (20, 15, 14 * 1.39), (30, 22, 21 * 1.39), (40, 30, 29 * 1.39)],
        anonymize_embryo("Syn01", events_df, base_seed=123), frame="centered",
    )
    original_state = copy.deepcopy(t0_state)
    original_generations = copy.deepcopy(t0_generations)

    class MutatingHandler:
        def on_event(self, ev):
            return None

    class MutatingGenerator:
        def start_b1(self, state, generations, M, seeds):
            next(iter(state.values()))[:] += 999
            generations["unexpected"] = 1
            return MutatingHandler()

    _run_b1_push_generator(MutatingGenerator(), t0_state, t0_generations, events, 1, [1])
    assert t0_state.keys() == original_state.keys()
    assert all(np.array_equal(t0_state[k], original_state[k]) for k in t0_state)
    assert t0_generations == original_generations


def test_20_compare_script_exit_codes(tmp_path: Path) -> None:
    base = {"eval_results": {"frames": {"centered": {"P1": {"L0": {"delta": 0.1, "flag": 0.0}, "L1": {"delta": 1.0}}}},
                         "diagnostics": {"L1": {"x": 1.0}}}}
    old_path = tmp_path / "old.json"
    new_path = tmp_path / "new.json"
    old_path.write_text(json.dumps(base), encoding="utf-8")
    repo_root = Path(__file__).resolve().parents[1]

    def run(payload: dict) -> int:
        new_path.write_text(json.dumps(payload), encoding="utf-8")
        return subprocess.run(
            [sys.executable, "scripts/compare_m1_runs.py", str(old_path), str(new_path), "--b1-generators", "L1"],
            cwd=repo_root,
        ).returncode

    assert run(base) == 0
    changed = copy.deepcopy(base)
    changed["eval_results"]["frames"]["centered"]["P1"]["L1"]["delta"] = 2.0
    assert run(changed) == 0
    changed = copy.deepcopy(base)
    changed["eval_results"]["frames"]["centered"]["P1"]["L0"]["delta"] = 0.2
    assert run(changed) == 1
    changed = copy.deepcopy(base)
    del changed["eval_results"]["frames"]["centered"]["P1"]["L0"]["flag"]
    assert run(changed) == 1
    changed = copy.deepcopy(base)
    changed["eval_results"]["frames"]["centered"]["P1"]["L0"]["flag"] = False
    assert run(changed) == 1
    changed = copy.deepcopy(base)
    changed["eval_results"]["diagnostics"]["L1"]["x"] = 2.0
    assert run(changed) == 1


def test_21_runner_b1_centering_and_penalty_wiring() -> None:
    src = inspect.getsource(runner_module._run_single_fold_frame)
    assert src.count("is_b1 = g_name in b1_match_meta") == 1
    assert src.count("center_each_side_on_all_cells=is_b1") == 5
    assert src.count("missing_penalty_r_s=rs_val if is_b1 else None") == 1
    assert src.count("center_each_side_on_all_cells=p2_g in P2_B1_GENERATORS") == 2
    assert src.count("missing_penalty_r_s=float(rs_map[s_i]) if p2_g in P2_B1_GENERATORS else None") == 2
