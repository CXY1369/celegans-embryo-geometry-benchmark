"""Tests for T8 metric definitions (including d/v sign rule and tie handling) and T5/T10 derived invariants."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from embryo4d.config import load_config
from embryo4d.io.cshaper import read_cd, read_name_dictionary
from embryo4d.qc.t8_metrics import (
    compute_efh_from_vectors,
    compute_metrics_lm,
    positive_sister_vectors,
)


def test_t8_dv_sign_convention_is_d_minus_v_not_d2_minus_d1() -> None:
    """Verify d/v positive vector is `d - v` (d1 - d2 alphabetically), NOT `d2 - d1`."""
    events_df = pd.DataFrame(
        [
            # ap: d1=ABala (-2,0,0), d2=ABalp (+2,0,0) -> p - a = (+4, 0, 0) => e=True, f=True, angle=0
            {
                "embryo": "E1",
                "mother": "ABal",
                "daughter_1": "ABala",
                "daughter_2": "ABalp",
                "letter_axis": "ap",
                "d1_birth_ap": -2.0,
                "d1_birth_lr": 0.0,
                "d1_birth_dv": 0.0,
                "d2_birth_ap": 2.0,
                "d2_birth_lr": 0.0,
                "d2_birth_dv": 0.0,
            },
            # dv: d1=MSaad (0,0,+3), d2=MSaav (0,0,-3) -> d - v = (0, 0, +6) => e=True, f=True, angle=0!
            # If wrongly computed as d2 - d1 = (0, 0, -6), e would be False!
            {
                "embryo": "E1",
                "mother": "MSaa",
                "daughter_1": "MSaad",
                "daughter_2": "MSaav",
                "letter_axis": "dv",
                "d1_birth_ap": 0.0,
                "d1_birth_lr": 0.0,
                "d1_birth_dv": 3.0,
                "d2_birth_ap": 0.0,
                "d2_birth_lr": 0.0,
                "d2_birth_dv": -3.0,
            },
            # lr with sign flip: d1=ABal (0,+2,0), d2=ABar (0,-2,0) -> r - l = (0, -4, 0)
            # e=False, f=True (still along lr!), h_unsigned=0 deg (<=45), h_signed=180 deg (>45)!
            {
                "embryo": "E1",
                "mother": "ABa",
                "daughter_1": "ABal",
                "daughter_2": "ABar",
                "letter_axis": "lr",
                "d1_birth_ap": 0.0,
                "d1_birth_lr": 2.0,
                "d1_birth_dv": 0.0,
                "d2_birth_ap": 0.0,
                "d2_birth_lr": -2.0,
                "d2_birth_dv": 0.0,
            },
        ]
    )

    dir_df, vecs = positive_sister_vectors(events_df)
    assert np.allclose(vecs[0], [4.0, 0.0, 0.0])
    assert np.allclose(vecs[1], [0.0, 0.0, 6.0])
    assert np.allclose(vecs[2], [0.0, -4.0, 0.0])

    efh = compute_efh_from_vectors(dir_df, vecs)
    assert efh["by_axis"]["ap"]["e"] == 1.0
    assert efh["by_axis"]["dv"]["e"] == 1.0
    assert efh["by_axis"]["lr"]["e"] == 0.0
    assert efh["by_axis"]["lr"]["f"] == 1.0
    assert efh["by_axis"]["lr"]["h_unsigned_gt45"] == 0.0
    assert efh["by_axis"]["lr"]["h_signed_gt45"] == 1.0


def test_t8_lm_tie_handling() -> None:
    """Verify l and m distinguish strict reversals from same-frame ties."""
    # 3 mothers across 2 embryos:
    # M1: [1.0, 1.0] (median 1.0)
    # M2: [2.0, 2.0] (median 2.0)  -> (M1, M2) strictly ordered
    # M3: [2.0, 3.0] (median 2.5)  -> (M2, M3) tied in E1, M2 < M3 in E2 (no strict swap, yes tie)
    cells_df = pd.DataFrame(
        [
            {"embryo": "E1", "cell": "M1", "div_t_min": 1.0},
            {"embryo": "E2", "cell": "M1", "div_t_min": 1.0},
            {"embryo": "E1", "cell": "M2", "div_t_min": 2.0},
            {"embryo": "E2", "cell": "M2", "div_t_min": 2.0},
            {"embryo": "E1", "cell": "M3", "div_t_min": 2.0},
            {"embryo": "E2", "cell": "M3", "div_t_min": 3.0},
        ]
    )
    res = compute_metrics_lm(cells_df)
    assert res["n_shared_mothers"] == 3
    assert res["l_n_adjacent_pairs"] == 2
    assert res["l_swaps_strict_count"] == 0
    assert res["l_swaps_or_tie_count"] == 1
    assert res["m_n_total_pairs"] == 3
    assert res["m_stable_strict_count"] == 2  # (M1, M2) and (M1, M3)
    assert res["m_stable_allow_ties_count"] == 3  # all 3 have no strict reversal


def test_derived_t5_and_t10_table_invariants() -> None:
    """Automated test of all 5 T5 table invariants and T10 reference checks on generated outputs."""
    cfg = load_config()
    traj_csv = cfg.derived_dir / "trajectories.csv"
    cells_csv = cfg.derived_dir / "cells.csv"
    events_csv = cfg.derived_dir / "events.csv"
    ref_csv = cfg.derived_dir / "lineage_reference.csv"
    if not (traj_csv.is_file() and cells_csv.is_file() and events_csv.is_file()):
        pytest.skip("Derived M0 CSV tables have not been generated yet")

    traj_df = pd.read_csv(traj_csv)
    cells_df = pd.read_csv(cells_csv)
    cells_df["mother"] = cells_df["mother"].fillna("").astype(str)
    events_df = pd.read_csv(events_csv)

    # Invariant 1: no duplicate (embryo, cell, frame)
    assert not traj_df.duplicated(subset=["embryo", "cell", "frame"]).any()

    # Invariant 2: trajectories row count == sum of raw CD data rows
    if cfg.cd_dir.is_dir():
        raw_total = sum(len(read_cd(cfg.cd_dir / f"CD{emb}.txt")) for emb in cfg.embryos)
        assert len(traj_df) == raw_total

    # Invariant 3: end_reason == divided count == events row count
    assert int((cells_df["end_reason"] == "divided").sum()) == len(events_df)
    assert len(cells_df) == 14168
    assert len(events_df) == 7052

    # Invariant 4 & 5: foreign keys complete & both daughters share birth_frame
    cell_idx = cells_df.set_index(["embryo", "cell"])
    for ev in events_df.itertuples(index=False):
        d1_row = cell_idx.loc[(ev.embryo, ev.daughter_1)]
        d2_row = cell_idx.loc[(ev.embryo, ev.daughter_2)]
        assert d1_row["mother"] == ev.mother
        assert d2_row["mother"] == ev.mother
        assert int(d1_row["birth_frame"]) == int(d2_row["birth_frame"]) == int(ev.birth_frame)

    # T4 transform JSON checks
    for emb in cfg.embryos:
        tx = json.loads((cfg.derived_dir / "transforms" / f"{emb}.json").read_text(encoding="utf-8"))
        assert tx["rotation_orthogonality_err"] < 1e-6
        assert abs(tx["rotation_det"] - 1.0) < 1e-6
        assert tx["chirality"]["passed"] is True
        assert tx["affine_fit"]["scale_check_passed"] is True

    # T10 lineage reference checks (if generated)
    if ref_csv.is_file() and cfg.dataset_g_dir.is_dir():
        ref_df = pd.read_csv(ref_csv)
        valid_names = set(read_name_dictionary(cfg.dataset_g_dir / "name_dictionary.csv").values())
        assert set(ref_df["cell"]).issubset(valid_names)
        assert len(ref_df) == 1242
        assert int((ref_df["n_present"] == 17).sum()) == 744
        assert int(ref_df["n_ended_early"].sum()) == 56
