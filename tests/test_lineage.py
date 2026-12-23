"""Unit tests for T5 Sulston naming, event extraction, and T10 reference lineage checks."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from embryo4d.events.lineage import (
    are_complementary_daughters,
    build_embryo_cells_and_events,
    build_lineage_reference,
    parse_cell_name,
)


@pytest.mark.parametrize(
    ("cell", "founder", "generation", "birth_axis"),
    [
        ("ABplpa", "AB", 5, "ap"),
        ("MSaap", "MS", 6, "ap"),
        ("Ea", "E", 4, "ap"),
        ("Cpppp", "C", 7, "ap"),
        ("Z2", "P4", 5, "none"),
        ("EMS", "", 2, "none"),
        ("AB", "AB", 1, "none"),
        ("P1", "", 1, "none"),
        ("P2", "", 2, "none"),
        ("P3", "", 3, "none"),
        ("P4", "P4", 4, "none"),
        ("D", "D", 4, "none"),
        ("Z3", "P4", 5, "none"),
        ("ABal", "AB", 3, "lr"),
        ("ABplp", "AB", 4, "ap"),
        ("MSaad", "MS", 6, "dv"),
    ],
)
def test_parse_cell_name_spec_table(
    cell: str, founder: str, generation: int, birth_axis: str
) -> None:
    info = parse_cell_name(cell)
    assert info.founder == founder
    assert info.generation == generation
    assert info.birth_axis == birth_axis


def test_are_complementary_daughters() -> None:
    assert are_complementary_daughters("ABa", "ABal", "ABar") is True
    assert are_complementary_daughters("ABal", "ABala", "ABalp") is True
    assert are_complementary_daughters("MSaa", "MSaad", "MSaav") is True
    assert are_complementary_daughters("EMS", "E", "MS") is True
    assert are_complementary_daughters("P4", "Z2", "Z3") is True
    assert are_complementary_daughters("ABa", "ABaa", "ABal") is False


def test_synthetic_cd_event_extraction_crosses_t0_and_root_cells() -> None:
    """Test event extraction on synthetic CD with root cells, division across t0, early end, and single-daughter."""
    dt = 1.390
    frame_t0 = 2

    # Frame 1-2: root 4-cell stage {ABa, ABp, EMS, P2} (no mother recorded)
    # ABa divides across t0 (end_frame=2, daughters ABal & ABar born at frame 3)
    # ABal divides at end_frame=4 into ABala & ABalp at frame 5 (complete cycle!)
    # ABar disappears early at frame 3 (no_daughters, recording ends at frame 5)
    # EMS has only one daughter E at frame 4 (single-daughter division -> excluded from events)
    # P2 survives to recording_end (frame 5)
    # ABp survives to recording_end (frame 5)
    rows = []

    def add(cell: str, frame: int, pos: tuple[float, float, float]) -> None:
        rows.append(
            {
                "embryo": "Syn01",
                "cell": cell,
                "frame": frame,
                "t_min": (frame - frame_t0) * dt,
                "ap": pos[0],
                "lr": pos[1],
                "dv": pos[2],
            }
        )

    for f in (1, 2):
        add("ABa", f, (-15.0, 0.0, 0.0))
    for f in (1, 2, 3, 4, 5):
        add("ABp", f, (0.0, 0.0, 8.0))
        add("P2", f, (19.0, 0.0, 0.0))
    for f in (1, 2, 3):
        add("EMS", f, (0.0, 0.0, -8.0))
    for f in (4, 5):
        add("E", f, (2.0, 0.0, -8.0))  # single daughter of EMS
    for f in (3, 4):
        add("ABal", f, (-16.0, -3.0, 1.0))
    add("ABar", 3, (-14.0, 3.0, 1.0))  # disappears early (no_daughters)
    add("ABala", 5, (-18.0, -3.0, 1.0))
    add("ABalp", 5, (-14.0, -3.0, 1.0))

    traj_df = pd.DataFrame(rows)
    res = build_embryo_cells_and_events("Syn01", traj_df, frame_t0=frame_t0, dt_min=dt)

    # Single-daughter division of EMS -> E reported and excluded from events
    assert len(res.single_daughter_divisions) == 1
    assert res.single_daughter_divisions[0]["mother"] == "EMS"
    assert len(res.events_df) == 2

    # Check ABa division crossing t0: mother_end_frame=2, birth_frame=3, t_div_min=0.5*dt
    ev_aba = res.events_df[res.events_df["mother"] == "ABa"].iloc[0]
    assert ev_aba["daughter_1"] == "ABal"
    assert ev_aba["daughter_2"] == "ABar"
    assert ev_aba["letter_axis"] == "lr"
    assert int(ev_aba["mother_end_frame"]) == 2
    assert int(ev_aba["birth_frame"]) == 3
    assert np.isclose(ev_aba["t_div_min"], 0.5 * dt)

    cells = res.cells_df.set_index("cell")
    # Root cells have empty mother and NaN birth_t_min
    assert cells.loc["ABa", "mother"] == ""
    assert np.isnan(cells.loc["ABa", "birth_t_min"])
    assert cells.loc["ABa", "end_reason"] == "divided"

    # ABal has complete cycle: birth at 0.5*dt, div at 2.5*dt -> cycle = 2*dt
    assert cells.loc["ABal", "mother"] == "ABa"
    assert np.isclose(cells.loc["ABal", "birth_t_min"], 0.5 * dt)
    assert np.isclose(cells.loc["ABal", "div_t_min"], 2.5 * dt)
    assert np.isclose(cells.loc["ABal", "cycle_min"], 2.0 * dt)

    # ABar ended early
    assert cells.loc["ABar", "end_reason"] == "no_daughters"
    assert np.isnan(cells.loc["ABar", "div_t_min"])
    assert np.isnan(cells.loc["ABar", "cycle_min"])

    # P2 survived to recording_end
    assert cells.loc["P2", "end_reason"] == "recording_end"

    # Table invariants
    assert int((res.cells_df["end_reason"] == "divided").sum()) == len(res.events_df)

    # T10 lineage reference smoke test on synthetic embryo
    ref = build_lineage_reference(
        res.cells_df,
        res.events_df,
        name_dict_names=set(res.cells_df["cell"].tolist()),
        sample04_fate_h={"ABar": "Death"},
    )
    assert ref.inconsistent_mothers == []
    assert ref.non_complementary_divisions == []
    assert ref.missing_from_name_dict == []
    ref_idx = ref.lineage_df.set_index("cell")
    assert ref_idx.loc["ABa", "daughters"] == "ABal;ABar"
    assert ref_idx.loc["ABar", "fate_H"] == "Death"
    assert int(ref_idx.loc["ABar", "n_ended_early"]) == 1
