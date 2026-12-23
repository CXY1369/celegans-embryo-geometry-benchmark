"""T5 & T10: Sulston lineage parsing, per-embryo cell/event tables, and merged reference lineage tree."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

# Fixed early / non-directional lineage definitions (M0 spec v1.0 Section 2)
# Maps cell -> (canonical_mother, canonical_sister, founder, generation, birth_axis)
SPECIAL_CELLS: dict[str, tuple[str, str, str, int, str]] = {
    "P0": ("", "", "", 0, "none"),
    "AB": ("P0", "P1", "AB", 1, "none"),
    "P1": ("P0", "AB", "", 1, "none"),
    "EMS": ("P1", "P2", "", 2, "none"),
    "P2": ("P1", "EMS", "", 2, "none"),
    "MS": ("EMS", "E", "MS", 3, "none"),
    "E": ("EMS", "MS", "E", 3, "none"),
    "C": ("P2", "P3", "C", 3, "none"),
    "P3": ("P2", "C", "", 3, "none"),
    "D": ("P3", "P4", "D", 4, "none"),
    "P4": ("P3", "D", "P4", 4, "none"),
    "Z2": ("P4", "Z3", "P4", 5, "none"),
    "Z3": ("P4", "Z2", "P4", 5, "none"),
}

# Fixed stem/founder divisions (sorted alphabetically)
FIXED_DIVISIONS: dict[str, tuple[str, str]] = {
    "P0": ("AB", "P1"),
    "P1": ("EMS", "P2"),
    "EMS": ("E", "MS"),
    "P2": ("C", "P3"),
    "P3": ("D", "P4"),
    "P4": ("Z2", "Z3"),
}

FOUNDER_BASE_GEN: dict[str, int] = {
    "AB": 1,
    "MS": 3,
    "E": 3,
    "C": 3,
    "D": 4,
}

# Ordered longest prefix first so "AB"/"MS" match before single-letter founders
FOUNDER_PREFIXES: tuple[str, ...] = ("AB", "MS", "E", "C", "D")

LETTER_TO_AXIS: dict[str, str] = {
    "a": "ap",
    "p": "ap",
    "l": "lr",
    "r": "lr",
    "d": "dv",
    "v": "dv",
}

COMPLEMENT_LETTER: dict[str, str] = {
    "a": "p",
    "p": "a",
    "l": "r",
    "r": "l",
    "d": "v",
    "v": "d",
}

VALID_DIRECTION_LETTERS = frozenset(LETTER_TO_AXIS.keys())


@dataclass(frozen=True)
class CellNameInfo:
    """Parsed Sulston lineage metadata for a cell name."""

    cell: str
    founder: str
    generation: int
    birth_axis: str
    inferred_mother: str
    inferred_sister: str


def parse_cell_name(cell: str) -> CellNameInfo:
    """Parse Sulston cell name into founder, generation, birth_axis, inferred mother & sister.

    Follows M0 spec v1.0 Section 2 exactly:
      - P0 = 0 (not in table), AB/P1 = 1, EMS/P2 = 2, MS/E/C/P3 = 3, D/P4 = 4, Z2/Z3 = 5
      - Each direction letter appended to AB/MS/E/C/D increments generation by 1
      - Founder is first encountered of {AB, MS, E, C, D, P4} tracing up; P1/EMS/P2/P3 -> ""
      - birth_axis is ap/lr/dv from last direction letter, or "none" for non-directional names
    """
    name = cell.strip()
    if name in SPECIAL_CELLS:
        mother, sister, founder, gen, axis = SPECIAL_CELLS[name]
        return CellNameInfo(
            cell=name,
            founder=founder,
            generation=gen,
            birth_axis=axis,
            inferred_mother=mother,
            inferred_sister=sister,
        )

    for prefix in FOUNDER_PREFIXES:
        if name.startswith(prefix) and len(name) > len(prefix):
            suffix = name[len(prefix) :]
            if all(ch in VALID_DIRECTION_LETTERS for ch in suffix):
                last = suffix[-1]
                mother = name[:-1]
                sister = name[:-1] + COMPLEMENT_LETTER[last]
                return CellNameInfo(
                    cell=name,
                    founder=prefix,
                    generation=FOUNDER_BASE_GEN[prefix] + len(suffix),
                    birth_axis=LETTER_TO_AXIS[last],
                    inferred_mother=mother,
                    inferred_sister=sister,
                )

    raise ValueError(f"Unrecognized Sulston cell name: {cell!r}")


def are_complementary_daughters(mother: str, d1: str, d2: str) -> bool:
    """Check T10 rule #2: daughter pair is either a fixed founder division or complementary a/p, l/r, d/v."""
    pair = tuple(sorted((d1, d2)))
    if mother in FIXED_DIVISIONS:
        return pair == FIXED_DIVISIONS[mother]
    if not (d1.startswith(mother) and d2.startswith(mother)):
        return False
    if len(d1) != len(mother) + 1 or len(d2) != len(mother) + 1:
        return False
    c1, c2 = d1[-1], d2[-1]
    return c1 in COMPLEMENT_LETTER and COMPLEMENT_LETTER[c1] == c2


@dataclass(frozen=True)
class EmbryoTablesResult:
    """Extracted cells and division events tables plus diagnostics for one embryo."""

    cells_df: pd.DataFrame
    events_df: pd.DataFrame
    single_daughter_divisions: list[dict[str, Any]]
    non_adjacent_divisions: list[dict[str, Any]]
    asynchronous_sister_births: list[dict[str, Any]]
    non_contiguous_cells: list[str]
    unrecognized_names: list[str]


def build_embryo_cells_and_events(
    embryo: str,
    traj_df: pd.DataFrame,
    frame_t0: int,
    dt_min: float,
) -> EmbryoTablesResult:
    """Build `cells.csv` and `events.csv` rows for a single embryo from its body-axis trajectory.

    `traj_df` must contain columns: `embryo`, `cell`, `frame`, `t_min`, `ap`, `lr`, `dv`.
    """
    if traj_df.empty:
        raise ValueError(f"{embryo}: empty trajectory DataFrame")

    max_frame = int(traj_df["frame"].max())

    # Group per-cell frame spans and first/last positions
    traj_sorted = traj_df.sort_values(["cell", "frame"], kind="mergesort")
    cell_spans: dict[str, dict[str, Any]] = {}
    non_contiguous: list[str] = []
    unrecognized: list[str] = []

    for cell, grp in traj_sorted.groupby("cell", sort=True):
        frames = grp["frame"].to_numpy(dtype=np.int64)
        b_frame = int(frames[0])
        e_frame = int(frames[-1])
        if len(frames) != (e_frame - b_frame + 1) or len(np.unique(frames)) != len(frames):
            non_contiguous.append(str(cell))
        try:
            info = parse_cell_name(str(cell))
        except ValueError:
            unrecognized.append(str(cell))
            info = CellNameInfo(
                cell=str(cell),
                founder="",
                generation=-1,
                birth_axis="none",
                inferred_mother="",
                inferred_sister="",
            )
        first_row = grp.iloc[0]
        last_row = grp.iloc[-1]
        cell_spans[str(cell)] = {
            "info": info,
            "birth_frame": b_frame,
            "end_frame": e_frame,
            "first_pos": (float(first_row["ap"]), float(first_row["lr"]), float(first_row["dv"])),
            "last_pos": (float(last_row["ap"]), float(last_row["lr"]), float(last_row["dv"])),
        }

    present_cells = set(cell_spans.keys())

    # Map each mother present in this embryo -> list of observed daughters
    daughters_by_mother: dict[str, list[str]] = {c: [] for c in present_cells}
    observed_mother: dict[str, str] = {}
    for cell, sp in cell_spans.items():
        m = sp["info"].inferred_mother
        if m and m in present_cells:
            daughters_by_mother[m].append(cell)
            observed_mother[cell] = m
        else:
            observed_mother[cell] = ""

    single_daughter_divisions: list[dict[str, Any]] = []
    non_adjacent_divisions: list[dict[str, Any]] = []
    asynchronous_sister_births: list[dict[str, Any]] = []

    div_t_by_mother: dict[str, float] = {}
    end_reason_by_cell: dict[str, str] = {}
    event_rows: list[dict[str, Any]] = []

    for cell in sorted(present_cells):
        sp = cell_spans[cell]
        ds = sorted(daughters_by_mother[cell])
        if len(ds) == 2:
            d1, d2 = ds[0], ds[1]
            sp1, sp2 = cell_spans[d1], cell_spans[d2]
            m_end = sp["end_frame"]
            b1, b2 = sp1["birth_frame"], sp2["birth_frame"]
            if b1 != b2:
                asynchronous_sister_births.append(
                    {"embryo": embryo, "mother": cell, "d1": d1, "b1": b1, "d2": d2, "b2": b2}
                )
            birth_frame = min(b1, b2)
            if b1 != m_end + 1 or b2 != m_end + 1:
                non_adjacent_divisions.append(
                    {
                        "embryo": embryo,
                        "mother": cell,
                        "mother_end_frame": m_end,
                        "d1": d1,
                        "d1_birth_frame": b1,
                        "d2": d2,
                        "d2_birth_frame": b2,
                    }
                )
            t_div = float((m_end + 0.5 - frame_t0) * dt_min)
            div_t_by_mother[cell] = t_div
            end_reason_by_cell[cell] = "divided"

            ax1 = sp1["info"].birth_axis
            ax2 = sp2["info"].birth_axis
            letter_axis = ax1 if ax1 == ax2 else "none"

            m_pos = sp["last_pos"]
            d1_pos = sp1["first_pos"]
            d2_pos = sp2["first_pos"]
            event_rows.append(
                {
                    "embryo": embryo,
                    "mother": cell,
                    "daughter_1": d1,
                    "daughter_2": d2,
                    "letter_axis": letter_axis,
                    "mother_end_frame": m_end,
                    "birth_frame": birth_frame,
                    "t_div_min": t_div,
                    "mother_end_ap": m_pos[0],
                    "mother_end_lr": m_pos[1],
                    "mother_end_dv": m_pos[2],
                    "d1_birth_ap": d1_pos[0],
                    "d1_birth_lr": d1_pos[1],
                    "d1_birth_dv": d1_pos[2],
                    "d2_birth_ap": d2_pos[0],
                    "d2_birth_lr": d2_pos[1],
                    "d2_birth_dv": d2_pos[2],
                }
            )
        elif len(ds) == 1:
            single_daughter_divisions.append(
                {"embryo": embryo, "mother": cell, "daughter": ds[0]}
            )
            end_reason_by_cell[cell] = "recording_end" if sp["end_frame"] == max_frame else "no_daughters"
        elif len(ds) == 0:
            end_reason_by_cell[cell] = "recording_end" if sp["end_frame"] == max_frame else "no_daughters"
        else:
            raise ValueError(f"{embryo}: mother {cell} has {len(ds)} observed daughters: {ds}")

    cell_rows: list[dict[str, Any]] = []
    for cell in sorted(present_cells):
        sp = cell_spans[cell]
        info = sp["info"]
        mother = observed_mother[cell]
        # Only set birth_t_min when mother actually had a valid 2-daughter division
        birth_t = div_t_by_mother.get(mother, np.nan) if mother else np.nan
        div_t = div_t_by_mother.get(cell, np.nan)
        cycle = float(div_t - birth_t) if (not np.isnan(birth_t) and not np.isnan(div_t)) else np.nan
        cell_rows.append(
            {
                "embryo": embryo,
                "cell": cell,
                "mother": mother,
                "founder": info.founder,
                "generation": info.generation,
                "birth_axis": info.birth_axis,
                "birth_frame": sp["birth_frame"],
                "end_frame": sp["end_frame"],
                "birth_t_min": birth_t,
                "div_t_min": div_t,
                "cycle_min": cycle,
                "end_reason": end_reason_by_cell[cell],
            }
        )

    cells_cols = [
        "embryo",
        "cell",
        "mother",
        "founder",
        "generation",
        "birth_axis",
        "birth_frame",
        "end_frame",
        "birth_t_min",
        "div_t_min",
        "cycle_min",
        "end_reason",
    ]
    events_cols = [
        "embryo",
        "mother",
        "daughter_1",
        "daughter_2",
        "letter_axis",
        "mother_end_frame",
        "birth_frame",
        "t_div_min",
        "mother_end_ap",
        "mother_end_lr",
        "mother_end_dv",
        "d1_birth_ap",
        "d1_birth_lr",
        "d1_birth_dv",
        "d2_birth_ap",
        "d2_birth_lr",
        "d2_birth_dv",
    ]
    cells_df = pd.DataFrame(cell_rows, columns=cells_cols)
    events_df = pd.DataFrame(event_rows, columns=events_cols)
    if not events_df.empty:
        events_df = events_df.sort_values(["t_div_min", "mother"], kind="mergesort").reset_index(drop=True)

    return EmbryoTablesResult(
        cells_df=cells_df,
        events_df=events_df,
        single_daughter_divisions=single_daughter_divisions,
        non_adjacent_divisions=non_adjacent_divisions,
        asynchronous_sister_births=asynchronous_sister_births,
        non_contiguous_cells=non_contiguous,
        unrecognized_names=unrecognized,
    )


@dataclass(frozen=True)
class LineageReferenceResult:
    """Merged 17-embryo reference lineage tree and T10 validation checks."""

    lineage_df: pd.DataFrame
    inconsistent_mothers: list[dict[str, Any]]  # Check 1
    non_complementary_divisions: list[dict[str, Any]]  # Check 2
    missing_from_name_dict: list[str]  # Check 3
    name_inference_mismatches: list[dict[str, Any]]  # Check 4
    ended_early_vs_fate_h: list[dict[str, Any]]  # Check 5


def build_lineage_reference(
    cells_df: pd.DataFrame,
    events_df: pd.DataFrame,
    name_dict_names: set[str],
    sample04_fate_h: dict[str, str],
) -> LineageReferenceResult:
    """Build T10 `lineage_reference.csv` by merging 17 embryos and running all 5 checks."""
    # Map mother -> set of observed (d1, d2) pairs across embryos
    mother_to_pairs: dict[str, set[tuple[str, str]]] = {}
    for row in events_df.itertuples(index=False):
        pair = tuple(sorted((str(row.daughter_1), str(row.daughter_2))))
        mother_to_pairs.setdefault(str(row.mother), set()).add(pair)

    # Check 1: every mother has identical daughter pair across all embryos
    inconsistent_mothers: list[dict[str, Any]] = []
    mother_daughters: dict[str, tuple[str, str]] = {}
    for mother, pairs in sorted(mother_to_pairs.items()):
        if len(pairs) > 1:
            inconsistent_mothers.append({"mother": mother, "pairs": [list(p) for p in sorted(pairs)]})
        mother_daughters[mother] = sorted(pairs)[0]

    # Check 2: every daughter pair is complementary (or fixed founder division)
    non_complementary: list[dict[str, Any]] = []
    for mother, (d1, d2) in sorted(mother_daughters.items()):
        if not are_complementary_daughters(mother, d1, d2):
            non_complementary.append({"mother": mother, "d1": d1, "d2": d2})

    # Record actual CD-observed mother and sister for every cell
    observed_mother_sets: dict[str, set[str]] = {}
    observed_sister_sets: dict[str, set[str]] = {}
    for row in events_df.itertuples(index=False):
        m = str(row.mother)
        d1, d2 = str(row.daughter_1), str(row.daughter_2)
        observed_mother_sets.setdefault(d1, set()).add(m)
        observed_mother_sets.setdefault(d2, set()).add(m)
        observed_sister_sets.setdefault(d1, set()).add(d2)
        observed_sister_sets.setdefault(d2, set()).add(d1)

    all_cells = sorted(cells_df["cell"].astype(str).unique().tolist())

    # Check 3: all names in name_dictionary
    missing_from_dict = sorted(c for c in all_cells if c not in name_dict_names)

    # Build reference rows & Check 4 (compare CD mother/sister vs name-inferred)
    rows: list[dict[str, Any]] = []
    name_mismatches: list[dict[str, Any]] = []

    grouped = cells_df.groupby("cell", sort=True)
    for cell in all_cells:
        grp = grouped.get_group(cell)
        info = parse_cell_name(cell)

        obs_m_set = observed_mother_sets.get(cell, set())
        obs_s_set = observed_sister_sets.get(cell, set())
        cd_mother = sorted(obs_m_set)[0] if len(obs_m_set) == 1 else (";".join(sorted(obs_m_set)) if obs_m_set else "")
        cd_sister = sorted(obs_s_set)[0] if len(obs_s_set) == 1 else (";".join(sorted(obs_s_set)) if obs_s_set else "")

        if cd_mother != info.inferred_mother or cd_sister != info.inferred_sister:
            name_mismatches.append(
                {
                    "cell": cell,
                    "cd_mother": cd_mother,
                    "inferred_mother": info.inferred_mother,
                    "cd_sister": cd_sister,
                    "inferred_sister": info.inferred_sister,
                }
            )

        daughters_tuple = mother_daughters.get(cell)
        daughters_str = f"{daughters_tuple[0]};{daughters_tuple[1]}" if daughters_tuple else ""

        n_present = int(len(grp))
        n_divided = int((grp["end_reason"] == "divided").sum())
        n_ended_early = int((grp["end_reason"] == "no_daughters").sum())

        div_vals = grp["div_t_min"].dropna().to_numpy(dtype=np.float64)
        cyc_vals = grp["cycle_min"].dropna().to_numpy(dtype=np.float64)

        div_median = float(np.median(div_vals)) if len(div_vals) > 0 else np.nan
        cyc_median = float(np.median(cyc_vals)) if len(cyc_vals) > 0 else np.nan

        fate_h = sample04_fate_h.get(cell, "")

        rows.append(
            {
                "cell": cell,
                "mother": cd_mother,
                "sister": cd_sister,
                "founder": info.founder,
                "generation": info.generation,
                "birth_axis": info.birth_axis,
                "daughters": daughters_str,
                "n_present": n_present,
                "n_divided": n_divided,
                "n_ended_early": n_ended_early,
                "div_t_min_median": div_median,
                "div_t_min_n": int(len(div_vals)),
                "cycle_min_median": cyc_median,
                "cycle_min_n": int(len(cyc_vals)),
                "fate_H": fate_h,
            }
        )

    lineage_df = pd.DataFrame(rows)
    lineage_df = lineage_df.sort_values(["generation", "founder", "cell"], kind="mergesort").reset_index(drop=True)

    # Check 5: cross-list n_ended_early > 0 with fate_H
    ended_early = lineage_df[lineage_df["n_ended_early"] > 0]
    ended_early_records = [
        {
            "cell": str(r.cell),
            "founder": str(r.founder),
            "generation": int(r.generation),
            "n_present": int(r.n_present),
            "n_divided": int(r.n_divided),
            "n_ended_early": int(r.n_ended_early),
            "fate_H": str(r.fate_H),
        }
        for r in ended_early.itertuples(index=False)
    ]

    return LineageReferenceResult(
        lineage_df=lineage_df,
        inconsistent_mothers=inconsistent_mothers,
        non_complementary_divisions=non_complementary,
        missing_from_name_dict=missing_from_dict,
        name_inference_mismatches=name_mismatches,
        ended_early_vs_fate_h=ended_early_records,
    )
