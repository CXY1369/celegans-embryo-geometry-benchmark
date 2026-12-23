"""§2.4-2.5: B1 anonymization (founder-known, direction-letter-unknown) and strictly causal reveal driver."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Any, Iterator

import numpy as np
import pandas as pd

# Exact known names in B1 per M1 spec v1.0 §2.5:
# t0 founders {ABa, ABp, EMS, P2} + fixed-identity daughters {EMS, P2, MS, E, C, P3, D, P4}.
KNOWN_B1_NAMES: frozenset[str] = frozenset(
    {"ABa", "ABp", "EMS", "P2", "MS", "E", "C", "P3", "D", "P4"}
)
T0_FOUNDERS: tuple[str, ...] = ("ABa", "ABp", "EMS", "P2")

# Fixed-identity divisions whose daughters keep known names (not swappable in B1)
FIXED_IDENTITY_DIVISIONS: dict[str, tuple[str, str]] = {
    "P1": ("EMS", "P2"),
    "EMS": ("E", "MS"),
    "P2": ("C", "P3"),
    "P3": ("D", "P4"),
}

_B1_KEY_PATTERN = re.compile(r"^(ABa|ABp|EMS|P2|MS|E|C|P3|D|P4)(\.c[01])*$")


def is_valid_b1_key(key: str) -> bool:
    """Return True iff `key` conforms strictly to §2.5 B1 anonymous key format."""
    return bool(_B1_KEY_PATTERN.match(str(key)))


def is_swappable_division(mother_true: str, letter_axis: str) -> bool:
    """Return True iff division of `mother_true` is swappable (anonymous c0/c1) in B1."""
    if mother_true in FIXED_IDENTITY_DIVISIONS or mother_true == "AB":
        return False
    return str(letter_axis) in ("ap", "lr", "dv") or str(mother_true) == "P4"


def _deterministic_pair_flip(base_seed: int, embryo: str, mother: str) -> bool:
    """Deterministic seeded coin flip keyed by `(base_seed, embryo, mother)` (NOT alphabetical)."""
    h = hashlib.sha256(f"{int(base_seed)}|{embryo}|{mother}".encode("utf-8")).digest()
    val = int.from_bytes(h[:8], "little")
    rng = np.random.default_rng(val)
    return bool(rng.integers(0, 2))


@dataclass(frozen=True)
class EmbryoAnonymization:
    """Private evaluator-side bijection between true Sulston names and B1 anonymous keys for one embryo."""

    embryo: str
    true_to_anon: dict[str, str]
    anon_to_true: dict[str, str]
    true_children: dict[str, tuple[str, str]]
    anon_children: dict[str, tuple[str, str]]
    swappable_true_mothers: frozenset[str]
    swappable_anon_mothers: frozenset[str]
    fixed_true_mothers: frozenset[str]
    coin_flips: dict[str, bool]  # mother_true -> True if (d1->c1, d2->c0), False if (d1->c0, d2->c1)


def anonymize_embryo(
    embryo: str,
    embryo_events_df: pd.DataFrame,
    base_seed: int,
) -> EmbryoAnonymization:
    """Build B1 anonymous keys starting from t0 founders {ABa, ABp, EMS, P2} for one embryo."""
    ev_post = embryo_events_df[embryo_events_df["t_div_min"] > 0.0].sort_values(
        ["t_div_min", "mother"], kind="mergesort"
    )

    true_to_anon: dict[str, str] = {c: c for c in T0_FOUNDERS}
    anon_to_true: dict[str, str] = {c: c for c in T0_FOUNDERS}
    true_children: dict[str, tuple[str, str]] = {}
    anon_children: dict[str, tuple[str, str]] = {}
    swappable_true: set[str] = set()
    swappable_anon: set[str] = set()
    fixed_true: set[str] = set()
    coin_flips: dict[str, bool] = {}

    for row in ev_post.itertuples(index=False):
        m_true = str(row.mother)
        d1 = str(row.daughter_1)
        d2 = str(row.daughter_2)
        axis = str(row.letter_axis)
        if m_true not in true_to_anon:
            raise KeyError(f"{embryo}: mother {m_true} appeared before its own birth in post-t0 events")
        m_anon = true_to_anon[m_true]
        true_children[m_true] = (d1, d2)

        if m_true in FIXED_IDENTITY_DIVISIONS:
            fixed_true.add(m_true)
            true_to_anon[d1] = d1
            true_to_anon[d2] = d2
            anon_to_true[d1] = d1
            anon_to_true[d2] = d2
            anon_children[m_anon] = (d1, d2)
        elif is_swappable_division(m_true, axis):
            swappable_true.add(m_true)
            swappable_anon.add(m_anon)
            flip = _deterministic_pair_flip(base_seed, embryo, m_true)
            coin_flips[m_true] = flip
            a0 = f"{m_anon}.c0"
            a1 = f"{m_anon}.c1"
            if flip:
                true_to_anon[d1] = a1
                true_to_anon[d2] = a0
                anon_to_true[a0] = d2
                anon_to_true[a1] = d1
            else:
                true_to_anon[d1] = a0
                true_to_anon[d2] = a1
                anon_to_true[a0] = d1
                anon_to_true[a1] = d2
            anon_children[m_anon] = (a0, a1)
        else:
            raise ValueError(f"{embryo}: unexpected division {m_true} -> ({d1}, {d2}) axis={axis}")

    for k in anon_to_true:
        if not is_valid_b1_key(k):
            raise RuntimeError(f"{embryo}: generated invalid B1 anonymous key {k!r}")

    return EmbryoAnonymization(
        embryo=str(embryo),
        true_to_anon=true_to_anon,
        anon_to_true=anon_to_true,
        true_children=true_children,
        anon_children=anon_children,
        swappable_true_mothers=frozenset(swappable_true),
        swappable_anon_mothers=frozenset(swappable_anon),
        fixed_true_mothers=frozenset(fixed_true),
        coin_flips=coin_flips,
    )


def anonymize_training_tables(
    traj_df: pd.DataFrame,
    cells_df: pd.DataFrame,
    events_df: pd.DataFrame,
    base_seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, EmbryoAnonymization]]:
    """Independently anonymize each training embryo for B1 mode and strip direction-letter columns.

    Drops pre-t0 cells (`AB`, `P1`) and pre-t0 divisions (`t_div_min <= 0`) so that ONLY §2.5 known
    names and `c0`/`c1` suffixes appear in any B1 training table.
    """
    anon_maps: dict[str, EmbryoAnonymization] = {}
    traj_parts: list[pd.DataFrame] = []
    cells_parts: list[pd.DataFrame] = []
    events_parts: list[pd.DataFrame] = []

    for emb in sorted(traj_df["embryo"].astype(str).unique().tolist()):
        et = traj_df[traj_df["embryo"] == emb]
        ec = cells_df[cells_df["embryo"] == emb]
        ee = events_df[events_df["embryo"] == emb]
        amap = anonymize_embryo(emb, ee, base_seed=base_seed)
        anon_maps[emb] = amap
        t2a = amap.true_to_anon

        # Filter trajectories to post-t0 cells present in t2a and t_min >= 0
        et_sub = et[(et["t_min"] >= 0.0) & (et["cell"].isin(t2a))].copy()
        et_sub["cell"] = et_sub["cell"].map(t2a)
        traj_parts.append(et_sub)

        # Filter cells to those in t2a, strip birth_axis (letter direction)
        ec_sub = ec[ec["cell"].isin(t2a)].copy()
        ec_sub["cell"] = ec_sub["cell"].map(t2a)
        ec_sub["mother"] = ec_sub["mother"].fillna("").map(lambda m: t2a.get(str(m), ""))
        ec_sub["birth_axis"] = "anonymous"
        cells_parts.append(ec_sub)

        # Filter events to post-t0 divisions, remap mother and daughters, keep c0 as daughter_1 and c1 as daughter_2
        ee_sub = ee[(ee["t_div_min"] > 0.0) & (ee["mother"].isin(t2a))].copy()
        new_rows: list[dict[str, Any]] = []
        for r in ee_sub.itertuples(index=False):
            m_t = str(r.mother)
            d1_t = str(r.daughter_1)
            d2_t = str(r.daughter_2)
            m_a = t2a[m_t]
            d1_a = t2a[d1_t]
            d2_a = t2a[d2_t]
            # Order so daughter_1 < daughter_2 in anonymous keys (c0 before c1 for swappable)
            if d1_a <= d2_a:
                da1, da2 = d1_a, d2_a
                p1 = (r.d1_birth_ap, r.d1_birth_lr, r.d1_birth_dv)
                p2 = (r.d2_birth_ap, r.d2_birth_lr, r.d2_birth_dv)
            else:
                da1, da2 = d2_a, d1_a
                p1 = (r.d2_birth_ap, r.d2_birth_lr, r.d2_birth_dv)
                p2 = (r.d1_birth_ap, r.d1_birth_lr, r.d1_birth_dv)
            new_rows.append(
                {
                    "embryo": emb,
                    "mother": m_a,
                    "daughter_1": da1,
                    "daughter_2": da2,
                    "letter_axis": "fixed" if m_t in FIXED_IDENTITY_DIVISIONS else "anonymous",
                    "mother_end_frame": int(r.mother_end_frame),
                    "birth_frame": int(r.birth_frame),
                    "t_div_min": float(r.t_div_min),
                    "mother_end_ap": float(r.mother_end_ap),
                    "mother_end_lr": float(r.mother_end_lr),
                    "mother_end_dv": float(r.mother_end_dv),
                    "d1_birth_ap": float(p1[0]),
                    "d1_birth_lr": float(p1[1]),
                    "d1_birth_dv": float(p1[2]),
                    "d2_birth_ap": float(p2[0]),
                    "d2_birth_lr": float(p2[1]),
                    "d2_birth_dv": float(p2[2]),
                }
            )
        events_parts.append(pd.DataFrame(new_rows, columns=events_df.columns))

    return (
        pd.concat(traj_parts, ignore_index=True),
        pd.concat(cells_parts, ignore_index=True),
        pd.concat(events_parts, ignore_index=True),
        anon_maps,
    )


@dataclass(frozen=True)
class CausalDivisionEvent:
    """A single division event revealed at exact time `t_min` (zero future info)."""

    t_min: float
    mother_key: str
    daughter_keys: tuple[str, str]
    is_fixed_identity: bool
    mother_generation: int
    daughter_generation: int


@dataclass(frozen=True)
class CausalEvalQuery:
    """Evaluation timestamp query revealed at exact time `t_min`."""

    t_min: float
    stage_min: int | None
    frame: int
    active_keys: tuple[str, ...]


@dataclass(frozen=True)
class CausalDisappearEvent:
    """Early disappearance (`no_daughters`) revealed at exact time `t_min`."""

    t_min: float
    cell_key: str


CausalEvent = CausalDivisionEvent | CausalEvalQuery | CausalDisappearEvent


def build_b1_causal_stream(
    embryo: str,
    embryo_traj_df: pd.DataFrame,
    embryo_cells_df: pd.DataFrame,
    embryo_events_df: pd.DataFrame,
    eval_frames: list[tuple[int | None, int, float]],  # (stage_min_or_None, frame, t_min)
    anon_map: EmbryoAnonymization,
    frame: str = "centered",
) -> tuple[dict[str, np.ndarray], dict[str, int], tuple[CausalEvent, ...]]:
    """Construct evaluator-owned B1 state and an ordered event stream.

    `t0_state` contains ONLY the 4 founder positions at `t_min == 0.0` (in `centered` or `fixed` frame).
    The returned event tuple remains in the evaluator; it must be pushed one event at a time to
    `BaseGenerator.start_b1(...).on_event(...)` and is never passed to a generator or handler.
    """
    t2a = anon_map.true_to_anon

    # Extract t0 state (4 founders)
    t0_rows = embryo_traj_df[embryo_traj_df["t_min"] == 0.0]
    t0_pts = t0_rows[["ap", "lr", "dv"]].to_numpy(dtype=np.float64)
    if frame == "centered":
        t0_pts = t0_pts - t0_pts.mean(axis=0, keepdims=True)
    elif frame != "fixed":
        raise ValueError(f"Unknown frame: {frame!r}")

    t0_state: dict[str, np.ndarray] = {}
    t0_gens: dict[str, int] = {}
    for c_name, pt in zip(t0_rows["cell"].astype(str).tolist(), t0_pts):
        ak = t2a[c_name]
        t0_state[ak] = pt
        t0_gens[ak] = 2

    max_eval_t = max(t for _, _, t in eval_frames) if eval_frames else 0.0
    gen_by_cell = {
        str(r.cell): int(r.generation)
        for r in embryo_cells_df[["cell", "generation"]].itertuples(index=False)
    }

    # Priority at equal timestamps: 0 = division, 1 = disappear, 2 = eval query
    # Note: division times are half-frames ((m+0.5-t0)*dt), eval frames are integer frames ((f-t0)*dt),
    # so divisions and eval queries never collide in practice.
    scheduled: list[tuple[float, int, str, CausalEvent]] = []

    # 1. Post-t0 divisions up to max_eval_t
    ev_post = embryo_events_df[
        (embryo_events_df["t_div_min"] > 0.0) & (embryo_events_df["t_div_min"] <= max_eval_t + 1e-9)
    ].sort_values(["t_div_min", "mother"], kind="mergesort")

    for r in ev_post.itertuples(index=False):
        m_true = str(r.mother)
        d1_true = str(r.daughter_1)
        d2_true = str(r.daughter_2)
        m_anon = t2a[m_true]
        d_keys = tuple(sorted((t2a[d1_true], t2a[d2_true])))
        m_gen = gen_by_cell[m_true]
        ev = CausalDivisionEvent(
            t_min=float(r.t_div_min),
            mother_key=m_anon,
            daughter_keys=(d_keys[0], d_keys[1]),
            is_fixed_identity=(m_true in FIXED_IDENTITY_DIVISIONS),
            mother_generation=m_gen,
            daughter_generation=m_gen + 1,
        )
        scheduled.append((ev.t_min, 0, m_anon, ev))

    # 2. Early disappearances (`no_daughters`) up to max_eval_t
    frame_t_map = embryo_traj_df.groupby("frame")["t_min"].first().to_dict()
    no_d = embryo_cells_df[embryo_cells_df["end_reason"] == "no_daughters"]
    for r in no_d.itertuples(index=False):
        c_true = str(r.cell)
        if c_true not in t2a:
            continue
        t_dis = float(frame_t_map[int(r.end_frame)]) + 0.5 * 1.390
        if 0.0 < t_dis <= max_eval_t + 1e-9:
            ak = t2a[c_true]
            ev = CausalDisappearEvent(t_min=t_dis, cell_key=ak)
            scheduled.append((ev.t_min, 1, ak, ev))

    # 3. Eval queries (only listing currently active anonymous keys at that frame)
    for stage_min, fr, t_eval in eval_frames:
        f_cells = embryo_traj_df.loc[embryo_traj_df["frame"] == int(fr), "cell"].astype(str).tolist()
        active_anon = tuple(sorted(t2a[c] for c in f_cells if c in t2a))
        ev = CausalEvalQuery(
            t_min=float(t_eval),
            stage_min=int(stage_min) if stage_min is not None else None,
            frame=int(fr),
            active_keys=active_anon,
        )
        scheduled.append((ev.t_min, 2, f"{int(fr):06d}", ev))

    scheduled.sort(key=lambda item: (item[0], item[1], item[2]))
    events_only = [item[3] for item in scheduled]

    return (
        {k: v.copy() for k, v in t0_state.items()},
        dict(t0_gens),
        tuple(events_only),
    )
