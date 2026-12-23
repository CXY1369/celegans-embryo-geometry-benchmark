"""Validate a lineage clock and give the propagator one division batch at a time."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from embryo4d.models.three_arm import Propagator

EVENT_COLUMNS = ("mother", "daughter_1", "daughter_2", "letter_axis", "mother_end_frame", "birth_frame")
Batch = tuple[tuple[str, str, str, str], ...]


class ClockMismatch(RuntimeError):
    """Shared input or event-clock mismatch."""


class ReplayDivergence(RuntimeError):
    def __init__(self, arm, embryo, traj_id, frame, substep, where, reason):
        self.arm = arm
        self.embryo = embryo
        self.traj_id = traj_id
        self.frame = frame
        self.substep = substep
        self.where = where
        self.reason = reason
        super().__init__(f"{arm} {embryo} trajectory {traj_id}, frame {frame}, substep {substep}: {where} {reason}")


def check_clock(names_by_frame: dict[int, list[str]], events6: pd.DataFrame,
                frame_t0: int, f50: int) -> dict[int, Batch]:
    first_50 = min((fr for fr, names in names_by_frame.items() if len(names) >= 50), default=None)
    if first_50 != f50 or frame_t0 > f50:
        raise ClockMismatch("f50 is not the first frame with at least 50 nuclei")

    named = {}
    for fr in range(frame_t0, f50 + 1):
        names = names_by_frame.get(fr)
        if names is None:
            raise ClockMismatch(f"missing frame {fr}")
        if any(not isinstance(name, str) or not name for name in names):
            raise ClockMismatch(f"missing nucleus name in frame {fr}")
        named[fr] = set(names)
        if len(named[fr]) != len(names):
            raise ClockMismatch(f"duplicate nucleus in frame {fr}")

    batches = {}
    for event in events6[list(EVENT_COLUMNS)].itertuples(index=False):
        fr = event.mother_end_frame
        if frame_t0 <= fr < f50:
            if fr not in named or event.birth_frame != fr + 1:
                raise ClockMismatch(f"invalid birth or division frame after {fr}")
            batches.setdefault(int(fr), []).append((event.mother, event.daughter_1, event.daughter_2, event.letter_axis))

    for fr in range(frame_t0, f50):
        before, after = named[fr], named[fr + 1]
        batch = batches.get(fr, ())
        mothers = [m for m, _, _, _ in batch]
        daughters = [d for _, d1, d2, _ in batch for d in (d1, d2)]
        if (len(set(mothers)) != len(mothers) or len(set(daughters)) != len(daughters)
                or set(daughters) & before or set(mothers) != before - after or set(daughters) != after - before):
            raise ClockMismatch(f"event batch does not match nucleus names at {fr} → {fr + 1}")

    return {fr: tuple(sorted(batch)) for fr, batch in sorted(batches.items())}


@dataclass(frozen=True)
class Schedule:
    embryo: str
    frame_t0: int
    f50: int
    t0_names: tuple[str, ...]
    t0_pos: np.ndarray
    batches: dict[int, Batch]
    names_by_frame: dict[int, tuple[str, ...]]


def build_schedule(embryo, embryo_traj, embryo_events, frame_t0, f50) -> Schedule:
    events6 = embryo_events[list(EVENT_COLUMNS)]
    names = embryo_traj[["frame", "cell"]]
    t0 = embryo_traj.loc[embryo_traj.frame.eq(frame_t0), ["cell", "ap", "lr", "dv"]].copy()
    names_by_frame = names.groupby("frame", sort=True).cell.agg(list).to_dict()
    batches = check_clock(names_by_frame, events6, frame_t0, f50)
    named = {fr: tuple(sorted(names_by_frame[fr])) for fr in range(frame_t0, f50 + 1)}
    t0 = t0.sort_values("cell")
    return Schedule(embryo, frame_t0, f50, tuple(t0.cell), t0[["ap", "lr", "dv"]].to_numpy(dtype=np.float64),
                    batches, named)


def replay(prop: "Propagator", sched: Schedule, traj_id: int) -> dict[int, np.ndarray]:
    from embryo4d.models.three_arm import DT_MIN, Divergence

    frame, substep = sched.frame_t0, 0
    state = None
    try:
        state = prop.start(list(sched.t0_names), sched.t0_pos)
        if tuple(state.names) != sched.names_by_frame[frame] or state.pos.shape != (len(state.names), 3):
            raise ClockMismatch(f"initial state does not match schedule at frame {frame}")
        out = {frame: state.pos.copy()}
        for frame in range(sched.frame_t0, sched.f50):
            t_next = (frame + 1 - sched.frame_t0) * DT_MIN
            prop.substeps(state, t_next, 4)
            batch = sched.batches.get(frame, ())
            if batch:
                try:
                    prop.divide(state, list(batch), sched.embryo, frame, traj_id)
                except ValueError as exc:
                    raise ClockMismatch(f"division at frame {frame}: {exc}") from exc
            prop.substeps(state, t_next, 4)
            prop.finish_step(state, t_next)
            if (tuple(state.names) != sched.names_by_frame[frame + 1]
                    or state.pos.shape != (len(state.names), 3)):
                raise ClockMismatch(f"state does not match schedule at frame {frame + 1}")
            out[frame + 1] = state.pos.copy()
    except Divergence as exc:
        if state is not None:
            if exc.where in {"free", "interact"}:
                substep = state.substep + 1
            elif exc.where == "divide":
                substep = 4
            elif exc.where == "project":
                substep = 8
        raise ReplayDivergence(prop.arm, sched.embryo, traj_id, frame, substep, exc.where, exc.reason) from exc
    return out
