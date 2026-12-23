"""Volume targets, simulated feedback, and fold-specific kappa regression."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from embryo4d.audit import boundary_audit
from embryo4d.eval.three_arm_driver import ClockMismatch, ReplayDivergence, Schedule
from embryo4d.models.features import DT_MIN
from embryo4d.models.three_arm import (
    Divergence, N_SUB, Propagator, SharedFit, check_state, velocity,
)

KAPPA_MAX = 0.5 / DT_MIN


class InputStop(ValueError):
    """The experiment cannot continue with the supplied inputs."""


class FeedbackKeyError(RuntimeError):
    """Feedback names and the simulated state disagree."""


class TrajectoryFail(RuntimeError):
    def __init__(self, where, reason):
        self.where, self.reason = where, reason
        super().__init__(f"{where}: {reason}")


def start_counts(raw_t0, names, t0_names):
    labels, counts = np.unique(raw_t0[::2, ::2, ::2], return_counts=True)
    by_name = {}
    for label, count in zip(labels, counts, strict=True):
        if label > 0 and label in names:
            name = names[label]
            by_name[name] = by_name.get(name, 0.0) + float(count)
    if missing := set(t0_names) - by_name.keys():
        raise InputStop(f"no positive starting volume: {sorted(missing)}")
    return {name: by_name[name] for name in t0_names}


def g0(raw_t0):
    count = int(np.count_nonzero(raw_t0[::2, ::2, ::2] > 0))
    if count == 0:
        raise InputStop("empty starting foreground")
    return count


def share_table(vol_train, events_train, fold):
    if any(table.embryo.eq(fold).any() for table in (vol_train, events_train)):
        raise InputStop("share fit received held-out rows")
    return boundary_audit.split_prediction(boundary_audit.division_table(vol_train, events_train), fold)


def propagate_counts(start, batches, frame_t0, f50, shares):
    history = {frame_t0: start.copy()}
    missing = 0
    for fr in range(frame_t0, f50):
        counts = history[fr].copy()
        for mother, d1, d2, _ in batches.get(fr, ()):
            share = shares.get(mother, (np.nan, 0))[0]
            if not np.isfinite(share):
                share = 0.5
                missing += 1
            if mother not in history[fr] or d1 in counts or d2 in counts or d1 == d2 or mother not in counts:
                raise ClockMismatch(f"invalid target division at frame {fr}: {mother}, {d1}, {d2}")
            volume = counts.pop(mother)
            counts[d1] = volume * share
            counts[d2] = volume * (1.0 - share)
        history[fr + 1] = counts
    return history, missing


def solver_targets(nhat_fr, names):
    vals = np.array([nhat_fr[name] for name in names], dtype=np.float64)
    vals = np.maximum(1, np.floor(vals + 0.5))
    if not np.isfinite(vals).all() or (vals >= float(2**63)).any():
        raise InputStop("target counts cannot be represented as int64")
    return vals.astype(np.int64)


class FeedbackTable:
    def __init__(self, names, values):
        names = tuple(names)
        values = np.asarray(values, dtype=np.float64)
        if len(set(names)) != len(names) or values.shape != (len(names), 3):
            raise FeedbackKeyError("invalid feedback names or shape")
        self._values = dict(zip(names, values.copy(), strict=True))

    def check(self, names):
        keys = set(names)
        if len(keys) != len(names) or keys != self._values.keys():
            raise FeedbackKeyError("feedback names do not match state")

    def after_divide(self, batch):
        mothers = [mother for mother, _, _, _ in batch]
        daughters = [name for _, d1, d2, _ in batch for name in (d1, d2)]
        if (len(set(mothers)) != len(mothers) or not set(mothers) <= self._values.keys()
                or len(set(daughters)) != len(daughters) or set(daughters) & self._values.keys()):
            raise FeedbackKeyError("invalid mother or daughter in feedback table")
        for mother in mothers:
            del self._values[mother]
        self._values.update((name, np.zeros(3, dtype=np.float64)) for name in daughters)

    def vector(self, names):
        self.check(names)
        return np.array([self._values[name] for name in names], dtype=np.float64).reshape(-1, 3)


@dataclass(frozen=True)
class StepInfo:
    table: FeedbackTable
    status: str
    iterations: float = np.nan
    err_last: float = np.nan
    n_empty: float = np.nan
    seconds: float = np.nan


@dataclass(frozen=True)
class ReplayOut:
    positions: dict[int, np.ndarray]
    steps: list[dict]


class FeedbackPropagator:
    def __init__(self, fit: SharedFit, arm: str, kappa: float, c_fb: float, shell_points):
        assert arm in ("F", "N")
        self.base = Propagator(fit, "N")
        self.arm, self.kappa, self.c_fb = arm, kappa, c_fb
        self.shell_points = shell_points
        self.start = self.base.start
        self.divide = self.base.divide
        self.finish_step = self.base.finish_step

    def begin_step(self, state, nhat_fr):
        if self.arm == "N":
            return StepInfo(FeedbackTable(state.names, np.zeros_like(state.pos)), "skipped")
        from embryo4d.geometry import shape_feedback_geom as geom

        if nhat_fr is None or nhat_fr.keys() != set(state.names):
            raise ClockMismatch("volume target names do not match state")
        targets = solver_targets(nhat_fr, state.names)
        if geom.check_sites(state.pos):
            raise TrajectoryFail("begin_step", "bad_sites")
        solved = geom.solve(self.shell_points, state.pos, targets)
        if solved.status == "infeasible":
            failure = TrajectoryFail("begin_step", solved.status)
            failure.seconds = solved.seconds
            raise failure
        centers, sizes = geom.region_centroids(self.shell_points, solved.assigned, len(state.names))
        b = np.zeros_like(state.pos)
        nonempty = sizes > 0
        b[nonempty] = self.kappa * (centers[nonempty] - state.pos[nonempty])
        return StepInfo(FeedbackTable(state.names, b), solved.status, solved.iterations,
                        solved.err_last, int((~nonempty).sum()), solved.seconds)

    def substeps(self, state, t_next, n, table):
        v = np.array([velocity(self.base.fit, name) for name in state.names])
        bvec = table.vector(state.names)
        applied = []
        for _ in range(n):
            state.pos = state.pos + self.base.h * v
            check_state(state.pos, self.base.fit.half_widths, "free")
            disp = np.zeros_like(state.pos)
            state.pos = state.pos + self.base.c_arm * disp
            state.pos += 0.0
            state.pos = state.pos + self.c_fb * self.base.h * bvec
            state.pos += 0.0
            check_state(state.pos, self.base.fit.half_widths, "interact")
            state.substep += 1
            applied.append(self.c_fb * self.base.h * bvec.mean(axis=0))
        return applied


def replay_feedback(prop: FeedbackPropagator, sched: Schedule, traj_id: int, nhat=None) -> ReplayOut:
    frame, substep = sched.frame_t0, 0
    state = info = None
    steps = []
    try:
        state = prop.start(list(sched.t0_names), sched.t0_pos)
        if tuple(state.names) != sched.names_by_frame[frame] or state.pos.shape != (len(state.names), 3):
            raise ClockMismatch(f"initial state does not match schedule at frame {frame}")
        out = {frame: state.pos.copy()}
        for frame in range(sched.frame_t0, sched.f50):
            t_next = (frame + 1 - sched.frame_t0) * DT_MIN
            info = prop.begin_step(state, None if prop.arm == "N" or nhat is None else nhat.get(frame))
            first = prop.substeps(state, t_next, N_SUB // 2, info.table)
            batch = sched.batches.get(frame, ())
            if batch:
                try:
                    prop.divide(state, list(batch), sched.embryo, frame, traj_id)
                except ValueError as exc:
                    raise ClockMismatch(f"division at frame {frame}: {exc}") from exc
                info.table.after_divide(batch)
            second = prop.substeps(state, t_next, N_SUB // 2, info.table)
            prop.finish_step(state, t_next)
            if (tuple(state.names) != sched.names_by_frame[frame + 1]
                    or state.pos.shape != (len(state.names), 3)):
                raise ClockMismatch(f"state does not match schedule at frame {frame + 1}")
            out[frame + 1] = state.pos.copy()
            steps.append(_step_row(traj_id, frame, info, sum(first) + sum(second)))
            info = None
    except (Divergence, TrajectoryFail) as exc:
        if state is not None:
            if exc.where in {"free", "interact"}:
                substep = state.substep + 1
            elif exc.where == "divide":
                substep = N_SUB // 2
            elif exc.where == "project":
                substep = N_SUB
        if prop.arm == "F" and (info is not None or exc.where == "begin_step"):
            steps.append(_step_row(traj_id, frame, info, None, exc))
        failure = ReplayDivergence(prop.arm, sched.embryo, traj_id, frame, substep, exc.where, exc.reason)
        failure.steps = steps
        raise failure from exc
    return ReplayOut(out, steps)


def _step_row(traj_id, frame, info, applied, exc=None):
    applied = np.full(3, np.nan) if applied is None else applied
    return dict(traj_id=traj_id, frame=frame, status=info.status if info else exc.reason,
                iterations=info.iterations if info else np.nan, err_last=info.err_last if info else np.nan,
                n_empty=info.n_empty if info else np.nan,
                seconds=info.seconds if info else getattr(exc, "seconds", np.nan),
                applied_ap=applied[0], applied_lr=applied[1], applied_dv=applied[2])


def candidate_steps(traj):
    candidates = {}
    for embryo, rows in traj.loc[traj.t_min.ge(0.)].groupby("embryo", sort=True):
        frames = {fr: group.sort_values("cell") for fr, group in rows.groupby("frame", sort=True)}
        start = rows.loc[rows.t_min.eq(0.), "frame"].unique()
        f50 = next((fr for fr, group in frames.items() if len(group) >= 50), None)
        if len(start) != 1 or f50 is None:
            raise InputStop(f"{embryo}: missing f50 or no unique t0")
        eligible = []
        for fr in range(int(start[0]), int(f50) - 1):
            if fr not in frames or fr + 1 not in frames:
                continue
            before, after = frames[fr], frames[fr + 1]
            if not before.cell.is_unique or not after.cell.is_unique:
                continue
            if np.array_equal(before.cell.to_numpy(), after.cell.to_numpy()):
                eligible.append(fr)
        candidates[embryo] = eligible
    if candidates.keys() != set(traj.embryo):
        raise InputStop("embryo without nonnegative observation times")
    return candidates


_CACHE_FAILURES = ("infeasible", "bad_sites", "invalid_input", "empty_plan", "lt2_valid")


def fit_kappa(cache_sites, cache_steps, traj_train, fit, train_embryos):
    train = tuple(sorted(train_embryos))
    traj_train = traj_train.loc[traj_train.embryo.isin(train)]
    candidates = candidate_steps(traj_train)
    records, exclusions, counts = [], [], {}
    for embryo in train:
        obs = traj_train.loc[traj_train.embryo.eq(embryo)].set_index(["frame", "cell"])
        steps = cache_steps.loc[cache_steps.embryo.eq(embryo)].set_index("frame")
        sites = cache_sites.loc[cache_sites.embryo.eq(embryo)]
        if not steps.index.is_unique or set(steps.index) != set(candidates.get(embryo, ())):
            raise InputStop(f"{embryo}: cache steps differ from candidate steps")
        by_step = {fr: rows.set_index("cell") for fr, rows in sites.groupby("frame", sort=False)}
        excluded = dict.fromkeys(_CACHE_FAILURES, 0)
        kept = []
        for fr, step in steps.sort_index().iterrows():
            if step.status in _CACHE_FAILURES[:-1]:
                excluded[step.status] += 1
                continue
            if step.status not in {"converged", "not_converged"}:
                raise InputStop(f"invalid cache status: {step.status}")
            before, after = obs.loc[fr], obs.loc[fr + 1]
            row = by_step.get(fr)
            names = [] if row is None else sorted(set(row.index[row.n_points.gt(0)]) & set(before.index) & set(after.index))
            if len(names) < 2:
                excluded["lt2_valid"] += 1
                continue
            if not row.index.is_unique:
                raise InputStop(f"{embryo}/{fr}: duplicate cache sites")
            xyz = ["ap", "lr", "dv"]
            x0 = before.loc[names, xyz].to_numpy(dtype=np.float64)
            x1 = after.loc[names, xyz].to_numpy(dtype=np.float64)
            centers = row.loc[names, ["c_ap", "c_lr", "c_dv"]].to_numpy(dtype=np.float64)
            a = DT_MIN * (centers - x0)
            y = x1 - x0 - DT_MIN * np.array([velocity(fit, name) for name in names])
            a -= a.mean(axis=0)
            y -= y.mean(axis=0)
            if not np.isfinite(a).all() or not np.isfinite(y).all():
                raise InputStop(f"{embryo}/{fr}: nonfinite kappa regression input")
            kept.append(pd.DataFrame(dict(embryo=embryo, frame=fr, cell=names,
                                          a_ap=a[:, 0], a_lr=a[:, 1], a_dv=a[:, 2],
                                          y_ap=y[:, 0], y_lr=y[:, 1], y_dv=y[:, 2],
                                          adj_bg=row.loc[names, "adj_bg"].to_numpy())))
        if not kept:
            raise InputStop(f"{embryo}: no valid kappa steps")
        counts[embryo] = len(kept)
        for table in kept:
            records.append(table.assign(w=1.0 / (len(train) * len(kept) * len(table))))
        assert len(steps) == len(kept) + sum(excluded.values())
        exclusions.append(dict(embryo=embryo, n_candidate=len(steps), n_used=len(kept), **excluded))

    diag = pd.concat(records, ignore_index=True)
    a = diag[["a_ap", "a_lr", "a_dv"]].to_numpy()
    y = diag[["y_ap", "y_lr", "y_dv"]].to_numpy()
    w = diag.w.to_numpy()[:, None]
    den = np.sum(w * a**2)
    raw = float(np.sum(w * a * y) / den) if den != 0 else np.nan
    if den != 0 and not np.isfinite(raw):
        raise InputStop("nonfinite kappa coefficient")
    kappa = float(np.clip(raw, 0, KAPPA_MAX)) if den != 0 else 0.0
    base_rss = np.sum(w * y**2)
    rss = float(np.sum(w * (y - kappa * a)**2) / base_rss) if base_rss else np.nan
    return (dict(kappa_raw=raw, kappa=kappa, is_zero=kappa == 0.0, clipped=bool(raw > KAPPA_MAX),
                 n_rows=3 * len(diag), S_e=counts, rss_ratio=rss), diag, pd.DataFrame(exclusions))


def bitwise_equal(left, right):
    return left.shape == right.shape and left.dtype == right.dtype and left.tobytes() == right.tobytes()
