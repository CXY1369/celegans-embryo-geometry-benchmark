"""Frozen fold, random-stream, and decision rules for fold-0 internal CV."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite, nan
from pathlib import Path
from statistics import mean
from typing import TYPE_CHECKING, Sequence

import numpy as np

if TYPE_CHECKING:
    from embryo4d.eval.harness_m2 import HarnessData


CV_SEED = 20261202
CV_I0 = (
    "Sample05", "Sample06", "Sample07", "Sample09", "Sample10", "Sample11", "Sample12",
    "Sample13", "Sample14", "Sample15", "Sample16", "Sample17", "Sample19",
)
CV_HOLDOUT = {
    1: ("Sample06", "Sample12", "Sample15", "Sample19"),
    2: ("Sample07", "Sample11", "Sample16", "Sample17"),
    3: ("Sample05", "Sample09", "Sample10", "Sample13", "Sample14"),
}
STREAM = {"migration_train": 1, "division_train": 2, "sampling": 3, "diagnostics": 4, "bootstrap": 5}
CV_RULES_PATH = Path(__file__).resolve().parents[3] / "configs/m2/cv_rules_v107.yaml"


def load_cv_rules(path: Path = CV_RULES_PATH) -> dict:
    import yaml

    with path.open(encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def cv_seed(s: int, stream: str) -> int:
    return CV_SEED + 1000 * int(s) + STREAM[stream]


def cv_unit(s: int) -> dict:
    held_out = CV_HOLDOUT[s]
    return {
        "fold_id": 100 + s,
        "cv_fold": s,
        "train_embryos": sorted(set(CV_I0) - set(held_out)),
        "eval_embryos": sorted(held_out),
        "outer_test_embryo": "Sample04",
        "sampling_base": cv_seed(s, "sampling"),
    }


def cv_units() -> list[dict]:
    return [cv_unit(s) for s in sorted(CV_HOLDOUT)]


def validate_cv_units(units: Sequence[dict], data: HarnessData) -> None:
    if not 1 <= len(units) <= 3:
        raise ValueError("cv_inner requires one to three units")
    seen = set()
    for unit in units:
        s = unit.get("cv_fold")
        if type(s) is not int or s not in CV_HOLDOUT or unit != cv_unit(s):
            raise ValueError(f"unit does not match its registered CV fold: {unit!r}")
        if s in seen:
            raise ValueError(f"duplicate CV fold: {s}")
        seen.add(s)

    allowed = set(CV_I0)
    if sorted(data.embryos) != list(CV_I0):
        raise ValueError("cv_inner requires data.embryos to equal I_0")
    for name in ("traj_df", "cells_df", "events_df", "eval_frames_df"):
        table = getattr(data, name)
        unexpected = set(table["embryo"].astype(str)) - allowed
        if unexpected:
            raise ValueError(f"{name} contains embryos outside I_0: {sorted(unexpected)}")
    for name in ("stat_by_embryo", "envelopes_by_embryo"):
        unexpected = set(getattr(data, name)) - allowed
        if unexpected:
            raise ValueError(f"{name} contains embryos outside I_0: {sorted(unexpected)}")


def validate_cv_report(fold_records: Sequence[dict]) -> None:
    folds = [record.get("cv_fold") for record in fold_records]
    if len(folds) != 3 or set(folds) != {1, 2, 3}:
        raise ValueError("CV report must contain folds 1, 2, 3 exactly once")
    held_out = [embryo for record in fold_records for embryo in record["eval_embryos"]]
    if sorted(held_out) != list(CV_I0):
        raise ValueError("CV report must hold out each I_0 embryo exactly once")


def derived_permutation_check(all_embryos: Sequence[str]) -> None:
    from embryo4d.eval.harness_m2 import build_inner_split

    _, inner, _ = build_inner_split(0, list(all_embryos))
    if inner != list(CV_I0):
        raise ValueError("registered I_0 differs from formal fold 0")
    permutation = np.random.default_rng(CV_SEED).permutation(sorted(CV_I0)).tolist()
    a, b = permutation.index("Sample07"), permutation.index("Sample12")
    permutation[a], permutation[b] = permutation[b], permutation[a]
    groups = (permutation[:4], permutation[4:8], permutation[8:])
    if {s: tuple(sorted(group)) for s, group in enumerate(groups, 1)} != CV_HOLDOUT:
        raise ValueError("registered CV holdouts differ from the swapped permutation")


@dataclass(frozen=True)
class ArmMetrics:
    arm: str
    fold: int
    embryo: str
    g1: float
    overlap: float
    oob: float
    coverage: float
    p3_10_40: float
    p3_50_90: float
    p3_100_200: float
    p3_all: float


@dataclass(frozen=True)
class NetFingerprint:
    arm: str
    fold: int
    eta_par: float
    eta_perp: float
    ratio: float


@dataclass(frozen=True)
class DivisionScreenMetrics:
    arm: str
    fold: int
    embryo: str
    midpoint_error: float
    separation_error: float
    spacing_lower_tail: float


ARM_STATES = ("not_requested", "done", "failed", "disabled")
REQUIRED = ("g1", "overlap", "oob", "coverage", "p3_10_40", "p3_50_90", "p3_100_200")
_NETWORK_ARMS = ("N1", "N2", "N3")
_SCREEN_ERRORS = ("midpoint_error", "separation_error")


def _index(rows, key):
    indexed = {}
    for row in rows:
        k = key(row)
        if k in indexed:
            raise ValueError(f"duplicate CV pairing key: {k!r}")
        indexed[k] = row
    return indexed


def _matching_keys(arm, ctrl):
    if arm.keys() != ctrl.keys():
        missing, extra = sorted(ctrl.keys() - arm.keys()), sorted(arm.keys() - ctrl.keys())
        raise ValueError(f"CV pairing keys differ: missing {missing}; extra {extra}")
    return sorted(ctrl)


def _paired_rows(arm, ctrl):
    def key(row):
        return row.fold, row.embryo

    arm_rows, ctrl_rows = _index(arm, key), _index(ctrl, key)
    return [(fold, arm_rows[(fold, embryo)], ctrl_rows[(fold, embryo)])
            for fold, embryo in _matching_keys(arm_rows, ctrl_rows)]


def _mean(values):
    values = tuple(values)
    return mean(values) if values else nan


def _relative_change(pairs):
    control = _mean(c for _, c in pairs)
    return _mean(a - c for a, c in pairs) / control if control != 0 else nan


def rel_change(arm_vals, ctrl_vals) -> float:
    """Return the mean paired difference divided by the paired control mean."""
    pairs = [(float(a), float(c)) for a, c in zip(arm_vals, ctrl_vals, strict=True)
             if isfinite(a) and isfinite(c)]
    return _relative_change(pairs)


@dataclass(frozen=True)
class _MetricComparison:
    arm_mean: float
    ctrl_mean: float
    delta: float
    relative_delta: float
    fold_deltas: dict[int, float]
    fold_relative_deltas: dict[int, float]
    n_pairs: int
    complete: bool

    def improving_folds(self, sign=-1):
        return sum(sign * delta > 0 for delta in self.fold_deltas.values())

    def relative_limit(self, change):
        allowance = self.ctrl_mean * change if self.ctrl_mean != 0 else change
        return self.ctrl_mean + allowance


def _comparison(pairs):
    by_fold = {}
    for fold, arm, ctrl in pairs:
        if isfinite(arm) and isfinite(ctrl):
            by_fold.setdefault(fold, []).append((float(arm), float(ctrl)))
    valid = [pair for group in by_fold.values() for pair in group]
    return _MetricComparison(
        _mean(a for a, _ in valid), _mean(c for _, c in valid),
        _mean(a - c for a, c in valid), _relative_change(valid),
        {fold: _mean(a - c for a, c in group) for fold, group in by_fold.items()},
        {fold: _relative_change(group) if _mean(c for _, c in group) != 0
         else _mean(a - c for a, c in group) for fold, group in by_fold.items()},
        len(valid), bool(pairs) and len(valid) == len(pairs),
    )


def _metric(rows, metric):
    return _comparison([(fold, getattr(arm, metric), getattr(ctrl, metric))
                        for fold, arm, ctrl in rows])


def folds_same_sign(arm_rows, ctrl_rows, metric, sign) -> int:
    """Count strictly directional fold means after matching embryo rows."""
    if sign not in (-1, 1):
        raise ValueError("sign must be -1 or 1")
    return _metric(_paired_rows(arm_rows, ctrl_rows), metric).improving_folds(sign)


def _fingerprint_rows(fp_arm, fp_ctrl, folds):
    def key(row):
        return row.fold

    arm, ctrl = _index(fp_arm, key), _index(fp_ctrl, key)
    _matching_keys(arm, ctrl)
    if set(ctrl) != folds:
        raise ValueError("fingerprint folds differ from the CV metric folds")
    return arm, ctrl


def guardrails(arm, ctrl, rules, *, fp_arm=None, fp_ctrl=None) -> dict:
    """Compare required metrics using paired embryo means and optional fingerprints."""
    rows = _paired_rows(arm, ctrl)
    metrics = {key: _metric(rows, key) for key in REQUIRED}
    checks = {key: comp.complete for key, comp in metrics.items()}
    limits = {}
    for key in ("g1", "p3_100_200", "oob"):
        comp = metrics[key]
        limits[key] = comp.ctrl_mean + rules["guard"][key]
        checks[key] = comp.complete and comp.arm_mean <= limits[key]
    coverage = metrics["coverage"]
    limits["coverage"] = coverage.ctrl_mean - rules["guard"]["coverage"]
    checks["coverage"] = coverage.complete and coverage.arm_mean >= limits["coverage"]
    if fp_arm is not None or fp_ctrl is not None:
        if fp_arm is None or fp_ctrl is None:
            raise ValueError("guardrails require both arm and control fingerprints")
        arm_fp, ctrl_fp = _fingerprint_rows(fp_arm, fp_ctrl, {fold for fold, _, _ in rows})
        for key in ("ratio", "eta_perp"):
            checks[key] = bool(arm_fp) and all(isfinite(getattr(row, key))
                                             for row in (*arm_fp.values(), *ctrl_fp.values()))
    return {"pass": all(checks.values()), "checks": checks, "limits": limits,
            "deltas": {key: comp.delta for key, comp in metrics.items()}}


def _fingerprint_gap(fp_arm, fp_ctrl, fp_true, metric):
    return _comparison([(fold, abs(getattr(fp_arm[fold], metric) - getattr(true, metric)),
                          abs(getattr(fp_ctrl[fold], metric) - getattr(true, metric)))
                        for fold, true in fp_true.items()])


def _network_assessment(arm, ctrl, fp_arm, fp_ctrl, fp_true, rules, is_pi_only):
    rows = _paired_rows(arm, ctrl)
    fold_ids = {fold for fold, _, _ in rows}
    arm_fp, ctrl_fp = _fingerprint_rows(fp_arm, fp_ctrl, fold_ids)
    true_fp, _ = _fingerprint_rows(fp_true, fp_ctrl, fold_ids)
    guard = guardrails(arm, ctrl, rules, fp_arm=fp_arm, fp_ctrl=fp_ctrl)
    overlap = _metric(rows, "overlap")
    ratio = _fingerprint_gap(arm_fp, ctrl_fp, true_fp, "ratio")
    perp = _fingerprint_gap(arm_fp, ctrl_fp, true_fp, "eta_perp")
    thresholds = rules["net"]
    min_folds = rules["min_improving_folds"]
    overlap_folds, ratio_folds = overlap.improving_folds(), ratio.improving_folds()
    checks = {
        "guardrails": guard["pass"] and ratio.complete and perp.complete,
        "overlap_folds": overlap_folds >= min_folds,
        "overlap_strong": overlap.arm_mean <= overlap.relative_limit(thresholds["strong_overlap"]),
        "overlap_weak": overlap.arm_mean <= overlap.relative_limit(thresholds["weak_overlap"]),
        "ratio_gap": ratio.arm_mean <= ratio.ctrl_mean - thresholds["ratio_gap"] and ratio_folds >= min_folds,
        "perp_gap": perp.arm_mean <= perp.ctrl_mean + thresholds["perp_gap"],
    }
    eligible = (checks["guardrails"] and checks["overlap_folds"]
                and (is_pi_only or (checks["ratio_gap"] and checks["perp_gap"])))
    level = "none"
    if eligible and checks["overlap_strong"]:
        level = "strong"
    elif eligible and not is_pi_only and checks["overlap_weak"]:
        level = "weak"
    return {"qualification": level, "checks": checks, "guardrails": guard,
            "overlap": overlap.arm_mean, "overlap_relative_delta": overlap.relative_delta,
            "overlap_improving_folds": overlap_folds, "ratio_improving_folds": ratio_folds,
            "ratio_gap_delta": ratio.delta, "perp_gap_delta": perp.delta,
            "oob": _metric(rows, "oob").arm_mean}


def network_qualification(arm, ctrl, fp_arm, fp_ctrl, fp_true, rules, is_pi_only) -> str:
    """Return the U26.1 qualification level for a Π-only or pure-network arm."""
    return _network_assessment(arm, ctrl, fp_arm, fp_ctrl, fp_true, rules, is_pi_only)["qualification"]


def _relative_tie(a, b, threshold):
    return (a == b == 0) or (min(a, b) > 0 and abs(a - b) / min(a, b) < threshold)


def choose_network(results, arm_states, rules) -> dict:
    """Return the c58 decision or request the next eligible network arm."""
    ctrl = results["C_t0"]
    truth = results["truth"]["fingerprints"]
    states = {name: arm_states.get(name, "done" if name in results else "not_requested")
              for name in ("N0", "N1", "N2")}
    states.update({name: arm_states.get(name, "not_requested")
                   for name in ("N3", *(f"{arm}+Pi" for arm in _NETWORK_ARMS))})
    if any(state not in ARM_STATES for state in states.values()):
        raise ValueError(f"invalid CV network arm states: {states!r}")

    trace = []
    assessments = {}
    qualifications = {}
    for name in ("N0", *_NETWORK_ARMS):
        assessment = {"qualification": "none"}
        if states[name] == "done":
            arm = results[name]
            assessment = _network_assessment(
                arm["metrics"], ctrl["metrics"], arm["fingerprints"], ctrl["fingerprints"], truth, rules, name == "N0",
            )
        assessments[name] = assessment
        qualifications[name] = assessment["qualification"]
        trace.append({"step": "qualification", "arm": name, "state": states[name], **assessment})

    n_star = None

    def outcome(branch, winner=None, request=None):
        trace.append({"step": "decision", "branch": branch, "winner": winner, "requested_arm": request})
        return {"c58": winner, "branch": branch, "need_arms": [request] if request else [],
                "trace": trace, "n_star": n_star, "qualifications": qualifications}

    if all(qualifications[arm] != "none" for arm in ("N1", "N2")) and states["N3"] == "not_requested":
        return outcome("request_n3", request="N3")

    eligible = [arm for arm in _NETWORK_ARMS if qualifications[arm] != "none"]
    if eligible:
        lowest = min(eligible, key=lambda arm: assessments[arm]["overlap"])
        n_star = next(arm for arm in eligible if arm == lowest or _relative_tie(
            assessments[arm]["overlap"], assessments[lowest]["overlap"], rules["net"]["tie_rel"],
        ))
        trace.append({"step": "network_selection", "lowest_overlap_arm": lowest, "n_star": n_star})

    pi_qualified = qualifications["N0"] == "strong"
    if n_star is not None and qualifications[n_star] == "strong":
        if not pi_qualified:
            return outcome("replace", n_star)
        limits = rules["replace"]
        pi, best = assessments["N0"], assessments[n_star]
        overlap_limit = max(limits["overlap_factor"] * pi["overlap"], limits["overlap_floor"])
        oob_limit = pi["oob"] + limits["oob_slack"]
        checks = {"overlap": best["overlap"] <= overlap_limit, "oob": best["oob"] <= oob_limit}
        trace.append({"step": "replace", "overlap_limit": overlap_limit, "oob_limit": oob_limit, "checks": checks})
        if all(checks.values()):
            return outcome("replace", n_star)

    if n_star is not None and pi_qualified:
        combo = f"{n_star}+Pi"
        if states[combo] == "not_requested":
            return outcome("coexist", request=combo)
        if states[combo] != "done":
            trace.append({"step": "coexist", "arm": combo, "state": states[combo]})
            return outcome("coexist", "N0")
        arm = results[combo]
        baseline_pi = results["N0"]
        guard = guardrails(arm["metrics"], ctrl["metrics"], rules,
                           fp_arm=arm["fingerprints"], fp_ctrl=ctrl["fingerprints"])
        overlap = _metric(_paired_rows(arm["metrics"], baseline_pi["metrics"]), "overlap")
        folds = {row.fold for row in arm["metrics"]}
        arm_fp, pi_fp = _fingerprint_rows(arm["fingerprints"], baseline_pi["fingerprints"], folds)
        true_fp, _ = _fingerprint_rows(truth, baseline_pi["fingerprints"], folds)
        ratio = _fingerprint_gap(arm_fp, pi_fp, true_fp, "ratio")
        limits = rules["coexist"]
        overlap_limit = limits["overlap_factor"] * overlap.ctrl_mean
        checks = {"guardrails": guard["pass"], "overlap": overlap.arm_mean <= overlap_limit,
                  "ratio_gap": ratio.complete and ratio.arm_mean <= ratio.ctrl_mean - limits["ratio_gap"]
                  and ratio.improving_folds() >= rules["min_improving_folds"]}
        trace.append({"step": "coexist", "arm": combo, "checks": checks, "guardrails": guard,
                      "overlap": overlap.arm_mean, "overlap_limit": overlap_limit,
                      "ratio_gap_delta_vs_n0": ratio.delta, "ratio_improving_folds": ratio.improving_folds(),
                      "overlap_delta_vs_n0": overlap.delta,
                      "overlap_delta_vs_network": _metric(_paired_rows(arm["metrics"], results[n_star]["metrics"]),
                                                         "overlap").delta})
        return outcome("coexist", combo if all(checks.values()) else "N0")

    return outcome("retain", "N0") if pi_qualified else outcome("vacant")


def _division_assessment(arm, ctrl, rules):
    thresholds = rules["division"]
    windows = {name: tuple(thresholds[f"{name}_window"]) for name in ("early", "screen", "late")}
    pairs = {name: _paired_rows(arm[window], ctrl[window]) for name, window in windows.items()}
    errors = {name: {metric: _metric(rows, metric) for metric in _SCREEN_ERRORS}
              for name, rows in pairs.items()}
    middle = errors["screen"]
    score = -_mean(comp.relative_delta if comp.ctrl_mean != 0 else comp.delta for comp in middle.values())
    midpoint, separation = (middle[name] for name in _SCREEN_ERRORS)
    common_folds = midpoint.fold_relative_deltas.keys() & separation.fold_relative_deltas.keys()
    improving_folds = sum(midpoint.fold_relative_deltas[fold] + separation.fold_relative_deltas[fold] < 0
                          for fold in common_folds)

    checks = {"screen_improvement": score >= thresholds["screen_improvement"],
              "screen_improving_folds": improving_folds >= rules["min_improving_folds"]}
    for window_name, by_metric in errors.items():
        slack = thresholds["early_error_slack" if window_name == "early" else "screen_error_slack"]
        for metric, comp in by_metric.items():
            checks[f"{window_name}_{metric}"] = comp.arm_mean <= comp.relative_limit(slack)
    spacing = _metric(pairs["early"], "spacing_lower_tail")
    checks["early_spacing_lower_tail"] = spacing.arm_mean <= spacing.ctrl_mean + thresholds["early_spacing_slack"]
    return {"pass": all(checks.values()), "checks": checks, "score": score,
            "improving_folds": improving_folds, "early_spacing_delta": spacing.delta,
            "relative_deltas": {window: {metric: comp.relative_delta for metric, comp in by_metric.items()}
                                for window, by_metric in errors.items()},
            "paired_counts": {window: {metric: comp.n_pairs for metric, comp in by_metric.items()}
                              for window, by_metric in errors.items()}}


def division_screen_winner(screen, rules) -> dict:
    """Select a D arm from per-window, paired single-division error summaries."""
    ctrl = screen["C_t0"]
    checks = {name: _division_assessment(screen[name], ctrl, rules) for name in ("D1", "D2") if name in screen}
    eligible = [name for name, summary in checks.items() if summary["pass"]]
    winner = max(eligible, key=lambda name: checks[name]["score"], default=None)
    tied = len(eligible) == 2 and abs(checks["D1"]["score"] - checks["D2"]["score"]) < rules["division"]["tie_abs"]
    if tied:
        winner = "D1"
    return {"winner": winner, "checks": checks,
            "trace": [{"step": "division_screen", "eligible": eligible, "tied": tied, "winner": winner}]}


def division_closed_loop_pass(arm, ctrl, rules, *, fp_arm=None, fp_ctrl=None) -> bool:
    """Check U26.1's guardrails and 10–40 minute P3 improvement."""
    return entry_validation_pass(arm, ctrl, "division", rules, fp_arm=fp_arm, fp_ctrl=fp_ctrl)["pass"]


def _strong_iv(row):
    return not row["weak"] and isfinite(row["beta"]) and isfinite(row["strength"])


def reversion_trigger(beta_table, p3_ct0, p3_l0, rules) -> dict:
    """Screen the all-cell IV rows in each early window before requesting T arms."""
    thresholds = rules["reversion"]
    p3 = _metric(_paired_rows(p3_ct0, p3_l0), "p3_10_40")
    p3_worse = p3.complete and p3.delta > 0
    window = None
    trace = []
    for bounds in map(tuple, thresholds["trigger_windows"]):
        folds = {}
        for fold, row in sorted(beta_table.get(bounds, {}).items()):
            truth, model = row["beta_true"], row["beta_model"]
            strong = _strong_iv(truth) and _strong_iv(model)
            gap = model["beta"] - truth["beta"]
            qualifies = strong and truth["beta"] < 0 and gap > thresholds["trigger_gap"]
            folds[fold] = {"strong_instrument": strong, "beta_true": truth["beta"], "gap": gap,
                           "qualifies": qualifies}
        qualified = sum(entry["qualifies"] for entry in folds.values())
        trace.append({"step": "reversion_trigger", "window": bounds, "qualifying_folds": qualified, "folds": folds})
        if window is None and qualified >= rules["min_improving_folds"] and p3_worse:
            window = bounds
    return {"trigger": window is not None, "window": window,
            "checks": {"p3_worse_than_l0": p3_worse, "p3_delta_vs_l0": p3.delta}, "trace": trace}


def _reversion_gap(beta, thresholds):
    if beta is None:
        raise ValueError("reversion entry requires beta for the triggered window")
    window = tuple(beta["window"])
    if window not in map(tuple, thresholds["trigger_windows"]):
        raise ValueError(f"invalid reversion beta trigger window: {window!r}")
    true, parent, child = (beta[key] for key in ("beta_true", "beta_parent", "beta_child"))
    _matching_keys(parent, true)
    folds = _matching_keys(child, true)
    gap = _comparison([(fold, abs(child[fold] - true[fold]), parent[fold] - true[fold]) for fold in folds])
    return gap, gap.complete and gap.ctrl_mean > 0 and gap.arm_mean <= gap.relative_limit(-thresholds["gap_reduction"])


def entry_validation_pass(child, parent, axis, rules, beta=None, *, fp_arm=None, fp_ctrl=None) -> dict:
    """Compare a proposed entry against its immediate parent configuration."""
    if axis not in ("division", "reversion"):
        raise ValueError(f"unsupported CV entry axis: {axis!r}")
    guard = guardrails(child, parent, rules, fp_arm=fp_arm, fp_ctrl=fp_ctrl)
    p3 = _metric(_paired_rows(child, parent), "p3_10_40")
    thresholds = rules[axis]
    p3_folds = p3.improving_folds()
    p3_limit = p3.ctrl_mean - thresholds["p3_improvement"]
    checks = {"guardrails": guard["pass"], "p3_improvement": p3.arm_mean <= p3_limit,
              "p3_improving_folds": p3_folds >= rules["min_improving_folds"]}
    details = {"guardrails": guard, "p3_child": p3.arm_mean, "p3_parent": p3.ctrl_mean,
               "p3_limit": p3_limit, "p3_improving_folds": p3_folds}
    if axis == "reversion":
        gap, checks["beta_gap_reduction"] = _reversion_gap(beta, thresholds)
        details.update({"beta_window": tuple(beta["window"]), "beta_gap_child": gap.arm_mean,
                        "beta_gap_parent": gap.ctrl_mean, "beta_paired_folds": gap.n_pairs})
    return {"pass": all(checks.values()), "checks": checks, "details": details}


def reversion_winner(results, beta_gap, rules) -> dict:
    """Select a qualifying T arm, with a P3 tie favoring T2."""
    ctrl = results["C_t0"]
    checks = {}
    for name in ("T1", "T2"):
        if name not in results:
            continue
        arm = results[name]
        beta = {**beta_gap, "beta_child": beta_gap["beta_child"][name]}
        checks[name] = entry_validation_pass(
            arm["metrics"], ctrl["metrics"], "reversion", rules, beta,
            fp_arm=arm.get("fingerprints"), fp_ctrl=ctrl.get("fingerprints"),
        )
    eligible = [name for name, summary in checks.items() if summary["pass"]]
    p3 = {name: checks[name]["details"]["p3_child"] for name in eligible}
    winner = min(p3, key=p3.get, default=None)
    tied = len(eligible) == 2 and abs(p3["T1"] - p3["T2"]) < rules["reversion"]["tie_abs"]
    if tied:
        winner = "T2"
    return {"winner": winner, "checks": checks,
            "trace": [{"step": "reversion_selection", "eligible": eligible, "tied": tied, "winner": winner}]}
