"""Imaging-group holdout and paired scoring for CMap."""
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from itertools import product
import math
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

from embryo4d.baselines.l0_causal import L0CausalGenerator
from embryo4d.baselines.l0_corr import L0CorrGenerator
from embryo4d.eval.constants import STAGES_MIN, compute_rs_tables, make_sample_seeds, select_eval_frames
from embryo4d.eval.membrane_free import Arm, sample_arms
from embryo4d.eval.runner import (
    _compute_real_stage_nn_p01, _compute_train_stage_means_and_vars, _extract_true_stage_positions,
)
from . import cmap, du_confirm, du_roll
from .du2019 import DuAxes, concat_du
from .du_confirm import Context, _canonical_json, _positive_radii, _prepare_query, _score_main, check_main
from .du_uncompressed import _rotate_positions
from .zenodo50 import _END_POINTS, _pairs, fit_diagnostics

SEED_BASE, BLOCKS, M = 20261501, (10, 11, 12, 13), 16
PASS_MEAN_UM, PASS_MEAN_NORMALIZED = -0.02, -0.002
MIN_N, MIN_LOWER, MIN_NEGATIVE_BLOCKS = 7, 7, 3
STATUSES = ("过关", "中间", "不过", "不完整", "不可计算")
ARMS = ("L0_causal", "L0_corr")
WINDOWS = ((10, 40), (50, 90), (100, 200))
SERIAL = {f"WT_Sample{i}": i for i in range(1, 9)}
GROUP_OF = {e: g for g, members in cmap.GROUPS.items() for e in members}
TOL = cmap.TOL_CMAP
PRIOR_BASES = (20261126, *(20261202 + 1000 * s + 3 for s in range(20)), 20261209, 20261212, 20261401)


@dataclass(frozen=True)
class Fold:
    group: str
    donors: tuple[str, ...]
    scored: tuple[str, ...]


def folds(eligible) -> list[Fold]:
    names = sorted(set(eligible), key=SERIAL.__getitem__)
    result = []
    for group in cmap.GROUPS:
        scored = tuple(e for e in names if GROUP_OF[e] == group)
        if scored:
            result.append(Fold(group, tuple(e for e in names if GROUP_OF[e] != group), scored))
    return result


def seed_table() -> pd.DataFrame:
    rows = [(e, b, i, seed) for e, nn in SERIAL.items() for b in BLOCKS
            for i, seed in enumerate(make_sample_seeds(SEED_BASE, nn, b, M))]
    table = pd.DataFrame(rows, columns=["embryo", "block", "sample", "seed"])
    prior = set(du_confirm.seed_table(sorted((*du_confirm.du.DU_EVAL, *du_confirm.du.DU_EXTRA))).seed)
    prior.update(seed for base, numbers in ((20261212, range(3, 11)), (20261401, range(1, 51)))
                 for nn in numbers for b in BLOCKS for seed in make_sample_seeds(base, nn, b, M))
    if len(table) != 512 or table.seed.duplicated().any() or prior.intersection(table.seed):
        raise ValueError("CMap sampling seed manifest is incomplete or overlaps prior seeds")
    return table


def check_seed_overlap() -> dict:
    requested = set(seed_table().seed)
    plain_low, plain_high = 20000000, 20300000
    plain_hits = sorted(seed for seed in requested if plain_low <= seed <= plain_high)
    hits = []
    for base, fold, generator in product(PRIOR_BASES, range(131), range(32)):
        for i, seed in enumerate(make_sample_seeds(base, fold, generator, 64)):
            if seed in requested:
                hits.append((base, fold, generator, i, seed))
    if hits or plain_hits:
        raise ValueError(f"CMap sampling seed overlap: {hits}; direct integer seeds: {plain_hits}")
    return dict(bases=list(PRIOR_BASES), fold_range=[0, 130], generator_range=[0, 31],
                per_cell=64, n_prior=len(PRIOR_BASES) * 131 * 32 * 64, hits=hits,
                plain_range=[plain_low, plain_high], plain_hits=plain_hits)


def new_arms():
    return L0CausalGenerator(), L0CorrGenerator("kernel", stages=STAGES_MIN, tol_min=TOL, audit=[])


class FoldFailure(RuntimeError):
    def __init__(self, step, stage=None, reason=None, *, group=None):
        self.step, self.stage, self.reason, self.group = step, stage, reason, group
        super().__init__(step, stage, reason)

    def __str__(self):
        return f"{self.group or 'unknown group'}: {self.step}, stage={self.stage}: {self.reason}"


@dataclass
class GroupAngles:
    donor_nodes: dict[str, dict[int, float]]
    held: dict[str, dict[int, float]]
    templates: dict[int, du_roll.Positions] | None
    fits: dict[str, dict[int, du_roll.RollFit]] | None
    iterations: dict[int, int] | None


def stage_positions(axes: DuAxes) -> dict[int, du_roll.Positions]:
    frames = select_eval_frames(axes.traj_df, tol_min=TOL)
    centered = {}
    for (_, stage), cells in _extract_true_stage_positions(axes.traj_df, frames).items():
        xyz = np.array(list(cells.values()))
        centered[stage] = dict(zip(cells, xyz - xyz.mean(axis=0), strict=True))
    return centered


def fold_angles(donors: dict[str, DuAxes], held: dict[str, DuAxes]) -> GroupAngles:
    if donors.keys() & held.keys():
        raise ValueError("Donors and held embryos overlap")
    positions = {e: stage_positions(a) for e, a in (donors | held).items()}
    group = next(iter({GROUP_OF.get(e) for e in held}), None)
    donor_nodes, held_nodes = {e: {} for e in donors}, {e: {} for e in held}
    templates, iterations, fits = {}, {}, {e: {} for e in positions}
    for stage in STAGES_MIN:
        try:
            fitted = du_roll.fit_stage_template({e: positions[e][stage] for e in donors})
        except du_roll.TemplateFailure as error:
            raise FoldFailure("template", stage, error.reason, group=group) from error
        templates[stage], iterations[stage] = fitted.template, fitted.n_iter
        for e in donors:
            donor_nodes[e][stage], fits[e][stage] = fitted.angles[e], fitted.fits[e]
        for e in held:
            fit = du_roll.roll_angle(positions[e][stage], fitted.template)
            if fit.angle is None:
                raise FoldFailure("held_angle", stage, fit.reason, group=group)
            held_nodes[e][stage], fits[e][stage] = fit.angle, fit
    return GroupAngles(donor_nodes, held_nodes, templates, fits, iterations)


@dataclass
class FoldResult:
    record: dict
    reporting: dict


def _check_edge_samples(query, samples, group):
    for stage in STAGES_MIN:
        endpoints = {cell for edge in query.edges[stage] for cell in edge}
        for arm in ARMS:
            draws = samples[arm][stage]
            if (not endpoints <= query.truth[stage].keys() or len(draws) != M
                    or any(not endpoints <= draw.keys() or not np.isfinite([draw[c] for c in endpoints]).all()
                           for draw in draws)):
                raise FoldFailure("score", stage, "missing_edge_sample", group=group)


def run_fold(fold, axes, *, seeds, arm_factory=new_arms, angles=None, deroll=True, dt=None, describe=False):
    try:
        return _run_fold(fold, axes, seeds, arm_factory, angles if deroll else None, deroll, dt, describe)
    except FoldFailure as error:
        error.group = fold.group
        raise
    except Exception as error:
        raise FoldFailure("fold", None, f"{type(error).__name__}: {error}", group=fold.group) from error


def _run_fold(fold, axes, seeds, arm_factory, angles, deroll, dt, describe):
    clock = perf_counter()
    if deroll and angles is None:
        angles = fold_angles({e: axes[e] for e in fold.donors}, {e: axes[e] for e in fold.scored})
    angle_seconds = perf_counter() - clock
    donors = []
    for e in fold.donors:
        a = axes[e]
        if deroll:
            nodes = select_eval_frames(a.traj_df, tol_min=TOL).sort_values("stage_min")
            traj = du_roll.deroll_trajectory(a.traj_df, nodes.t_min, [angles.donor_nodes[e][s] for s in nodes.stage_min])
            a = replace(a, traj_df=traj)
        donors.append(cmap.tables(a, dt=dt))
    tables = concat_du(donors)
    train = cmap.train_tables(tables, fold.donors, dt=dt)
    frames = select_eval_frames(tables.traj_df, tol_min=TOL)
    truth = _extract_true_stage_positions(tables.traj_df, frames)
    means, _ = _compute_train_stage_means_and_vars(fold.donors, truth, frame="centered")
    real_nn = _compute_real_stage_nn_p01(truth, fold.donors)
    radii = compute_rs_tables(tables.traj_df, frames)["r_s_centered_um"]
    try:
        _positive_radii(radii)
    except (ValueError, KeyError) as error:
        raise FoldFailure("rs", reason=str(error), group=fold.group) from error

    arms = tuple(Arm(name, gen, M) for name, gen in zip(ARMS, arm_factory(), strict=True))
    fit_start = perf_counter()
    for arm in arms:
        arm.generator.fit(train, {}, "B2", "centered")
    fit_seconds = perf_counter() - fit_start
    context = Context(*arms, None, means, real_nn, radii, None, None, None, None)
    rows, queries = [], {}
    score_start = perf_counter()
    for e in fold.scored:
        query = _prepare_query(cmap.tables(axes[e], dt=dt), means, tol_min=TOL)
        if deroll:
            query = replace(query, truth={s: _rotate_positions(cells, angles.held[e][s])
                                          for s, cells in query.truth.items()})
        draws = {}
        for stage in STAGES_MIN:
            if not query.edges[stage]:
                raise FoldFailure("score", stage, "no_scoring_edges", group=fold.group)
        for b in BLOCKS:
            selected = seeds.loc[(seeds.embryo == e) & (seeds.block == b)].sort_values("sample")
            if selected["sample"].tolist() != list(range(M)):
                raise ValueError(f"{e}, block {b}: incomplete sampling seeds")
            samples = sample_arms(arms, query.inputs, dict.fromkeys(ARMS, selected.seed.tolist()), query.time_to_stage)
            _check_edge_samples(query, samples, fold.group)
            rows.extend(_score_main(context, query, b, samples))
            if describe:
                draws[b] = {arm: {s: np.stack([[d[c] for c in sorted(query.truth[s])] for d in by_stage[s]])
                                  for s in STAGES_MIN} for arm, by_stage in samples.items()}
            del samples
        if describe:
            queries[e] = (query, draws)
    check_main(rows, fold.scored, BLOCKS)
    for e in fold.scored:
        if len({row["edges_sha256"] for row in rows if row["embryo"] == e}) != 1:
            raise ValueError(f"{e}: inconsistent edges across blocks")
    generator = arms[1].generator
    params = getattr(generator, "corr_params", {"ell": None, "share": dict.fromkeys(STAGES_MIN, 0.)})
    record = fold_record(fold, rows, radii, params, fit_diagnostics(generator), angles)
    record["seconds"] = dict(angles=angle_seconds, fit=fit_seconds, score=perf_counter() - score_start,
                             total=perf_counter() - clock)
    reporting = dict(context=context, train=train, angles=angles, queries=queries) if describe else {}
    return FoldResult(record, reporting)


def _paired_delta(pair, field, scales, stages):
    control, corr = (pair[arm][field] for arm in ARMS)
    return math.fsum((scales[s] if scales is not None else 1.) * (corr[s] - control[s]) for s in stages) / len(stages)


def fold_record(fold, rows, radii, params, diagnostics, angles):
    deltas = [dict(embryo=e, block=b, **{
        metric: _paired_delta(pair, field, radii if scaled else None, STAGES_MIN)
        for metric, (field, scaled) in _END_POINTS.items()
    }) for (e, b), pair in sorted(_pairs(rows).items())]
    angle_record, templates, digest = None, None, None
    if angles is not None:
        fits = ({e: {s: asdict(fit) for s, fit in stages.items()} for e, stages in angles.fits.items()}
                if angles.fits is not None else None)
        angle_record = dict(donor_nodes=angles.donor_nodes, held=angles.held, fits=fits, iterations=angles.iterations)
        if angles.templates is not None:
            templates = {s: {cell: point.tolist() for cell, point in template.items()}
                         for s, template in angles.templates.items()}
            digest = sha256(_canonical_json(templates)).hexdigest()
    return dict(group=fold.group, donors=list(fold.donors), scored=list(fold.scored), rows=rows,
                r_s_centered_um=radii, ell=params["ell"], share=params["share"], deltas=deltas,
                fit_diagnostics=diagnostics, angles=angle_record, templates=templates, templates_sha256=digest)


def summarize(d, group_of) -> dict:
    names = sorted({e for e, _ in d})
    n = len(names)
    if not n or set(d) != {(e, b) for e in names for b in BLOCKS}:
        raise ValueError("Missing paired block data")
    by_embryo = {e: math.fsum(d[e, b] for b in BLOCKS) / len(BLOCKS) for e in names}
    mean = math.fsum(by_embryo.values()) / n
    block_means = {b: math.fsum(d[e, b] for e in names) / n for b in BLOCKS}
    groups = {}
    for e, value in by_embryo.items():
        groups.setdefault(group_of[e], []).append(value)
    totals = [math.fsum(v) for v in groups.values()]
    group_means = {g: math.fsum(v) / len(v) for g, v in groups.items()}
    k = len(groups)
    se = (math.sqrt(k / (k - 1) * math.fsum(math.fsum(v - mean for v in group)**2
                                           for group in groups.values())) / n if k > 1 else None)
    observed = math.fsum(totals)
    flips = sum(math.fsum(sign * total for sign, total in zip(signs, totals)) <= observed
                for signs in product((-1, 1), repeat=k))
    return dict(mean_diff=mean, by_embryo=by_embryo, block_means=block_means,
                n_lower=sum(v < 0 for v in by_embryo.values()), group_means=group_means,
                groups_lower=sum(v < 0 for v in group_means.values()), n=n, k=k,
                group_equal_mean=math.fsum(group_means.values()) / k, cluster_se=se,
                upper_95=mean + float(student_t.ppf(.95, k - 1)) * se if se is not None else None,
                group_flip_fraction=flips / (2**k))


def decide(mean_diff, n_lower, block_means: dict, *, threshold=PASS_MEAN_UM) -> str:
    if mean_diff >= 0:
        return "不过"
    if (mean_diff <= threshold and n_lower >= MIN_LOWER
            and sum(v < 0 for v in block_means.values()) >= MIN_NEGATIVE_BLOCKS):
        return "过关"
    return "中间"


def status(stats, *, threshold=PASS_MEAN_UM) -> str:
    if stats["n"] < MIN_N:
        return "不完整"
    return decide(stats["mean_diff"], stats["n_lower"], stats["block_means"], threshold=threshold)


def aggregate(records) -> dict:
    groups, group_of, pairs, scales = set(), {}, {}, {}
    for record in records:
        group = record["group"]
        if group in groups or group_of.keys() & set(record["scored"]):
            raise ValueError("Duplicate group or scored embryo")
        groups.add(group)
        for e in record["scored"]:
            group_of[e], scales[e] = group, record["r_s_centered_um"]
        pairs.update(_pairs(record["rows"]))
    result = {}
    for metric, (field, scaled) in _END_POINTS.items():
        def by_stage(stages):
            return {(e, b): _paired_delta(pair, field, scales[e] if scaled else None, stages)
                    for (e, b), pair in pairs.items()}

        stat = summarize(by_stage(STAGES_MIN), group_of)
        stat["window_means"] = {}
        for lo, hi in WINDOWS:
            values = by_stage(tuple(s for s in STAGES_MIN if lo <= s <= hi))
            stat["window_means"][f"{lo}-{hi}"] = math.fsum(values.values()) / len(values)
        result[metric] = stat
    result["normalized_comparison_status"] = status(result["local_normalized"], threshold=PASS_MEAN_NORMALIZED)
    return result
