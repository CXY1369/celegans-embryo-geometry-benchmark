"""Imaging-group holdout and paired scoring for CMap."""
import csv
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from io import StringIO
from itertools import product
import math
import re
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
from .cmap_version import V1, V2
from .du2019 import DuAxes, concat_du
from .du_confirm import Context, _canonical_json, _positive_radii, _prepare_query, _score_main, check_main
from .du_uncompressed import _rotate_positions
from .zenodo50 import _END_POINTS, _pairs, _parse_strict, _stats_match, fit_diagnostics

SEED_BASE, BLOCKS, M = 20261501, (10, 11, 12, 13), 16
PASS_MEAN_UM, PASS_MEAN_NORMALIZED = -0.02, -0.002
MIN_N, MIN_LOWER, MIN_NEGATIVE_BLOCKS = 7, 7, 3
STATUSES = ("过关", "中间", "不过", "不完整", "不可计算")
ARMS = ("L0_causal", "L0_corr")
WINDOWS = ((10, 40), (50, 90), (100, 200))
SERIAL = {f"WT_Sample{i}": i for i in range(1, 9)}
GROUP_OF = V1.group_of
TOL = cmap.TOL_CMAP
PRIOR_BASES = (20261126, *(20261202 + 1000 * s + 3 for s in range(20)), 20261209, 20261212, 20261401)


@dataclass(frozen=True)
class Fold:
    group: str
    donors: tuple[str, ...]
    scored: tuple[str, ...]


def folds(eligible, *, version=None) -> list[Fold]:
    groups, group_of = (cmap.GROUPS, GROUP_OF) if version is None else (version.groups, version.group_of)
    names = sorted(set(eligible), key=SERIAL.__getitem__)
    result = []
    for group in groups:
        scored = tuple(e for e in names if group_of[e] == group)
        if scored:
            result.append(Fold(group, tuple(e for e in names if group_of[e] != group), scored))
    return result


def check_folds(folds, eligible, version):
    eligible = set(eligible)
    groups = cmap.GROUPS if version is None else version.groups
    universe = {embryo for members in groups.values() for embryo in members}
    if not eligible <= universe:
        raise ValueError("Unknown eligible embryo in fold validation")
    expected = {group: eligible.intersection(members) for group, members in groups.items()}
    expected = {group: scored for group, scored in expected.items() if scored}
    observed = [fold.group for fold in folds]
    if len(observed) != len(set(observed)) or set(observed) != expected.keys():
        raise ValueError("Incomplete, unexpected, or duplicate fold groups")
    for fold in folds:
        scored = expected[fold.group]
        if len(fold.scored) != len(scored) or set(fold.scored) != scored:
            raise ValueError(f"Invalid scored embryos for fold {fold.group}")
        donors = eligible - scored
        if len(fold.donors) != len(donors) or set(fold.donors) != donors:
            raise ValueError(f"Invalid donors for fold {fold.group}")


def _sampling_rows(base):
    return [(e, b, i, seed) for e, nn in SERIAL.items() for b in BLOCKS
            for i, seed in enumerate(make_sample_seeds(base, nn, b, M))]


def seed_table(*, version=None) -> pd.DataFrame:
    base = SEED_BASE if version is None else version.seed_base
    table = pd.DataFrame(_sampling_rows(base), columns=["embryo", "block", "sample", "seed"])
    if version is not None and version.name == "v2":
        if len(table) != len(cmap.EVAL) * len(BLOCKS) * M or table.seed.duplicated().any():
            raise ValueError("CMap v2 sampling seed manifest is incomplete or contains duplicates")
        return table
    prior = set(du_confirm.seed_table(sorted((*du_confirm.du.DU_EVAL, *du_confirm.du.DU_EXTRA))).seed)
    prior.update(seed for base, numbers in ((20261212, range(3, 11)), (20261401, range(1, 51)))
                 for nn in numbers for b in BLOCKS for seed in make_sample_seeds(base, nn, b, M))
    if len(table) != 512 or table.seed.duplicated().any() or prior.intersection(table.seed):
        raise ValueError("CMap sampling seed manifest is incomplete or overlaps prior seeds")
    return table


def check_seed_overlap(*, version=None) -> dict:
    if version is not None and version.name == "v2":
        return check_seed_overlap_v2(version=version)
    requested = set(seed_table().seed if version is None else seed_table(version=version).seed)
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


# Frozen historical inputs at 1c988af. The expanded PRIOR_BASES grid is
# reported separately because its combinations need not have been used.
_INTEGER_SEED_GROUPS = (
    ("src/embryo4d/eval/constants.py:59-65 DEFAULT_SEEDS",
     (20261124, 20261125, 20261126, 20261127, 20261128)),
    ("src/embryo4d/models/generator.py:476-477 training base", (20261130,)),
    ("src/embryo4d/eval/harness_m2.py:94 and scripts/run_m2_ediv_holdout.py:23 split",
     (20261129, 20262129)),
    ("scripts/run_m2_ou_sigma_aug.py:51-54 direct seeds", (20261201, 20261202, 20261203, 20261210)),
    ("src/embryo4d/eval/cv_inner.py:17,24-39 and scripts/run_m2_cv.py:1051 CV streams",
     tuple(20261202 + 1000 * s + stream for s in (0, 1, 2, 3) for stream in (1, 2, 3, 4, 5))),
    ("docs/reviews/2026-12-02-M2-phase3b5-B-stop-ruling-claude.md:24 CV diagnostic +100",
     (20261306, 20262306, 20263306)),
    ("scripts/run_m2_gate.py:67-68 and docs/reviews/2026-12-06-M2-after-T7-check-claude-subagent.py:19",
     (20261206, 20261290)),
    ("src/embryo4d/models/repulsion.py:25 and scripts/run_m2_probe_v2.py:1746,2888,2894,3092",
     (20261231,)),
    ("docs/reviews/2026-12-07-after-M2-cross-cell-correlation-GPT-Luna.py:116,214",
     (20261207, 20262205, 20263205, 20264205)),
    ("src/embryo4d/external/du_confirm.py:45 and du_uncompressed.py:52 sampling bases",
     (20261209, 20261212)),
    ("src/embryo4d/models/three_arm.py:28 and eval/three_arm_score.py:69 master and bootstrap",
     (20261214,)),
    ("src/embryo4d/external/du_uncompressed.py:60-61 and du_uncompressed_synth.py:34-36",
     (20261300, *range(20261301, 20261321), *range(20261321, 20261326), 20269901)),
    ("src/embryo4d/external/zenodo50.py:55 and zenodo50_synth.py:31-33",
     (20261401, *range(20261411, 20261421), *range(20261421, 20261426), 20269911)),
    ("src/embryo4d/external/cmap_run.py:25 and cmap_synth.py:31-34,757,769 v1",
     (20261501, *range(20261510, 20261556), 20269981, 20269982)),
    ("src/embryo4d/external/share_collapse_synth.py:32-36",
     (*range(20269701, 20269722), *range(20269731, 20269741), 20269799)),
    ("docs/plans/2026-12-11-zenodo50-not-unsealed-note-claude.md:29 and oracle comparison task:71-72",
     (20269921, 20269931, 20269932, *range(20269941, 20269946), *range(20269951, 20269954))),
    ("docs/reviews/2026-12-11-posthoc-m1-m2-GPT-Luna.py:473 and synthetic attribution task:18",
     (20269971, 20269961, 20269962, 20269963)),
    ("scripts/run_m2_division_check.py:392-401 and run_m2_probe.py:205 division training",
     tuple(20261130 + 10000 * g + 1 for g in (7, 8, 9, 10, 11))),
    ("scripts/run_m2_probe_v2.py:363,420-425,2484-2486 c50/c51 B2,C2",
     (20351180, 20351181, 20371180, 20371181)),
    ("scripts/run_m2_probe_v2.py:2180-2181 c53 B2,C2", (20351183, 20371183)),
    ("scripts/run_m2_probe_v2.py:67-77,3154 E migration C2",
     (20371184, 20371185, 20371186)),
    ("scripts/run_m2_ediv_holdout.py:38,75 and its A,B1,B2,C1,C2 group screen",
     tuple(20261130 + 10000 * g + 60 for g in (7, 8, 9, 10, 11))),
    ("docs/reviews/2026-12-06-M2-phase3b6-B-report-GPT-Luna.md:311-327 C2 folds 0-16",
     tuple(20371180 + 100 * fold + offset for fold in range(17) for offset in (0, 7))),
    ("scripts/run_m2_probe_v2.py:1164,1207,2943 probe at 100/400 samples",
     tuple(20261127 + 10000 * i for i in range(400))),
)
KNOWN_INTEGER_SEEDS = tuple(dict.fromkeys(seed for _, seeds in _INTEGER_SEED_GROUPS for seed in seeds))


class SeedOverlapError(ValueError):
    def __init__(self, report):
        self.report = report
        super().__init__("CMap v2 seed overlap")


def _expanded_prior():
    for base, fold, generator in product(PRIOR_BASES, range(131), range(32)):
        for i, seed in enumerate(make_sample_seeds(base, fold, generator, 64)):
            yield seed, (base, fold, generator, i)


def _scoped_sampling(base, numbers, blocks, count):
    return [(seed, (base, serial, block, index)) for serial in numbers for block in blocks
            for index, seed in enumerate(make_sample_seeds(base, serial, block, count))]


def check_seed_overlap_v2(*, version=V2):
    rows = _sampling_rows(version.seed_base)
    table = pd.DataFrame(rows, columns=["embryo", "block", "sample", "seed"])
    requested = {}
    hits = []
    for seed, source in [
        *((seed, f"v2 sampling/{e}/{b}/{i}") for e, b, i, seed in rows),
        (version.seed_base, "v2 seed_base"), (version.recovery_seed, "v2 recovery_seed"),
        *((seed, f"v2 {series}/{index}") for series in ("null", "b", "a", "dev")
          for index, seed in enumerate(getattr(version, f"{series}_seeds"))),
    ]:
        previous = requested.setdefault(seed, [])
        if previous:
            hits.append(dict(seed=seed, v2=source, prior=list(previous), inventory="v2 internal"))
        previous.append(source)
    explicit = {}

    def compare(source, entries, *, expanded=False):
        size = 0
        for seed, location in entries:
            size += 1
            if seed in requested:
                hits.append(dict(seed=seed, v2=requested[seed], prior=location, inventory=source,
                                 confirmed_use=not expanded))
        if not expanded:
            explicit[source] = size
        return size

    compare("CMap v1 sampling / cmap_run.py:25,54-59", (
        (seed, (e, b, i)) for e, b, i, seed in _sampling_rows(V1.seed_base)
    ))
    compare("Du compressed / cmap_run.py:58", _scoped_sampling(20261209, range(7, 29), BLOCKS, M))
    compare("Du uncompressed / cmap_run.py:59", _scoped_sampling(20261212, range(3, 11), BLOCKS, M))
    compare("Zenodo 50 / cmap_run.py:59", _scoped_sampling(20261401, range(1, 51), BLOCKS, M))
    du = du_confirm.du
    compare("Posthoc compressed / 2026-12-11-posthoc-m1-m2-GPT-Luna.py:473",
            _scoped_sampling(20269971, map(du_confirm.embryo_number, du.DU_EVAL), du_confirm.BLOCKS, 16))
    compare("M2 cross-cell replay / 2026-12-07-after-M2-cross-cell-correlation-GPT-Luna.py:116,164", (
        (seed, (base, 0, 2, i)) for base in (20262205, 20263205, 20264205)
        for i, seed in enumerate(make_sample_seeds(base, 0, 2, 16))
    ))
    integer_sources = {}
    for source, values in _INTEGER_SEED_GROUPS:
        for seed in values:
            integer_sources.setdefault(seed, []).append(source)
    compare("KNOWN_INTEGER_SEEDS", ((seed, integer_sources[seed]) for seed in KNOWN_INTEGER_SEEDS))
    # Always record the explicit and expanded inventories independently, even
    # if an internal or historical collision is already known.
    full_size = compare("PRIOR_BASES grid", _expanded_prior(), expanded=True)
    report = dict(passed=not hits, hits=hits, requested_unique=len(requested), explicit_prior=explicit,
                  expanded_prior=dict(source="cmap_run.PRIOR_BASES", size=full_size, bases=list(PRIOR_BASES),
                                      folds=[0, 130], generators=[0, 31], per_cell=64),
                  sampling_seed_sha256=sha256(table.to_csv(index=False).encode()).hexdigest())
    if hits:
        raise SeedOverlapError(report)
    return report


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


def fold_angles(donors: dict[str, DuAxes], held: dict[str, DuAxes], *, version=None) -> GroupAngles:
    if donors.keys() & held.keys():
        raise ValueError("Donors and held embryos overlap")
    positions = {e: stage_positions(a) for e, a in (donors | held).items()}
    group_of = GROUP_OF if version is None else version.group_of
    group = next(iter({group_of.get(e) for e in held}), None)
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


def run_fold(fold, axes, *, seeds, arm_factory=new_arms, angles=None, deroll=True, dt=None, describe=False, version=None):
    try:
        return _run_fold(fold, axes, seeds, arm_factory, angles if deroll else None, deroll, dt, describe, version=version)
    except FoldFailure as error:
        error.group = fold.group
        raise
    except Exception as error:
        raise FoldFailure("fold", None, f"{type(error).__name__}: {error}", group=fold.group) from error


def _run_fold(fold, axes, seeds, arm_factory, angles, deroll, dt, describe, *, version=None):
    clock = perf_counter()
    if deroll and angles is None:
        options = {} if version is None else {"version": version}
        angles = fold_angles({e: axes[e] for e in fold.donors}, {e: axes[e] for e in fold.scored}, **options)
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


def summarize(d, group_of=None, *, version=None) -> dict:
    if version is not None:
        group_of = version.group_of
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


def aggregate(records, *, eligible=None, version=None) -> dict:
    if eligible is not None or (version is not None and version.name == "v2"):
        if eligible is None:
            raise ValueError("CMap v2 aggregate requires independent eligibility")
        records = list(records)
        check_folds([Fold(r["group"], tuple(r["donors"]), tuple(r["scored"])) for r in records],
                    eligible, version)
        expected_pairs = {(e, b) for e in eligible for b in BLOCKS}
    else:
        expected_pairs = None
    groups, group_of, pairs, scales = set(), {}, {}, {}
    for record in records:
        group = record["group"]
        if group in groups or group_of.keys() & set(record["scored"]):
            raise ValueError("Duplicate group or scored embryo")
        groups.add(group)
        for e in record["scored"]:
            group_of[e], scales[e] = group, record["r_s_centered_um"]
        fold_pairs = _pairs(record["rows"])
        if expected_pairs is not None and fold_pairs.keys() != {
            (e, b) for e in record["scored"] for b in BLOCKS
        }:
            raise ValueError("Invalid scored rows in fold")
        pairs.update(fold_pairs)
    result = {}
    for metric, (field, scaled) in _END_POINTS.items():
        def by_stage(stages):
            return {(e, b): _paired_delta(pair, field, scales[e] if scaled else None, stages)
                    for (e, b), pair in pairs.items()}

        stat = summarize(by_stage(STAGES_MIN), group_of, version=version)
        stat["window_means"] = {}
        for lo, hi in WINDOWS:
            values = by_stage(tuple(s for s in STAGES_MIN if lo <= s <= hi))
            stat["window_means"][f"{lo}-{hi}"] = math.fsum(values.values()) / len(values)
        result[metric] = stat
    result["normalized_comparison_status"] = status(result["local_normalized"], threshold=PASS_MEAN_NORMALIZED)
    return result


ELIGIBILITY_RESULTS = ("合格", "无法定轴", "手性不合格", "阶段覆盖不合格", "技术异常")


def _json_record(raw):
    record = _parse_strict(raw)
    if not isinstance(record, dict):
        raise ValueError("Expected a JSON object")
    return record


def _valid_eligibility(csv_bytes, json_bytes, expected_stages, version):
    record = _json_record(json_bytes)
    if record["csv_sha256"] != sha256(csv_bytes).hexdigest():
        raise ValueError("Eligibility CSV digest mismatch")
    reader = csv.DictReader(StringIO(csv_bytes.decode("utf-8"), newline=""), strict=True)
    columns = reader.fieldnames or []
    if len(columns) != len(set(columns)) or not {"embryo", "group", "result"} <= set(columns):
        raise ValueError("Invalid eligibility CSV header")
    rows = list(reader)
    if len(rows) != len(cmap.EVAL) or {row["embryo"] for row in rows} != set(cmap.EVAL):
        raise ValueError("Invalid eligibility cohort")
    group_of = version.group_of
    if any(None in row or None in row.values() or row["group"] != group_of[row["embryo"]]
           or row["result"] not in ELIGIBILITY_RESULTS for row in rows):
        raise ValueError("Invalid group or eligibility result")
    eligible = sorted(row["embryo"] for row in rows if row["result"] == "合格")
    n, k = len(eligible), len({group_of[e] for e in eligible})
    if (sorted(record["eligible"]) != eligible or type(record["n"]) is not int or record["n"] != n
            or type(record["k"]) is not int or record["k"] != k):
        raise ValueError("Invalid eligible list, n or k")
    if set(record["stages"]) != set(cmap.EVAL) or record["stages"] != _json_record(_canonical_json(expected_stages)):
        raise ValueError("Eligibility stages do not match the independent name table")
    state = None
    if any(row["result"] == "技术异常" for row in rows):
        state = "不可计算"
    elif n < MIN_N:
        state = "不完整"
    if ("status" in record) != (state is not None) or record.get("status") != state:
        raise ValueError("Invalid eligibility terminal state")
    return record


def _finite_number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _stage_values(mapping):
    if mapping.keys() != {str(s) for s in STAGES_MIN} or not all(map(_finite_number, mapping.values())):
        raise ValueError("Invalid finite stage values")
    return {int(key): value for key, value in mapping.items()}


def _valid_fold(record, fold):
    if (record["group"] != fold.group or sorted(record["donors"]) != sorted(fold.donors)
            or sorted(record["scored"]) != sorted(fold.scored)):
        raise ValueError("Fold members differ from eligibility")
    radii = _stage_values(record["r_s_centered_um"])
    _positive_radii(radii)
    ell = record["ell"]
    shares = _stage_values(record["share"])
    if not _finite_number(ell) or ell <= 0 or not all(0 <= value <= 1 for value in shares.values()):
        raise ValueError("Invalid correlation parameters")
    templates = record["templates"]
    if (templates.keys() != {str(stage) for stage in STAGES_MIN}
            or any(not cells or any(len(point) != 3 or not all(map(_finite_number, point))
                                    for point in cells.values()) for cells in templates.values())):
        raise ValueError("Invalid fold template")
    angles = record["angles"]
    for field, names in (("donor_nodes", fold.donors), ("held", fold.scored)):
        if angles[field].keys() != set(names):
            raise ValueError("Incomplete fold angles")
        for values in angles[field].values():
            _stage_values(values)
    rows = []
    for row in record["rows"]:
        row = dict(row, **{
            field: _stage_values(row[field])
            for field in ("p3_local_by_stage", "p3_full_by_stage", "n_edges_by_stage")
        })
        if (not re.fullmatch(r"[0-9a-f]{64}", row["edges_sha256"])
                or type(row["block"]) is not int or type(row["M"]) is not int
                or any(type(value) is not int for value in row["n_edges_by_stage"].values())):
            raise ValueError("Invalid stage score row")
        rows.append(row)
    check_main(rows, fold.scored, BLOCKS)
    for embryo in fold.scored:
        if len({row["edges_sha256"] for row in rows if row["embryo"] == embryo}) != 1:
            raise ValueError("Edges differ between blocks")
    recomputed = fold_record(fold, rows, radii, dict(ell=ell, share=shares), None, None)
    if not _stats_match(recomputed["deltas"], record["deltas"]):
        raise ValueError("Fold deltas differ from stage rows")
    return recomputed


def _valid_summary(raw, eligibility_raw, eligibility, fold_files, version):
    record = _json_record(raw)
    state = record["status"]
    if state not in (*STATUSES[:3], "不可计算") or "status" in eligibility:
        raise ValueError("Invalid summary terminal state")
    if record["eligibility_sha256"] != sha256(eligibility_raw).hexdigest():
        raise ValueError("Eligibility commit digest mismatch")
    if any(type(record[key]) is not int or record[key] != eligibility[key] for key in ("n", "k")):
        raise ValueError("Summary n or k differs from eligibility")
    expected = {f"fold_{fold.group}.json": fold for fold in folds(eligibility["eligible"], version=version)}
    manifest = record["folds_sha256"]
    if not isinstance(manifest, dict) or not manifest.keys() <= expected.keys():
        raise ValueError("Unexpected fold in summary")
    records = {}
    for name, digest in manifest.items():
        if sha256(fold_files[name]).hexdigest() != digest:
            raise ValueError("Fold digest mismatch")
        records[name] = _json_record(fold_files[name])
        if records[name].get("group") != expected[name].group:
            raise ValueError("Fold file group mismatch")
    if state == "不可计算":
        reason = record.get("error", "")
        statistics = set(_END_POINTS) | {"stats", "mean_diff", "by_embryo", "block_means", "n_lower",
                                         "group_means", "local_um", "normalized_comparison_status"}
        if not isinstance(reason, str) or not reason.strip() or statistics.intersection(record):
            raise ValueError("Invalid failure summary")
        return record
    if manifest.keys() != expected.keys():
        raise ValueError("Incomplete numerical fold collection")
    checked = [_valid_fold(records[name], fold) for name, fold in expected.items()]
    stats = aggregate(checked, eligible=eligibility["eligible"], version=version)
    for metric in ("local_um", "local_normalized"):
        for field in ("mean_diff", "by_embryo", "block_means", "n_lower"):
            observed = record[metric][field]
            reference = stats[metric][field]
            if not _stats_match(_parse_strict(_canonical_json(reference)), observed):
                raise ValueError("Summary statistic differs from the stage evidence")
    if status(stats["local_um"]) != state:
        raise ValueError("Summary status differs from the recomputed statistic")
    return record


def validate_commit_points(eligibility_csv, eligibility_json, summary_json, fold_files, expected_stages, *, version=V2):
    """Validate committed bytes and resolve the status without touching the filesystem.

    The caller supplies the independent name-selection table and a mapping of
    available fold basenames to bytes. Missing committed files can be None.
    """
    invalid = (ValueError, TypeError, AttributeError, KeyError, IndexError, OverflowError, csv.Error)
    try:
        eligibility = _valid_eligibility(eligibility_csv, eligibility_json, expected_stages, version)
    except invalid:
        return dict(eligibility_valid=False, summary_valid=False, status="不可计算")
    try:
        summary = _valid_summary(summary_json, eligibility_json, eligibility, fold_files, version)
    except invalid:
        return dict(eligibility_valid=True, summary_valid=False, status=eligibility.get("status", "不可计算"))
    return dict(eligibility_valid=True, summary_valid=True, status=summary["status"])
