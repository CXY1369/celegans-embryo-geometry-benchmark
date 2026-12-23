"""Frozen scenario source, synthetic datasets, and CMap B1 checks."""
from collections import Counter
from dataclasses import dataclass, replace
from hashlib import sha256
from itertools import chain
import math
import os
from pathlib import Path
import subprocess
from time import perf_counter
from typing import Callable

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from embryo4d.baselines.l0_causal import L0CausalGenerator
from embryo4d.baselines.l0_corr import KERNEL_JITTER, L0CorrGenerator, _kernel, _lookup, query_share
from embryo4d.eval.constants import STAGES_MIN, select_eval_frames
from embryo4d.eval.runner import _extract_true_stage_positions
from embryo4d.events.lineage import parse_cell_name
from embryo4d.manifest import sha256_file
from . import cmap, cmap_run, du2019, du_confirm, du_roll, du_uncompressed, du_uncompressed_posthoc, zenodo50_synth
from .cmap_version import V2, V2_DEPENDENCIES
from .du_uncompressed_synth import FALLBACK_CHILDREN
from .zenodo50 import _END_POINTS, _parse_strict, fit_diagnostics

CHECKS_DIR = cmap.BASE_DIR / "checks"
SOURCE_DIR = CHECKS_DIR / "scenario_source"
DEV_DIR = cmap.REPO_ROOT / "runs/cmap_dev"
NAMES_PATH = CHECKS_DIR / "names.json"
RECOVERY_SEED = 20261510
NULL_SEEDS = range(20261511, 20261531)
B_SEEDS = range(20261531, 20261551)
A_SEEDS = range(20261551, 20261556)
X_COLUMNS = ["source", "cell", "j", *cmap.BODY]
TOL = cmap.TOL_CMAP
TERMINAL = ("过关", "中间", "不过")
SOURCE_FILES = ("X.csv", "fit.json", "source.json")
DEPENDENCIES = (
    *(f"src/embryo4d/external/{file}.py" for file in (
        "cmap", "cmap_run", "cmap_synth", "du_roll", "du2019", "du_confirm", "du_uncompressed_posthoc",
        "zenodo50", "zenodo50_synth", "du_uncompressed", "du_uncompressed_synth")),
    *(f"src/embryo4d/{file}.py" for file in (
        "baselines/base", "baselines/l0", "baselines/l0_causal", "baselines/l0_corr", "audit/km",
        "audit/flags", "models/anchor", "models/features", "manifest", "eval/constants",
        "eval/membrane_free", "eval/metrics", "eval/runner", "events/lineage", "registration/body_axes")),
    "scripts/run_cmap_gates.py", "scripts/run_cmap.py",
)
PROTOCOLS = {
    "docs/plans/2026-12-12-cmap-within-set-protocol-final-claude.md":
        "19cfa0f80a583a8e67812839aebc8a3869021d84effb655bfe27cc6c126c9448",
    "docs/plans/2026-12-12-cmap-within-set-protocol-amendment1-final-claude.md":
        "31e716a655caae934524161efc6d91cf649aef06e38e10c7f1bc0fc4c8871848",
}
A_NOTE = ("既往合成归因里拟合得到的边际使独立臂变好约 0.024 µm"
          "（`docs/reviews/2026-12-11-synthetic-attribution-verification-claude.md`）；"
          "本次是否同因未验证，不据此外推")


def _path(path, *, output=False, version=None):
    return cmap.version_path(path, output=output, version=version)


def _read_json(path, *, version=None):
    return _parse_strict(_path(path, version=version).read_bytes())


def _write(path, data, *, version=None):
    path = _path(path, output=True, version=version)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    du_confirm._sync_dir(path.parent)
    return path


def _write_json(path, data, *, version=None):
    data = du_confirm._canonical_json(data)
    _parse_strict(data)
    return _write(path, data, version=version)


def _hash(path, *, version=None):
    return sha256_file(_path(path, version=version))


def _digests(folder, names, *, version=None):
    return {name: _hash(folder / name, version=version) for name in names}


def _source_output(out_dir):
    out = cmap.checked_path(out_dir, output=True)
    for file in SOURCE_FILES:
        path = out / file
        if path.exists() or path.is_symlink():
            raise FileExistsError(path)
    return out


def _load_source_axes(embryo, root):
    path = cmap.checked_path(root / "extracted" / f"{embryo}.txt")
    if not path.is_relative_to(root):
        raise ValueError(f"{embryo}: invalid source track path")
    return du_uncompressed_posthoc.load_axes(embryo, root)


def _build_source(out_dir, *, root, embryos):
    axes, nodes, positions, details, hashes = {}, {}, {}, {}, {}
    for e in embryos:
        hashes[e] = _hash(root / "extracted" / f"{e}.txt")
        a = axes[e] = _load_source_axes(e, root)
        chirality = du2019.chirality_pairs(a.traj_df)
        if not chirality["passed"]:
            raise ValueError(f"{e}: Du source chirality failure")
        nodes[e] = select_eval_frames(a.traj_df).sort_values("stage_min")  # Du clock, default 0.7 min.
        positions[e] = {}
        for (_, stage), cells in _extract_true_stage_positions(a.traj_df, nodes[e]).items():
            xyz = np.array(list(cells.values()))
            positions[e][stage] = dict(zip(cells, xyz - xyz.mean(axis=0), strict=True))
        details[e] = dict(frame_t0=int(a.frame_t0), n_frames=int(a.traj_df.frame.nunique()), chirality=chirality)
    by_stage = {s: du_roll.fit_stage_template({e: positions[e][s] for e in embryos}) for s in STAGES_MIN}
    frames, tables = [], []
    for i, e in enumerate(embryos, 1):
        stages = nodes[e]
        traj = du_roll.deroll_trajectory(axes[e].traj_df, stages.t_min, [by_stage[s].angles[e] for s in stages.stage_min])
        tables.append(du2019.tables_from_axes(replace(axes[e], traj_df=traj)))
        x = traj.assign(source=i, j=traj.frame - axes[e].frame_t0)
        x[cmap.BODY] = traj[cmap.BODY] - traj.groupby("frame")[cmap.BODY].transform("mean")
        frames.append(x.loc[x.j >= 0, X_COLUMNS])
    train = du2019.du_train_tables(du2019.concat_du(tables), embryos)
    causal, corr = L0CausalGenerator(), L0CorrGenerator("kernel", audit=[])
    for generator in (causal, corr):
        generator.fit(train, {}, "B2", "centered")
    params = corr.corr_params
    frozen = {"fit": zenodo50_synth._freeze(corr), **params, "all_zero": not any(params["share"].values()),
              **fit_diagnostics(corr)}
    x = pd.concat(frames, ignore_index=True).sort_values(["source", "j", "cell"])
    _write(out_dir / "X.csv", x.to_csv(index=False, float_format="%.17g").encode("utf-8"))
    _write_json(out_dir / "fit.json", frozen)
    return dict(input_sha256=hashes, embryos=details,
                angles={s: fitted.angles for s, fitted in by_stage.items()},
                iterations={s: fitted.n_iter for s, fitted in by_stage.items()},
                files=_digests(out_dir, SOURCE_FILES[:2]))


def build_source(*, out_dir=SOURCE_DIR, root=du_uncompressed.RAW_DIR, embryos=du_uncompressed.ALL) -> Path:
    out = _source_output(out_dir)
    root = cmap.checked_path(root)
    embryos = tuple(sorted(embryos))
    if out == SOURCE_DIR:
        if root != du_uncompressed.RAW_DIR or embryos != du_uncompressed.ALL:
            raise ValueError("Registered source requires the registered Du inputs")
        return run_source()
    if root == du_uncompressed.RAW_DIR and (out != DEV_DIR / "scenario_source" or embryos != du_uncompressed.ALL):
        raise ValueError("Du inputs require the registered or development source directory")
    start = perf_counter()
    try:
        result = dict(_build_source(out, root=root, embryos=embryos), passed=True)
    except Exception as error:
        result = _failure(error)
    checks = CHECKS_DIR if root == du_uncompressed.RAW_DIR else out.parent
    return _write_json(out / "source.json", {**_provenance(checks), **result, "seconds": perf_counter() - start})


def _v2_source_provenance(version):
    return dict(commit=_git("rev-parse", "HEAD"),
                dependencies_sha256=_digests(cmap.REPO_ROOT, V2_DEPENDENCIES, version=version),
                sampling_seed_sha256=sha256(cmap_run.seed_table(version=version).to_csv(index=False).encode()).hexdigest())


def _source_directory_v2(out, version):
    if version.name != "v2":
        raise ValueError("Scenario source requires v2")
    if out == version.checks_dir / "scenario_source":
        return "registered"
    if out.name == "scenario_source" and out.parent.parent == version.dev_dir:
        return "development"
    raise ValueError("Unexpected v2 scenario source directory")


def build_source_v2(out_dir, *, root=du_uncompressed.RAW_DIR, version=V2):
    out = _path(out_dir, output=True, version=version)
    root = _path(root, version=version)
    mode = _source_directory_v2(out, version)
    if (root == du_uncompressed.RAW_DIR) != (version.base_dir == V2.base_dir):
        raise ValueError("Du root and v2 output configuration must match")
    out.mkdir(exist_ok=False)
    start = perf_counter()
    result = dict(_v2_source_provenance(version), version=version.name, mode=mode, passed=False)
    try:
        if not version.source_expected or version.source_expected.keys() != set(SOURCE_FILES[:2]):
            raise ValueError("expected_source_digest_missing")
        archive = _path(root / "WT-uncompressed.7z", version=version)
        result["archive_sha256"] = _hash(archive, version=version)
        if result["archive_sha256"] != du_uncompressed.ARCHIVE_SHA256:
            raise ValueError("archive_digest")
        members = du_uncompressed.archive_member_hashes(archive)
        result["archive_members"] = sorted(members)
        result["archive_member_sha256"] = members
        if set(members) != {f"{embryo}.txt" for embryo in du_uncompressed.ALL}:
            raise ValueError("archive_members")
        result["input_sha256"] = _digests(root / "extracted", sorted(members), version=version)
        if result["input_sha256"] != members:
            raise ValueError("track_digest")
        result.update(_build_source(out, root=root, embryos=du_uncompressed.ALL))
        result["files"] = _digests(out, SOURCE_FILES[:2], version=version)
        if result["files"] != version.source_expected:
            raise ValueError("source_content_digest")
        result["passed"] = True
    except ValueError as error:
        known = {"expected_source_digest_missing", "archive_digest", "archive_members",
                 "track_digest", "source_content_digest"}
        result["error"] = str(error) if str(error) in known else type(error).__name__
    except Exception as error:
        result["error"] = type(error).__name__
    result["seconds"] = perf_counter() - start
    _write_json(out / "source.json", result, version=version)
    return result


def _verify_source_v2(out, *, version):
    mode = _source_directory_v2(out, version)
    files = _digests(out, SOURCE_FILES, version=version)
    science = {name: files[name] for name in SOURCE_FILES[:2]}
    record = _read_json(out / "source.json", version=version)
    if (not version.source_expected or science != version.source_expected or record.get("files") != science
            or record.get("version") != version.name or record.get("mode") != mode or record.get("passed") is not True):
        raise ValueError("Scenario source input or provenance mismatch")
    if mode == "registered":
        frozen = _read_json(out.parent / "source_digest_v2.json", version=version)
        if frozen != files:
            raise ValueError("Frozen scenario source digest mismatch")
    return files


@dataclass
class _Lookups:
    fallback_counts: Counter
    time_distances: list[float]

    @classmethod
    def empty(cls):
        return cls(Counter(dict.fromkeys(("AB", "P1", "P0", "mother"), 0)), [])

    def notes(self):
        return dict(fallback_counts=dict(self.fallback_counts), time_difference_min=_quantiles(self.time_distances))


def _quantiles(values):
    if not len(values):
        return dict.fromkeys(("min", "q1", "median", "q3", "max"), None)
    return dict(zip(("min", "q1", "median", "q3", "max"), np.quantile(values, [0, .25, .5, .75, 1]).tolist()))


class Source:
    def __init__(self, x, fit):
        self.x, self.fit = x, fit
        self._own = self._index(x, ["source", "cell"])
        mean = x.groupby(["cell", "j"], sort=False, as_index=False)[cmap.BODY].mean()
        self._base = self._index(mean, "cell")

    @staticmethod
    def _index(x, by):
        return {key: dict(zip(map(int, group.j), group[cmap.BODY].to_numpy(), strict=True))
                for key, group in x.groupby(by, sort=False)}

    @staticmethod
    def _nearest(occurrences, t, log):
        distance, j = min((abs(1.25 * j - t), j) for j in occurrences)
        if log is not None:
            log.time_distances.append(distance)
        return occurrences[j]

    def own(self, i, cell, t, *, log=None) -> np.ndarray | None:
        occurrences = self._own.get((i, cell))
        return self._nearest(occurrences, t, log) if occurrences is not None else None

    def base(self, cell, t, *, log=None) -> np.ndarray:
        return self._fallback(cell, t, log, frozenset())

    def _fallback(self, cell, t, log, visited):
        if cell in self._base:
            return self._nearest(self._base[cell], t, log)
        if cell in visited or cell is None:
            raise ValueError(f"No source position or observed ancestor for {cell}")
        visited = visited | {cell}
        if cell in FALLBACK_CHILDREN:
            if log is not None:
                log.fallback_counts[cell] += 1
            return np.mean([self._fallback(c, t, log, visited) for c in FALLBACK_CHILDREN[cell]], axis=0)
        if log is not None:
            log.fallback_counts["mother"] += 1
        return self._fallback(parse_cell_name(cell).inferred_mother, t, log, visited)


def load_source(out_dir=None, *, version=None) -> Source:
    checks = CHECKS_DIR if version is None else version.checks_dir
    registered = checks / "scenario_source"
    out = _path(registered if out_dir is None else out_dir, version=version)
    if version is not None and version.name == "v2":
        _verify_source_v2(out, version=version)
    elif out == registered:
        _check_source_digest(checks)
    record = _read_json(out / "source.json", version=version)
    if record.get("passed") is not True or record.get("files") != _digests(out, SOURCE_FILES[:2], version=version):
        raise ValueError("Source file digest or status mismatch")
    x = pd.read_csv(_path(out / "X.csv", version=version), dtype={"source": int, "cell": str, "j": int},
                    keep_default_na=False, converters={column: float for column in cmap.BODY})
    if (list(x.columns) != X_COLUMNS or x.empty or x[["source", "cell", "j"]].duplicated().any()
            or not x.source.between(1, 10).all() or (x.j < 0).any()
            or not x.cell.str.len().gt(0).all() or not np.isfinite(x[cmap.BODY].to_numpy(dtype=float)).all()):
        raise ValueError("Invalid frozen source rows")
    return Source(x, _read_json(out / "fit.json", version=version))


@dataclass(frozen=True)
class Skeleton:
    embryo: str
    serial: int
    group: str
    dt: float
    frame_t0: int
    frames: dict[int, tuple[str, ...]]


def skeleton(*, root=cmap.RAW_DIR, names_path=None, version=None) -> dict[str, Skeleton]:
    root = _path(root, version=version)
    options = {} if version is None else {"version": version}
    if root == cmap.RAW_DIR:
        cmap.verify_manifest(**options)
    if names_path is None:
        names_path = NAMES_PATH if version is None else version.checks_dir / "names.json"
    names = _read_json(names_path, version=version)
    if version is not None and version.name == "v2" and names.get("version") != version.name:
        raise ValueError("CMap names preflight version mismatch")
    if names.get("passed") is not True:
        raise ValueError("CMap names preflight did not pass")
    result = {}
    group_of = cmap_run.GROUP_OF if version is None else version.group_of
    for e in cmap.EVAL:
        filtered = cmap.read_names(e, root=root, **options)
        if filtered.anomalies:
            raise ValueError(f"{e}: name preflight anomalies")
        frame_t0, traj = cmap.name_frames(e, filtered)
        expected = names["embryos"][e]
        prior = {int(s): row for s, row in expected["stages"].items()}
        current = cmap.frame_table(e, traj)
        if frame_t0 != expected["frame_t0"] or current != prior or any("frame" not in row for row in current.values()):
            raise ValueError(f"{e}: skeleton differs from name preflight")
        frames = {int(f): tuple(sorted(cells)) for f, cells in traj.loc[traj.t_min >= 0].groupby("frame").cell}
        result[e] = Skeleton(e, cmap_run.SERIAL[e], group_of[e], cmap.DT[e], frame_t0, frames)
    return result


@dataclass
class Dataset:
    axes: dict[str, du2019.DuAxes]
    theta: dict[str, Callable]
    notes: dict


def _items(structure, *, version=None):
    if version is not None:
        group_of = version.group_of
        structure = {e: replace(item, group=group_of[e]) for e, item in structure.items()}
    return sorted(structure.values(), key=lambda item: item.serial)


def _roster(item):
    return sorted(set(chain.from_iterable(item.frames.values())))


def _rolls(rng, structure):
    j, d = rng.uniform(-90., 90., 8), rng.uniform(-20., 20., 8)

    def roller(peak, drift):
        return lambda t: np.interp(t, (10., 20., 200.), (0., peak, peak + drift))

    return {item.embryo: roller(j[item.serial - 1], d[item.serial - 1]) for item in _items(structure)}


def _time(item, frame):
    return (frame - item.frame_t0) * item.dt


def _axes(item, frames, theta):
    pieces = []
    for f, roster in sorted(item.frames.items()):
        t = _time(item, f)
        rotated = du_roll.rotate(frames[f], theta(t))
        pieces.append(pd.DataFrame(rotated, columns=cmap.BODY).assign(
            embryo=item.embryo, cell=roster, frame=f, t_min=t))
    trajectory = pd.concat(pieces, ignore_index=True)[["embryo", "cell", "frame", "t_min", *cmap.BODY]]
    return du2019.DuAxes(item.embryo, item.frame_t0, [item.frame_t0], np.eye(3), trajectory)


def make_null(seed, source, skeleton, *, noise=True, version=None) -> Dataset:
    rng = np.random.default_rng(seed)
    log = _Lookups.empty()
    offsets = {}
    for item in _items(skeleton, version=version):
        roster = _roster(item)
        offsets[item.embryo] = dict(zip(roster, rng.normal(0., 2., (len(roster), 3)), strict=True))
    theta = _rolls(rng, skeleton)
    axes = {}
    for item in _items(skeleton, version=version):
        e = item.embryo
        draws = iter(rng.normal(0., .3, (sum(map(len, item.frames.values())), 3)))
        frames = {}
        for f, roster in sorted(item.frames.items()):
            points = []
            for cell in roster:
                base, epsilon = source.base(cell, _time(item, f), log=log), next(draws)
                points.append(base + offsets[e][cell] + epsilon if noise else base)
            frames[f] = points
        axes[e] = _axes(item, frames, theta[e])
    return Dataset(axes, theta, log.notes())


def _rng(*words):
    return np.random.default_rng(np.random.SeedSequence(words))


def make_b(seed, source, skeleton, *, version=None) -> Dataset:
    assignment = _rng(seed, 0).permutation(10) + 1
    theta = _rolls(_rng(seed, 1), skeleton)
    log = _Lookups.empty()
    axes, allocation, counts, totals = {}, {}, {}, {}
    for item in _items(skeleton, version=version):
        e, k = item.embryo, item.serial
        allocation[e] = int(assignment[k - 1])
        cells = _roster(item)
        noise = dict(zip(cells, _rng(seed, 2, k).standard_normal((len(cells), 3)), strict=True))
        frames, count = {}, 0
        for f, roster in sorted(item.frames.items()):
            points = []
            for c in roster:
                t = _time(item, f)
                value = source.own(allocation[e], c, t, log=log)
                if value is None:
                    value = source.base(c, t, log=log) + source.fit["fit"]["global_iso_std"] * noise[c]
                    count += 1
                points.append(value)
            frames[f] = points
        axes[e] = _axes(item, frames, theta[e])
        counts[e], totals[e] = count, len(axes[e].traj_df)
    return Dataset(axes, theta, dict(**log.notes(), source_assignment=allocation, fallback_rows=counts,
                                     fallback_by_embryo={e: counts[e] / totals[e] for e in counts},
                                     fallback_fraction=sum(counts.values()) / sum(totals.values())))


def _thaw(record):
    gen = L0CorrGenerator("kernel")
    for field, value in record["fit"].items():
        if isinstance(value, list):
            value = {tuple(k) if field in zenodo50_synth._TUPLE_KEYS else k:
                     np.asarray(v) if isinstance(v, list) else v for k, v in value}
        setattr(gen, field, value)
    gen.corr_params = dict(ell=record["ell"], share={int(s): v for s, v in record["share"].items()})
    gen.n_unseen_fallbacks = 0
    return gen


def make_a(seed, source, skeleton, *, version=None, check_tables=False) -> Dataset:
    gen = _thaw(source.fit)
    theta = _rolls(_rng(seed, 9, 2), skeleton)
    log = _Lookups.empty()
    axes, missing = {}, {}
    for item in _items(skeleton, version=version):
        e, k = item.embryo, item.serial
        zeros = {f: np.zeros((len(cells), 3)) for f, cells in item.frames.items()}
        roster_axes = _axes(item, zeros, lambda t: 0.)
        # Lifespans depend on the roster and clock. In development, reserve the
        # adapter call for the finished synthetic trajectory.
        if check_tables:
            lifespans = cmap.build_embryo_cells_and_events(
                e, roster_axes.traj_df, roster_axes.frame_t0, dt_min=item.dt,
            ).cells_df
        else:
            lifespans = cmap.tables(roster_axes, dt={e: item.dt}).cells_df
        initial = set(item.frames[item.frame_t0])
        cells = _roster(item)
        independent = dict(zip(cells, _rng(seed, k, 0).standard_normal((len(cells), 3)), strict=True))
        known = [c for c in cells if c in gen.cell_mu]
        shared = {}
        if known:
            ref = np.stack([gen.cell_mu[c][5] for c in known])
            kernel = _kernel(cdist(ref, ref), gen.corr_params["ell"])
            chol = np.linalg.cholesky((kernel + KERNEL_JITTER * np.eye(len(known))) / (1 + KERNEL_JITTER))
            shared = dict(zip(known, chol @ _rng(seed, k, 1).standard_normal((len(known), 3)), strict=True))
        birth_info = {r.cell: (gen.t0_birth.get(r.cell, 0.) if r.cell in initial else r.birth_t_min,
                               r.founder, r.generation) for r in lifespans.itertuples()}
        frames, missing[e] = {}, 0
        for f, roster in sorted(item.frames.items()):
            time = _time(item, f)
            share = query_share(gen.corr_params["share"], None, time)
            points = []
            for c in roster:
                birth, founder, generation = birth_info[c]
                latent = independent[c]
                if c not in initial and not np.isfinite(birth):
                    points.append(source.base(c, time, log=log) + gen.global_iso_std * latent)
                    missing[e] += 1
                    continue
                mu, factor = _lookup(gen, c, time, birth, np.nan, founder, generation)
                if c in shared:
                    latent = np.sqrt(1 - share) * latent + np.sqrt(share) * shared[c]
                points.append(mu + factor @ latent)
            frames[f] = points
        axes[e] = _axes(item, frames, theta[e])
        if check_tables:
            cmap.tables(axes[e], dt={e: item.dt})
    return Dataset(axes, theta, dict(**log.notes(), missing_birth_fallbacks=missing))


def run_dataset(dataset, *, dt=None, angles_by_group=None, version=None) -> dict:
    start = perf_counter()
    try:
        options = {} if version is None else {"version": version}
        seeds = cmap_run.seed_table(**options)
        if set(dataset.axes) != set(cmap.EVAL):
            raise ValueError("Incomplete CMap synthetic cohort")
        folds = cmap_run.folds(cmap.EVAL, **options)
        cmap_run.check_folds(folds, cmap.EVAL, version)
        records = [
            cmap_run.run_fold(f, dataset.axes, seeds=seeds, dt=dt,
                              angles=None if angles_by_group is None else angles_by_group[f.group],
                              describe=False, **options).record for f in folds
        ]
        stats = (cmap_run.aggregate(records, eligible=cmap.EVAL, version=version)
                 if version is not None and version.name == "v2" else cmap_run.aggregate(records))
        if not all(math.isfinite(stats[key]["mean_diff"]) for key in _END_POINTS):
            raise ValueError("Nonfinite synthetic statistic")
        return dict(stats, status=cmap_run.status(stats["local_um"]), fold_fit={
            r["group"]: dict(ell=r["ell"], share=r["share"], fit_diagnostics=r["fit_diagnostics"],
                             n_donors=len(r["donors"]), seconds=r["seconds"]) for r in records
        }, model_seconds=perf_counter() - start)
    except Exception as error:
        if version is not None and version.name == "v2":
            return dict(passed=False, error=type(error).__name__, status="不可计算")
        return dict(_failure(error), status="不可计算")


def _recovery_skeleton(items, *, version=None):
    first = _items(items)[0]
    group_of = cmap_run.GROUP_OF if version is None else version.group_of
    return {e: replace(item, dt=first.dt, frame_t0=first.frame_t0, frames=first.frames,
                       group=item.group if version is None else group_of[e]) for e, item in items.items()}


def recovery_keys(*, version=None):
    groups = cmap.GROUPS if version is None else version.groups
    return {(group, stage, embryo) for group in groups for stage in STAGES_MIN for embryo in cmap.EVAL}


def validate_recovery(records, *, version=None):
    records = list(records)
    keys = [row[:3] for row in records]
    errors = [error for *_, error in records if math.isfinite(error)]
    failures = [dict(group=g, stage=s, embryo=e, error=error if math.isfinite(error) else None)
                for g, s, e, error in records if not math.isfinite(error) or error >= .1]
    passed = not failures and len(keys) == len(set(keys)) and set(keys) == recovery_keys(version=version)
    return dict(passed=passed, n=len(records), errors_deg=_quantiles(errors), max_error_deg=max(errors, default=None),
                failures=failures, **({} if passed else {"error": "恢复夹具未满足角误差门槛或角度项数"}))


def _recover(source, items, *, version=None):
    options = {} if version is None else {"version": version}
    seed = RECOVERY_SEED if version is None else version.recovery_seed
    dataset = make_null(seed, source, _recovery_skeleton(items, **options), noise=False, **options)
    selected = {e: select_eval_frames(a.traj_df, tol_min=TOL).set_index("stage_min").t_min
                for e, a in dataset.axes.items()}
    records = []
    for fold in cmap_run.folds(dataset.axes, **options):
        fitted = cmap_run.fold_angles({e: dataset.axes[e] for e in fold.donors},
                                      {e: dataset.axes[e] for e in fold.scored}, **options)
        for stage in STAGES_MIN:
            estimate = fitted.donor_nodes | fitted.held
            raw = {e: -dataset.theta[e](selected[e][stage]) for e in estimate}
            gauge = du_roll.circular_mean([raw[e] for e in fold.donors])
            for e, nodes in estimate.items():
                expected = du_roll.wrap(raw[e] - gauge)
                error = abs(du_roll.wrap(nodes[stage] - expected))
                records.append((fold.group, stage, e, error))
    return dict(validate_recovery(records, **options), notes=dataset.notes)


def _failure(error):
    return dict(passed=False, error=f"{type(error).__name__}: {error}")


def _git(*args):
    return subprocess.check_output(["git", *args], cwd=cmap.REPO_ROOT, text=True).rstrip("\n")


def _provenance(checks):
    return dict(
        commit=_git("rev-parse", "HEAD"), git_status=_git("status", "--short"),
        dependencies_sha256=_digests(cmap.REPO_ROOT, DEPENDENCIES),
        sampling_seed_sha256=sha256(cmap_run.seed_table().to_csv(index=False).encode("utf-8")).hexdigest(),
        names_sha256=_hash(checks / "names.json"),
    )


def _baseline(checks):
    protocols = _digests(cmap.REPO_ROOT, PROTOCOLS)
    if protocols != PROTOCOLS:
        raise ValueError("Frozen protocol digest mismatch")
    return dict(**_provenance(checks), protocol_sha256=protocols,
                open_sha256=_hash(checks / "open.json"), versions=du_confirm._runtime_versions())


def _settings(checks_dir, root):
    checks = cmap.checked_path(checks_dir, output=True)
    root = cmap.checked_path(root)
    if (root == cmap.RAW_DIR) != (checks == CHECKS_DIR):
        raise ValueError("Registered CMap input and checks directories must be paired")
    return checks, root


def _prerequisites(checks, *names):
    files = ("names.json", "open.json", *names)
    for name in files:
        if _read_json(checks / name).get("passed") is not True:
            raise ValueError(f"Prerequisite did not pass: {name}")
    return _digests(checks, files)


def _start(path, seed=None):
    path = cmap.checked_path(path, output=True)
    if path.exists():
        raise FileExistsError(path)
    marker = path.with_name(path.name + ".started")
    return _write_json(marker, dict(utc=du_confirm._now(), pid=os.getpid(), seed=seed))


def _check_source_digest(checks):
    path = checks / "b1_source_digest.json"
    source = (checks / "scenario_source")
    expected = _read_json(path)
    if expected != _digests(source, SOURCE_FILES):
        raise ValueError("Frozen source digest mismatch")
    return expected


def _validate_baseline(checks):
    current = _baseline(checks)
    baseline = _read_json(checks / "b1_baseline.json")
    overlap = baseline.pop("seed_overlap")
    if not isinstance(overlap, dict) or overlap.get("hits") != [] or overlap.get("plain_hits") != []:
        raise ValueError("Baseline sampling overlap check did not pass")
    differing = sorted(key for key in current.keys() | baseline.keys() if current.get(key) != baseline.get(key))
    if differing:
        raise ValueError(f"B1 baseline mismatch: {differing}")
    return current


def _prepare(checks, series):
    previous = ["scenario_source/source.json"]
    if series != "recovery":
        previous.append("recovery.json")
    if series in {"b", "a"}:
        previous.append("null_summary.json")
    if series == "a":
        previous.append("b_summary.json")
    prerequisites = _prerequisites(checks, *previous)
    baseline = _validate_baseline(checks)
    source = _check_source_digest(checks)
    for name in previous:
        record = _read_json(checks / name)
        if any(record.get(key) != value for key, value in baseline.items()):
            raise ValueError(f"{name}: prerequisite differs from the B1 baseline")
        if name != "scenario_source/source.json" and record.get("source_sha256") != source:
            raise ValueError(f"{name}: prerequisite refers to a different scenario source")
    return dict(**baseline, prerequisite_sha256=prerequisites, source_sha256=source)


def _finish(path, operation, metadata, seed=None):
    _start(path, seed)
    started = perf_counter()
    try:
        outcome = operation(started)
    except Exception as error:
        outcome = _failure(error)
    outcome.setdefault("seconds", perf_counter() - started)
    return _write_json(path, dict(**metadata, **outcome, seed=seed))


def run_source(*, checks_dir=CHECKS_DIR, root=cmap.RAW_DIR, du_root=du_uncompressed.RAW_DIR,
               embryos=du_uncompressed.ALL):
    checks, _ = _settings(checks_dir, root)
    du_root = cmap.checked_path(du_root)
    embryos = tuple(sorted(embryos))
    registered_inputs = du_root == du_uncompressed.RAW_DIR and embryos == du_uncompressed.ALL
    if (checks == CHECKS_DIR) != registered_inputs or (du_root == du_uncompressed.RAW_DIR and not registered_inputs):
        raise ValueError("Registered Du inputs require the registered source invocation")
    out = _source_output(checks / "scenario_source")
    path = out / "source.json"
    prereqs = _prerequisites(checks)
    baseline = _baseline(checks)
    baseline_path = checks / "b1_baseline.json"
    if baseline_path.exists() or path.with_name(path.name + ".started").exists():
        raise FileExistsError("Registered source already started")
    overlap = cmap_run.check_seed_overlap()
    _write_json(baseline_path, dict(**baseline, seed_overlap=overlap))

    def build(_):
        result = _build_source(out, root=du_root, embryos=embryos)
        if checks == CHECKS_DIR:
            dev = _digests(DEV_DIR / "scenario_source", SOURCE_FILES[:2])
            if dev != result["files"]:
                raise ValueError("Registered and final development source files differ")
            result["matches_dev_source"] = True
        return dict(result, passed=True)

    result = _finish(path, build, dict(**baseline, prerequisite_sha256=prereqs))
    if _read_json(result)["passed"]:
        _write_json(checks / "b1_source_digest.json", _digests(out, SOURCE_FILES))
    return result


def check_recovery(*, checks_dir=CHECKS_DIR, root=cmap.RAW_DIR):
    checks, root = _settings(checks_dir, root)
    metadata = _prepare(checks, "recovery")
    return _finish(checks / "recovery.json",
                   lambda _: _recover(load_source(checks / "scenario_source"),
                                      skeleton(root=root, names_path=checks / "names.json")),
                   metadata, RECOVERY_SEED)


def _run_registered(seed, series, allowed, builder, checks_dir, root):
    if seed not in allowed:
        raise ValueError(f"Unregistered {series} seed {seed}")
    checks, root = _settings(checks_dir, root)
    metadata = _prepare(checks, series)
    first = series == "null" and seed == allowed[0]
    if series == "null" and not first:
        first_path = checks / f"null/{allowed[0]}.json"
        prior = _read_json(first_path)
        if (prior.get("passed") is not True or prior.get("status") not in TERMINAL
                or prior.get("projected_seconds", math.inf) > 8 * 3600):
            raise ValueError("First null dataset did not pass or exceeds the eight-hour budget")
        if any(prior.get(key) != value for key, value in metadata.items()):
            raise ValueError("First null dataset uses different inputs")
        metadata["first_null_sha256"] = _hash(first_path)

    def evaluate(start):
        source = load_source(checks / "scenario_source")
        if series == "a" and source.fit["all_zero"]:
            return dict(passed=True, skipped=True)
        structure = skeleton(root=root, names_path=checks / "names.json")
        dataset = builder(seed, source, structure)
        result = run_dataset(dataset)
        result["notes"] = dataset.notes
        passed = result["status"] in TERMINAL
        if series == "a" and not passed:
            return dict(result, passed=False, status="不可用")
        if first:
            result["seconds"] = perf_counter() - start
            forecast = result["seconds"] * len(allowed)
            result["projected_seconds"] = forecast
            if forecast > 8 * 3600:
                result["error"] = "First null dataset projects more than eight hours"
                passed = False
        return dict(result, passed=passed)

    return _finish(checks / series / f"{seed}.json", evaluate, metadata, seed)


def run_null(seed, *, checks_dir=CHECKS_DIR, root=cmap.RAW_DIR):
    return _run_registered(seed, "null", NULL_SEEDS, make_null, checks_dir, root)


def run_b(seed, *, checks_dir=CHECKS_DIR, root=cmap.RAW_DIR):
    return _run_registered(seed, "b", B_SEEDS, make_b, checks_dir, root)


def run_a(seed, *, checks_dir=CHECKS_DIR, root=cmap.RAW_DIR):
    return _run_registered(seed, "a", A_SEEDS, make_a, checks_dir, root)


def _terminal_records(records, allowed):
    return set(records) == set(allowed) and all(
        r.get("passed") is True and r.get("status") in TERMINAL
        and math.isfinite(r.get("local_um", {}).get("mean_diff", math.nan)) for r in records.values()
    )


def _null_gate(records, allowed):
    complete = _terminal_records(records, allowed)
    n_pass = sum(r.get("status") == "过关" for r in records.values())
    means = [r["local_um"]["mean_diff"] for r in records.values()] if complete else []
    mean = math.fsum(means) / len(means) if complete else None
    se = float(np.std(means, ddof=1) / math.sqrt(len(means))) if complete else None
    lower = mean - 2 * se if complete else None
    passed = complete and n_pass <= 1 and lower >= cmap_run.PASS_MEAN_UM
    return dict(passed=passed, complete=complete, n_pass=n_pass, mean=mean, se=se, mean_minus_2se=lower,
                **({} if passed else {"error": "零假设闸未通过"}))


def _b_gate(records, allowed):
    complete = _terminal_records(records, allowed)
    count = sum(r.get("status") == "过关" for r in records.values())
    passed = complete and count >= math.ceil(.8 * len(allowed))
    return dict(passed=passed, complete=complete, n_pass=count,
                **({} if passed else {"error": "灵敏度未验证"}))


def _a_summary(records, allowed):
    skipped = all(row.get("skipped") is True for row in records.values())
    if not skipped and any(
        row.get("skipped") or not ((row.get("passed") is True and row.get("status") in TERMINAL)
                                   or (row.get("passed") is False and row.get("status") == "不可用" and row.get("error")))
        for row in records.values()
    ):
        raise ValueError("Scenario A has inconsistent or incomplete results")
    return dict(passed=set(records) == set(allowed), skipped=skipped, explanation=A_NOTE)


def _summarize(series, allowed, gate, checks_dir, root):
    checks, _ = _settings(checks_dir, root)
    metadata = _prepare(checks, series)

    def summarize(_):
        directory = cmap.checked_path(checks / series)
        expected = {f"{seed}.json" for seed in allowed}
        if {p.name for p in directory.glob("*.json")} != expected:
            raise ValueError(f"{series}: result seed set differs from registration")
        records = {}
        first_digest = _hash(directory / f"{allowed[0]}.json") if series == "null" else None
        for seed in allowed:
            result = _read_json(directory / f"{seed}.json")
            if type(result.get("seed")) is not int or result["seed"] != seed:
                raise ValueError(f"{series}: filename and result seed differ")
            if any(result.get(key) != value for key, value in metadata.items()):
                raise ValueError(f"{series}: result provenance differs for {seed}")
            if series == "null" and seed != allowed[0] and result.get("first_null_sha256") != first_digest:
                raise ValueError(f"null: first dataset digest differs for {seed}")
            records[seed] = result
        summarized = {
            seed: {k: result[k] for k in (
                "status", "skipped", "error", "local_um", "local_normalized", "fold_fit", "seconds",
                "notes", "projected_seconds") if k in result}
            for seed, result in records.items()
        }
        return dict(gate(records, allowed), datasets=summarized, datasets_sha256=_digests(directory, sorted(expected)))

    return _finish(checks / f"{series}_summary.json", summarize, metadata)


def summarize_null(*, checks_dir=CHECKS_DIR, root=cmap.RAW_DIR):
    return _summarize("null", NULL_SEEDS, _null_gate, checks_dir, root)


def summarize_b(*, checks_dir=CHECKS_DIR, root=cmap.RAW_DIR):
    return _summarize("b", B_SEEDS, _b_gate, checks_dir, root)


def summarize_a(*, checks_dir=CHECKS_DIR, root=cmap.RAW_DIR):
    return _summarize("a", A_SEEDS, _a_summary, checks_dir, root)


def _dev_inputs():
    return load_source(DEV_DIR / "scenario_source"), skeleton()


def dev_null():
    started = perf_counter()
    source, structure = _dev_inputs()
    dataset = make_null(20269981, source, structure)
    result = run_dataset(dataset)
    path = DEV_DIR / "dev_null.json"
    return _write_json(path, dict(**_provenance(CHECKS_DIR), **result, notes=dataset.notes, seed=20269981,
                                  passed=result["status"] in TERMINAL, seconds=perf_counter() - started))


def dev_build():
    started = perf_counter()
    source, structure = _dev_inputs()
    results = {}
    for label, builder in (("b", make_b), ("a", make_a)):
        dataset = builder(20269982, source, structure)
        for axes in dataset.axes.values():
            if not np.isfinite(axes.traj_df[cmap.BODY].to_numpy()).all():
                raise ValueError(f"Nonfinite dev-build {label} positions")
            cmap.tables(axes)
        results[label] = dataset.notes
    return _write_json(DEV_DIR / "dev_build.json",
                       dict(**_provenance(CHECKS_DIR), notes=results, seed=20269982, passed=True,
                            seconds=perf_counter() - started))
