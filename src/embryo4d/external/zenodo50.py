"""Sealed, batch-held-out Zenodo 50 confirmation."""

from collections import Counter
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from hashlib import file_digest, sha256
from io import BytesIO
from itertools import product
import json
import math
import os
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

from embryo4d.baselines.l0 import MIN_SAMPLES_FULL_COV
from embryo4d.baselines.l0_causal import L0CausalGenerator
from embryo4d.baselines.l0_corr import KERNEL_JITTER, LENGTH_GRID, SHARE_GRID, L0CorrGenerator
from embryo4d.baselines.reference_r import ReferenceRGenerator
from embryo4d.eval.constants import (
    FRAME_TOL_MIN, P3_KNN_K, compute_rs_tables, make_sample_seeds, select_eval_frames,
)
from embryo4d.eval.membrane_free import Arm, sample_arms, score_samples
from embryo4d.eval.metrics import compute_pairwise_distance_rms_stage
from embryo4d.eval.runner import (
    _compute_real_stage_nn_p01, _compute_train_stage_means_and_vars, _extract_true_stage_positions,
)
from embryo4d.events.lineage import parse_cell_name
from embryo4d.manifest import get_git_info, sha256_file
from . import du_confirm, du_uncompressed
from .du2019 import (
    REPO_ROOT, DU_EVAL, AxisGeometryError, SealedDataError, axes_from_coordinates,
    chirality_pairs, concat_du, du_train_tables, tables_from_axes,
)
from .du_confirm import (
    Context, _canonical_json, _positive_radii, _prepare_query, _runtime_versions, _score_main,
    _sync_dir, _write_json, _write_text, check_main,
)

ARCHIVE = REPO_ROOT / "data/raw_archive/zenodo_16878148_bao_twin_attention/embryo_data.zip"
PROTOCOL = REPO_ROOT / "docs/plans/2026-12-10-zenodo50-within-set-protocol-final-claude.md"
PROTOCOL_SHA256 = "ab641aff34b682af7d6a5756d500f8e25c59354ee1b10160e79fa178b47a2ff0"
REFERENCE = REPO_ROOT / "docs/reviews/2026-12-10-zenodo50-open-reference-output-claude.txt"
REFERENCE_SHA256 = "8fe51476bb45cb20dc2b286439186fc2ed43081838f240b17b8ed1280b70c35a"
BASE_DIR = REPO_ROOT / "runs/zenodo50_confirmation"
MARKER_PATH = BASE_DIR / "UNSEALED.json"
WORKBOOK = "WT_edited/50-wt-embryos.xlsx"
VOXEL_UM, DT_MIN = (0.254, 0.254, 1.0), 1.25
STAGES_Z = tuple(range(10, 180, 10))
T_CUT_MIN = 171.25
SEED_BASE, BLOCKS, M = 20261401, (10, 11, 12, 13), 16
PASS_MEAN_UM, PASS_MEAN_NORMALIZED = -0.02, -0.002
MIN_N, MIN_K, MIN_NEGATIVE_BLOCKS = 30, 8, 3
STATUSES = ("过关", "中间", "不过", "不完整", "不可计算")
ELIGIBILITY_RESULTS = ("合格", "无法定轴", "手性不合格", "阶段覆盖不合格", "技术异常")
WINDOWS = ((10, 40), (50, 90), (100, 170))
ARMS = ("L0_causal", "L0_corr")
XYZ = ["ap", "lr", "dv"]
OPEN = (
    "ZD_BV82_WT_20110419_3_s1_emb1", "ZD_RW10348_WT_20110126_2_s1_emb2",
    "ZD_RW10425_WT_20100412_2_s1_emb1", "ZD_RW10434_20110126_2_s3_emb1",
    "ZD_RW10714_WT_20110724_1_s1_emb1",
)
BATCH_COUNTS = {
    "20110126_2": (2, 7), "20110724_1": (1, 8), "20110427_3": (0, 6),
    "20110419_3": (1, 4), "20100412_2": (1, 4), "20110428_3": (0, 5),
    "20110426_1": (0, 4), "20110502_1": (0, 3), "20110429_2": (0, 2),
    "20110725_1": (0, 1), "20110726_1": (0, 1),
}
ID_PATTERN = re.compile(r"(?P<folder>ZD_[A-Za-z0-9]+(?:_WT)?_(?P<session>\d{8}_\d+))_s\d+_emb\d+")
TRACK_PATTERN = re.compile(r"nuclei/t(\d{3})-nuclei")
ELIGIBILITY_COLUMNS = (
    "embryo", "session", "result", "reason", "frame_t0", "aba_frame", "aba_diff",
    "abp_frame", "abp_diff", "rejected_name_kinds", "rejected_rows",
)
PROTECTED_RUNS = tuple(REPO_ROOT / "runs" / name for name in (
    "du_confirmation", "du_uncompressed_confirmation", "du_uncompressed_posthoc",
))


class StartupFailure(RuntimeError):
    pass


class FoldFailure(ValueError):
    pass


def checked_path(path):
    path = Path(path)
    if any(candidate.is_relative_to(root) for candidate in (Path(os.path.abspath(path)), path.resolve())
           for root in PROTECTED_RUNS):
        raise ValueError("Path overlaps a protected run directory")
    return path


def _members(embryo):
    match = ID_PATTERN.fullmatch(embryo)
    if match is None:
        raise ValueError("Invalid Zenodo embryo ID")
    stem = f"WT_edited/{match['folder']}/{embryo}_edited"
    return match["folder"], match["session"], stem + ".xml", stem + ".zip"


def whitelist(inv):
    return (*sorted(member for e in inv.embryo for member in _members(e)[2:]), WORKBOOK)


def inventory(archive=ARCHIVE):
    """Discover IDs from the directory, then construct exact member paths."""
    with ZipFile(archive) as outer:
        names = outer.namelist()
    candidates = (Path(member).name.removesuffix("_edited.xml") for member in names
                  if member.startswith("WT_edited/") and member.endswith("_edited.xml"))
    rows = []
    counts = Counter(names)
    for embryo in sorted(candidates):
        folder, session, xml, position = _members(embryo)
        if counts[xml] != 1 or counts[position] != 1:
            raise ValueError(f"{embryo}: missing or duplicate registered member")
        rows.append((embryo, len(rows) + 1, folder, session, "open" if embryo in OPEN else "eval", xml, position))
    inv = pd.DataFrame(rows, columns=["embryo", "nn", "folder", "session", "group", "xml_member", "zip_member"])
    batches = {
        session: (int((group.group == "open").sum()), int((group.group == "eval").sum()))
        for session, group in inv.groupby("session")
    }
    if len(inv) != 50 or inv.embryo.duplicated().any() or counts[WORKBOOK] != 1 or batches != BATCH_COUNTS:
        raise ValueError("Archive inventory differs from the registered 50-embryo cohort")
    return inv


@dataclass(frozen=True, eq=False)
class _Access:
    archive: Path
    marker: Path
    marker_sha256: str


_ISSUED = set()


def open_once(lock_sha256, *, marker_path=MARKER_PATH, archive=ARCHIVE):
    marker = checked_path(marker_path)
    if marker.is_symlink():
        raise FileExistsError(marker)
    marker = marker.resolve()
    archive = checked_path(archive).resolve()
    if archive == ARCHIVE.resolve() and marker != MARKER_PATH.resolve():
        raise StartupFailure("Registered data require the registered one-shot marker")
    if not re.fullmatch(r"[0-9a-f]{64}", lock_sha256):
        raise ValueError("Invalid lock digest")
    marker.parent.mkdir(parents=True, exist_ok=True)
    data = _canonical_json({"lock_sha256": lock_sha256, "utc": datetime.now(timezone.utc).isoformat()})
    descriptor = os.open(marker, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "wb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    _sync_dir(marker.parent)
    token = _Access(archive, marker, sha256(data).hexdigest())
    _ISSUED.add(token)
    return token


def _position_zip(embryo, archive):
    _, _, _, member = _members(embryo)
    with ZipFile(archive) as outer:
        return outer.read(member)


def _nuclei_rows(embryo, *, coordinates, access=None, archive=ARCHIVE):
    archive = checked_path(archive)
    if coordinates and embryo not in OPEN:
        if (not isinstance(access, _Access) or access not in _ISSUED
                or access.archive != Path(archive).resolve() or not access.marker.is_file()
                or sha256_file(access.marker) != access.marker_sha256):
            raise SealedDataError(f"{embryo}: coordinates are sealed")

    rows, seen, rejected = [], set(), set()
    rejected_rows, valid = 0, Counter()
    with ZipFile(BytesIO(_position_zip(embryo, archive))) as inner:
        frames = {}
        for member in inner.namelist():
            match = TRACK_PATTERN.fullmatch(member)
            if match:
                frame = int(match[1])
                if frame in frames:
                    raise ValueError(f"{embryo}: duplicate frame member {frame}")
                frames[frame] = member
        for frame, member in sorted(frames.items()):
            with inner.open(member) as stream:
                for line_number, line in enumerate(stream, start=1):
                    fields = line.split(b",")
                    if len(fields) < 2 or fields[1].strip() != b"1":
                        continue
                    valid[frame] += 1
                    if len(fields) < 10:
                        raise ValueError(f"{embryo}: malformed row in frame {frame}, line {line_number}")
                    # Only decode the name, never decode the row into a text record.
                    name = fields[9].strip().decode("utf-8")
                    try:
                        parse_cell_name(name)
                    except ValueError:
                        rejected.add(name)
                        rejected_rows += 1
                        continue
                    if (frame, name) in seen:
                        raise ValueError(f"{embryo}: Duplicate cell {name!r} in frame {frame}")
                    seen.add((frame, name))
                    row = (embryo, name, frame)
                    if coordinates:
                        # Do not include raw column values in parser errors.
                        try:
                            pos = tuple(float(fields[i]) * scale for i, scale in zip(range(5, 8), VOXEL_UM))
                        except ValueError:
                            raise ValueError(f"{embryo}: invalid position in frame {frame}, line {line_number}") from None
                        if not np.isfinite(pos).all():
                            raise ValueError(f"{embryo}: nonfinite position in frame {frame}, line {line_number}")
                        row += pos
                    rows.append(row)
    columns = ["embryo", "cell", "frame"] + (["seg_x", "seg_y", "seg_z"] if coordinates else [])
    df = pd.DataFrame(rows, columns=columns)
    df.attrs.update(rejected_name_kinds=len(rejected), rejected_rows=rejected_rows, valid_by_frame=dict(valid))
    return df


def read_names(embryo, *, archive=ARCHIVE):
    return _nuclei_rows(embryo, coordinates=False, archive=archive)


def read_coordinates(embryo, *, access=None, archive=ARCHIVE):
    return _nuclei_rows(embryo, coordinates=True, access=access, archive=archive)


def tables_from_truncated_axes(axes):
    truncated = axes.traj_df.loc[axes.traj_df.t_min <= T_CUT_MIN].copy()
    select_eval_frames(truncated, stages=STAGES_Z)
    return tables_with_cutoff_censoring(replace(axes, traj_df=truncated))


def tables_with_cutoff_censoring(axes):
    tables = tables_from_axes(axes)
    # A name overlap can expose daughter tracks before the mother's last frame.
    # When that mother is still observed at the cutoff, its division is censored.
    last_frame = int(tables.traj_df.frame.max())
    censored = tables.events_df.mother_end_frame == last_frame
    if censored.any():
        cells = tables.cells_df.copy()
        mothers = cells.cell.isin(tables.events_df.loc[censored, "mother"])
        daughters = cells.mother.isin(cells.loc[mothers, "cell"])
        cells.loc[mothers, ["div_t_min", "cycle_min"]] = np.nan
        cells.loc[mothers, "end_reason"] = "recording_end"
        cells.loc[daughters, ["birth_t_min", "cycle_min"]] = np.nan
        tables = replace(tables, cells_df=cells, events_df=tables.events_df.loc[~censored].copy())
    return tables


def expected_open_result(embryo):
    return "手性不合格" if embryo == OPEN[-1] else "合格"


def prepare(embryo, access=None, *, archive=ARCHIVE):
    row = {"embryo": embryo, "session": _members(embryo)[1]}
    try:
        data = read_coordinates(embryo, access=access, archive=archive)
        row.update({key: data.attrs[key] for key in ("rejected_name_kinds", "rejected_rows")})
        axes = axes_from_coordinates(embryo, data)
        row["frame_t0"] = int(axes.frame_t0)
        hand = chirality_pairs(axes.traj_df)
        passed = hand.pop("passed")
        row.update(hand)
        if not passed:
            return {**row, "result": "手性不合格"}, None
        try:
            prepared = tables_from_truncated_axes(axes)
        except ValueError as exc:
            if "nearest frame exceeds tolerance" in str(exc):
                return {**row, "result": "阶段覆盖不合格", "reason": str(exc)}, None
            raise
    except AxisGeometryError as exc:
        return {**row, "result": "无法定轴", "reason": str(exc)}, None
    except Exception as exc:
        return {**row, "result": "技术异常", "reason": f"{type(exc).__name__}: {exc}"}, None
    prepared.traj_df.attrs.update(data.attrs)
    return {**row, "result": "合格"}, prepared


@dataclass(frozen=True)
class Fold:
    session: str
    donors: tuple[str, ...]
    scored: tuple[str, ...]


def folds(eligible, inv):
    cohort = inv.loc[inv.embryo.isin(eligible)].sort_values("nn")
    result = []
    for session, batch in cohort.groupby("session", sort=True):
        scored = tuple(batch.loc[batch.group == "eval", "embryo"])
        if scored:
            result.append(Fold(session, tuple(cohort.loc[cohort.session != session, "embryo"]), scored))
    return result


def seed_table(inv):
    rows = [(e.embryo, b, i, seed) for e in inv.sort_values("nn").itertuples() if e.group == "eval"
            for b in BLOCKS for i, seed in enumerate(make_sample_seeds(SEED_BASE, e.nn, b, M))]
    seeds = pd.DataFrame(rows, columns=["embryo", "block", "sample", "seed"])
    # The registered uncompressed evaluation cohort is numbered 03 through 10.
    previous = set(du_confirm.seed_table(DU_EVAL).seed)
    previous.update(seed for nn in range(3, 11) for block in du_uncompressed.BLOCKS
                    for seed in make_sample_seeds(du_uncompressed.SEED_BASE, nn, block, du_uncompressed.M))
    if len(seeds) != 2880 or seeds.seed.duplicated().any() or previous.intersection(seeds.seed):
        raise ValueError("Registered sampling seeds are incomplete or overlap")
    return seeds


def new_arms():
    return L0CausalGenerator(), L0CorrGenerator("kernel", stages=STAGES_Z, audit=[])


@dataclass
class FoldResult:
    record: dict
    reporting: dict


def run_fold(fold, prepared, *, arm_factory=new_arms, seeds, describe=True):
    try:
        return _run_fold(fold, prepared, arm_factory, seeds, describe)
    except Exception as exc:
        raise FoldFailure(f"{fold.session}: {exc}") from exc


def _run_fold(fold, prepared, arm_factory, seeds, describe):
    tables = concat_du([prepared[e] for e in fold.donors])
    train = du_train_tables(tables, fold.donors)
    frames = select_eval_frames(tables.traj_df, stages=STAGES_Z)
    truth = _extract_true_stage_positions(tables.traj_df, frames, stages=STAGES_Z)
    means, _ = _compute_train_stage_means_and_vars(fold.donors, truth, frame="centered", stages=STAGES_Z)
    real_nn = _compute_real_stage_nn_p01(truth, fold.donors, stages=STAGES_Z)
    radii = compute_rs_tables(tables.traj_df, frames, stages=STAGES_Z)["r_s_centered_um"]
    _positive_radii(radii, stages=STAGES_Z)
    arms = tuple(Arm(name, generator, M) for name, generator in zip(ARMS, arm_factory(), strict=True))
    for arm in arms:
        arm.generator.fit(train, {}, "B2", "centered")
    context = Context(*arms, None, means, real_nn, radii, None, None, None, None)
    rows, reports = [], {}
    for embryo in fold.scored:
        query = _prepare_query(prepared[embryo], means, stages=STAGES_Z)
        if any(not query.edges[s] for s in STAGES_Z):
            raise ValueError(f"{embryo}: stage(s) without scoring edges: {[s for s in STAGES_Z if not query.edges[s]]}")
        draws = {}
        for block in BLOCKS:
            table = seeds.loc[(seeds.embryo == embryo) & (seeds.block == block)].sort_values("sample")
            if table["sample"].tolist() != list(range(M)):
                raise ValueError(f"{embryo}, block {block}: incomplete seed manifest")
            # sample_arms validates exactly one finite row per query cell and draw.
            samples = sample_arms(arms, query.inputs, dict.fromkeys(ARMS, table.seed.tolist()), query.time_to_stage)
            rows.extend(_score_main(context, query, block, samples, stages=STAGES_Z))
            if describe:
                # Retain dense arrays for post-commit descriptions. Keeping a
                # dictionary and NumPy view per nucleus would dominate memory.
                draws[block] = {
                    arm: {s: np.stack([[d[c] for c in sorted(query.truth[s])] for d in by_stage[s]])
                          for s in STAGES_Z}
                    for arm, by_stage in samples.items()
                }
        if describe:
            reports[embryo] = (query, draws)
    check_main(rows, fold.scored, BLOCKS, stages=STAGES_Z)
    generator = arms[1].generator
    params = getattr(generator, "corr_params", {"ell": None, "share": dict.fromkeys(STAGES_Z, 0.)})
    reporting = {
        "context": context, "train": train, "queries": reports,
    } if describe else {}
    return FoldResult(fold_record(fold, rows, radii, params, fit_diagnostics(generator)), reporting)


def fit_diagnostics(generator):
    audit = getattr(generator, "audit", None) or []
    events = [row["diagnostics"] for row in audit if row["event"] == "corr_fit"]
    counts = getattr(generator, "cell_n", {})
    return {
        "loss_by_ell": events[-1].get("loss_by_ell", {}) if events else {},
        "pooled_variance_fraction": (sum(n < MIN_SAMPLES_FULL_COV for n in counts.values()) / len(counts)
                                     if counts else None),
    }


def _pairs(rows):
    pairs = {}
    for row in rows:
        key = (row["embryo"], row["block"])
        pair = pairs.setdefault(key, {})
        if row["generator"] in pair:
            raise ValueError(f"Duplicate arm for {key}")
        pair[row["generator"]] = row
    return pairs


def _paired_delta(pair, field, scales, stages):
    return float(np.mean([scales[s] * (pair[ARMS[1]][field][s] - pair[ARMS[0]][field][s]) for s in stages]))


def delta_um(rows, r_s_by_stage):
    return {key: _paired_delta(pair, "p3_local_by_stage", r_s_by_stage, STAGES_Z)
            for key, pair in _pairs(rows).items()}


_END_POINTS = {
    "local_um": ("p3_local_by_stage", True), "local_normalized": ("p3_local_by_stage", False),
    "full_um_per_cell": ("p3_full_by_stage", True), "full_normalized": ("p3_full_by_stage", False),
}
_UNITS = dict.fromkeys(STAGES_Z, 1.0)


def fold_record(fold, rows, radii, params, diagnostics=None):
    pairs = _pairs(rows)
    deltas = [{"embryo": e, "block": b, **{
        metric: _paired_delta(pair, field, radii if scaled else _UNITS, STAGES_Z)
        for metric, (field, scaled) in _END_POINTS.items()
    }} for (e, b), pair in sorted(pairs.items())]
    return {
        "session": fold.session, "donors": list(fold.donors), "scored": list(fold.scored),
        "rows": rows, "r_s_centered_um": radii, "ell": params["ell"], "share": params["share"],
        "deltas": deltas, "fit_diagnostics": diagnostics or {},
    }


def summarize(d_um, session_of):
    names = sorted({e for e, _ in d_um})
    by_embryo = {e: float(np.mean([d_um[e, b] for b in BLOCKS])) for e in names}
    n = len(names)
    if set(d_um) != {(e, b) for e in names for b in BLOCKS} or not n:
        raise ValueError("Missing paired block data")
    mean = math.fsum(by_embryo.values()) / n
    block_means = {b: math.fsum(d_um[e, b] for e in names) / n for b in BLOCKS}
    batches = {}
    for e, d in by_embryo.items():
        batches.setdefault(session_of[e], []).append(d)
    totals = [math.fsum(b) for b in batches.values()]
    session_means = {g: math.fsum(b) / len(b) for g, b in batches.items()}
    k = len(batches)
    cluster_se = (math.sqrt(k / (k - 1) * math.fsum(
        math.fsum(d - mean for d in batch)**2 for batch in batches.values())) / n if k > 1 else None)
    observed = math.fsum(totals)
    flips = sum(math.fsum(sign * total for sign, total in zip(signs, totals)) <= observed
                for signs in product((-1, 1), repeat=k))
    return {
        "mean_diff": mean, "by_embryo": by_embryo, "block_means": block_means, "n_lower": sum(d < 0 for d in by_embryo.values()),
        "session_means": session_means, "sessions_lower": sum(d < 0 for d in session_means.values()),
        "n": n, "k": k, "session_equal_mean": math.fsum(session_means.values()) / k, "cluster_se": cluster_se,
        "upper_95": mean + float(student_t.ppf(.95, k - 1)) * cluster_se if cluster_se is not None else None,
        "session_flip_fraction": flips / (2**k),
    }


def decide(mean_diff, n_lower, n, block_means, sessions_lower, k, *, threshold=PASS_MEAN_UM):
    if mean_diff >= 0:
        return "不过"
    if (mean_diff <= threshold and n_lower >= -(-2*n // 3)
            and sum(b < 0 for b in block_means) >= MIN_NEGATIVE_BLOCKS and sessions_lower >= -(-2*k // 3)):
        return "过关"
    return "中间"


def _decision(stats, *, threshold=PASS_MEAN_UM):
    return decide(stats["mean_diff"], stats["n_lower"], stats["n"], stats["block_means"].values(),
                  stats["sessions_lower"], stats["k"], threshold=threshold)


def aggregate(records, session_of):
    values = {name: {} for name in _END_POINTS}
    windows = {name: {} for name in _END_POINTS}
    for record in records:
        radii = record["r_s_centered_um"]
        for key, pair in _pairs(record["rows"]).items():
            for name, (field, scaled) in _END_POINTS.items():
                scales = radii if scaled else _UNITS
                values[name][key] = _paired_delta(pair, field, scales, STAGES_Z)
                windows[name][key] = {
                    f"{lo}-{hi}": _paired_delta(pair, field, scales, tuple(s for s in STAGES_Z if lo <= s <= hi))
                    for lo, hi in WINDOWS
                }
    result = {}
    for name, ds in values.items():
        stats = summarize(ds, session_of)
        stats["window_means"] = {f"{lo}-{hi}": float(np.mean([w[f"{lo}-{hi}"] for w in windows[name].values()]))
                                 for lo, hi in WINDOWS}
        result[name] = stats
    result["normalized_comparison_status"] = _decision(result["local_normalized"], threshold=PASS_MEAN_NORMALIZED)
    return result


# Commit points ---------------------------------------------------------------

def _parse_strict(data):
    def unique_keys(pairs):
        record = dict(pairs)
        if len(record) != len(pairs):
            raise ValueError("Duplicate JSON key")
        return record

    def finite_float(token):
        number = float(token)
        if not math.isfinite(number):
            raise ValueError("Nonfinite JSON number")
        return number

    return json.loads(data, object_pairs_hook=unique_keys, parse_float=finite_float, parse_constant=finite_float)


def read_json(path):
    return _parse_strict(checked_path(path).read_bytes())


def _eligible(opened, evaluated, inv):
    qualified = [r["embryo"] for r in evaluated if r["result"] == "合格"]
    all_qualified = qualified + [r["embryo"] for r in opened if r["result"] == "合格"]
    n, k = len(qualified), len(folds(all_qualified, inv))
    result = {"open": opened, "eligible": qualified, "n": n, "k": k}
    if any(r["result"] == "技术异常" for r in evaluated):
        result["status"] = "不可计算"
    elif n < MIN_N or k < MIN_K:
        result["status"] = "不完整"
    return result


def write_eligibility(run_dir, opened, evaluated, inv):
    path = run_dir / "eligibility.csv"
    _write_text(path, pd.DataFrame(evaluated, columns=ELIGIBILITY_COLUMNS).to_csv(index=False, na_rep=""))
    payload = {**_eligible(opened, evaluated, inv), "csv_sha256": sha256_file(path)}
    _write_json(run_dir / "eligibility.json", payload)
    return payload


def _valid_eligibility(run_dir, inv, open_reference=None):
    try:
        record = read_json(run_dir / "eligibility.json")
        path = checked_path(run_dir / "eligibility.csv")
        if record["csv_sha256"] != sha256_file(path):
            return None
        frame = pd.read_csv(path, dtype=str, keep_default_na=False)
        if tuple(frame.columns) != ELIGIBILITY_COLUMNS:
            return None
        rows = frame.to_dict("records")
        sessions = _sessions(inv)
        expected = set(inv.loc[inv.group == "eval", "embryo"])
        if len(rows) != 45 or {r["embryo"] for r in rows} != expected:
            return None
        if any(r["result"] not in ELIGIBILITY_RESULTS or r["session"] != sessions[r["embryo"]] for r in rows):
            return None
        opened = record["open"]
        if len(opened) != len(OPEN) or {r["embryo"] for r in opened} != set(OPEN):
            return None
        if any(r["result"] != expected_open_result(r["embryo"])
               or r.get("session", sessions[r["embryo"]]) != sessions[r["embryo"]] for r in opened):
            return None
        if open_reference is not None and any(
            not _open_matches_reference(r, open_reference[r["embryo"]]) for r in opened
        ):
            return None
        expected_state = _eligible(opened, rows, inv)
        if (type(record["n"]) is not int or type(record["k"]) is not int
                or ("status" in record) != ("status" in expected_state)
                or record.get("status") != expected_state.get("status")
                or record["n"] != expected_state["n"] or record["k"] != expected_state["k"]
                or sorted(record["eligible"]) != sorted(expected_state["eligible"])):
            return None
        return record
    except (OSError, ValueError, TypeError, AttributeError, KeyError, OverflowError):
        return None


def _sessions(inv):
    return dict(zip(inv.embryo, inv.session, strict=True))


def _expected_folds(eligibility, inv):
    names = eligibility["eligible"] + [r["embryo"] for r in eligibility["open"] if r["result"] == "合格"]
    return {f"fold_{f.session}.json": f for f in folds(names, inv)}


def _stats_match(expected, actual):
    """Compare canonical JSON structures, using a small tolerance only for floats."""
    if isinstance(expected, dict):
        return (isinstance(actual, dict) and set(expected) == set(actual)
                and all(_stats_match(value, actual[key]) for key, value in expected.items()))
    if isinstance(expected, list):
        return (isinstance(actual, list) and len(expected) == len(actual)
                and all(_stats_match(x, y) for x, y in zip(expected, actual)))
    if isinstance(expected, float):
        return du_uncompressed._finite(actual) and math.isfinite(expected) and abs(expected - actual) <= 1e-12
    return type(actual) is type(expected) and actual == expected


def _stage_values(raw):
    if set(raw) != {str(s) for s in STAGES_Z}:
        raise ValueError("Unexpected stage keys")
    if not all(du_uncompressed._finite(v) for v in raw.values()):
        raise ValueError("Nonfinite stage value")
    return {s: raw[str(s)] for s in STAGES_Z}


def _checked_fold(record, fold):
    if (record["session"] != fold.session or sorted(record["scored"]) != sorted(fold.scored)
            or sorted(record["donors"]) != sorted(fold.donors)):
        raise ValueError("Fold membership differs from the frozen batch")
    radii = _stage_values(record["r_s_centered_um"])
    _positive_radii(radii, stages=STAGES_Z)
    shares = _stage_values(record["share"])
    if record["ell"] not in LENGTH_GRID or not all(value in SHARE_GRID for value in shares.values()):
        raise ValueError("Invalid correlation parameters")
    fields = ("p3_local_by_stage", "p3_full_by_stage", "n_edges_by_stage")
    rows = []
    for row in record["rows"]:
        row = {**row, **{key: _stage_values(row[key]) for key in fields}}
        if (not re.fullmatch(r"[a-f0-9]{64}", row["edges_sha256"])
                or any(type(v) is not int for v in row["n_edges_by_stage"].values())
                or type(row["block"]) is not int or type(row["M"]) is not int):
            raise ValueError("Invalid score row")
        rows.append(row)
    check_main(rows, fold.scored, BLOCKS, stages=STAGES_Z)
    for embryo in fold.scored:
        if len({row["edges_sha256"] for row in rows if row["embryo"] == embryo}) != 1:
            raise ValueError("Edge set changed between blocks")
    recomputed = fold_record(fold, rows, radii, {"ell": record["ell"], "share": shares})
    if not _stats_match(recomputed["deltas"], record["deltas"]):
        raise ValueError("Recorded block deltas differ from stage rows")
    return recomputed


def _valid_summary(run_dir, eligibility, inv):
    if eligibility is None or "status" in eligibility:
        return None
    try:
        record = read_json(run_dir / "summary.json")
        if (record["eligibility_sha256"] != sha256_file(checked_path(run_dir / "eligibility.json"))
                or type(record["n"]) is not int or record["n"] != eligibility["n"]
                or type(record["k"]) is not int or record["k"] != eligibility["k"]):
            return None
        expected = _expected_folds(eligibility, inv)
        files = record["folds"]
        if not isinstance(files, dict) or not files.keys() <= expected.keys():
            return None
        checked = []
        for name, digest in files.items():
            path = checked_path(run_dir / name)
            if sha256_file(path) != digest:
                return None
            if record["status"] in STATUSES[:3]:
                checked.append(_checked_fold(read_json(path), expected[name]))
        if record["status"] == "不可计算":
            keys = {"status", "n", "k", "folds", "eligibility_sha256", "failure"}
            return record if set(record) == keys and isinstance(record["failure"], str) and record["failure"].strip() else None
        if record["status"] not in STATUSES[:3] or files.keys() != expected.keys():
            return None
        stats = aggregate(checked, _sessions(inv))
        stats = du_confirm._json_value(stats)
        if not _stats_match(stats, {key: record[key] for key in stats}):
            return None
        return record if _decision(stats["local_um"]) == record["status"] else None
    except (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError):
        return None


def _open_matches_reference(row, reference):
    if row["result"] != expected_open_result(row["embryo"]):
        return False
    ints = ("frame_t0", "rejected_name_kinds", "rejected_rows")
    hand = reference["chirality"]
    for pair in ("aba", "abp"):
        observed = row.get(f"{pair}_diff")
        expected = hand[f"{pair}_diff"]
        if row.get(f"{pair}_frame") != hand[f"{pair}_frame"]:
            return False
        if expected is None:
            if observed is not None:
                return False
        elif not du_uncompressed._finite(observed) or abs(observed - expected) > .01:
            return False
    return all(type(row.get(key)) is int and row[key] == reference[key] for key in ints)


def _run_lock(run_dir):
    start = read_json(run_dir / "start.json")
    lock_path = checked_path(start["lock_path"])
    if sha256_file(lock_path) != start["lock_sha256"]:
        raise ValueError("The run lock digest does not match")
    locked = read_json(lock_path)
    marker = read_json(locked["marker_path"])
    if marker["lock_sha256"] != start["lock_sha256"]:
        raise ValueError("The one-shot marker does not bind this run lock")
    return locked


def committed_status(run_dir, *, inv=None):
    run_dir = checked_path(run_dir)
    open_reference = None
    if inv is None:
        try:
            locked = _run_lock(run_dir)
            inv = pd.DataFrame(locked["inventory"])
            open_reference = locked["open_qualification_reference"]
        except (OSError, ValueError, KeyError, TypeError):
            return {"status": "不可计算", "source": "none"}
    eligibility = _valid_eligibility(run_dir, inv, open_reference)
    summary = _valid_summary(run_dir, eligibility, inv)
    if summary is not None:
        return {"status": summary["status"], "source": "summary"}
    if eligibility is not None and "status" in eligibility:
        return {"status": eligibility["status"], "source": "eligibility"}
    return {"status": "不可计算", "source": "none"}


def _publish_fold(run_dir, record):
    path = run_dir / f"fold_{record['session']}.json"
    _write_json(path, record)
    return path.name, sha256_file(path)


def write_summary(run_dir, eligibility, records, inv, *, failure=None, digests=None):
    if digests is None:
        digests = dict(_publish_fold(run_dir, record) for record in records)
    payload = {
        "n": eligibility["n"], "k": eligibility["k"], "folds": digests,
        "eligibility_sha256": sha256_file(run_dir / "eligibility.json"),
    }
    if failure is None:
        try:
            stats = aggregate(records, _sessions(inv))
            if not all(du_uncompressed._finite(stats[key]["mean_diff"]) for key in _END_POINTS):
                raise FoldFailure("Nonfinite main statistic")
            payload.update(status=_decision(stats["local_um"]), **stats)
        except Exception as exc:
            failure = f"{type(exc).__name__}: {exc}"
    if failure is not None:
        payload.update(status="不可计算", failure=failure)
    _write_json(run_dir / "summary.json", payload)
    return payload


# Report-only analyses --------------------------------------------------------

def _strain(embryo):
    return embryo.split("_")[1]


def _strains(inv, eligibility, main):
    names = eligibility["eligible"] + [r["embryo"] for r in eligibility["open"] if r["result"] == "合格"]
    result = {}
    session = _sessions(inv)
    for strain in sorted({_strain(e) for e in inv.embryo}):
        qualified = [e for e in names if _strain(e) == strain]
        scored = {e: d for e, d in main["by_embryo"].items() if _strain(e) == strain}
        result[strain] = {
            "qualified": len(qualified), "batches": len({session[e] for e in qualified}),
            "scored": len(scored), "scored_batches": len({session[e] for e in scored}),
            "mean_diff": float(np.mean(list(scored.values()))) if scored else None,
            "n_lower": sum(d < 0 for d in scored.values()),
        }
    return result


def _leave_one_out(results, inv, main):
    deltas = {(r["embryo"], r["block"]): r["local_um"] for fold in results for r in fold.record["deltas"]}
    rows = []
    for row in inv.itertuples():
        if row.embryo not in main["by_embryo"]:
            continue
        stats = summarize({key: d for key, d in deltas.items() if key[0] != row.embryo}, _sessions(inv))
        rows.append({"embryo": row.embryo, "nn": row.nn, "mean_diff": stats["mean_diff"], "k": stats["k"],
                     "change": stats["mean_diff"] - main["mean_diff"],
                     "status": ("不完整" if stats["n"] < MIN_N or stats["k"] < MIN_K else _decision(stats))})
    rows.sort(key=lambda r: (-abs(r["change"]), r["nn"]))
    return {"top_three": rows[:3], "all": rows}


def _fit_report(results):
    return {r.record["session"]: {
        "donor_count": len(r.record["donors"]), "ell": r.record["ell"],
        "ell_at_bound": r.record["ell"] in (LENGTH_GRID[0], LENGTH_GRID[-1]),
        "share_zero_count": sum(s == 0 for s in r.record["share"].values()),
        "share_max_count": sum(s == .9 for s in r.record["share"].values()),
        **r.record["fit_diagnostics"],
    } for r in results}


def _counts(results, prepared):
    output = {}
    for result in results:
        ctx = result.reporting["context"]
        for embryo, (query, _) in result.reporting["queries"].items():
            counts = prepared[embryo].traj_df.attrs["valid_by_frame"]
            output[embryo] = {s: {
                "valid_nuclei": counts[frame], "legal_names": len(names),
                "graph_nodes": len({cell for edge in query.edges[s] for cell in edge}),
                "scored_edges": len(query.edges[s]), "r_s_centered_um": ctx.rs_map[s],
                "absent_from_all_donors": len(set(names) - ctx.graph_means[s].keys()),
            } for s, frame, _, names in query.inputs.eval_schedule}
    return output


def _geometry(results, main):
    output = {}
    for result in results:
        means = result.reporting["context"].graph_means
        for embryo, (query, _) in result.reporting["queries"].items():
            by_stage = {}
            for s in STAGES_Z:
                shared = sorted(query.truth[s].keys() & means[s].keys())
                actual = np.stack([query.truth[s][c] for c in shared])
                donor = np.stack([means[s][c] for c in shared])
                by_stage[s] = ((actual - actual.mean(axis=0)) - (donor - donor.mean(axis=0)))**2
            squared = np.concatenate(list(by_stage.values())).mean(axis=0)
            output[embryo] = {"d_um": main["by_embryo"][embryo],
                              "axis_rms_um": dict(zip(XYZ, np.sqrt(squared), strict=True)),
                              "rms_um": float(np.sqrt(squared.sum()))}
    return output


def _descriptive(results, inv):
    nn = dict(zip(inv.embryo, inv.nn, strict=True))
    output = {}
    for result in results:
        reporting = result.reporting
        ctx = reporting["context"]
        reference = ReferenceRGenerator()
        reference.fit(reporting["train"], {}, "B2", "centered")
        arm = Arm("R_fold", reference, len(result.record["donors"]))
        for embryo, (query, blocks) in reporting["queries"].items():
            records = {}
            roster = {s: sorted(query.truth[s]) for s in STAGES_Z}
            for b, packed in blocks.items():
                samples = {
                    name: {s: [dict(zip(roster[s], draw, strict=True)) for draw in by_stage[s]] for s in STAGES_Z}
                    for name, by_stage in packed.items()
                }
                metrics = score_samples(
                    samples, query.truth, query.edges, ctx.rs_map, ctx.real_nn_p01, query.n_cells,
                    embryo=embryo, r_name=None, stages=STAGES_Z,
                )
                records[b] = {row["generator"]: {**row, "pairwise_distance_rms_by_stage": {
                    s: compute_pairwise_distance_rms_stage(samples[row["generator"]][s], query.truth[s])
                    for s in STAGES_Z
                }} for row in metrics}
            seeds = make_sample_seeds(SEED_BASE, nn[embryo], BLOCKS[0], arm.M)
            draws = sample_arms((arm,), query.inputs, {arm.name: seeds}, query.time_to_stage)
            reference_scores, = score_samples(
                draws, query.truth, query.edges, ctx.rs_map, ctx.real_nn_p01, query.n_cells,
                embryo=embryo, r_name=arm.name, stages=STAGES_Z,
            )
            output[embryo] = {"by_block": records, "R_fold": reference_scores,
                              "note": "R_fold 使用了留出胚胎的分裂时刻。"}
    return output


_REPORT_NAMES = ("strains", "leave_one_out", "fold_params", "counts", "geometry", "descriptive", "eligibility")


def _report_analyses(run_dir, results, prepared, inv, eligibility, evaluated, summary):
    folder = run_dir / "report_only"
    folder.mkdir()
    main = summary.get("local_um")
    analyses = (
        lambda: _strains(inv, eligibility, main),
        lambda: _leave_one_out(results, inv, main),
        lambda: _fit_report(results),
        lambda: _counts(results, prepared),
        lambda: _geometry(results, main),
        lambda: _descriptive(results, inv),
        lambda: eligibility["open"] + evaluated,
    )
    for name, compute in zip(_REPORT_NAMES, analyses, strict=True):
        try:
            item = compute() if main is not None or name == "eligibility" else {"status": "不可用"}
            _write_json(folder / f"{name}.json", item)
        except Exception as exc:
            _write_json(folder / f"{name}.json", {"status": "不可用", "reason": f"{type(exc).__name__}: {exc}"})


def write_report(run_dir):
    outcome = committed_status(run_dir)
    lines = [
        "# Zenodo 50 压片组内检验", "",
        f"本检验主状态为 **{outcome['status']}**。Du 2019 压片组外部确认为 **不过**（+0.0024，9/21），"
        "未压片组内检验为 **过关**（−0.0098，7/8）。",
        "主张范围为 10–170 分钟内可命名、可评分细胞的近邻相对向量。", "",
    ]
    if outcome["source"] == "summary" and outcome["status"] in STATUSES[:3]:
        record = read_json(run_dir / "summary.json")
        lines.extend([
            f"局部 P3 胚胎等权均差为 {record['local_um']['mean_diff']:+.8g} µm，"
            f"归一化均差为 {record['local_normalized']['mean_diff']:+.8g}。",
            "逐胚、逐块、逐批次、三时间窗、聚类标准误和全向量结果见 `summary.json`。", "",
        ])
    try:
        lock = _run_lock(run_dir)
        alternative = Path(lock["marker_path"]).parent / "checks" / "alt_summary.json"
        if sha256_file(checked_path(alternative)) == lock["check_sha256"]["alt_summary.json"]:
            note = read_json(alternative).get("note")
            if note:
                lines.extend([note, ""])
    except (OSError, ValueError, KeyError, TypeError):
        pass
    for name in _REPORT_NAMES:
        path = run_dir / "report_only" / f"{name}.json"
        try:
            record = read_json(path)
            available = not (isinstance(record, dict) and record.get("status") == "不可用")
        except (OSError, ValueError):
            available = False
        lines.append(f"- {name} · " + (f"[`{path.name}`](report_only/{path.name})" if available else "不可用"))
    _write_text(run_dir / "report.md", "\n".join(lines) + "\n")
    _write_json(run_dir / "end.json", outcome)
    return outcome


def execute(*, lock_path, lock_sha256, run_dir, archive=ARCHIVE, base_dir=BASE_DIR, arm_factory=new_arms):
    run_dir, base_dir, lock_path = map(checked_path, (run_dir, base_dir, lock_path))
    marker = checked_path(base_dir / "UNSEALED.json")
    if Path(archive).resolve() == ARCHIVE.resolve() and (
        base_dir.resolve() != BASE_DIR.resolve() or run_dir.resolve().parent != (BASE_DIR / "run").resolve()
        or not re.fullmatch(r"\d{8}T\d{6}Z", run_dir.name)
    ):
        raise StartupFailure("Registered data require the registered UTC run directory")
    locked = verify_lock(lock_path, lock_sha256, checks_dir=base_dir / "checks", archive=archive)
    inv = pd.DataFrame(locked["inventory"])
    opened, prepared = [], {}
    for e in OPEN:
        row, built = prepare(e, archive=archive)
        if (row["result"] != expected_open_result(e) or (row["result"] == "合格" and built is None)
                or not _open_matches_reference(row, locked["open_qualification_reference"][e])):
            raise StartupFailure(f"{e}: unexpected open qualification {row['result']}")
        if built is not None:
            prepared[e] = built
        opened.append(row)
    if os.path.lexists(marker) or os.path.lexists(run_dir):
        raise FileExistsError("Marker or run directory already exists")
    access = open_once(lock_sha256, marker_path=marker, archive=archive)
    run_dir.mkdir(parents=True)
    _write_json(run_dir / "start.json", {"lock_path": str(lock_path.resolve()), "lock_sha256": lock_sha256})
    evaluated = []
    for e in inv.loc[inv.group == "eval", "embryo"]:
        row, built = prepare(e, access, archive=archive)
        evaluated.append(row)
        if built is not None:
            prepared[e] = built
    eligibility = write_eligibility(run_dir, opened, evaluated, inv)
    results, digests = [], {}
    summary = {}
    if "status" not in eligibility:
        failure = None
        try:
            seeds = seed_table(inv)
            for fold in _expected_folds(eligibility, inv).values():
                result = run_fold(fold, prepared, arm_factory=arm_factory, seeds=seeds)
                checked = du_confirm._json_value(result.record)
                _checked_fold(checked, fold)
                name, digest = _publish_fold(run_dir, result.record)
                digests[name] = digest
                results.append(result)
        except Exception as exc:
            failure = f"{type(exc).__name__}: {exc}"
        summary = write_summary(run_dir, eligibility, [r.record for r in results], inv,
                                failure=failure, digests=digests)
    if committed_status(run_dir)["status"] not in STATUSES[:3]:
        summary = {}
    _report_analyses(run_dir, results, prepared, inv, eligibility, evaluated, summary)
    return write_report(run_dir)


# Lock -----------------------------------------------------------------------

def archive_member_hashes(archive, inv):
    with ZipFile(archive) as outer:
        result = {}
        for member in whitelist(inv):
            with outer.open(member) as stream:
                result[member] = file_digest(stream, "sha256").hexdigest()
    return result


def build_lock(protocol_path, *, checks_dir=BASE_DIR / "checks", archive=ARCHIVE):
    from . import zenodo50_synth as checks

    protocol_path, checks_dir = map(checked_path, (protocol_path, checks_dir))
    expected_checks = (BASE_DIR / "checks").resolve()
    if Path(archive).resolve() == ARCHIVE.resolve() and checks_dir.resolve() != expected_checks:
        raise ValueError("Registered data require the registered checks directory")
    info = get_git_info(REPO_ROOT)
    if info["dirty"] is not False or not info["commit"]:
        raise ValueError("Lock requires a known commit and clean working tree")
    protocol_sha, reference_sha = sha256_file(protocol_path), sha256_file(REFERENCE)
    if protocol_sha != PROTOCOL_SHA256 or reference_sha != REFERENCE_SHA256:
        raise ValueError("Protocol or independent reference digest differs from the registration")
    inv = inventory(archive)
    seeds = seed_table(inv)
    archive_sha = sha256_file(archive)
    members = archive_member_hashes(archive, inv)
    check_hashes = checks.lock_checks(checks_dir, info["commit"], inv, members)
    open_check = (checks_dir / "open.json").read_bytes()
    if sha256(open_check).hexdigest() != check_hashes["open.json"]:
        raise ValueError("Open check changed during lock construction")
    return {
        "commit": info["commit"], "dirty": False, "protocol_path": str(protocol_path.resolve()),
        "protocol_sha256": protocol_sha, "archive_sha256": archive_sha, "member_sha256": members,
        "inventory": inv.to_dict("records"),
        "seed_sha256": sha256(seeds.to_csv(index=False).encode("utf-8")).hexdigest(),
        "sampling": {"M": M, "blocks": list(BLOCKS), "base": SEED_BASE},
        "model": {"arms": list(ARMS), "length_grid": list(LENGTH_GRID), "share_grid": SHARE_GRID.tolist(),
                  "min_samples_full_cov": MIN_SAMPLES_FULL_COV, "kernel_jitter": KERNEL_JITTER},
        "frames": {"dt": DT_MIN, "voxel_um": list(VOXEL_UM), "stages": list(STAGES_Z),
                   "cutoff": T_CUT_MIN, "tolerance": FRAME_TOL_MIN, "knn_k": P3_KNN_K},
        "verdict_constants": {"min_n": MIN_N, "min_k": MIN_K, "delta_um": PASS_MEAN_UM,
                              "delta_normalized": PASS_MEAN_NORMALIZED, "embryos": [2, 3], "sessions": [2, 3],
                              "blocks": [MIN_NEGATIVE_BLOCKS, len(BLOCKS)]},
        "statuses": list(STATUSES), "eligibility_results": list(ELIGIBILITY_RESULTS),
        "reference_sha256": reference_sha,
        "check_sha256": check_hashes,
        "open_qualification_reference": _parse_strict(open_check)["embryos"],
        "versions": _runtime_versions(), "marker_path": str((checks_dir.parent / "UNSEALED.json").resolve()),
    }


def write_lock(lock, path):
    path = checked_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    _write_json(path, lock)
    return sha256_file(path)


def verify_lock(path, expected_sha256, *, checks_dir=BASE_DIR / "checks", archive=ARCHIVE):
    data = checked_path(path).read_bytes()
    if sha256(data).hexdigest() != expected_sha256:
        raise ValueError("Lock digest mismatch")
    locked = _parse_strict(data)
    current = build_lock(locked["protocol_path"], checks_dir=checks_dir, archive=archive)
    if _canonical_json(locked) != _canonical_json(current):
        raise ValueError("Lock bindings differ from current inputs")
    return locked
