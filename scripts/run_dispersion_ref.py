#!/usr/bin/env python
"""Verify the frozen dispersion guardrail against two model-free references."""

import json
import sys
from datetime import datetime, timezone
from itertools import product
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from embryo4d.audit.dispersion_ref import THRESHOLD, mean_terms, ratio, total_ratio, true_terms, verdict
from embryo4d.audit.eval_facts import pairwise_half_mean
from embryo4d.config import load_config
from embryo4d.manifest import get_git_info, sha256_file


TRANSITION_DIR = Path("runs/transition_facts")
OUTPUT_DIR = "dispersion_ref"
INPUT_FILENAMES = {
    "trajectories": "trajectories.csv",
    "frames": "position_frames_24_49.csv",
    "edges": "position_edges_24_49.csv",
    "scales": "position_folds_24_49.csv",
}
EXPECTED_SHA256 = {
    "trajectories": "dd42390f65351bc6bba96742281c34bc778c5d79a946f6307c0255d249a4d853",
    "frames": "eac37b0da9c8cc868176c425dcec4c5c7b78f26953ecf7cd8390d2a6e8fe501b",
    "edges": "06c9efa488533dc11c3431701fc6523bb409cbca0ec56c5ea26ee8895bbfc3fd",
    "scales": "993590cc6aadc8273c0c6dfa2b1c59e19c80b9f1d4c1496ef0cec910b0f2c221",
}
CODE_PATHS = ("src/embryo4d/audit/dispersion_ref.py", "scripts/run_dispersion_ref.py", "tests/test_dispersion_ref.py")
EXPECTED_EMBRYOS = 17
EXPECTED_FRAMES = 34
EXPECTED_EDGES = 3939
SUPPORT_MIN = 5
RTOL = 1e-9
LANDMARKS = ("early", "late")
REFS = ("true_embryo", "mean_only")
FOLD_KEY = ["fold", "landmark"]
COORDS = ["ap", "lr", "dv"]
DISCLOSURE = (
    "本核验不含任何模型；不用于选线；线 0.5 在本次运行之前已由作者批准；"
    "`by_fold.csv` 和 `summary.csv` 的逐胚行是核验底稿，不得用于模型设计"
)


class AuditError(ValueError):
    """An input or calculation failed a required audit check."""


def verify_inputs(cfg):
    transition = cfg.repo_root / TRANSITION_DIR
    paths = {name: (cfg.derived_dir if name == "trajectories" else transition) / filename
             for name, filename in INPUT_FILENAMES.items()}
    for path in paths.values():
        if not path.is_file():
            raise AuditError(f"输入缺失 {path.name}")
    hashes = {}
    for name, path in paths.items():
        digest = sha256_file(path)
        if digest != EXPECTED_SHA256[name]:
            raise AuditError(f"SHA-256 不符 {path.name}")
        hashes[str(path)] = digest
    return paths, hashes


def require_keys(table, columns, expected, label):
    if table.duplicated(columns).any():
        raise AuditError(f"{label}有重复键")
    keys = set(table[columns].itertuples(index=False, name=None))
    if expected - keys:
        raise AuditError(f"{label}缺键")
    if keys - expected:
        raise AuditError(f"{label}有额外键")


def read_tables(paths, expected):
    frames = pd.read_csv(paths["frames"], usecols="embryo init_frame f24 f50 landmark frame n_nuc t_min".split())
    require_keys(frames, ["embryo", "landmark"], expected, "帧表")
    if len(frames) != EXPECTED_FRAMES or frames.duplicated(["embryo", "frame"]).any():
        raise AuditError("帧表的选定帧数不符或帧键重复")

    edges = pd.read_csv(
        paths["edges"], usecols="fold m_min landmark u v m kept in_heldout B_e_um mean_len_um".split(),
        dtype={"kept": "boolean", "in_heldout": "boolean"},
    )
    edges = edges.loc[edges.m_min.eq(SUPPORT_MIN) & edges.kept & edges.in_heldout]
    if edges.duplicated([*FOLD_KEY, "u", "v"]).any():
        raise AuditError("评分边表有重复键")
    if len(edges) != EXPECTED_EDGES:
        raise AuditError("评分边表行数不符")
    require_keys(edges[FOLD_KEY].drop_duplicates(), FOLD_KEY, expected, "评分边表")

    scales = pd.read_csv(paths["scales"], usecols=[*FOLD_KEY, "m_min", "n_edges_eval", "B_eval_um"])
    scales = scales.loc[scales.m_min.eq(SUPPORT_MIN)]
    require_keys(scales, FOLD_KEY, expected, "尺度表")
    scale_values = scales[["n_edges_eval", "B_eval_um"]].to_numpy(dtype=np.float64)
    if len(scales) != EXPECTED_FRAMES or not (np.isfinite(scale_values) & (scale_values > 0)).all():
        raise AuditError("尺度表行数不符或 n_edges_eval、B_eval_um 非有限或非正")
    return frames, edges, scales


def read_coords(path, frames):
    frame_key = ["embryo", "frame"]
    columns = [*frame_key, "cell", *COORDS]
    selected = frames[[*frame_key, "landmark"]]
    # Scan once and retain only the selected frames, with bounded parser memory.
    with pd.read_csv(path, usecols=columns, chunksize=100_000) as reader:
        nuclei = pd.concat([chunk.merge(selected, on=frame_key) for chunk in reader], ignore_index=True)
    if nuclei.duplicated([*frame_key, "cell"]).any() or nuclei.cell.isna().any():
        raise AuditError("所选核表有重复键或缺失细胞名")

    groups = nuclei.groupby(["embryo", "landmark"], sort=False)
    counts = groups.size()
    for row in frames.itertuples(index=False):
        if counts.get((row.embryo, row.landmark), 0) != row.n_nuc:
            raise AuditError("所选核表的核数与帧表 n_nuc 不符")
    coords = {(row.embryo, row.landmark): {} for row in frames.itertuples(index=False)}
    for key, group in groups:
        points = group[COORDS].to_numpy(dtype=np.float64)
        if not np.isfinite(points).all():
            raise AuditError("所选核表有非有限坐标")
        coords[key] = dict(zip(group.cell, points, strict=True))
    return coords


def edge_vectors(coords, embryos, fold, landmark, u, v):
    heldout = coords[fold, landmark]
    if u not in heldout or v not in heldout:
        raise AuditError("留出胚缺少评分边端点")
    donors = {}
    for name in embryos:
        if name != fold:
            cells = coords[name, landmark]
            if u in cells and v in cells:
                donors[name] = cells[u] - cells[v]
    return donors, heldout[u] - heldout[v]


def require_agreement(actual, frozen, label):
    if not isfinite(actual) or not isfinite(frozen) or abs(actual - frozen) > RTOL * abs(frozen):
        raise AuditError(f"{label}核对不符")


def score_group(group, scale, coords, embryos):
    if len(group) != scale.n_edges_eval:
        raise AuditError("评分边数与 n_edges_eval 不符")
    true, negative, half_means = [], [], []
    with np.errstate(over="ignore", invalid="ignore"):
        for edge in group.itertuples(index=False):
            donors, obs = edge_vectors(coords, embryos, scale.fold, scale.landmark, edge.u, edge.v)
            if len(donors) != edge.m or len(donors) < SUPPORT_MIN:
                raise AuditError("评分边支持数 m 不符")
            vectors = np.array(list(donors.values()), dtype=np.float64)
            half_mean = pairwise_half_mean(vectors)
            require_agreement(half_mean, edge.B_e_um, "B_e_um")
            half_means.append(half_mean)
            true.append(true_terms(vectors, obs))
            negative.append(mean_terms(vectors, obs))

        b_eval = scale.B_eval_um
        require_agreement(np.mean(half_means), b_eval, "B_eval_um")
        rows = []
        for ref, edge_terms in zip(REFS, (true, negative), strict=True):
            a_um, e_um = np.mean(edge_terms, axis=0, dtype=np.float64)
            a, e = a_um / b_eval, e_um / b_eval
            if ref == "true_embryo":
                require_agreement(a, 2.0, "真胚参照 a 自检")
            rows.append(dict(ref=ref, fold=scale.fold, landmark=scale.landmark, n_edges=len(group),
                             m_min_edge=int(group.m.min()), m_max_edge=int(group.m.max()),
                             A_um=a_um, E_um=e_um, B_eval_um=b_eval, a=a, e=e))
    return rows


def summarize(by_fold, embryos):
    rows = []
    for ref, table in by_fold.groupby("ref", sort=False):
        groups = [("all", "all", table)]
        groups.extend(("landmark", t, table.loc[table.landmark.eq(t)]) for t in LANDMARKS)
        groups.extend(("embryo", name, table.loc[table.fold.eq(name)]) for name in embryos)
        for scope, key, group in groups:
            a, e = group[["a", "e"]].to_numpy(dtype=np.float64).T
            r = total_ratio(group) if scope == "all" else ratio(a, e)
            n_valid = int((np.isfinite(a) & np.isfinite(e) & (e != 0)).sum())
            rows.append(dict(ref=ref, scope=scope, key=key, R=r, n_valid=n_valid))
    return pd.DataFrame(rows)


def display_r(value):
    return repr(float(value)) if isfinite(value) else "NA"


def summary_markdown(summary, decision):
    lines = ["# 离散度护栏参照核验", "", f"判定为 `{decision}`。", "",
             "| 参照 | 总 R | early R | late R | R(f) 有效胚数 | R(f) 最小值 |",
             "| --- | ---: | ---: | ---: | ---: | ---: |"]
    anomalies = []
    for ref, table in summary.groupby("ref", sort=False):
        overall = table.loc[table.scope.eq("all"), "R"].iat[0]
        landmarks = table.loc[table.scope.eq("landmark")].set_index("key")["R"]
        embryos = table.loc[table.scope.eq("embryo"), "R"]
        valid = embryos.loc[np.isfinite(embryos)]
        minimum = valid.min() if not valid.empty else float("nan")
        early, late = (landmarks[t] for t in LANDMARKS)
        lines.append(f"| `{ref}` | {display_r(overall)} | {display_r(early)} | {display_r(late)} | "
                     f"{len(valid)} | {display_r(minimum)} |")
        if not isfinite(overall):
            anomalies.append(f"`{ref}` 的总 R 非有限。")
        elif (overall < THRESHOLD) != (ref == "mean_only"):
            anomalies.append(f"`{ref}` 的总 R 未满足该参照的护栏预期。")
        if not np.isfinite(landmarks).all() or len(valid) != len(embryos):
            anomalies.append(f"`{ref}` 有非有限的局部描述量。")
    lines.extend([
        "", "## 核对结果", "",
        "- 四个输入的存在性及 SHA-256 核对通过。",
        f"- 帧表 {EXPECTED_FRAMES} 个键、所选核表的唯一性、核数及有限坐标核对通过。",
        f"- 评分边表 {EXPECTED_EDGES:,} 条边的唯一性、取向、留出端点、训练支持数 `m` 和 `B_e_um` 核对通过。",
        f"- 尺度表 {EXPECTED_FRAMES} 个键、评分边集合及 `n_edges_eval`、`B_eval_um` 核对通过。",
        f"- 真胚参照 {EXPECTED_FRAMES} 个 `a` 均通过等于 2 的自检。",
        "", "## 异常清单", "", *[f"- {item}" for item in anomalies or ["无。"]],
        "", DISCLOSURE, "",
    ])
    return "\n".join(lines)


def require_absent(out):
    if out.exists() or out.is_symlink():
        raise AuditError(f"输出目录已存在 {out}")


def write_outputs(out, by_fold, summary, decision, manifest):
    with TemporaryDirectory(prefix=f"{out.name}.tmp-", dir=out.parent) as staging:
        staging = Path(staging)
        by_fold.to_csv(staging / "by_fold.csv", index=False, na_rep="NA")
        summary.to_csv(staging / "summary.csv", index=False, na_rep="NA")
        (staging / "summary.md").write_text(summary_markdown(summary, decision), encoding="utf-8")
        manifest["finished_at"] = datetime.now(timezone.utc).isoformat()
        (staging / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                                               encoding="utf-8")
        require_absent(out)
        staging.rename(out)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    started = datetime.now(timezone.utc).isoformat()
    try:
        if argv:
            raise AuditError("正式运行不接受参数")
        cfg = load_config()
        out = cfg.runs_dir / OUTPUT_DIR
        require_absent(out)
        paths, input_hashes = verify_inputs(cfg)

        embryos = sorted(cfg.embryos)
        if len(embryos) != EXPECTED_EMBRYOS or len(set(embryos)) != EXPECTED_EMBRYOS:
            raise AuditError("配置的胚胎数或唯一性不符")
        expected = set(product(embryos, LANDMARKS))
        frames, edges, scales = read_tables(paths, expected)
        coords = read_coords(paths["trajectories"], frames)
        groups = edges.groupby(FOLD_KEY, sort=False)
        rows = []
        for scale in scales.itertuples(index=False):
            group = groups.get_group((scale.fold, scale.landmark))
            rows.extend(score_group(group, scale, coords, embryos))

        by_fold = pd.DataFrame(rows)
        for ref in REFS:
            require_keys(by_fold.loc[by_fold.ref.eq(ref)], FOLD_KEY, expected, f"{ref} 折表")
        summary = summarize(by_fold, embryos)
        code_hashes = {name: sha256_file(cfg.repo_root / name) for name in CODE_PATHS}
        git_info = get_git_info(cfg.repo_root)
        if not git_info.get("commit") or git_info.get("dirty") is None:
            raise AuditError("无法获取 git 提交号或工作区状态")
        totals = summary.loc[summary.scope.eq("all")].set_index("ref")["R"]
        decision = verdict(totals["mean_only"], totals["true_embryo"])
        manifest = dict(inputs=input_hashes, code=code_hashes, git=git_info, threshold=THRESHOLD,
                        verdict=decision, started_at=started)
        write_outputs(out, by_fold, summary, decision, manifest)
    except (OSError, ValueError) as exc:
        raise SystemExit(str(exc)) from None
    raise SystemExit(0)


if __name__ == "__main__":
    main()
