#!/usr/bin/env python
"""Run the fixed, post-failure transition-area audit."""

from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys

import pandas as pd

from embryo4d.audit import eval_facts, seg_facts, transition_area as area_facts
from embryo4d.config import load_config
from embryo4d.io import cshaper
from embryo4d.manifest import hash_paths, sha256_file


DEVICE_SHA256 = "957d7b4c978bad381a53b410fb1b4734059b3cfa7072ef79e19f74c942339602"
EXPECTED_ROWS = 7740
EXPECTED_CONFUSION = {
    "gain": (63, 1, 46, 21, 33),
    "loss": (1, 24, 15, 8, 12),
    "same_yes": (23, 12, 1591, 18, 48),
}
KEY_COLUMNS = "embryo mother daughter_1 daughter_2 j birth_frame".split()
EVENT_KEY = "embryo mother birth_frame post_window j".split()
AREA_COLUMNS = "a_pre_1 a_pre_2 a_post_1 a_post_2 area".split()
DEVICE_COLUMNS = ["device_outcome", "device_states"]
ROW_COLUMNS = [*KEY_COLUMNS, "recorded_outcome", *DEVICE_COLUMNS, *AREA_COLUMNS, "bin2", "bin4"]
READINGS = {
    "not_comparable": "无从比较。",
    "small_concentrated": "没认出的更常出现在小接触面；大接触面这一档认出了至少一半。",
    "small_higher_large_below": "小接触面更认不出；大接触面这一档仍有一类认不出一半。",
    "large_not_higher": "大接触面的认出率并不更高。",
    "mixed": "两类不一致，这张表分不清。",
}


class AuditStop(RuntimeError):
    """A stopping condition in the task book was met."""


def _require_new_output(out):
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"输出目录已存在 {out}")


def _reconcile_events(events, expected_rows, expected_confusion):
    cut = events.loc[
        events["post_window"].eq("B") & events["stage"].eq("24–49") & events["in_f50p3"].eq(True)
        & events["recorded_outcome"].isin(area_facts.OUTCOMES)
    ].reset_index(drop=True)
    if len(cut) != expected_rows:
        raise AuditStop(f"第 2 节切面 S 行数不符，预期 {expected_rows}，实际 {len(cut)}")
    unavailable = cut.loc[~cut["device_outcome"].isin(area_facts.OUTCOMES)]
    if not unavailable.empty:
        first = unavailable.iloc[0][[*EVENT_KEY, "device_outcome"]].to_dict()
        raise AuditStop(f"第 2 节器件结局不可用，共 {len(unavailable)} 行，首行为 {first}")
    for recorded, expected in expected_confusion.items():
        counts = cut.loc[cut["recorded_outcome"].eq(recorded), "device_outcome"].value_counts()
        actual = tuple(int(counts.get(outcome, 0)) for outcome in area_facts.OUTCOMES)
        if actual != expected:
            raise AuditStop(f"第 2 节 {recorded} 混淆不符，预期 {expected}，实际 {actual}")
    return cut


def _window_frames(birth):
    return birth - 2, birth - 1, birth + 2, birth + 3


def _load_and_check_frames(cut, contact_paths):
    for path in contact_paths.values():
        if not path.is_file():
            raise FileNotFoundError(f"第 4.0 节缺少必需的接触表 {path}")
    stats = {}
    for embryo, rows in cut.groupby("embryo", sort=False):
        stat = seg_facts.StatPairs(cshaper.read_stat_csv(contact_paths[embryo]))
        for row in rows[EVENT_KEY].itertuples(index=False, name=None):
            missing = sorted(set(_window_frames(row[2])) - stat.frame_ids)
            if missing:
                raise AuditStop(f"第 4.0 节窗口帧检查，事件 {row} 缺帧 {missing}")
        stats[embryo] = stat
    return stats


def _measure_areas(stable, stats):
    measured = {}
    for embryo, group in stable.groupby("embryo", sort=False):
        names_by_frame = defaultdict(set)
        for row in group.itertuples():
            names = {row.mother, row.daughter_1, row.daughter_2, row.j}
            for frame in _window_frames(row.birth_frame):
                names_by_frame[frame].update(names)
        stat = stats.pop(embryo)
        pairs = {frame: stat.named_pairs(frame, names) for frame, names in names_by_frame.items()}
        for row in group.itertuples():
            frames = _window_frames(row.birth_frame)
            pre = [area_facts.frame_area(pairs[frame], row.j, [row.mother]) for frame in frames[:2]]
            post = [area_facts.frame_area(pairs[frame], row.j, [row.daughter_1, row.daughter_2]) for frame in frames[2:]]
            reason = area_facts.check_row(row.recorded_outcome, pre, post)
            if reason is not None:
                event = (embryo, row.mother, row.birth_frame, "B", row.j)
                raise AuditStop(f"第 4.2 节一致性检查，事件 {event}，{reason}")
            measured[row.Index] = [*pre, *post, area_facts.row_area(row.recorded_outcome, pre, post)]
    return pd.DataFrame.from_dict(measured, orient="index", columns=AREA_COLUMNS)


def _summary(by_bin, result, slice_rows, checked_rows, n_embryos):
    def percent(value):
        return "NA" if pd.isna(value) else f"{value:.2%}"

    lines = [
        "# 按记录接触面积统计器件认出率", "",
        "本表是看到原切面失败后做的探索性核对。已登记结论为量法不够用。", "",
        f"切面 S 为 {slice_rows:,} 行、{n_embryos} 个胚胎，器件全部可用，第 2 节三行混淆已对账。"
        f"全部行的四个窗口帧均存在，{checked_rows:,} 行通过面积一致性检查。", "",
        "面积沿用接触表的 µm²。前窗取母细胞与邻居的正面积，后窗逐帧合计两女儿与邻居的正面积。"
        "`gain` 取后窗较小值，`loss` 取前窗较小值，`same_yes` 取四帧最小值。每类按自身面积分位点分档，并列归低档。", "",
        f"读法为 `{result}`。{READINGS[result]}", "",
        "| 记录结局 | 档 | 漏 / 总数 | 认出率 | 行占比 | 漏占比 | high − low 认出率差（百分点） |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for recorded, group in by_bin.loc[by_bin["scheme"].eq("two")].groupby("recorded_outcome", sort=False):
        rates = group.set_index("bin")["hit_rate"]
        delta = 100 * (rates["high"] - rates["low"])
        difference = "NA" if pd.isna(delta) else f"{delta:+.2f}"
        for row in group.itertuples(index=False):
            lines.append(
                f"| `{recorded}` | `{row.bin}` | {row.n_miss} / {row.n} | {percent(row.hit_rate)} | "
                f"{percent(row.share_of_rows)} | {percent(row.share_of_misses)} | {difference} |"
            )
    lines.extend([
        "", "认出指器件结局与记录结局相等。行占比和漏占比的分母分别为同一记录结局的总行数、总漏数。"
        "0.5 是认出一半的描述刻度。`same_yes` 取四帧最小值，仅作参照。", "",
        "- 失败的主体原因、记录中的小接触面是否为噪声、换量法是否有用，均超出本表的推断范围。",
        "- 大小表示同一记录结局内的相对面积。",
        "- 本表只涉及漏认（查全）。`same_no` 被判为转变的误报（查准）超出本表的范围。",
        "- `gain` 判为 `same_yes` 错在前窗，`loss` 判为 `same_yes` 错在后窗。"
        "本表量的是另一窗的正面积，有误的窗口为何错判超出本表的推断范围。",
        "- 合并各胚胎得到的差异可能与同一胚胎或同一细胞对内部的差异方向不同。",
    ])
    return "\n".join(lines) + "\n"


def _run(events, contact_paths, out, expected_rows, expected_confusion):
    _require_new_output(out)
    cut = _reconcile_events(events, expected_rows, expected_confusion)
    if set(cut["embryo"]) != set(contact_paths):
        raise AuditStop("第 4.0 节切面 S 的胚胎与必需的接触表清单不符")
    print(f"第 2 节对账通过，S 共 {len(cut)} 行，器件全部可用", flush=True)

    stats = _load_and_check_frames(cut, contact_paths)
    print(f"第 4.0 节四窗口帧检查通过，共 {len(cut)} 行、{len(stats)} 个胚胎", flush=True)

    stable = cut.loc[cut["recorded_outcome"].isin(area_facts.AREA_OUTCOMES), [*KEY_COLUMNS, "recorded_outcome"]]
    stable = stable.join(_measure_areas(stable, stats))
    print(f"第 4.2 节面积一致性检查通过，共 {len(stable)} 行", flush=True)

    edge_rows, edges = [], {}
    for recorded in area_facts.AREA_OUTCOMES:
        area = stable.loc[stable["recorded_outcome"].eq(recorded), "area"]
        edges[recorded] = area_facts.bin_edges(area)
        edge_rows.append(dict(recorded_outcome=recorded, n=len(area), **edges[recorded],
                              area_min=area.min(), area_max=area.max()))
    out.mkdir(parents=True, exist_ok=False)
    pd.DataFrame(edge_rows).to_csv(out / "bins.csv", index=False)

    rows = stable.join(cut[DEVICE_COLUMNS]).assign(bin2="", bin4="")
    bin_tables, embryo_tables = [], []
    for recorded in area_facts.AREA_OUTCOMES:
        group = rows.loc[rows["recorded_outcome"].eq(recorded)]
        edge = edges[recorded]
        four = recorded != "loss"
        two_labels, four_labels = area_facts.assign_bins(group["area"], edge)
        rows.loc[group.index, "bin2"] = two_labels
        if four:
            rows.loc[group.index, "bin4"] = four_labels
        args = (group["device_outcome"], group["area"], group["embryo"], edge, recorded)
        bin_tables.append(area_facts.bin_table(*args, four=four))
        embryo_tables.append(area_facts.embryo_table(*args, embryos=sorted(contact_paths)))

    by_bin = pd.concat(bin_tables, ignore_index=True)
    by_embryo = pd.concat(embryo_tables, ignore_index=True)
    result = area_facts.reading(by_bin.loc[by_bin["scheme"].eq("two")])
    tables = dict(rows=rows[ROW_COLUMNS], by_bin=by_bin, by_embryo=by_embryo,
                  embryo_summary=area_facts.embryo_summary(by_embryo))
    for name, table in tables.items():
        table.to_csv(out / f"{name}.csv", index=False, na_rep="NA")
    (out / "summary.md").write_text(
        _summary(by_bin, result, len(cut), len(stable), len(contact_paths)), encoding="utf-8",
    )
    return {
        "slice_rows": len(cut), "rows_with_four_window_frames": len(cut),
        "rows_passing_area_check": len(stable), "n_embryos": len(contact_paths),
        "table_rows": {"bins": len(edge_rows), **{name: len(table) for name, table in tables.items()}},
        "reading": result,
    }


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv:
        raise SystemExit("正式命令不接受参数")
    started = datetime.now(timezone.utc)
    relative_out = Path("runs/transition_area")
    try:
        _require_new_output(relative_out)
        cfg = load_config()
        out = cfg.repo_root / relative_out
        source = cfg.repo_root / "runs/transition_facts/device_events.csv"
        digest = sha256_file(source)
        if digest != DEVICE_SHA256:
            raise AuditStop(f"{source.name} SHA-256 不符，预期 {DEVICE_SHA256}，实际 {digest}")
        events = pd.read_csv(source, dtype={"in_f50p3": "boolean"})
        contact_paths = {name: cfg.dataset_g_dir / name / f"{name}_Stat.csv" for name in cfg.embryos}
        if len(contact_paths) != 17:
            raise AuditStop(f"必需的接触表清单应有 17 个胚胎，实际 {len(contact_paths)}")
        facts = _run(events, contact_paths, out, EXPECTED_ROWS, EXPECTED_CONFUSION)
        code = [Path(__file__), cfg.repo_root / "tests/test_transition_area.py",
                *(Path(module.__file__) for module in (area_facts, eval_facts, seg_facts, cshaper)),
                cfg.repo_root / "src/embryo4d/config.py", cfg.repo_root / "src/embryo4d/manifest.py"]
        input_hashes = hash_paths([cfg.config_path, *contact_paths.values()], repo_root=cfg.repo_root)
        input_hashes[str(source.relative_to(cfg.repo_root))] = digest
        manifest = {
            "code_sha256": hash_paths(code, repo_root=cfg.repo_root), "input_sha256": input_hashes,
            "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=cfg.repo_root, text=True).strip(),
            "started_at_utc": started.isoformat(), "finished_at_utc": datetime.now(timezone.utc).isoformat(),
            **facts,
        }
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        print(f"{relative_out}，reading = {facts['reading']}", flush=True)
    except (AuditStop, FileExistsError, FileNotFoundError) as exc:
        raise SystemExit(str(exc)) from None


if __name__ == "__main__":
    main()
