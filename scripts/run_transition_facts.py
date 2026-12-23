#!/usr/bin/env python
"""Build the second CShaper facts audit from the fixed input allowlist."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import product
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
import pandas as pd

from embryo4d.audit import eval_facts as prior, transition_facts as facts
from embryo4d.audit.seg_facts import STAGES as NUCLEUS_STAGES
from embryo4d.config import load_config
from embryo4d.geometry.power_formal import site_grid_index
from embryo4d.io.cshaper import list_segcell_files, read_name_dictionary, read_segcell_labels
from embryo4d.manifest import hash_paths, sha256_file


SOURCE_SHA256 = {
    "events.csv": "1e261bcb8b175886e1f5ce1ed20a0b4ed8899deb09b93bf61b2759241d83ee2c",
    "divisions.csv": "b061d96af4b4777eda907ae532d235721f07fac77d3251b639a540623081c9a2",
}
OLD_OUTCOMES = {
    "same_no": 9171, "not_observable": 7874, "same_yes": 3528, "unstable": 288,
    "gain": 278, "loss": 94, "undecidable": 23,
}
EXPECTED_SUPPORT = {
    ("f50", "local"): (471, 463, 6320, 144, 57, 143, 16),
    ("f50", "strict"): (130, 130, 2674, 79, 28, 67, 14),
    ("f50p3", "local"): (504, 495, 7571, 164, 60, 169, 17),
    ("f50p3", "strict"): (156, 156, 3697, 94, 30, 89, 16),
}
DEV_ARGS = ["--out", "runs/transition_facts_dev", "--embryo", "Sample04", "--max-birth-frame", "30"]
STAGES = NUCLEUS_STAGES[1:4]
WINDOWS = tuple(facts.POST_OFFSETS)
LANDMARKS = ("early", "late")
COORDS = ["ap", "lr", "dv"]
DIVISION_KEY = ["embryo", "mother", "birth_frame", "post_window"]
EVENT_KEY = [*DIVISION_KEY, "j"]
GROUP_KEY = ["post_window", "stage", "range"]
SUPPORT_KEY = ["post_window", "stage", "cut", "eligibility"]
SUPPORT_COUNTS = "n_divisions n_divisions_decided n_decided n_gain n_loss n_same_yes n_same_no n_unstable".split()
LOOKUP_COUNTS = "n_rows n_0 n_1_3 n_4_7 n_8_11 n_12_16 frac_zero".split()
ROLES = ("mother_pre", "j_pre", "daughter_post", "j_post")
LABEL_CLASSES = ("own", "other", "unnamed", "background", "outside")
SCORE_COLUMNS = (
    "n_total n_excluded_recorded n_device_unavailable n_rows "
    "n_rec_gain n_dev_gain tp_gain prec_gain rec_gain f1_gain n_rec_loss n_dev_loss tp_loss "
    "prec_loss rec_loss f1_loss n_rec_same n_false_transition false_transition_rate n_rec_unstable "
    "n_unstable_to_change n_divisions n_divisions_tp n_divisions_false"
).split()
SCHEMAS = {
    "device_events": (
        "embryo mother daughter_1 daughter_2 j birth_frame stage post_window in_f50 in_f50p3 in_replay24 "
        "strict ref passed_L1 recorded_outcome device_states device_outcome n_cells_outside n_cells_checked n_cells_not_own"
    ).split(),
    "device_frames": "embryo frame n_nuc device_ok reason n_pairs n_empty_sites n_sites_outside seconds".split(),
    "confusion5": [*GROUP_KEY, "recorded", "device", "n"],
    "confusion3": [*GROUP_KEY, "recorded3", "device3", "n"],
    "scores_by_range": [*GROUP_KEY, *SCORE_COLUMNS],
    "scores_by_embryo": ["embryo", *GROUP_KEY, *SCORE_COLUMNS],
    "scores_embryo_summary": [*GROUP_KEY, "metric", "median", "min", "max", "n_embryos"],
    "position_frames_24_49": "embryo init_frame f24 f50 landmark frame n_nuc t_min".split(),
    "position_folds_24_49": (
        "fold m_min landmark n_names n_edges_knn n_edges_kept n_isolated n_edges_eval B_train_um B_eval_um "
        "Bcell_train_um Bcell_eval_um heldout_edge_cov heldout_name_cov heldout_extra_names train_n_nuc_min "
        "train_n_nuc_max name_jaccard_median n_train_same_set reason"
    ).split(),
    "position_edges_24_49": ["fold", "m_min", "landmark", *prior.EDGE_COLUMNS],
    "support_by_embryo": ["embryo", *SUPPORT_KEY, *SUPPORT_COUNTS],
    "support_by_range": [
        *SUPPORT_KEY, *SUPPORT_COUNTS, "n_embryos_both", "n_embryos_any", "n_dec_div_min", "n_dec_div_median", "n_dec_div_max",
    ],
    "lookup_support_rows": "embryo mother birth_frame j post_window stage cut eligibility recorded_outcome n_train".split(),
    "lookup_support": [*SUPPORT_KEY, "subset", *LOOKUP_COUNTS],
    "lookup_support_by_embryo": ["embryo", *SUPPORT_KEY, "subset", "n_rows", "n_0", "frac_zero"],
    "nucleus_label": "embryo frame cell n_nuc class label_name kin".split(),
    "nucleus_label_summary": (
        "stage post_window role n_checked n_own n_other n_other_kin n_unnamed n_background n_outside frac_own"
    ).split(),
}


class AuditStop(RuntimeError):
    """A task-book stopping condition was met."""


@dataclass
class NucleusFrame:
    names: list[str]
    by_name: dict[str, np.ndarray]
    points: np.ndarray
    t_min: float

    def valid_names_and_positions(self):
        return len(self.names) == len(self.by_name) and np.isfinite(self.points).all()


@dataclass
class Embryo:
    frames: dict[int, NucleusFrame]
    transform: dict
    init_frame: int
    f24: int
    f50: int
    half_widths: np.ndarray


@dataclass
class DeviceFrame:
    pairs: set[tuple[str, str]] | None
    outside: set[str]


def parse_args(argv):
    if not argv:
        return Path("runs/transition_facts"), False
    if list(argv) == DEV_ARGS:
        return Path("runs/transition_facts_dev"), True
    raise SystemExit("参数无效。正式模式无参数，开发模式使用 " + " ".join(DEV_ARGS))


def required(path):
    if not path.is_file():
        raise FileNotFoundError(f"缺少必需输入 {path}")
    return path


def verify_sources(root):
    sources = {}
    for filename, digest in SOURCE_SHA256.items():
        path = required(root / "runs/eval_facts" / filename)
        actual = sha256_file(path)
        if actual != digest:
            raise AuditStop(f"{path} SHA-256 不符，实为 {actual}")
        sources[filename] = path
    return sources


def read_json(path):
    return json.loads(required(path).read_text(encoding="utf-8"))


def read_embryos(cfg, paths):
    trajectory_path = required(cfg.derived_dir / "trajectories.csv")
    paths.append(trajectory_path)
    data = pd.read_csv(trajectory_path, usecols=["embryo", "frame", "cell", "t_min", *COORDS])
    groups = dict(tuple(data.groupby("embryo", sort=False)))
    embryos = {}
    if len(cfg.embryos) != 17 or set(groups) != set(cfg.embryos):
        raise AuditStop("核表与配置应覆盖任务书的 17 个胚胎")
    for name in cfg.embryos:
        transform_path = cfg.derived_dir / "transforms" / f"{name}.json"
        envelope_path = cfg.derived_dir / "m1/embryo_envelope" / f"{name}.json"
        transform, envelope = read_json(transform_path), read_json(envelope_path)
        paths.extend([transform_path, envelope_path])
        frames = {}
        for frame, rows in groups[name].groupby("frame"):
            rows = rows.sort_values("cell", kind="stable")
            names = rows["cell"].tolist()
            points = rows[COORDS].to_numpy()
            frames[frame] = NucleusFrame(names, dict(zip(names, points, strict=True)), points, rows["t_min"].iloc[0])
        f24, f50 = (
            next((f for f, info in frames.items() if len(info.by_name) >= n), None) for n in (24, 50)
        )
        if f24 is None or f50 is None or f24 >= f50:
            raise AuditStop(f"{name} 找不到 24–49 核的两个位置时点")
        embryos[name] = Embryo(
            frames, transform, transform["frame_t0"], f24, f50, prior.axis_half_widths(envelope["t0"]),
        )
    return embryos


def with_ranges(rows, embryos):
    flags = [
        facts.range_flags(r.birth_frame, r.post_window, embryos[r.embryo].init_frame, embryos[r.embryo].f50)
        for r in rows.itertuples(index=False)
    ]
    return rows.assign(**pd.DataFrame(flags, columns=["in_f50", "in_f50p3"], index=rows.index))


def read_old_tables(sources, embryos):
    event_columns = [*EVENT_KEY, "stage", "outcome", "frames_pass10", "passed_L1", "in_replay", "j_in_ref"]
    division_columns = [*DIVISION_KEY, "stage", "daughter_1", "daughter_2", "frames_pass10"]
    events = pd.read_csv(sources["events.csv"], usecols=event_columns)
    divisions = pd.read_csv(sources["divisions.csv"], usecols=division_columns)
    if len(events) != 21256 or events.duplicated(EVENT_KEY).any():
        raise AuditStop("旧事件表的键不唯一或行数不是 21,256")
    if len(divisions) != 1536 or divisions.duplicated(DIVISION_KEY).any():
        raise AuditStop("旧分裂表的键不唯一或行数不是 1,536，不能多对一取得女儿")
    daughters = ["daughter_1", "daughter_2"]
    events = events.merge(divisions[[*DIVISION_KEY, *daughters]], on=DIVISION_KEY, how="left", validate="many_to_one")
    if events[daughters].isna().any().any():
        row = events.loc[events[daughters].isna().any(axis=1), EVENT_KEY].iloc[0].to_dict()
        raise AuditStop(f"旧事件取不到女儿 {row}")
    events = events.rename(columns={
        "outcome": "recorded_outcome", "frames_pass10": "strict", "in_replay": "in_replay24", "j_in_ref": "ref",
    })
    divisions = divisions.rename(columns={"frames_pass10": "strict"})
    return with_ranges(events, embryos), with_ranges(divisions, embryos)


def position_tables(embryos):
    selected, frame_rows = {}, []
    for name, embryo in embryos.items():
        interval = {f: info for f, info in embryo.frames.items() if embryo.f24 <= f < embryo.f50}
        early_candidates = [f for f, info in interval.items() if info.valid_names_and_positions()]
        late = next((f for f, info in interval.items() if len(info.by_name) >= 44), None)
        if not early_candidates:
            raise AuditStop(f"{name} early 没有可选帧")
        if late is None or not interval[late].valid_names_and_positions():
            raise AuditStop(f"{name} late 没有可用的首个 44 核帧")
        for landmark, f in zip(LANDMARKS, (prior.lower_median_frame(early_candidates), late), strict=True):
            info = interval[f]
            selected[name, landmark] = info.by_name
            frame_rows.append(dict(
                embryo=name, init_frame=embryo.init_frame, f24=embryo.f24, f50=embryo.f50,
                landmark=landmark, frame=f, n_nuc=len(info.by_name), t_min=info.t_min,
            ))

    fold_rows, edge_rows = [], []
    for fold, landmark, m_min in product(embryos, LANDMARKS, (5, 8)):
        heldout = set(selected[fold, landmark])
        train = {name: selected[name, landmark] for name in embryos if name != fold}
        train_names = [set(coords) for coords in train.values()]
        edges, names = prior.fold_scale(train, heldout, m_min)
        kept = edges.loc[edges["kept"]]
        evaluated = kept.loc[kept["in_heldout"]]
        eval_names = names.loc[names["in_heldout"]]
        connected = set(kept["u"]) | set(kept["v"])
        reason = ""
        if kept.empty:
            reason = "empty_graph" if edges.empty else "no_kept_edges"
        elif evaluated.empty:
            reason = "no_eval_edges"
        key = dict(fold=fold, m_min=m_min, landmark=landmark)
        fold_rows.append(dict(
            **key, n_names=len(names), n_edges_knn=len(edges), n_edges_kept=len(kept),
            n_isolated=len(names) - len(connected), n_edges_eval=len(evaluated),
            B_train_um=kept["B_e_um"].mean(), B_eval_um=evaluated["B_e_um"].mean(),
            Bcell_train_um=names["B_c_um"].mean(), Bcell_eval_um=eval_names["B_c_um"].mean(),
            heldout_edge_cov=facts.ratio(len(evaluated), len(kept)), heldout_name_cov=facts.ratio(len(eval_names), len(names)),
            heldout_extra_names=len(heldout - set(names["cell"])),
            train_n_nuc_min=min(map(len, train_names)), train_n_nuc_max=max(map(len, train_names)),
            name_jaccard_median=np.median([len(n & heldout) / len(n | heldout) for n in train_names]),
            n_train_same_set=sum(n == heldout for n in train_names), reason=reason,
        ))
        edge_rows.extend(edges.assign(**key).to_dict("records"))
    return dict(position_frames_24_49=pd.DataFrame(frame_rows), position_folds_24_49=pd.DataFrame(fold_rows),
                position_edges_24_49=pd.DataFrame(edge_rows))


def support_tables(events, divisions, embryos):
    by_embryo, by_range, lookup_rows, lookup, lookup_embryos = [], [], [], [], []
    for window, stage, cut, eligibility in product(WINDOWS, STAGES, ("f50", "f50p3"), ("local", "strict")):
        key = dict(post_window=window, stage=stage, cut=cut, eligibility=eligibility)
        keep = divisions["post_window"].eq(window) & divisions["stage"].eq(stage) & divisions[f"in_{cut}"]
        if eligibility == "strict":
            keep &= divisions["strict"]
        divs = divisions.loc[keep]
        div_ids = pd.MultiIndex.from_frame(divs[DIVISION_KEY])
        rows = events.loc[pd.MultiIndex.from_frame(events[DIVISION_KEY]).isin(div_ids)].copy()
        rows["n_train"] = facts.lookup_support(rows)
        lookup_rows.append(rows.assign(cut=cut, eligibility=eligibility))
        event_groups = dict(tuple(rows.groupby("embryo", sort=False)))
        division_counts = divs["embryo"].value_counts()

        cut_rows = []
        for embryo in embryos:
            group = event_groups.get(embryo, rows.iloc[:0])
            outcomes = Counter(group["recorded_outcome"])
            stable = group.loc[group["recorded_outcome"].isin(prior.DECIDED)]
            cut_rows.append(dict(
                embryo=embryo, **key, n_divisions=int(division_counts.get(embryo, 0)),
                n_divisions_decided=len(stable.drop_duplicates(DIVISION_KEY)), n_decided=len(stable),
                **{f"n_{outcome}": outcomes[outcome] for outcome in facts.FIVE},
            ))
        by_embryo.extend(cut_rows)
        summary = pd.DataFrame(cut_rows)
        gain, loss = summary["n_gain"].gt(0), summary["n_loss"].gt(0)
        dec = summary["n_divisions_decided"]
        by_range.append(dict(
            **key, **summary[SUPPORT_COUNTS].sum().to_dict(), n_embryos_both=int((gain & loss).sum()),
            n_embryos_any=int((gain | loss).sum()), n_dec_div_min=dec.min(), n_dec_div_median=dec.median(),
            n_dec_div_max=dec.max(),
        ))
        for subset, accepted in (("five", facts.FIVE), ("gain_or_loss", facts.CHANGES)):
            keep = rows["recorded_outcome"].isin(accepted)
            support = rows.loc[keep, "n_train"]
            lookup.append(dict(
                **key, subset=subset, n_rows=len(support), n_0=int(support.eq(0).sum()),
                n_1_3=int(support.between(1, 3).sum()), n_4_7=int(support.between(4, 7).sum()),
                n_8_11=int(support.between(8, 11).sum()), n_12_16=int(support.between(12, 16).sum()),
                frac_zero=facts.ratio(int(support.eq(0).sum()), len(support)),
            ))
            for embryo in embryos:
                votes = support.loc[rows.loc[support.index, "embryo"].eq(embryo)]
                zero = int(votes.eq(0).sum())
                lookup_embryos.append(dict(
                    embryo=embryo, **key, subset=subset, n_rows=len(votes), n_0=zero, frac_zero=facts.ratio(zero, len(votes)),
                ))
    return dict(
        support_by_embryo=pd.DataFrame(by_embryo), support_by_range=pd.DataFrame(by_range),
        lookup_support_rows=pd.concat(lookup_rows, ignore_index=True), lookup_support=pd.DataFrame(lookup),
        lookup_support_by_embryo=pd.DataFrame(lookup_embryos),
    )


def check_support(table):
    cols = ["n_divisions", "n_divisions_decided", "n_decided", "n_gain", "n_loss", "n_unstable", "n_embryos_both"]
    rows = table.loc[table["post_window"].eq("B") & table["stage"].eq("24–49")]
    actual = {
        (row.cut, row.eligibility): tuple(getattr(row, col) for col in cols)
        for row in rows.itertuples(index=False)
    }
    if actual != EXPECTED_SUPPORT:
        raise AuditStop(f"表 C 后窗 B、24–49 核与第 2 节不符 {actual}")


def event_locations(row):
    b = row.birth_frame
    pre_roles = (("mother_pre", row.mother), ("j_pre", row.j))
    post_roles = (("daughter_post", row.daughter_1), ("daughter_post", row.daughter_2), ("j_post", row.j))
    return (
        (b - 2, pre_roles), (b - 1, pre_roles),
        *((b + offset, post_roles) for offset in facts.POST_OFFSETS[row.post_window]),
    )


def event_requests(rows, embryos):
    device_frames, label_frames, role_keys, by_event = set(), defaultdict(set), defaultdict(set), {}
    for row in rows.itertuples(index=False):
        e = row.embryo
        locations = event_locations(row)
        by_event[tuple(getattr(row, key) for key in EVENT_KEY)] = locations
        for frame, roles in locations:
            info = embryos[e].frames.get(frame)
            for role, cell in roles:
                if info is None or cell not in info.by_name:
                    raise AuditStop(f"{e} 第 {frame} 帧缺少核名 {cell}，分裂 {row.mother}，后窗 {row.post_window}")
                if row.passed_L1:
                    label_frames[e, frame].add(cell)
                    role_keys[row.stage, row.post_window, role].add((e, frame, cell))
            device_frames.add((e, frame))
    return device_frames, label_frames, role_keys, by_event


def voronoi_named_pairs(grid, mask, names, points):
    pairs, empty = prior.voronoi_pairs(grid, mask, points)
    return {(names[i - 1], names[j - 1]) for i, j in pairs}, empty


def audit_device_frames(embryos, requested):
    widths = {name: embryo.half_widths for name, embryo in embryos.items()}
    grids = {}
    devices, records = {}, []
    for e, frame in sorted(requested):
        if e not in grids:
            half = prior.median_widths(widths, {e})
            grid = prior.body_grid(-half, half, 0.5)
            mask = prior.normalized_radius(grid, half) <= 1
            grids[e] = half, grid, mask, bool(mask.any())
        half, grid, mask, nonempty = grids[e]
        started = perf_counter()
        info = embryos[e].frames[frame]
        finite = np.isfinite(info.points).all()
        reason = ""
        if len(info.names) != len(info.by_name):
            reason = "duplicate_nucleus_names"
        elif not finite:
            reason = "nonfinite_position"
        elif len(np.unique(info.points, axis=0)) != len(info.names):
            reason = "coincident_sites"
        elif not nonempty:
            reason = "empty_domain"
        outside = prior.normalized_radius(info.points, half) > 1 if finite else None
        outside_names = set(np.asarray(info.names)[outside]) if outside is not None else set()
        pairs, empty = (None, np.nan) if reason else voronoi_named_pairs(grid, mask, info.names, info.points)
        devices[e, frame] = DeviceFrame(pairs, outside_names)
        records.append(dict(
            embryo=e, frame=frame, n_nuc=len(info.by_name), device_ok=not reason, reason=reason,
            n_pairs=len(pairs) if pairs is not None else np.nan, n_empty_sites=empty,
            n_sites_outside=int(outside.sum()) if outside is not None else np.nan, seconds=perf_counter() - started,
        ))
    return devices, pd.DataFrame(records, columns=SCHEMAS["device_frames"])


def classify_nucleus(point, cell, labels, rotation, origin, names, relatives):
    index = site_grid_index(point, rotation, origin, labels.shape, 0.25)
    if index is None:
        return "outside", None, None
    category, name = facts.label_class(int(labels[index]), cell, names)
    return category, name, name in relatives if category == "other" else None


def read_kin(cfg, paths):
    path = required(cfg.derived_dir / "events.csv")
    paths.append(path)
    table = pd.read_csv(path, usecols=["embryo", "mother", "daughter_1", "daughter_2"])
    relatives = defaultdict(set)
    for row in table.itertuples(index=False):
        e, m, d1, d2 = row.embryo, row.mother, row.daughter_1, row.daughter_2
        relatives[e, m].update((d1, d2))
        relatives[e, d1].update((m, d2))
        relatives[e, d2].update((m, d1))
    return relatives


def label_inputs(cfg, requested):
    available = {e: list_segcell_files(cfg.dataset_g_dir, e) for e in sorted({e for e, _ in requested})}
    result = {}
    for e, frame in sorted(requested):
        if frame not in available[e]:
            raise AuditStop(f"{e} 第 {frame} 帧缺少必需的分割文件")
        result[e, frame] = required(available[e][frame])
    return result


def audit_labels(cfg, embryos, requested, role_keys, files, paths):
    dictionary_path = required(cfg.dataset_g_dir / "name_dictionary.csv")
    paths.extend([dictionary_path, *files.values()])
    names = read_name_dictionary(dictionary_path)
    relatives = read_kin(cfg, paths)
    transforms = {
        name: (np.asarray(e.transform["rotation_seg_to_body"]), np.asarray(e.transform["origin_um"]))
        for name, e in embryos.items()
    }
    records, timing = {}, []
    for (e, frame), path in files.items():
        started = perf_counter()
        labels = read_segcell_labels(path)
        info = embryos[e].frames[frame]
        rotation, origin = transforms[e]
        for cell in sorted(requested[e, frame]):
            point = info.by_name[cell]
            if not np.isfinite(point).all() or info.names.count(cell) != 1:
                raise AuditStop(f"{e} 第 {frame} 帧的核 {cell} 无法唯一定位到体素")
            category, label_name, kin = classify_nucleus(point, cell, labels, rotation, origin, names, relatives[e, cell])
            records[e, frame, cell] = {
                "embryo": e, "frame": frame, "cell": cell, "n_nuc": len(info.by_name),
                "class": category, "label_name": label_name, "kin": kin,
            }
        timing.append(dict(embryo=e, frame=frame, n_cells=len(requested[e, frame]), seconds=perf_counter() - started))

    summary = []
    for (stage, window, role), keys in sorted(role_keys.items()):
        checked = [records[key] for key in keys]
        counts = Counter(row["class"] for row in checked)
        summary.append(dict(
            stage=stage, post_window=window, role=role, n_checked=len(checked),
            **{f"n_{category}": counts[category] for category in LABEL_CLASSES},
            n_other_kin=sum(row["kin"] is True for row in checked), frac_own=facts.ratio(counts["own"], len(checked)),
        ))
    return records, timing, dict(
        nucleus_label=pd.DataFrame(list(records.values()), columns=SCHEMAS["nucleus_label"]),
        nucleus_label_summary=pd.DataFrame(summary, columns=SCHEMAS["nucleus_label_summary"]),
    )


def build_device_events(rows, devices, labels, by_event=None):
    output = []
    for row in rows.itertuples(index=False):
        key = tuple(getattr(row, field) for field in EVENT_KEY)
        locations = by_event[key] if by_event is not None else event_locations(row)
        per_frame = [devices[row.embryo, frame] for frame, _ in locations]
        states, outcome, outside = None, "device_unavailable", np.nan
        if all(record.pairs is not None for record in per_frame):
            pairs = [record.pairs for record in per_frame]
            states, outcome = facts.device_outcome(pairs[:2], pairs[2:], row.mother, row.daughter_1, row.daughter_2, row.j)
            outside = sum(
                cell in record.outside for (_, roles), record in zip(locations, per_frame, strict=True) for _, cell in roles
            )
        checked, not_own = np.nan, np.nan
        if row.passed_L1:
            categories = [labels[row.embryo, f, cell]["class"] for f, roles in locations for _, cell in roles]
            checked, not_own = len(categories), sum(category != "own" for category in categories)
        output.append(dict(
            **row._asdict(), device_states=states, device_outcome=outcome, n_cells_outside=outside,
            n_cells_checked=checked, n_cells_not_own=not_own,
        ))
    return pd.DataFrame(output, columns=SCHEMAS["device_events"])


def verify_event_keys(source, output, expected_size):
    expected = pd.MultiIndex.from_frame(source[EVENT_KEY])
    actual = pd.MultiIndex.from_frame(output[EVENT_KEY])
    if len(expected) != expected_size or len(actual) != expected_size or not actual.is_unique or set(expected) != set(actual):
        raise AuditStop(f"器件事件的键不唯一或与旧表不符，应有 {expected_size} 行，实际 {len(actual)} 行")


def score_counts(rows):
    five = rows["recorded_outcome"].isin(facts.FIVE)
    confusion = rows.loc[five & rows["device_outcome"].isin(facts.FIVE)]
    rec, dev = confusion["recorded_outcome"], confusion["device_outcome"]
    matches = rec.isin(facts.CHANGES) & rec.eq(dev)
    false = rec.isin(("same_no", "same_yes")) & dev.isin(facts.CHANGES)
    return dict(
        n_total=len(rows), n_excluded_recorded=int((~five).sum()), n_device_unavailable=int(five.sum()) - len(confusion),
        n_rows=len(confusion), **facts.class_scores(rec, dev),
        n_divisions=len(confusion.drop_duplicates(DIVISION_KEY)),
        n_divisions_tp=len(confusion.loc[matches].drop_duplicates(DIVISION_KEY)),
        n_divisions_false=len(confusion.loc[false].drop_duplicates(DIVISION_KEY)),
    ), rec, dev


def score_tables(events, embryos):
    matrix5, matrix3, range_scores, embryo_scores, embryo_summary = [], [], [], [], []
    score_stage = {stage: (stage,) for stage in STAGES}
    score_stage["4–23"] = STAGES[:2]
    for window, (stage, included) in product(WINDOWS, score_stage.items()):
        rows = events.loc[events["post_window"].eq(window) & events["stage"].isin(included)]
        in_50, extended = rows["in_f50"], rows["in_f50p3"]
        ranges = {
            "all": rows["stage"].notna(), "in_f50": in_50, "in_f50p3": extended,
            "in_f50 & strict": in_50 & rows["strict"], "in_f50p3 & strict": extended & rows["strict"],
            "in_f50 & ref": in_50 & rows["ref"], "in_f50p3 & ref": extended & rows["ref"],
            "in_replay24": rows["in_replay24"],
        }
        own = rows["passed_L1"] & rows["n_cells_not_own"].eq(0)
        ranges.update({f"{name} & all_own": mask & own for name, mask in ranges.items()})
        for range_name, keep in ranges.items():
            subset = rows.loc[keep]
            key = {"post_window": window, "stage": stage, "range": range_name}
            counts, rec, dev = score_counts(subset)
            range_scores.append(dict(**key, **counts))
            matrix5.append(facts.confusion_long(rec, dev).assign(**key))
            matrix3.append(facts.confusion3_long(rec, dev).assign(**key))
            per_embryo = []
            groups = dict(tuple(subset.groupby("embryo", sort=False)))
            for embryo in embryos:
                counts, _, _ = score_counts(groups.get(embryo, subset.iloc[:0]))
                per_embryo.append(dict(embryo=embryo, **key, **counts))
            embryo_scores.extend(per_embryo)
            per_embryo = pd.DataFrame(per_embryo)
            for metric in facts.RATIO_COLUMNS:
                values = per_embryo[metric].dropna()
                embryo_summary.append(dict(
                    **key, metric=metric, median=values.median(), min=values.min(), max=values.max(), n_embryos=len(values),
                ))
    return dict(
        confusion5=pd.concat(matrix5, ignore_index=True), confusion3=pd.concat(matrix3, ignore_index=True),
        scores_by_range=pd.DataFrame(range_scores), scores_by_embryo=pd.DataFrame(embryo_scores),
        scores_embryo_summary=pd.DataFrame(embryo_summary),
    )


def write_tables(out, tables):
    counts = {}
    for name, columns in SCHEMAS.items():
        data = tables.get(name, pd.DataFrame()).reindex(columns=columns)
        data.to_csv(out / f"{name}.csv", index=False, na_rep="NA")
        counts[f"{name}.csv"] = len(data)
    return counts


def md_table(table):
    def format_value(value):
        if pd.isna(value):
            return "NA"
        return f"{value:.6g}" if isinstance(value, (float, np.floating)) else str(value)

    return "\n".join([
        "| " + " | ".join(table.columns) + " |",
        "| " + " | ".join(["---"] * len(table.columns)) + " |",
        *("| " + " | ".join(map(format_value, row)) + " |" for row in table.itertuples(index=False, name=None)),
    ])


def source_facts(events, embryos):
    outcomes = events["recorded_outcome"].value_counts().to_dict()
    when = events["birth_frame"] - 2 < events["embryo"].map({k: e.init_frame for k, e in embryos.items()})
    f24_values = [e.f24 for e in embryos.values()]
    f50_values = [e.f50 for e in embryos.values()]
    spans = [e.f50 - e.f24 for e in embryos.values()]
    device_keys, label_keys = set(), set()
    for row in events.itertuples(index=False):
        keys = {(row.embryo, frame) for frame, _ in event_locations(row)}
        device_keys.update(keys)
        if row.passed_L1:
            label_keys.update(keys)
    return {
        "recorded_outcomes": outcomes,
        "recorded_outcomes_match_section_2": outcomes == OLD_OUTCOMES,
        "f24_n_nuc": dict(sorted(Counter(len(e.frames[e.f24].by_name) for e in embryos.values()).items())),
        "f50_n_nuc": dict(sorted(Counter(len(e.frames[e.f50].by_name) for e in embryos.values()).items())),
        "f24_frame_min": min(f24_values), "f24_frame_max": max(f24_values),
        "f50_frame_min": min(f50_values), "f50_frame_max": max(f50_values),
        "f50_minus_f24_min": min(spans), "f50_minus_f24_max": max(spans),
        "pre_before_init": {
            f"{window}, {stage}": int(count)
            for (window, stage), count in events.loc[when].groupby(["post_window", "stage"]).size().items()
        },
        "n_sample04_through_birth_30": int((events["embryo"].eq("Sample04") & events["birth_frame"].le(30)).sum()),
        "n_formal_device_frames": len(device_keys), "n_formal_label_frames": len(label_keys),
    }


def write_summary(out, tables, corpus):
    device = tables["device_events"]
    frames = tables["device_frames"]
    score = tables["scores_by_range"]
    cut = score.loc[score["post_window"].eq("B") & score["stage"].eq("24–49") & score["range"].eq("in_f50p3")]
    position = tables["position_folds_24_49"]
    position_summary = []
    for (landmark, m_min), rows in position.groupby(["landmark", "m_min"], sort=False):
        values = rows["B_eval_um"]
        position_summary.append(dict(
            landmark=landmark, m_min=m_min, n_folds=int(values.count()), B_eval_min_um=values.min(),
            B_eval_median_um=values.median(), B_eval_max_um=values.max(),
            five_percent_min_um=0.05 * values.min(), five_percent_median_um=0.05 * values.median(),
            five_percent_max_um=0.05 * values.max(), heldout_edge_cov_min=rows["heldout_edge_cov"].min(),
        ))
    frame_counts = tables["position_frames_24_49"].groupby(["landmark", "n_nuc"]).size().reset_index(name="n_embryos")
    support = tables["support_by_range"]
    support = support.loc[support["post_window"].eq("B") & support["stage"].eq("24–49")]
    label = tables["nucleus_label"]
    summaries = [
        "# CShaper 第二次事实核对",
        "## 表 A · 真核经器件的转变",
        "体轴坐标以已给定配准体轴和 t0 前景原点为条件。器件以所有真核作为站点。"
        "下表给出预先指定切面的核对数字。scores_by_range.csv 的 n_divisions 只含有混淆行的分裂。"
        "记录的 unstable 计入五类混淆及转变查准的分母。",
        "下表的查准、查全、F1 和假转变率描述真核经器件的量法。",
        md_table(cut), md_table(pd.DataFrame([{
            "n_device_events": len(device), "n_device_frames": len(frames),
            "n_unavailable_frames": int((~frames["device_ok"]).sum()),
            "n_frames_with_empty_site": int(frames["n_empty_sites"].gt(0).sum()),
        }])),
        md_table(pd.DataFrame(list(corpus["recorded_outcomes"].items()), columns=["旧记录结局", "行数"])),
        "## 表 B · 24–49 核的位置尺度",
        "两个时点各自留一建图。B_eval 按留出胚核名在场的保留边取均值，边尺度来自训练胚。",
        md_table(pd.DataFrame(position_summary)), md_table(frame_counts),
        "## 表 C · 事件与名字键支持",
        "support_by_range.csv 的分裂数含一个 j 都没有的分裂。"
        "每个切片分别用每胚自身的截断与资格筛选，再数其余胚胎里五类结局的支持胚数。",
        md_table(support),
        "## 表 D · 核与分割标号",
        "标签查找按胚胎、帧、细胞去重，角色汇总在每个出生阶段和后窗内分别去重。"
        "核的位置同时决定是否落在自己的标号内，以及器件是否给边。"
        "筛选后数值的变化无法单独归因于标签更准。",
        md_table(label["class"].value_counts().reindex(LABEL_CLASSES, fill_value=0).rename_axis("class").reset_index(name="n")),
    ]
    (out / "summary.md").write_text("\n\n".join(summaries) + "\n", encoding="utf-8")


def _run(out, development, argv, cfg, sources, started, timer):
    paths = [required(cfg.config_path), *sources.values()]
    section = perf_counter()
    embryos = read_embryos(cfg, paths)
    events, divisions = read_old_tables(sources, embryos)
    corpus = source_facts(events, embryos)
    seconds = {"inputs": perf_counter() - section}

    section = perf_counter()
    tables = support_tables(events, divisions, embryos)
    check_support(tables["support_by_range"])
    seconds["support"] = perf_counter() - section
    section = perf_counter()
    tables.update(position_tables(embryos))
    seconds["position"] = perf_counter() - section

    selected = events.loc[events["embryo"].eq("Sample04") & events["birth_frame"].le(30)] if development else events
    expected_size = 267 if development else 21256
    if len(selected) != expected_size or selected.duplicated(EVENT_KEY).any():
        raise AuditStop(f"本运行的旧事件键不唯一或行数不是 {expected_size}")
    section = perf_counter()
    device_requests, label_requests, role_keys, by_event = event_requests(selected, embryos)
    label_paths = label_inputs(cfg, label_requests)
    seconds["event_requests"] = perf_counter() - section

    section = perf_counter()
    devices, frames = audit_device_frames(embryos, device_requests)
    seconds["device_frames"] = perf_counter() - section
    print(f"器件已处理 {len(frames)} 帧", flush=True)
    section = perf_counter()
    labels, label_timing, label_tables = audit_labels(cfg, embryos, label_requests, role_keys, label_paths, paths)
    seconds["labels"] = perf_counter() - section
    print(f"标号已查询 {len(label_timing)} 帧、{len(labels)} 个不同的核帧", flush=True)

    section = perf_counter()
    device = build_device_events(selected, devices, labels, by_event)
    verify_event_keys(selected, device, expected_size)
    tables.update(label_tables, device_frames=frames, device_events=device)
    tables.update(score_tables(device, ["Sample04"] if development else list(embryos)))
    seconds["device_events_and_scores"] = perf_counter() - section

    section = perf_counter()
    code_paths = [
        Path(__file__), Path(facts.__file__), cfg.repo_root / "tests/test_transition_facts.py", Path(prior.__file__),
    ]
    code_hashes = hash_paths([required(path) for path in code_paths], cfg.repo_root)
    input_hashes = hash_paths([required(path) for path in paths], cfg.repo_root)
    git_head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=cfg.repo_root, text=True).strip()
    seconds["hashes"] = perf_counter() - section
    section = perf_counter()
    counts = write_tables(out, tables)
    write_summary(out, tables, corpus)
    seconds["write_tables"] = perf_counter() - section

    manifest = {
        "mode": "development" if development else "formal",
        "code_sha256": code_hashes, "input_sha256": input_hashes, "git_head": git_head,
        "command_line": [sys.executable, str(Path(__file__)), *argv],
        "started_at_utc": started.isoformat(), "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": perf_counter() - timer, "table_rows": counts, "sections_seconds": seconds,
        "voronoi_seconds": float(frames["seconds"].sum()),
        "label_frames_seconds": sum(frame["seconds"] for frame in label_timing), "label_frames": label_timing,
        "source_facts": corpus,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{out} 用时 {manifest['elapsed_seconds']:.2f} 秒", flush=True)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    out, development = parse_args(argv)
    started, timer = datetime.now(timezone.utc), perf_counter()
    try:
        if out.exists() or out.is_symlink():
            raise FileExistsError(out)
        cfg = load_config()
        sources = verify_sources(cfg.repo_root)
        out.mkdir(parents=True, exist_ok=False)
        _run(out, development, argv, cfg, sources, started, timer)
    except FileExistsError:
        raise SystemExit(f"输出目录已存在 {out}") from None
    except (AuditStop, FileNotFoundError) as exc:
        raise SystemExit(str(exc)) from None


if __name__ == "__main__":
    main()
