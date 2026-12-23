"""Compare four label assignments on the fixed CShaper L2a trial frames."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import time

import numpy as np
import pandas as pd

from embryo4d.config import load_config
from embryo4d.geometry import power as p
from embryo4d.io.cshaper import list_segcell_files, read_name_dictionary, read_segcell_labels, read_stat_csv
from embryo4d.manifest import sha256_file

FIXED = {'Sample04': (12, 24, 25, 49, 74, 118), 'Sample11': (20, 32, 33, 59, 85, 134)}
THRESHOLDS = (0.25, 1.0, 4.0)
DEVELOPMENT = 'runs/l2a_trial_dev'
FORMAL = 'runs/l2a_trial'


def table_positions(rows):
    return {name: dt[['ap', 'lr', 'dv']].to_numpy() for name, dt in rows.groupby('cell', sort=False)}


def stat_reference(cfg, embryo, frame, raw, sampled_contacts, labels, names):
    path = cfg.dataset_g_dir / embryo / f'{embryo}_Stat.csv'
    named = set(names[k] for k in labels)
    try:
        table = read_stat_csv(path)
        column = str(frame)
        if column not in table:
            raise ValueError(f'Frame column {column} absent')
        selected = table.loc[table.cell1.isin(named) & table.cell2.isin(named)]
        areas = {}
        for a, b, area in selected[['cell1', 'cell2', column]].itertuples(index=False, name=None):
            if pd.notna(area) and float(area) > 0:
                pair = tuple(sorted((a.strip(), b.strip())))
                if pair in areas and areas[pair] != float(area):
                    raise ValueError(f'Conflicting areas for {pair}')
                areas[pair] = float(area)
    except (ValueError, OSError) as exc:
        return [dict(embryo=embryo, frame=frame, grid=grid, note=str(exc))
                for grid in ('original', 'sampled')]
    full_contacts = p.contact_areas(np.where(np.isin(raw, labels), raw, 0), .25 ** 2)
    rows = []
    for grid, contacts in [('original', full_contacts), ('sampled', sampled_contacts)]:
        pairs = {tuple(sorted((names[a].strip(), names[b].strip()))): area for (a, b), area in contacts.items()}
        shared, union = pairs.keys() & areas.keys(), pairs.keys() | areas.keys()
        rows.append(dict(
            embryo=embryo, frame=frame, grid=grid, n_grid=len(pairs), n_stat=len(areas), n_shared=len(shared),
            jaccard=len(shared) / len(union) if union else np.nan,
            area_ratio_med=float(np.median([pairs[k] / areas[k] for k in shared])) if shared else np.nan, note='',
        ))
    return rows


def _table(data):
    def fmt(value):
        if np.isscalar(value) and pd.isna(value):
            return 'NA'
        return f'{value:.6g}' if isinstance(value, float) else str(value).replace('|', r'\|')
    lines = ['| ' + ' | '.join(data.columns) + ' |', '| ' + ' | '.join(['---'] * len(data.columns)) + ' |']
    lines.extend('| ' + ' | '.join(map(fmt, row)) + ' |' for row in data.itertuples(index=False, name=None))
    return '\n'.join(lines)


def render_summary(paired, frames, contacts, stats, exclusions, divisions, elapsed):
    regions = dict(FIXED)
    regions['合计'] = None
    counts = []
    for embryo in regions:
        subset = paired if embryo == '合计' else paired.loc[paired.embryo.eq(embryo)]
        if subset.empty:
            continue
        for metric in ('dice', 'f1'):
            for key in p.CONTRASTS:
                series = subset[f'{metric}_{key}']
                signed = series.mask(series.abs() < 1e-15, 0)
                minimum = subset.loc[signed.idxmin()] if signed.notna().any() else None
                counts.append(dict(
                    embryo=embryo, metric=metric, contrast=key, positive=int((signed > 0).sum()),
                    zero=int((signed == 0).sum()), negative=int((signed < 0).sum()), NA=int(signed.isna().sum()),
                    min_signed_frame=f'{minimum.embryo}:{minimum.frame}' if minimum is not None else 'NA',
                    min_signed_value=signed.min(),
                ))
    fail = frames.loc[frames.condition.str.endswith('_pow') & ~frames.converged,
                      ['embryo', 'frame', 'condition', 'iterations', 'max_rel_err', 'error']]
    overview = frames[['embryo', 'frame', 'condition', 'converged', 'iterations', 'dice_med', 'dice_p10',
                       'f1', 'area_total_abs_rel_err', 'seconds', 'void_frac_ellipsoid', 'fg_outside_ellipsoid_frac']]
    text = [
        '# L2a 几何试算', f'运行用时 {elapsed:.3f} 秒。',
        '## 条件与输入',
        '| 条件 | 使用的真实信息 | 给定量与约束 |\n| --- | --- | --- |\n'
        '| nuc_pow | 核位置、每细胞体积、前景外轮廓、内部空隙的位置、被排除细胞留下的孔 | 位置与体积为输入。体积吻合（收敛时）、不重叠和不出域来自算法约束。 |\n'
        '| nuc_vor | 核位置、前景外轮廓、内部空隙的位置、被排除细胞留下的孔 | 位置为输入。体积可偏离真值。 |\n'
        '| cen_vor / cen_pow | 形状中心取自分割本身，其余分别与 nuc_vor / nuc_pow 相同 | 分割对照。 |',
        '## 同帧、同细胞配对',
        'X = nuc_pow − nuc_vor，Y = cen_pow − cen_vor，Z = cen_pow − nuc_pow，W = cen_vor − nuc_vor，D = Z − W。'
        'Dice 逐细胞计算差后取帧中位数。F1 取 1.0 µm² 成立线。有符号差按保留精度展示。',
        _table(paired), _table(pd.DataFrame(counts)),
        '## 各条件的绝对水平', _table(overview),
        '## 接触成立线与面积附表',
        '六邻接数面在斜界面上高估面积，理想斜平面至多为 √3 倍。步长 2 可能抹掉薄接触，也可能跨过单层空隙产生接触，'
        '净偏差方向随形状而变。面积误差以同一网格上的真实标签和预测标签为参照。'
        '椭球来自分割前景二阶矩，前景和椭球之间的差异是两种几何定义之间的差异。',
        _table(contacts),
        '## 未收敛条件', _table(fail) if len(fail) else '0 项。',
        '## 标号排除', _table(exclusions),
        '## Stat 面积参照', _table(stats) if len(stats) else 'NA',
        '## 阈值后的相邻帧', _table(divisions) if len(divisions) else 'NA',
    ]
    return '\n\n'.join(text) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', default=FORMAL, choices=[FORMAL, DEVELOPMENT])
    parser.add_argument('--frames', choices=['Sample04:12'])
    args = parser.parse_args()
    if (args.out == DEVELOPMENT) != (args.frames is not None):
        parser.error(f'Development requires --out {DEVELOPMENT} --frames Sample04:12')
    cfg = load_config()
    out = cfg.repo_root / args.out
    if out.exists():
        parser.error(f'Output already exists: {out}')
    if cfg.seg_voxel_um != .25:
        raise ValueError('Expected 0.25 µm input voxels')
    requested = {'Sample04': (12,)} if args.frames else FIXED
    work_start = time.perf_counter()
    stamp = datetime.now(timezone.utc).isoformat()
    traj = pd.read_csv(cfg.derived_dir / 'trajectories.csv')
    seg = pd.read_csv(cfg.derived_dir / 'seg_centroids.csv')
    events = pd.read_csv(cfg.derived_dir / 'events.csv')
    names = read_name_dictionary(cfg.dataset_g_dir / 'name_dictionary.csv')
    for embryo, fixed in FIXED.items():
        counts = traj.loc[traj.embryo.eq(embryo)].groupby('frame').size()
        stages = [int(counts[counts.ge(s)].index[0]) for s in (12, 24, 50, 100, 300)]
        stages.insert(2, stages[1]+1)
        if tuple(stages) != fixed:
            raise ValueError(f'{embryo}: expected {fixed}, got {stages}')
    (out / 'pred_labels').mkdir(parents=True, exist_ok=False)
    frame_rows, cell_rows, contact_rows, stats, exclusion_rows, division_rows = [], [], [], [], [], []
    for embryo, frames in requested.items():
        files = list_segcell_files(cfg.dataset_g_dir, embryo)
        rotation_data = json.loads((cfg.derived_dir / 'transforms' / f'{embryo}.json').read_text())
        rotation = np.asarray(rotation_data['rotation_seg_to_body'])
        origin = np.asarray(rotation_data['origin_um'])
        envelope = json.loads((cfg.derived_dir / 'm1/embryo_envelope' / f'{embryo}.json').read_text())['t0']
        threshold_labels = {}
        for frame in frames:
            keys = dict(embryo=embryo, frame=frame)
            raw = read_segcell_labels(files[frame])
            sampled = raw[::p.STRIDE, ::p.STRIDE, ::p.STRIDE]
            if frame in FIXED[embryo][1:3]:
                threshold_labels[frame] = {names[i] for i in np.unique(raw) if i > 0 and i in names}
            envelope_fractions = p.envelope_fractions(sampled, rotation, origin, envelope)
            nuclei = table_positions(traj.loc[traj.embryo.eq(embryo) & traj.frame.eq(frame)])
            centroids = table_positions(seg.loc[seg.embryo.eq(embryo) & seg.frame.eq(frame)])
            labels, rejected = p.common_labels(raw, names, nuclei, centroids)
            exclusion_rows.extend(dict(**keys, reason=reason, **item) for reason, item in rejected.items())
            true, points, target = p.shared_domain(raw, labels, rotation, origin)
            true_contacts = p.contact_areas(true, p.FACE_AREA)
            mask = true > 0
            label_values = np.asarray(labels)
            if frame in (FIXED[embryo][0], FIXED[embryo][-1]):
                stats.extend(stat_reference(cfg, embryo, frame, raw, true_contacts, labels, names))
            for condition in p.CONDITIONS:
                started = time.perf_counter()
                source = nuclei if condition.startswith('nuc_') else centroids
                sites = np.asarray([source[names[label]][0] for label in labels])
                identity = dict(**keys, condition=condition)
                error = ''
                med = decile = total = f1 = np.nan
                try:
                    if condition.endswith('_pow'):
                        weights, assigned, state = p.solve_weights(points, sites, target, p.POINT_VOLUME)
                    else:
                        weights = np.zeros(len(sites))
                        assigned = p.assign(points, sites, weights)
                        rel = np.max(abs(np.bincount(assigned, minlength=len(labels)) - target) / target)
                        state = dict(converged=True, iterations=1, max_rel_err=float(rel))
                except ValueError as exc:
                    error = str(exc)
                    state = dict(converged=False, iterations=0, max_rel_err=np.nan)
                if not error:
                    pred = np.zeros_like(true)
                    pred[mask] = label_values[assigned]
                    sites_idx = [p.site_index(site, rotation, origin, true.shape) for site in sites]
                    metrics = p.cell_metrics(true, pred, labels, sites_idx)
                    metrics['cell'] = metrics.label.map(names)
                    cell_rows.append(metrics.assign(**identity))
                    med, decile = metrics.dice.quantile([.5, .1])
                    pred_contacts = p.contact_areas(pred, p.FACE_AREA)
                    for threshold in THRESHOLDS:
                        comparison = p.contact_metrics(true_contacts, pred_contacts, threshold, include_total=threshold == 1.)
                        if threshold == 1.:
                            total = comparison['area_total_abs_rel_err']
                            f1 = comparison['f1']
                        comparison.pop('area_total_abs_rel_err', None)
                        contact_rows.append(dict(**identity, threshold_um2=threshold, **comparison))
                    np.savez_compressed(
                        out / 'pred_labels' / f'{embryo}_{frame:03}_{condition}.npz', label_grid=pred,
                        sample_start_ijk=np.zeros(3, dtype=int), sample_stride=p.STRIDE,
                        rotation=rotation, origin_um=origin, labels=label_values,
                        cell_names=np.array([names[k] for k in labels]), weights=weights,
                    )
                seconds = time.perf_counter() - started
                frame_rows.append(dict(**identity, **state, **envelope_fractions, n_common=len(labels),
                                       error=error, dice_med=med, dice_p10=decile, f1=f1,
                                       area_total_abs_rel_err=total, seconds=seconds))
                print(embryo, frame, condition, state, f'{seconds:.3f}s', error, flush=True)
        first, second = FIXED[embryo][1:3]
        if first in threshold_labels and second in threshold_labels:
            before, after = threshold_labels[first], threshold_labels[second]
            candidates = events.loc[events.embryo.eq(embryo) & events.birth_frame.eq(second),
                                    ['mother', 'daughter_1', 'daughter_2']]
            verified = [f'{m} → {a}, {b}' for m, a, b in candidates.itertuples(index=False, name=None)
                        if m in before - after and {a, b} <= after - before]
            division_rows.append(dict(embryo=embryo, first=first, second=second,
                                      events=len(candidates), verified='；'.join(verified) or '阈值后的相邻帧'))
    cells = pd.concat(cell_rows, ignore_index=True) if cell_rows else pd.DataFrame(columns=['embryo', 'frame', 'condition', 'label', 'dice'])
    frames = pd.DataFrame(frame_rows)
    paired = p.paired_differences(cells, frames)
    contacts, stat, exclusions = map(pd.DataFrame, (contact_rows, stats, exclusion_rows))
    for filename, dataset in [('cells', cells), ('contacts', contacts), ('frames', frames),
                              ('paired', paired), ('stat_reference', stat), ('exclusions', exclusions)]:
        dataset.to_csv(out / f'{filename}.csv', index=False, na_rep='NA')
    elapsed = time.perf_counter() - work_start
    summary = render_summary(paired, frames, contacts, stat, exclusions, pd.DataFrame(division_rows), elapsed)
    (out / 'summary.md').write_text(summary)
    code = ['scripts/run_l2a_trial.py', 'src/embryo4d/geometry/power.py']
    manifest = dict(
        code_sha256={path: sha256_file(cfg.repo_root / path) for path in code}, frames=requested,
        commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=cfg.repo_root, text=True).strip(),
        started_at=stamp, finished_at=datetime.now(timezone.utc).isoformat(), elapsed_seconds=elapsed,
        development=bool(args.frames),
    )
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')


if __name__ == '__main__':
    main()
