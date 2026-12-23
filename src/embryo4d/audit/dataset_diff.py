"""Descriptive distances, times and sampling metadata for explicitly open embryos."""

import math
from functools import lru_cache

import numpy as np
import pandas as pd

from embryo4d.config import load_config
from embryo4d.external import cmap, du2019, du_uncompressed, zenodo50
from embryo4d.registration.body_axes import CHIRALITY_CELLS, check_chirality, find_four_cell_frames

STAGES = (4, 8, 12, 24, 50, 100, 200)
CLOCK_STAGES = (24, 50, 100)
AXES = ('ap', 'lr', 'dv')
KEYS = ['embryo', 'frame', 'cell']
ABXX = ('ABal', 'ABar', 'ABpl', 'ABpr')
WHITELIST: dict[str, tuple[str, ...]] = {
    'CS': tuple(f'Sample{i:02d}' for i in range(4, 21)),
    'SD1': tuple(f'Sample{i:02d}' for i in range(4, 50)),
    'DUc': du2019.DU_OPEN,
    'DUu': du_uncompressed.OPEN,
    'CMm': cmap.OPEN,
    'ZD': zenodo50.OPEN,
}
PLAN = 'docs/plans/2026-12-13-round1-H1-dataset-differences-task-claude.md'


def stage_frames(traj) -> dict[int, dict]:
    counts = traj.groupby('frame', sort=True).size()
    previous = counts.shift()
    result = {}
    for stage in STAGES:
        qualifying = counts[counts.ge(stage)]
        if qualifying.empty:
            result[stage] = dict(frame=None, n_cells=None, overshoot=None, n_prev=None)
        else:
            frame = int(qualifying.index[0])
            count = int(qualifying.iloc[0])
            result[stage] = dict(frame=frame, n_cells=count, overshoot=count-stage,
                                 n_prev=int(previous.loc[frame]) if pd.notna(previous.loc[frame]) else None)
    return result


def extents(points) -> dict:
    points = np.asarray(points, dtype=float)
    spans = np.ptp(points, axis=0)
    bounds = np.quantile(points, [.025, .975], axis=0, method='linear')
    deviations = np.full(3, np.nan)
    if len(points) >= 4:
        eig = np.linalg.eigvalsh(np.cov(points, rowvar=False, ddof=1))
        deviations = np.sqrt(np.maximum(eig[::-1], 0))
    return {
        **{f'range_{axis}': value for axis, value in zip(AXES, spans, strict=True)},
        **{f'iqr95_{axis}': value for axis, value in zip(AXES, bounds[1]-bounds[0], strict=True)},
        **{f'sd_pc{i}': value for i, value in enumerate(deviations, 1)},
    }


def frame_dt(traj) -> tuple[float, int]:
    frames = traj.drop_duplicates('frame').sort_values('frame')
    gaps = int(np.count_nonzero(np.diff(frames.frame) != 1))
    if 't_min' not in frames or len(frames) < 2:
        return np.nan, gaps
    return float(np.median(np.diff(frames.t_min))), gaps


def last_four_cell_time(traj) -> float | None:
    frames = find_four_cell_frames(traj)
    if not frames or 't_min' not in traj:
        return None
    return float(traj.loc[traj.frame.eq(frames[-1]), 't_min'].iloc[0])


def d2_scale(traj, cells, *, frame_max=None) -> dict:
    rows = traj.merge(cells[['cell', 'birth_frame', 'end_frame']], on='cell', how='inner', validate='many_to_one')
    valid = rows.frame.ge(rows.birth_frame + 2) & rows.frame.le(rows.end_frame - 2)
    if frame_max is not None:
        valid &= rows.frame.le(frame_max)
    rows = rows[valid].sort_values(['cell', 'frame'])
    frames, names = rows.frame.to_numpy(), rows.cell.to_numpy()
    xyz = rows[list(AXES)].to_numpy()
    step = (np.diff(frames) == 1) & (names[1:] == names[:-1])
    differences = np.diff(xyz, n=2, axis=0)[step[:-1] & step[1:]]
    differences = differences[np.isfinite(differences).all(axis=1)]
    count = len(differences)
    scale = np.full(3, np.nan)
    if count:
        scale = np.median(np.abs(differences - np.median(differences, axis=0)), axis=0) * 1.4826 / math.sqrt(6)
    return dict(d2_n=count, **{f'd2_scale_{axis}': val for axis, val in zip(AXES, scale, strict=True)})


def envelope_widths(envelope_t0: dict) -> np.ndarray:
    q = np.asarray(envelope_t0['axes_body'])
    semi = np.asarray(envelope_t0['semi_axes_um'])
    return 2 * np.sqrt(np.sum((q * semi) ** 2, axis=1))


def nucleus_centroid(traj, seg, voxel_um) -> dict:
    if traj.duplicated(KEYS).any() or seg.duplicated(KEYS).any():
        raise ValueError('Nucleus or segmentation table has duplicate (embryo, frame, cell) keys')
    counts = traj.groupby(['embryo', 'frame']).size().rename('n_nuclei')
    matched = traj[KEYS + list(AXES)].merge(
        seg[KEYS + list(AXES) + ['n_voxels']], on=KEYS, suffixes=('_nuc', '_seg'), validate='one_to_one')
    matched = matched.join(counts, on=['embryo', 'frame'])
    distance = np.linalg.norm(
        matched[[f'{a}_nuc' for a in AXES]].to_numpy() - matched[[f'{a}_seg' for a in AXES]].to_numpy(), axis=1)
    r = np.cbrt(3 * matched.n_voxels * voxel_um**3 / (4 * np.pi))
    n = len(matched)
    result = dict(nuc_centroid_n=n, nuc_centroid_med=np.median(distance) if n else np.nan,
                  nuc_centroid_p90=np.quantile(distance, .9) if n else np.nan,
                  r_equiv_med=np.median(r) if n else np.nan)
    for tag, mask in [('le30', matched.n_nuclei.le(30)), ('31_100', matched.n_nuclei.between(31, 100)),
                      ('gt100', matched.n_nuclei.gt(100))]:
        result[f'nuc_centroid_med_{tag}'] = np.median(distance[mask]) if mask.any() else np.nan
        result[f'nuc_centroid_n_{tag}'] = int(mask.sum())
    return result


@lru_cache(maxsize=1)
def _cs_tables():
    derived = load_config().derived_dir
    return pd.read_csv(derived / 'trajectories.csv'), pd.read_csv(derived / 'cells.csv')


@lru_cache(maxsize=1)
def _sd1_table():
    directory = load_config().derived_dir / 'standard_ds1'
    files = sorted(directory.glob('frame_*.csv'))
    if len(files) != 54:
        raise ValueError(f'SD1 expected 54 landmark frames, found {len(files)}')
    return pd.concat([pd.read_csv(p) for p in files], ignore_index=True).rename(columns={'frame_idx': 'frame'})


def _source_metadata(dataset, embryo):
    compressed = dataset not in ('DUu', 'CMm')
    coord_kind = 'normalized_template' if dataset == 'SD1' else 'body_axis'
    unit = 'normalized_um' if dataset == 'SD1' else 'um'
    if dataset == 'CS':
        cfg = load_config()
        voxel, nominal = cfg.seg_voxel_um, cfg.dt_min_group1
        voxel_source = f'{cfg.config_path.name}:dataset.seg_voxel_um'
        dt_source = f'{cfg.config_path.name}:dataset.dt_min_group1'
    elif dataset == 'SD1':
        voxel, nominal = 'unknown', np.nan
        voxel_source, dt_source = 'unknown', f'{PLAN}:27（54 个标志帧，无分钟）'
    elif dataset in ('DUc', 'DUu'):
        voxel, nominal = du2019.VOXEL_UM, du2019.DT_DU
        voxel_source, dt_source = 'du2019.VOXEL_UM', 'du2019.DT_DU'
    elif dataset == 'CMm':
        voxel, nominal = cmap.VOXEL_UM, cmap.DT[embryo]
        voxel_source, dt_source = 'cmap.VOXEL_UM', 'cmap.DT[embryo]'
    else:
        voxel, nominal = zenodo50.VOXEL_UM, zenodo50.DT_MIN
        voxel_source, dt_source = 'zenodo50.VOXEL_UM', 'zenodo50.DT_MIN'
    compression_source = f'{PLAN}:{26 + tuple(WHITELIST).index(dataset)}'
    return dict(coord_kind=coord_kind, unit=unit, compressed=compressed, voxel_um=voxel,
                dt_nominal_min=nominal, voxel_source=voxel_source, dt_source=dt_source,
                compressed_source=compression_source,
                source_note=f'voxel_um ← {voxel_source}；dt_nominal_min ← {dt_source}；compressed ← {compression_source}')


def load_source(dataset: str, embryo: str, readers: dict | None = None) -> tuple[pd.DataFrame, pd.DataFrame | None, dict]:
    if embryo not in WHITELIST.get(dataset, ()):
        raise ValueError(f'Embryo outside H1 whitelist: {dataset}/{embryo}')
    if readers is not None:
        return readers[dataset](embryo)
    meta = _source_metadata(dataset, embryo)
    if dataset == 'CS':
        traj, cells = _cs_tables()
        return traj.loc[traj.embryo.eq(embryo)].copy(), cells.loc[cells.embryo.eq(embryo)].copy(), meta
    if dataset == 'SD1':
        all_sd1 = _sd1_table()
        traj = all_sd1.loc[all_sd1.embryo.eq(embryo)].copy()
        groups = traj.imaging_group.drop_duplicates()
        if len(groups) != 1:
            raise ValueError(f'{embryo}: expected one SD1 imaging group')
        meta.update(imaging_group=groups.iloc[0], paired_cs=embryo in WHITELIST['CS'])
        return traj, None, meta
    if dataset == 'DUc':
        tables = du2019.build_du_embryo(embryo)
        return tables.traj_df, tables.cells_df, meta
    if dataset == 'DUu':
        coordinates, _ = du_uncompressed.read_coordinates(embryo)
        axes = du2019.axes_from_coordinates(embryo, coordinates)
        tables = du2019.tables_from_axes(axes)
    elif dataset == 'CMm':
        axes = cmap.axes(embryo, cmap.read_coordinates(embryo))
        tables = cmap.tables(axes)
    else:
        axes = du2019.axes_from_coordinates(embryo, zenodo50.read_coordinates(embryo))
        tables = zenodo50.tables_with_cutoff_censoring(axes)
    return axes.traj_df, tables.cells_df, meta


def mutant_late_start(traj):
    counts = traj.groupby('frame', sort=True).size()
    return int(counts[counts.gt(50)].index[0]) if counts.gt(50).any() else None


def _chirality(dataset, traj):
    if dataset == 'CS':
        method = 'registration.body_axes.check_chirality'
        counts = traj[traj.cell.isin(CHIRALITY_CELLS)].groupby('frame').cell.nunique()
        if not counts.eq(4).any():
            return None, method, None
        row = check_chirality(traj)
        return bool(row['passed']), method, str(row['frame'])
    row = du2019.chirality_pairs(traj)
    frames = (row['aba_frame'], row['abp_frame'])
    ok = bool(row['passed']) if None not in frames else None
    return ok, 'du2019.chirality_pairs', f'aba={frames[0]};abp={frames[1]}' if any(f is not None for f in frames) else None


def embryo_metrics(dataset, embryo, traj, cells, meta, reference):
    if traj.empty:
        raise ValueError(f'{dataset}/{embryo} has no trajectory rows')
    late_start = mutant_late_start(traj) if dataset == 'CMm' else None
    definitions = stage_frames(traj)
    shared = pd.Series([v['frame'] for v in definitions.values()]).value_counts()
    by_frame = {f: data for f, data in traj.groupby('frame', sort=False)}
    stage_rows = []
    for stage, values in definitions.items():
        row = dict(dataset=dataset, embryo=embryo, stage=stage, unit=meta.get('unit', 'um'), **values)
        frame = values['frame']
        stage_data = by_frame.get(frame)
        shapes = {f'{metric}_{axis}': np.nan for metric in ('range', 'iqr95') for axis in AXES}
        shapes.update({f'sd_pc{i}': np.nan for i in (1, 2, 3)})
        row.update(t_min=np.nan, mutant_late=None, shared_frame=None, stage_na_reason=None,
                   t_min_na_reason=None, previous_na_reason=None, extents_na_reason=None, pca_na_reason=None)
        if stage_data is None:
            row['stage_na_reason'] = '未达到阶段阈值'
        else:
            if 't_min' in stage_data:
                row['t_min'] = stage_data.t_min.iloc[0]
            else:
                row['t_min_na_reason'] = 'SD1 标志帧无分钟'
            if values['n_prev'] is None:
                row['previous_na_reason'] = '首帧无前一可用帧'
            points = stage_data[list(AXES)].to_numpy()
            if np.isfinite(points).all():
                shapes = extents(points)
                if len(points) < 4:
                    row['pca_na_reason'] = '有效核点少于 4'
            else:
                row['extents_na_reason'] = '该帧含非有限核坐标'
                row['pca_na_reason'] = row['extents_na_reason']
            row['shared_frame'] = bool(shared[frame] > 1)
            if dataset == 'CMm':
                row['mutant_late'] = late_start is not None and frame >= late_start
        stage_rows.append(dict(**row, **shapes))
    stages = pd.DataFrame(stage_rows)
    dt, gaps = frame_dt(traj)
    t4 = last_four_cell_time(traj)
    t4_frames = find_four_cell_frames(traj)
    chirality, method, ch_frames = _chirality(dataset, traj)
    row = dict(
        **meta, dataset=dataset, embryo=embryo, dt_min=dt, frames_missing=gaps, n_frames=len(by_frame),
        max_cells=max(map(len, by_frame.values())), t4_last=t4,
        t4_extra=len(by_frame[t4_frames[-1]]) - 4 if t4_frames else None,
        chirality_ok=chirality, chirality_method=method, chirality_frames=ch_frames, late_start=late_start,
        clock_ratio=np.nan, clock_n=0, cycle_ABxx=np.nan, cycle_ABxx_n=np.nan, name_coverage_100=np.nan,
        name_coverage_100_n=np.nan, name_coverage_100_matches=np.nan,
    )
    row.update(chirality_na_reason='缺少所需手性细胞对' if chirality is None else None,
               dt_na_reason='SD1 标志帧无分钟' if 't_min' not in traj else ('可用帧不足 2' if pd.isna(dt) else None),
               t4_na_reason='SD1 标志帧无分钟' if 't_min' not in traj else ('四个名字未同时在场' if t4 is None else None),
               t4_extra_na_reason=None if t4_frames else '四个名字未同时在场')
    by_stage = stages.set_index('stage')
    for stage in CLOCK_STAGES:
        t = by_stage.at[stage, 't_min']
        row[f't_since_4_{stage}'] = t - t4 if t4 is not None and pd.notna(t) else np.nan
        row[f't_since_4_{stage}_na_reason'] = row['t4_na_reason'] or by_stage.at[stage, 'stage_na_reason']
    if cells is None:
        row.update(d2_n=np.nan, **{f'd2_scale_{a}': np.nan for a in AXES}, d2_na_reason='无逐帧采样分钟和细胞表（SD1）')
    else:
        row.update(d2_scale(traj, cells, frame_max=late_start-1 if late_start is not None else None))
        row['d2_na_reason'] = None if row['d2_n'] else '没有符合记录边界与连续帧条件的三元组'
    if dataset == 'CMm':
        for key in ('clock', 'cycle_ABxx', 'name_coverage_100'):
            row[f'{key}_na_reason'] = 'CMm 突变体规则'
    else:
        if cells is not None:
            cycles = cells.loc[cells.cell.isin(ABXX), 'cycle_min'].dropna()
            row['cycle_ABxx_n'] = len(cycles)
            if len(cycles):
                row['cycle_ABxx'] = float(cycles.median())
        row['cycle_ABxx_na_reason'] = None if pd.notna(row['cycle_ABxx']) else (
            'SD1 无细胞表和分钟' if cells is None else 'ABxx 无完整周期')
        frame100 = by_stage.at[100, 'frame']
        if pd.notna(frame100):
            frame_cells = by_frame[frame100].cell
            matches = int(frame_cells.isin(reference).sum())
            row.update(name_coverage_100=matches / len(frame_cells), name_coverage_100_n=len(frame_cells),
                       name_coverage_100_matches=matches)
        row['name_coverage_100_na_reason'] = '未达到 100 细胞' if pd.isna(frame100) else None
    return stages, row


def clock_ratios(per_embryo, per_stage) -> pd.DataFrame:
    result = per_embryo.copy()
    joined = per_stage.loc[per_stage.stage.isin(CLOCK_STAGES), ['dataset', 'embryo', 'stage', 't_min']].merge(
        result[['dataset', 'embryo', 't4_last']], on=['dataset', 'embryo'], validate='many_to_one')
    joined['elapsed'] = joined.t_min - joined.t4_last
    reference = joined.loc[joined.dataset.eq('CS')].groupby('stage').elapsed.median().replace(0, np.nan)
    joined['ratio'] = joined.elapsed / joined.stage.map(reference)
    ratios = joined.loc[~joined.dataset.eq('CMm')].groupby(['dataset', 'embryo']).ratio.agg(clock_ratio='median', clock_n='count')
    result = result.drop(columns=['clock_ratio', 'clock_n'], errors='ignore').join(ratios, on=['dataset', 'embryo'])
    result['clock_n'] = result.clock_n.fillna(0).astype(int)
    if 'clock_na_reason' not in result:
        result['clock_na_reason'] = None
    missing = result.clock_n.eq(0) & result.clock_na_reason.isna()
    result.loc[missing, 'clock_na_reason'] = np.where(result.loc[missing, 'dataset'].eq('SD1'), 'SD1 标志帧无分钟',
                                                    '没有可与 CS 同阶段配对的四细胞后历时')
    return result


STAGE_METRICS = {
    'frame': '帧', 't_min': 'min', 'n_cells': '细胞', 'overshoot': '细胞', 'n_prev': '细胞',
    'shared_frame': '0/1', **{f'range_{a}': '坐标' for a in AXES}, **{f'iqr95_{a}': '坐标' for a in AXES},
    **{f'sd_pc{i}': '坐标' for i in (1, 2, 3)},
}
EMBRYO_METRICS = {
    'dt_min': 'min', **{f'd2_scale_{a}': 'µm' for a in AXES}, 'd2_n': '三元组',
    'n_frames': '帧', 'max_cells': '细胞', 'frames_missing': '间断', 't4_last': 'min', 't4_extra': '细胞',
    **{f't_since_4_{stage}': 'min' for stage in CLOCK_STAGES},
    'clock_ratio': '比值', 'clock_n': '阶段', 'cycle_ABxx': 'min', 'cycle_ABxx_n': '细胞',
    'chirality_ok': '0/1', 'name_coverage_100': '比例', 'name_coverage_100_n': '细胞',
    'name_coverage_100_matches': '细胞',
    'nuc_centroid_n': '细胞帧', 'nuc_centroid_med': 'µm', 'nuc_centroid_p90': 'µm',
    **{f'nuc_centroid_med_{tag}': 'µm' for tag in ('le30', '31_100', 'gt100')},
    **{f'nuc_centroid_n_{tag}': '细胞帧' for tag in ('le30', '31_100', 'gt100')},
    'r_equiv_med': 'µm', **{f'env_width_{a}': 'µm' for a in AXES},
    **{f'env_width_over_range_{a}_{n}': '比值' for n in (4, 100) for a in AXES},
}


def summarize(per_embryo, per_stage) -> pd.DataFrame:
    output = []

    def record(dataset, stage, rows, columns, n_excluded):
        for metric, unit in columns.items():
            values = rows[metric].dropna().astype(float) if metric in rows else pd.Series(dtype=float)
            if unit == '坐标':
                unit = 'normalized_um' if dataset == 'SD1' else 'um'
            quantiles = values.quantile([.25, .5, .75]) if len(values) else dict.fromkeys([.25, .5, .75], np.nan)
            output.append(dict(dataset=dataset, stage=stage, metric=metric, unit=unit, median=quantiles[.5],
                               q1=quantiles[.25], q3=quantiles[.75], n=len(values),
                               n_na=len(rows)-len(values), n_excluded=n_excluded))

    for dataset, rows in per_embryo.groupby('dataset', sort=False):
        record(dataset, np.nan, rows, EMBRYO_METRICS, 0)
    for (dataset, stage), rows in per_stage.groupby(['dataset', 'stage'], sort=False):
        late = rows.mutant_late.eq(True)
        record(dataset, stage, rows.loc[~late], STAGE_METRICS, int(late.sum()))
    return pd.DataFrame(output)
