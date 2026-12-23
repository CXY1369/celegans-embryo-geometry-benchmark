"""Run the H1 descriptive audit on the six open-source whitelists."""

import argparse
import json
import subprocess

import numpy as np
import pandas as pd

from embryo4d.audit import dataset_diff as d
from embryo4d.config import load_config
from embryo4d.manifest import sha256_file

REFERENCE = dict(nuc_centroid_n=372268, nuc_centroid_med=.53, nuc_centroid_p90=1.07, r_equiv_med=2.45)
DISTANCE_NOTE = (
    '这是每个帧步的二阶差分的散布。独立、等方差的定位噪声对差分的**方差**贡献 6σ²'
    '（由中位绝对偏差换算回 σ 还假定了高斯分布）；真实的加速度贡献随帧间隔的平方增长；'
    '胚胎滚动和分裂邻域也会进来。帧间隔不同的数据集之间不能直接排序，也不能当作定位精度。'
)


def fit_reference(traj, seg, voxel_um):
    stats = d.nucleus_centroid(traj, seg, voxel_um)
    for key, expected in REFERENCE.items():
        tolerance = 0 if key == 'nuc_centroid_n' else .01
        if not np.isfinite(stats[key]) or abs(stats[key] - expected) > tolerance:
            raise ValueError(f'CS reference mismatch: {key}={stats[key]} (expected {expected} ± {tolerance})')
    return {k: float(stats[k]) if k != 'nuc_centroid_n' else int(stats[k]) for k in REFERENCE}


def _fmt(value):
    return 'NA' if pd.isna(value) else f'{value:.5g}'


def _table(data, datasets):
    header = '| 指标 | 单位 | ' + ' | '.join(datasets) + ' |'
    sep = '| ' + ' | '.join(['---'] * (2 + len(datasets))) + ' |'
    rows = [header, sep]
    for metric, values in data.groupby('metric', sort=False):
        by_source = values.set_index('dataset')
        cells = []
        for key in datasets:
            x = by_source.loc[key]
            count = f'n={x.n}，NA={x.n_na}'
            if x.n_excluded:
                count += f'，晚期排除={x.n_excluded}'
            result = f'{_fmt(x["median"])} [{_fmt(x.q1)}, {_fmt(x.q3)}]' if x.n else 'NA'
            cells.append(f'{result}（{count}）')
        rows.append(f'| {metric} | {values.unit.iloc[0]} | ' + ' | '.join(cells) + ' |')
    return '\n'.join(rows)


def _constant_table(per_embryo):
    columns = list(d.WHITELIST)
    table = ['| 字段 | ' + ' | '.join(columns) + ' |', '| ' + ' | '.join(['---'] * (1+len(columns))) + ' |']
    for field in ('coord_kind', 'unit', 'compressed', 'voxel_um', 'dt_nominal_min', 'chirality_method'):
        data = []
        for dataset in columns:
            values = per_embryo.loc[per_embryo.dataset.eq(dataset), field].dropna().unique()
            data.append('、'.join(map(str, values)) or 'NA')
        table.append(f'| {field} | ' + ' | '.join(data) + ' |')
    return '\n'.join(table)


def render_summary(summary, per_embryo, validation):
    text = [
        '# H1 开放数据集适用性表',
        '每格为胚胎中位数 [第 1 四分位，第 3 四分位]，附有效胚胎数 n、缺失数 NA。'
        '细胞帧与三元组的样本数列另报。阶段帧取第一次达到细胞数阈值的记录，'
        'SD1 的稀疏标志帧允许跨越阈值。前一可用帧的细胞数在首帧为空，未达到阈值的阶段行保留。',
        '## 采样条件和出处', _constant_table(per_embryo),
        '体轴 µm 的全宽、95% 分位宽和主轴标准差可按相同阶段定义并列展示。'
        '阶段越界数、名义帧间隔和压片条件不同，开放的未压片野生型样本数为 2。'
        '分钟及周期按相同定义报告，时间采样条件随数据来源变化。'
        'CS 手性取首次四个名字同时在场的帧，其余来源按两对细胞各自第一次共同在场取帧。'
        '逐胚胎的数据表列出实际帧间隔、手性帧、常量出处及单位。',
        DISTANCE_NOTE,
        '四细胞期第三主轴依赖四个点的构型。前景椭球由分割前景二阶矩定义。'
        '核与形状中心的距离和核数分箱来自 CS 的匹配键，分箱核数取匹配前的逐帧计数。'
        '其余来源的这些 CS 专属量均标为 NA。',
        f'CS 参考匹配 {validation["nuc_centroid_n"]:,} 个细胞帧，距离中位数 {validation["nuc_centroid_med"]:.6f} µm，'
        f'90 分位 {validation["nuc_centroid_p90"]:.6f} µm，等效半径中位数 {validation["r_equiv_med"]:.6f} µm。',
    ]
    sections = [
        ('体轴坐标 · 野生型', ['CS', 'DUc', 'DUu', 'ZD']),
        ('SD1 · 归一化单位，不与 µm 比较', ['SD1']),
        ('CMm · 突变体', ['CMm']),
    ]
    for title, sources in sections:
        subset = summary.loc[summary.dataset.isin(sources)]
        text.append(f'## {title}')
        if sources == ['SD1']:
            text.append('54 个标志帧，无分钟。Sample04–20 与 CS 配对。归一化模板坐标的名义单位为 µm。')
        elif sources == ['CMm']:
            text.append('第一次超过 50 个细胞的帧为 late_start，此帧起标记 mutant_late，并排除出阶段汇总。'
                        '50 是描述用的界线，此前的形态也可能受突变影响。'
                        '二阶差分只用 late_start 前的连续三元组。')
        text.extend(['### 胚胎', _table(subset[subset.stage.isna()], sources)])
        for stage in d.STAGES:
            text.extend([f'### {stage} 细胞阶段', _table(subset[subset.stage.eq(stage)], sources)])
    return '\n\n'.join(text) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--force', action='store_true')
    args = parser.parse_args()
    cfg = load_config()
    output = cfg.repo_root / 'runs/h1_dataset_differences'
    if output.exists() and not args.force:
        parser.error(f'Output already exists: {output}')
    derived = cfg.derived_dir
    seg = pd.read_csv(derived / 'seg_centroids.csv')
    cs = pd.read_csv(derived / 'trajectories.csv')
    cs = cs.loc[cs.embryo.isin(d.WHITELIST['CS'])]
    seg = seg.loc[seg.embryo.isin(d.WHITELIST['CS'])]
    validation = fit_reference(cs, seg, cfg.seg_voxel_um)
    reference = set(pd.read_csv(derived / 'lineage_reference.csv', usecols=['cell']).cell)
    stage_frames, embryo_rows = [], []
    actual = {dataset: [] for dataset in d.WHITELIST}
    for dataset, embryos in d.WHITELIST.items():
        for embryo in embryos:
            traj, cells, meta = d.load_source(dataset, embryo)
            if set(traj.embryo) != {embryo}:
                raise ValueError(f'{dataset}/{embryo}: unexpected embryo in trajectory')
            stages, row = d.embryo_metrics(dataset, embryo, traj, cells, meta, reference)
            row.update(cs_geometry_na_reason=None if dataset == 'CS' else '仅 CS 有匹配分割中心和前景椭球')
            if dataset == 'CS':
                row.update(d.nucleus_centroid(traj, seg.loc[seg.embryo.eq(embryo)], cfg.seg_voxel_um))
                envelope = json.loads((derived / 'm1/embryo_envelope' / f'{embryo}.json').read_text())
                for axis, width in zip(d.AXES, d.envelope_widths(envelope['t0']), strict=True):
                    row[f'env_width_{axis}'] = width
                    for stage in (4, 100):
                        extent = stages.loc[stages.stage.eq(stage), f'range_{axis}'].iloc[0]
                        ratio = f'env_width_over_range_{axis}_{stage}'
                        row[ratio] = width / extent if pd.notna(extent) and extent != 0 else np.nan
                        row[f'{ratio}_na_reason'] = (
                            '该阶段无有效范围' if pd.isna(extent) else ('核点云全宽为 0' if extent == 0 else None))
            stage_frames.append(stages)
            embryo_rows.append(row)
            actual[dataset].append(embryo)
        print(f'{dataset}: {len(actual[dataset])} embryos', flush=True)
    per_stage = pd.concat(stage_frames, ignore_index=True)
    per_embryo = d.clock_ratios(pd.DataFrame(embryo_rows), per_stage)
    for frame, primary in [(per_embryo, ['dataset', 'embryo']), (per_stage, ['dataset', 'embryo', 'stage'])]:
        if frame.duplicated(primary).any():
            raise ValueError(f'Duplicate primary key {primary}')
    summary = d.summarize(per_embryo, per_stage)
    summary_text = render_summary(summary, per_embryo, validation)
    paths = ['src/embryo4d/audit/dataset_diff.py', 'scripts/run_h1_dataset_diff.py']
    manifest = dict(
        code_sha256={p: sha256_file(cfg.repo_root / p) for p in paths},
        embryos_read=actual, cs_reference=validation,
        commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=cfg.repo_root, text=True).strip(),
    )
    output.mkdir(exist_ok=args.force)
    for filename, table in [('per_embryo', per_embryo), ('per_stage', per_stage), ('summary', summary)]:
        table.to_csv(output / f'{filename}.csv', index=False, na_rep='NA')
    (output / 'summary.md').write_text(summary_text)
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(f'{len(per_embryo)} embryo rows, {len(per_stage)} stage rows, {len(summary)} summary rows', flush=True)


if __name__ == '__main__':
    main()
