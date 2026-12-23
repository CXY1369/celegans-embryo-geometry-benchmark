import importlib
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def diff():
    return importlib.import_module('embryo4d.audit.dataset_diff')


def track(counts, frames=None, *, dt=1, embryo='Example'):
    frames = list(range(1, len(counts)+1)) if frames is None else frames
    rows = [(embryo, f, t * dt, f'c{i}', float(i), float(i % 3), float(i % 4))
            for t, (f, n) in enumerate(zip(frames, counts, strict=True)) for i in range(n)]
    return pd.DataFrame(rows, columns=['embryo', 'frame', 't_min', 'cell', 'ap', 'lr', 'dv'])


def test_stage_first_crossing(diff):
    stages = diff.stage_frames(track([4, 4, 8, 8, 13]))
    assert {n: stages[n]['frame'] for n in (4, 8, 12)} == {4: 1, 8: 3, 12: 5}
    assert (stages[12]['overshoot'], stages[12]['n_prev']) == (1, 8)
    assert all(pd.isna(stages[n]['frame']) for n in (24, 50, 100, 200))


def test_extents_and_pca(diff):
    points = np.array([[-3, 0, 0], [3, 0, 0], [0, -2, 0], [0, 2, 0], [0, 0, -1], [0, 0, 1]])
    ext = diff.extents(points)
    np.testing.assert_allclose([ext[f'range_{a}'] for a in ('ap', 'lr', 'dv')], [6, 4, 2])
    np.testing.assert_allclose([ext[f'iqr95_{a}'] for a in ('ap', 'lr', 'dv')], [.875*6, .875*4, .875*2])
    np.testing.assert_allclose([ext[f'sd_pc{i}'] for i in (1, 2, 3)], np.sqrt(np.array([18, 8, 2]) / 5))
    assert np.isnan(diff.extents(points[:3])['sd_pc1'])
    angle = np.pi / 6
    rot = np.array([[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
    new = diff.extents(points @ rot.T)
    np.testing.assert_allclose([ext[f'sd_pc{i}'] for i in (1, 2, 3)], [new[f'sd_pc{i}'] for i in (1, 2, 3)], atol=1e-9)
    assert ext['range_ap'] != new['range_ap']


def test_frame_dt_deduplicates_trajectory_rows(diff):
    traj = track([3]*4, [1, 2, 3, 5])
    traj['t_min'] = (traj.frame-1) * 1.25
    assert diff.frame_dt(traj) == (1.25, 1)


@pytest.mark.parametrize('length', [1, 5])
def test_last_four_founders_include_frame_with_extra_name(diff, length):
    traj = track([5]*length + [3])
    traj['cell'] = traj.cell.map(dict(zip([f'c{i}' for i in range(5)], ['ABa', 'ABp', 'EMS', 'P2', 'E'])))
    assert diff.last_four_cell_time(traj) == length - 1
    _, row = diff.embryo_metrics('CS', 'Example', traj, None, {}, set())
    assert row['t4_extra'] == 1
    assert diff.last_four_cell_time(traj[traj.cell != 'P2']) is None


def one_cell(xyz):
    traj = pd.DataFrame(xyz, columns=['ap', 'lr', 'dv'])
    traj['frame'], traj['cell'] = np.arange(1, len(traj)+1), 'c'
    return traj, pd.DataFrame([dict(cell='c', birth_frame=1, end_frame=len(traj))])


def test_d2_gaussian_scale_and_linear_baseline(diff):
    x = np.arange(2000)[:, None] * np.array([[1, 2, -3]])
    noisy, cells = one_cell(x + np.random.default_rng(812).normal(0, .2, x.shape))
    scales = [f'd2_scale_{a}' for a in ('ap', 'lr', 'dv')]
    np.testing.assert_allclose([diff.d2_scale(noisy, cells)[k] for k in scales], .2, atol=.02)
    linear, _ = one_cell(x)
    assert max(abs(diff.d2_scale(linear, cells)[k]) for k in scales) < 1e-9


@pytest.mark.parametrize(('deleted', 'limit', 'centers'), [
    (None, None, [4, 5, 6, 7, 8, 9]), (6, None, [4, 8, 9]), (None, 8, [4, 5, 6, 7]),
])
def test_d2_uses_exact_interior_consecutive_triplets(diff, deleted, limit, centers):
    x = np.arange(1, 13)[:, None] ** 4 * np.array([[1, 2, -3]])
    traj, cells = one_cell(x.astype(float))
    traj = traj[traj.frame.ne(deleted)].copy()
    values = np.array([x[f] - 2*x[f-1] + x[f-2] for f in centers])
    expected = np.median(abs(values - np.median(values, axis=0)), axis=0) * 1.4826 / math.sqrt(6)
    output = diff.d2_scale(traj, cells, frame_max=limit)
    assert output['d2_n'] == len(centers)
    np.testing.assert_allclose([output[f'd2_scale_{a}'] for a in ('ap', 'lr', 'dv')], expected)
    outside = traj.frame.isin([1, 2, 11, 12]) | (traj.frame > (limit or 12))
    traj.loc[outside, ['ap', 'lr', 'dv']] = np.random.default_rng(915).normal(0, 1e8, (sum(outside), 3))
    assert diff.d2_scale(traj, cells, frame_max=limit) == output


def test_ellipsoid_widths_use_principal_columns(diff):
    c = np.sqrt(.5)
    envelope = dict(axes_body=[[c, -c, 0], [c, c, 0], [0, 0, 1]], semi_axes_um=[3, 2, 1])
    np.testing.assert_allclose(diff.envelope_widths(envelope), [2*np.sqrt(6.5), 2*np.sqrt(6.5), 2])
    envelope['axes_body'] = [[0, 0, 1], [1, 0, 0], [0, 1, 0]]
    np.testing.assert_array_equal(diff.envelope_widths(envelope), [2, 6, 4])


def test_nucleus_centroid_reports_distances_and_rejects_duplicate_keys(diff):
    traj = track([2])
    seg = traj.copy()
    seg['ap'] += [3, 0]
    seg['dv'] += [4, 1]
    seg['n_voxels'] = [8, 8]
    out = diff.nucleus_centroid(traj, seg, .25)
    assert out['nuc_centroid_n'] == 2
    assert out['nuc_centroid_med'] == 3
    assert out['nuc_centroid_p90'] == pytest.approx(4.6)
    assert out['nuc_centroid_med_le30'] == 3
    assert out['r_equiv_med'] == pytest.approx((3*.125/(4*np.pi))**(1/3))
    for a, b in [(pd.concat([traj, traj.iloc[:1]]), seg), (traj, pd.concat([seg, seg.iloc[:1]]))]:
        with pytest.raises(ValueError):
            diff.nucleus_centroid(a, b, .25)


def test_clock_ratios_by_stage_and_dataset_primary_key(diff):
    pairs = [('CS', 'Sample04'), ('CS', 'B'), ('CS', 'C'), ('SD1', 'Sample04'), ('ZD', 'D'), ('DUc', 'E')]
    per_embryo = pd.DataFrame([dict(dataset=d, embryo=e, t4_last=0) for d,e in pairs])
    times = [[9,18,35], [10,20,40], [11,21,42], [None,None,None], [10,24,80], [10,None,80]]
    per_stage = pd.DataFrame([dict(dataset=d, embryo=e, stage=s, t_min=t)
                              for (d,e), values in zip(pairs,times)
                              for s,t in zip((24,50,100),values)])
    result = diff.clock_ratios(per_embryo, per_stage).set_index(['dataset','embryo'])
    assert list(result.index) == pairs
    assert result.loc[('ZD','D'), 'clock_ratio'] == 1.2
    assert result.loc[('ZD','D'), 'clock_n'] == 3
    assert result.loc[('DUc','E'), 'clock_n'] == 2
    assert result.loc[('DUc','E'), 'clock_ratio'] == 1.5
    assert result.loc[('SD1','Sample04'), 'clock_n'] == 0
    assert pd.isna(result.loc[('SD1','Sample04'), 'clock_ratio'])


def test_whitelist_precedes_any_reader_and_retains_zd_wrong_chirality(diff):
    calls = []
    embryo = diff.WHITELIST['ZD'][-1]
    traj = track([4], embryo=embryo)
    traj['cell'] = ['ABal','ABar','ABpl','ABpr']
    traj['lr'] = [1, 0, 1, 0]

    def reader(e):
        calls.append(e)
        return traj, None, {}

    with pytest.raises(ValueError):
        diff.load_source('ZD', 'outside', readers={'ZD': reader})
    assert calls == []
    inputs = diff.load_source('ZD', embryo, readers={'ZD': reader})
    assert calls == [embryo]
    _, row = diff.embryo_metrics('ZD', embryo, *inputs, set())
    assert row['embryo'] == embryo and row['chirality_ok'] is False


def test_mutant_switch_is_permanent_and_early_metrics_ignore_later_positions(diff):
    traj = track([4, 4, 8, 12, 24, 49, 50, 51, 49, 55, 100])
    cells = (traj.groupby('cell').frame.agg(birth_frame='min', end_frame='max')
             .reset_index().assign(cycle_min=3.0))
    stages, row = diff.embryo_metrics('CMm', 'Example', traj, cells, {}, set(traj.cell))
    assert row['late_start'] == 8
    assert not stages[stages.stage.eq(50)].iloc[0].mutant_late
    assert stages[stages.stage.eq(100)].iloc[0].mutant_late
    assert diff.mutant_late_start(traj[traj.frame <= 9]) == 8
    late = traj.frame.ge(row['late_start'])
    traj.loc[late, ['ap', 'lr', 'dv']] = np.random.default_rng(19).normal(size=(sum(late),3))
    perturbed, new = diff.embryo_metrics('CMm', 'Example', traj, cells, {}, set(traj.cell))
    keep = stages.mutant_late.eq(False)
    pd.testing.assert_frame_equal(stages[keep], perturbed[keep], check_exact=True)
    assert row['d2_n'] == new['d2_n'] > 0
    for col in ['d2_scale_ap', 'd2_scale_lr', 'd2_scale_dv']:
        assert row[col] == new[col]
    for col in ['clock_ratio','cycle_ABxx','name_coverage_100']:
        assert pd.isna(new[col])


def test_coordinate_guards_with_real_opens_intercepted(diff, monkeypatch):
    from embryo4d.external import cmap, du2019, du_uncompressed, zenodo50

    def forbid(*args, **kwargs):
        pytest.fail('a forbidden reader reached file-open')

    monkeypatch.setattr(Path, 'open', forbid)
    monkeypatch.setattr(zenodo50, '_position_zip', forbid)
    tests = [
        (du2019.read_du_coordinates, du2019.DU_EVAL[0], du2019.SealedDataError),
        (du_uncompressed.read_coordinates, du_uncompressed.EVAL[0], du_uncompressed.SealedDataError),
        (cmap.read_coordinates, cmap.EVAL[0], cmap.SealedDataError),
        (zenodo50.read_coordinates, 'fixture-sealed', zenodo50.SealedDataError),
    ]
    for read, name, error in tests:
        with pytest.raises(error):
            read(name)
