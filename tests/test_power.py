import numpy as np
import pandas as pd
import pytest

from embryo4d.geometry import power


def line(x):
    return np.column_stack((x, np.zeros((len(x), 2))))


def brute(points, sites, weights):
    return np.argmin(((points[:, None] - sites) ** 2).sum(axis=2) - weights, axis=1)


def test_voronoi_midpoint():
    points = line(np.arange(0.1, 4, 0.2))
    np.testing.assert_array_equal(power.assign(points, line([0, 4]), [0, 0]), np.repeat([0, 1], 10))


def test_power_midpoint():
    points = line(np.linspace(0, 4, 400))
    x = points[:, 0]
    actual = power.assign(points, line([0, 4]), [4, 0])
    assert abs(x[actual == 0].max() - 2.5) <= x[1] - x[0]


def test_assignment_matches_brute_force():
    rng = np.random.default_rng(17)
    points, sites, weights = rng.normal(size=(200, 3)), rng.normal(size=(8, 3)), rng.normal(size=8)
    np.testing.assert_array_equal(power.assign(points, sites, weights), brute(points, sites, weights))


def test_ties_use_lowest_label_index():
    points = np.column_stack((np.zeros(9), np.arange(9), np.zeros(9)))
    sites = line([-1, 1])
    for ordered in (sites, sites[::-1]):
        np.testing.assert_array_equal(power.assign(points, ordered, [0, 0]), np.zeros(9, dtype=int))
    np.testing.assert_array_equal(power.assign(line([0]), line([-1, 1, 2]), [0, 0, 3]), [0])


def test_weight_fit_converges_on_fixed_discrete_fixture():
    points = np.random.default_rng(10).uniform([-3, -1, -1], [3, 1, 1], (400, 3))
    sites = line([-2, 0, 2])
    target = np.bincount(brute(points, sites, [0.35, -0.15, -0.20]), minlength=3)
    assert (target > 0).all()
    assert max(abs(np.bincount(brute(points, sites, [0, 0, 0])) - target) / target) > 0.02
    weights, assigned, state = power.solve_weights(points, sites, target, 0.125)
    assert state['converged']
    np.testing.assert_array_equal(assigned, brute(points, sites, weights))
    np.testing.assert_array_equal(assigned, power.assign(points, sites, weights))
    assert state['max_rel_err'] == max(abs(np.bincount(assigned) - target) / target)


@pytest.mark.parametrize(('target', 'converged'), [([3, 1], False), ([2, 2], True)])
def test_single_iteration_reports_the_initial_assignment(target, converged):
    points, sites = line([0, 1, 2, 3]), line([0, 3])
    weights, assigned, state = power.solve_weights(points, sites, target, 0.125, max_iter=1)
    assert state['converged'] is converged
    assert state['iterations'] == 1
    np.testing.assert_array_equal(weights, [0, 0])
    np.testing.assert_array_equal(assigned, power.assign(points, sites, weights))


@pytest.mark.parametrize(('points', 'sites', 'target'), [
    ([], [0, 3], [2, 2]), ([0, np.nan, 2, 3], [0, 3], [2, 2]),
    ([0, 1, 2, 3], [0, 0], [2, 2]), ([0, 1, 2, 3], [0, 3], [0, 4]),
    ([0, 1, 2, 3], [0, 3], [2, 3]),
])
def test_invalid_solver_inputs(points, sites, target):
    with pytest.raises(ValueError):
        power.solve_weights(line(points), line(sites), target, 0.125)


def test_one_weight_update():
    points, sites, target = line([0, 1, 2, 3]), line([0, 3]), np.array([3, 1])
    weights, assigned, state = power.solve_weights(points, sites, target, 0.125, max_iter=2)
    radii = (3 * target * 0.125 / (4 * np.pi)) ** (1 / 3)
    expected = 0.5 * 0.125 * sum(1 / radii) / (4 * np.pi)
    np.testing.assert_allclose(weights, [expected, -expected], atol=1e-12, rtol=0)
    assert state['iterations'] == 2
    np.testing.assert_array_equal(assigned, power.assign(points, sites, weights))


def test_common_labels_share_one_domain_and_truth_for_all_conditions():
    labels = np.zeros((12, 2, 2), dtype=int)
    labels[[0, 1, 4, 6, 8], 0, 0] = [1, 2, 3, 4, 5]
    names = {1: 'a', 2: 'b', 4: 'd', 5: 'e'}
    centers = {'a': [[0, 0, 0]], 'd': [[1.5, 0, 0]], 'e': [[2, 0, 0]]}
    nuclei = {k: v for k, v in centers.items() if k != 'a'}
    common, exclusions = power.common_labels(labels, names, nuclei, centers)
    assert common == [4, 5]
    assert {k: v['labels'] for k, v in exclusions.items()} == {
        'absent_after_stride': [2], 'missing_name': [3],
        'invalid_nucleus': [1], 'invalid_centroid': [],
    }
    assert exclusions['invalid_nucleus']['foreground_fraction'] == 0.2
    true, points, target = power.shared_domain(labels, common, np.eye(3), np.zeros(3))
    np.testing.assert_array_equal(points, [[1.5, 0, 0], [2, 0, 0]])
    truth = power.contact_areas(true, 0.25)
    assert truth == {(4, 5): 0.25}
    for source in (nuclei, centers):
        sites = [source[names[label]][0] for label in common]
        for assigned in (power.assign(points, sites, [0, 0]), power.solve_weights(points, sites, target, .125)[1]):
            pred = np.zeros_like(true)
            pred[true > 0] = np.asarray(common)[assigned]
            assert power.contact_areas(pred, 0.25) == truth
            np.testing.assert_array_equal(pred > 0, true > 0)


def test_site_index_inverts_transform_and_rounds_ties_down():
    rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    origin = np.array([8, 5, 2])
    to_body = lambda q: (np.asarray(q) * .5 - origin) @ rotation.T
    for q, expected in [
        ([2, 1, 3], (2, 1, 3)), ([2.5, 1, 3], (2, 1, 3)),
        ([-.1, 1, 3], None), ([5, 1, 3], None),
    ]:
        assert power.site_index(to_body(q), rotation, origin, (5, 5, 5)) == expected


def test_contacts_count_faces_not_edges_or_background():
    labeled = np.ones((2, 3, 4), dtype=int) * 9
    labeled[1] = 2
    assert power.contact_areas(labeled, .25) == {(2, 9): 3}
    assert power.contact_areas(np.array([[[1], [0]], [[1], [2]], [[2], [2]]]), .25) == {(1, 2): .5}


def test_contact_across_empty_layer():
    assert power.contact_areas(np.array([1, 0, 2]).reshape(-1, 1, 1), 0.25) == {}


def test_cell_metrics_and_empty_sites():
    true = np.array([1, 1, 2]).reshape(-1, 1, 1)
    np.testing.assert_array_equal(power.cell_metrics(true, true, [1, 2], [(0, 0, 0), (2, 0, 0)]).dice, [1, 1])
    metrics = power.cell_metrics(true, np.roll(true, 1, axis=0) * [ [[1]], [[1]], [[0]] ], [1, 2, 3], [None, (2, 0, 0), None])
    assert metrics.iloc[1].dice == 0 and not metrics.iloc[1]['empty']
    assert metrics.iloc[2]['empty'] and metrics.iloc[0].site_outside


def test_contact_threshold_and_zero_denominators():
    actual = power.contact_metrics({(1, 2): 1, (2, 3): 4}, {(1, 2): 1, (1, 3): 3, (2, 3): .5}, 1)
    assert (actual['precision'], actual['recall'], actual['f1']) == (.5, .5, .5)
    assert actual['area_total_abs_rel_err'] == pytest.approx(6.5 / 5)
    assert np.isnan(actual['spearman'])
    assert power.contact_metrics({(1, 2): 1}, {}, 1)['f1'] == 0
    assert all(np.isnan(power.contact_metrics({}, {}, 1)[key]) for key in ('precision', 'recall', 'f1'))


def paired_fixture(values, invalid=None):
    frame_keys = dict(embryo='Example', frame=17)
    cells = pd.DataFrame([dict(**frame_keys, condition=c, label=i, dice=d) for c, ds in values.items() for i, d in enumerate(ds, 1)])
    frames = pd.DataFrame([dict(**frame_keys, condition=c, converged=c != invalid, f1=np.mean(ds)) for c, ds in values.items()])
    return cells, frames


CONDITIONS = ('nuc_vor', 'nuc_pow', 'cen_vor', 'cen_pow')
COMPARISONS = ('X', 'Y', 'Z', 'W', 'D')


def test_paired_differences_relabeling_symmetry():
    values = dict(zip(CONDITIONS, [[.1], [.2], [.4], [.8]], strict=True))
    expected = [.1, .4, .6, .3, .3]
    cells, frames = paired_fixture(values)
    result = power.paired_differences(cells, frames).iloc[0]
    for metric in ('dice', 'f1'):
        np.testing.assert_allclose([result[f'{metric}_{c}'] for c in COMPARISONS], expected)
    swapped = dict(zip(CONDITIONS, [values[c] for c in ('nuc_pow', 'nuc_vor', 'cen_pow', 'cen_vor')], strict=True))
    result = power.paired_differences(*paired_fixture(swapped)).iloc[0]
    np.testing.assert_allclose([result[f'dice_{c}'] for c in COMPARISONS], [-.1, -.4, .3, .6, -.3])


def test_paired_difference_in_differences_precedes_median():
    values = dict(zip(CONDITIONS, [[0, 0, 0], [0, 0, 0], [0, .3, .3], [0, 0, .4]], strict=True))
    result = power.paired_differences(*paired_fixture(values)).iloc[0]
    assert result.dice_D == 0


def test_nonconvergence_invalidates_only_involved_contrasts():
    values = dict(zip(CONDITIONS, [[.1], [.2], [.4], [.8]], strict=True))
    result = power.paired_differences(*paired_fixture(values, invalid='nuc_pow')).iloc[0]
    for metric in ('dice', 'f1'):
        assert all(np.isnan(result[f'{metric}_{c}']) for c in 'XZD')
        assert [result[f'{metric}_{c}'] for c in 'YW'] == pytest.approx([.4, .3])


def test_envelope_uses_original_sampled_foreground_before_exclusions():
    labels = np.zeros((5, 5, 5), dtype=int)
    labels[0, 0, 0], labels[4, 4, 4] = 1, 2
    sites = {'a': [[0, 0, 0]], 'b': [[2, 2, 2]]}
    envelope = dict(center_body_um=[0, 0, 0], axes_body=np.eye(3), semi_axes_um=[.6]*3)
    results = []
    for names in ({1: 'a', 2: 'b'}, {1: 'a'}):
        shared, _ = power.common_labels(labels, names, sites, sites)
        assert len(shared) == len(names)
        results.append(power.envelope_fractions(labels[::2, ::2, ::2], np.eye(3), np.zeros(3), envelope))
    assert results[0] == results[1] == {'void_frac_ellipsoid': .75, 'fg_outside_ellipsoid_frac': .5}
