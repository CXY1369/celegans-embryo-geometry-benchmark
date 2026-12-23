import hashlib
import importlib.util
from pathlib import Path
import sys

import numpy as np
import pytest
from scipy.spatial import ConvexHull
from skimage.measure import marching_cubes

from embryo4d.viz.glb import write_glb
from embryo4d.viz.meshes import closed_oriented, frame_meshes
from embryo4d.viz.smooth import (
    _sample_signed, fold_angles, gaussian_mesh, pair_overlap, smooth_label_mesh, surface_deviation, taubin,
)


def volume(vertices, faces):
    a, b, c = (vertices[faces] - vertices.mean(axis=0)).transpose(1, 0, 2)
    return np.einsum('ij,ij->', a, np.cross(b, c)) / 6


def icosphere(subdivisions):
    phi = (1 + np.sqrt(5)) / 2
    vertices = np.array([(0, a, b) for a in (-1, 1) for b in (-phi, phi)])
    vertices = np.concatenate([np.roll(vertices, i, axis=1) for i in range(3)])
    vertices /= np.linalg.norm(vertices, axis=1, keepdims=True)
    for _ in range(subdivisions):
        faces = ConvexHull(vertices).simplices
        edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
        edges = np.unique(np.sort(edges, axis=1), axis=0)
        midpoint = vertices[edges].mean(axis=1)
        midpoint /= np.linalg.norm(midpoint, axis=1, keepdims=True)
        vertices = np.concatenate([vertices, midpoint])
    faces = ConvexHull(vertices).simplices.copy()
    a, b, c = vertices[faces].transpose(1, 0, 2)
    inward = np.einsum('ij,ij->i', a, np.cross(b - a, c - a)) < 0
    faces[inward] = faces[inward][:, [0, 2, 1]]
    return vertices, faces


def test_taubin_volume_and_inputs():
    vertices, faces = icosphere(4)
    assert len(vertices) == 2562
    original_vertices, original_faces = vertices.copy(), faces.copy()
    untouched = taubin(vertices, faces, 0)
    np.testing.assert_array_equal(untouched, vertices)
    smoothed = taubin(vertices, faces, 30)
    assert abs(volume(smoothed, faces) / volume(vertices, faces) - 1) < .01
    assert not np.shares_memory(untouched, vertices)
    assert not np.shares_memory(smoothed, vertices)
    np.testing.assert_array_equal(vertices, original_vertices)
    np.testing.assert_array_equal(faces, original_faces)


def test_taubin_coefficients_on_tetrahedron():
    vertices = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]])
    faces = ConvexHull(vertices).simplices
    np.testing.assert_allclose(taubin(vertices, faces, 1), vertices * (128 / 225))


def test_taubin_reduces_noisy_sphere_radius_cv_and_fold_median():
    vertices, faces = icosphere(3)
    assert len(vertices) == 642
    vertices += np.random.default_rng(0).normal(0, .01, vertices.shape)
    smoothed = taubin(vertices, faces, 30)
    before, after = (np.linalg.norm(points, axis=1) for points in (vertices, smoothed))
    assert after.std() / after.mean() < before.std() / before.mean()
    assert np.median(fold_angles(smoothed, faces)) < np.median(fold_angles(vertices, faces))


def test_gaussian_sphere_returns_positive_faces():
    mask = ((np.indices((37,) * 3) - 18) ** 2).sum(axis=0) <= 12 ** 2
    assert mask.sum() == 7153
    vertices, faces = gaussian_mesh(mask, np.zeros(3, dtype=int), 1)
    assert .970 <= volume(vertices, faces) / mask.sum() <= .981
    # Independently check the winding produced by marching cubes on the same field.
    from scipy.ndimage import gaussian_filter

    values = gaussian_filter(np.pad(mask, 6).astype(np.float32), 1, mode='constant')
    v_mc, f_mc, _, _ = marching_cubes(values, .5)
    assert volume(v_mc, f_mc) < 0


def test_gaussian_separated_slabs():
    mask = np.ones((10, 40, 40), dtype=bool)
    distances = []
    for start, extreme in ((0, np.max), (11, np.min)):
        vertices, _ = gaussian_mesh(mask, np.array([start, 0, 0]), 1)
        center = np.all((vertices[:, 1:] >= 8) & (vertices[:, 1:] <= 31), axis=1)
        distances.append(extreme(vertices[center, 0]))
    assert distances == pytest.approx([9.5, 10.5], abs=1e-3)
    assert distances[0] < 10 < distances[1]


def test_gaussian_single_voxel_has_no_half_level():
    assert gaussian_mesh(np.ones((1, 1, 1), dtype=bool), np.zeros(3, dtype=int), 1) is None


def test_k2_preserves_single_voxel_label_with_raw_fallback():
    mask = np.ones((1, 1, 1), dtype=bool)
    lo = np.array([21, 34, 80])
    vertices, faces, stride, fallback = smooth_label_mesh('K2', 42, mask, lo, 1)
    assert (len(vertices), len(faces), stride, fallback) == (6, 8, 1, True)
    np.testing.assert_array_equal(vertices.mean(axis=0), lo)


def test_k3_fails_at_step_one_with_label(monkeypatch):
    def fail(label, mask, lo, step):
        assert step == 1
        raise ValueError(f'No closed mesh for label {label}')

    monkeypatch.setattr('embryo4d.viz.smooth._label_mesh', fail)
    with pytest.raises(ValueError, match='label 42'):
        smooth_label_mesh('K3', 42, np.ones((1, 1, 1), dtype=bool), np.zeros(3, dtype=int), 4)


def test_surface_deviation_and_strict_sampling_bounds():
    mask = np.pad(np.ones((8, 8, 8), dtype=bool), 4)
    lo = np.array([21, 34, 80])
    vertices, faces, _, _ = marching_cubes(mask, .5)
    vertices = vertices.astype(float) + lo
    faces = closed_oriented(vertices, faces)
    exact = surface_deviation(mask, lo, vertices, faces, voxel_um=.25)
    assert exact['dev_max_um'] == 0
    assert .975 <= exact['volume_ratio'] <= .981
    shifted = surface_deviation(mask, lo, vertices + [1, 0, 0], faces, voxel_um=.25)
    assert shifted['dev_max_um'] == pytest.approx(.25, abs=1e-6)
    with pytest.raises(ValueError, match='bounds'):
        _sample_signed(np.zeros((3, 3, 3)), np.array([[1., 1., 2.01]]))


def test_pair_overlap_with_shared_diagonals_and_disjoint_boxes():
    vertices = np.array([[x, y, z] for x in (0, 8) for y in (0, 8) for z in (0, 8)])
    faces = ConvexHull(vertices).simplices
    cube = vertices, faces
    assert pair_overlap(cube, (vertices + [6, 0, 0], faces), voxel_um=.25) == pytest.approx(2, abs=1e-9)
    assert pair_overlap(cube, (vertices + [9, 0, 0], faces), voxel_um=.25) == 0


def test_pair_overlap_tangent_rays_do_not_toggle_inside():
    # The four extreme y-z lattice points hit just one vertex each. Only
    # the middle ray crosses the interior of this octahedron.
    axes = np.diag([.35, .5, .5])
    vertices = .75 + np.concatenate([axes, -axes])
    faces = ConvexHull(vertices).simplices
    mesh = vertices, faces
    assert pair_overlap(mesh, mesh, voxel_um=2) == 1


def test_raw_single_voxel_vertices_faces_and_glb_unchanged(tmp_path):
    labels = np.zeros((5, 5, 5), dtype=np.int32)
    labels[2, 2, 2] = 1
    meshes = frame_meshes(labels, {1: 'a'}, .25, np.eye(3), np.zeros(3))
    assert len(meshes) == 1
    np.testing.assert_array_equal(meshes[0]['vertices'], [
        [.375, .5, .5], [.5, .5, .375], [.5, .375, .5], [.5, .5, .625], [.5, .625, .5], [.625, .5, .5],
    ])
    np.testing.assert_array_equal(meshes[0]['faces'], [
        [2, 0, 1], [0, 2, 3], [1, 0, 4], [0, 3, 4], [5, 2, 1], [3, 2, 5], [5, 1, 4], [4, 3, 5],
    ])
    path = tmp_path / 'frame_026.glb'
    assert write_glb(path, meshes, extras={'embryo': 'Sample04', 'frame': 26}) == 800
    assert hashlib.sha256(path.read_bytes()).hexdigest() == '47c7f2dbd9f686403d41eb5eb784c9d70eac56f5d8e14907ff14a2c5fbbadca5'


@pytest.fixture
def viewer_builder():
    script = Path(__file__).resolve().parents[1] / 'scripts/build_viewer_data.py'
    spec = importlib.util.spec_from_file_location('build_viewer_data', script)
    builder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)
    return builder


@pytest.mark.parametrize(('surface', 'options', 'suffix'), [
    ('K1', ['--frames', '26'], 'K1'),
    ('K3', ['--frames', 'all', '--publish'], 'smooth'),
])
def test_candidate_cli_rejects_baseline_link_before_reading_inputs(
        tmp_path, monkeypatch, capsys, viewer_builder, surface, options, suffix):
    monkeypatch.chdir(tmp_path)
    baseline = tmp_path / 'viewer/data/Sample04'
    baseline.mkdir(parents=True)
    sentinel = baseline / 'frame_026.glb'
    sentinel.write_bytes(b'baseline sentinel')
    candidate = baseline.with_name('Sample04_' + suffix)
    candidate.symlink_to(baseline, target_is_directory=True)
    monkeypatch.setattr(viewer_builder, 'load_config', lambda: pytest.fail('config read before path check'))
    monkeypatch.setattr(sys, 'argv', ['build_viewer_data.py', '--embryo', 'Sample04',
                                      '--surface', surface, '--force', *options])
    with pytest.raises(SystemExit) as exc:
        viewer_builder.main()
    assert exc.value.code == 2
    assert 'unsafe candidate output path' in capsys.readouterr().err.lower()
    assert sentinel.read_bytes() == b'baseline sentinel'
    assert set(baseline.iterdir()) == {sentinel}


def test_k3_frame_failure_reports_label_and_writes_no_glb(tmp_path, monkeypatch, viewer_builder):
    labels = np.zeros((5, 5, 5), dtype=np.int32)
    labels[1, 1, 1], labels[3, 3, 3] = 7, 42
    original_mesher = viewer_builder.smooth_label_mesh

    def fail_second_label(surface, label, mask, lo, step):
        if label == 42:
            raise ValueError('No closed mesh at step 1')
        return original_mesher(surface, label, mask, lo, step)

    monkeypatch.setattr(viewer_builder, 'read_segcell_labels', lambda path: labels)
    monkeypatch.setattr(viewer_builder, 'smooth_label_mesh', fail_second_label)
    task = (100, None, tmp_path, {7: 'a', 42: 'b'}, .25, np.eye(3), np.zeros(3), 'K3', {})
    with pytest.raises(ValueError, match='Frame 100: K3 label 42'):
        viewer_builder._build_frame(task)
    assert not list(tmp_path.iterdir())
