import importlib
from collections import Counter

import numpy as np
import pytest
from skimage.measure import marching_cubes


@pytest.fixture
def meshes():
    assert callable(marching_cubes)
    return importlib.import_module('embryo4d.viz.meshes')


def closed_positive(vertices, faces):
    edges = Counter(tuple(sorted((a, b))) for face in faces for a, b in zip(face, np.roll(face, 1)))
    assert edges and set(edges.values()) == {2}
    points = vertices[faces] - vertices.mean(axis=0)
    volume = np.einsum('ij,ij->i', points[:, 0], np.cross(points[:, 1], points[:, 2])).sum() / 6
    assert volume > 0
    return volume


@pytest.mark.parametrize(('n', 'expected'), [(1, 1), (63, 1), (64, 2), (33510, 2), (33511, 3),
                                             (113097, 3), (113098, 4)])
def test_display_step(meshes, n, expected):
    assert meshes.cell_step(n) == expected


def test_sphere_volume_and_radius(meshes):
    labels = np.linalg.norm(np.indices((45, 45, 45)) - 22, axis=0) <= 20
    vertices, faces, step = meshes.cell_mesh(labels, 1, 2)
    assert step == 2
    assert abs(closed_positive(vertices, faces) / labels.sum() - 1) < .05
    assert np.max(abs(np.linalg.norm(vertices - 22, axis=1) - 20)) <= 2


def test_single_voxels_translate_exactly(meshes):
    labels = np.zeros((9, 9, 9), dtype=np.int32)
    labels[3, 4, 4], labels[4, 4, 4] = 1, 2
    a, b = [meshes.cell_mesh(labels, i, 1) for i in (1, 2)]
    for vertices, faces, step in (a, b):
        assert step == 1
        closed_positive(vertices, faces)
    np.testing.assert_array_equal(a[0] + [1, 0, 0], b[0])


def test_odd_slice_retries_without_coarse_sampling(meshes):
    labels = np.zeros((18, 18, 8), dtype=np.int32)
    labels[2:14, 2:14, 3] = 7
    vertices, faces, step = meshes.cell_mesh(labels, 7, meshes.cell_step(144))
    assert step == 1
    closed_positive(vertices, faces)


def test_boundary_padding(meshes):
    labels = np.zeros((9, 8, 7), dtype=np.int32)
    labels[:3, 5:, 2:6] = 5
    vertices, faces, _ = meshes.cell_mesh(labels, 5, 1)
    np.testing.assert_array_equal(vertices.min(axis=0), [-.5, 4.5, 1.5])
    np.testing.assert_array_equal(vertices.max(axis=0), [2.5, 7.5, 5.5])
    closed_positive(vertices, faces)


def test_step_one_translation_and_asymmetric_axis_order(meshes):
    labels = np.zeros((24, 27, 29), dtype=np.int32)
    labels[2:10, 4:7, 9:15] = 1
    labels[2:6, 4:15, 9:12] = 1
    a, _, _ = meshes.cell_mesh(labels, 1, 1)
    b, _, _ = meshes.cell_mesh(np.roll(labels, 1, axis=0), 1, 1)
    np.testing.assert_array_equal(a + [1, 0, 0], b)
    np.testing.assert_array_equal(a.min(axis=0), [1.5, 3.5, 8.5])
    np.testing.assert_array_equal(a.max(axis=0), [9.5, 14.5, 14.5])


def test_step_two_keeps_global_phase(meshes):
    labels = np.zeros((40, 40, 40), dtype=np.int32)
    labels[2:22, 4:18, 8:18] = 4
    moved = np.roll(labels, [6, 4, 2], axis=[0, 1, 2])
    a, b = [meshes.cell_mesh(field, 4, 2) for field in (labels, moved)]
    for vertices, faces, step in (a, b):
        assert step == 2
        np.testing.assert_array_equal(vertices, np.rint(vertices))
        closed_positive(vertices, faces)
    np.testing.assert_array_equal(a[0] + [6, 4, 2], b[0])


def test_frame_exports_all_labels_and_propagates_failure(meshes, monkeypatch):
    labels = np.zeros((12, 12, 12), dtype=np.int32)
    labels[1, 1, 1], labels[1, 5, 1], labels[1, 1, 5] = 7, 8, 603
    args = (labels, {7: 'a', 8: 'b'}, .25, np.eye(3), np.zeros(3))
    result = meshes.frame_meshes(*args)
    assert [(m['label'], m['name'], m['n_voxels']) for m in result] == [(7, 'a', 1), (8, 'b', 1), (603, None, 1)]
    extraction = meshes._label_mesh

    def fail_one(label, mask, lo, step):
        if label == 8:
            raise ValueError('failed label 8')
        return extraction(label, mask, lo, step)

    monkeypatch.setattr(meshes, '_label_mesh', fail_one)
    with pytest.raises(ValueError, match='8'):
        meshes.frame_meshes(*args)
