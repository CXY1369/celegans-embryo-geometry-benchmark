import importlib
import struct

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def glb():
    return importlib.import_module('embryo4d.viz.glb')


def read_accessor(document, data, index, dtype, lanes):
    accessor = document['accessors'][index]
    view = document['bufferViews'][accessor['bufferView']]
    assert view.get('byteOffset', 0) % 4 == 0
    return np.frombuffer(data, dtype, accessor['count'] * lanes,
                         view.get('byteOffset', 0) + accessor.get('byteOffset', 0)).reshape(-1, lanes)


def volume_sign(vertices, triangles):
    v = vertices[triangles] - vertices.mean(axis=0)
    return np.sign(np.einsum('ij,ij->i', v[:, 0], np.cross(v[:, 1], v[:, 2])).sum())


def test_end_to_end_handedness(glb, tmp_path):
    meshes = importlib.import_module('embryo4d.viz.meshes')
    ijk = np.array([[1., 2, 3], [8, 4, 1], [2, 8, 5], [4, 1, 14]])
    rotation = np.array([[.8, -.48, .36], [.6, .64, -.48], [0, .6, .8]])
    origin = np.array([1.25, -2.5, 3.75])
    body = meshes.voxel_to_body(ijk, .25, rotation, origin)
    expected_body = np.array([rotation @ (point / 4 - origin) for point in ijk])
    expected = np.column_stack((expected_body[:, 0], expected_body[:, 2], -expected_body[:, 1]))
    triangles = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]], dtype=np.uint32)
    path = tmp_path / 'mesh.glb'
    glb.write_glb(path, [dict(label=1, name='ABa', n_voxels=50, step=1, vertices=body, faces=triangles)], extras={})
    doc, binary = glb.read_glb(path)
    primitive = doc['meshes'][0]['primitives'][0]
    vertices = read_accessor(doc, binary, primitive['attributes']['POSITION'], '<f4', 3)
    index_type = doc['accessors'][primitive['indices']]['componentType']
    faces = read_accessor(doc, binary, primitive['indices'], {5123: '<u2', 5125: '<u4'}[index_type], 1).reshape(-1, 3)
    np.testing.assert_allclose(vertices, expected, atol=1e-4)
    assert volume_sign(vertices, faces) == volume_sign(body, triangles) != 0


def test_scene_axes(glb):
    assert np.linalg.det(glb.SCENE_FROM_BODY) == pytest.approx(1)
    np.testing.assert_array_equal(glb.to_scene([1, 2, 3]), [1, 3, -2])


def test_glb_roundtrip(glb, tmp_path):
    path = tmp_path / 'mesh.glb'
    points = [[0, 0, 0], [3, 2, 1], [.25, 1., 2], [.25, 1., .5]]
    meshes = [dict(label=i, name=name, n_voxels=8, step=2, vertices=points, faces=[[0, 1, 3]])
              for i, name in [(1, 'ABa'), (5, None)]]
    byte_count = glb.write_glb(path, meshes, extras={'frame': 2})
    assert struct.unpack('<4sII', path.read_bytes()[:12]) == (b'glTF', 2, byte_count)
    assert byte_count == path.stat().st_size and byte_count % 4 == 0
    doc, binary = glb.read_glb(path)
    assert doc['asset']['extras'] == {'units': 'um', 'axes': 'x=+AP, y=+DV, z=-LR', 'frame': 2}
    assert doc['scenes'] == [{'nodes': [0, 1]}]
    assert [n['name'] for n in doc['nodes']] == ['ABa', 'unnamed_5']
    assert [n['extras'] for n in doc['nodes']] == [dict(label=i, n_voxels=8, step=2) for i in (1, 5)]
    for mesh in doc['meshes']:
        primitive = mesh['primitives'][0]
        idx = primitive['attributes']['POSITION']
        assert set(primitive['attributes']) == {'POSITION'}
        pos, indices = doc['accessors'][idx], doc['accessors'][primitive['indices']]
        assert (pos['componentType'], pos['count'], pos['min'], pos['max']) == (5126, 4, [0, 0, -2], [3, 2, 0])
        assert (indices['componentType'], indices['count']) == (5123, 3)
        np.testing.assert_array_equal(read_accessor(doc, binary, idx, '<f4', 3), glb.to_scene(points))
        np.testing.assert_array_equal(
            read_accessor(doc, binary, primitive['indices'], '<u2', 1).ravel(), [0, 1, 3])
        view = doc['bufferViews'][indices['bufferView']]
        end = view['byteOffset'] + view['byteLength']
        assert view['byteLength'] == 6 and binary[end:end+2] == bytes(2)


@pytest.mark.parametrize(('n', 'component', 'dtype'), [
    (65_535, 5123, '<u2'),
    (65_536, 5125, '<u4'),
    (70_000, 5125, '<u4'),
])
def test_index_width_uses_vertex_count(glb, tmp_path, n, component, dtype):
    path = tmp_path / 'large.glb'
    faces = [[1, 2, 3], [1, n-1, 3]]
    glb.write_glb(path, [dict(label=2, name='wide', n_voxels=1, step=1,
                              vertices=np.zeros((n, 3)), faces=faces)], extras={})
    doc, binary = glb.read_glb(path)
    idx = doc['meshes'][0]['primitives'][0]['indices']
    assert doc['accessors'][idx]['componentType'] == component
    np.testing.assert_array_equal(read_accessor(doc, binary, idx, dtype, 1).reshape(-1, 3), faces)


def test_index_group_from_cells_and_dictionary():
    builder = importlib.import_module('scripts.build_viewer_data')
    names = ['ABal', 'AB', 'EMS', 'P2', 'Z2', 'outside']
    cells = pd.DataFrame({'cell': names, 'founder': ['AB', 'AB', '', None, 'P4', 'AB'],
                          'mother': ['ABa', '', 'P1', 'P1', 'P4', 'AB'],
                          'birth_frame': [1]*6, 'end_frame': [5]*6})
    assert {name: row['group'] for name, row in builder.cell_index(cells, set(names[:-1])).items()} == {
        'ABal': 'AB', 'AB': 'AB', 'EMS': 'early', 'P2': 'early', 'Z2': 'P4', 'outside': 'unnamed',
    }
