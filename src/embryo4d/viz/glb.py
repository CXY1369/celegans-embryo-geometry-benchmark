"""A minimal glTF 2.0 binary writer for cell surfaces."""

import json
import struct
from pathlib import Path

import numpy as np

SCENE_FROM_BODY = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], dtype=float)
SCENE_AXES = 'x=+AP, y=+DV, z=-LR'


def to_scene(points_body) -> np.ndarray:
    return np.asarray(points_body) @ SCENE_FROM_BODY.T


def write_glb(path, meshes, *, extras) -> int:
    asset = {'version': '2.0', 'extras': {**extras, 'units': 'um', 'axes': SCENE_AXES}}
    document = dict(asset=asset, scene=0, scenes=[{'nodes': []}], nodes=[], meshes=[],
                    buffers=[], bufferViews=[], accessors=[])
    binary = bytearray()
    for mesh in meshes:
        vertices = np.asarray(to_scene(mesh['vertices']), dtype='<f4')
        index_dtype, index_component = ('<u2', 5123) if len(vertices) <= 65_535 else ('<u4', 5125)
        faces = np.asarray(mesh['faces'], dtype=index_dtype).reshape(-1)
        attrs = []
        for array, target, component, kind in [
            (vertices, 34962, 5126, 'VEC3'), (faces, 34963, index_component, 'SCALAR'),
        ]:
            index = len(document['accessors'])
            document['bufferViews'].append(dict(buffer=0, byteOffset=len(binary), byteLength=array.nbytes, target=target))
            accessor = dict(bufferView=index, componentType=component, count=len(array), type=kind)
            if kind == 'VEC3':
                accessor.update(min=array.min(axis=0).tolist(), max=array.max(axis=0).tolist())
            document['accessors'].append(accessor)
            binary.extend(array.tobytes())
            binary.extend(bytes(-array.nbytes % 4))
            attrs.append(index)
        index = len(document['meshes'])
        document['meshes'].append({'primitives': [{'attributes': {'POSITION': attrs[0]}, 'indices': attrs[1]}]})
        node_extras = {k: mesh[k] for k in ('label', 'n_voxels', 'step')}
        if mesh.get('fallback_raw'):
            node_extras['fallback_raw'] = True
        document['nodes'].append(dict(mesh=index, name=mesh['name'] or f"unnamed_{mesh['label']}",
                                      extras=node_extras))
        document['scenes'][0]['nodes'].append(index)
    if binary:
        document['buffers'].append({'byteLength': len(binary)})
    encoded = json.dumps(document, separators=(',', ':'), allow_nan=False).encode('utf-8')
    encoded += b' ' * (-len(encoded) % 4)
    length = 20 + len(encoded) + (8 + len(binary) if binary else 0)
    with Path(path).open('wb') as stream:
        stream.write(struct.pack('<4sIII4s', b'glTF', 2, length, len(encoded), b'JSON'))
        stream.write(encoded)
        if binary:
            stream.write(struct.pack('<I4s', len(binary), b'BIN\0'))
            stream.write(binary)
    return length


def read_glb(path) -> tuple[dict, bytes]:
    with Path(path).open('rb') as stream:
        raw = stream.read()
    magic, version, length, json_len, json_tag = struct.unpack_from('<4sIII4s', raw)
    if (magic, version, length, json_tag) != (b'glTF', 2, len(raw), b'JSON') or json_len % 4:
        raise ValueError('Invalid GLB header')
    end = 20 + json_len
    document = json.loads(raw[20:end])
    if end == length:
        return document, b''
    bin_len, tag = struct.unpack_from('<I4s', raw, end)
    if tag != b'BIN\0' or end + 8 + bin_len != length or bin_len % 4:
        raise ValueError('Invalid GLB binary chunk')
    return document, raw[end + 8:]
