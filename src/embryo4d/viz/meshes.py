"""Closed, independently sampled label surfaces for display."""

import math

import numpy as np
from scipy.ndimage import find_objects
from skimage.measure import marching_cubes


def voxel_to_body(ijk, voxel_um, rotation, origin_um) -> np.ndarray:
    return (np.asarray(ijk) * voxel_um - origin_um) @ np.asarray(rotation).T


def cell_step(n_voxels: int) -> int:
    if n_voxels < 64:
        return 1
    radius = math.cbrt(3 * n_voxels / (4 * math.pi))
    return max(2, math.ceil(radius / 10))


def _triangle_edges(faces):
    edges = np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]), axis=0)
    edges.sort(axis=1)
    return edges


def _signed_six_volume(vertices, faces):
    a, b, c = (vertices[faces] - vertices.mean(axis=0)).transpose(1, 0, 2)
    return np.einsum('ij,ij->', a, np.cross(b, c))


def closed_oriented(vertices, faces):
    if not len(vertices) or not len(faces):
        return None
    edges = _triangle_edges(faces)
    _, frequency = np.unique(edges[:, 0].astype(np.int64) * len(vertices) + edges[:, 1], return_counts=True)
    if not np.all(frequency == 2):
        return None
    six_volume = _signed_six_volume(vertices, faces)
    if six_volume == 0:
        return None
    return faces[:, [0, 2, 1]] if six_volume < 0 else faces


def _label_mesh(label, mask, lo, step):
    hi = lo + np.array(mask.shape) - 1
    for stride in range(step, 0, -1):
        start = ((lo - stride - 1) // stride) * stride
        last = ((hi + stride + 1 + stride - 1) // stride) * stride
        padded = np.pad(mask, list(zip(lo - start, last - hi, strict=True)))
        try:
            vertices, faces, _, _ = marching_cubes(padded.astype(np.float32), level=.5, step_size=stride)
        except (ValueError, RuntimeError) as exc:
            if not any(phrase in str(exc).lower() for phrase in ('surface level', 'no surface')):
                raise
            continue
        vertices = vertices.astype(np.float64) + start
        faces = closed_oriented(vertices, faces)
        if faces is not None:
            return vertices, faces, stride
    raise ValueError(f'No closed nonzero-volume mesh for label {label}')


def cell_mesh(labels, label, step) -> tuple[np.ndarray, np.ndarray, int]:
    region = find_objects(np.equal(labels, label), max_label=1)[0]
    if region is None:
        raise ValueError(f'Label {label} is absent')
    return _label_mesh(label, labels[region] == label, np.array([axis.start for axis in region]), step)


def frame_meshes(labels, name_dict, voxel_um, rotation, origin_um, *, mesher=None) -> list[dict]:
    if mesher is None:
        mesher = _label_mesh
    meshes = []
    regions = find_objects(labels)
    bbox_labels = {i for i, region in enumerate(regions, 1) if region is not None}
    for label in sorted(bbox_labels):
        region = regions[label - 1]
        mask = labels[region] == label
        n_voxels = int(np.count_nonzero(mask))
        lo = np.array([axis.start for axis in region])
        vertices, faces, step = mesher(label, mask, lo, cell_step(n_voxels))
        meshes.append(dict(
            label=label, name=name_dict.get(label), n_voxels=n_voxels, step=step,
            vertices=voxel_to_body(vertices, voxel_um, rotation, origin_um).astype(np.float32),
            faces=faces.astype(np.uint32),
        ))
    if bbox_labels != {mesh['label'] for mesh in meshes}:
        raise ValueError('Exported labels differ from the positive SegCell labels')
    return meshes
