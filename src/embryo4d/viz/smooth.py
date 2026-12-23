"""Display meshes and comparison metrics in global voxel coordinates."""

import math

import numpy as np
from scipy import sparse
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates
from skimage.measure import marching_cubes

from .meshes import _label_mesh, _signed_six_volume, _triangle_edges, closed_oriented

SURFACE_PARAMS = {
    'K1': dict(step='raw', iterations=10, lam=.5, mu=-.53),
    'K2': dict(step=1, sigma_vox=1, level=.5),
    'K3': dict(step=1, iterations=30, lam=.5, mu=-.53),
}


def taubin(vertices, faces, iterations, lam=.5, mu=-.53) -> np.ndarray:
    points = np.array(vertices, dtype=np.float64, copy=True)
    if not iterations:
        return points
    a, b = _triangle_edges(faces).T
    adjacency = sparse.csr_matrix((np.ones(2 * len(a)), (np.r_[a, b], np.r_[b, a])),
                                  shape=(len(points), len(points)))
    adjacency.data.fill(1)
    degree = np.asarray(adjacency.sum(axis=1)).ravel()
    inverse = np.divide(1, degree, out=np.zeros_like(degree), where=degree != 0)
    # Isolated vertices have no neighbors and remain at their original positions.
    weights = sparse.diags(inverse) @ adjacency + sparse.diags((degree == 0).astype(float))
    for _ in range(iterations):
        points += lam * (weights @ points - points)
        points += mu * (weights @ points - points)
    return points


def gaussian_mesh(mask, lo, sigma_vox):
    pad = math.ceil(4 * sigma_vox) + 2
    field = gaussian_filter(np.pad(mask, pad).astype(np.float32), sigma_vox, mode='constant')
    if field.max() <= .5:
        return None
    vertices, faces, _, _ = marching_cubes(field, level=.5, step_size=1)
    vertices = vertices.astype(np.float64) - pad + lo
    faces = closed_oriented(vertices, faces)
    return (vertices, faces) if faces is not None else None


def _nondegenerate(vertices, faces):
    if not np.isfinite(vertices).all():
        return False
    a, b, c = vertices[faces].transpose(1, 0, 2)
    return np.any(np.cross(b - a, c - a) != 0, axis=1).all()


def smooth_label_mesh(surface, label, mask, lo, raw_step):
    params = SURFACE_PARAMS[surface]
    if surface == 'K2':
        gaussian = gaussian_mesh(mask, lo, params['sigma_vox'])
        if gaussian is not None and _nondegenerate(*gaussian):
            return (*gaussian, params['step'], False)
        vertices, faces, step = _label_mesh(label, mask, lo, raw_step)
        fallback_raw = True
    else:
        step = raw_step if surface == 'K1' else params['step']
        vertices, faces, step = _label_mesh(label, mask, lo, step)
        vertices = taubin(vertices, faces, params['iterations'], params['lam'], params['mu'])
        faces = closed_oriented(vertices, faces)
        fallback_raw = False
    if faces is None or not _nondegenerate(vertices, faces):
        raise ValueError(f'Invalid {surface} mesh for label {label}')
    return vertices, faces, step, fallback_raw


def _sample_signed(sd, coords):
    if (not np.isfinite(coords).all() or np.any(np.floor(coords) < 0)
            or np.any(np.ceil(coords) >= np.asarray(sd.shape))):
        raise ValueError('Signed-distance interpolation neighbors are outside grid bounds')
    return map_coordinates(sd, coords.T, order=1, mode='constant', cval=np.nan, prefilter=False)


def fold_angles(vertices, faces):
    edges = _triangle_edges(faces)
    order = np.lexsort((edges[:, 1], edges[:, 0]))
    pairs = order.reshape(-1, 2) % len(faces)  # Each undirected edge has exactly two faces.
    a, b, c = vertices[faces].transpose(1, 0, 2)
    normals = np.cross(b - a, c - a)
    lengths = np.linalg.norm(normals, axis=1)
    # A zero-area raw face has no normal. Candidate faces are checked separately.
    pairs = pairs[np.all(lengths[pairs] > 0, axis=1)]
    unit = np.divide(normals, lengths[:, None], out=np.zeros_like(normals), where=lengths[:, None] > 0)
    dot = np.einsum('ij,ij->i', unit[pairs[:, 0]], unit[pairs[:, 1]])
    return np.rad2deg(np.arccos(np.clip(dot, -1, 1)))


def surface_deviation(mask, lo, vertices, faces, *, voxel_um) -> dict:
    local = vertices - lo
    before = np.maximum(0, -np.floor(local.min(axis=0)).astype(int)) + 1
    after = np.maximum(0, np.ceil(local.max(axis=0)).astype(int) - (np.array(mask.shape) - 1)) + 1
    padded = np.pad(mask, list(zip(before, after, strict=True)))
    signed = distance_transform_edt(~padded) - distance_transform_edt(padded)
    deviation = np.maximum(np.abs(_sample_signed(signed, local + before)) - .5, 0) * voxel_um
    p50, p95 = np.percentile(deviation, [50, 95])
    folds = fold_angles(vertices, faces)
    return dict(volume_ratio=float(_signed_six_volume(vertices, faces) / (6 * np.count_nonzero(mask))),
                dev_p50_um=float(p50), dev_p95_um=float(p95), dev_max_um=float(deviation.max()),
                n_faces=len(faces), fold_p95_deg=float(np.percentile(folds, 95)))


def _projected_edge(a, b, points):
    # Evaluate each edge from the same endpoint in either face. The reversed
    # edge gets the exact opposite sign, including on shared projected edges.
    forward = (a[:, 0] < b[:, 0]) | ((a[:, 0] == b[:, 0]) & (a[:, 1] < b[:, 1]))
    start = np.where(forward[:, None], a, b)
    end = np.where(forward[:, None], b, a)
    delta = end - start
    offset = points - start
    side = delta[:, 0] * offset[:, 1] - delta[:, 1] * offset[:, 0]
    return np.where(forward, side, -side), forward


def _ray_parity(mesh, start, stop):
    vertices, faces = mesh
    nx, ny, nz = stop - start
    events = np.zeros((ny, nz, nx + 1), dtype=np.uint8)
    for chunk in range(0, len(faces), 4096):
        triangles = vertices[faces[chunk:chunk + 4096]]
        yz = triangles[:, :, 1:]
        first = np.maximum(start[1:], np.ceil(2 * yz.min(axis=1) - .5)).astype(int)
        last = np.minimum(stop[1:], np.floor(2 * yz.max(axis=1) - .5) + 1).astype(int)
        counts = np.maximum(last - first, 0)
        a, b, c = yz.transpose(1, 0, 2)
        area, _ = _projected_edge(a, b, c)
        keep = (area != 0) & (counts > 0).all(axis=1)
        triangles, first, counts, area = (array[keep] for array in (triangles, first, counts, area))
        triangles[area < 0] = triangles[area < 0][:, [0, 2, 1]]
        sizes = counts.prod(axis=1)
        face = np.repeat(np.arange(len(sizes)), sizes)
        local = np.arange(len(face)) - np.repeat(np.cumsum(sizes) - sizes, sizes)
        count_z = counts[face, 1]
        grid = first[face] + np.column_stack((local // count_z, local % count_z))
        points = .25 + .5 * grid
        tri = triangles[face]
        a, b, c = tri[:, :, 1:].transpose(1, 0, 2)
        weights = []
        inside = np.ones(len(face), dtype=bool)
        for u, v in ((b, c), (c, a), (a, b)):
            side, inclusive = _projected_edge(u, v, points)
            inside &= (side > 0) | ((side == 0) & inclusive)
            weights.append(side)
        w = np.array(weights).T[inside]
        hits = (w * tri[inside, :, 0]).sum(axis=1) / w.sum(axis=1)
        # Along +x, only intersection points strictly ahead of a center count.
        # Snap roundoff at an exact center before applying the strict boundary.
        k = 2 * hits - .5
        tolerance = 8 * np.finfo(float).eps * np.maximum(1, np.abs(k))
        cutoff = np.clip(np.ceil(k - tolerance).astype(int) - start[0], 0, nx)
        y, z = (grid[inside] - start[1:]).T
        np.add.at(events, (y, z, cutoff), 1)
    # Counts wrapping modulo 256 leave parity unchanged.
    return np.cumsum(events[:, :, :0:-1], axis=2, dtype=np.uint8) & 1


def pair_overlap(mesh_a, mesh_b, *, voxel_um) -> float:
    """Sample intersection volume on the global half-voxel lattice."""
    a, b = mesh_a[0], mesh_b[0]
    lo = np.maximum(a.min(axis=0), b.min(axis=0))
    hi = np.minimum(a.max(axis=0), b.max(axis=0))
    start = np.ceil(2 * lo - .5).astype(int)
    stop = np.floor(2 * hi - .5).astype(int) + 1
    if np.any(hi <= lo) or np.any(stop <= start):
        return 0.
    both = _ray_parity(mesh_a, start, stop) & _ray_parity(mesh_b, start, stop)
    return np.count_nonzero(both) * (.5 * voxel_um) ** 3
