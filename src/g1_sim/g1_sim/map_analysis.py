"""Geometric comparison of a cloud (in odom) to our known mapping scene.

These are descriptive measures, not SLAM accuracy or a completeness benchmark.
"""

import numpy as np

from .scene import MAPPING_BOXES


def cloud_xyz(message):
    """Decode PointCloud2 XYZ, preserving row padding and byte order."""
    width, height = int(message.width), int(message.height)
    point_step, row_step = int(message.point_step), int(message.row_step)
    if width <= 0 or height <= 0 or point_step <= 0 or row_step < width * point_step:
        raise ValueError('Empty or malformed PointCloud2 dimensions/strides')
    if len(message.data) < row_step * height:
        raise ValueError('Truncated PointCloud2 data')
    fields = {f.name: f for f in message.fields}
    values = []
    for name in ('x', 'y', 'z'):
        field = fields.get(name)
        if field is None or field.count != 1 or field.datatype not in (7, 8):
            raise ValueError(f'PointCloud2 {name} must be a scalar float32 or float64')
        dtype = np.dtype(('>' if message.is_bigendian else '<') + ('f4' if field.datatype == 7 else 'f8'))
        if field.offset < 0 or field.offset + dtype.itemsize > point_step:
            raise ValueError(f'PointCloud2 {name} offset is outside point_step')
        values.append(np.ndarray((height, width), dtype=dtype, buffer=message.data,
                                 offset=field.offset, strides=(row_step, point_step)).ravel())
    points = np.column_stack(values).astype(np.float64)
    return points[np.isfinite(points).all(axis=1)]


def transform_points(points, translation, quaternion):
    """Transform points using translation and quaternion x,y,z,w."""
    x, y, z, w = np.asarray(quaternion, dtype=float)
    norm = np.linalg.norm([x, y, z, w])
    if not np.isfinite(norm) or norm < 1e-12:
        raise ValueError('Invalid transform quaternion')
    x, y, z, w = np.array([x, y, z, w]) / norm
    rotation = np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w)],
        [2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w)],
        [2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)],
    ])
    translation = np.asarray(translation, dtype=float)
    if translation.shape != (3,) or not np.isfinite(translation).all():
        raise ValueError('Invalid transform translation')
    return np.asarray(points) @ rotation.T + translation


def distance_to_box_surface(points, center, half_size):
    """Euclidean distance to the surface, including for points inside a box."""
    delta = np.abs(points - np.asarray(center)) - np.asarray(half_size)
    outside = np.linalg.norm(np.maximum(delta, 0), axis=1)
    inside = -np.max(delta, axis=1)
    return np.where(np.all(delta <= 0, axis=1), inside, outside)


def analyze(points, tolerance=0.1, wall_cell=0.1):
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError('Expected an Nx3 array of points')
    points = points[np.isfinite(points).all(axis=1)]
    if not len(points):
        raise ValueError('Cloud has no finite XYZ points')
    if not np.isfinite(tolerance) or tolerance <= 0 or not np.isfinite(wall_cell) or wall_cell <= 0:
        raise ValueError('Tolerance and wall cell size must be positive')
    names = ['floor'] + [box[0] for box in MAPPING_BOXES]
    distances = np.column_stack([np.abs(points[:, 2])] + [
        distance_to_box_surface(points, center, half)
        for _, center, half, _ in MAPPING_BOXES
    ])
    closest = np.argmin(distances, axis=1)
    nearest = distances[np.arange(len(points)), closest]
    wall = next(box for box in MAPPING_BOXES if box[0] == 'mapping_wall')
    _, center, half, _ = wall
    front_x = center[0] - half[0]
    width, height = 2 * half[1], 2 * half[2]
    ny, nz = int(np.ceil(width / wall_cell)), int(np.ceil(height / wall_cell))
    wall_points = points[(np.abs(points[:, 0] - front_x) <= tolerance)
                         & (points[:, 1] >= center[1] - half[1])
                         & (points[:, 1] <= center[1] + half[1])
                         & (points[:, 2] >= center[2] - half[2])
                         & (points[:, 2] <= center[2] + half[2])]
    y = np.minimum(((wall_points[:, 1] - center[1] + half[1]) / wall_cell).astype(int), ny - 1)
    z = np.minimum(((wall_points[:, 2] - center[2] + half[2]) / wall_cell).astype(int), nz - 1)
    hits = len(np.unique(y * nz + z))
    return {
        'point_count': len(points),
        'median_m': float(np.median(nearest)),
        'p90_m': float(np.percentile(nearest, 90)),
        'within_tolerance_fraction': float(np.mean(nearest <= tolerance)),
        'nearest_counts': {name: int(np.sum(closest == i)) for i, name in enumerate(names)},
        'wall_front_x_m': front_x,
        'wall_hit_cells': hits,
        'wall_total_cells': ny * nz,
        'wall_hit_fraction': hits / (ny * nz),
    }
