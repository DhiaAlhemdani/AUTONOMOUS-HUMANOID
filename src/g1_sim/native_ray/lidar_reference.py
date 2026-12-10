"""Idealized instantaneous 3D multi-LiDAR using MuJoCo first-return raycasts.

No noise, divergence, reflectivity, motion distortion, or multi-return model.
"""

import math

import mujoco
import numpy as np

from .scene import MAPPING_BOXES


class MultiLidar:
    HORIZONTAL_SAMPLES = 180
    VERTICAL_CHANNELS = 16
    VERTICAL_MIN_DEG = -30.0
    VERTICAL_MAX_DEG = 30.0
    MIN_RANGE = 0.10
    MAX_RANGE = 10.0
    WALL_CELL = 0.10

    def __init__(self, simulation):
        self.sim = simulation
        self.model = simulation.model
        self.data = simulation.data
        self.ids = {}
        for side in ('left', 'right'):
            site = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, f'g1_lidar_{side}')
            if site < 0:
                raise ValueError(f'Model missing {side} LiDAR site')
            self.ids[side] = site
        self.base_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, 'pelvis')
        self.wall_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, 'mapping_wall')
        if self.base_id < 0 or self.wall_id < 0:
            raise ValueError('Mapping scene must include pelvis and mapping_wall')
        horizontal = np.linspace(-math.pi, math.pi, self.HORIZONTAL_SAMPLES, endpoint=False)
        vertical = np.deg2rad(np.linspace(self.VERTICAL_MIN_DEG, self.VERTICAL_MAX_DEG,
                                           self.VERTICAL_CHANNELS))
        az, el = np.meshgrid(horizontal, vertical)
        self.directions = np.stack((np.cos(el) * np.cos(az), np.cos(el) * np.sin(az),
                                    np.sin(el)), axis=-1).reshape(-1, 3)
        # Group 0 contains scene surfaces, group 2 G1 visual meshes. Group 3
        # duplicates them as coarse collision geoms and must not be raycast.
        self.geom_group = np.array([1, 0, 1, 0, 0, 0], dtype=np.uint8)
        # Keep self geometry as an occluder, but don't publish self-hits as obstacles.
        robot_bodies = set()
        for body in range(self.model.nbody):
            ancestor = body
            while ancestor > 0 and ancestor != self.base_id:
                ancestor = int(self.model.body_parentid[ancestor])
            if ancestor == self.base_id:
                robot_bodies.add(body)
        self.is_robot_geom = np.array([int(b) in robot_bodies for b in self.model.geom_bodyid])
        self.seen_wall_cells = {'left': set(), 'right': set()}
        self.scan_count = 0

    def sample(self):
        """Return synchronized local and base clouds, lidar poses, and coverage."""
        base_R = self.data.xmat[self.base_id].reshape(3, 3).copy()
        base_p = self.data.xpos[self.base_id].copy()
        result = {}
        counts = {}
        frame_cells = {}
        for side, site in self.ids.items():
            origin = self.data.site_xpos[site].copy()
            R = self.data.site_xmat[site].reshape(3, 3).copy()
            world_dirs = np.ascontiguousarray(self.directions @ R.T).reshape(-1)
            count = len(self.directions)
            ids = np.full(count, -1, dtype=np.int32)
            distances = np.empty(count, dtype=np.float64)
            # Experimental accuracy reference: one first-return ray at a time.
            directions = world_dirs.reshape(-1, 3)
            for i in range(count):
                distances[i] = mujoco.mj_ray(
                    self.model, self.data, origin, directions[i],
                    self.geom_group, 1, -1, ids[i:i+1])
            in_range = np.isfinite(distances) & (distances >= self.MIN_RANGE) & (distances <= self.MAX_RANGE) & (ids >= 0)
            self_hits = np.zeros(count, dtype=bool)
            self_hits[in_range] = self.is_robot_geom[ids[in_range]]
            valid = in_range & ~self_hits
            local_points = self.directions[valid] * distances[valid, None]
            world_points = origin + local_points @ R.T
            base_points = (world_points - base_p) @ base_R
            quat = np.empty(4, dtype=np.float64)
            mujoco.mju_mat2Quat(quat, np.ascontiguousarray(R).reshape(9))
            result[side] = {'points': local_points, 'base_points': base_points,
                            'pose': (origin, quat)}
            counts[side] = {'published_points': int(np.count_nonzero(valid)),
                            'self_blocked_rays': int(np.count_nonzero(self_hits))}
            frame_cells[side] = self._wall_cells(world_points, ids[valid])
            self.seen_wall_cells[side].update(frame_cells[side])
        self.scan_count += 1
        left, right = self.seen_wall_cells['left'], self.seen_wall_cells['right']
        result['combined'] = np.concatenate([result['left']['base_points'], result['right']['base_points']])
        result['coverage'] = {
            'scan_count': self.scan_count,
            'rays_per_lidar': len(self.directions), 'returns': counts,
            'wall_cell_size_m': self.WALL_CELL,
            'wall_total_cells': self._wall_total(),
            'frame_wall_cells': {side: len(frame_cells[side]) for side in ('left', 'right')},
            'frame_union_wall_cells': len(frame_cells['left'] | frame_cells['right']),
            'accumulated_wall_cells': {'left': len(left), 'right': len(right), 'union': len(left | right)},
        }
        return result

    def _wall_total(self):
        _, _, half, _ = next(box for box in MAPPING_BOXES if box[0] == 'mapping_wall')
        return int(round(2 * half[1] / self.WALL_CELL)) * int(round(2 * half[2] / self.WALL_CELL))

    def _wall_cells(self, points, geom_ids):
        _, center, half, _ = next(box for box in MAPPING_BOXES if box[0] == 'mapping_wall')
        # Restrict to front face; do not count side/top or inferred points.
        chosen = points[(geom_ids == self.wall_id) & (np.abs(points[:, 0] - (center[0] - half[0])) < 0.005)
                        & (points[:, 1] >= center[1] - half[1]) & (points[:, 1] <= center[1] + half[1])
                        & (points[:, 2] >= center[2] - half[2]) & (points[:, 2] <= center[2] + half[2])]
        ny = int(round(2 * half[1] / self.WALL_CELL))
        nz = int(round(2 * half[2] / self.WALL_CELL))
        yy = np.clip(((chosen[:, 1] - center[1] + half[1]) / self.WALL_CELL).astype(int), 0, ny - 1)
        zz = np.clip(((chosen[:, 2] - center[2] + half[2]) / self.WALL_CELL).astype(int), 0, nz - 1)
        return set((yy * nz + zz).tolist())
