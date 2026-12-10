"""Experimental synchronized parallel individual-ray casting."""

import copy
from concurrent.futures import ThreadPoolExecutor, wait

import mujoco
import numpy as np

from .native_ray_batch import cast_rays


class ParallelRayCaster:
    def __init__(self, model, data, directions, groups, sites):
        if np.any(model.geom_type == int(mujoco.mjtGeom.mjGEOM_SDF)):
            raise RuntimeError("Parallel LiDAR does not support SDF geoms")
        if len(sites) != 2:
            raise RuntimeError("Parallel LiDAR expects exactly two sensors")

        self.model = model
        self.data = data
        self.directions = directions
        self.groups = groups
        self.sites = dict(sites)
        self.pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="g1-ray")

    def cast(self):
        if np.any(self.model.geom_type == int(mujoco.mjtGeom.mjGEOM_SDF)):
            raise RuntimeError("Parallel LiDAR does not support SDF geoms")

        marks = self.data.bvh_active
        if np.any((marks != 0) & (marks != 1)):
            raise RuntimeError("Unexpected non-binary BVH mark")

        jobs = []
        results = {}
        snapshots = []

        for side, site in self.sites.items():
            origin = np.array(
                self.data.site_xpos[site], dtype=np.float64, copy=True
            )
            rotation = self.data.site_xmat[site].reshape(3, 3).copy()
            directions = np.ascontiguousarray(
                self.directions @ rotation.T, dtype=np.float64
            )
            count = len(directions)
            ids = np.full(count, -1, dtype=np.int32)
            distances = np.empty(count, dtype=np.float64)
            results[side] = (ids, distances)

            edges = np.linspace(0, count, 3, dtype=int)
            for lo, hi in zip(edges[:-1], edges[1:]):
                snapshot = copy.copy(self.data)
                if (
                    not np.array_equal(snapshot.geom_xpos, self.data.geom_xpos)
                    or not np.array_equal(snapshot.geom_xmat, self.data.geom_xmat)
                    or not np.array_equal(snapshot.bvh_active, marks)
                ):
                    raise RuntimeError("LiDAR snapshot differs from source")

                snapshots.append(snapshot)
                jobs.append((
                    snapshot, origin, directions[lo:hi],
                    ids[lo:hi], distances[lo:hi],
                ))

        futures = [
            self.pool.submit(
                cast_rays, self.model, snapshot, origin, directions,
                self.groups, ids, distances
            )
            for snapshot, origin, directions, ids, distances in jobs
        ]

        # Wait for every worker even if one fails; never return a partial scan.
        wait(futures)
        for future in futures:
            future.result()

        # Individual mj_ray calls set BVH marks to one. Merge the marks from
        # the independent snapshots back into the synchronized source data.
        for snapshot in snapshots:
            np.bitwise_or(marks, snapshot.bvh_active, out=marks)

        return results

    def close(self):
        self.pool.shutdown(wait=True)
