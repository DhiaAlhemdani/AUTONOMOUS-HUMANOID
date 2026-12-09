"""MuJoCo visual meshes and poses for a lightweight RViz marker display."""

from pathlib import Path

import mujoco
import numpy as np


def rotation_matrix(quaternion):
    """MuJoCo quaternion (w, x, y, z) to a 3x3 rotation matrix."""
    result = np.empty(9, dtype=np.float64)
    mujoco.mju_quat2Mat(result, np.asarray(quaternion, dtype=np.float64))
    return result.reshape(3, 3)


class RobotVisuals:
    """Visual geoms only, using the exact meshes and kinematics of the loaded MJCF.

    The pinned Menagerie model puts its STL files in assets/ next to scene.xml.
    MuJoCo recenters mesh vertices at compile time; undo that transform when
    referencing the original STL rather than the compiled mesh vertices.
    """

    def __init__(self, simulation, model_path):
        model = simulation.model
        self.simulation = simulation
        self.geoms = []
        assets = Path(model_path).resolve().parent / 'assets'
        for geom in range(model.ngeom):
            if model.geom_group[geom] != 2 or model.geom_type[geom] != mujoco.mjtGeom.mjGEOM_MESH:
                continue
            mesh = int(model.geom_dataid[geom])
            addr = int(model.mesh_pathadr[mesh])
            if mesh < 0 or addr < 0:
                raise ValueError('Visual mesh has no file path')
            name = model.paths[addr:].split(b'\0', 1)[0].decode('utf-8')
            path = (assets / name).resolve()
            if not path.is_file():
                raise ValueError(f'Visual mesh file not found: {path}')
            material = int(model.geom_matid[geom])
            rgba = model.mat_rgba[material].copy() if material >= 0 else model.geom_rgba[geom].copy()
            self.geoms.append((geom, mesh, path.as_uri(), rgba, model.mesh_scale[mesh].copy()))
        if not self.geoms:
            raise ValueError('No visual mesh geoms in G1 model')

    def snapshot(self):
        model, data = self.simulation.model, self.simulation.data
        result = []
        for geom, mesh, uri, rgba, scale in self.geoms:
            world_R_compiled = data.geom_xmat[geom].reshape(3, 3)
            # T_world_original = T_world_compiled * inverse(T_original_compiled).
            world_R_original = world_R_compiled @ rotation_matrix(model.mesh_quat[mesh]).T
            position = data.geom_xpos[geom] - world_R_original @ model.mesh_pos[mesh]
            quat = np.empty(4, dtype=np.float64)
            mujoco.mju_mat2Quat(quat, np.ascontiguousarray(world_R_original).reshape(9))
            result.append((geom, uri, rgba, scale, position, quat))
        return result
