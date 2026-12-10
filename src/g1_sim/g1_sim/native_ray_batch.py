"""Experimental native loop over MuJoCo's individual first-return rays."""

import ctypes
from pathlib import Path

import mujoco
import numpy as np

if mujoco.__version__ != "3.3.7":
    raise RuntimeError("Native LiDAR requires the tested MuJoCo 3.3.7 ABI")

_library = ctypes.CDLL(str(Path(__file__).with_name("_g1_ray_batch.so")))
_cast = _library.cast_rays
_cast.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
]
_cast.restype = None


def cast_rays(model, data, origin, directions, groups, ids, distances):
    arrays = (origin, directions, groups, ids, distances)
    if not all(isinstance(a, np.ndarray) and a.flags.c_contiguous for a in arrays):
        raise ValueError("Native LiDAR requires contiguous NumPy arrays")

    count = len(directions)
    if (
        origin.shape != (3,) or origin.dtype != np.float64
        or directions.shape != (count, 3) or directions.dtype != np.float64
        or groups.shape != (6,) or groups.dtype != np.uint8
        or ids.shape != (count,) or ids.dtype != np.int32
        or distances.shape != (count,) or distances.dtype != np.float64
        or not ids.flags.writeable or not distances.flags.writeable
        or count <= 0 or count > 2_147_483_647
    ):
        raise ValueError("Invalid native LiDAR buffer layout")

    if (
        not np.isfinite(origin).all()
        or not np.isfinite(directions).all()
        or np.any(np.einsum("ij,ij->i", directions, directions) < 1e-30)
    ):
        raise ValueError("Invalid native LiDAR ray")

    model_ptr = getattr(model, "_address", None)
    data_ptr = getattr(data, "_address", None)
    if not isinstance(model_ptr, int) or model_ptr <= 0:
        raise RuntimeError("MuJoCo model pointer unavailable")
    if not isinstance(data_ptr, int) or data_ptr <= 0:
        raise RuntimeError("MuJoCo data pointer unavailable")

    _cast(
        model_ptr, data_ptr,
        origin.ctypes.data, directions.ctypes.data, groups.ctypes.data,
        count, ids.ctypes.data, distances.ctypes.data,
    )
