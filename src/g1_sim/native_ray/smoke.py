import importlib.util
import os
import time

import mujoco
import numpy as np

from g1_sim.lidar import MultiLidar
from g1_sim.simulation import G1Simulation

backend = os.environ["TEST_BACKEND"]
spec = importlib.util.spec_from_file_location(
    "g1_sim._reference_lidar", "/tmp/lidar_reference.py"
)
reference_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reference_module)

sim = G1Simulation(
    "/opt/humanoid/models/unitree_g1/scene.xml",
    with_sensors=True,
    with_lidar=True,
    slam_landmarks=True,
    physics_backend=backend,
    locomotion=True,
    cuda_graph=(backend == "warp_cuda"),
)

model, data = sim.model, sim.data
if type(sim.locomotion).__name__ != "HolosomaVelocityPolicy":
    raise RuntimeError("Expected Holosoma")

for name in ("mars_ground", "mars_visual"):
    if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name) < 0:
        raise RuntimeError(f"Missing Mars geom: {name}")
if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "mars_pad") >= 0:
    raise RuntimeError("Unexpected Mars pad")

pelvis = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
if pelvis < 0:
    raise RuntimeError("Missing pelvis")

reference = reference_module.MultiLidar(sim)
candidate = MultiLidar(sim)

def compare(a, b, path="result"):
    if isinstance(a, np.ndarray):
        if not isinstance(b, np.ndarray) or not np.array_equal(a, b, equal_nan=True):
            raise RuntimeError(f"Array mismatch: {path}")
    elif isinstance(a, dict):
        if not isinstance(b, dict) or a.keys() != b.keys():
            raise RuntimeError(f"Dictionary mismatch: {path}")
        for key in a:
            compare(a[key], b[key], f"{path}.{key}")
    elif isinstance(a, (tuple, list)):
        if not isinstance(b, type(a)) or len(a) != len(b):
            raise RuntimeError(f"Sequence mismatch: {path}")
        for i, (x, y) in enumerate(zip(a, b)):
            compare(x, y, f"{path}[{i}]")
    elif a != b:
        raise RuntimeError(f"Value mismatch: {path}: {a!r} != {b!r}")

steps = round(0.02 / model.opt.timestep)
if steps < 1 or abs(steps * model.opt.timestep - 0.02) > 1e-8:
    raise RuntimeError("Timestep must divide 20 ms")

for label, duration, vx, yaw in (
    ("stand", 2.0, 0.0, 0.0),
    ("forward", 1.2, 0.15, 0.0),
    ("turn", 0.8, 0.15, 0.15),
    ("stop", 0.5, 0.0, 0.0),
):
    sim.set_velocity_command(vx, 0.0, yaw)
    for _ in range(round(duration / 0.02)):
        sim.step(steps)
        pos = data.xpos[pelvis]
        up = float(data.xmat[pelvis].reshape(3, 3)[2, 2])
        if (
            not np.isfinite(data.qpos).all()
            or not np.isfinite(data.qvel).all()
            or not np.isfinite(pos).all()
            or not np.isfinite(up)
            or pos[2] < 0.50
            or up < 0.86
            or sim.locomotion.clipped_targets > 0
        ):
            raise RuntimeError(f"Diagnostic stop threshold: {backend}, {label}")

    start = time.perf_counter()
    old = reference.sample()
    old_ms = (time.perf_counter() - start) * 1000

    start = time.perf_counter()
    new = candidate.sample()
    new_ms = (time.perf_counter() - start) * 1000

    compare(old, new)
    print(
        f"{backend} {label}: complete sample parity passed; "
        f"reference={old_ms:.2f} ms native={new_ms:.2f} ms",
        flush=True,
    )

print(f"{backend}: installed-image parity smoke completed.", flush=True)
