import hashlib
import shutil
import subprocess
from pathlib import Path

import mujoco

package = Path("/workspace/install/lib/python3.12/site-packages/g1_sim")
lidar = package / "lidar.py"
reference = Path("/tmp/native-lidar/lidar_reference.py")
expected = "a9e3eddd5253370a888649d96d69d7cfd0b4fc561439271f49fbeaea1c7cf4a3"

if mujoco.__version__ != "3.3.7":
    raise RuntimeError("Unexpected MuJoCo version")
for path in (lidar, reference):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise RuntimeError(f"Unexpected LiDAR source: {path}")

compiler = shutil.which("cc") or shutil.which("gcc")
wheel = Path(mujoco.__file__).resolve().parent
include = wheel / "include"
libraries = sorted(wheel.glob("libmujoco.so*"))
if not compiler or not (include / "mujoco" / "mujoco.h").is_file() or not libraries:
    raise RuntimeError("Missing compiler, MuJoCo headers, or shared library")

subprocess.run([
    compiler, "-O3", "-shared", "-fPIC", f"-I{include}",
    "/tmp/native-lidar/native_rays.c", str(libraries[0]),
    f"-Wl,-rpath,{wheel}", "-o", str(package / "_g1_ray_batch.so"),
], check=True)

shutil.copyfile(
    "/tmp/native-lidar/native_ray_batch.py",
    package / "native_ray_batch.py",
)

text = lidar.read_text()
old_import = "import mujoco\nimport numpy as np\n"
new_import = old_import + "\nfrom .native_ray_batch import cast_rays\n"
if text.count(old_import) != 1:
    raise RuntimeError("Unexpected LiDAR imports")

old_loop = """            # Experimental accuracy reference: one first-return ray at a time.
            directions = world_dirs.reshape(-1, 3)
            for i in range(count):
                distances[i] = mujoco.mj_ray(
                    self.model, self.data, origin, directions[i],
                    self.geom_group, 1, -1, ids[i:i+1])
"""
new_loop = """            # Same individual first-return rays, with the loop in native code.
            directions = world_dirs.reshape(-1, 3)
            cast_rays(
                self.model, self.data, origin, directions,
                self.geom_group, ids, distances
            )
"""
if text.count(old_loop) != 1:
    raise RuntimeError("Unexpected LiDAR ray loop")

lidar.write_text(text.replace(old_import, new_import, 1).replace(old_loop, new_loop, 1))
print("Installed experimental native LiDAR loop.")
