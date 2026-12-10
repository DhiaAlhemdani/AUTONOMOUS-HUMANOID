# syntax=docker/dockerfile:1
# Simulation-only ROS 2 Jazzy + MuJoCo foundation.
FROM ros:jazzy-ros-base

LABEL org.opencontainers.image.title="Autonomous Humanoid" \
      org.opencontainers.image.description="ROS 2 Jazzy and MuJoCo G1 simulation foundation" \
      org.opencontainers.image.source="https://github.com/DhiaAlhemdani/AUTONOMOUS-HUMANOID" \
      org.opencontainers.image.licenses="MIT AND BSD-3-Clause AND Apache-2.0"

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MUJOCO_GL=egl \
    EGL_PLATFORM=surfaceless \
    LIBGL_ALWAYS_SOFTWARE=1 \
    WARP_CACHE_PATH=/var/cache/g1-warp/1.9.1 \
    G1_PHYSICS_BACKEND=warp_cuda

RUN apt-get update && apt-get install -y --no-install-recommends \
    git patch libeigen3-dev libtbb-dev robin-map-dev libgl1 libegl1 libegl-mesa0 libgl1-mesa-dri libglx-mesa0 libx11-6 libxcursor1 \
    libxi6 libxinerama1 libxrandr2 python3-pip python3-colcon-common-extensions \
    ros-jazzy-sensor-msgs ros-jazzy-rosgraph-msgs ros-jazzy-tf2-ros \
    ros-jazzy-rtabmap-slam ros-jazzy-rtabmap-odom \
    ros-jazzy-robot-localization ros-jazzy-imu-filter-madgwick \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /tmp/requirements.txt
# Optional host-downloaded wheels. Verify every wheel we use against pinned
# hashes before installing them; pip still verifies its network downloads.
COPY wheelhouse /tmp/wheelhouse
RUN mkdir -p /tmp/verified-wheels \
    && while read -r hash filename; do \
        if [ -f "/tmp/wheelhouse/$filename" ]; then \
          printf '%s  %s\n' "$hash" "/tmp/wheelhouse/$filename" | sha256sum -c - \
          && cp "/tmp/wheelhouse/$filename" /tmp/verified-wheels/ || exit 1; \
        fi; \
      done < /tmp/wheelhouse/SHA256SUMS \
    && for wheel in /tmp/verified-wheels/*.whl; do \
        if [ -f "$wheel" ]; then \
          python3 -m pip install --break-system-packages --no-deps "$wheel" || exit 1; \
        fi; \
      done \
    && python3 -m pip install --break-system-packages -r /tmp/requirements.txt \
    && rm -rf /tmp/requirements.txt /tmp/wheelhouse /tmp/verified-wheels

# MJX 3.3.7 bundles the MuJoCo Warp implementation. The CPU JAX wheel is an
# import dependency; Warp itself runs the physics kernels on the CUDA device.
# The bind mount avoids putting the host wheelhouse in an image layer. Optional
# host-prefetched wheels are verified before use; missing packages can be fetched
# from PyPI. Pin transitive large packages too, to match the wheel manifest.
RUN --mount=type=bind,source=gpu-wheelhouse,target=/tmp/gpu-wheelhouse,ro \
    while read -r hash filename; do \
        if [ -f "/tmp/gpu-wheelhouse/$filename" ]; then \
            printf '%s  %s\n' "$hash" "/tmp/gpu-wheelhouse/$filename" | sha256sum -c - \
              && python3 -m pip install --break-system-packages --no-deps "/tmp/gpu-wheelhouse/$filename" || exit 1; \
        fi; \
    done < /tmp/gpu-wheelhouse/SHA256SUMS \
    && python3 -m pip install --break-system-packages \
        'numpy>=1.26.4,<2' 'jax==0.5.3' 'jaxlib==0.5.3' \
        'mujoco-mjx==3.3.7' 'warp-lang==1.9.1' 'scipy==1.17.1' \
        'ml-dtypes==0.5.4' 'opt-einsum==3.4.0' 'trimesh==5.2.2'

# Download only the G1 model and its assets, pinned to a reproducible revision.
# Its BSD-3-Clause license is retained alongside the model.
ARG MENAGERIE_REV=79a68d43c43bf2a2b281495be4c0fe7759506db2
RUN git init -q /tmp/menagerie \
    && git -C /tmp/menagerie remote add origin https://github.com/google-deepmind/mujoco_menagerie.git \
    && git -C /tmp/menagerie config core.sparseCheckout true \
    && printf 'unitree_g1/\n' > /tmp/menagerie/.git/info/sparse-checkout \
    && git -C /tmp/menagerie fetch -q --depth 1 origin "$MENAGERIE_REV" \
    && git -C /tmp/menagerie checkout -q --detach FETCH_HEAD \
    && mkdir -p /opt/humanoid/models \
    && cp -a /tmp/menagerie/unitree_g1 /opt/humanoid/models/ \
    && rm -rf /tmp/menagerie

# The Mars terrain scene and the Holosoma FastSAC locomotion policy, extracted
# from the verified autonomous-humanoid:glim-gpu image (docs/reproducible-image.md).
# Runtime paths match the working image exactly: mars_scene.py reads
# /opt/humanoid/mars and holosoma_policy.py reads /opt/humanoid/policies.
COPY models/mars /opt/humanoid/mars
COPY models/policies /opt/humanoid/policies
# The mesh ships gzip-compressed to stay inside GitHub's per-file size limit;
# the image carries the plain .obj at the path mars_scene.py loads.
RUN gunzip /opt/humanoid/mars/mars_terrain.obj.gz
# Reproduce the working image's locomotion policy selection.
ENV G1_LOCOMOTION_POLICY=holosoma

# Keep the GUI dependency separate so existing Python and G1 model layers stay cached.
RUN apt-get update && apt-get install -y --no-install-recommends \
    ros-jazzy-rviz2 ros-jazzy-visualization-msgs python3-yaml python3-tk xvfb xauth \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace
COPY src /workspace/src
# KISS-ICP is MIT licensed. Keep ROS wrapper and core together so colcon builds
# the exact pinned source instead of fetching an unpinned core at configure time.
ARG KISS_ICP_REV=1ffa7d7512f10bfc8b1185095011fa31184019e3
COPY docker/patches/kiss-icp-registration-diagnostics.patch /tmp/kiss-icp-registration-diagnostics.patch
RUN git init -q /workspace/src/kiss-icp \
    && git -C /workspace/src/kiss-icp remote add origin https://github.com/PRBonn/kiss-icp.git \
    && git -C /workspace/src/kiss-icp fetch -q --depth 1 origin "$KISS_ICP_REV" \
    && git -C /workspace/src/kiss-icp checkout -q --detach FETCH_HEAD \
    && git -C /workspace/src/kiss-icp apply --check /tmp/kiss-icp-registration-diagnostics.patch \
    && git -C /workspace/src/kiss-icp apply /tmp/kiss-icp-registration-diagnostics.patch \
    && rm -rf /workspace/src/kiss-icp/.git /tmp/kiss-icp-registration-diagnostics.patch
COPY tools/kiss_replay /workspace/tools/kiss_replay
# GLIM diagnostic helpers loaded by seven test modules; the glim-gpu stage
# copies them too (docker/Dockerfile.glim-gpu), but CI builds this stage only.
COPY tools/glim_diagnostics /workspace/tools/glim_diagnostics
RUN cmake -S /workspace/tools/kiss_replay -B /tmp/g1-kiss-replay-build -DKISS_SOURCE=/workspace/src/kiss-icp \
    && cmake --build /tmp/g1-kiss-replay-build -j2 \
    && cmake --install /tmp/g1-kiss-replay-build \
    && rm -rf /tmp/g1-kiss-replay-build
COPY scripts /workspace/scripts
COPY wheelhouse/SHA256SUMS /workspace/wheelhouse/SHA256SUMS
COPY gpu-wheelhouse/SHA256SUMS /workspace/gpu-wheelhouse/SHA256SUMS
# Source configuration is included for offline regression tests.
COPY Dockerfile docker-compose.yml .dockerignore /workspace/
# Ship every helper script and patch next to the tests that exercise them;
# the toolkit tests fail closed when their subject script is missing.
COPY docker/ /workspace/docker/
COPY tests /workspace/tests
COPY docs /workspace/docs
COPY localization/RTABMAP_LICENSE.txt /workspace/localization/RTABMAP_LICENSE.txt
COPY LICENSE /workspace/LICENSE
# Mujoco Warp heightfield collision fix from the working image: index the
# heightfield attribute arrays by geom data id, not by geom group slot
# (models/mars/warp-heightfield-index-fix.txt records the symptom).
COPY docker/patches/mujoco-warp-heightfield-index.patch /tmp/mujoco-warp-heightfield-index.patch
RUN warp_root="$(python3 -c 'import mujoco, pathlib; print(pathlib.Path(mujoco.__file__).resolve().parent / "mjx/third_party/mujoco_warp")')" \
    && test -f "$warp_root/_src/collision_convex.py" \
    && patch --dry-run -p1 -d "$warp_root" < /tmp/mujoco-warp-heightfield-index.patch \
    && patch -p1 -d "$warp_root" < /tmp/mujoco-warp-heightfield-index.patch \
    && rm /tmp/mujoco-warp-heightfield-index.patch
RUN mkdir -p /data && bash -c 'source /opt/ros/jazzy/setup.bash && colcon build --merge-install'
# Compile the native first-return ray batch next to the installed g1_sim package.
# src/g1_sim/native_ray/install.py performs the same compile (plus the lidar.py
# rewrite already present in the checked-in source) behind MuJoCo 3.3.7 ABI
# guards; lidar.py imports native_ray_batch, which loads this shared object.
RUN WHEEL="$(python3 -c 'import mujoco, pathlib; print(pathlib.Path(mujoco.__file__).resolve().parent)')" \
    && compiler="$(command -v cc || command -v gcc)" \
    && libmujoco="$(printf '%s\n' "$WHEEL"/libmujoco.so* | head -n 1)" \
    && test -n "$compiler" && test -f "$libmujoco" \
    && "$compiler" -O3 -shared -fPIC -I"$WHEEL/include" \
        src/g1_sim/native_ray/native_rays.c "$libmujoco" \
        -Wl,-rpath,"$WHEEL" \
        -o /workspace/install/lib/python3.12/site-packages/g1_sim/_g1_ray_batch.so

COPY docker/entrypoint.sh /humanoid-entrypoint.sh
ENTRYPOINT ["/humanoid-entrypoint.sh"]
CMD ["bash"]
