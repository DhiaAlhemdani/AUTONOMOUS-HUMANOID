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
    LIBGL_ALWAYS_SOFTWARE=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    git libgl1 libegl1 libegl-mesa0 libgl1-mesa-dri libglx-mesa0 libx11-6 libxcursor1 \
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

# Keep the GUI dependency separate so existing Python and G1 model layers stay cached.
RUN apt-get update && apt-get install -y --no-install-recommends \
    ros-jazzy-rviz2 ros-jazzy-visualization-msgs python3-yaml python3-tk xvfb xauth \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace
COPY src /workspace/src
COPY scripts /workspace/scripts
COPY wheelhouse/SHA256SUMS /workspace/wheelhouse/SHA256SUMS
COPY tests /workspace/tests
COPY docs /workspace/docs
COPY LICENSE /workspace/LICENSE
RUN mkdir -p /data && bash -c 'source /opt/ros/jazzy/setup.bash && colcon build --merge-install'

COPY docker/entrypoint.sh /humanoid-entrypoint.sh
ENTRYPOINT ["/humanoid-entrypoint.sh"]
CMD ["bash"]
