# ROS 2 Jazzy development/runtime foundation for the roadmap.
# This image does not implement the robot's mapping, control, or safety systems.
FROM ros:jazzy-ros-base

LABEL org.opencontainers.image.title="Autonomous Humanoid" \
      org.opencontainers.image.description="ROS 2 Jazzy and ONNX Runtime foundation for the Autonomous Humanoid project" \
      org.opencontainers.image.source="https://github.com/DhiaAlhemdani/AUTONOMOUS-HUMANOID" \
      org.opencontainers.image.licenses="MIT"

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3-pip python3-colcon-common-extensions \
    && rm -rf /var/lib/apt/lists/*

# Jazzy is based on Ubuntu 24.04, whose system Python requires this flag.
# Constrain NumPy to 1.x to avoid breaking ROS Python packages built against it.
COPY requirements.txt /tmp/requirements.txt
RUN python3 -m pip install --break-system-packages -r /tmp/requirements.txt \
    && rm /tmp/requirements.txt

WORKDIR /workspace
COPY docs /workspace/docs
COPY LICENSE /workspace/LICENSE

# The upstream ROS image's entrypoint sources /opt/ros/jazzy/setup.bash before
# executing the requested command. There is no robot application to launch yet.
CMD ["bash"]
