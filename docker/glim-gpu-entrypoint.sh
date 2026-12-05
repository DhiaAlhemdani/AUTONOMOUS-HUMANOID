#!/bin/bash
set -e
source /opt/ros/jazzy/setup.bash
source /workspace/install/setup.bash
source /opt/glim_gpu_ws/install/setup.bash
exec "$@"
