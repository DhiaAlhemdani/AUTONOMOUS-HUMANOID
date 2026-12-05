#!/bin/bash
set -e
source /opt/ros/jazzy/setup.bash
source /workspace/install/setup.bash
source /opt/glim_ws/install/setup.bash
exec "$@"
