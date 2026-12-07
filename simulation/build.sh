#!/usr/bin/env bash
# Compila el workspace de simulación (ROS 2 Jazzy + Gazebo Harmonic, PC/WSL).
# Incluye los paquetes reales del robot (lane_detection, navigation_control) vía
# symlink, con shims de compatibilidad SOLO para la PC (no tocan el código del robot):
#   - cmake/opencv_shim     : el robot exige OpenCV 4.10 (build CUDA del Jetson)
#   - cmake/compat_include  : cv_bridge.h (Humble) -> cv_bridge.hpp (Jazzy)
set -euo pipefail
S="$(cd "$(dirname "$0")" && pwd)"
set +u; source /opt/ros/jazzy/setup.bash; set -u
cd "$S/apex_sim_ws"
colcon build --symlink-install --cmake-args \
  -DCMAKE_BUILD_TYPE=Release \
  -DPython3_EXECUTABLE=/usr/bin/python3 \
  -DOpenCV_DIR="$S/cmake/opencv_shim" \
  "-DCMAKE_CXX_FLAGS=-I$S/cmake/compat_include" "$@"
