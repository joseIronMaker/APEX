# Shim SOLO para la simulación en PC: lane_detection pide OpenCV 4.10 (build CUDA
# del Jetson). Aquí se usa el OpenCV 4.x del sistema sin tocar el código del robot.
foreach(_v FIND_VERSION FIND_VERSION_MAJOR FIND_VERSION_MINOR FIND_VERSION_PATCH
           FIND_VERSION_TWEAK FIND_VERSION_COUNT FIND_VERSION_EXACT)
  unset(OpenCV_${_v})
endforeach()
include("/usr/lib/x86_64-linux-gnu/cmake/opencv4/OpenCVConfig.cmake")
