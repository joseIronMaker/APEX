cmake_minimum_required(VERSION 3.8)
project(traffic_detection)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -O3 -DNDEBUG)
endif()

# ---- ROS2 Dependencies ----
find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(std_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(cv_bridge REQUIRED)
find_package(image_transport REQUIRED)
find_package(OpenCV REQUIRED)
find_package(CUDA REQUIRED)

# ---- TensorRT (Jetson paths, same as lane_detection_dl) ----
set(TENSORRT_INCLUDE_DIR /usr/include/aarch64-linux-gnu)
set(TENSORRT_LIB_DIR /usr/lib/aarch64-linux-gnu)

if(NOT EXISTS ${TENSORRT_INCLUDE_DIR}/NvInfer.h)
  set(TENSORRT_INCLUDE_DIR /usr/include/x86_64-linux-gnu)
  set(TENSORRT_LIB_DIR /usr/lib/x86_64-linux-gnu)
endif()

find_library(NVINFER_LIB nvinfer PATHS ${TENSORRT_LIB_DIR})

# ---- YOLO TensorRT Engine Library ----
add_library(yolo_engine STATIC src/yolo_engine.cpp)
target_include_directories(yolo_engine PUBLIC
  include
  ${CUDA_INCLUDE_DIRS}
  ${TENSORRT_INCLUDE_DIR}
  ${OpenCV_INCLUDE_DIRS}
)
target_link_libraries(yolo_engine
  ${NVINFER_LIB}
  ${CUDA_LIBRARIES}
  ${OpenCV_LIBS}
)
target_compile_features(yolo_engine PUBLIC cxx_std_17)

# ---- Traffic Detector Node ----
add_executable(traffic_detector src/traffic_detector.cpp)
target_include_directories(traffic_detector PRIVATE
  include
  ${CUDA_INCLUDE_DIRS}
  ${TENSORRT_INCLUDE_DIR}
)
target_link_libraries(traffic_detector
  yolo_engine
  ${NVINFER_LIB}
  ${CUDA_LIBRARIES}
  ${OpenCV_LIBS}
)
target_compile_features(traffic_detector PUBLIC cxx_std_17)
ament_target_dependencies(traffic_detector
  rclcpp std_msgs sensor_msgs cv_bridge image_transport OpenCV)

install(TARGETS traffic_detector
  DESTINATION lib/${PROJECT_NAME})

# ---- Crosswalk Detector Node (separate process — no TensorRT) ----
# Bird-eye warp + CLAHE + frequency analysis on 128x128.
# Replicates the bird-eye stage from image_subscriber_dl so the lane
# node stays untouched. CPU-only, ~1ms per frame.
add_executable(crosswalk_detector src/crosswalk_detector.cpp)
target_compile_features(crosswalk_detector PUBLIC cxx_std_17)
ament_target_dependencies(crosswalk_detector
  rclcpp std_msgs sensor_msgs cv_bridge image_transport OpenCV)

install(TARGETS crosswalk_detector
  DESTINATION lib/${PROJECT_NAME})

ament_package()
