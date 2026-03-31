cmake_minimum_required(VERSION 3.8)
project(lane_detection LANGUAGES CXX)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -O3 -DNDEBUG)
endif()

# ---- ROS2 Dependencies ----
find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(std_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(cv_bridge REQUIRED)
find_package(image_transport REQUIRED)
find_package(OpenCV REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(CUDA REQUIRED)

# ---- TensorRT (Jetson paths) ----
set(TENSORRT_INCLUDE_DIR /usr/include/aarch64-linux-gnu)
set(TENSORRT_LIB_DIR /usr/lib/aarch64-linux-gnu)

# Fallback for x86 dev
if(NOT EXISTS ${TENSORRT_INCLUDE_DIR}/NvInfer.h)
  set(TENSORRT_INCLUDE_DIR /usr/include/x86_64-linux-gnu)
  set(TENSORRT_LIB_DIR /usr/lib/x86_64-linux-gnu)
endif()

find_library(NVINFER_LIB nvinfer PATHS ${TENSORRT_LIB_DIR})

# ---- U-Net TensorRT Engine Library ----
add_library(unet_engine STATIC
  src/unet_engine.cpp
)
target_include_directories(unet_engine PUBLIC
  include
  ${CUDA_INCLUDE_DIRS}
  ${TENSORRT_INCLUDE_DIR}
  ${OpenCV_INCLUDE_DIRS}
  ${EIGEN3_INCLUDE_DIRS}
)
target_link_libraries(unet_engine
  ${NVINFER_LIB}
  ${CUDA_LIBRARIES}
  ${OpenCV_LIBS}
)
target_compile_features(unet_engine PUBLIC cxx_std_17)

# ---- U-Net Lane Detection Node (C++ for max efficiency) ----
add_executable(image_subscriber_dl src/image_subscriber_dl.cpp)
target_include_directories(image_subscriber_dl PRIVATE
  include
  ${CUDA_INCLUDE_DIRS}
  ${TENSORRT_INCLUDE_DIR}
  ${EIGEN3_INCLUDE_DIRS}
)
target_link_libraries(image_subscriber_dl
  unet_engine
  ${NVINFER_LIB}
  ${CUDA_LIBRARIES}
  ${OpenCV_LIBS}
)
target_compile_features(image_subscriber_dl PUBLIC cxx_std_17)
ament_target_dependencies(image_subscriber_dl
  rclcpp std_msgs geometry_msgs sensor_msgs cv_bridge image_transport OpenCV)

# ---- ALSO build original classical node (keep as fallback) ----
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/src/image_subscriber.cpp)
  add_executable(image_subscriber src/image_subscriber.cpp)
  target_include_directories(image_subscriber PRIVATE ${EIGEN3_INCLUDE_DIRS})
  target_link_libraries(image_subscriber ${OpenCV_LIBS})
  target_compile_features(image_subscriber PUBLIC cxx_std_17)
  ament_target_dependencies(image_subscriber
    rclcpp std_msgs geometry_msgs sensor_msgs cv_bridge image_transport OpenCV)
endif()

# ---- Auto-labeler: classical detector, no publishers, only saves training data ----
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/src/auto_labeler.cpp)
  add_executable(auto_labeler src/auto_labeler.cpp)
  target_include_directories(auto_labeler PRIVATE ${EIGEN3_INCLUDE_DIRS})
  target_link_libraries(auto_labeler ${OpenCV_LIBS})
  target_compile_features(auto_labeler PUBLIC cxx_std_17)
  ament_target_dependencies(auto_labeler
    rclcpp std_msgs geometry_msgs sensor_msgs cv_bridge image_transport OpenCV)
endif()

# ---- Install all targets ----
set(_targets image_subscriber_dl)
if(TARGET image_subscriber)
  list(APPEND _targets image_subscriber)
endif()
if(TARGET auto_labeler)
  list(APPEND _targets auto_labeler)
endif()
install(TARGETS ${_targets}
  DESTINATION lib/${PROJECT_NAME})

# ---- Install launch + scripts ----
install(DIRECTORY launch/
  DESTINATION share/${PROJECT_NAME}/launch)

# U-Net Python scripts (optional, for standalone inference/training)
file(GLOB PYTHON_SCRIPTS scripts/*.py)
if(PYTHON_SCRIPTS)
  install(PROGRAMS ${PYTHON_SCRIPTS}
    DESTINATION share/${PROJECT_NAME}/scripts)
endif()

ament_package()
