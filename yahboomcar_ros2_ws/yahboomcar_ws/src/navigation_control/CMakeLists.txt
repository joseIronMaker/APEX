cmake_minimum_required(VERSION 3.8)
project(navigation_control)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic -O3 -DNDEBUG)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(std_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)

add_executable(master src/Master.cpp)
target_compile_features(master PUBLIC cxx_std_17)
ament_target_dependencies(master rclcpp std_msgs geometry_msgs)

add_executable(master_obstacles src/MasterObstacles.cpp)
target_compile_features(master_obstacles PUBLIC cxx_std_17)
ament_target_dependencies(master_obstacles rclcpp std_msgs geometry_msgs)

add_executable(master_parking src/MasterParking.cpp)
target_compile_features(master_parking PUBLIC cxx_std_17)
ament_target_dependencies(master_parking rclcpp std_msgs geometry_msgs sensor_msgs)

add_executable(master_signals src/MasterSignals.cpp)
target_compile_features(master_signals PUBLIC cxx_std_17)
ament_target_dependencies(master_signals rclcpp std_msgs geometry_msgs)

install(TARGETS master master_obstacles master_parking master_signals
  DESTINATION lib/${PROJECT_NAME})

install(DIRECTORY launch/
  DESTINATION share/${PROJECT_NAME}/launch)

install(PROGRAMS
  scripts/control_tuning_server.py
  scripts/camera_watchdog.py
  scripts/ackman_watchdog.py
  scripts/obstacle_avoidance_server.py
  scripts/parking_server.py
  scripts/signals_server.py
  scripts/teleop_server.py
  scripts/direccionales_node.py
  scripts/run_direccionales.sh
  scripts/run_ackman.sh
  DESTINATION share/${PROJECT_NAME}/scripts)

ament_package()
