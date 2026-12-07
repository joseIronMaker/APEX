cmake_minimum_required(VERSION 3.8)
project(apex_gazebo)
find_package(ament_cmake REQUIRED)
install(DIRECTORY launch worlds models config DESTINATION share/${PROJECT_NAME})
install(PROGRAMS scripts/lane_metrics.py scripts/track_geometry.py
        DESTINATION lib/${PROJECT_NAME})
ament_package()
