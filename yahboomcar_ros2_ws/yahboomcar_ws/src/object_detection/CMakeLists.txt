cmake_minimum_required(VERSION 3.8)
project(object_detection)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# find dependencies
find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(pcl_conversions REQUIRED)
find_package(PCL REQUIRED)
find_package(OpenCV REQUIRED)
find_package(cv_bridge REQUIRED)
find_package(image_transport REQUIRED)

include_directories(${PCL_INCLUDE_DIRS})
link_directories(${PCL_LIBRARY_DIRS})
add_definitions(${PCL_DEFINITIONS})

include_directories(${OpenCV_INCLUDE_DIRS})
link_directories(${OpenCV_LIBRARY_DIRS})
add_definitions(${OpenCV_DEFINITIONS})

add_executable(object_detection src/object_detection.cpp)
ament_target_dependencies(object_detection
  rclcpp
  sensor_msgs
  geometry_msgs
  pcl_conversions
)
target_link_libraries(object_detection
  ${PCL_LIBRARIES}
  ${OpenCV_LIBS}
)

add_executable(object_detection_pcl src/object_detection_pcl.cpp)
ament_target_dependencies(object_detection_pcl
  rclcpp
  sensor_msgs
  geometry_msgs
  std_msgs
  pcl_conversions
  cv_bridge
  image_transport
)
target_link_libraries(object_detection_pcl
  ${PCL_LIBRARIES}
  ${OpenCV_LIBS}
)

add_executable(object_detection_parking src/object_detection_parking.cpp)
ament_target_dependencies(object_detection_parking
  rclcpp
  sensor_msgs
  geometry_msgs
  std_msgs
  pcl_conversions
  cv_bridge
  image_transport
)
target_link_libraries(object_detection_parking
  ${PCL_LIBRARIES}
  ${OpenCV_LIBS}
)

install(TARGETS
  object_detection
  object_detection_pcl
  object_detection_parking
  DESTINATION lib/${PROJECT_NAME}
)

install(DIRECTORY launch/
  DESTINATION share/${PROJECT_NAME}/launch)

install(PROGRAMS scripts/web_video_server.py
  DESTINATION share/${PROJECT_NAME}/scripts)

ament_package()
