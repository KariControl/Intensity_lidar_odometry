cmake_minimum_required(VERSION 3.8)
project(intensity_lidar_odometry)

if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
endif()

add_definitions(-Wall -Wextra -Wpedantic)

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(pcl_conversions REQUIRED)

# ★ search を追加
find_package(PCL REQUIRED COMPONENTS common io filters search)

find_package(OpenCV REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(cv_bridge REQUIRED)

# include_directories でも動きますが、ターゲット毎に設定する方が安全
include_directories(
  include
  ${PCL_INCLUDE_DIRS}
  ${OpenCV_INCLUDE_DIRS}
  ${EIGEN3_INCLUDE_DIR}
)

# ★ ここではグローバルに PCL_DEFINITIONS を入れている
add_definitions(${PCL_DEFINITIONS})

set(SRC_FILES
  src/intensity_lidar_odometry.cpp
  src/main.cpp
)

add_executable(${PROJECT_NAME} ${SRC_FILES})

ament_target_dependencies(${PROJECT_NAME}
  rclcpp
  sensor_msgs
  geometry_msgs
  nav_msgs
  pcl_conversions
  cv_bridge
)

# ★ ここで PCL_NO_PRECOMPILE を明示的に追加
target_compile_definitions(${PROJECT_NAME}
  PRIVATE
    PCL_NO_PRECOMPILE
)

target_link_libraries(${PROJECT_NAME}
  ${PCL_LIBRARIES}
  ${OpenCV_LIBRARIES}
)

install(
  TARGETS ${PROJECT_NAME}
  DESTINATION lib/${PROJECT_NAME}
)

install(
  DIRECTORY include/
  DESTINATION include
)

install(DIRECTORY launch param
  DESTINATION share/${PROJECT_NAME}
)

ament_export_include_directories(include)
ament_export_dependencies(
  rclcpp
  sensor_msgs
  geometry_msgs
  nav_msgs
  pcl_conversions
  PCL
  OpenCV
  Eigen3
  cv_bridge
)

ament_package()
