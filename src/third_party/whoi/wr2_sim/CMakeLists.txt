cmake_minimum_required(VERSION 3.22)
project(wr2_sim)

if (CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    add_compile_options(-Wall -Wextra -Wpedantic)
endif ()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(gps_msgs REQUIRED)
find_package(gz-common5 REQUIRED COMPONENTS graphics)
find_package(gz-transport13 REQUIRED)
find_package(gz-math7 REQUIRED)
find_package(gz-plugin2 REQUIRED COMPONENTS register)
find_package(gz-sim8 REQUIRED)
find_package(PkgConfig REQUIRED)
pkg_check_modules(GZ_MSGS10 REQUIRED gz-msgs10)
find_package(wr2_ocean REQUIRED)

add_library(wr2_ocean_physics SHARED
        src/wr2_gz_plugins/ocean_system.cc
        src/wr2_gz_plugins/vehicle_hydrodynamics.cc
        src/wr2_gz_plugins/thruster.cc
        src/wr2_gz_plugins/gps.cc
)
target_include_directories(wr2_ocean_physics PUBLIC include ${GZ_COMMON5_INCLUDE_DIRS})
target_link_libraries(wr2_ocean_physics
        wr2_ocean::wr2_ocean
        gz-plugin2::gz-plugin2
        gz-common5::gz-common5
        gz-common5::graphics
        gz-transport13::gz-transport13
        gz-msgs10::gz-msgs10
        gz-math7::gz-math7
)
ament_target_dependencies(wr2_ocean_physics gz-sim8 rclcpp sensor_msgs gps_msgs)
target_compile_options(wr2_ocean_physics PRIVATE -O2)
install(TARGETS wr2_ocean_physics LIBRARY DESTINATION lib)

ament_environment_hooks("${CMAKE_CURRENT_SOURCE_DIR}/hooks/wr2_gz_plugins.dsv.in")
ament_environment_hooks("${CMAKE_CURRENT_SOURCE_DIR}/hooks/wr2_gz_plugins.sh.in")

install(DIRECTORY description DESTINATION share/${PROJECT_NAME})

ament_package()
