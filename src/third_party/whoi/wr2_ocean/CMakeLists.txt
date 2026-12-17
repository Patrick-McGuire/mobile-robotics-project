cmake_minimum_required(VERSION 3.22)
project(wr2_ocean)

if (CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    add_compile_options(-Wall -Wextra -Wpedantic)
endif ()

# The ocean model and hull forces every wr2 physics plugin uses (waves, currents, wind, buoyancy).
# Its own package so a backend with no gazebo (headless fast-time, HoloOcean) can build it alone:
# gz-math and yaml-cpp are all it needs.
find_package(ament_cmake REQUIRED)
find_package(gz-math7 REQUIRED)
find_package(yaml-cpp REQUIRED)

add_library(wr2_ocean SHARED src/ocean_model.cc src/hull.cc)
target_include_directories(wr2_ocean PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>)
target_link_libraries(wr2_ocean PUBLIC gz-math7::gz-math7 PRIVATE yaml-cpp)
# The hull pressure integration runs every physics step on hundreds of points: optimize it even in Debug builds
# (a -O0 build cost ~1 ms per vehicle per step, the whole real time budget). Debug info is kept.
target_compile_options(wr2_ocean PRIVATE -O2)

install(DIRECTORY include/ DESTINATION include)
install(TARGETS wr2_ocean EXPORT export_wr2_ocean
        LIBRARY DESTINATION lib
        ARCHIVE DESTINATION lib
        RUNTIME DESTINATION bin)
ament_export_targets(export_wr2_ocean HAS_LIBRARY_TARGET)
ament_export_dependencies(gz-math7)


ament_package()
