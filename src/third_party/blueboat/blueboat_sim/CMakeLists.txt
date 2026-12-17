cmake_minimum_required(VERSION 3.5)
project(blueboat_sim)

find_package(ament_cmake REQUIRED)

install(DIRECTORY urdf meshes DESTINATION share/${PROJECT_NAME}/)

ament_package()
