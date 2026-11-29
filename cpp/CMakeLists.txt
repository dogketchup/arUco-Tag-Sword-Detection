cmake_minimum_required(VERSION 3.16)
project(shinai_tracker CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# OpenCV 4.6 (Ubuntu 24.04 libopencv-dev) needs the contrib aruco module; OpenCV >= 4.7 has it in objdetect.
find_package(Threads REQUIRED)
find_package(OpenCV REQUIRED COMPONENTS core imgproc calib3d videoio highgui objdetect OPTIONAL_COMPONENTS aruco)
if(OpenCV_VERSION VERSION_LESS 4.7 AND NOT OpenCV_aruco_FOUND)
  message(FATAL_ERROR "OpenCV ${OpenCV_VERSION} without the aruco module: install libopencv-contrib-dev or use OpenCV >= 4.7")
endif()

get_filename_component(SHINAI_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/.." ABSOLUTE)

add_library(shinai_tracker src/tracker.cpp)
target_include_directories(shinai_tracker PUBLIC include)
target_link_libraries(shinai_tracker PUBLIC ${OpenCV_LIBS} Threads::Threads)

add_executable(shinai_track src/main.cpp)
target_compile_definitions(shinai_track PRIVATE SHINAI_ROOT="${SHINAI_ROOT}")
target_link_libraries(shinai_track PRIVATE shinai_tracker)
