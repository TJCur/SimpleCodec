cmake_minimum_required(VERSION 3.10)
project(SimpleVideoCodec)

# 1. Set C++ standard (Codec work often needs C++17 or C++20 for performance)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 2. Find the OpenCV package
# This replaces all the manual clicking in Visual Studio properties
find_package(OpenCV REQUIRED)

# Load the PkgConfig module
find_package(PkgConfig REQUIRED)

# Use PkgConfig to find lz4
pkg_check_modules(LZ4 REQUIRED liblz4)

# 3. Tell CMake where your source files are
add_executable(curCodec main.cpp SimpleCodec.cpp CodecIO.cpp)
# 4. Link OpenCV to your project
target_link_libraries(curCodec ${OpenCV_LIBS} ${LZ4_LIBRARIES})
# This tells VS and other IDEs to start the app in the project root
set_target_properties(curCodec PROPERTIES VS_DEBUGGER_WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")

# 3. Tell CMake where your source files are
add_executable(player player.cpp SimpleCodec.cpp CodecIO.cpp)
# 4. Link OpenCV to your project
target_link_libraries(player ${OpenCV_LIBS} ${LZ4_LIBRARIES})
# This tells VS and other IDEs to start the app in the project root
set_target_properties(player PROPERTIES VS_DEBUGGER_WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")