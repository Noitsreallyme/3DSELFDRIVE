cmake_minimum_required(VERSION 3.22)
project(sdviz)

# Run android/fetch_ncnn.sh first.
set(ncnn_DIR ${CMAKE_SOURCE_DIR}/ncnn-20261020-android-vulkan/${ANDROID_ABI}/lib/cmake/ncnn)
find_package(ncnn REQUIRED)

add_library(sdviz SHARED sdnet_jni.cpp sdnet.cpp sdlane.cpp opwarp.cpp hash_shim.cpp)
target_compile_options(sdviz PRIVATE -O3 -ffast-math)
target_link_libraries(sdviz ncnn android log jnigraphics)
