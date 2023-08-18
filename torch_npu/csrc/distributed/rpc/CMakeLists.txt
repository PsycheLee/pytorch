cmake_minimum_required(VERSION 3.5 FATAL_ERROR)

project(torch_npu_test_tensorpipe LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 14)

## Please make sure the third_party/tensorpipe has build successfully before run this cmake.

set(ROOT_PYTORCH "${CMAKE_CURRENT_SOURCE_DIR}/../../../..")
set(ROOT_TENSORPIPE "${ROOT_PYTORCH}/third_party/tensorpipe")
set(ROOT_TENSORPIPE_BUILD "${ROOT_TENSORPIPE}/build")

include_directories(${ROOT_PYTORCH})
include_directories(${ROOT_TENSORPIPE})
include_directories(${ROOT_TENSORPIPE_BUILD})

add_executable(tensorpipe_availablilty tensorpipe_availablilty.cpp)

target_link_libraries(tensorpipe_availablilty "${ROOT_TENSORPIPE_BUILD}/tensorpipe/libtensorpipe.a")
target_link_libraries(tensorpipe_availablilty "${ROOT_TENSORPIPE_BUILD}/tensorpipe/libtensorpipe_uv.a")