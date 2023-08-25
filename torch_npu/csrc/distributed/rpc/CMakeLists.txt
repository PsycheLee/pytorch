cmake_minimum_required(VERSION 3.5 FATAL_ERROR)

project(torch_npu_test_tensorpipe LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 14)

## Please make sure the third_party/tensorpipe has build successfully before run this cmake.

set(TORCH_NPU_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../../")
set(TORCH_NPU_INCLUDE "${TORCH_NPU_ROOT}/include")
set(TORCH_NPU_LIB "${TORCH_NPU_ROOT}/lib")

include_directories(${CMAKE_CURRENT_SOURCE_DIR})
include_directories(${TORCH_NPU_INCLUDE})

add_executable(tensorpipe_availablilty tensorpipe_availablilty.cpp)

target_link_libraries(tensorpipe_availablilty "${TORCH_NPU_LIB}/libtensorpipe.so")
target_link_libraries(tensorpipe_availablilty "${TORCH_NPU_LIB}/libtensorpipe_uv.a")