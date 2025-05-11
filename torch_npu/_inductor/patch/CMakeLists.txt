# CMAKE_PREFIX_PATH=/home/wangmingfa/miniconda3/envs/wz_torch260/lib/python3.9/site-packages/torch/share/cmake cmake -DCMAKE_BUILD_TYPE=Debug ..
# make
cmake_minimum_required(VERSION 3.18 FATAL_ERROR)
project(deberta_aoti)

find_package(Torch REQUIRED)
# npu
include_directories("/usr/local/lib/python3.11/dist-packages/torch_npu/include")
include_directories("/host/zcl/pta_v2.6/libtorch_npu/include")
include_directories("/usr/local/Ascend/ascend-toolkit/latest/x86_64-linux/include")
# include_directories("/usr/local/Ascend/T115/ascend-toolkit/latest/x86_64-linux/include")

link_directories("/host/zcl/aoti_files")
link_directories("/host/zcl/pta_v2.6/libtorch_npu/lib")
link_directories("/usr/local/Ascend/ascend-toolkit/latest/x86_64-linux/lib64")
# link_directories("/usr/local/Ascend/T115/ascend-toolkit/latest/x86_64-linux/lib64")
link_directories("/usr/lib/x86_64-linux-gnu")

message("-----${TORCH_LIBRARIES}")

add_executable(deberta_aoti
    _runner.cpp
    # test_libtorch.cpp
)

SET(CMAKE_BUILD_TYPE "Debug")

## npu
target_link_libraries(deberta_aoti aoti_npu)
target_link_libraries(deberta_aoti aoti_runner_npu)
target_link_libraries(deberta_aoti aoti_npuops)
target_link_libraries(deberta_aoti torch_npu)
target_link_libraries(deberta_aoti ascendcl)

target_link_libraries(deberta_aoti "${TORCH_LIBRARIES}")
set_property(TARGET deberta_aoti PROPERTY CXX_STANDARD 17)