set(PROFILER_NAME npu_profiler)

set(DEFAULT_ASCEND_HOME_PATH "/usr/local/Ascend/ascend_toolkit/latest")
if(DEFINED ENV{ASCEND_HOME_PATH})
    message("ASCEND_HOME_PATH: $ENV{ASCEND_HOME_PATH}")
    set(DEFAULT_ASCEND_HOME_PATH $ENV{ASCEND_HOME_PATH})
else()
    message("NOT DEFINED ASCEND_HOME_PATH VARIABLES")
endif()

FILE(GLOB NPU_PROF_SRCS
    common/*.cpp
    src/*.cpp
)

set(NPU_PROF_INC
    ${CMAKE_CURRENT_SOURCE_DIR}/inc
)

add_library(${PROFILER_NAME} SHARED
    ${NPU_PROF_SRCS}
)

target_include_directories(${PROFILER_NAME} PRIVATE
    ${NPU_PROF_INC}
    ${DEFAULT_ASCEND_HOME_PATH}/include
)

target_link_directories(${PROFILER_NAME} PRIVATE
    ${DEFAULT_ASCEND_HOME_PATH}/lib64
)

target_link_libraries(${PROFILER_NAME} PRIVATE torch_cpu pthread mspti ascendcl)

target_compile_options(${PROFILER_NAME} PRIVATE
    ${TORCH_CXX_FLAGS}
)
