# DVM (Device Virtual Machine) build configuration
# Reference: mindspore/cmake/dvm.cmake
#
# DVM source must be available. Either:
#   1. Place dvm source at ${PROJECT_SOURCE_DIR}/dvm/ (e.g. git submodule)
#   2. Specify -DDVM_DIR=/path/to/dvm on cmake command line
#
# DVM's Makefile compiles .cc sources with g++ and uses prebuild hardware
# binaries (g_vkernel_*_bin) from dvm's own prebuild/ directory via PRE_ASCEND=1,
# since the .cce files require ccec compiler which is not available in CI.

if(NOT DEFINED DVM_DIR)
    if(EXISTS ${PROJECT_SOURCE_DIR}/dvm/Makefile)
        set(DVM_DIR ${PROJECT_SOURCE_DIR}/dvm)
    endif()
endif()

if(NOT DEFINED DVM_DIR)
    message(WARNING "DVM: source directory not found, DVM disabled. "
            "Set -DDVM_DIR=/path/to/dvm or place dvm source at ${PROJECT_SOURCE_DIR}/dvm/")
    return()
endif()

message(STATUS "DVM_DIR: ${DVM_DIR}")

# Include DVM headers from source
include_directories(${DVM_DIR}/include)

# Build libdvm.a from source
set(DVM_BUILD_DIR ${CMAKE_BINARY_DIR}/dvm)
set(DVM_LIB_NAME "libdvm.a")
set(DVM_LIB ${DVM_BUILD_DIR}/${DVM_LIB_NAME})

# PRE_ASCEND=1: use dvm's own prebuild hardware binaries (g_vkernel_*_bin)
# since ccec compiler is not available in torch_npu CI
set(DVM_MAKE_ARGS "PRE_ASCEND=1")
if(CMAKE_BUILD_TYPE STREQUAL "Debug")
    set(DVM_MAKE_ARGS "${DVM_MAKE_ARGS} dbg=1")
endif()

set(DVM_MAKE_ENV "ASCEND_PATH=${ASCEND_PATH}")
if("${ASCEND_PATH}" MATCHES "/cann$")
    list(APPEND DVM_MAKE_ENV "CANN_VER_85=1")
endif()

message(STATUS "DVM_LIB: ${DVM_LIB}")
message(STATUS "DVM_BUILD_DIR: ${DVM_BUILD_DIR}")
message(STATUS "DVM_MAKE_ARGS: ${DVM_MAKE_ARGS}")
message(STATUS "DVM_MAKE_ENV: ${DVM_MAKE_ENV}")

file(GLOB_RECURSE DVM_DEPENDS
        ${DVM_DIR}/Makefile
        ${DVM_DIR}/src/*.cce
        ${DVM_DIR}/src/*.cc
        ${DVM_DIR}/src/*.h
        ${DVM_DIR}/include/*.h
)

add_custom_command(
        OUTPUT ${DVM_LIB}
        COMMAND ${CMAKE_COMMAND} -E remove_directory ${DVM_BUILD_DIR}
        COMMAND ${CMAKE_COMMAND} -E make_directory ${DVM_BUILD_DIR}
        COMMAND ${CMAKE_COMMAND} -E copy_directory ${DVM_DIR} ${DVM_BUILD_DIR}
        COMMAND find ${DVM_BUILD_DIR} -name "*.a" -delete
        COMMAND find ${DVM_BUILD_DIR} -name "*.o" -delete
        COMMAND find ${DVM_BUILD_DIR} -name "*.so" -delete
        COMMAND cd ${DVM_BUILD_DIR} && env ${DVM_MAKE_ENV} make ${DVM_MAKE_ARGS} ${DVM_LIB_NAME}
        DEPENDS ${DVM_DEPENDS}
        COMMENT "Compiling DVM library"
)
add_custom_target(dvm ALL DEPENDS ${DVM_LIB})
