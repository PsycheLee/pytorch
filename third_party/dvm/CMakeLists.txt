set(DVM_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/dvm)
set(DVM_LIB ${DVM_ROOT}/libdvm.a)

set(DVM_MAKE_ARGS_STR "PRE_BUILD=1")

if (NOT DEFINED PYTHON_INCLUDE_DIR)
  message(FATAL_ERROR "PYTHON_INCLUDE_DIR is not set; cannot locate pybind11 headers.")
endif()

get_filename_component(DVM_PYTHON_INCLUDE_DIR "${PYTHON_INCLUDE_DIR}" ABSOLUTE)
string(REGEX MATCH "python([0-9]+\\.[0-9]+)" DVM_PYTHON_VERSION_MATCH "${DVM_PYTHON_INCLUDE_DIR}")
set(DVM_PYTHON_VERSION "")
if (DVM_PYTHON_VERSION_MATCH)
  set(DVM_PYTHON_VERSION "${CMAKE_MATCH_1}")
endif()

get_filename_component(DVM_PYTHON_INCLUDE_PARENT "${DVM_PYTHON_INCLUDE_DIR}" DIRECTORY)
get_filename_component(DVM_PYTHON_PREFIX "${DVM_PYTHON_INCLUDE_PARENT}" DIRECTORY)

set(DVM_PYBIND11_HINTS "")
if (DVM_PYTHON_VERSION)
  list(APPEND DVM_PYBIND11_HINTS
    "${DVM_PYTHON_PREFIX}/lib/python${DVM_PYTHON_VERSION}/site-packages/pybind11/include"
    "${DVM_PYTHON_PREFIX}/lib64/python${DVM_PYTHON_VERSION}/site-packages/pybind11/include"
  )
endif()
list(APPEND DVM_PYBIND11_HINTS "${DVM_PYTHON_PREFIX}/include")

find_path(DVM_PYBIND11_INCLUDE_DIR pybind11/pybind11.h HINTS ${DVM_PYBIND11_HINTS})
if (NOT DVM_PYBIND11_INCLUDE_DIR)
  message(FATAL_ERROR "Cannot find pybind11 headers from PYTHON_INCLUDE_DIR=${PYTHON_INCLUDE_DIR}. Set DVM_PYBIND11_INCLUDE_DIR or install pybind11.")
endif()

set(DVM_PYBIND11_INCLUDES "-I${PYTHON_INCLUDE_DIR} -I${DVM_PYBIND11_INCLUDE_DIR}")
message(STATUS "DVM_PYBIND11_INCLUDES = ${DVM_PYBIND11_INCLUDES}")

find_program(DVM_MAKE_PROGRAM make)
if (NOT DVM_MAKE_PROGRAM)
  message(FATAL_ERROR "make not found, required to build third_party/dvm/dvm")
endif()

file(GLOB DVM_DEPENDS
  CONFIGURE_DEPENDS
  "${DVM_ROOT}/Makefile"
  "${DVM_ROOT}/env.sh"
  "${DVM_ROOT}/src/*.cc"
  "${DVM_ROOT}/src/*.h"
  "${DVM_ROOT}/include/*.h"
)

set(ACL_INC_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/../acl/inc)
if (EXISTS "${ACL_INC_ROOT}")
  file(GLOB ACL_INC_DIRS LIST_DIRECTORIES true "${ACL_INC_ROOT}/*")
  foreach(acl_inc_dir IN LISTS ACL_INC_DIRS)
    if (IS_DIRECTORY "${acl_inc_dir}")
      file(COPY "${acl_inc_dir}" DESTINATION "${DVM_ROOT}/include")
    endif()
  endforeach()
endif()

add_custom_command(
  OUTPUT ${DVM_LIB}
  COMMAND ${CMAKE_COMMAND} -E env "PYBIND11_INCLUDES=${DVM_PYBIND11_INCLUDES}" /bin/bash -c "source ${DVM_ROOT}/env.sh && ${DVM_MAKE_PROGRAM} -C ${DVM_ROOT} ${DVM_MAKE_ARGS_STR} libdvm.a"
  WORKING_DIRECTORY ${DVM_ROOT}
  DEPENDS ${DVM_DEPENDS}
  COMMENT "Building DVM static library"
  VERBATIM
)

add_custom_target(dvm_build DEPENDS ${DVM_LIB})
add_library(dvm STATIC IMPORTED GLOBAL)
set_target_properties(dvm PROPERTIES IMPORTED_LOCATION ${DVM_LIB})
add_dependencies(dvm dvm_build)
