set(DVM_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/dvm)
set(DVM_LIB ${DVM_ROOT}/libdvm.a)

set(DVM_MAKE_ARGS_STR "PRE_BUILD=1")

find_package(pybind11 CONFIG REQUIRED)
message(STATUS "pybind11_INCLUDE_DIRS = ${pybind11_INCLUDE_DIRS}")

set(DVM_PYBIND11_INCLUDES "")
find_package(Python3 COMPONENTS Interpreter)
if (Python3_Interpreter_FOUND)
  execute_process(
    COMMAND ${Python3_EXECUTABLE} -m pybind11 --includes
    OUTPUT_VARIABLE DVM_PYBIND11_INCLUDES
    ERROR_VARIABLE DVM_PYBIND11_INCLUDES_ERR
    RESULT_VARIABLE DVM_PYBIND11_INCLUDES_RESULT
    OUTPUT_STRIP_TRAILING_WHITESPACE
  )
endif()

if (NOT DVM_PYBIND11_INCLUDES OR DVM_PYBIND11_INCLUDES_RESULT)
  set(DVM_PYBIND11_INCLUDE_DIRS "")
  if (DEFINED pybind11_INCLUDE_DIRS)
    set(DVM_PYBIND11_INCLUDE_DIRS "${pybind11_INCLUDE_DIRS}")
  elseif (TARGET pybind11::headers)
    get_target_property(DVM_PYBIND11_INCLUDE_DIRS pybind11::headers INTERFACE_INCLUDE_DIRECTORIES)
  endif()

  if (NOT DVM_PYBIND11_INCLUDE_DIRS)
    message(FATAL_ERROR "pybind11 include dirs not found; check pybind11 config or Python interpreter.")
  endif()

  list(TRANSFORM DVM_PYBIND11_INCLUDE_DIRS PREPEND "-I")
  string(JOIN " " DVM_PYBIND11_INCLUDES ${DVM_PYBIND11_INCLUDE_DIRS})
endif()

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
