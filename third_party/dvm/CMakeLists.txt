set(DVM_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/dvm)
set(DVM_LIB ${DVM_ROOT}/libdvm.a)

set(DVM_MAKE_ARGS_STR "")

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
  "${DVM_ROOT}/src/*.cce"
  "${DVM_ROOT}/include/*.h"
  "${DVM_ROOT}/scripts/*.py"
)

add_custom_command(
  OUTPUT ${DVM_LIB}
  COMMAND /bin/bash -c "source ${DVM_ROOT}/env.sh && ${DVM_MAKE_PROGRAM} -C ${DVM_ROOT} ${DVM_MAKE_ARGS_STR} libdvm.a"
  WORKING_DIRECTORY ${DVM_ROOT}
  DEPENDS ${DVM_DEPENDS}
  COMMENT "Building DVM static library"
  VERBATIM
)

add_custom_target(dvm_build DEPENDS ${DVM_LIB})
add_library(dvm STATIC IMPORTED GLOBAL)
set_target_properties(dvm PROPERTIES IMPORTED_LOCATION ${DVM_LIB})
add_dependencies(dvm dvm_build)
