cmake_minimum_required(VERSION 3.18 FATAL_ERROR)

if(NOT DEFINED TORCHAIR_TARGET_PYTHON)
  message(FATAL_ERROR, "torchair target python path is not defined")
endif()

if(NOT DEFINED TORCHAIR_INSTALL_PREFIX)
  message(FATAL_ERROR, "torchair install prefix is not defined")
endif()

set(TORCHAIR_BASE ${CMAKE_CURRENT_LIST_DIR}/torchair)
set(TORCHAIR_COPY_STAMP ${CMAKE_CURRENT_BINARY_DIR}/copy_torchair_pyfiles.stamp)

add_custom_command(
        OUTPUT ${TORCHAIR_COPY_STAMP}
        COMMAND export NO_ASCEND_SDK=1 && export TARGET_PYTHON_PATH=${TORCHAIR_TARGET_PYTHON} && cd ${TORCHAIR_BASE} && bash configure
        COMMAND chmod +x ${CMAKE_CURRENT_LIST_DIR}/install.sh
        COMMAND bash ${CMAKE_CURRENT_LIST_DIR}/install.sh ${TORCHAIR_INSTALL_PREFIX}
        COMMAND ${CMAKE_COMMAND} -E touch ${TORCHAIR_COPY_STAMP}
        DEPENDS ${CMAKE_CURRENT_LIST_DIR}/install.sh
        COMMENT "Copy torchair python files to ${TORCHAIR_INSTALL_PREFIX}"
        VERBATIM)

add_custom_target(copy_torchair_pyfiles DEPENDS ${TORCHAIR_COPY_STAMP})
