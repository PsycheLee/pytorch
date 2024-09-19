set(MOCKER_NAME npu_mocker)

FILE(GLOB NPU_MOCKER_SRCS
        src/*.cpp
)

set(NPU_MOCKER_INC
        ${CMAKE_CURRENT_SOURCE_DIR}/inc
)

add_library(${MOCKER_NAME} SHARED
        ${NPU_MOCKER_SRCS}
)

target_include_directories(${MOCKER_NAME} PRIVATE
        ${NPU_MOCKER_INC}
)

target_compile_options(${MOCKER_NAME} PRIVATE
        ${TORCH_CXX_FLAGS}
)

target_link_libraries(${MOCKER_NAME} PRIVATE stdc++)
