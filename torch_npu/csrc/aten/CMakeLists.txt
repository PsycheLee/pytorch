FILE(GLOB _ATEN_SRCS
    *.cpp
    common/*.cpp
    mirror/*.cpp
    ops/*.cpp
    ops/op_api/*.cpp)

FILE(GLOB _EXCLUDE
    VariableTypeEverything.cpp
    ADInplaceOrViewTypeEverything.cpp
    python_functionsEverything.cpp
    RegisterFunctionalizationEverything.cpp)

FOREACH(ITEM ${_EXCLUDE})
    LIST(REMOVE_ITEM _ATEN_SRCS ${CMAKE_CURRENT_SOURCE_DIR}/${ITEM})
ENDFOREACH()
LIST(FILTER _ATEN_SRCS EXCLUDE REGEX "/(VariableTypeEverything|ADInplaceOrViewTypeEverything|python_functionsEverything|RegisterFunctionalizationEverything)\\.cpp$")

if(TORCH_NPU_GENERATED_ATEN_SRCS)
    LIST(APPEND _ATEN_SRCS ${TORCH_NPU_GENERATED_ATEN_SRCS})
    LIST(REMOVE_DUPLICATES _ATEN_SRCS)
endif()

LIST(APPEND ATEN_SRCS ${_ATEN_SRCS})

# Pass to parent
set(ATEN_SRCS ${ATEN_SRCS} PARENT_SCOPE)
