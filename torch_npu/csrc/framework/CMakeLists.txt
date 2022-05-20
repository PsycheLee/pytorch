FILE(GLOB _FRAMEWORK_SRCS
    *.cpp
    aoe/*.cpp
    contiguous/*.cpp
    interface/*.cpp
    utils/*.cpp)

LIST(APPEND FRAMEWORK_SRCS ${_FRAMEWORK_SRCS})

if(USE_NPU_GRAPH)
    FILE(GLOB _GRAPH_SRCS
        graph/*.cpp
        graph/cache/*.cpp
        graph/construct/*.cpp
        graph/execute/*.cpp
        graph/scalar/*.cpp
        graph/util/*.cpp)
    LIST(APPEND FRAMEWORK_SRCS ${_GRAPH_SRCS})
endif()

# Pass to parent
set(FRAMEWORK_SRCS ${FRAMEWORK_SRCS} PARENT_SCOPE)