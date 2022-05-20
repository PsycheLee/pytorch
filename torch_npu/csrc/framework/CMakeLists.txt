FILE(GLOB _FRAMEWORK_SRCS
    *.cpp
    aoe/*.cpp
    contiguous/*.cpp
    interface/*.cpp
    utils/*.cpp)

LIST(APPEND FRAMEWORK_SRCS ${_FRAMEWORK_SRCS})

if(USE_GRAPH_MODE)
    FILE(GLOB _GRAPH_SRCS
        graph/*.cpp
        graph/cache/*.cpp
        graph/construct/*.cpp
        graph/execute/*.cpp
        graph/scalar/*.cpp
        graph/util/*.cpp)
    LIST(APPEND FRAMEWORK_SRCS ${_FRAMEWORK_SRCS})
endif()

# Pass to parent
set(FRAMEWORK_SRCS ${FRAMEWORK_SRCS} PARENT_SCOPE)