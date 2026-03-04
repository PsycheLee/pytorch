<<<<<<< HEAD
FILE(GLOB _DIST_SRCS *.cpp rpc/*.cpp)
=======
if (DEFINED BUILD_LIBTORCH)
  FILE(GLOB _DIST_SRCS *.cpp)
  # Exclude Python binding files when building libtorch
  list(REMOVE_ITEM _DIST_SRCS "${CMAKE_CURRENT_SOURCE_DIR}/Init.cpp")
else()
  FILE(GLOB _DIST_SRCS *.cpp rpc/*.cpp symm_mem/*.cpp)
endif()
>>>>>>> 9c6c608db (libtorch_npu.so support hccl api)

LIST(APPEND DIST_SRCS ${_DIST_SRCS})

# Pass to parent
set(DIST_SRCS ${DIST_SRCS} PARENT_SCOPE)