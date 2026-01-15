FILE(GLOB _INDUCTOR_SRCS
         *.cpp
         aoti_runner/*.cpp
         aoti_torch/*.cpp
         aoti_package/*.cpp)

if (DEFINED BUILD_DVM)
  FILE(GLOB _DVM_SRCS dvm/*.cpp)
  LIST(APPEND _INDUCTOR_SRCS ${_DVM_SRCS})
endif()

LIST(APPEND INDUCTOR_SRCS ${_INDUCTOR_SRCS})

# Pass to parent
set(INDUCTOR_SRCS ${INDUCTOR_SRCS} PARENT_SCOPE)
