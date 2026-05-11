FILE(GLOB _INDUCTOR_SRCS
         *.cpp
         aoti_runner/*.cpp
         aoti_torch/*.cpp
<<<<<<< HEAD
=======
         aoti_package/*.cpp
         dvm/*.cpp
>>>>>>> origin/v2.7.1
         mlir/*.cpp)

LIST(APPEND INDUCTOR_SRCS ${_INDUCTOR_SRCS})

# Pass to parent
<<<<<<< HEAD
set(INDUCTOR_SRCS ${INDUCTOR_SRCS} PARENT_SCOPE)
=======
set(INDUCTOR_SRCS ${INDUCTOR_SRCS} PARENT_SCOPE)
>>>>>>> origin/v2.7.1
