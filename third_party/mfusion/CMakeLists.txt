# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

cmake_minimum_required(VERSION 3.18)
project(mfusion)

# Use the mfusion submodule
set(MFUSION_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/mfusion/mfusion)

# Add custom command to build mfusion in place (without installing wheel)
add_custom_command(
  OUTPUT ${MFUSION_ROOT}/build/python_packages/mfusion
  COMMAND ${MFUSION_ROOT}/build.sh -k -j$(nproc)
  WORKING_DIRECTORY ${MFUSION_ROOT}
  DEPENDS ${MFUSION_ROOT}/build.sh
  COMMENT "Building MFUSION in place"
  VERBATIM
)

# Create custom target for mfusion build
add_custom_target(mfusion_build DEPENDS ${MFUSION_ROOT}/build/python_packages/mfusion)

# Copy the built mfusion package to dynamo directory
add_custom_command(
  OUTPUT ${CMAKE_INSTALL_PREFIX}/../dynamo/mfusion
  COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_INSTALL_PREFIX}/../dynamo/mfusion
  COMMAND ${CMAKE_COMMAND} -E copy_directory ${MFUSION_ROOT}/build/python_packages/mfusion ${CMAKE_INSTALL_PREFIX}/../dynamo/mfusion
  DEPENDS mfusion_build
  COMMENT "Copying MFUSION Python package to dynamo directory"
  VERBATIM
)

add_custom_target(copy_mfusion_pyfiles DEPENDS ${CMAKE_INSTALL_PREFIX}/../dynamo/mfusion)
