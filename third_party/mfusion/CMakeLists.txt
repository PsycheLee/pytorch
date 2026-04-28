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

set(MFUSION_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/mfusion/mfusion)

# Add custom command to build mfusion
add_custom_command(
  OUTPUT ${MFUSION_ROOT}/output
  COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/install.sh
  WORKING_DIRECTORY ${MFUSION_ROOT}
  DEPENDS ${MFUSION_ROOT}/build.sh
  COMMENT "Building MFUSION Python package"
  VERBATIM
)

# Create custom target for mfusion build
add_custom_target(mfusion_build DEPENDS ${MFUSION_ROOT}/output)

# Install the generated wheel package
add_custom_command(
  OUTPUT ${CMAKE_INSTALL_PREFIX}/../dynamo/mfusion
  COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_INSTALL_PREFIX}/../dynamo/mfusion
  COMMAND pip install --target=${CMAKE_INSTALL_PREFIX}/../dynamo/mfusion ${MFUSION_ROOT}/output/*.whl
  DEPENDS mfusion_build
  COMMENT "Installing MFUSION Python package to install directory"
  VERBATIM
)

add_custom_target(copy_mfusion_pyfiles DEPENDS ${CMAKE_INSTALL_PREFIX}/../dynamo/mfusion)
