// Copyright (c) 2020 Huawei Technologies Co., Ltd
// All rights reserved.
//
// Licensed under the BSD 3-Clause License  (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// https://opensource.org/licenses/BSD-3-Clause
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include <torch/csrc/utils/pybind.h>
#include <torch/csrc/utils/npu_lazy_init.h>

#include "torch_npu/csrc/framework/graph/execute/GraphExecutor.h"

void THNPGraph_init(PyObject *module) {
  auto py_module = py::reinterpret_borrow<py::module>(module);
  py_module.def("_make_ascend_graph_from_mhlo",
                [](const std::string &mlir_hlo) {
                  torch::utils::npu_lazy_init();
                  uint32_t graph_id = 0;
                  {
                    pybind11::gil_scoped_release no_gil;
                    graph_id = at_npu::native::GraphExecutor::GetInstance()
                        .MakeAscendGraphFromMhlo(mlir_hlo);
                  }
                  return graph_id;
                });

  py_module.def("_run_ascend_graph_async",
                [](const uint32_t graph_id, std::vector<at::Tensor> &inputs) {
                  torch::utils::npu_lazy_init();
                  std::vector<at::Tensor> ret;
                  {
                    pybind11::gil_scoped_release no_gil;
                    ret = at_npu::native::GraphExecutor::GetInstance()
                        .RunAscendGraphAsync(graph_id, inputs);
                  }
                  return ret;
                });
}