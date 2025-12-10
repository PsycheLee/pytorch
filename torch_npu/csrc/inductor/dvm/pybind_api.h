// Copyright (c) 2025 Huawei Technologies Co., Ltd
// All rights reserved.
//
// Licensed under the BSD 3-Clause License  (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#ifndef _DVM_PYBIND_API_H_
#define _DVM_PYBIND_API_H_
#include <memory>
#include <vector>
#include "torch_npu/csrc/inductor/dvm/dvm.h"
#include <torch/csrc/jit/python/pybind.h>
#include <torch/csrc/python_headers.h>
#include "torch_npu/csrc/framework/utils/OpPreparation.h"

namespace dvm {
class NDObjectPy {
public:
  explicit NDObjectPy(NDObject *obj) : obj_(obj) {}
  NDObject *Get() const { return obj_; }

private:
  NDObject *obj_;
};

struct NDSymInt {
  explicit NDSymInt(int64_t data) : data_(data) {}
  int64_t data_;
};

using NDOpPyPtr = std::shared_ptr<NDObjectPy>;
using NDSymIntPtr = std::shared_ptr<NDSymInt>;

class KernelPy {
public:
  KernelPy(const KernelType &kernel_type);
  ~KernelPy();

  virtual py::object Load(at::IntArrayRef shape, at::ScalarType dtype);
  virtual py::object ViewLoad(at::IntArrayRef shape,
                      at::IntArrayRef stride, at::ScalarType dtype);
  py::object Store(py::object obj, py::object dtype);
  void SetStoreInplace(py::object store);
  template<UnaryOpType op_type>
  py::object Unary(py::object input);
  template<BinaryOpType op_type>
  py::object Binary(py::object lhs, py::object rhs);
  py::object Broadcast(py::object input, py::object shape);
  py::object BroadcastScalar(py::object scalar,
                             py::object shape,
                             at::ScalarType dtype);
  py::object Reshape(py::object input, py::object shape);
  py::object Cast(py::object input, at::ScalarType dtype);
  template <ReduceOpType op_type>
  py::object Reduce(py::object input, py::object dims,
                    bool keepdims);
  py::object Select(py::object cond, py::object lhs, py::object rhs);
  py::object ElementAny(py::object input);
  py::object Copy(py::object input);
  py::object OneHot(py::object indices, int depth, int axis,
                    c10::Scalar on_value, c10::Scalar off_value,
                    at::ScalarType dtype);
  py::object MatMul(py::object lhs, py::object rhs, bool trans_a, bool trans_b,
                    py::object bias);
  py::object GroupedMatMul(py::object lhs, py::object rhs, bool trans_a,
                           bool trans_b, py::object bias, py::object group_list,
                           int64_t group_type, int64_t group_list_type);
  void ParallelNext();
  at::ScalarType GetDtype(py::object op);

  void Reset();
  void CodeGen();

  void SetKernelInfo(const std::string &op_name, const std::string &op_fullname,
                     const std::vector<bool> &contiguity_flags) {
    contiguity_flags_ = contiguity_flags;
    op_name_ = op_name;
    op_fullname_ = op_fullname;
    kernel_.SetOpName(op_name_.c_str(), op_fullname_.c_str());
  }

  int Launch(void** addr, aclrtStream stream);
  virtual void Run(py::args args);
  std::string DisAssemble();
  std::string DumpGraph();

  static void SetDeterm(bool enable) { SetDeterministic(enable); }
  static void SetTuning(bool enable) { SetOnlineTuning(enable); }
  virtual ShapeRef *SymIntArraytoShapeRef(py::object shape);
  ShapeRef *SymIntArraytoShapeRef(at::IntArrayRef shape_array);
  py::object CreateOutputs(const at::TensorOptions &options);

  struct ShapeWithRef : public ShapeRef {
    enum { MAX_SIZE = 8 };
    ShapeWithRef(size_t sz) {
      data = shape_data;
      size = sz;
    }
    int64_t shape_data[MAX_SIZE];
  };

  struct LoadShapeRef {
    ShapeRef shape;
    ShapeRef stride;
  };

protected:
  LoadShapeRef *GetDynLoadShapeRef(size_t dim_size);
  Kernel kernel_;
  RelocTable reloc_table_;

  std::vector<ShapeWithRef *> shapes_;
  std::vector<LoadShapeRef *> dyn_load_shapes_;
  std::vector<NDObject *> loads_;
  std::vector<NDObject *> stores_;
  std::vector<bool> contiguity_flags_;
  size_t ws_size_;
  std::string op_name_;
  std::string op_fullname_;
  bool empty_input_{true};
};

class GraphSplitBase {
public:
  void SetupRelocs(const std::vector<NDObject *> &loads,
                   const std::vector<NDObject *> &stores) {
    relocs_.resize(loads.size() + stores.size());
    RelocEntry *reloc = relocs_.data();
    for (auto op : loads) {
      reloc->io = op;
      reloc->addr = nullptr;
      ++reloc;
    }
    for (auto op : stores) {
      reloc->io = op;
      reloc->addr = nullptr;
      ++reloc;
    }
  }
  int Launch(Kernel *kernel_, void **addr, aclrtStream stream);
  void *AllocWorkspaceImpl(uint64_t size) {
    auto tensor =
        wss_.emplace_back(at_npu::native::allocate_workspace(size, stream_));
    return const_cast<void *>(tensor.storage().data());
  }

  template <typename Impl>
  static void *WsAllocThunk(uint64_t size, void *user_data) {
    return static_cast<Impl *>(user_data)->AllocWorkspace(size);
  }

protected:
  std::vector<RelocEntry> relocs_;
  std::vector<at::Tensor> wss_;
  aclrtStream stream_;
};
class DynKernelPy : public KernelPy {
public:
  DynKernelPy(const KernelType &kernel_type) : KernelPy(kernel_type) {}
  py::object Load(at::IntArrayRef shape, at::ScalarType dtype) override;
  py::object ViewLoad(at::IntArrayRef shape, at::IntArrayRef stride,
                      at::ScalarType dtype) override;
  void Run(py::args args) override;
  ShapeRef *SymIntArraytoShapeRef(py::object shape) override;

  py::object MakeNDSymInt() {
    return py::cast(sym_input_.emplace_back(std::make_shared<NDSymInt>(-1)));
  }

  struct DynamicInfo {
    std::vector<void *> addr;
    std::vector<int64_t> symint;
    std::vector<std::vector<int64_t>> shape;
    std::vector<std::vector<int64_t>> strides;
  };

protected:
  std::vector<NDSymIntPtr> sym_input_;
  std::vector<NDSymIntPtr> const_input_;
  std::vector<std::vector<NDSymIntPtr>> sym_shape_;
};

class GraphSplitKernelPy : public KernelPy, public GraphSplitBase {
public:
  GraphSplitKernelPy() : KernelPy(KernelType::kStaticSplitW) {}
  void Setup();
  py::object Call(py::args inputs);
};

class DynGraphSplitKernelPy : public DynKernelPy, public GraphSplitBase {
public:
  DynGraphSplitKernelPy() : KernelPy(KernelType::kDynSplitW) {}
  void Setup();
  py::object Call(py::args inputs);
};
} // namespace dvm
#endif // _DVM_PYBIND_API_H_
