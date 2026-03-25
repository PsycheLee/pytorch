#include <torch/csrc/utils/pybind.h>
#include "torch_npu/csrc/core/npu/interface/AclInterface.h"

namespace torch_npu::npu::shared {

void initNpurtBindings(PyObject* module) {
    auto m = py::handle(module).cast<py::module>();
    auto npurt = m.def_submodule("_npurt", "libnpurt.so bindings");

    npurt.def(
        "npuHostRegister",
        [](uintptr_t ptr, size_t size, unsigned int flags) -> int {
            py::gil_scoped_release no_gil;
            return c10_npu::acl::AclrtHostRegisterV2((void*)ptr, size, flags);
        });

    npurt.def(
        "npuHostUnregister",
        [](uintptr_t ptr) -> int {
            py::gil_scoped_release no_gil;
            return c10_npu::acl::AclrtHostUnregister((void*)ptr);
        });

    npurt.def(
        "npuStreamCreate",
        [](uintptr_t ptr) -> int {
            py::gil_scoped_release no_gil;
            return c10_npu::acl::AclrtCreateStream((aclrtStream*)ptr);
        });

    npurt.def(
        "npuStreamDestroy",
        [](uintptr_t ptr) -> int {
            py::gil_scoped_release no_gil;
            return c10_npu::acl::AclrtDestroyStream((aclrtStream)ptr);
        });
}

} // namespace torch_npu::npu::shared