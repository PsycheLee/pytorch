#include "torch_npu/csrc/transformer_engine/Init.h"
#ifndef BUILD_LIBTORCH
#include <torch/csrc/utils/object_ptr.h>
#include <torch/csrc/utils/pybind.h>
#endif
#include "torch_npu/csrc/transformer_engine/extension.h"


namespace torch_npu {
namespace te {
struct DTypeConstants {
    static const int float32_value;
    static const int float16_value;
    static const int int8_value;
    static const int int32_value;
    static const int uint8_value;
    static const int int16_value;
    static const int uint16_value;
    static const int uint32_value;
    static const int int64_value;
    static const int uint64_value;
    static const int float64_value;
    static const int bool_value;
    static const int string_value;
    static const int complex64_value;
    static const int complex128_value;
    static const int bfloat16_value;
    static const int int4_value;
    static const int uint1_value;
    static const int complex32_value;
    static const int hifloat8_value;
    static const int float8_e5m2_value;
    static const int float8_e4m3fn_value;
    static const int float8_e8m0_value;
    static const int float6_e3m2_value;
    static const int float6_e2m3_value;
    static const int float4_e2m1_value;
    static const int float4_e1m2_value;
};

const int DTypeConstants::float32_value = static_cast<int>(DType::TE_FLOAT);
const int DTypeConstants::float16_value = static_cast<int>(DType::TE_FLOAT16);
const int DTypeConstants::int8_value = static_cast<int>(DType::TE_INT8);
const int DTypeConstants::int32_value = static_cast<int>(DType::TE_INT32);
const int DTypeConstants::uint8_value = static_cast<int>(DType::TE_UINT8);
const int DTypeConstants::int16_value = static_cast<int>(DType::TE_INT16);
const int DTypeConstants::uint16_value = static_cast<int>(DType::TE_UINT16);
const int DTypeConstants::uint32_value = static_cast<int>(DType::TE_UINT32);
const int DTypeConstants::int64_value = static_cast<int>(DType::TE_INT64);
const int DTypeConstants::uint64_value = static_cast<int>(DType::TE_UINT64);
const int DTypeConstants::float64_value = static_cast<int>(DType::TE_DOUBLE);
const int DTypeConstants::bool_value = static_cast<int>(DType::TE_BOOL);
const int DTypeConstants::string_value = static_cast<int>(DType::TE_STRING);
const int DTypeConstants::complex64_value = static_cast<int>(DType::TE_COMPLEX64);
const int DTypeConstants::complex128_value = static_cast<int>(DType::TE_COMPLEX128);
const int DTypeConstants::bfloat16_value = static_cast<int>(DType::TE_BF16);
const int DTypeConstants::int4_value = static_cast<int>(DType::TE_INT4);
const int DTypeConstants::uint1_value = static_cast<int>(DType::TE_UINT1);
const int DTypeConstants::complex32_value = static_cast<int>(DType::TE_COMPLEX32);
const int DTypeConstants::hifloat8_value = static_cast<int>(DType::TE_HIFLOAT8);
const int DTypeConstants::float8_e5m2_value = static_cast<int>(DType::TE_FLOAT8_E5M2);
const int DTypeConstants::float8_e4m3fn_value = static_cast<int>(DType::TE_FLOAT8_E4M3FN);
const int DTypeConstants::float8_e8m0_value = static_cast<int>(DType::TE_FLOAT8_E8M0);
const int DTypeConstants::float6_e3m2_value = static_cast<int>(DType::TE_FLOAT6_E3M2);
const int DTypeConstants::float6_e2m3_value = static_cast<int>(DType::TE_FLOAT6_E2M3);
const int DTypeConstants::float4_e2m1_value = static_cast<int>(DType::TE_FLOAT4_E2M1);
const int DTypeConstants::float4_e1m2_value = static_cast<int>(DType::TE_FLOAT4_E1M2);

#ifndef BUILD_LIBTORCH
PyObject* te_initExtension(PyObject*, PyObject *)
{
    auto torch_npu_C_module = THPObjectPtr(PyImport_ImportModule("torch_npu._C"));
    if (!torch_npu_C_module) {
        return nullptr;
    }
    auto torch_npu_C_m = py::handle(torch_npu_C_module).cast<py::module>();
    auto m = torch_npu_C_m.def_submodule("_te", "_te bindings");

    py::class_<DTypeConstants>(m, "DType")
        .def_readonly_static("float32", &DTypeConstants::float32_value)
        .def_readonly_static("float16", &DTypeConstants::float16_value)
        .def_readonly_static("int8", &DTypeConstants::int8_value)
        .def_readonly_static("int32", &DTypeConstants::int32_value)
        .def_readonly_static("uint8", &DTypeConstants::uint8_value)
        .def_readonly_static("int16", &DTypeConstants::int16_value)
        .def_readonly_static("uint16", &DTypeConstants::uint16_value)
        .def_readonly_static("uint32", &DTypeConstants::uint32_value)
        .def_readonly_static("int64", &DTypeConstants::int64_value)
        .def_readonly_static("uint64", &DTypeConstants::uint64_value)
        .def_readonly_static("float64", &DTypeConstants::float64_value)
        .def_readonly_static("bool", &DTypeConstants::bool_value)
        .def_readonly_static("string", &DTypeConstants::string_value)
        .def_readonly_static("complex64", &DTypeConstants::complex64_value)
        .def_readonly_static("complex128", &DTypeConstants::complex128_value)
        .def_readonly_static("bfloat16", &DTypeConstants::bfloat16_value)
        .def_readonly_static("int4", &DTypeConstants::int4_value)
        .def_readonly_static("uint1", &DTypeConstants::uint1_value)
        .def_readonly_static("complex32", &DTypeConstants::complex32_value)
        .def_readonly_static("hifloat8", &DTypeConstants::hifloat8_value)
        .def_readonly_static("float8_e5m2", &DTypeConstants::float8_e5m2_value)
        .def_readonly_static("float8_e4m3fn", &DTypeConstants::float8_e4m3fn_value)
        .def_readonly_static("float8_e8m0", &DTypeConstants::float8_e8m0_value)
        .def_readonly_static("float6_e3m2", &DTypeConstants::float6_e3m2_value)
        .def_readonly_static("float6_e2m3", &DTypeConstants::float6_e2m3_value)
        .def_readonly_static("float4_e2m1", &DTypeConstants::float4_e2m1_value)
        .def_readonly_static("float4_e1m2", &DTypeConstants::float4_e1m2_value);

    m.def("cast_to_fp8", &cast_to_fp8, "Cast to FP8", py::call_guard<py::gil_scoped_release>());
    m.def("cast_to_fp8_noalloc", &cast_to_fp8_noalloc, "Cast to FP8",
        py::call_guard<py::gil_scoped_release>());
    m.def("cast_from_fp8", &cast_from_fp8, "Cast from FP8", py::call_guard<py::gil_scoped_release>());

    Py_RETURN_NONE;
}

static PyMethodDef NPUTeMethods[] = { // NOLINT
    {"_te_init", te_initExtension, METH_NOARGS, nullptr},
    {nullptr, nullptr, 0, nullptr}
};
#endif

const std::string TeDataTypeToString(int64_t dType)
{
    const std::map<const DType, const std::string>
        TE_TYPE_TO_STRING_MAP = {
            {DType::TE_FLOAT, "torch_npu.float32"},
            {DType::TE_FLOAT16, "torch_npu.float16"},
            {DType::TE_INT8, "torch_npu.int8"},
            {DType::TE_INT32, "torch_npu.int32"},
            {DType::TE_UINT8, "torch_npu.uint8"},
            {DType::TE_INT16, "torch_npu.int16"},
            {DType::TE_UINT16, "torch_npu.uint16"},
            {DType::TE_UINT32, "torch_npu.uint32"},
            {DType::TE_INT64, "torch_npu.int64"},
            {DType::TE_UINT64, "torch_npu.uint64"},
            {DType::TE_DOUBLE, "torch_npu.float64"},
            {DType::TE_BOOL, "torch_npu.bool"},
            {DType::TE_STRING, "torch_npu.string"},
            {DType::TE_COMPLEX64, "torch_npu.complex64"},
            {DType::TE_COMPLEX128, "torch_npu.complex128"},
            {DType::TE_BF16, "torch_npu.bfloat16"},
            {DType::TE_INT4, "torch_npu.int4"},
            {DType::TE_UINT1, "torch_npu.uint1"},
            {DType::TE_COMPLEX32, "torch_npu.complex32"},
            {DType::TE_HIFLOAT8, "torch_npu.hifloat8"},
            {DType::TE_FLOAT8_E5M2, "torch_npu.float8_e5m2"},
            {DType::TE_FLOAT8_E4M3FN, "torch_npu.float8_e4m3fn"},
            {DType::TE_FLOAT8_E8M0, "torch_npu.float8_e8m0"},
            {DType::TE_FLOAT6_E3M2, "torch_npu.float6_e3m2"},
            {DType::TE_FLOAT6_E2M3, "torch_npu.float6_e2m3"},
            {DType::TE_FLOAT4_E2M1, "torch_npu.float4_e2m1"},
            {DType::TE_FLOAT4_E1M2, "torch_npu.float4_e1m2"}};

    const auto iter = TE_TYPE_TO_STRING_MAP.find(static_cast<DType>(dType));
    return iter != TE_TYPE_TO_STRING_MAP.end() ? iter->second : "Unknown dtype";
}

#ifndef BUILD_LIBTORCH
PyMethodDef* te_functions()
{
    return NPUTeMethods;
}
#endif
}
}
