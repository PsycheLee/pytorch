"""
NPU C Shim Code Generator for AOTInductor.

This script generates c_shim_npu.h and c_shim_npu.cpp for the NPU device,
following the same pattern as PyTorch's torchgen/gen_aoti_c_shim.py which
generates c_shim_cuda.h/cpp and c_shim_cpu.h/cpp.

Usage:
    python -m torch_npu.tools.gen_npu_c_shim \
        --native-functions-yaml <path_to_native_functions.yaml> \
        --npu-native-functions-yaml <path_to_npu_native_functions.yaml> \
        --fallback-ops-yaml <path_to_inductor_fallback_ops.py> \
        --output-dir <output_directory>

If no paths are specified, it will try to find them automatically from the
installed PyTorch and torch_npu packages.
"""

from __future__ import annotations

import argparse
import os
import sys
import textwrap
from dataclasses import dataclass
from typing import Sequence

from torchgen.aoti.fallback_ops import inductor_fallback_ops
from torchgen.api.types import DispatcherSignature
from torchgen.api.types.signatures import CppSignature, CppSignatureGroup
from torchgen.context import method_with_native_function
from torchgen.model import (
    Argument,
    BackendIndex,
    BaseTy,
    BaseType,
    DispatchKey,
    FunctionSchema,
    ListType,
    NativeFunction,
    NativeFunctionsGroup,
    OperatorName,
    OptionalType,
    Type,
    Variant,
)
from torchgen.utils import mapMaybe

from torchgen.gen_aoti_c_shim import (
    base_type_to_aten_type,
    base_type_to_c_type,
    base_type_to_callsite_expr,
    convert_arg_type_and_name,
    gen_arguments,
    gen_returns,
    zip_type_and_name,
)


NPU_DEVICE = "npu"

NPU_UNSUPPORTED_OPS = {
    "aten._cudnn_rnn.default",
    "aten._cdist_backward.default",
    "aten._cdist_forward.default",
    "aten._dyn_quant_matmul_4bit.default",
    "aten._dyn_quant_pack_4bit_weight.default",
    "aten._efficient_attention_backward.default",
    "aten._efficient_attention_forward.default",
    "aten._flash_attention_backward.default",
    "aten._flash_attention_forward.default",
    "aten._flash_attention_forward.quantized",
    "aten._pdist_backward.default",
    "aten._pdist_forward.default",
    "aten._scaled_dot_product_cudnn_attention_backward.default",
    "aten._scaled_dot_product_cudnn_attention.default",
    "aten._scaled_dot_product_efficient_attention_backward.default",
    "aten._scaled_dot_product_efficient_attention.default",
    "aten._scaled_dot_product_flash_attention_backward.default",
    "aten._scaled_dot_product_flash_attention_for_cpu_backward.default",
    "aten._scaled_dot_product_flash_attention_for_cpu.default",
    "aten._scaled_dot_product_flash_attention.quantized",
    "aten._scaled_dot_product_fused_attention_overrideable_backward.default",
    "aten._scaled_dot_product_fused_attention_overrideable.default",
    "aten._scaled_grouped_mm.default",
    "aten._scaled_mm.default",
    "aten._scaled_mm.out",
    "aten._weight_int4pack_mm.default",
    "aten._weight_int4pack_mm_with_scales_and_zeros.default",
    "aten._weight_int8pack_mm.default",
    "aten._to_sparse.default",
    "aten._scaled_dot_product_attention_math_for_mps.default",
    "aten._fft_c2c.default",
    "aten._fft_r2c.default",
    "aten._scaled_dot_product_flash_attention_for_cpu_backward.default",
    "aten._scaled_dot_product_flash_attention_for_cpu.default",
}

NPU_EXTRA_SHIM_OPS: dict[str, dict[str, list[str]]] = {
    "aten._adaptive_avg_pool2d_backward.default": {},
    "aten._adaptive_avg_pool2d.default": {},
    "aten._adaptive_avg_pool3d_backward.default": {},
    "aten._adaptive_avg_pool3d.default": {},
    "aten._addmm_activation.default": {},
    "aten._efficientzerotensor.default": {},
    "aten._embedding_bag_dense_backward.default": {},
    "aten._embedding_bag_forward_only.default": {},
    "aten._embedding_bag_per_sample_weights_backward.default": {},
    "aten._embedding_bag.default": {},
    "aten._fused_moving_avg_obs_fq_helper_functional.default": {},
    "aten._fused_moving_avg_obs_fq_helper.default": {},
    "aten._fused_rms_norm.default": {},
    "aten._int_mm.out": {},
    "aten._segment_reduce_backward.default": {},
    "aten._thnn_fused_lstm_cell.default": {},
    "aten._trilinear.default": {},
    "aten.abs.default": {},
    "aten.adaptive_max_pool2d_backward.default": {},
    "aten.adaptive_max_pool2d.default": {},
    "aten.adaptive_max_pool3d_backward.default": {},
    "aten.adaptive_max_pool3d.default": {},
    "aten.add.Scalar": {},
    "aten.add.Tensor": {},
    "aten.addbmm.default": {},
    "aten.addmm.out": {},
    "aten.addmv.default": {},
    "aten.angle.default": {},
    "aten.avg_pool2d_backward.default": {},
    "aten.avg_pool2d.default": {},
    "aten.avg_pool3d_backward.default": {},
    "aten.avg_pool3d.default": {},
    "aten.baddbmm.out": {},
    "aten.bernoulli_.float": {},
    "aten.bernoulli_.Tensor": {},
    "aten.bmm.out": {},
    "aten.bucketize.Tensor": {},
    "aten.cat.default": {},
    "aten.cholesky_inverse.default": {},
    "aten.cholesky_solve.default": {},
    "aten.convolution_backward.default": {},
    "aten.convolution.default": {},
    "aten.cummax.default": {},
    "aten.cummin.default": {},
    "aten.cumprod.default": {},
    "aten.cumsum.default": {},
    "aten.exponential.default": {},
    "aten.fill_.Scalar": {},
    "aten.fractional_max_pool2d_backward.default": {},
    "aten.fractional_max_pool2d.default": {},
    "aten.fractional_max_pool3d_backward.default": {},
    "aten.fractional_max_pool3d.default": {},
    "aten.gcd.default": {},
    "aten.geqrf.default": {},
    "aten.grid_sampler_2d_backward.default": {},
    "aten.hann_window.default": {},
    "aten.histc.default": {},
    "aten.histogram.bin_ct": {},
    "aten.index_put.default": {},
    "aten.index_reduce.default": {},
    "aten.index.Tensor": {},
    "aten.kthvalue.default": {},
    "aten.logcumsumexp.default": {},
    "aten.lu_unpack.default": {},
    "aten.masked_scatter_backward.default": {},
    "aten.masked_scatter.default": {},
    "aten.masked_select.default": {},
    "aten.max_pool2d_with_indices_backward.default": {},
    "aten.max_pool2d_with_indices.default": {},
    "aten.max_pool3d_with_indices_backward.default": {},
    "aten.max_pool3d_with_indices.default": {},
    "aten.max_unpool2d.default": {},
    "aten.max_unpool3d.default": {},
    "aten.median.default": {},
    "aten.mm.out": {},
    "aten.mm.dtype_out": {},
    "aten.mode.default": {},
    "aten.mul.Scalar": {},
    "aten.mul.Tensor": {},
    "aten.nanmedian.default": {},
    "aten.narrow.default": {},
    "aten.native_dropout.default": {},
    "aten.nonzero.default": {},
    "aten.nonzero_static.default": {},
    "aten.normal_functional.default": {},
    "aten.ormqr.default": {},
    "aten.pad.default": {},
    "aten.permute.default": {},
    "aten.polar.default": {},
    "aten.pow.Scalar": {},
    "aten.pow.Tensor_Scalar": {},
    "aten.pow.Tensor_Tensor": {},
    "aten.rand.default": {},
    "aten.rand.generator": {},
    "aten.randint.default": {},
    "aten.randint.generator": {},
    "aten.randint.low_out": {},
    "aten.randint.low": {},
    "aten.randn.default": {},
    "aten.randn.generator": {},
    "aten.randperm.default": {},
    "aten.repeat_interleave.Tensor": {},
    "aten.replication_pad1d_backward.default": {},
    "aten.replication_pad2d_backward.default": {},
    "aten.reshape.default": {},
    "aten.resize_.default": {},
    "aten.resize_as_.default": {},
    "aten.scatter_reduce.two_out": {},
    "aten.scatter.src_out": {},
    "aten.scatter.value_out": {},
    "aten.searchsorted.Scalar": {},
    "aten.searchsorted.Tensor": {},
    "aten.segment_reduce.default": {},
    "aten.set_.source_Tensor": {},
    "aten.slice.Tensor": {},
    "aten.soft_margin_loss_backward.default": {},
    "aten.sort.default": {},
    "aten.sort.stable": {},
    "aten.squeeze.dim": {},
    "aten.topk.default": {},
    "aten.triangular_solve.default": {},
    "aten.uniform.default": {},
    "aten.upsample_bicubic2d_backward.default": {},
    "aten.upsample_linear1d_backward.default": {},
    "aten.upsample_trilinear3d_backward.default": {},
    "aten.view_as_complex.default": {},
    "aten.view_as_real.default": {},
    "aten.view.dtype": {},
}


def get_npu_fallback_ops() -> dict[str, dict[str, list[str]]]:
    npu_ops = {}
    for op_name, version_info in inductor_fallback_ops.items():
        if op_name not in NPU_UNSUPPORTED_OPS:
            npu_ops[op_name] = version_info
    for op_name, version_info in NPU_EXTRA_SHIM_OPS.items():
        if op_name not in npu_ops:
            npu_ops[op_name] = version_info
    return npu_ops


declaration_definition_cache: dict[tuple[str, str, str], tuple[str, str]] = {}


def gen_npu_declaration_and_definition(
    schema: FunctionSchema,
    device: str,
    backend_call: str,
    version_info: dict[str, list[str]],
) -> tuple[str, str]:
    base_name = schema.name.unambiguous_name()

    global declaration_definition_cache
    if (base_name, device, backend_call) in declaration_definition_cache:
        return declaration_definition_cache[(base_name, device, backend_call)]

    indexed_version_info: dict[int, list[str]] = {1: []}
    for ver_str, new_args in sorted(version_info.items()):
        if not ver_str.startswith("v"):
            raise AssertionError(
                f"Version number for {base_name} is {ver_str}, not starting with 'v'"
            )
        try:
            ver_id = int(ver_str[1:])
        except ValueError as e:
            raise AssertionError(
                f"Version number for {base_name} is {ver_str}, not a valid integer after 'v'"
            ) from e
        if ver_id in indexed_version_info:
            raise AssertionError(f"{ver_str} for {base_name} has already been defined")
        indexed_version_info[ver_id] = new_args

    declarations: list[str] = []
    definitions: list[str] = []
    skipped_args: set[str] = set()

    for ver_id, new_args in sorted(indexed_version_info.items(), reverse=True):
        func_name = base_name if ver_id == 1 else f"{base_name}_v{ver_id}"
        if schema.is_out_fn():
            args, callsite_exprs = gen_arguments(
                [*schema.arguments.out, *schema.arguments.flat_non_out], skipped_args
            )
            ret_assignments: list[str] = []
        else:
            args, callsite_exprs = gen_arguments(
                schema.arguments.flat_all, skipped_args
            )
            ret_declarations, ret_assignments = (
                ([], []) if schema.name.name.inplace else gen_returns(schema)
            )
            args.extend(ret_declarations)

        declaration = textwrap.dedent(
            f"AOTITorchError aoti_torch_{device}_{func_name}({', '.join(args)})"
        )

        tmp_result = "auto tmp_result = " if ret_assignments else ""
        indent = "\t\t"
        ret_assignments_str = (
            "\n".join(indent + r for r in ret_assignments) if ret_assignments else ""
        )
        definition = (
            textwrap.dedent(f"""
        {declaration} {{
            AOTI_TORCH_CONVERT_EXCEPTION_TO_ERROR_CODE({{
                {tmp_result}{backend_call}(
                    {", ".join(callsite_exprs)}
                );
        """)
            + ret_assignments_str
            + textwrap.dedent("""
            });
        }
        """)
        )
        skipped_args.update(new_args)
        declarations.append(f"AOTI_TORCH_EXPORT {declaration};")
        definitions.append(definition)

    declaration_definition_cache[(base_name, device, backend_call)] = (
        "\n".join(declarations),
        "\n".join(definitions),
    )
    return declaration_definition_cache[(base_name, device, backend_call)]


def gen_npu_static_dispatch_backend_call(
    f: NativeFunction,
) -> str:
    sig = DispatcherSignature.from_schema(f.func)
    cpp_sigs = CppSignatureGroup.from_native_function(
        f, method=False, fallback_binding=False
    )
    if sig.symint and f.func.has_symint():
        cpp_sig = cpp_sigs.symint_signature
    else:
        cpp_sig = cpp_sigs.signature
    if cpp_sig is None:
        raise AssertionError(f"No cpp signature found for {f.func.name}")

    if sig.symint and f.func.has_symint():
        has_function_variant = Variant.function in f.variants
        if not has_function_variant:
            base_name = cpp_sig.name()
            base_name = base_name.removesuffix("_symint")
            return f"at::symint::{base_name}<c10::SymInt>"

    return f"at::{cpp_sig.name()}"


def get_fallback_op_name(func: NativeFunction) -> str:
    return (
        f"{func.namespace}.{func.func.name.name}.{func.func.name.overload_name}"
        if func.func.name.overload_name
        else f"{func.namespace}.{func.func.name.name}.default"
    )


def gen_npu_c_shim(
    func: NativeFunction,
    version_info: dict[str, list[str]],
    header: bool,
) -> str | None:
    schema = func.func
    device = NPU_DEVICE
    backend_call = gen_npu_static_dispatch_backend_call(func)

    try:
        if header:
            declaration, _ = gen_npu_declaration_and_definition(
                schema, device, backend_call, version_info
            )
            return declaration
        else:
            _, definition = gen_npu_declaration_and_definition(
                schema, device, backend_call, version_info
            )
            return definition
    except NotImplementedError:
        return None


@dataclass(frozen=True)
class NPUShimGenerator:
    npu_fallback_ops: dict[str, dict[str, list[str]]]
    header: bool

    @method_with_native_function
    def __call__(
        self,
        func: NativeFunction,
    ) -> str | None:
        op_name = get_fallback_op_name(func)
        if op_name not in self.npu_fallback_ops:
            return None
        version_info = self.npu_fallback_ops[op_name]
        result = gen_npu_c_shim(
            func,
            version_info,
            self.header,
        )
        return result


def get_header_for_npu(
    func: NativeFunction,
) -> str:
    return f"#include <ATen/ops/{func.root_name}.h>"


def gen_npu_c_shim_header(
    native_functions: Sequence[NativeFunction],
    npu_fallback_ops: dict[str, dict[str, list[str]]],
) -> str:
    body = "\n".join(
        list(
            mapMaybe(
                NPUShimGenerator(
                    npu_fallback_ops,
                    header=True,
                ),
                native_functions,
            )
        )
    )

    warning = """

// WARNING: THIS FILE IS AUTOGENERATED BY torch_npu gen_npu_c_shim.py. DO NOT MODIFY BY HAND.
// See torch_npu/tools/gen_npu_c_shim.py for details"""

    return (
        warning
        + textwrap.dedent("""

        #pragma once

        #include <torch_npu/csrc/inductor/aoti_torch/c/shim.h>

        #ifdef __cplusplus
        extern "C" {
        #endif

        """)
        + body
        + textwrap.dedent("""

        #ifdef __cplusplus
        } // extern "C"
        #endif
        """)
    )


def gen_npu_c_shim_cpp(
    native_functions: Sequence[NativeFunction],
    npu_fallback_ops: dict[str, dict[str, list[str]]],
) -> str:
    body = "\n".join(
        list(
            mapMaybe(
                NPUShimGenerator(
                    npu_fallback_ops,
                    header=False,
                ),
                native_functions,
            )
        )
    )

    fallback_native_functions = []
    for func in native_functions:
        op_name = get_fallback_op_name(func)
        if op_name in npu_fallback_ops:
            fallback_native_functions.append(func)

    headers = []
    for func in fallback_native_functions:
        headers.append(get_header_for_npu(func))
    includes = "\n".join(sorted(set(headers)))

    warning = """

// WARNING: THIS FILE IS AUTOGENERATED BY torch_npu gen_npu_c_shim.py. DO NOT MODIFY BY HAND.
// See torch_npu/tools/gen_npu_c_shim.py for details"""

    return (
        warning
        + textwrap.dedent(f"""

        #include <torch_npu/csrc/inductor/aoti_torch/generated/c_shim_{NPU_DEVICE}.h>
        #include <torch_npu/csrc/inductor/aoti_torch/utils.h>

        #ifndef AT_PER_OPERATOR_HEADERS
        #include <ATen/Functions.h>
        #include <ATen/CompositeExplicitAutogradFunctions.h>
        #include <ATen/CompositeExplicitAutogradNonFunctionalFunctions.h>
        #include <ATen/CompositeImplicitAutogradFunctions.h>
        #else
        """)
        + includes
        + textwrap.dedent("""
        #endif // AT_PER_OPERATOR_HEADERS

        using namespace torch::aot_inductor;

        """)
        + body
    )


def gen_npu_c_shim_files(
    native_functions: Sequence[NativeFunction],
    output_dir: str,
) -> None:
    npu_fallback_ops = get_npu_fallback_ops()

    header_content = gen_npu_c_shim_header(native_functions, npu_fallback_ops)
    cpp_content = gen_npu_c_shim_cpp(native_functions, npu_fallback_ops)

    os.makedirs(output_dir, exist_ok=True)

    header_path = os.path.join(output_dir, f"c_shim_{NPU_DEVICE}.h")
    cpp_path = os.path.join(output_dir, f"c_shim_{NPU_DEVICE}.cpp")

    with open(header_path, "w") as f:
        f.write(header_content)
    print(f"Generated {header_path}")

    with open(cpp_path, "w") as f:
        f.write(cpp_content)
    print(f"Generated {cpp_path}")

    print(f"\nTotal NPU shim ops: {len(npu_fallback_ops)}")
    print(f"  (excluded {len(NPU_UNSUPPORTED_OPS)} CUDA-only ops from upstream)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate NPU C shim files for AOTInductor")
    parser.add_argument(
        "--native-functions-yaml",
        type=str,
        default=None,
        help="Path to native_functions.yaml (auto-detected if not specified)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory (defaults to torch_npu/csrc/inductor/aoti_torch/generated/)",
    )
    args = parser.parse_args()

    try:
        from torchgen.gen import parse_native_functions_yaml
    except ImportError:
        from torchgen.gen import load_native_functions
        parse_native_functions_yaml = None

    if args.native_functions_yaml is None:
        import torch
        torch_dir = os.path.dirname(torch.__file__)
        args.native_functions_yaml = os.path.join(
            torch_dir, "..", "share", "ATen", "native_functions.yaml"
        )

    if args.output_dir is None:
        import torch_npu
        npu_dir = os.path.dirname(torch_npu.__file__)
        args.output_dir = os.path.join(
            npu_dir, "csrc", "inductor", "aoti_torch", "generated"
        )

    if parse_native_functions_yaml is not None:
        native_functions, _ = parse_native_functions_yaml(args.native_functions_yaml)
    else:
        native_functions, _ = load_native_functions(args.native_functions_yaml)

    gen_npu_c_shim_files(native_functions, args.output_dir)


if __name__ == "__main__":
    main()
