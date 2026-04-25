# Copyright (c) 2024 Huawei Technologies Co., Ltd
# All rights reserved.
#
# Licensed under the BSD 3-Clause License  (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# https://opensource.org/licenses/BSD-3-Clause
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
NPU C Shim Code Generator for AOTInductor.

Generates c_shim_npu.h and c_shim_npu.cpp for the NPU device,
following the same pattern as PyTorch's torchgen/gen_aoti_c_shim.py
which generates c_shim_cuda.h/cpp and c_shim_cpu.h/cpp.

Also generates *_npu_dispatch.h header files for static dispatch,
since upstream PyTorch only generates *_cuda_dispatch.h and *_cpu_dispatch.h.
These dispatch headers are placed in torch_npu/csrc/aten/ops/ to mirror
the upstream ATen/ops/ directory structure.

Additionally generates NPUFunctions_inl.h which includes all per-operator
dispatch headers, mirroring upstream's CUDAFunctions_inl.h pattern.

Integrated into the torchnpugen codegen pipeline.

Filtering strategy:
  native_functions contains ALL PyTorch native ops (~2000+), not just NPU-supported ones.
  We use two layers of filtering:
  1. inductor_fallback_ops: only ~160 ops need c_shim (the rest are compiled to Triton kernels)
  2. backend_indices[NPU]: only generate c_shim for ops that NPU actually supports
     This automatically excludes CUDA-only ops like _cudnn_rnn, _scaled_mm, etc.
     without needing a manual NPU_UNSUPPORTED_OPS blacklist.

Static dispatch:
  Following upstream pattern, we use at::npu::* instead of at::* to bypass the dispatcher
  and directly call NPU backend kernels for better performance.
"""

from __future__ import annotations

import os
import textwrap
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set, Union

from torchgen.aoti.fallback_ops import inductor_fallback_ops
from torchgen.context import method_with_native_function
from torchgen.gen import FileManager
from torchgen.model import (
    BackendIndex,
    DispatchKey,
    FunctionSchema,
    NativeFunction,
    NativeFunctionsGroup,
)
from torchgen.selective_build.selector import SelectiveBuilder
from torchgen.utils import Target, mapMaybe, concatMap
import torchgen.dest as dest

from torchgen.gen_aoti_c_shim import (
    gen_arguments,
    gen_returns,
    gen_static_dispatch_backend_call,
)


NPU_DEVICE = "npu"

NPU_DISPATCH_KEYS = {}


def _is_npu_supported_op(
    func: NativeFunction,
    backend_indices: Dict[DispatchKey, BackendIndex],
) -> bool:
    for dk in NPU_DISPATCH_KEYS:
        if dk in backend_indices:
            if func.func.name in backend_indices[dk].index:
                return True
    return False


def _get_backend_index_for_npu(
    func: NativeFunction,
    backend_indices: Dict[DispatchKey, BackendIndex],
) -> Optional[BackendIndex]:
    for dk in NPU_DISPATCH_KEYS:
        if dk in backend_indices:
            if backend_indices[dk].has_kernel(func):
                return backend_indices[dk]
    if DispatchKey.CompositeExplicitAutograd in backend_indices:
        if backend_indices[DispatchKey.CompositeExplicitAutograd].has_kernel(func):
            return backend_indices[DispatchKey.CompositeExplicitAutograd]
    if DispatchKey.CompositeExplicitAutogradNonFunctional in backend_indices:
        if backend_indices[DispatchKey.CompositeExplicitAutogradNonFunctional].has_kernel(func):
            return backend_indices[DispatchKey.CompositeExplicitAutogradNonFunctional]
    if DispatchKey.CompositeImplicitAutograd in backend_indices:
        if backend_indices[DispatchKey.CompositeImplicitAutograd].has_kernel(func):
            return backend_indices[DispatchKey.CompositeImplicitAutograd]
    return None


def get_npu_fallback_ops() -> Dict[str, Dict[str, List[str]]]:
    npu_ops = {}
    for op_name, version_info in inductor_fallback_ops.items():
        npu_ops[op_name] = version_info
    return npu_ops


_declaration_definition_cache: Dict = {}


def _gen_npu_declaration_and_definition(
    schema: FunctionSchema,
    device: str,
    backend_call: str,
    version_info: Dict[str, List[str]],
) -> tuple:
    base_name = schema.name.unambiguous_name()

    global _declaration_definition_cache
    if (base_name, device, backend_call) in _declaration_definition_cache:
        return _declaration_definition_cache[(base_name, device, backend_call)]

    indexed_version_info = {1: []}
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

    declarations = []
    definitions = []
    skipped_args = set()

    for ver_id, new_args in sorted(indexed_version_info.items(), reverse=True):
        func_name = base_name if ver_id == 1 else f"{base_name}_v{ver_id}"
        if schema.is_out_fn():
            args, callsite_exprs = gen_arguments(
                [*schema.arguments.out, *schema.arguments.flat_non_out], skipped_args
            )
            ret_assignments = []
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

    _declaration_definition_cache[(base_name, device, backend_call)] = (
        "\n".join(declarations),
        "\n".join(definitions),
    )
    return _declaration_definition_cache[(base_name, device, backend_call)]


def _get_fallback_op_name(func: NativeFunction) -> str:
    return (
        f"{func.namespace}.{func.func.name.name}.{func.func.name.overload_name}"
        if func.func.name.overload_name
        else f"{func.namespace}.{func.func.name.name}.default"
    )


def _gen_npu_c_shim(
    func: NativeFunction,
    version_info: Dict[str, List[str]],
    backend_indices: Dict[DispatchKey, BackendIndex],
    header: bool,
) -> Optional[str]:
    schema = func.func
    device = NPU_DEVICE
    backend_index = _get_backend_index_for_npu(func, backend_indices)
    backend_call = gen_static_dispatch_backend_call(func, backend_index)

    try:
        if header:
            declaration, _ = _gen_npu_declaration_and_definition(
                schema, device, backend_call, version_info
            )
            return declaration
        else:
            _, definition = _gen_npu_declaration_and_definition(
                schema, device, backend_call, version_info
            )
            return definition
    except NotImplementedError:
        return None


def _get_dispatch_header_path(
    func: NativeFunction,
    backend_index: Optional[BackendIndex],
) -> str:
    if backend_index is None:
        return f"#include <ATen/ops/{func.root_name}.h>"
    dispatch_ns = backend_index.dispatch_key.lower()
    return f"#include <torch_npu/csrc/aten/ops/{func.root_name}_{dispatch_ns}_dispatch.h>"


@dataclass(frozen=True)
class NPUShimGenerator:
    npu_fallback_ops: Dict[str, Dict[str, List[str]]]
    backend_indices: Dict[DispatchKey, BackendIndex]
    header: bool

    @method_with_native_function
    def __call__(self, func: NativeFunction) -> Optional[str]:
        op_name = _get_fallback_op_name(func)
        if op_name not in self.npu_fallback_ops:
            return None
        if not _is_npu_supported_op(func, self.backend_indices):
            return None
        version_info = self.npu_fallback_ops[op_name]
        return _gen_npu_c_shim(func, version_info, self.backend_indices, self.header)


def gen_npu_dispatch_headers(
    ops_fm: FileManager,
    native_functions: Sequence[NativeFunction],
    grouped_native_functions: Sequence[Union[NativeFunction, NativeFunctionsGroup]],
    backend_indices: Dict[DispatchKey, BackendIndex],
) -> List[str]:
    """
    Generate per-operator dispatch header files (*_npu_dispatch.h) for NPU.

    This mirrors upstream's gen_per_operator_headers which generates
    *_cuda_dispatch.h and *_cpu_dispatch.h in ATen/ops/.

    Uses dest.RegisterDispatchKey with Target.NAMESPACED_DECLARATION to
    generate TORCH_API function declarations in at::npu namespace,
    exactly matching upstream's dispatch header format.

    Also generates NPUFunctions_inl.h which includes all per-operator
    dispatch headers, mirroring upstream's CUDAFunctions_inl.h.

    Args:
        ops_fm: FileManager pointing to torch_npu/csrc/aten/ops/
        native_functions: All native functions from YAML parsing
        grouped_native_functions: Grouped native functions for concatMap
        backend_indices: Backend indices mapping dispatch keys to kernels
    """
    generated_headers = []
    selector = SelectiveBuilder.get_nop_selector()

    functions_by_root_name: Dict[str, List[NativeFunction]] = defaultdict(list)
    for fn in native_functions:
        functions_by_root_name[fn.root_name].append(fn)

    grouped_functions_by_root_name: Dict[
        str, List[Union[NativeFunction, NativeFunctionsGroup]]
    ] = defaultdict(list)
    for group in grouped_native_functions:
        name = group.root_name
        grouped_functions_by_root_name[name].append(group)

    for dk in NPU_DISPATCH_KEYS:
        if dk not in backend_indices:
            continue
        backend_index = backend_indices[dk]
        dispatch_ns = backend_index.dispatch_key.lower()
        dispatch_names = []

        for root_name, functions in sorted(functions_by_root_name.items()):
            grouped_functions = grouped_functions_by_root_name.get(root_name, [])

            declarations = list(
                concatMap(
                    dest.RegisterDispatchKey(
                        backend_index,
                        Target.NAMESPACED_DECLARATION,
                        selector,
                        rocm=False,
                        symint=True,
                        class_method_name=None,
                        skip_dispatcher_op_registration=False,
                    ),
                    grouped_functions,
                )
            )

            if len(declarations) == 0:
                continue

            dispatch_names.append(root_name)

            ops_fm.write_with_template(
                f"{root_name}_{dispatch_ns}_dispatch.h",
                "DispatchKeyFunction.h",
                lambda: {
                    "dispatch_namespace": dispatch_ns,
                    "dispatch_namespaced_declarations": declarations,
                },
            )
            generated_headers.append(f"{root_name}_{dispatch_ns}_dispatch.h")

        if dispatch_names:
            ops_fm.write_with_template(
                f"{dk}Functions_inl.h",
                "DispatchKeyFunctions_inl.h",
                lambda: {
                    "dispatch_namespace": dispatch_ns,
                    "DispatchKeyFunctions_inl_includes": [
                        f"#include <torch_npu/csrc/aten/ops/{name}_{dispatch_ns}_dispatch.h>"
                        for name in sorted(dispatch_names)
                    ],
                    "dispatch_namespaced_declarations": [],
                },
            )
            generated_headers.append(f"{dk}Functions_inl.h")

    return generated_headers


def gen_npu_c_shim_header(
    native_functions: Sequence[NativeFunction],
    npu_fallback_ops: Dict[str, Dict[str, List[str]]],
    backend_indices: Dict[DispatchKey, BackendIndex],
) -> str:
    body = "\n".join(
        list(
            mapMaybe(
                NPUShimGenerator(npu_fallback_ops, backend_indices, header=True),
                native_functions,
            )
        )
    )

    warning = """

// WARNING: THIS FILE IS AUTOGENERATED BY torchnpugen. DO NOT MODIFY BY HAND.
// See torchnpugen/gen_npu_c_shim.py for details"""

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
    npu_fallback_ops: Dict[str, Dict[str, List[str]]],
    backend_indices: Dict[DispatchKey, BackendIndex],
) -> str:
    body = "\n".join(
        list(
            mapMaybe(
                NPUShimGenerator(npu_fallback_ops, backend_indices, header=False),
                native_functions,
            )
        )
    )

    fallback_native_functions = []
    for func in native_functions:
        op_name = _get_fallback_op_name(func)
        if op_name in npu_fallback_ops and _is_npu_supported_op(func, backend_indices):
            fallback_native_functions.append(func)

    headers = []
    for func in fallback_native_functions:
        backend_index = _get_backend_index_for_npu(func, backend_indices)
        headers.append(_get_dispatch_header_path(func, backend_index))
    includes = "\n".join(sorted(set(headers)))

    warning = """

// WARNING: THIS FILE IS AUTOGENERATED BY torchnpugen. DO NOT MODIFY BY HAND.
// See torchnpugen/gen_npu_c_shim.py for details"""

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
    aoti_fm: FileManager,
    ops_fm: FileManager,
    native_functions: Sequence[NativeFunction],
    grouped_native_functions: Sequence[Union[NativeFunction, NativeFunctionsGroup]],
    backend_indices: Dict[DispatchKey, BackendIndex],
    dispatch_keys: Sequence[DispatchKey],
) -> None:
    """
    Main entry point for NPU c_shim and dispatch header generation.

    Args:
        aoti_fm: FileManager pointing to torch_npu/csrc/inductor/aoti_torch/generated/
                 Used for c_shim_npu.h and c_shim_npu.cpp
        ops_fm: FileManager pointing to torch_npu/csrc/aten/ops/
                Used for *_npu_dispatch.h and NPUFunctions_inl.h
        native_functions: All native functions from YAML parsing
        grouped_native_functions: Grouped native functions for dispatch header generation
        backend_indices: Backend indices mapping dispatch keys to kernels
    """
    global NPU_DISPATCH_KEYS
    NPU_DISPATCH_KEYS = dispatch_keys

    npu_fallback_ops = get_npu_fallback_ops()

    # dispatch_headers = gen_npu_dispatch_headers(
    #     ops_fm, native_functions, grouped_native_functions, backend_indices
    # )

    header_content = gen_npu_c_shim_header(native_functions, npu_fallback_ops, backend_indices)
    cpp_content = gen_npu_c_shim_cpp(native_functions, npu_fallback_ops, backend_indices)

    header_filename = f"c_shim_{NPU_DEVICE}.h"
    cpp_filename = f"c_shim_{NPU_DEVICE}.cpp"

    aoti_fm.write(header_filename, lambda: header_content)
    aoti_fm.write(cpp_filename, lambda: cpp_content)

    supported_count = 0
    for func in native_functions:
        op_name = _get_fallback_op_name(func)
        if op_name in npu_fallback_ops and _is_npu_supported_op(func, backend_indices):
            supported_count += 1

    print(f"[torchnpugen] Generated {header_filename}")
    print(f"[torchnpugen] Generated {cpp_filename}")
    # print(f"[torchnpugen]   Generated {len(dispatch_headers)} dispatch header files in torch_npu/csrc/aten/ops/")
    print(f"[torchnpugen]   inductor_fallback_ops total: {len(npu_fallback_ops)}")
    print(f"[torchnpugen]   NPU-supported ops with c_shim: {supported_count}")
