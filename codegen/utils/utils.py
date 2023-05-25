# Copyright (c) 2023 Huawei Technologies Co., Ltd
# Copyright (c) 2019, Facebook CORPORATION.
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


import os
import sys
import traceback
from typing import List, Optional, Set, Tuple

from torchgen.context import native_function_manager
from torchgen.model import (
    Arguments,
    DispatchKey,
    is_cuda_dispatch_key,
    NativeFunction,
    NativeFunctionsGroup,
    SchemaKind,
    Variant,
)
from torchgen.api import cpp
from torchgen.api.translate import translate
from torchgen.api.types import (Binding, CppSignatureGroup, kernel_signature,
                                BaseCType, TupleCType, OptionalCType, BaseCppType,
                                DispatcherSignature, NativeSignature)
from torchgen.utils import Target

from torchgen.api import native

backend = None

def transfer_args_of_wrapper_func_to_cpu(sig: DispatcherSignature, func: NativeFunction) -> Tuple[str, List[str]]:
    convert: str = f"// Convert args to cpu in order to use at::native kernel \n  " \
                   f"static auto warn_once = [](){{ \n      " \
                   f"std::cout << \"Warning: kernel [{sig.func.name}] is not supported by NPU currently. " \
                   f"Now this kernel is running on CPU.\" << std::endl; \n      " \
                   f"return true; \n  " \
                   f"}}();  \n  "
    args_names: List[str] = []
    args = native.arguments(sig.func, symint=sig.symint)
    for arg in args:
        arg_type = str(arg.type)
        if 'Tensor' not in arg_type:
            args_names.append(f"{arg.nctype.name}")
            continue
        cpu_arg_name = f"{arg.nctype.name}_cpu"
        args_names.append(cpu_arg_name)
        if arg_type == 'at::Tensor &':
            convert += f"auto {cpu_arg_name} = {arg.nctype.name}.cpu();\n  "
        elif arg_type == 'const at::Tensor &':
            convert += f"const auto {cpu_arg_name} = {arg.nctype.name}.cpu();\n  "
        elif arg_type == 'const c10::optional<at::Tensor> &':
            convert += f"auto {cpu_arg_name} = (*{arg.nctype.name}).cpu();\n  "
        elif arg_type == 'at::TensorList':
            convert += f"""\
::std::vector<at::Tensor> {cpu_arg_name}({arg.nctype.name}.size());
  ::std::transform({arg.nctype.name}.begin(), {arg.nctype.name}.end(), {cpu_arg_name}.rbegin(),
                   [](const Tensor & temp) {{ return temp.cpu(); }});
"""
        else:
            assert False, f'Do not support cur type {arg.type}'

    return convert, args_names


def transfer_ret_of_wrapper_func_to_xla(sig: DispatcherSignature, func_call: str) -> str:
    ret_code = ''
    if sig.func.kind() == SchemaKind.functional:
        if sig.returns_type().cpp_type() == 'at::Tensor':
            ret_code = f"return {func_call}.toBackend(Backend::{backend});"
        elif sig.returns_type().cpp_type() == '::std::vector<at::Tensor>':
            ret_code += f"""\
auto cpu_ret = {func_call};
  ::std::vector<at::Tensor> ret_xla(cpu_ret.size());
  ::std::transform(cpu_ret.begin(), cpu_ret.end(), ret_xla.rbegin(),
                 [](const Tensor & temp) {{return temp.toBackend(Backend::{backend}); }});
  return ret_xla;
            """
        elif type(sig.returns_type()) == BaseCType:
            ret_code = f"return {func_call};"
        elif type(sig.returns_type()) == TupleCType:
            ret_code += f"auto cpu_ret = {func_call}; \n  "
            tuple_ele_names: List[str] = []
            for i, e in enumerate(sig.returns_type().elems):
                assert e.cpp_type() == 'at::Tensor' or type(e) == BaseCppType, f'do not support cur type {e.cpp_type()}'
                if str(e.type) == 'at::Tensor':
                    ret_code += f"auto xla_tuple_ele_{i} = ::std::get<{i}>(cpu_ret).toBackend(Backend::{backend}); \n  "
                    tuple_ele_names.append(f"xla_tuple_ele_{i}")
                else:
                    ret_code += f"const auto & tuple_ele_{i} = ::std::get<{i}>(cpu_ret); \n  "
                    tuple_ele_names.append(f"tuple_ele_{i}")
            tuple_ele_names_str = ','.join(_ for _ in tuple_ele_names)
            ret_code += f"return ::std::make_tuple({tuple_ele_names_str});"
        else:
            assert False, f'Do not support cur type {sig.returns_type()}'

    elif sig.func.kind() == SchemaKind.out:
        out_names = [_.name for _ in sig.func.arguments.out]
        ret_code = f"{func_call};\n  "
        for out_name in out_names:
            ret_code += f"{out_name}.copy_({out_name}_cpu);\n  "
        if sig.returns_type().cpp_type() == 'at::Tensor &':
            ret_code += f"return {out_names[0]};"
        elif type(sig.returns_type()) == TupleCType:
            return_types: List[str] = []
            for i, e in enumerate(sig.returns_type().elems):
                assert e.cpp_type() == 'at::Tensor &', f'Do not support cur type {e.cpp_type()}'
                return_types.append(e.cpp_type())
            tuple_args_str = ','.join(_ for _ in out_names)
            return_type_str = ','.join(_ for _ in return_types)
            ret_code += f"::std::tuple<{return_type_str}> ret_xla({tuple_args_str});\n  " \
                        f"return ret_xla;"
        else:
            assert False, f'Do not support cur type {sig.returns_type()}'

    elif sig.func.kind() == SchemaKind.inplace:
        ret_code = f"{func_call};\n  "
        self_arg_name = sig.func.arguments.self_arg.argument.name

        if sig.returns_type().cpp_type() == 'at::Tensor &':
            ret_code += f"{self_arg_name}.copy_({self_arg_name}_cpu);\n  "
            ret_code += f"return {self_arg_name};"
        elif sig.returns_type().cpp_type() == 'void':
            if str(sig.func.arguments.self_arg.argument.type) == 'Tensor[]':
                ret_code += f"""\n \
  for (int i = 0; i < {self_arg_name}.size(); i++) {{
   {self_arg_name}[i].copy_({self_arg_name}_cpu[i]);
  }}\n
"""
                ret_code += f"  return;"
            else:
                ret_code += f"{self_arg_name}.copy_({self_arg_name}_cpu);\n  "
                ret_code += f"return;"
        else:
            assert False, f'Do not support cur type {sig.returns_type()}'
    else:
        assert False, f'Do not support cur func type {sig.func.kind()}'

    return ret_code


def rename_privateuse1_dispatch_key():
    # rename DispatcherKey about PrivateUse1
    custom_backend = "NPU"
    def PrivateUse1Str(self):
        return self.name.replace("PrivateUse1", custom_backend)

    @staticmethod
    def parse(value: str) -> "DispatchKey":
        for k, v in DispatchKey.__members__.items():
            if k == value.replace(custom_backend, "PrivateUse1"):
                return v
        raise AssertionError(f"unknown dispatch key {value}")

    DispatchKey.__str__ = PrivateUse1Str
    DispatchKey.parse = parse


def get_torchgen_dir():
    # get path of torchgen, then get tags.yaml and native_functions.yaml
    try:
        import torchgen
        return os.path.dirname(os.path.abspath(torchgen.__file__))
    except Exception:
        _, _, exc_traceback = sys.exc_info()
        frame_summary = traceback.extract_tb(exc_traceback)[-1]
        return os.path.dirname(frame_summary.filename)


# This function is to add profiler information for each operator, which is later extended in the official
def gen_unstructured(
    self, f: NativeFunction, g: Optional[NativeFunctionsGroup] = None
) -> Optional[str]:
    with native_function_manager(f):
        inplace_meta = False
        gets_out_inplace_wrapper = False
        if not self.backend_index.has_kernel(f):
            return None
        if f.manual_kernel_registration:
            return None

        if (
            self.target is Target.REGISTRATION
            and not self.selector.is_native_function_selected(f)
        ):
            return None

        sig = self.wrapper_kernel_sig(f)

        name = sig.name()
        returns_type = sig.returns_type().cpp_type()
        args = sig.arguments()
        args_str = ", ".join(a.defn() for a in args)

        # See Note [Direct dispatch bindings]
        cpp_sig_group = CppSignatureGroup.from_native_function(
            f, method=False, fallback_binding=False
        )

        if self.target is Target.NAMESPACED_DECLARATION:
            result = ""
            for cpp_sig in cpp_sig_group.signatures(symint=self.symint):
                result += f"TORCH_API {cpp_sig.decl()};\n"
            return result
        elif self.target is Target.NAMESPACED_DEFINITION:

            def generate_defn(cpp_sig: CppSignature) -> str:
                return f"""
{cpp_sig.defn()} {{
return {sig.name()}({', '.join(e.expr for e in translate(cpp_sig.arguments(), sig.arguments()))});
}}
"""

            result = ""
            for cpp_sig in cpp_sig_group.signatures(symint=self.symint):
                result += generate_defn(cpp_sig)
            return result

        elif self.target is Target.ANONYMOUS_DEFINITION:
            # short circuit for inplace_meta
            if inplace_meta:
                assert f.func.arguments.self_arg is not None
                self_arg_name = f.func.arguments.self_arg.argument.name
                return f"""
{returns_type} {name}({args_str}) {{
TORCH_CHECK_NOT_IMPLEMENTED({self_arg_name}.is_meta(),
"Cannot inplace into non-meta tensor with meta tensor argument");
return {self_arg_name};
}}
"""

            # short circuit for generated inplace/out wrappers
            if gets_out_inplace_wrapper:
                return self.gen_out_inplace_wrapper(f, g)

            metadata = self.backend_index.get_kernel(f)
            if metadata is None:
                return None
            if self.class_method_name is None:
                impl_name = f"{metadata.cpp_namespace}::{metadata.kernel}"
            else:
                impl_name = f"{metadata.cpp_namespace}::{self.class_method_name}::{metadata.kernel}"

            kernel_sig = kernel_signature(f, self.backend_index)

            args_exprs_str = ", ".join(
                e.expr
                for e in translate(
                    sig.arguments(), kernel_sig.arguments(), method=False
                )
            )

            device_check = "  // No device check\n"
            # Backends that require device guards presumably also require device checks.
            if self.backend_index.device_guard:
                device_check_args = itertools.chain(
                    f.func.arguments.out, f.func.arguments.flat_positional
                )
                device_check = RegisterDispatchKey.gen_device_check(
                    f.device_check, list(device_check_args), name
                )

            device_guard = "// DeviceGuard omitted"  # default
            record_func_def = """
#ifndef BUILD_LIBTORCH
torch_npu::profiler::NPURecordFunction guard;
#endif 
"""
            if f.device_guard and self.backend_index.device_guard:
                has_tensor_options = any(
                    isinstance(a, TensorOptionsArguments)
                    for a in f.func.arguments.non_out
                )
                if has_tensor_options:
                    # kernel is creating a tensor
                    device_guard = """
const DeviceGuard device_guard(device_or_default(device));"""

                    # CUDA requires special handling
                    if is_cuda_dispatch_key(self.backend_index.dispatch_key):
                        device_guard = (
                            f"globalContext().lazyInitCUDA();\n{device_guard}"
                        )
                else:
                    # kernel is operating on existing tensors

                    # There is precedence for which argument we use to do
                    # device guard.  This describes the precedence order.
                    self_arg = (
                        [f.func.arguments.self_arg.argument]
                        if f.func.arguments.self_arg is not None
                        else []
                    )
                    candidate_args = itertools.chain(
                        self_arg,
                        f.func.arguments.out,
                        f.func.arguments.flat_positional,
                    )

                    # Only tensor like arguments are eligible
                    device_of = next(
                        (
                            f"{a.name}"
                            for a in candidate_args
                            if a.type.is_tensor_like()
                        ),
                        None,
                    )
                    if device_of is not None:
                        device_guard = f"const OptionalDeviceGuard device_guard(device_of({device_of}));"

            return f"""\
namespace {{

{returns_type} {name}({args_str}) {{
{device_check}

{device_guard}
{record_func_def}
return {impl_name}({args_exprs_str});
}}

}} // anonymous namespace
"""

        elif self.target is Target.REGISTRATION:
            if f.manual_kernel_registration or self.skip_dispatcher_op_registration:
                return None
            else:
                payload = f"TORCH_FN({name})"
                return f'm.impl("{f.func.name}",\n{payload});\n'
        else:
            assert_never(self.target)


def cpp_record_func(f: NativeFunction, custom=False) -> str:
    name = cpp.name(f.func)

    if Variant.function in f.variants:
        if custom:
            record_func = f'RECORD_FUNCTION("{name}", std::vector<c10::IValue>({{}}));'
        else:
            record_func = f'// RECORD_FUNCTION("{name}")'
        return record_func
    raise RuntimeError(f'could not dispatch, neither function nor method: {f.func}')


def cpp_dispatch_target(f: NativeFunction, custom=False, is_npu_autograd=False) -> str:
    name = cpp.name(f.func)
    if Variant.method in f.variants and not custom:
        return f'self.{name}'
    if Variant.function in f.variants:
        if custom:
            if is_npu_autograd:
                namespace = 'at_npu::autograd::VariableType'
            else:
                namespace = 'at_npu::native::NPUNativeFunctions'
        elif has_tensor_options(f) or f.func.name.name.base.endswith('_like'):
            namespace = 'torch'
        else:
            namespace = 'at'
        return f'{namespace}::{name}'
    raise RuntimeError(f'could not dispatch, neither function nor method: {f.func}')


def arguments(
    arguments: Arguments,
    *,
    faithful: bool,
    symint: bool = False,
    method: bool,
    cpp_no_default_args: Set[str],
) -> List[Binding]:
    args: List[Union[Argument, TensorOptionsArguments, SelfArgument]] = []
    args.extend(arguments.non_out)
    args.extend(arguments.out)
    return [
        r.no_default() if faithful else r
        for a in args
        for r in cpp.argument(
            a,
            faithful=faithful,
            symint=symint,
            method=method,
            has_tensor_options=arguments.tensor_options is not None,
            cpp_no_default_args=cpp_no_default_args,
        )
    ]
