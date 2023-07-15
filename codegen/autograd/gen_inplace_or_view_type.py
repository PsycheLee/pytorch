import re
from codegen.torch_autograd.gen_inplace_or_view_type import gen_inplace_or_view_type_env, use_derived
from typing import  List

from torchgen.api.autograd import     NativeFunctionWithDifferentiabilityInfo


from torchgen.utils import FileManager


def gen_inplace_or_view_type(
    out: str,
    fns_with_infos: List[NativeFunctionWithDifferentiabilityInfo],
    template_path: str,
) -> None:
    # NOTE: see Note [Sharded File] at the top of the VariableType.cpp
    # template regarding sharding of the generated files.

    fm = FileManager(install_dir=out, template_dir=template_path, dry_run=False)
    fm.write_sharded(
        "ADInplaceOrViewType.cpp",
        [fn for fn in fns_with_infos if use_derived(fn)],
        key_fn=lambda fn: fn.func.root_name,
        base_env={
            "generated_comment": "@"
            + f"generated from {fm.template_dir_for_comments()}/ADInplaceOrViewType.cpp",
        },
        env_callable=gen_inplace_or_view_type_env_plus,
        num_shards=1,
        sharded_keys={
            "ops_headers",
            "inplace_or_view_method_definitions",
            "inplace_or_view_wrapper_registrations",
        },
    )

def gen_inplace_or_view_type_env_plus(
    fn: NativeFunctionWithDifferentiabilityInfo,
):
    origin_code = gen_inplace_or_view_type_env(fn)
    if not fn.func.func.is_out_fn():
        return origin_code
    # print(type(origin_code), origin_code.keys())
    pattern = r"at::_ops::(\w+)::redispatch"
    replacement = r"op_plugin::\1"
    # print("========",origin_code['ops_headers'])
    # print("=========",origin_code["inplace_or_view_method_definitions"])
    # print("=======",origin_code['inplace_or_view_wrapper_registrations'])
    method_definitions = re.sub(pattern, replacement, origin_code["inplace_or_view_method_definitions"][0])
    origin_code["inplace_or_view_method_definitions"] = [method_definitions]
    return origin_code
