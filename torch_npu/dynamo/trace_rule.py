import os
import torch
from torch._dynamo.variables import TorchInGraphFunctionVariable
import torch_npu

__all__ = []

torch_c_binding_in_graph_functions_npu = dict.fromkeys(
    [
        "torch.npu.current_stream",
        "torch.npu.default_stream",
        "torch.npu.stream",
        "torch.npu.set_stream",
    ],
    TorchInGraphFunctionVariable,
)


def _patch_npu_trace_rules():
    torch._dynamo.trace_rules.clear_lru_cache()
    torch._dynamo.trace_rules.torch_name_rule_map.append(torch_c_binding_in_graph_functions_npu)
    orig_recompile_re = torch._dynamo.trace_rules._recompile_re
    npu_dir = os.path.dirname(torch_npu.npu.__file__)
    npu_dir_posix = torch._dynamo.trace_rules._as_posix_path(npu_dir)
    if npu_dir_posix not in torch._dynamo.trace_rules.SKIP_DIRS:
        torch._dynamo.trace_rules.SKIP_DIRS.append(npu_dir_posix)
    orig_recompile_re()


    