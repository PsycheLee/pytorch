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
    
    def _patch_npu_get_mod_skiplist():
        s = torch._dynamo.trace_rules.get_mod_skiplist()
        npu_dir = os.path.dirname(torch_npu.npu.__file__)
        s.add(npu_dir)
        return s
    torch._dynamo.trace_rules.get_mod_skiplist = _patch_npu_get_mod_skiplist
