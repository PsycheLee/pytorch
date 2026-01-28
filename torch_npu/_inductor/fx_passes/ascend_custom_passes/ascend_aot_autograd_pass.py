import torch
from typing import Callable
from ...config import log
from torch._inductor.pattern_matcher import PatternMatcherPass, register_graph_pattern, Match, CallFunctionVarArgs, CallFunction, Arg


def apply_ascend_aot_autograd_pass(gm):
    graph_pass = PatternMatcherPass()

    @register_graph_pattern(
        CallFunctionVarArgs(torch.ops.npu.npu_fusion_attention),
        pass_dict=graph_pass,
    )
    def _(match: Match, *args, **kwargs):
        (node,) = match.nodes
        repl = match.graph.call_function(
            torch.ops.npu.npu_fusion_attention_v3,
            args, kwargs)
        repl.meta.update(node.meta)
        node.replace_all_uses_with(repl)
        match.erase_nodes()

    graph_pass.apply(gm)
    gm.recompile()

    return