import torch
import torch.fx as fx


def get_binary_fold_result(
    graph: torch.fx.Graph, inp, target_meta):
    scalar_tup = (
        int,
        float,
    )
    if not (isinstance(inp, fx.Node) or type(inp) in scalar_tup):
        raise TypeError("get_binary_fold_result input error")

    if type(inp) in scalar_tup:
        if any(isinstance(s, torch.SymInt) for s in target_meta["val"].shape):
            return None
        return graph.call_function(
            torch.ops.aten.full.default,
            args=(target_meta["val"].shape, inp),
            kwargs={
                "dtype": target_meta["val"].dtype,
                "device": target_meta["val"].device,
            },
        )
    else:
        if inp.meta["val"].shape == target_meta["val"].shape:
            expand = inp
        else:
            if any(isinstance(s, torch.SymInt) for s in target_meta["val"].shape):
                return None
            expand = graph.call_function(
                torch.ops.aten.expand.default,
                args=(
                    inp,
                    target_meta["val"].shape,
                ),
            )
        if inp.meta["val"].dtype != target_meta["val"].dtype:
            copy = graph.call_function(
                torch.ops.aten._to_copy.default,
                args=(expand,),
                kwargs={
                    "dtype": target_meta["val"].dtype,
                },
            )
        else:
            copy = graph.call_function(
                torch.ops.aten.clone.default,
                args=(expand,),
            )
        return copy
