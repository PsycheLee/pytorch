#!/usr/bin/env python3
"""
Convert PyTorch FX to Torch MLIR.
"""

import torch
import torch.nn as nn
from torch.fx import symbolic_trace


def trace_model_with_fx(model: nn.Module, example_input: torch.Tensor) -> torch.fx.GraphModule:
    """Get FX GraphModule by trace model.

     Args:
        model: nn.Module
        example_input: torch.Tensor

    Returns:
        FX GraphModule.
    """
    print("Tracing the model.")
    try:
        traced_model = symbolic_trace(model)
        from torch.fx.experimental.proxy_tensor import make_fx
        traced_model = make_fx(traced_model)(example_input)
        print("Trace the model success.")
        return traced_model
    except Exception as e:
        raise (f"Trace the model failed.")


def _get_var_to_range(gm: torch.fx.GraphModule):
    """Get variable to range mapping from FX GraphModule.

    Args:
        gm: FX GraphModule

    Returns:
        A dictionary mapping variable names to their corresponding range constraints.
    """
    shape_env = None
    for node in gm.graph.nodes:
        if "val" in node.meta:
            val = node.meta["val"]
            if hasattr(val, "fake_mode") and val.fake_mode is not None:
                shape_env = val.fake_mode.shape_env
                if shape_env is not None:
                    break

    if shape_env is None or not hasattr(shape_env, "var_to_range"):
        return {}
    return shape_env.var_to_range


def convert_with_fx_importer(fx_graph_module: torch.fx.GraphModule):
    """""Convert fx to mlir."""
    from torch_mlir import ir
    from torch_mlir.extras.fx_importer import FxImporter
    from torch_mlir.dialects import torch as torch_d
    from collections import namedtuple

    torch_mlir_context = ir.Context()
    torch_d.register_dialect(torch_mlir_context)
    fx_importer = FxImporter(context=torch_mlir_context)

    # Mocking a ExportedProgram to make FxImporter work properly on symbolic shape
    FakeExportedProgram = namedtuple("FakeExportedProgram", ["range_constraints"])
    # pylint: disable=protected-access
    fx_importer._cc.set_symbolic_guards(FakeExportedProgram(_get_var_to_range(fx_graph_module)))

    fx_importer.import_stateless_graph(
        fx_graph_module.graph,
        func_name="main",
        import_symbolic_shape_expressions=True,
    )

    torch_mlir_module = fx_importer.module
    return torch_mlir_module


def save_mlir_to_file(mlir_str: str, model_name: str):
    """Save MLIR to file."""
    import datetime

    # Create file name.
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_model_name = model_name.replace(' ', '_').replace('<', '').replace('>', '')
    filename = f"mlir_{safe_model_name}_{timestamp}.mlir"

    with open(filename, 'w') as f:
        f.write(mlir_str)
    print(f"\nSave MLIR to: {filename}")
