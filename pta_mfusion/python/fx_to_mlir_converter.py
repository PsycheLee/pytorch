#!/usr/bin/env python
# -*- coding: utf-8 -*-
#  Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""
Convert PyTorch FX to Torch MLIR.
"""
import logging
import torch
from torch.fx import Graph
from collections import namedtuple

logger = logging.getLogger(__name__)


def _get_var_to_range(graph: Graph):
    """
    Extract symbolic shape range constraints from FX graph nodes.

    This function traverses the FX graph to find shape environments attached to
    fake tensors, which contain symbolic dimension range information needed for
    MLIR compilation with dynamic shapes.

    Args:
        graph: FX Graph object containing the computational graph nodes.
               Note: This is NOT a GraphModule, but the underlying Graph.

    Returns:
        Symbolic variable names to their range constraints.
        Format: {var_name: (lower_bound, upper_bound)}
        Returns empty dict if no shape environment is found.
    """

    logger.debug("Extracting symbolic variable ranges from FX graph")

    shape_env = None
    nodes_processed = 0
    nodes_with_val = 0

    # Search for shape environment in graph nodes
    for node in graph.nodes:
        nodes_processed += 1

        # Check if node has 'val' metadata (usually contains tensor info)
        if "val" in node.meta:
            nodes_with_val += 1
            val = node.meta["val"]

            # Look for fake tensor with shape environment
            if hasattr(val, "fake_mode") and val.fake_mode is not None:
                candidate_env = val.fake_mode.shape_env
                if candidate_env is not None:
                    shape_env = candidate_env
                    break

    # Validate and extract var_to_range
    if shape_env is None:
        logger.info("No shape environment found in FX graph nodes")
        return {}

    if not hasattr(shape_env, "var_to_range"):
        logger.warning("Shape environment found but missing 'var_to_range' attribute")
        return {}

    var_to_range = shape_env.var_to_range
    return var_to_range


def _fx_to_mlir_converter(gm: Graph):
    """
    Convert a PyTorch FX graph to Torch MLIR module with symbolic shape support.

    This function takes an FX computational graph, extracts symbolic shape
    constraints, and converts it to a Torch MLIR module that can be further
    compiled or analyzed. It handles symbolic shape expressions for models
    with dynamic dimensions.

    Args:
        gm: PyTorch FX Graph object representing the computational graph.
            Should contain nodes with metadata for shape analysis.

    Returns:
        Torch MLIR module if conversion succeeds, None if conversion fails.
        The MLIR module can be serialized to string or compiled further.

    Raises:
        ImportError: If required torch_mlir modules are not available.
        RuntimeError: If MLIR conversion fails due to graph issues.

    Example:
       >>> from torch.fx import symbolic_trace
       >>> model = torch.nn.Linear(10, 5)
       >>> traced = symbolic_trace(model)
       >>> mlir_module = _fx_to_mlir_converter(traced.graph)
       >>> print(str(mlir_module))  # Convert to string representation
   """

    # pylint: disable=import-outside-toplevel
    # Reason: torch_mlir must be imported here to prevent default loading at module level
    from torch_mlir import ir
    from torch_mlir.extras.fx_importer import FxImporter
    from torch_mlir.dialects import torch as torch_d
    from torch.export.graph_signature import (
        InputKind,
        OutputKind,
        TensorArgument,
        SymIntArgument,
        ConstantArgument,
        InputSpec,
        OutputSpec,
    )

    torch_mlir_context = ir.Context()
    torch_d.register_dialect(torch_mlir_context)
    fx_importer = FxImporter(context=torch_mlir_context)

    # 1. Analyze inputs and initialize mutation tracking
    input_specs = []
    # Map: placeholder_node -> placeholder_node (identity)
    # We use this to track which placeholder a node originates from (for mutation tracking)
    tracked_placeholders = {}

    for node in gm.nodes:
        if node.op == "placeholder":
            arg = TensorArgument(name=node.name)
            if "val" in node.meta and isinstance(node.meta["val"], (torch.SymInt, int)):
                arg = SymIntArgument(name=node.name)
            input_specs.append(
                InputSpec(kind=InputKind.USER_INPUT, arg=arg, target=None)
            )
            tracked_placeholders[node] = node

    # 2. Analyze graph for mutations (in-place ops)
    # Map: node -> origin_placeholder_node
    # If a node is an in-place mutation of a tensor that originated from a placeholder,
    # we map it to that placeholder.
    node_to_origin = {n: n for n in tracked_placeholders}

    # Map: origin_placeholder_node -> final_producer_node
    final_producers = {}

    for node in gm.nodes:
        if node.op == "call_function":
            is_inplace = False
            # Check for standard inplace ops (convention: ends with '_')
            if hasattr(node.target, "__name__") and node.target.__name__.endswith("_"):
                is_inplace = True
            elif isinstance(node.target, torch._ops.OpOverload):
                if node.target.__name__.endswith("_"):
                    is_inplace = True
                elif hasattr(
                        node.target, "_schema"
                ) and node.target._schema.name.endswith("_"):
                    is_inplace = True

            # If it is an in-place op and the first argument is tracked
            if is_inplace and len(node.args) > 0:
                mutated_arg = node.args[0]
                if mutated_arg in node_to_origin:
                    origin = node_to_origin[mutated_arg]
                    # This node becomes the new "latest" value for the origin
                    final_producers[origin] = node
                    # Map this node to the origin so subsequent mutations can trace back
                    node_to_origin[node] = origin

    # Populate user_inputs_to_mutate: producer_name -> input_name
    user_inputs_to_mutate = {}
    for origin, producer in final_producers.items():
        user_inputs_to_mutate[producer.name] = origin.name

    for node in gm.nodes:
        if node.op == "call_function":
            if node.target == torch.ops.aten.copy_.default:
                node.target = torch.ops.aten.copy.default
            # Handle standard string-based targets if necessary (though usually they are OpOverloads)
            elif (
                    getattr(node.target, "__name__", "") == "copy_"
                    and getattr(node.target, "__module__", "") == "torch.ops.aten"
            ):
                # Fallback attempt to find non-inplace
                if hasattr(torch.ops.aten, "copy"):
                    node.target = torch.ops.aten.copy.default

    # 3. Construct OutputSpecs
    output_specs = []
    output_node = next((n for n in gm.nodes if n.op == "output"), None)
    if output_node:
        args = output_node.args[0]
        if not isinstance(args, (list, tuple)):
            args = [args]

        for arg in args:
            if isinstance(arg, torch.fx.Node):
                out_arg = TensorArgument(name=arg.name)
                if "val" in arg.meta and isinstance(
                        arg.meta["val"], (torch.SymInt, int)
                ):
                    out_arg = SymIntArgument(name=arg.name)
                output_specs.append(
                    OutputSpec(kind=OutputKind.USER_OUTPUT, arg=out_arg, target=None)
                )
            else:
                out_arg = ConstantArgument(
                    name=f"constant_output_{len(output_specs)}", value=arg
                )
                output_specs.append(
                    OutputSpec(kind=OutputKind.USER_OUTPUT, arg=out_arg, target=None)
                )

    FakeSignature = namedtuple(
        "FakeSignature",
        [
            "input_specs",
            "output_specs",
            "user_inputs_to_mutate",
        ],
    )

    sig = FakeSignature(
        input_specs=input_specs,
        output_specs=output_specs,
        user_inputs_to_mutate=user_inputs_to_mutate,
    )

    # Mocking a ExportedProgram to make FxImporter work properly
    FakeExportedProgram = namedtuple(
        "FakeExportedProgram",
        ["graph", "graph_signature", "range_constraints"],
    )

    prog = FakeExportedProgram(
        graph=gm,
        graph_signature=sig,
        range_constraints=_get_var_to_range(gm),
    )

    fx_importer.import_program(
        prog,
        func_name="main",
        import_symbolic_shape_expressions=True,
    )
    torch_mlir_module = fx_importer.module
    return torch_mlir_module
