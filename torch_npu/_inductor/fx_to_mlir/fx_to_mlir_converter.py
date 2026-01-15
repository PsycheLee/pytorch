#!/usr/bin/env python
# -*- coding: utf-8 -*-
#  Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""
Convert PyTorch FX to Torch MLIR.
"""

from torch.fx import Graph
import logging
from typing import Dict, Any, Optional

logger = logging.getLogger(__name__)


def _get_var_to_range(graph: Graph) -> Dict[str, Any]:
    """
    Extract symbolic shape range constraints from FX graph nodes.

    This function traverses the FX graph to find shape environments attached to
    fake tensors, which contain symbolic dimension range information needed for
    MLIR compilation with dynamic shapes.

    Args:
        graph: FX Graph object containing the computational graph nodes.
               Note: This is NOT a GraphModule, but the underlying Graph.

    Returns:
        Dictionary mapping symbolic variable names to their range constraints.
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
                    logger.debug(f"Found shape environment at node '{node.name}' "
                                 f"(op: {node.op}, target: {node.target})")
                    break

    logger.debug(f"Processed {nodes_processed} nodes, {nodes_with_val} with 'val' metadata")

    # Validate and extract var_to_range
    if shape_env is None:
        logger.info("No shape environment found in FX graph nodes")
        return {}

    if not hasattr(shape_env, "var_to_range"):
        logger.warning("Shape environment found but missing 'var_to_range' attribute")
        return {}

    var_to_range = shape_env.var_to_range
    return var_to_range


def _fx_to_mlir_converter(fx_graph: Graph) -> Optional[Any]:
    """
    Convert a PyTorch FX graph to Torch MLIR module with symbolic shape support.

    This function takes an FX computational graph, extracts symbolic shape
    constraints, and converts it to a Torch MLIR module that can be further
    compiled or analyzed. It handles symbolic shape expressions for models
    with dynamic dimensions.

    Args:
        fx_graph: PyTorch FX Graph object representing the computational graph.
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

    from torch_mlir import ir
    from torch_mlir.extras.fx_importer import FxImporter
    from torch_mlir.dialects import torch as torch_d
    from collections import namedtuple

    logger.info("Convert FX graph to Torch mlir.")
    torch_mlir_context = ir.Context()
    torch_d.register_dialect(torch_mlir_context)
    fx_importer = FxImporter(context=torch_mlir_context)

    # Mocking a ExportedProgram to make FxImporter work properly on symbolic shape
    FakeExportedProgram = namedtuple("FakeExportedProgram", ["range_constraints"])
    # pylint: disable=protected-access
    fx_importer._cc.set_symbolic_guards(FakeExportedProgram(_get_var_to_range(fx_graph)))

    fx_importer.import_stateless_graph(
        fx_graph,
        func_name="main",
        import_symbolic_shape_expressions=True,
    )
    torch_mlir_module = fx_importer.module
    return torch_mlir_module


def _mfusion_fx_to_mlir_patch():
    from torch._inductor import config as inductor_config
    inductor_config.post_grad_custom_post_pass = _fx_to_mlir_converter
    logger.info("Set post_grad_custom_post_pass success.")


_mfusion_fx_to_mlir_patch()
