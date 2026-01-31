"""
Split-Cat Fusion Pass for NPU

This module implements optimization passes for eliminating redundant split/cat
operations in FX graphs. These are common patterns that occur after torch.compile
and can significantly reduce graph complexity and improve performance.

Key optimizations:
1. Eliminate split followed by immediate cat (same dim)
2. Merge consecutive split operations
3. Convert split-cat to slice when beneficial
4. Eliminate unbind followed by cat (with reshape)
"""

import itertools
import logging
import operator
from collections.abc import Callable, Sequence
from typing import Any, Optional, Tuple

import torch
import torch.fx
from torch._dynamo.utils import counters
from torch.utils._ordered_set import OrderedSet

from .register_custom_pass import register_custom_pass
from ..utils.fx_pass_level import PassType
from ...config import log


aten = torch.ops.aten

# NPU-specific configuration
NPU_SPLIT_CAT_CONFIG = {
    "threshold_to_cat": 5,  # Minimum consecutive getitems to convert to slice (lower than PyTorch's 10)
    "enable_split_cat_to_slice": True,
    "enable_merge_splits": True,
    "enable_unbind_cat_optimization": True,
}


def _get_dim(node: torch.fx.Node) -> Optional[int]:
    """Extract the dimension parameter from split/unbind/cat/stack nodes."""
    if "dim" in node.kwargs:
        dim = node.kwargs["dim"]
        if isinstance(dim, int):
            return dim

    # Check args for dim parameter
    if node.target in (torch.unbind, torch.unbind):
        if len(node.args) >= 2:
            arg = node.args[1]
            if isinstance(arg, int):
                return arg
        return 0  # default

    if node.target in (torch.split, torch.ops.aten.split_with_sizes.default):
        if len(node.args) >= 3:
            arg = node.args[2]
            if isinstance(arg, int):
                return arg
        return 0  # default

    if node.target in (torch.cat, torch.stack, torch.ops.aten.cat.default):
        if len(node.args) >= 2:
            arg = node.args[1]
            if isinstance(arg, int):
                return arg
        return 0  # default

    return None


def _has_valid_meta(node: torch.fx.Node) -> bool:
    """Check if a node has valid metadata."""
    return "val" in node.meta or "example_value" in node.meta


def _get_node_value(node: torch.fx.Node):
    """Get the value (tensor) from node metadata."""
    if "val" in node.meta:
        return node.meta["val"]
    if "example_value" in node.meta:
        return node.meta["example_value"]
    return None


def _is_sorted_and_consecutive(arr: list[int]) -> bool:
    """Check if the array is sorted and consecutive (diff of 1)."""
    if len(arr) <= 1:
        return True
    return arr == sorted(arr) and all(
        arr[i+1] - arr[i] == 1 for i in range(len(arr) - 1)
    )


def _find_next_users(split_node: torch.fx.Node) -> list[torch.fx.Node]:
    """Find users of getitem nodes from a split/unbind."""
    next_users = []
    for getitem_node in split_node.users:
        for getitem_user in getitem_node.users:
            if getitem_user not in next_users:
                next_users.append(getitem_user)
    return next_users


def _calculate_fused_tensor_size(split_node: torch.fx.Node, indices: list[int]) -> int:
    """Calculate the total size of fused split sections."""
    split_sections = split_node.args[1]
    return sum(split_sections[i] for i in indices if i < len(split_sections))


def _has_same_parent_node(cat_node: torch.fx.Node) -> bool:
    """Check if all cat inputs are getitems from the same parent."""
    cat_inputs = cat_node.args[0]
    if not isinstance(cat_inputs, (list, tuple)):
        return False

    prev_parent = None
    for cat_input in cat_inputs:
        if cat_input.target != operator.getitem:
            return False
        if prev_parent is None:
            prev_parent = cat_input.args[0]
        elif cat_input.args[0] != prev_parent:
            return False

    return True


def _is_consecutive_subset(indices: list[int], parent_list: list) -> bool:
    """Check if indices form a consecutive sequence within parent."""
    if not indices:
        return False
    if not _is_sorted_and_consecutive(indices):
        return False
    return all(0 <= i < len(parent_list) for i in indices)


# ============================================================================
# Pass 1: Eliminate Split-Cat Pattern (most common)
# ============================================================================

@register_custom_pass(PassType.POST)
def split_cat_elimination_pass(graph: torch.fx.Graph) -> None:
    """
    Eliminate split followed by immediate cat on the same dimension.

    Pattern:
        input -> split(sizes, dim=d) -> [getitem(0), getitem(1), ...]
                                              -> cat(..., dim=d) -> output

    Optimization:
        input -> output  (directly use input if all split parts are concatenated)

    This is the most common and highest impact optimization.
    """
    changed = False

    # Find all split nodes
    for split_node in list(graph.nodes):
        if split_node.target not in (torch.split, torch.ops.aten.split_with_sizes.default):
            continue

        if not _has_valid_meta(split_node):
            continue

        # Check if split uses explicit sizes (not a single size value)
        split_sections = split_node.args[1]
        if not isinstance(split_sections, (list, tuple)):
            continue

        # Skip if sections contain symbolic integers (dynamic shapes)
        if any(isinstance(s, torch.SymInt) for s in split_sections):
            continue

        split_dim = _get_dim(split_node)
        if split_dim is None:
            continue

        # Find all users of this split (through getitem)
        next_users = _find_next_users(split_node)

        for cat_node in next_users:
            if cat_node.target not in (torch.cat, torch.ops.aten.cat.default):
                continue

            cat_dim = _get_dim(cat_node)
            if cat_dim != split_dim:
                continue

            # Check if cat uses all getitems from the split
            cat_inputs = cat_node.args[0]
            if not isinstance(cat_inputs, (list, tuple)):
                continue

            # Check if all inputs are getitems from this split
            if not _has_same_parent_node(cat_node):
                continue

            getitem_indices = [inp.args[1] for inp in cat_inputs]

            # Check if all getitems from this split are used
            if len(getitem_indices) != len(split_sections):
                continue

            # Check if getitem indices are consecutive and cover all sections
            if not _is_consecutive_subset(getitem_indices, list(range(len(split_sections)))):
                continue

            # Pattern matched! All split outputs are concatenated back.
            # Replace cat with the original split input
            split_input = split_node.args[0]
            cat_node.replace_all_uses_with(split_input)

            counters["inductor"]["npu_split_cat_elimination"] += 1
            changed = True
            log.debug(f"[npu_split_cat] Eliminated split-cat pattern at {cat_node.name}")

    if changed:
        graph.lint()
        graph.eliminate_dead_code()
        log.info("[inductor_fx_pass] npu_split_cat_elimination_pass applied")


# ============================================================================
# Pass 2: Merge Consecutive Split Operations
# ============================================================================

@register_custom_pass(PassType.POST)
def merge_splits_pass(graph: torch.fx.Graph) -> None:
    """
    Merge consecutive split operations.

    Pattern:
        input -> split([a, b], dim=d) -> split([c, d], dim=d)

    Optimization:
        input -> split([a, b, c, d], dim=d)

    This reduces the number of split operations and enables better fusion.
    """
    changed = False

    # Look for getitem -> split patterns
    for node in list(graph.nodes):
        if node.op != "call_function":
            continue

        if node.target != operator.getitem:
            continue

        if len(node.args) < 2:
            continue

        split_node = node.args[0]
        if not isinstance(split_node, torch.fx.Node):
            continue

        if split_node.target not in (torch.split, torch.ops.aten.split_with_sizes.default):
            continue

        # Get the first split sections
        first_split_sections = split_node.args[1]
        if not isinstance(first_split_sections, (list, tuple)):
            continue

        # Get which section this getitem refers to
        getitem_idx = node.args[1]
        if not isinstance(getitem_idx, int):
            continue

        if getitem_idx >= len(first_split_sections):
            continue

        # Look for nested split on this getitem
        for nested_getitem in list(node.users):
            if nested_getitem.op != "call_function":
                continue

            if nested_getitem.target != operator.getitem:
                continue

            nested_split = nested_getitem.args[0]
            if not isinstance(nested_split, torch.fx.Node):
                continue

            if nested_split.target not in (torch.split, torch.ops.aten.split_with_sizes.default):
                continue

            nested_split_sections = nested_split.args[1]
            if not isinstance(nested_split_sections, (list, tuple)):
                continue

            # Check same dimension
            if _get_dim(split_node) != _get_dim(nested_split):
                continue

            # Merge the splits
            new_split_sections = list(first_split_sections)

            # Replace the section at getitem_idx with nested sections
            section_size = first_split_sections[getitem_idx]
            replacement_sections = list(nested_split_sections)

            # Verify sizes match
            if sum(replacement_sections) != section_size:
                continue

            # Build new split sections
            new_split_sections[getitem_idx:getitem_idx+1] = replacement_sections

            # Create new split node
            split_input = split_node.args[0]
            split_dim = _get_dim(split_node)

            with graph.inserting_before(split_node):
                new_split = graph.call_function(
                    torch.split,
                    args=(split_input, new_split_sections),
                    kwargs={"dim": split_dim} if split_dim is not None else {},
                )

                # Update metadata
                if _has_valid_meta(split_input):
                    val = _get_node_value(split_input)
                    if val is not None:
                        new_split.meta["val"] = torch.split(val, new_split_sections, dim=split_dim or 0)

            # Update users
            split_node.replace_all_uses_with(new_split)

            # Remove old split and getitem
            graph.erase_node(nested_split)
            graph.erase_node(nested_getitem)
            graph.erase_node(split_node)
            graph.erase_node(node)

            counters["inductor"]["npu_merge_splits"] += 1
            changed = True
            log.debug("[npu_split_cat] Merged consecutive splits")
            break  # Exit inner loop

    if changed:
        graph.lint()
        graph.eliminate_dead_code()
        log.info("[inductor_fx_pass] npu_merge_splits_pass applied")


# ============================================================================
# Pass 3: Split-Cat to Slice Conversion
# ============================================================================

@register_custom_pass(PassType.POST)
def split_cat_to_slice_pass(graph: torch.fx.Graph) -> None:
    """
    Convert split-cat patterns to slice when beneficial.

    Pattern:
        input -> split(size, dim=d) -> [getitem(i), getitem(i+1), ...]
                                              -> cat([...], dim=d)

    Optimization:
        input -> slice(input, dim=d, start=start, end=end)

    This is beneficial when the number of consecutive getitems exceeds threshold.
    """
    if not NPU_SPLIT_CAT_CONFIG["enable_split_cat_to_slice"]:
        return

    threshold = NPU_SPLIT_CAT_CONFIG["threshold_to_cat"]
    changed = False

    for split_node in list(graph.nodes):
        if split_node.target not in (torch.split, torch.ops.aten.split_with_sizes.default):
            continue

        if not _has_valid_meta(split_node):
            continue

        split_sections = split_node.args[1]
        if not isinstance(split_sections, (list, tuple)):
            continue

        split_dim = _get_dim(split_node)
        if split_dim is None:
            continue

        # Find all cat nodes using this split
        next_users = _find_next_users(split_node)

        for cat_node in next_users:
            if cat_node.target not in (torch.cat, torch.ops.aten.cat.default):
                continue

            cat_dim = _get_dim(cat_node)
            if cat_dim != split_dim:
                continue

            cat_inputs = cat_node.args[0]
            if not isinstance(cat_inputs, (list, tuple)):
                continue

            # Check if cat inputs are getitems from this split
            getitem_indices = []
            getitem_nodes = []

            for inp in cat_inputs:
                if inp.target == operator.getitem and inp.args[0] == split_node:
                    idx = inp.args[1]
                    if isinstance(idx, int):
                        getitem_indices.append(idx)
                        getitem_nodes.append(inp)

            if len(getitem_indices) < threshold:
                continue

            # Check if indices are consecutive
            if not _is_sorted_and_consecutive(getitem_indices):
                continue

            # Calculate slice bounds
            start_idx = getitem_indices[0]
            end_idx = getitem_indices[-1]

            start = sum(split_sections[:start_idx])
            end = sum(split_sections[:end_idx + 1])

            # Create slice node
            split_input = split_node.args[0]

            with graph.inserting_before(cat_node):
                # Construct slice arguments
                # aten.slice.Tensor(input, dim, start, end)
                slice_node = graph.call_function(
                    torch.ops.aten.slice.Tensor,
                    args=(split_input, split_dim, start, end),
                )

                # Update metadata
                if _has_valid_meta(split_input):
                    val = _get_node_value(split_input)
                    if val is not None:
                        # Calculate expected output shape
                        slice_obj = slice(start, end)
                        sliced_val = torch.slice(val, split_dim, slice_obj)
                        slice_node.meta["val"] = sliced_val

            # Replace cat with slice
            cat_node.replace_all_uses_with(slice_node)

            counters["inductor"]["npu_split_cat_to_slice"] += 1
            changed = True
            log.debug(f"[npu_split_cat] Converted split-cat to slice ({len(getitem_indices)} sections)")

    if changed:
        graph.lint()
        graph.eliminate_dead_code()
        log.info("[inductor_fx_pass] npu_split_cat_to_slice_pass applied")


# ============================================================================
# Pass 4: Unbind-Cat to Reshape
# ============================================================================

@register_custom_pass(PassType.POST)
def unbind_cat_reshape_pass(graph: torch.fx.Graph) -> None:
    """
    Convert unbind-cat patterns to reshape/view.

    Pattern:
        input -> unbind(dim=d) -> [getitem(0), getitem(1), ...]
                                       -> cat([...], dim=d')

    Optimization:
        input -> reshape/transpose -> output

    This eliminates multiple operations and replaces with a single reshape.
    """
    if not NPU_SPLIT_CAT_CONFIG["enable_unbind_cat_optimization"]:
        return

    changed = False

    for unbind_node in list(graph.nodes):
        if unbind_node.target not in (torch.unbind,):
            continue

        if not _has_valid_meta(unbind_node):
            continue

        unbind_dim = _get_dim(unbind_node)
        if unbind_dim is None:
            continue

        # Get the unbind size
        val = _get_node_value(unbind_node)
        if val is None:
            continue

        # Count getitems
        getitem_nodes = list(unbind_node.users)
        unbind_size = len(getitem_nodes)

        if unbind_size == 0:
            continue

        # Check if all getitems are used in cat/stack
        for cat_node in getitem_nodes[0].users:
            if cat_node.target not in (torch.cat, torch.stack, torch.ops.aten.cat.default):
                continue

            cat_dim = _get_dim(cat_node)
            if cat_dim is None:
                continue

            cat_inputs = cat_node.args[0]
            if not isinstance(cat_inputs, (list, tuple)):
                continue

            # Check if all cat inputs are getitems from this unbind
            if len(cat_inputs) != unbind_size:
                continue

            all_from_unbind = True
            getitem_indices = []

            for inp in cat_inputs:
                if inp.target != operator.getitem or inp.args[0] != unbind_node:
                    all_from_unbind = False
                    break
                idx = inp.args[1]
                if isinstance(idx, int):
                    getitem_indices.append(idx)

            if not all_from_unbind:
                continue

            # Check if indices are consecutive
            if not _is_sorted_and_consecutive(getitem_indices):
                continue

            # Check if we're using all unbind outputs
            if len(getitem_indices) != unbind_size:
                continue

            # Pattern matched! Replace with reshape
            unbind_input = unbind_node.args[0]
            input_val = _get_node_value(unbind_input)
            cat_val = _get_node_value(cat_node)

            if input_val is None or cat_val is None:
                continue

            # Determine output shape
            output_shape = cat_val.shape

            with graph.inserting_before(cat_node):
                reshape_node = graph.call_function(
                    torch.reshape,
                    args=(unbind_input, output_shape),
                )
                reshape_node.meta["val"] = cat_val

            cat_node.replace_all_uses_with(reshape_node)

            counters["inductor"]["npu_unbind_cat_reshape"] += 1
            changed = True
            log.debug("[npu_split_cat] Converted unbind-cat to reshape")

            # Only process first cat to avoid redundant work
            break

    if changed:
        graph.lint()
        graph.eliminate_dead_code()
        log.info("[inductor_fx_pass] npu_unbind_cat_reshape_pass applied")


# ============================================================================
# Pass 5: Remove Size-One Splits
# ============================================================================

@register_custom_pass(PassType.POST)
def remove_size_one_splits_pass(graph: torch.fx.Graph) -> None:
    """
    Remove splits that produce single-element sections followed by squeeze.

    Pattern:
        input -> split([1, 1, 1], dim=d) -> [squeeze(x, dim=d), ...]

    Optimization:
        input -> unbind(dim=d)

    This is more efficient than split + squeeze.
    """
    changed = False

    for split_node in list(graph.nodes):
        if split_node.target not in (torch.split, torch.ops.aten.split_with_sizes.default):
            continue

        split_sections = split_node.args[1]
        if not isinstance(split_sections, (list, tuple)):
            continue

        # Check if all sections are size 1
        if not all(s == 1 for s in split_sections):
            continue

        # Check if all users are squeeze with same dim
        squeeze_dim = None
        for getitem_node in list(split_node.users):
            for user in list(getitem_node.users):
                if user.target not in (torch.squeeze,):
                    continue

                user_dim = _get_dim(user)
                if user_dim is None:
                    continue

                if squeeze_dim is None:
                    squeeze_dim = user_dim
                elif squeeze_dim != user_dim:
                    squeeze_dim = None
                    break

        if squeeze_dim is None:
            continue

        # Replace with unbind
        split_dim = _get_dim(split_node)
        split_input = split_node.args[0]

        with graph.inserting_before(split_node):
            unbind_node = graph.call_function(
                torch.unbind,
                args=(split_input,),
                kwargs={"dim": split_dim or 0},
            )

            if _has_valid_meta(split_input):
                val = _get_node_value(split_input)
                if val is not None:
                    unbind_node.meta["val"] = torch.unbind(val, dim=split_dim or 0)

        # Replace getitem+squeeze combinations with unbind getitems
        for i, getitem_node in enumerate(list(split_node.users)):
            for squeeze_node in list(getitem_node.users):
                squeeze_node.replace_all_uses_with(
                    graph.call_function(operator.getitem, args=(unbind_node, i))
                )
                if len(squeeze_node.users) == 0:
                    graph.erase_node(squeeze_node)
            if len(getitem_node.users) == 0:
                graph.erase_node(getitem_node)

        graph.erase_node(split_node)
        counters["inductor"]["npu_remove_size_one_splits"] += 1
        changed = True
        log.debug("[npu_split_cat] Removed size-one splits")

    if changed:
        graph.lint()
        graph.eliminate_dead_code()
        log.info("[inductor_fx_pass] npu_remove_size_one_splits_pass applied")


# ============================================================================
# Main Entry Point
# ============================================================================

@register_custom_pass(PassType.POST)
def split_cat_fusion_pass(graph: torch.fx.Graph) -> None:
    """
    Main entry point for split-cat fusion optimizations.

    This pass runs all split-cat related optimizations in sequence:
    1. Remove size-one splits
    2. Merge consecutive splits
    3. Eliminate split-cat patterns
    4. Convert split-cat to slice
    5. Convert unbind-cat to reshape
    """
    log.debug("[npu_split_cat] Starting split_cat_fusion_pass")

    # Run in order (some passes may enable others)
    remove_size_one_splits_pass(graph)
    merge_splits_pass(graph)
    split_cat_elimination_pass(graph)
    split_cat_to_slice_pass(graph)
    unbind_cat_reshape_pass(graph)

    log.debug("[npu_split_cat] Completed split_cat_fusion_pass")
