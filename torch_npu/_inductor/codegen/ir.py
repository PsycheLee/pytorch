from typing import List, Tuple, Dict, Any, Optional, cast
import os
import itertools
from math import gcd
import sympy
from sympy import Integer, Symbol, Mul, Add
import torch
from torch._inductor.ir import (ReductionHint, IRNode, ModularIndexing, FloorDiv, sympy_product)
from torch._inductor.scheduler import SchedulerNode
from torch._inductor.utils import sympy_subs, sympy_index_symbol, has_free_symbols
from torch._inductor.virtualized import V
from torch._inductor.loop_body import MemoryUsageType
from torch._inductor.codegen.common import BackendFeature
from torch._inductor import config
from torch.utils._sympy.value_ranges import IntInfinity, ValueRanges
from torch_npu._inductor.codegen.triton import NPUIndexTritonKernel
from .triton_utils import get_indirect_var, get_indirect_mem_var, NPUKernelType
from ..config import log, inductor_indirect_memory_mode


def reduction_split_factor(reduction_ranges):
    ranges = []
    for num in reduction_ranges:
        hint = V.graph.sizevars.size_hint(num)
        if hint > 1:
            ranges.append(num)
    if len(ranges) == 0:
        return 1
    simplified_ranges = [V.graph.sizevars.simplify(r) for r in ranges]
    if all(isinstance(r, (int, sympy.Integer)) for r in simplified_ranges):
        return min(int(r) for r in simplified_ranges)
    return simplified_ranges[0]


def _patch_num_splits(
    device,
    dst_dtype,
    src_dtype,
    inner_fn,
    ranges,
    reduction_ranges,
    reduction_type,
    reduction_numel,
    input_node=None,
):
    """
    Patched version of Reduction.num_splits to handle dynamic shape.
    """
    def _is_static(x: object) -> bool:
        return isinstance(x, (int, Integer))

    reduction_numel_hint = V.graph.sizevars.symbolic_hint(reduction_numel)
    numel_hint = V.graph.sizevars.symbolic_hint(sympy_product(ranges))
    
    # Removed early return for dynamic shape
    # Let dynamic shape also continue to execute inner_reduction_splits

    should_split = reduction_type == "scan" or (
        not V.graph.has_feature(device, BackendFeature.REDUCE_TO_SINGLE_ELEMENT)
        and reduction_type
        not in (
            "argmax",
            "argmin",
        )
        and config.split_reductions
    )

    if should_split:
        inner_reduction_splits = reduction_split_factor
    else:
        def inner_reduction_splits(reduction_ranges):
            return 1

    # For dynamic shape, also call inner_reduction_splits
    # numel_hint == 1 means no non-reduction dimensions
    if numel_hint == 1:
        split = inner_reduction_splits(reduction_ranges)
        return ReductionHint.INNER, split
    
    return ReductionHint.DEFAULT, 1


# Keep backward compatibility for imports
num_splits = _patch_num_splits


def _get_sizevars(kernel):
    """Get sizevars from kernel or V.graph"""
    if kernel and hasattr(kernel, 'sizevars'):
        return kernel.sizevars
    if V.graph and hasattr(V.graph, 'sizevars'):
        return V.graph.sizevars
    return None


def _try_get_concrete_value(symbol, sizevars):
    """Try to get concrete value for a symbol using size_hint"""
    if sizevars is None:
        return symbol
    
    concrete = sizevars.size_hint(symbol, fallback=None)
    if concrete is not None:
        log.debug("Got concrete value for %s: %d", symbol, concrete)
        return Integer(concrete)
    return symbol


def _simplify_mul_expr(expr, sizevars):
    """Simplify multiplication expression"""
    args = expr.args
    new_args = []
    
    for arg in args:
        simplified = _simplify_dynamic_coeff(arg, None)
        new_args.append(simplified)
    
    constant = 1
    symbol_args = []
    
    for arg in new_args:
        if isinstance(arg, (int, Integer)):
            constant *= int(arg)
        else:
            symbol_args.append(arg)
    
    if constant != 1:
        if symbol_args:
            return constant * Mul(*symbol_args)
        return Integer(constant)
    
    if len(new_args) == 1:
        return new_args[0]
    
    return Mul(*new_args)


def _simplify_floor_div_expr(expr, sizevars):
    """Simplify floor division expression"""
    inner_expr, divisor = expr.args
    
    simplified_inner = _simplify_dynamic_coeff(inner_expr, None)
    
    if isinstance(simplified_inner, (int, Integer)):
        result = int(simplified_inner) // int(divisor)
        log.debug("Simplified FloorDiv: %s -> %d", expr, result)
        return Integer(result)
    
    if sizevars is not None:
        try:
            inner_value = sizevars.size_hint(simplified_inner, fallback=None)
            divisor_value = sizevars.size_hint(divisor, fallback=None)
            
            if inner_value is not None and divisor_value is not None:
                result = int(inner_value) // int(divisor_value)
                log.debug("Simplified FloorDiv with size_hint: %s -> %d", expr, result)
                return Integer(result)
        except Exception as e:
            log.debug("Failed to simplify FloorDiv with size_hint: %s", e)
    
    return FloorDiv(simplified_inner, divisor)


def _simplify_dynamic_coeff(expr, kernel=None):
    """
    Simplify expressions with dynamic coefficients.
    
    This function recursively simplifies expressions containing dynamic symbols
    by using size_hint to get concrete values.
    
    Supported patterns:
    1. x0 * ((a*s + b)//c) - dynamic coefficient
    2. x0 * coeff - direct multiplication
    3. FloorDiv(expr, divisor) - floor division
    4. Nested expressions - recursive processing
    
    Args:
        expr: Sympy expression to simplify
        kernel: NPUKernel instance (optional, uses V.graph if None)
        
    Returns:
        Simplified expression or original if cannot simplify
    """
    try:
        sizevars = _get_sizevars(kernel)
        
        if isinstance(expr, (int, Integer)):
            return expr
        
        if isinstance(expr, Symbol):
            return _try_get_concrete_value(expr, sizevars)
        
        if isinstance(expr, Mul):
            return _simplify_mul_expr(expr, sizevars)
        
        if isinstance(expr, FloorDiv):
            return _simplify_floor_div_expr(expr, sizevars)
        
        if isinstance(expr, Add):
            new_args = [_simplify_dynamic_coeff(arg, kernel) for arg in expr.args]
            return expr.func(*new_args)
        
        if hasattr(expr, 'args'):
            new_args = [_simplify_dynamic_coeff(arg, kernel) for arg in expr.args]
            return expr.func(*new_args)
        
        return expr
    
    except Exception as e:
        log.debug("Failed to simplify dynamic coefficient: %s", e)
        return expr


def _extract_base_symbol(expr, kernel):
    """
    Extract base symbol from a potentially composite expression.
    
    This function implements a four-tier fallback strategy:
    1. Simplify dynamic coefficient using size_hint
    2. Simplify using V.graph.sizevars.simplify
    3. Extract free symbols and find matching symbol
    4. Use size_hint to match by concrete value
    
    Args:
        expr: Sympy expression (may be simple symbol or composite)
        kernel: NPUKernel instance with range_tree_nodes and range_tree_nodes_removed
        
    Returns:
        Base symbol if found
        
    Raises:
        KeyError: If base symbol cannot be extracted
    """
    if expr in kernel.range_tree_nodes or expr in kernel.range_tree_nodes_removed:
        log.debug("Base symbol already in dictionary: %s", expr)
        return expr
    
    simplified = _simplify_dynamic_coeff(expr, kernel)
    if simplified != expr:
        log.info("Simplified dynamic coefficient: %s -> %s", expr, simplified)
        return _extract_base_symbol(simplified, kernel)
    
    if V.graph and hasattr(V.graph, 'sizevars'):
        try:
            simplified = V.graph.sizevars.simplify(expr)
            if simplified != expr:
                log.debug("Simplified expression: %s -> %s", expr, simplified)
                if simplified in kernel.range_tree_nodes_removed:
                    log.info("Successfully simplified: %s -> %s", expr, simplified)
                    return simplified
                if simplified in kernel.range_tree_nodes:
                    log.info("Successfully simplified: %s -> %s", expr, simplified)
                    return simplified
        except Exception as e:
            log.debug("Simplify failed for %s: %s", expr, e)
        
        try:
            free_symbols = expr.free_symbols
            for sym in free_symbols:
                if sym in kernel.range_tree_nodes_removed:
                    log.info("Extracted base symbol from %s: found %s", expr, sym)
                    return sym
                if sym in kernel.range_tree_nodes:
                    log.info("Extracted base symbol from %s: found %s", expr, sym)
                    return sym
        except Exception as e:
            log.debug("Free symbols extraction failed for %s: %s", expr, e)
    
    log.error(
        "Failed to extract base symbol from composite expression:\n"
        "  Expression: %s\n"
        "  Type: %s\n"
        "  Free symbols: %s\n"
        "  Available keys in range_tree_nodes: %s\n"
        "  Available keys in range_tree_nodes_removed: %s",
        expr,
        type(expr).__name__,
        expr.free_symbols if hasattr(expr, 'free_symbols') else 'N/A',
        list(kernel.range_tree_nodes.keys()),
        list(kernel.range_tree_nodes_removed.keys())
    )
    
    raise KeyError(
        f"Cannot extract base symbol from composite expression: {expr}\n"
        f"Expression type: {type(expr).__name__}\n"
        f"Free symbols: {expr.free_symbols if hasattr(expr, 'free_symbols') else 'N/A'}"
    )


def _get_numel_for_var(var, kernel):
    """
    Get numel (number of elements) for a variable from range trees.
    
    For composite expressions like x0*coeff, this function extracts the base
    symbol (x0) and returns its numel. This is valid because:
    1. In flattened dimension scenarios, the composite expression represents
       the same iteration space as the base symbol
    2. The numel is used to calculate FloorDiv/ModularIndexing results,
       which are dimension-independent operations
    
    Args:
        var: Variable (may be simple symbol or composite expression)
        kernel: NPUKernel instance
        
    Returns:
        Length of the range tree node
        
    Raises:
        RuntimeError: If variable cannot be found in range trees
    """
    if var in kernel.range_tree_nodes:
        return kernel.range_tree_nodes[var].length
    if var in kernel.range_tree_nodes_removed:
        return kernel.range_tree_nodes_removed[var].length
    
    base_var = _extract_base_symbol(var, kernel)
    if base_var in kernel.range_tree_nodes:
        return kernel.range_tree_nodes[base_var].length
    if base_var in kernel.range_tree_nodes_removed:
        return kernel.range_tree_nodes_removed[base_var].length
    
    raise RuntimeError(
        f"Variable {var} not found in range trees.\n"
        f"Available keys in range_tree_nodes: {list(kernel.range_tree_nodes.keys())}\n"
        f"Available keys in range_tree_nodes_removed: {list(kernel.range_tree_nodes_removed.keys())}"
    )


def _get_parent_axis_for_var(var, kernel):
    """
    Get parent axis for a variable from range trees.
    
    For composite expressions, returns the base symbol's parent axis.
    This is valid because the parent axis defines the iteration structure,
    which is shared between the base symbol and its derived expressions.
    
    Args:
        var: Variable (may be simple symbol or composite expression)
        kernel: NPUKernel instance
        
    Returns:
        IterationRangesEntry for the variable
        
    Raises:
        RuntimeError: If variable cannot be found in range trees
    """
    return _get_range_tree_node(var, kernel)


def detect_flattened_dims(kernel, index):
    """
    Detect flattened dimensions from indexing expressions.
    
    This function analyzes indexing expressions to find dimensions that were
    flattened during code generation. It handles both static and dynamic shapes.
    
    Process:
        1. Traverse the expression tree to find FloorDiv/ModularIndexing
        2. Record each expression in new_vars dictionary
        3. Ensure FloorDiv and ModularIndexing are paired
        
    Args:
        kernel: NPUKernel instance
        index: Index expression to analyze
        
    Returns:
        Dictionary mapping variables to their flattened dimension info:
        {
            var: {
                divisor: [FloorDiv_tuple, ModularIndexing_tuple]
            }
        }
    """
    new_vars = {}
    
    if not isinstance(index, (sympy.core.add.Add, ModularIndexing, FloorDiv)):
        return new_vars

    def init_var_entry(var, key):
        """Initialize entry for a variable if not exists."""
        if var not in new_vars:
            new_vars[var] = {key: [None, None]}
        if key not in new_vars[var]:
            new_vars[var][key] = [None, None]

    def process_modular_indexing(expr):
        """Process ModularIndexing expression."""
        var, divisor, length = expr.args
        init_var_entry(var, length)
        new_vars[var][length][1] = (expr, divisor, length)

    def process_floor_div(expr):
        """Process FloorDiv expression."""
        var, divisor = expr.args
        init_var_entry(var, divisor)
        
        numel = _get_numel_for_var(var, kernel)
        length = expr.eval(numel, divisor)
        new_vars[var][divisor][0] = (expr, divisor, length)

    def detect_flattened_axis(expr):
        """Recursively detect flattened axis in expression."""
        if isinstance(expr, (int, Integer)):
            return
        
        hinted_expr = V.graph.sizevars.symbolic_hint(expr)
        
        if isinstance(hinted_expr, ModularIndexing):
            process_modular_indexing(expr)
        elif isinstance(hinted_expr, FloorDiv):
            process_floor_div(expr)
        else:
            for arg in expr.args:
                detect_flattened_axis(V.graph.sizevars.symbolic_hint(arg))

    # Traverse expression tree
    if isinstance(index, sympy.core.add.Add):
        for arg in index.args:
            detect_flattened_axis(arg)
    elif isinstance(index, (ModularIndexing, FloorDiv)):
        detect_flattened_axis(index)

    # Ensure FloorDiv and ModularIndexing are paired
    for var, divisors in new_vars.items():
        parent_axis = _get_parent_axis_for_var(var, kernel)
        
        for divisor, pair in divisors.items():
            floor_div, modular_idx = pair
            
            # Both missing - nothing to do
            if floor_div is None and modular_idx is None:
                continue
            
            # FloorDiv missing - create it
            if floor_div is None:
                _, _, length = modular_idx
                expr = FloorDiv(var, length)
                new_vars[var][divisor][0] = (expr, length, parent_axis.length // length)
            
            # ModularIndexing missing - create it
            elif modular_idx is None:
                expr = ModularIndexing(var, 1, divisor)
                new_vars[var][divisor][1] = (expr, 1, divisor)

    return new_vars


def _get_range_tree_node(var, kernel):
    """
    Get range tree node for a variable, supporting both simple and composite expressions.
    
    For composite expressions like x0*coeff, this function returns the base symbol's
    range tree node. This is semantically correct because:
    
    1. **Iteration Space Equivalence**: In flattened dimension scenarios, a composite
       expression like x0*(((8000*s1 + 59)//60)) represents the same iteration space
       as the base symbol x0, just with a different stride.
    
    2. **Parent Axis Preservation**: The parent axis defines the loop structure and
       memory access pattern, which is determined by the base symbol's range tree node.
    
    3. **Lookup Correctness**: When calling old_node.parent.lookup(divisor, length),
       the lookup is based on divisor and length, not on the original var expression.
       The parent's lookup method creates new iteration ranges that are independent
       of whether var was a simple symbol or composite expression.
    
    **Important**: This function should only be used when the composite expression
    represents a flattened dimension reconstruction scenario, where the base symbol's
    iteration structure is the correct reference.
    
    Args:
        var: Variable (may be simple symbol or composite expression)
        kernel: NPUKernel instance
        
    Returns:
        IterationRangesEntry for the variable (or its base symbol for composite expressions)
        
    Raises:
        RuntimeError: If variable cannot be found in range trees
    """
    if var in kernel.range_tree_nodes:
        return kernel.range_tree_nodes[var]
    if var in kernel.range_tree_nodes_removed:
        return kernel.range_tree_nodes_removed[var]
    
    base_var = _extract_base_symbol(var, kernel)
    if base_var in kernel.range_tree_nodes:
        return kernel.range_tree_nodes[base_var]
    if base_var in kernel.range_tree_nodes_removed:
        return kernel.range_tree_nodes_removed[base_var]
    
    raise RuntimeError(
        f"Variable {var} not found in range trees.\n"
        f"Available keys in range_tree_nodes: {list(kernel.range_tree_nodes.keys())}\n"
        f"Available keys in range_tree_nodes_removed: {list(kernel.range_tree_nodes_removed.keys())}"
    )


def _process_axis_pair(key, index, old_node, pair, var):
    """
    Process a single FloorDiv/ModularIndexing pair and update indexing.
    
    This function handles the reconstruction of flattened dimensions by:
    1. Creating new range tree nodes for each axis in the pair
    2. Substituting the original expressions with new node symbols
    3. Recording the substitution for later use
    
    Args:
        key: Indexing key (used for debugging)
        index: Current index expression
        old_node: Parent range tree node (from _get_range_tree_node)
        pair: [FloorDiv_tuple, ModularIndexing_tuple] list where:
            - FloorDiv_tuple: (expr, divisor, length) or None
            - ModularIndexing_tuple: (expr, divisor, length) or None
        var: Variable name for substitution tracking (may be composite expression)
        
    Returns:
        Updated index expression after substitution
        
    Note:
        The `var` parameter is used as a key in range_tree_nodes_substituted.
        For composite expressions, this stores the substitution under the
        composite expression key, which is correct for later lookup in
        substituted_dims_in_indexing.
    """
    new_var_expr = sympy.Integer(0)
    origin_axis_length = 0
    
    for axis in pair:
        if axis is None:
            continue
            
        expr, divisor, length = axis
        
        # Lookup or create new range tree node
        # This may raise KeyError if the parent doesn't support the divisor/length
        try:
            new_node = old_node.parent.lookup(divisor, length)
        except Exception as e:
            raise RuntimeError(
                f"Failed to lookup range tree node for divisor={divisor}, length={length}.\n"
                f"Parent node: {old_node}\n"
                f"Expression: {expr}\n"
                f"Original error: {e}"
            ) from e
        
        # Substitute expression with new node symbol
        index = index.subs(expr, new_node.symbol())
        
        if isinstance(expr, FloorDiv):
            new_var_expr = new_var_expr + new_node.symbol() * divisor
            origin_axis_length = divisor * length
        elif isinstance(expr, ModularIndexing):
            new_var_expr = new_var_expr + new_node.symbol()
        
        V.kernel.expr_substituted[expr] = new_node.symbol()
    
    # Record substitution for later use in substituted_dims_in_indexing
    if var not in V.kernel.range_tree_nodes_substituted:
        V.kernel.range_tree_nodes_substituted[var] = []
    V.kernel.range_tree_nodes_substituted[var].append((origin_axis_length, new_var_expr))
    
    return index


def rebuild_flattened_dims(indexing):
    """
    Rebuild flattened dimensions in indexing expressions.
    
    This function detects and rebuilds dimensions that were flattened during
    code generation. It handles both static and dynamic shapes.
    
    Process:
        1. Detect flattened dimensions from indexing expressions
        2. For each flattened dimension, rebuild the original axis structure
        3. Substitute the expressions in the indexing
    
    Args:
        indexing: Dictionary mapping keys to index expressions
        
    Note:
        The `pair` structure from detect_flattened_dims is:
        [FloorDiv_tuple, ModularIndexing_tuple]
        
        Where each tuple is: (expr, divisor, length)
        - expr: The FloorDiv or ModularIndexing expression
        - divisor: The divisor used in the expression
        - length: The length of the resulting dimension
        
        For a flattened dimension like (x // 128) * 128 + (x % 128):
        - FloorDiv_tuple: (FloorDiv(x, 128), 128, length1)
        - ModularIndexing_tuple: (ModularIndexing(x, 0, 127), 128, 128)
    """
    kernel = V.kernel
    
    for key, index in indexing.items():
        flatten_dims = detect_flattened_dims(kernel, index)
        
        for var, flatten_dim in flatten_dims.items():
            old_node = _get_range_tree_node(var, kernel)
            
            for divisor, pair in flatten_dim.items():
                floor_div, modular_idx = pair
                
                # Skip if both are None (shouldn't happen after detect_flattened_dims)
                if floor_div is None and modular_idx is None:
                    continue
                
                # Use ModularIndexing tuple for duplicated_check
                # pair[1] is ModularIndexing_tuple: (expr, divisor, length)
                if modular_idx is not None:
                    expr, _, length = modular_idx
                elif floor_div is not None:
                    # If only FloorDiv exists, use its info
                    expr, _, length = floor_div
                else:
                    continue
                
                # Check if this dimension already exists
                if not old_node.parent.duplicated_check(divisor, length):
                    if expr not in kernel.expr_substituted:
                        kernel.expr_substituted[expr] = old_node.symbol()
                    continue
                
                # Process the axis pair
                index = _process_axis_pair(key, index, old_node, pair, var)
                indexing[key] = index
        
        # Apply all substitutions
        if any(index.find(k) for k in kernel.expr_substituted.keys()):
            indexing[key] = sympy_subs(index, kernel.expr_substituted)


def substituted_dims_in_indexing(self, indexing, kernel, range_tree_nodes_substituted):
    substituted = False
    for var, candidates in range_tree_nodes_substituted.items():
        if not (len(candidates) > 0):
            raise RuntimeError("assert len(candidates) > 0, candidates")
        exprs = sorted(candidates, reverse=True, key=lambda x: x[0])
        # the best candidate is with the longest numel
        numel = exprs[0][0]
        expr = exprs[0][1]
        node = kernel.range_tree_nodes[var]
        if V.graph.sizevars.size_hint(node.length) != numel:
            log.debug("sub nodes (expr%s, numel:%d) can not substitute parent node(%s:%d)",
                      expr, numel, node.symbol(), V.graph.sizevars.size_hint(node.length))
            continue
        for key, index in indexing.items():
            if var in index.free_symbols:
                index = index.subs(var, expr)
                indexing[key] = index
                substituted = True

    return substituted


def generate_body_indexing(body, indices):
    index = list(itertools.chain.from_iterable(indices))
    if not (len(index) == len(body.var_ranges)):
        raise RuntimeError("assert len(index) == len(body.var_ranges), (index, body.var_ranges)")
    if not (all(v not in body.var_ranges for v in index)):
        raise RuntimeError("assert all(v not in body.var_ranges for v in index)")

    replacements = dict(zip(body.var_ranges.keys(), index))
    indexing_map = dict(zip(index, body.var_ranges.keys()))
    setattr(body, 'indexing_map', indexing_map)
    body.indexing = {
        name: sympy_subs(expr, replacements)
        for name, expr in body.indexing_exprs.items()
    }
    setattr(body, 'indirect_replacements', {})
    body.generate_indirect_replacements()

    setattr(body, 'masked_indexing', {})
    body.generate_masked_indexing()


def remove_zero_terms_impl(expr, var_ranges):
    shape_env = V.graph.sizevars.shape_env
    var_to_range = dict(shape_env.var_to_range)
    var_to_range.update(
        {
            k: ValueRanges(
                0, max(0, v - 1) if not has_free_symbols([v]) else IntInfinity()
            )
            for k, v in var_ranges.items()
        }
    )
    for var in expr.free_symbols:
        if var not in var_to_range:
            var_to_range[var] = ValueRanges(0, IntInfinity())

    var_to_range_tuple = cast(
        tuple[tuple[sympy.Symbol, ValueRanges[sympy.Expr]]],
        tuple(var_to_range.items()),
    )

    axioms = []
    for var, upper_bound in var_ranges.items():
        axioms.append(0 <= var)
        axioms.append(var < upper_bound)
    axioms = tuple(axioms) + shape_env.get_axioms()

    def statically_known(expr):
        evaluated = shape_env._maybe_evaluate_static(
            expr,
            axioms=axioms,
            var_to_range=var_to_range_tuple,
        )
        return bool(evaluated)

    def _remove_zero_terms(base, divisor):
        if statically_known(base < divisor):
            return sympy.Integer(0)
        return FloorDiv(base, divisor)
    
    replacements = {}
    for sub_expr in expr.atoms(FloorDiv):
        base, divisor = sub_expr.args
        if statically_known(base < divisor):
            replacements[sub_expr] = sympy.Integer(0)
    
    if replacements:
        expr = expr.xreplace(replacements)
    
    return expr


# Eliminate terms such as 2560(((320p1 + p2)//2560)) when (320*p1 + p2)//2560 is constantly zero
def remove_zero_terms(indexing, var_ranges):
    for key, expr in indexing.items():
        if expr.has(FloorDiv):
            new_expr = remove_zero_terms_impl(expr, var_ranges)
            indexing[key] = new_expr


def remove_zero_modular_indexing_impl(expr, var_ranges):
    """
    Eliminate ModularIndexing expressions that are statically known to be zero.
    
    A ModularIndexing(expr, divisor, modulus) can be simplified to 0 when:
    max(expr) < divisor, because (expr // divisor) = 0 for all possible values.
    
    Args:
        expr: The sympy expression containing ModularIndexing terms
        var_ranges: Dictionary mapping variable names to their upper bounds
        
    Returns:
        The simplified expression with zero-valued ModularIndexing terms replaced
    """
    shape_env = V.graph.sizevars.shape_env
    var_to_range = dict(shape_env.var_to_range)
    var_to_range.update(
        {
            k: ValueRanges(
                0, max(0, v - 1) if not has_free_symbols([v]) else IntInfinity()
            )
            for k, v in var_ranges.items()
        }
    )
    for var in expr.free_symbols:
        if var not in var_to_range:
            var_to_range[var] = ValueRanges(0, IntInfinity())

    var_to_range_tuple = cast(
        tuple[tuple[sympy.Symbol, ValueRanges[sympy.Expr]]],
        tuple(var_to_range.items()),
    )

    axioms = []
    for var, upper_bound in var_ranges.items():
        axioms.append(0 <= var)
        axioms.append(var < upper_bound)
    axioms = tuple(axioms) + shape_env.get_axioms()

    def statically_known(inner_expr):
        evaluated = shape_env._maybe_evaluate_static(
            inner_expr,
            axioms=axioms,
            var_to_range=var_to_range_tuple,
        )
        return bool(evaluated)

    replacements = {}
    for sub_expr in expr.atoms(ModularIndexing):
        expr_to_mod, divisor, modulus = sub_expr.args
        if statically_known(expr_to_mod < divisor):
            replacements[sub_expr] = sympy.Integer(0)
    
    if replacements:
        expr = expr.xreplace(replacements)
    
    return expr


def remove_zero_modular_indexing(indexing, var_ranges):
    """
    Entry point to eliminate zero-valued ModularIndexing terms from indexing dict.
    
    Args:
        indexing: Dictionary of index expressions
        var_ranges: Dictionary mapping variable names to their upper bounds
    """
    for key, expr in indexing.items():
        if expr.has(ModularIndexing):
            new_expr = remove_zero_modular_indexing_impl(expr, var_ranges)
            indexing[key] = new_expr


def simplify_expression_impl(expr):
    """
    Recursively simplify a single expression.
    
    Applies three simplification rules in order:
    1. Dynamic coefficient simplification (_simplify_dynamic_coeff)
    2. Coefficient extraction (extract_modular_indexing_coefficient)
    3. Range check simplification (eliminate_modular)
    
    Args:
        expr: SymPy expression
        
    Returns:
        Simplified expression
    """
    expr = _simplify_dynamic_coeff(expr, V.kernel)
    
    if isinstance(expr, ModularIndexing):
        expr = extract_modular_indexing_coefficient(expr)
    
    if isinstance(expr, ModularIndexing):
        expr = eliminate_modular(expr)
    
    # Base case: Symbol types should be returned directly
    if isinstance(expr, Symbol):
        return expr
    
    # Base case: Integer types should be returned directly
    if isinstance(expr, (int, Integer)):
        return expr
    
    # Recursive case: process child expressions
    if hasattr(expr, 'args') and expr.args:
        new_args = [simplify_expression_impl(arg) for arg in expr.args]
        try:
            return expr.func(*new_args)
        except TypeError:
            return expr
    
    return expr


def simplify_all_expressions(indexing):
    """
    Simplify all expressions in indexing dictionary.
    
    Only processes expressions that contain FloorDiv or ModularIndexing.
    Applies three simplification rules in order:
    1. Dynamic coefficient simplification
    2. Coefficient extraction
    3. Range check simplification
    
    Args:
        indexing: Indexing expression dictionary
    """
    for key, expr in indexing.items():
        # Only process expressions that contain FloorDiv or ModularIndexing
        if expr.has(FloorDiv) or expr.has(ModularIndexing):
            indexing[key] = simplify_expression_impl(expr)


def simplify_indexing_expressions(indexing, var_ranges):
    """
    Main function to simplify indexing expressions.
    
    Includes:
    1. remove_zero_terms: Remove zero terms
    2. simplify_all_expressions: Simplify all expressions (dynamic coefficient, coefficient extraction, range check)
    
    Args:
        indexing: Indexing expression dictionary
        var_ranges: Variable range dictionary
    """
    remove_zero_terms(indexing, var_ranges)
    simplify_all_expressions(indexing)


def analyze_expression(expr, range_tree_nodes):
    """
    Analyze the entire expression, identify all FloorDiv and ModularIndexing expressions
    and determine if they can be split
    
    Parameters:
        expr: sympy expression
        range_tree_nodes: dictionary mapping symbols to range nodes
        
    Returns:
        Dict: analysis result dictionary
    """
    result = {
        "original_expr": str(expr),
        "floordiv_expressions": [],
        "modular_expressions": [],
        "can_split_all": True,
        "split_details": {}
    }
    
    # Recursively collect all FloorDiv and ModularIndexing expressions
    def collect_expressions(sub_expr, path=""):
        """Recursively collect FloorDiv and ModularIndexing expressions"""
        nonlocal result
        
        # If it's a FloorDiv expression
        if isinstance(sub_expr, FloorDiv):
            analysis = analyze_floordiv_expression(sub_expr, range_tree_nodes)
            analysis["path"] = path
            result["floordiv_expressions"].append(analysis)
            
            # Update the can_split_all flag
            if not analysis.get("can_split", True):
                result["can_split_all"] = False
        
        # If it's a ModularIndexing expression
        elif isinstance(sub_expr, ModularIndexing):
            analysis = analyze_modular_expression(sub_expr, range_tree_nodes)
            analysis["path"] = path
            result["modular_expressions"].append(analysis)
            
            # Check if it can be split
            if not analysis.get("can_split", True):
                result["can_split_all"] = False
        
        # Recursively process sub-expressions
        if hasattr(sub_expr, 'args'):
            for i, arg in enumerate(sub_expr.args):
                collect_expressions(arg, f"{path}.args[{i}]")
    
    # Start collection
    collect_expressions(expr, "")
    return result


def calculate_max_remainder(coeff, length, divisor_or_mod):
    """
    Calculate the maximum remainder for term coeff * symbol, where symbol ∈ [0, length-1]
    
    Parameters:
        coeff: coefficient
        length: symbol's value range length (symbol ∈ [0, length-1])
        divisor_or_mod: divisor or modulus
        
    Returns:
        maximum remainder value
    """
    # Try to convert coefficient and divisor/modulus to integers
    coeff_int = int(coeff) if isinstance(coeff, sympy.Integer) else coeff
    divisor_int = int(divisor_or_mod) if isinstance(divisor_or_mod, sympy.Integer) else divisor_or_mod
    
    # If not integers, use conservative estimate
    if coeff_int is None or divisor_int is None:
        return min(divisor_or_mod - 1, coeff * (length - 1))
    
    # If coefficient is 0, remainder is always 0
    if coeff_int == 0:
        return 0
    
    # Calculate greatest common divisor
    g = gcd(coeff_int, divisor_int)
    
    # If length-1 is large enough, can reach maximum remainder divisor_int - g
    # The remainder period is divisor_int/g
    period = divisor_int // g
    
    # If symbol's value range covers the entire period, then maximum remainder is divisor_int - g
    if length - 1 >= period - 1:
        return divisor_int - g
    else:
        # Cannot reach maximum remainder, need to calculate the maximum remainder within the range [0, length-1]
        max_k = length - 1
        
        # Remainder sequence: 0, coeff, 2*coeff, ... mod divisor_int
        # We need to find k ∈ [0, max_k] such that (coeff_int * k) % divisor_int is maximized
        
        # Calculate maximum possible value
        max_possible = coeff_int * max_k
        
        if max_possible < divisor_int:
            # If maximum possible value is less than divisor, then maximum remainder is the maximum possible value
            return max_possible
        else:
            # Calculate max_possible % divisor_int
            remainder = max_possible % divisor_int
            
            # Find the largest multiple of g that does not exceed remainder
            # Because all remainders are multiples of g
            max_remainder = remainder // g * g
            start_k = max(0, max_k - period + 1)
            best_remainder = max_remainder
            
            for k in range(start_k, max_k + 1):
                r = (coeff_int * k) % divisor_int
                if r > best_remainder:
                    best_remainder = r
            
            return best_remainder


def calculate_max_quotient_mod(coeff, length, divisor, modulus):
    """
    Calculate max((coeff * symbol // divisor) % modulus)
    where symbol ∈ [0, length-1]
    
    Optimized version with better performance and safety guards.
    Uses early exit, number theory optimizations, and iteration limits to reduce
    compilation time overhead.
    
    Parameters:
        coeff: coefficient
        length: symbol's value range length (symbol ∈ [0, length-1])
        divisor: divisor for floor division
        modulus: modulus for modular operation
        
    Returns:
        maximum value of (coeff * symbol // divisor) % modulus
    """
    # Try to convert to integers for precise calculation
    try:
        coeff_int = int(coeff)
        divisor_int = int(divisor)
        modulus_int = int(modulus)
    except:
        # Fallback for symbolic values
        # If we can't evaluate concretely, we use a conservative estimate.
        # max((c*s // d) % m) <= min(m-1, max(c*s // d))
        max_symbol = length - 1
        max_term_value = coeff * max_symbol
        max_quotient = max_term_value // divisor
        return min(modulus - 1, max_quotient)
    
    max_symbol = length - 1
    max_term_value = coeff_int * max_symbol
    max_quotient = max_term_value // divisor_int
    
    # Fast path 1: If max quotient is less than modulus, the modulo operation is a no-op
    if max_quotient < modulus_int:
        return max_quotient
    
    # Fast path 2: GCD Optimization
    # If coeff is a multiple of (divisor * modulus), the result is always 0.
    if coeff_int % (divisor_int * modulus_int) == 0:
        return 0
    
    # Check if we can reach modulus-1 using number theory
    # The condition for reaching modulus-1 is related to the period and range.
    # The expression (coeff * k // divisor) % modulus has a period of at most modulus * divisor.
    
    period = modulus_int * divisor_int
    
    # Safety Guard: Limit the number of iterations to prevent compiler hangs
    # in case of large periods (e.g., large primes)
    MAX_ITERATIONS = 10000
    
    # Otherwise, we need to check a limited range
    # The pattern repeats every period, so we only need to check up to period
    check_limit = min(max_symbol + 1, period)
    
    # If the range is too large, fallback to conservative estimate
    if check_limit > MAX_ITERATIONS:
         # Conservative fallback: we know it's < modulus.
         return modulus_int - 1

    max_mod = 0
    
    for k in range(check_limit):
        quotient = (coeff_int * k) // divisor_int
        mod_val = quotient % modulus_int
        if mod_val > max_mod:
            max_mod = mod_val
            # Early exit if we reach the maximum
            if max_mod == modulus_int - 1:
                break
    
    return max_mod


def analyze_floordiv_expression(expr, range_tree_nodes: Dict) -> Dict:
    result = {
        "expression": str(expr),
        "type": "FloorDiv",
        "can_split": False,
        "reason": "",
        "details": {},
        "split_form": ""
    }
    
    if not isinstance(expr, FloorDiv):
        result["reason"] = "not FloorDiv expression"
        return result
    
    arg, divisor = expr.args[0], expr.args[1]
    free_symbols = arg.free_symbols
    num_symbols = len(free_symbols)
    
    result["details"]["divisor"] = divisor
    result["details"]["expr"] = arg
    result["details"]["num_symbols"] = num_symbols
    result["details"]["symbols"] = list(free_symbols)
    
    # Multi-dimensional memory access expressions (≥2 dimensions) require splitting;
    # unary(single-dimension) expressions do not.
    if num_symbols < 2:
        result["can_split"] = True
        result["reason"] = f"num_symbols {num_symbols} < 2, no need split"
        return result
    
    if not isinstance(arg, sympy.Add):
        result["reason"] = f"expr {arg} not sympy.Add expression, can not split"
        return result
    
    add_terms = arg.args
    max_remainder_sum = 0
    term_details = []
    
    for term in add_terms:
        term_info = {
            "term": term,
            "coeff": 1,
            "symbol": None,
            "length": None,
            "max_value": None,
            "max_remainder": None
        }
        term_details.append(term_info)

        coeff = 1
        symbol = None
        
        if isinstance(term, sympy.Symbol):
            symbol = term
        elif isinstance(term, sympy.Mul):
            constant_factors = []
            for factor in term.args:
                if isinstance(factor, sympy.Symbol):
                    symbol = factor
                elif factor.is_number:
                    constant_factors.append(factor)
            
            if constant_factors:
                coeff = 1
                for cf in constant_factors:
                    coeff *= cf
        
        term_info["coeff"] = coeff
        term_info["symbol"] = symbol
        
        if symbol is None:
            result["reason"] = f"term {term} with no symbol"
            result["details"]["term_details"] = term_details
            return result
        
        if symbol not in range_tree_nodes:
            result["reason"] = f"symbol {symbol} not in range_tree_nodes"
            result["details"]["term_details"] = term_details
            return result
        
        length = range_tree_nodes[symbol].length
        term_info["length"] = length
        
        max_term_value = coeff * (length - 1)
        term_info["max_value"] = max_term_value
        
        max_remainder = calculate_max_remainder(coeff, length, divisor)
        term_info["max_remainder"] = max_remainder
        
        max_remainder_sum += max_remainder
    
    result["details"]["term_details"] = term_details
    result["details"]["max_remainder_sum"] = max_remainder_sum
    
    if max_remainder_sum < divisor:
        result["can_split"] = True
        result["reason"] = f"expr can split, max_remainder_sum {max_remainder_sum} < divisor {divisor}"
        
        split_terms = []
        for term in add_terms:
            split_terms.append(f"({term} // {divisor})")
        
        result["split_form"] = " + ".join(split_terms)
    else:
        result["reason"] = f"expr can not split, max_remainder_sum {max_remainder_sum} >= divisor {divisor}"
    
    return result


def analyze_modular_expression(expr, range_tree_nodes: Dict) -> Dict:
    """
    Analyze a single ModularIndexing expression
    
    ModularIndexing(expr, divisor, modulus) = (expr // divisor) % modulus
    
    Split condition for ModularIndexing(a + b, divisor, modulus):
    1. No carry in floor division: max(a % divisor) + max(b % divisor) < divisor
    2. No overflow in modular: max((a // divisor) % modulus) + max((b // divisor) % modulus) < modulus
    
    These two conditions are NECESSARY and SUFFICIENT.
    
    Parameters:
        expr: ModularIndexing expression
        range_tree_nodes: dictionary mapping symbols to range nodes
        
    Returns:
        Dict: analysis result dictionary
    """
    result = {
        "expression": str(expr),
        "type": "ModularIndexing",
        "can_split": False,
        "reason": "",
        "details": {},
        "split_form": ""
    }
    
    # Check number of arguments
    args = expr.args
    if len(args) != 3:
        result["reason"] = f"ModularIndexing must have 3 args, but {len(args)} found"
        return result
    
    expr_to_mod, divisor, modulus = args
    
    # Check free symbols in expr_to_mod
    free_symbols = expr_to_mod.free_symbols
    num_symbols = len(free_symbols)
    
    result["details"]["expr_to_mod"] = expr_to_mod
    result["details"]["divisor"] = divisor
    result["details"]["modulus"] = modulus
    result["details"]["num_symbols"] = num_symbols
    result["details"]["symbols"] = list(free_symbols)
    
    if num_symbols < 2:
        result["can_split"] = True
        result["reason"] = f"num_symbols {num_symbols} < 2, no need split"
        return result
    
    # Check if expr_to_mod is an addition
    if not isinstance(expr_to_mod, sympy.Add):
        result["can_split"] = True
        result["reason"] = f"expr {expr_to_mod} not sympy.Add expression, no need split"
        return result
    
    # Get concrete values for divisor and modulus
    divisor_val = V.graph.sizevars.symbolic_hint(divisor)
    modulus_val = V.graph.sizevars.symbolic_hint(modulus)
    
    # Calculate the maximum values for both conditions
    add_terms = expr_to_mod.args
    term_details = []
    
    max_remainder_sum = 0        # For condition 1: max(expr % divisor)
    max_quotient_mod_sum = 0     # For condition 2: max((expr // divisor) % modulus)
    
    for term in add_terms:
        term_info = {
            "term": term,
            "coeff": 1,
            "symbol": None,
            "length": None,
            "max_value": None,
            "max_remainder": None,        # max(term % divisor)
            "max_floor_div": None,        # max(term // divisor)
            "max_quotient_mod": None      # max((term // divisor) % modulus)
        }
        term_details.append(term_info)

        # Extract coefficient and symbol
        coeff = 1
        symbol = None
        
        if isinstance(term, sympy.Symbol):
            symbol = term
        elif isinstance(term, sympy.Mul):
            constant_factors = []
            for factor in term.args:
                if isinstance(factor, sympy.Symbol):
                    symbol = factor
                elif factor.is_number:
                    constant_factors.append(factor)
            
            if constant_factors:
                coeff = 1
                for cf in constant_factors:
                    coeff *= cf
        
        term_info["coeff"] = coeff
        term_info["symbol"] = symbol
        
        if symbol is None:
            result["reason"] = f"term {term} with no symbol"
            result["details"]["term_details"] = term_details
            return result
        
        # Get symbol's length
        if symbol not in range_tree_nodes:
            result["reason"] = f"symbol {symbol} not in range_tree_nodes"
            result["details"]["term_details"] = term_details
            return result
        
        node = range_tree_nodes[symbol]
        length = V.graph.sizevars.size_hint(node.length)
        term_info["length"] = length
        
        # Calculate maximum possible value
        max_term_value = coeff * (length - 1)
        term_info["max_value"] = max_term_value
        
        # Condition 1 - Calculate max(term % divisor)
        # Use divisor_val, NOT (modulus - divisor + 1)
        max_remainder = calculate_max_remainder(coeff, length, divisor_val)
        term_info["max_remainder"] = max_remainder
        
        # Condition 2 - Calculate max((term // divisor) % modulus)
        # Use precise calculation
        max_quotient_mod = calculate_max_quotient_mod(
            coeff, length, divisor_val, modulus_val
        )
        term_info["max_quotient_mod"] = max_quotient_mod
        
        max_remainder_sum += max_remainder
        max_quotient_mod_sum += max_quotient_mod
    
    result["details"]["term_details"] = term_details
    result["details"]["max_remainder_sum"] = max_remainder_sum
    result["details"]["max_quotient_mod_sum"] = max_quotient_mod_sum
    result["details"]["divisor_val"] = divisor_val
    result["details"]["modulus_val"] = modulus_val
    
    # Check both necessary and sufficient conditions
    condition1 = max_remainder_sum < divisor_val      # Condition 1: no carry
    condition2 = max_quotient_mod_sum < modulus_val   # Condition 2: no overflow
    
    if condition1 and condition2:
        result["can_split"] = True
        result["reason"] = (
            f"expr can split: no carry ({max_remainder_sum} < {divisor_val}) "
            f"and no overflow ({max_quotient_mod_sum} < {modulus_val})"
        )
        
        # Generate the split expression form
        split_terms = []
        for term in add_terms:
            split_terms.append(f"ModularIndexing({term}, {divisor}, {modulus})")
        
        result["split_form"] = " + ".join(split_terms)
    else:
        reasons = []
        if not condition1:
            reasons.append(f"carry in floor div: {max_remainder_sum} >= {divisor_val}")
        if not condition2:
            reasons.append(f"overflow in modular: {max_quotient_mod_sum} >= {modulus_val}")
        result["reason"] = f"expr can not split: {', '.join(reasons)}"
    
    return result


def extract_modular_indexing_coefficient(expr):
    """
    Extract coefficient from ModularIndexing expression
    
    Convert ModularIndexing(k*x, lower, upper) to k * ModularIndexing(x, lower, upper/k)
    Condition: k is a constant and can divide (upper - lower + 1)
    """
    if not isinstance(expr, ModularIndexing):
        return expr
    
    args = expr.args
    if len(args) != 3:
        return expr
    
    expr_to_mod, lower, upper = args
    
    # Check if expr_to_mod is a multiplication expression
    if isinstance(expr_to_mod, sympy.Mul):
        # Find constant coefficient
        coefficient = 1
        other_factors = []
        
        for factor in expr_to_mod.args:
            # Check if it's an integer constant
            if isinstance(factor, sympy.Integer) and factor.is_constant():
                coefficient = coefficient * factor
            else:
                other_factors.append(factor)
        
        # If a constant coefficient greater than 1 is found
        if coefficient != 1:
            # Calculate modulus range
            mod_range = V.graph.sizevars.symbolic_hint(upper - lower + 1)
            
            # Check if coefficient can divide modulus range
            if mod_range % coefficient == 0:
                # Construct new ModularIndexing arguments
                if other_factors:
                    if len(other_factors) == 1:
                        new_expr = other_factors[0]
                    else:
                        new_expr = sympy.Mul(*other_factors)
                else:
                    # If no other factors, use 1
                    new_expr = sympy.Integer(1)
                
                # Calculate new upper bound
                new_upper = lower + mod_range // coefficient - 1
                
                # Create new ModularIndexing
                new_mod = ModularIndexing(new_expr, lower, new_upper)
                
                # Return coefficient multiplied by new ModularIndexing
                return coefficient * new_mod
    
    return expr


def eliminate_zero_term(term):
    if isinstance(term, Integer):
        return term
    expr, divisor = term.args
    if not isinstance(expr, sympy.Symbol):
        return term
    if (expr in V.kernel.range_tree_nodes):
        numel = V.kernel.range_tree_nodes[expr].length
    else:
        numel = V.kernel.range_tree_nodes_removed[expr].length
    
    length = term.eval(numel, divisor)
    if length == 0:
        return sympy.Integer(0)
    return term


def eliminate_modular(term):
    """
    Eliminate unnecessary ModularIndexing expressions
    
    When ModularIndexing(expr, lower, upper) has the same range as the entire range,
    it can be simplified to expr itself.
    
    Simplification condition:
    - If expr's length <= (upper - lower + 1), then ModularIndexing(expr, lower, upper) = expr
    
    Parameters:
        term: ModularIndexing expression
        
    Returns:
        Simplified expression or original expression
    """
    # If not a ModularIndexing expression, return directly
    if not isinstance(term, sympy.Function) or term.func.__name__ != 'ModularIndexing':
        return term
    
    # Get arguments
    expr, lower, upper = term.args
    
    # Calculate modulus = upper - lower + 1
    modulus = upper - lower + 1
    
    # Get symbol's length information
    def get_symbol_length(symbol: sympy.Symbol) -> Optional[int]:
        """Get symbol's length (from range tree), using size_hint to convert to constant"""
        node = None
        if symbol in V.kernel.range_tree_nodes:
            node = V.kernel.range_tree_nodes[symbol]
        elif symbol in V.kernel.range_tree_nodes_removed:
            node = V.kernel.range_tree_nodes_removed[symbol]
        
        if node is not None:
            # Use size_hint to convert dynamic length to constant value
            length = V.graph.sizevars.size_hint(node.length, fallback=None)
            return length
        return None
    
    # Handle symbol expression
    if isinstance(expr, sympy.Symbol):
        numel = get_symbol_length(expr)
        if numel is not None:
            # Check if numel <= modulus
            if numel <= modulus:
                return expr
    
    # Handle multiplication expression
    elif isinstance(expr, sympy.Mul):
        # Try to extract coefficient and variable
        coeff = 1
        var = None
        
        for arg in expr.args:
            if isinstance(arg, sympy.Symbol):
                var = arg
            elif arg.is_number:
                coeff *= arg
            else:
                # Contains complex cases with non-symbols and non-numbers, not supported yet
                return term
        
        if var is not None:
            numel = get_symbol_length(var)
            if numel is not None:
                # Check if coeff * numel <= modulus
                if coeff * numel <= modulus:
                    return expr  # Return entire multiplication expression
    
    # Unsupported cases, return original expression
    return term


def split_expression(expr):
    """
    Split expression according to specified logic:
    1. If it's an Add/Mul expression, split into multiple args, recursively process each arg
    2. If it's a // expression (floor division), split it
    3. If it's a ModularIndexing expression, split it
    """
    # 1. If it's an Add expression
    if isinstance(expr, sympy.Add):
        # Recursively process each argument, then reconstruct Add
        new_args = [split_expression(arg) for arg in expr.args]
        return sympy.Add(*new_args)

    # 2. If it's a Mul expression
    elif isinstance(expr, sympy.Mul):
        # Recursively process each argument, then reconstruct Mul
        new_args = [split_expression(arg) for arg in expr.args]
        return sympy.Mul(*new_args)

    # 3. If it's a floor division expression
    elif isinstance(expr, FloorDiv):
        # Get floor arguments
        arg = expr.args[0]
        divisor = expr.args[1]
        
        # Check if arg is Add
        if isinstance(arg, sympy.Add):
            # Assume denominator is 1: floor(a+b) -> floor(a) + floor(b)
            split_terms = []
            for term in arg.args:
                new_term = FloorDiv(term, divisor)
                new_term = eliminate_zero_term(new_term)
                split_terms.append(new_term)
            return sympy.Add(*split_terms)
        
        # Cannot split, return original expression
        return expr
    
    # 4. If it's a ModularIndexing expression
    elif isinstance(expr, ModularIndexing):
        args = expr.args
        expr_to_mod, lower, upper = args

        # If first argument is Add, split it
        if isinstance(expr_to_mod, sympy.Add):
            # Split: ModularIndexing(a+b, lower, upper) -> 
            # ModularIndexing(a, lower, upper) + ModularIndexing(b, lower, upper)
            split_terms = []
            for term in expr_to_mod.args:
                new_mod = ModularIndexing(term, lower, upper)
                # ModularIndexing(16*z0, 1, 128) -> 16*ModularIndexing(z0, 1, 8)
                new_mod = eliminate_modular(new_mod)
                new_mod = extract_modular_indexing_coefficient(new_mod)
                split_terms.append(new_mod)
            return sympy.Add(*split_terms)
        else:
            new_mod = ModularIndexing(expr_to_mod, lower, upper)
            new_mod = eliminate_modular(new_mod)
            new_mod = extract_modular_indexing_coefficient(new_mod)
            return new_mod

    # 5. Other types of expressions, return directly
    else:
        return expr


def transform_dims_in_indexing(self, indices):
    if self.indexing is None:
        simplify_indexing_expressions(self.indexing_exprs, self.var_ranges)
        generate_body_indexing(self, indices)
    
    log.debug(f"[Linear] ori indexing:{self.indexing}\nV.kernel.range_tree_nodes:{V.kernel.range_tree_nodes}")
    for key, index_expr in self.indexing.items():
        analyse_res = analyze_expression(index_expr, V.kernel.range_tree_nodes)
        log.debug(f"[Linear] linear analyse res:{analyse_res}")
        if not analyse_res["can_split_all"]:
            raise ValueError(f"Can not split expression:{self.indexing}"\
                             f"\nrange_tree_nodes:{V.kernel.range_tree_nodes}"\
                             f"\nanalyse_res:{analyse_res}")
        self.indexing[key] = split_expression(index_expr)
    print(f'[Linear] after split indexing:{self.indexing}')
    
    remove_zero_modular_indexing(self.indexing, self.var_ranges)
    print(f'[Linear] after remove_zero_modular_indexing:{self.indexing}')

    if V.kernel is not None and isinstance(V.kernel, NPUIndexTritonKernel):
        rebuild_flattened_dims(self.indexing)


# subsititude indirct var with real axis var 
def substitube_indirect_index(self, index):
    indirect_var = None 
    
    for symbol in index.free_symbols:
        indirect_var = get_indirect_var(str(symbol))
        if indirect_var:
            break

    if indirect_var:
        indirect_symbol = sympy_index_symbol(indirect_var)
        if not self.indirect_replacements.get(indirect_symbol, None):
            return None
        tmp_index = sympy_subs(index, self.indirect_replacements)
        return self.substitube_indirect_index(tmp_index)
    return index


def get_load_index_from_subblock(loop_body, subblock):
    node_map = {}
    for node in subblock.graph.nodes:
        node_map[node.name] = node
        load_index = get_indirect_index(loop_body, node, node_map)
        if load_index:
            return load_index
    
    return None


def analyze_all_index(all_indexs):
    if not all_indexs:
        return None

    if not all(all_indexs[0] == index for index in all_indexs):
        return None
    return all_indexs[0]


def get_indirect_index(loop_body, find_node, node_map):
    all_indexs = []
    for node in find_node.args:
        if not isinstance(node, torch.fx.node.Node):
            continue
        node = node_map[node.name]
        if 'get_index' in node.name:
            return node.args[0]
        if 'masked_subblock' in node.name:
            if node.name not in loop_body.subblocks:
                raise RuntimeError(f"can't find {node.name} in loopbody")
            load_index = get_load_index_from_subblock(loop_body, loop_body.subblocks[node.name])
        else:
            load_index = get_indirect_index(loop_body, node, node_map)
        if load_index:
            all_indexs.append(load_index)

    return analyze_all_index(all_indexs)


def define_npu_kernel_type(loop_body):
    '''
        For indirect load + sum pattern: simt_only is faster
    '''
    pointwise_op_list = [
        'mul',
        'add'
    ]

    def check_pointwise_op(reduction_index):
        for pointwise_op in pointwise_op_list:
            if pointwise_op in reduction_index:
                return True
        return False
    if inductor_indirect_memory_mode != str(NPUKernelType.SIMD_SIMT_MIX):
        return NPUKernelType(inductor_indirect_memory_mode)

    node_map = {}
    for node in loop_body.root_block.graph.nodes:
        node_map[node.name] = node
        if 'reduction' == node.name:
            reduction_type_pos = 3 # 3 is reduction_type_pos
            reduction_index_pos = 4 # 4 is reduction_index_pos
            load_index_pos = 2 # 2 is load index position
            reduction_type = node.args[reduction_type_pos]
            if reduction_type != 'sum':
                continue
            reduction_index = str(node.args[reduction_index_pos])
            if 'load' in reduction_index:
                if reduction_index not in node_map:
                    continue
                load_node = node_map[reduction_index]
                if load_node.args[load_index_pos].name not in node_map:
                    continue
                get_load_index = node_map[load_node.args[load_index_pos].name]
                load_index = get_load_index.args[0]
                if load_index not in loop_body.indexing:
                    continue
                if 'indirect' in str(loop_body.indexing[load_index]):
                    return NPUKernelType.SIMT_ONLY
                    
            elif check_pointwise_op(reduction_index):
                pointwise_node = node_map.get(reduction_index, None)
                if pointwise_node is None:
                    continue           
                pointwise_inputs = pointwise_node.args
                for pointwise_input in pointwise_inputs:
                    if 'load' not in pointwise_input.name:
                        continue
                    load_node = node_map.get(pointwise_input.name, None)
                    if load_node is None:
                        continue
                    get_load_index = node_map.get(load_node.args[load_index_pos].name, None)
                    if get_load_index is None:
                        continue                 
                    load_index = get_load_index.args[0]
                    if load_index not in loop_body.indexing:
                        continue
                    if 'indirect' in str(loop_body.indexing[load_index]):
                        return NPUKernelType.SIMT_ONLY

    return NPUKernelType(inductor_indirect_memory_mode)


def get_masked_index(loop_body, find_node, node_map):
    all_load_indexs = set()
    for node in find_node.args:
        if not isinstance(node, torch.fx.node.Node):
            continue
        if node.name not in node_map:
            continue
        node = node_map[node.name]
        if 'get_index' in node.name:
            return {node.args[0]}
        if 'masked_subblock' in node.name:
            continue
        else:
            load_index = get_masked_index(loop_body, node, node_map)
        if load_index:
            all_load_indexs = all_load_indexs.union(load_index)

    return all_load_indexs


def generate_masked_indexing(self):
    masked_index_ids = {}

    def add_masked_indexing_from_graph(graph):
        node_map = {}
        for node in graph.nodes:
            node_map[node.name] = node
            if 'masked_subblock' in node.name:
                masked_indexs = get_masked_index(self, node.args[0], node_map)
                masked_index_ids[node.name] = masked_indexs

    add_masked_indexing_from_graph(self.root_block.graph)
    for subblock in self.subblocks.values():
        add_masked_indexing_from_graph(subblock.graph)

    for subblock_name in self.subblocks:
        if subblock_name in masked_index_ids:
            # change indexid to real index
            index_vars = set()
            for index_id in masked_index_ids[subblock_name]:
                coefficients_dict = self.indexing[index_id].as_coefficients_dict()
                for key, _ in coefficients_dict.items():
                    if not key.free_symbols:
                        continue
                    index_vars = index_vars.union(key.free_symbols)
            self.masked_indexing[subblock_name] = set(str(var) for var in index_vars)


def generate_indirect_replacements(self):
    '''
    ir:
        get_index=self.get_index('index0')
        load=ops.load('arg2_1', get_index)
        set_indirect0=ops.set_indirect(load)
    find { indirect0 : index0 }
    '''
    node_map = {}
    indirect_node_map = {}
    for node in self.root_block.graph.nodes:
        node_map[node.name] = node
        index_select_var = get_indirect_mem_var(node.name)
        if index_select_var:
            indirect_var = node.args[4]
            if indirect_var in indirect_node_map:
                indirect_node = indirect_node_map[indirect_var]
                indirect_node.meta['indirect_template'] = True
            indirect_var_symbol = sympy_index_symbol(indirect_var)
            origin_index = self.indirect_replacements.get(indirect_var_symbol, "")
            if 'indirect' in str(origin_index):
                node.meta['multi_indirect_index'] = True
            continue
        indirect_var = get_indirect_var(node.name)
        if indirect_var is None:
            continue
        indirect_var_symbol = sympy_index_symbol(indirect_var)
        if inductor_indirect_memory_mode:
            V.kernel.npu_kernel_type = define_npu_kernel_type(self)
        indirect_node_map[indirect_var] = node

        load_index = get_indirect_index(self, node, node_map)
        if load_index is None:
            continue

        origin_index = self.indexing[load_index]
        self.indirect_replacements[indirect_var_symbol] = origin_index


# select tiling axis, recover missing dimensions,
def loopbody__call__(self, *indices):
    if self.indexing is None:
        generate_body_indexing(self, indices)
    result = self.root_block()
    self.indexing = None
    return result


def loop_body_block_index_select(self, name: str, index: sympy.Expr, indirect_var, set_indirect, bound, index_select_type):
    index = self._simplify(index)
    index = self._add_index(index, MemoryUsageType.LOAD, buffer_name=name)
    return self._inner.index_select(name, index, indirect_var, str(set_indirect), bound, index_select_type)


def simplify_indexing_index_select(self, name: str, index: sympy.Expr, indirect_var, set_indirect, bound, index_select_type):
    return self._inner.index_select(name, self._simplify(index), indirect_var, str(set_indirect), bound, index_select_type)


def loop_body_block_gather_template(self, name: str, index: sympy.Expr, indirect_var, set_indirect, index_boundary):
    index = self._simplify(index)
    index = self._add_index(index, MemoryUsageType.LOAD, buffer_name=name)
    return self._inner.gather_template(name, index, indirect_var, str(set_indirect), index_boundary)


def simplify_indexing_gather_template(self, name: str, index: sympy.Expr, indirect_var, set_indirect, index_boundary):
    return self._inner.gather_template(name, self._simplify(index), indirect_var, str(set_indirect), index_boundary)


def loop_body_block_indexput_template(self, name, index, value, indirect_var, boundary):
    index = self._simplify(index)
    index = self._add_index(
        index, MemoryUsageType.STORE, buffer_name=name
    )
    return self._inner.indexput_template(name, index, value, str(indirect_var), boundary)


def simplify_indexing_indexput_template(self, name, index, value, indirect_var, boundary):
    return self._inner.indexput_template(name, self._simplify(index), value, str(indirect_var), boundary)


def loop_body_block_scatter_template(self, name, index, value, indirect_var, boundary):
    index = self._simplify(index)
    index = self._add_index(
        index, MemoryUsageType.STORE, buffer_name=name
    )
    return self._inner.scatter_template(name, index, value, str(indirect_var), boundary)


def simplify_indexing_scatter_template(self, name, index, value, indirect_var, boundary):
    return self._inner.scatter_template(name, self._simplify(index), value, str(indirect_var), boundary)


def loop_body_block_cat_store(self, dst, src, size, store_offset_index, output_buffer_index):
    store_offset_index = self._simplify(store_offset_index)
    store_offset_index = self._add_index(store_offset_index, MemoryUsageType.STORE, buffer_name=dst)
    output_buffer_index = self._simplify(output_buffer_index)
    output_buffer_index = self._add_index(output_buffer_index, MemoryUsageType.STORE, buffer_name=dst)
    return self._inner.cat_store(dst, src, size, store_offset_index, output_buffer_index)


def simplify_indexing_cat_store(self, dst, src, size, store_offset_index, output_buffer_index):
    return self._inner.cat_store(dst, src, size, self._simplify(store_offset_index), self._simplify(output_buffer_index))


# ============================================================================
# Patch functions for dynamic shape support
# ============================================================================

from torch._inductor import ir as torch_ir
from torch._inductor.virtualized import ops


@classmethod
def _patch_reduction_create(
        cls,
        device: torch.device,
        dst_dtype: torch.dtype,
        src_dtype: torch.dtype,
        inner_fn,
        ranges,
        reduction_ranges,
        reduction_type: str,
        reduction_hint: torch_ir.ReductionHint = torch_ir.ReductionHint.DEFAULT,
        input_node=None,
):
    """
    Patched version of Reduction.create to handle dynamic shape (split is Symbol).
    """
    reduction_numel = V.graph.sizevars.simplify(sympy_product(reduction_ranges))

    if reduction_numel == 0:
        # N.B. This is a hack to generate the literal of the given type
        # Ideally, we should be fixing `def constant` in triton.py
        # but it breaks due to hardcoded dtypes in other places
        def py_cnst(val: object):
            if dst_dtype == torch.bool:
                return bool(val)
            elif dst_dtype.is_floating_point:
                return float(val)
            else:
                return int(val)

        rtypes_to_inits = {
            "sum": py_cnst(0),
            "xor_sum": py_cnst(0),
            "prod": py_cnst(1),
            "any": py_cnst(0),
            # "all" is desugared to `!any(!val)`
        }

        assert reduction_type in rtypes_to_inits.keys(), (
            f"{reduction_type} not supported for zero-dimension tensors!"
        )

        def const_fn(index: int):
            return ops.constant(rtypes_to_inits[reduction_type], dst_dtype)

        return torch_ir.Pointwise.create(
            device=device,
            dtype=src_dtype,
            inner_fn=const_fn,
            ranges=list(ranges),
        )

    if reduction_numel == 1:
        # this reduction is actually a pointwise op
        if reduction_type in ("argmin", "argmax"):

            def fn(index: int):
                return ops.constant(0, dst_dtype)

        else:

            def fn(index: int):
                reduction_index = [sympy.S.Zero for _ in reduction_ranges]
                return inner_fn(index, reduction_index)

        return torch_ir.Pointwise.create(
            device=device, dtype=dst_dtype, inner_fn=fn, ranges=ranges
        )

    if (
        isinstance(reduction_numel, Integer)
        and V.graph.sizevars.size_hint(reduction_numel)
        < config.unroll_reductions_threshold
        and (sympy_product(ranges) != 1 or torch_ir.is_gpu(device.type))
    ):
        # NB: This works around `https://github.com/pytorch/pytorch/issues/140457`
        # since turning reductions into pointwise ops can exacerbate this problem
        return torch_ir.Pointwise.create(
            device=device,
            dtype=dst_dtype,
            inner_fn=cls._unroll_reduction_fn(
                inner_fn, reduction_ranges, reduction_type, src_dtype
            ),
            ranges=ranges,
        )

    # triton doesn't support reduce to single element well, so break it up
    hint, split = cls.num_splits(
        device,
        dst_dtype,
        src_dtype,
        inner_fn,
        ranges,
        reduction_ranges,
        reduction_type,
        reduction_numel,
        input_node,
    )
    # intermediate reduction in split can contain complex indexing,
    # and num_splits will fail to correctly set the hint
    # reuse the passed hint if available
    if reduction_hint == ReductionHint.DEFAULT:
        reduction_hint = hint
    if split == -1:
        assert input_node is not None
        new_ranges, new_reduction_ranges = torch_ir.extract_input_node_reduction_ranges(
            input_node
        )
        assert new_ranges is not None
        assert new_reduction_ranges is not None
        return cls.create_multilayer_existing_ranges(
            device,
            dst_dtype,
            src_dtype,
            inner_fn,
            ranges,
            reduction_ranges,
            new_ranges,
            new_reduction_ranges,
            reduction_type,
            reduction_hint,
        )
    elif (isinstance(split, (int, sympy.Integer)) and split > 1) or isinstance(split, sympy.Symbol):
        # triton doesn't support reduce to single element well, so break it up
        return cls.create_multilayer(
            device,
            dst_dtype,
            src_dtype,
            inner_fn,
            ranges,
            reduction_ranges,
            reduction_type,
            split,
            reduction_hint,
        )

    return torch_ir.TensorBox.create(
        torch_ir.Reduction(
            device=device,
            dtype=dst_dtype,
            inner_fn=inner_fn,
            ranges=ranges,
            reduction_ranges=reduction_ranges,
            reduction_type=reduction_type,
            src_dtype=src_dtype,
            reduction_hint=reduction_hint,
        )
    )


@staticmethod
def _patch_multilayer_second_step_hint(
    split, numel_hint: int, reduction_hint
):
    """
    Patched version to handle dynamic shape (split is Symbol).
    """
    if isinstance(split, sympy.Symbol):
        return reduction_hint
    
    if split == -1:
        return reduction_hint
    if split <= 512 and numel_hint <= 512 and reduction_hint == torch_ir.ReductionHint.OUTER:
        return torch_ir.ReductionHint.OUTER_TINY
    if (
        split <= 1024
        and numel_hint <= 256
        and reduction_hint == torch_ir.ReductionHint.OUTER
    ):
        return torch_ir.ReductionHint.OUTER_TINY

    return reduction_hint


@classmethod
def _patch_multilayer_wrap_loader(
    cls,
    loader,
    reduction_ranges,
    reduction_numel,
    split,
    block_size,
    default,
):
    """
    Patched version to handle dynamic shape (split is Symbol).
    """
    reindex = torch_ir.View.dynamic_reshape_indexer(reduction_ranges, [reduction_numel])
    
    if isinstance(split, sympy.Symbol):
        need_mask = True
    else:
        need_mask = not V.graph.sizevars.is_expr_static_and_true(
            sympy.Eq(reduction_numel % split, 0)
        )

    def wrapper_fn(index, reduction_index):
        (reduction_index,) = reduction_index
        *new_index, reduction_block = index
        indices = block_size * reduction_block + reduction_index

        def body():
            return loader(new_index, reindex([indices]))

        if need_mask:
            mask = ops.lt(
                ops.index_expr(indices, torch.int32),
                ops.index_expr(reduction_numel, torch.int32),
            )
            return ops.masked(mask, body, default)
        else:
            return body()

    return wrapper_fn


# Apply patches at module load time
def _apply_dynamic_shape_patches():
    """Apply patches for dynamic shape support."""
    torch_ir.Reduction.num_splits = staticmethod(_patch_num_splits)
    torch_ir.Reduction.create = _patch_reduction_create
    torch_ir.Reduction._multilayer_second_step_hint = _patch_multilayer_second_step_hint
    torch_ir.Reduction._multilayer_wrap_loader = _patch_multilayer_wrap_loader


# Auto-apply patches when module is imported
_apply_dynamic_shape_patches()