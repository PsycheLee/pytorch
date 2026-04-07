from typing import Iterable, List, Tuple

from torch._inductor.codegen.common import free_symbol_is_type
from torch.utils._sympy.symbol import SymT


def _append_stride_info(index, current_entry, symbol_stride_map):
    for var, stride in index.as_coefficients_dict().items():
        if var.is_Symbol and var not in symbol_stride_map and not free_symbol_is_type(var, SymT.INDIRECT):
            symbol_stride_map[var] = stride
        if var.is_Symbol and not free_symbol_is_type(var, SymT.INDIRECT):
            current_entry["var_stride"].append((str(var), str(stride)))


def _finalize_stride_collection(symbol_stride_map):
    sorted_items = sorted(symbol_stride_map.items(), key=lambda x: x[1], reverse=False)
    sorted_keys = [key for key, _ in sorted_items]
    return sorted_keys, list(symbol_stride_map.items())


def collect_stride_sorted_vars_from_indexings(indexings: Iterable):
    symbol_stride_map = {}
    debug_entries: List[dict] = []
    for index in indexings:
        current_entry = {
            "index_expr": str(index),
            "var_stride": [],
        }
        _append_stride_info(index, current_entry, symbol_stride_map)
        debug_entries.append(current_entry)
    sorted_keys, symbol_stride_items = _finalize_stride_collection(symbol_stride_map)
    return sorted_keys, debug_entries, symbol_stride_items


def collect_stride_sorted_vars_from_nodes(node_schedule: Iterable, skipped_nodes: Tuple):
    symbol_stride_map = {}
    debug_entries: List[dict] = []
    for node in node_schedule:
        if node in skipped_nodes:
            continue
        body = getattr(node, "_body", None)
        indexing_list = getattr(body, "indexing", None)
        if not indexing_list:
            continue
        for key, index in indexing_list.items():
            current_entry = {
                "node": type(node).__name__,
                "index_key": str(key),
                "index_expr": str(index),
                "var_stride": [],
            }
            _append_stride_info(index, current_entry, symbol_stride_map)
            debug_entries.append(current_entry)
    sorted_keys, symbol_stride_items = _finalize_stride_collection(symbol_stride_map)
    return sorted_keys, debug_entries, symbol_stride_items
