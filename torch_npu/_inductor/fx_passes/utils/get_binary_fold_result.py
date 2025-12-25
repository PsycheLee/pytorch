from typing import Any, Dict, Optional, Union
import torch
from torch import fx
from torch.multiprocessing.reductions import StorageWeakRef


def get_node_meta(node: torch.fx.Node):
    if (node.meta == {}) or ('val' not in node.meta and 'tensor_meta' not in node.meta):
        return None
    meta_info = node.meta
    return get_val_meta_info(meta_info)


def get_val_meta_info(target_meta: Dict[str, Any]):
    if 'val' in target_meta:
        return target_meta['val']
    if 'tensor_meta' in target_meta:
        return target_meta['tensor_meta']
    return None


def get_node_shape(node: torch.fx.Node):
    if (node.meta == {}) or ('example_value' not in node.meta and 'tensor_meta' not in node.meta and 'val' not in node.meta):
        return None
    shape = None
    if 'val' in node.meta:
        shape = node.meta['val'].shape
    elif 'example_value' in node.meta:
        example_value = node.meta.get('example_value')
        if hasattr(example_value, 'size'):
            shape = example_value.size()
    elif 'tensor_meta' in node.meta:
        shape = node.meta['tensor_meta'].shape
    return shape


def get_node_unique_id(node: torch.fx.Node):
    if 'val' in node.meta:
        val = node.meta['val']
        if isinstance(val, torch.Tensor):
            return StorageWeakRef(val.untyped_storage())
    if 'tensor_meta' in node.meta:
        tm = node.meta.get('tensor_meta')
        if hasattr(tm, 'dtype') and hasattr(tm, 'stride') and hasattr(tm, 'shape'):
            return (
                "raw_meta",
                tm.dtype,
                tuple(tm.shape),
                tuple(tm.stride),
                node.name,
                node.target,
                node.args
            )
    return None


def has_storage_or_layout(node):
    return get_node_unique_id(node) is not None


def get_binary_fold_result(
    graph: torch.fx.Graph, inp: Union[int, float, fx.Node], target_meta: Dict[str, Any]
) -> Optional[fx.Node]:
    scalar_tup = (
        int,
        float
    )
    if isinstance(inp, fx.Node):
        val_meta = get_val_meta_info(target_meta)
        node_meta = get_node_meta(inp)
        if val_meta is None:
            return None
        if node_meta is None:
            return None
        if type(inp) in scalar_tup:
            if any(isinstance(s, torch.SymInt) for s in val_meta.shape):
                return None
            return graph.call_function(
                torch.ops.aten.full.default,
                args=(val_meta.shape, inp),
                kwargs={
                    "dtype": val_meta.dtype,
                    "device": target_meta.device
                }
            )
        else:
            if node_meta.shape == val_meta.shape:
                expand = inp
            else:
                if any(isinstance(s, torch.SymInt) for s in val_meta.shape):
                    return None
                expand = graph.call_function(
                    torch.ops.aten.expand.default,
                    args=(
                        inp,
                        val_meta.shape
                    )
                )
            if node_meta.dtype != val_meta.dtype:
                copy = graph.call_function(
                    torch.ops.prims.convert_element_type.default,
                    args=(expand,),
                    kwargs={
                        "dtype": val_meta.dtype
                    }
                )
            else:
                copy = graph.call_function(
                    torch.ops.aten.clone.default,
                    args=(expand,),
                )
            return copy
    return None