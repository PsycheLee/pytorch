"""Simple Graph Handlers (Paged Attention / MLA).

These operators do not need workspace pre-allocation or output
pre-allocation; they are recorded directly.  The only special
behavior is mapping certain update keys to positional arguments
via a class-level ``_ARG_MAPPINGS`` dict.
"""

from .npugraph_handler import NpuGraphOpHandler, register_npu_graph_handler


@register_npu_graph_handler([
    "_npu_paged_attention.default",
    "npu_multi_head_latent_attention.out",
])
class SimpleGraphHandler(NpuGraphOpHandler):
    """Handler for PA (Paged Attention) and MLA operators.

    No workspace or output pre-allocation is needed.  ``update_args``
    consults ``cls._ARG_MAPPINGS`` to route update values into the correct
    positional-argument slots.

    Attributes:
        _ARG_MAPPINGS (dict[str, tuple[int, str]]): Maps
            ``op_name -> (position_index, update_key)`` for each supported
            operator.
    """

    _ARG_MAPPINGS = {
        "_npu_paged_attention.default": (7, "context_lens"),
        "npu_multi_head_latent_attention.out": (5, "context_lens"),
    }

    @classmethod
    def update_args(cls, record, update_input):
        mapping = cls._ARG_MAPPINGS.get(record.op_cache_entry.__name__)
        if mapping:
            position, key = mapping
            if key in update_input and len(record.args) >= (position + 1):
                record.args[position] = update_input[key]
