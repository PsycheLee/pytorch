from __future__ import annotations

import operator
import os
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    import torch.fx as fx


def _dbg_mapper(*args, **kwargs):
    """Print debug message only when VALIDATOR_DEBUG is enabled."""
    if os.environ.get("VALIDATOR_DEBUG", "0") in ("1", "true", "True", "yes"):
        print("[DEBUG]", *args, **kwargs)


class BufferFxMapper:
    """Builds a real-buffer-only ``buffer_name -> fx_node`` mapping.

    Design goal
    ===========
    This mapper intentionally tracks only *real named buffers* (e.g. ``buf*``,
    ``arg*``), and excludes non-materialized IR values such as ``Pointwise``.

    The following invariants are enforced:

    1. ``buffer_to_fx_node`` only uses real buffer names as keys.
    2. ``buffer_to_value_spec`` only records:
       - newly created real buffers in the current ``run_node`` call, or
       - ``getitem`` refinements on already-existing real buffers.
    3. Non-materialized values (e.g. ``Pointwise``) and pure alias/view outputs
       are ignored by Strategy 3.
    4. Buffers created during lowering but not present in the return value are
       classified as ``internal_intermediates`` unless they are auto-realized
       upstream buffers whose true origin is a different FX node.
    """

    def __init__(self):
        self.buffer_to_fx_node: dict[str, Any] = {}
        self.buffer_to_value_spec: dict[str, tuple[Any, tuple[int, ...] | None]] = {}
        self.internal_intermediates: set[str] = set()

    def on_run_node(
        self,
        node: fx.Node,
        ir_result: Any,
        new_buffer_names: set[str],
        buf_origins: dict[str, Any] | None = None,
    ) -> None:
        # --- Strategy 1: new-buffer detection ---
        # Prefer origin-based correction for auto-realized upstream buffers.
        for buf_name in new_buffer_names:
            actual_node = node
            if buf_origins and buf_name in buf_origins:
                origin_set = buf_origins[buf_name]
                origin_fx = [
                    n for n in origin_set
                    if hasattr(n, "op")  # duck-type check for fx.Node
                ]
                if origin_fx and node not in origin_fx:
                    actual_node = origin_fx[0]
                    _dbg_mapper(
                        f"[BufferMapper] S1(new-buf): {buf_name} -> "
                        f"{actual_node.name} (origins-based, run_node was {node.name})"
                    )
                else:
                    _dbg_mapper(
                        f"[BufferMapper] S1(new-buf): {buf_name} -> {node.name}"
                    )
            else:
                _dbg_mapper(
                    f"[BufferMapper] S1(new-buf): {buf_name} -> {node.name}"
                )
            
            self.buffer_to_fx_node[buf_name] = actual_node
        
        # --- Strategy 2: getitem override (real buffers only) ---
        # Only refine mapping when getitem returns a real named buffer
        if not new_buffer_names and node.op != "output":
            is_getitem = (
                node.op == "call_function"
                and node.target is operator.getitem
            )
            if is_getitem:
                extracted = self._extract_real_buffer_name(ir_result)
                if extracted is not None:
                    old = self.buffer_to_fx_node.get(extracted)
                    self.buffer_to_fx_node[extracted] = node
                    _dbg_mapper(
                        f"[BufferMapper] S2(getitem-realbuf): {extracted} -> {node.name} "
                        f"(was {old.name if old else 'N/A'})"
                    )

        # --- Strategy 3: return-value decomposition ---
        if node.op not in ("placeholder", "output"):
            self._decompose_return_value(
                node,
                ir_result,
                new_buffer_names=new_buffer_names
            )

        # --- Detect internal intermediates ---
        # New buffers that do not appear in the return value are treated as
        # internal intermediates, unless they are auto-realized upstream buffers
        if new_buffer_names:
            return_buf_names = self._collect_return_buf_names(ir_result)
            for buf_name in new_buffer_names:
                if (
                    buf_name not in self.buffer_to_value_spec
                    and buf_name not in return_buf_names
                ):
                    actual_origin = self.buffer_to_fx_node.get(buf_name)
                    if actual_origin is not node:
                        _dbg_mapper(
                            f"[BufferMapper] auto-realized: {buf_name} "
                            f"(origin={actual_origin.name if actual_origin else '?'}, "
                            f"run_node={node.name}), NOT internal intermediate"
                        )
                        continue

                    self.internal_intermediates.add(buf_name)
                    _dbg_mapper(
                        f"[BufferMapper] internal-intermediate: {buf_name} "
                        f"(not in return value of {node.name})"
                    )

    def _decompose_return_value(
        self,
        node: fx.Node,
        ir_result: Any,
        path: tuple[int, ...] = (),
        new_buffer_names: set[str] | None = None,
    ) -> None:
        """Recursively decompose *ir_result* to populate real-buffer-only specs.

        Only record:
        1. newly created real buffers in this ``run_node`` call, or 
        2. ``getitem`` refinements on already-existing real buffers.

        This intentionally skips:
        - non-materialized values such as Pointwise
        - alias/view outputs such as permute/view/reshape over an existing buffer
        """
        if isinstance(ir_result, (tuple, list)):
            for i, item in enumerate(ir_result):
                self._decompose_return_value(
                    node,
                    item,
                    path + (i,),
                    new_buffer_names=new_buffer_names,
                )
                return
        
        buf_name = self._extract_real_buffer_name(ir_result)
        if buf_name is None:
            return

        is_getitem = (
            node.op == "call_function"
            and node.target is operator.getitem
        )
        is_new = (
            new_buffer_names is not None
            and buf_name in new_buffer_names
        )

        # Real-buffer-only policy
        # - record if this node newly created the real buffer
        # - or if this is a getitem refinement
        if not is_new and not is_getitem:
            _dbg_mapper(
                f"[BufferMapper] S3(skip-nonnew-realbuf): {buf_name} for {node.name}"
            )
            return
        
        final_path = path if path else None
        self.buffer_to_value_spec[buf_name] = (node, final_path)
        _dbg_mapper(
            f"[BufferMapper] S3(decompose-realbuf): {buf_name} -> "
            f"({node.name}, path={final_path})"
        )

    @staticmethod
    def _collect_return_buf_names(ir_result: Any) -> set[str]:
        """Collect all buffer names reachable from the return value."""
        names: set[str] = set()
        if isinstance(ir_result, (tuple, list)):
            for item in ir_result:
                names |= BufferFxMapper._collect_return_buf_names(item)
        else:
            name = BufferFxMapper._extract_real_buffer_name(ir_result)
            if name is not None:
                names.add(name)
        return names

    @staticmethod
    def _is_real_named_buffer_obj(ir_val: Any) -> bool:
        """Return True only for real named buffer-like IR leaves.

        Excludes:
        - TensorBox / StorageBox wrappers
        - Pointwise and other non-materialized value nodes
        """
        if ir_val is None:
            return False
        
        cls_name = type(ir_val).__name__

        # Explicitly exclude wrapper / non-materialized IR nodes.
        if cls_name in {
            "TensorBox",
            "StorageBox",
            "Pointwise",
            "Scatter",
            "Reduction",
            "WelfordReduction",
        }:
            return False

        if not hasattr(ir_val, "get_name"):
            return False
        
        try:
            name = ir_val.get_name()
        except Exception:
            return False

        if not isinstance(name, str):
            return False
        
        # Heuristic for real named buffers:
        # - buf*: materialized/intermediate/output buffer
        # - arg*: input buffer
        return name.startswith("buf") or name.startswith("arg")

    @staticmethod
    def _extract_real_buffer_name(ir_val: Any) -> str | None:
        """Extract only real named buffer names.
        
        Important:
        - Pointwise(...) is NOT considered a real buffer
        - TensorBox/StorageBox are wrappers, so we keep drilling down
        - Only names of real named buffer leaves are returned
        """
        if ir_val is None or isinstance(ir_val, (int, float, bool, str)):
            return None
        
        if isinstance(ir_val, (tuple, list)):
            return None
        
        if BufferFxMapper._is_real_named_buffer_obj(ir_val):
            try:
                return ir_val.get_name()
            except Exception:
                return None
        
        if hasattr(ir_val, "data"):
            return BufferFxMapper._extract_real_buffer_name(ir_val.data)
    
        return None
    
    def get_public_buffer_to_fx_node(self) -> dict[str, Any]:
        """Return non-internal real buffers only."""
        return {
            buf: fx_node
            for buf, fx_node in self.buffer_to_fx_node.items()
            if buf not in self.internal_intermediates
        }
    