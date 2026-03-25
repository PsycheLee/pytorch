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
    """Builds a ``buffer_name → fx_node`` mapping during Inductor lowering.

    Three complementary strategies are used:

    Strategy 1 (new-buffer detection):
        Compare ``GraphLowering.name_to_buffer`` before and after each
        ``run_node`` call.  Newly registered buffer names are mapped to the
        current FX node.

    Strategy 2 (getitem override):
        When a ``getitem`` node is processed, it does not create a new buffer
        but returns an existing one (a sub-output of a multi-output op).
        We extract the buffer name from the return value and *overwrite* the
        parent op's mapping, achieving sub-output granularity.

    Strategy 3 (return-value decomposition):
        For every ``run_node`` call, recursively decompose the IR return value
        to record each buffer's position inside the output structure.  This
        produces ``buffer_to_value_spec``, a mapping::

            buffer_name → (fx_node, output_path | None)

        where ``output_path`` is a tuple of integer indices (e.g. ``(0,)``
        for the first element of a multi-output tuple) or ``None`` for
        single-value returns.  This solves the G1→G2 granularity mismatch
        for multi-output FX nodes that lack explicit ``getitem`` consumers.

        Buffers created during lowering but **not present** in the return
        value (internal intermediates like Welford's ``m2``, ``count``) will
        **not** appear in ``buffer_to_value_spec`` and are classified as
        *unmapped*.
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
        # When a run_node call triggers auto-realization of an upstream
        # lazy IR node, the newly materialized buffer's origins point to
        # the FX node that *created* the lazy StorageBox, not the current
        # node.  Prefer the buffer's own origins when they differ.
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
                        f"[BufferMapper] S1(new-buf): {buf_name} → "
                        f"{actual_node.name} (origins-based, "
                        f"run_node was {node.name})"
                    )
                else:
                    _dbg_mapper(
                        f"[BufferMapper] S1(new-buf): {buf_name} → {node.name}"
                    )
            else:
                _dbg_mapper(
                    f"[BufferMapper] S1(new-buf): {buf_name} → {node.name}"
                )
            self.buffer_to_fx_node[buf_name] = actual_node

        # --- Strategy 2: getitem override ---
        if not new_buffer_names and node.op != "output":
            is_getitem = (
                node.op == "call_function"
                and node.target is operator.getitem
            )
            if is_getitem:
                extracted = self._extract_buffer_name(ir_result)
                if extracted is not None:
                    old = self.buffer_to_fx_node.get(extracted)
                    self.buffer_to_fx_node[extracted] = node
                    _dbg_mapper(
                        f"[BufferMapper] S2(getitem): {extracted} → {node.name} "
                        f"(was {old.name if old else 'N/A'})"
                    )

        # --- Strategy 3: return-value decomposition ---
        if node.op not in ("placeholder", "output"):
            self._decompose_return_value(node, ir_result,
                                         new_buffer_names=new_buffer_names)

        # --- Detect internal intermediates ---
        # After Strategy 3, new buffers that did NOT appear in the return
        # value are internal intermediates of a decomposed lowering
        # (e.g. conv-without-bias inside aten.convolution that peels off
        # the bias on GPU).  Their FX node's eager value is the FINAL
        # result, not the intermediate, so the fallback in
        # _extract_buffer_eager_value must skip them.
        #
        # However, auto-realized upstream buffers (whose origins point to
        # a DIFFERENT FX node) are NOT internal intermediates — they are
        # legitimate buffers from upstream lazy nodes that got materialized
        # during this run_node call.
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
        """Recursively decompose *ir_result* to populate ``buffer_to_value_spec``.

        For a multi-output node like ``var_mean`` that returns
        ``(TensorBox(buf_var), TensorBox(buf_mean))``, this produces::

            buffer_to_value_spec["buf_var"]  = (var_mean_node, (0,))
            buffer_to_value_spec["buf_mean"] = (var_mean_node, (1,))

        Single-value returns get ``path = None``.
        Internal intermediates not present in the return value are simply
        not recorded.

        View operations (``permute``, ``view``, ``reshape``, …) return an
        IR ``ReinterpretView`` that references the **same** underlying
        buffer.  Without a guard, Strategy 3 would overwrite the spec set
        by the node that *created* the buffer with the view node, causing
        ``_extract_buffer_eager_value`` to store a value with the wrong
        shape / strides.  We skip the overwrite when the buffer already
        has a spec, was not newly created during this ``run_node`` call,
        and the current node is not a ``getitem`` refinement.
        """
        if isinstance(ir_result, (tuple, list)):
            for i, item in enumerate(ir_result):
                self._decompose_return_value(node, item, path + (i,),
                                             new_buffer_names=new_buffer_names)
        else:
            buf_name = self._extract_buffer_name(ir_result)
            if buf_name is not None:
                final_path = path if path else None
                if buf_name in self.buffer_to_value_spec:
                    is_getitem = (
                        node.op == "call_function"
                        and node.target is operator.getitem
                    )
                    is_new = (new_buffer_names is not None
                              and buf_name in new_buffer_names)
                    if not is_getitem and not is_new:
                        _dbg_mapper(
                            f"[BufferMapper] S3(skip-view): {buf_name} "
                            f"already mapped, skipping {node.name}"
                        )
                        return
                self.buffer_to_value_spec[buf_name] = (node, final_path)
                _dbg_mapper(
                    f"[BufferMapper] S3(decompose): {buf_name} → "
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
            name = BufferFxMapper._extract_buffer_name(ir_result)
            if name is not None:
                names.add(name)
        return names

    @staticmethod
    def _extract_buffer_name(ir_val: Any) -> str | None:
        """Extract the buffer name from an Inductor IR value.

        Handles the common IR type chain:
        ``TensorBox → StorageBox → Buffer(get_name())``.
        """
        if ir_val is None or isinstance(ir_val, (int, float, bool, str)):
            return None

        if isinstance(ir_val, (tuple, list)):
            return None

        if hasattr(ir_val, "get_name"):
            try:
                return ir_val.get_name()
            except Exception:
                pass

        if hasattr(ir_val, "data"):
            return BufferFxMapper._extract_buffer_name(ir_val.data)

        return None
