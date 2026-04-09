"""FA v3 (Flash Attention v3) Graph Handlers for training.

This module defines the NPU Graph operator handlers for the
``npu_fusion_attention_v3`` operator family.

Structure:
- ``FAv3DefaultHandler`` handles forward pass with dropout mask generation
- ``FAv3GradDefaultHandler`` handles backward pass

Both handlers support:
1. Graph capture with pre-allocated outputs
2. Update mechanism for actual_seq_qlen/kvlen (TND layout support)
3. Dropout mask management for training
"""
__all__ = []

import torch
import torch_npu
from .npugraph_handler import NpuGraphOpHandler, register_npu_graph_handler


class _FAv3BaseHandler(NpuGraphOpHandler):
    """Base handler for FA v3 operators.

    Provides common functionality for forward and backward handlers:
    - actual_seq_qlen/kvlen update support
    - Layout validation
    """

    @classmethod
    def update_args(cls, record, update_input):
        """Update actual_seq_qlen and actual_seq_kvlen for TND layout.

        Args:
            record: Graph dispatch record with args/kwargs
            update_input: Dict with update values
        """
        # For FA v3, actual_seq_qlen and actual_seq_kvlen are in kwargs
        if "actual_seq_qlen" in update_input:
            record.kwargs["actual_seq_qlen"] = update_input["actual_seq_qlen"]
        if "actual_seq_kvlen" in update_input:
            record.kwargs["actual_seq_kvlen"] = update_input["actual_seq_kvlen"]


@register_npu_graph_handler([
    "npu_fusion_attention_v3",
    "npu_fusion_attention_v3.default",
])
class FAv3DefaultHandler(_FAv3BaseHandler):
    """FA v3 forward handler for graph capture.

    Handles:
    1. Dropout mask generation (via npu_fa_v3_gen_mask - split interface)
    2. Workspace calculation and output pre-allocation
    3. Split compute via npu_flash_attention_score_v3.out

    Implementation follows fa.md Chapter 5 (Advanced Adapter):
    - Step 1: Generate mask using npu_fa_v3_gen_mask
    - Step 2: Get workspace using npu_flash_attention_score_v3_get_max_workspace
    - Step 3: Pre-allocate outputs
    - Step 4: Call npu_flash_attention_score_v3.out with mask

    Note: mask is generated separately and not saved for update (as per fa.md).
    """

    @classmethod
    def prepare_capture(cls, func, args, kwargs):
        """Prepare FA v3 forward for graph capture with split interfaces.

        Following fa.md Chapter 5 split pattern:
        1. Generate mask using npu_fa_v3_gen_mask
        2. Get workspace
        3. Pre-allocate outputs
        4. Call npu_flash_attention_score_v3.out
        """
        # Check if split interfaces are available
        func_gen_mask = getattr(torch.ops.npu, "npu_fa_v3_gen_mask", None)
        func_compute_out = getattr(torch.ops.npu, "npu_flash_attention_score_v3.out", None)
        func_get_workspace = getattr(torch.ops.npu, "npu_flash_attention_score_v3_get_max_workspace", None)
        func_infer_output = getattr(torch.ops.npu, "npu_flash_attention_score_v3_infer_output", None)

        # If split interfaces not available, fallback to unified out interface
        if func_compute_out is None:
            return cls._prepare_capture_unified(func, args, kwargs)

        # Extract key parameters from args/kwargs
        query = args[0] if len(args) > 0 else kwargs.get("query")
        key = args[1] if len(args) > 1 else kwargs.get("key")
        value = args[2] if len(args) > 2 else kwargs.get("value")
        head_num = args[3] if len(args) > 3 else kwargs.get("head_num")
        input_layout = args[4] if len(args) > 4 else kwargs.get("input_layout", "BSH")

        keep_prob = kwargs.get("keep_prob", 1.0)
        pse = kwargs.get("pse")
        padding_mask = kwargs.get("padding_mask")
        atten_mask = kwargs.get("atten_mask")
        scale = kwargs.get("scale", 1.0)
        pre_tockens = kwargs.get("pre_tockens", 2147483647)
        next_tockens = kwargs.get("next_tockens", 2147483647)
        inner_precise = kwargs.get("inner_precise", 0)
        prefix = kwargs.get("prefix")
        actual_seq_qlen = kwargs.get("actual_seq_qlen")
        actual_seq_kvlen = kwargs.get("actual_seq_kvlen")
        sparse_mode = kwargs.get("sparse_mode", 0)
        gen_mask_parallel = kwargs.get("gen_mask_parallel", True)
        sync = kwargs.get("sync", False)
        softmax_layout = kwargs.get("softmax_layout", "")
        sink = kwargs.get("sink")

        # Step 1: Generate seed/offset for dropout
        if keep_prob < 1.0:
            # In capture mode, seed/offset should be pre-allocated tensors
            # For non-capture, they will be filled by gen_mask
            seed = torch.empty([1], dtype=torch.int64, device=query.device)
            offset = torch.empty([1], dtype=torch.int64, device=query.device)
        else:
            seed = torch.empty([1], dtype=torch.int64, device=query.device)
            offset = torch.empty([1], dtype=torch.int64, device=query.device)

        # Step 2: Generate mask using split interface (if keep_prob < 1.0)
        if keep_prob < 1.0 and func_gen_mask is not None:
            try:
                drop_mask = torch_npu.npu_fa_v3_gen_mask(
                    query, key, keep_prob, head_num, input_layout,
                    seed, offset, gen_mask_parallel, sync
                )
            except AttributeError:
                # Fallback: will be handled by compute interface
                drop_mask = None
        else:
            drop_mask = None

        # Step 3: Get workspace using split interface
        try:
            if func_get_workspace is not None:
                workspace = torch_npu.npu_flash_attention_score_v3_get_max_workspace(
                    query, key, value, head_num, input_layout,
                    prefix, actual_seq_qlen, actual_seq_kvlen
                )
            else:
                # Fallback to unified workspace interface
                workspace = torch_npu._npu_fusion_attention_v3_get_max_workspace(
                    query, key, value, head_num, input_layout,
                    prefix, actual_seq_qlen, actual_seq_kvlen
                )
        except AttributeError:
            # Fallback: allocate default workspace
            workspace = torch.empty([1024 * 1024], dtype=torch.uint8, device=query.device)

        # Step 4: Pre-allocate outputs
        try:
            if func_infer_output is not None:
                attention_score, softmax_max, softmax_sum, softmax_out, seed_out, offset_out = \
                    torch_npu.npu_flash_attention_score_v3_infer_output(
                        query, key, value, head_num, input_layout,
                        actual_seq_qlen, actual_seq_kvlen
                    )
            else:
                # Fallback to unified infer_output
                attention_score, softmax_max, softmax_sum, softmax_out, seed_out, offset_out = \
                    torch_npu._npu_fusion_attention_v3_infer_output(
                        query, key, value, head_num, input_layout,
                        actual_seq_qlen, actual_seq_kvlen
                    )
        except AttributeError:
            # Fallback: manually infer shapes
            atten_score_shape, softmax_shape = cls._infer_shapes(
                query, key, value, head_num, input_layout
            )
            attention_score = torch.empty(atten_score_shape, dtype=query.dtype, device=query.device)
            softmax_max = torch.empty(softmax_shape, dtype=torch.float32, device=query.device)
            softmax_sum = torch.empty(softmax_shape, dtype=torch.float32, device=query.device)
            softmax_out = torch.empty([0], dtype=query.dtype, device=query.device)
            seed_out = torch.empty([1], dtype=torch.int64, device=query.device)
            offset_out = torch.empty([1], dtype=torch.int64, device=query.device)

        # Step 5: Prepare kwargs for split compute interface
        kwargs["workspace"] = workspace
        kwargs["out"] = [attention_score, softmax_max, softmax_sum, softmax_out, seed_out, offset_out]

        # Add drop_mask to kwargs (split interface requirement)
        if drop_mask is not None:
            kwargs["drop_mask"] = drop_mask

        # Step 6: Return split compute interface
        return func_compute_out, args, kwargs

    @classmethod
    def _prepare_capture_unified(cls, func, args, kwargs):
        """Fallback to unified out interface when split interfaces are not available."""
        # Try to get the unified .out variant
        func_out = getattr(torch.ops.npu, "npu_fusion_attention_v3.out", None)

        # Extract key parameters
        query = args[0] if len(args) > 0 else kwargs.get("query")
        head_num = args[3] if len(args) > 3 else kwargs.get("head_num")
        input_layout = args[4] if len(args) > 4 else kwargs.get("input_layout", "BSH")
        prefix = kwargs.get("prefix")
        actual_seq_qlen = kwargs.get("actual_seq_qlen")
        actual_seq_kvlen = kwargs.get("actual_seq_kvlen")

        # If .out variant is not available or already using it, return as-is
        if func_out is None or func == func_out:
            return func, args, kwargs

        # Get max workspace size
        try:
            workspace = torch_npu._npu_fusion_attention_v3_get_max_workspace(
                query, args[1] if len(args) > 1 else kwargs.get("key"),
                args[2] if len(args) > 2 else kwargs.get("value"),
                head_num, input_layout, prefix, actual_seq_qlen, actual_seq_kvlen
            )
        except AttributeError:
            workspace = torch.empty([1024 * 1024], dtype=torch.uint8, device=query.device)

        # Infer and pre-allocate outputs
        try:
            attention_score, softmax_max, softmax_sum, softmax_out, seed, offset = \
                torch_npu._npu_fusion_attention_v3_infer_output(
                    query,
                    args[1] if len(args) > 1 else kwargs.get("key"),
                    args[2] if len(args) > 2 else kwargs.get("value"),
                    head_num, input_layout, actual_seq_qlen, actual_seq_kvlen
                )
        except AttributeError:
            atten_score_shape, softmax_shape = cls._infer_shapes(
                query,
                args[1] if len(args) > 1 else kwargs.get("key"),
                args[2] if len(args) > 2 else kwargs.get("value"),
                head_num, input_layout
            )
            attention_score = torch.empty(atten_score_shape, dtype=query.dtype, device=query.device)
            softmax_max = torch.empty(softmax_shape, dtype=torch.float32, device=query.device)
            softmax_sum = torch.empty(softmax_shape, dtype=torch.float32, device=query.device)
            softmax_out = torch.empty([0], dtype=query.dtype, device=query.device)
            seed = torch.empty([1], dtype=torch.int64, device=query.device)
            offset = torch.empty([1], dtype=torch.int64, device=query.device)

        kwargs["workspace"] = workspace
        kwargs["out"] = [attention_score, softmax_max, softmax_sum, softmax_out, seed, offset]

        return func_out, args, kwargs

    @classmethod
    def postprocess_result(cls, result, kwargs):
        """Post-process FA v3 result.

        The result is already a tuple from the operator:
        (attention_score, softmax_max, softmax_sum, softmax_out, seed, offset)
        """
        return result

    @classmethod
    def _infer_shapes(cls, query, key, value, head_num, input_layout):
        """Infer output shapes for FA v3.

        Returns:
            (atten_score_shape, softmax_shape)
        """
        layout = input_layout.upper()
        B, S0, N, D, T = 0, 0, 0, 0, 0

        if layout == "BSH":
            B = query.size(0)
            S0 = query.size(1)
            H = query.size(2)
            D = H // head_num
            D2 = value.size(2) // (key.size(2) // D) if key.size(2) > 0 else D
            atten_score_shape = [B, S0, head_num * D2]
            softmax_shape = [B, head_num, S0, 8]
        elif layout == "SBH":
            B = query.size(1)
            S0 = query.size(0)
            H = query.size(2)
            D = H // head_num
            D2 = value.size(2) // (key.size(2) // D) if key.size(2) > 0 else D
            atten_score_shape = [S0, B, head_num * D2]
            softmax_shape = [B, head_num, S0, 8]
        elif layout == "BNSD":
            B = query.size(0)
            N = query.size(1)
            S0 = query.size(2)
            D2 = value.size(3)
            atten_score_shape = [B, N, S0, D2]
            softmax_shape = [B, N, S0, 8]
        elif layout == "BSND":
            B = query.size(0)
            N = query.size(2)
            S0 = query.size(1)
            D2 = value.size(3)
            atten_score_shape = [B, S0, N, D2]
            softmax_shape = [B, N, S0, 8]
        elif layout == "TND":
            T = query.size(0)
            N = query.size(1)
            D2 = value.size(2)
            atten_score_shape = [T, N, D2]
            softmax_shape = [T, N, 8]
        else:
            raise ValueError(f"Unsupported input_layout: {input_layout}")

        return atten_score_shape, softmax_shape


@register_npu_graph_handler([
    "npu_fusion_attention_grad_v3",
    "npu_fusion_attention_grad_v3.default",
])
class FAv3GradDefaultHandler(_FAv3BaseHandler):
    """FA v3 backward handler for graph capture.

    Implements fa.md Chapter 5 split pattern for backward pass:
    1. Dropout mask generation (via npu_flash_attention_score_grad_v3_gen_mask - 5.a)
    2. Workspace calculation (via npu_flash_attention_score_grad_v3_get_max_workspace - 5.b)
    3. Pre-allocate outputs (via npu_flash_attention_score_grad_v3_infer_output - 5.c)
    4. Split compute via npu_flash_attention_score_grad_v3_out (5.c)

    Note: mask is regenerated for backward (dropout recomputation), not participating in update.
    """

    @classmethod
    def prepare_capture(cls, func, args, kwargs):
        """Prepare FA v3 backward for graph capture with split interfaces.

        Following fa.md Chapter 5 split pattern for backward:
        1. Generate mask using npu_flash_attention_score_grad_v3_gen_mask (5.a)
        2. Get workspace using npu_flash_attention_score_grad_v3_get_max_workspace (5.b)
        3. Pre-allocate outputs using npu_flash_attention_score_grad_v3_infer_output (5.c)
        4. Call npu_flash_attention_score_grad_v3_out (5.c)
        """
        # Check if split interfaces are available
        func_gen_mask = getattr(torch.ops.npu, "npu_flash_attention_score_grad_v3_gen_mask", None)
        func_compute_out = getattr(torch.ops.npu, "npu_flash_attention_score_grad_v3.out", None)
        func_get_workspace = getattr(torch.ops.npu, "npu_flash_attention_score_grad_v3_get_max_workspace", None)
        func_infer_output = getattr(torch.ops.npu, "npu_flash_attention_score_grad_v3_infer_output", None)

        # If split interfaces not available, fallback to unified interface
        if func_compute_out is None:
            return cls._prepare_capture_unified(func, args, kwargs)

        # Extract key parameters from args/kwargs
        query = args[0] if len(args) > 0 else kwargs.get("query")
        key = args[1] if len(args) > 1 else kwargs.get("key")
        value = args[2] if len(args) > 2 else kwargs.get("value")
        dy = args[3] if len(args) > 3 else kwargs.get("dy")
        head_num = args[4] if len(args) > 4 else kwargs.get("head_num")
        input_layout = args[5] if len(args) > 5 else kwargs.get("input_layout", "BSH")

        keep_prob = kwargs.get("keep_prob", 1.0)
        prefix = kwargs.get("prefix")
        actual_seq_qlen = kwargs.get("actual_seq_qlen")
        actual_seq_kvlen = kwargs.get("actual_seq_kvlen")
        gen_mask_parallel = kwargs.get("gen_mask_parallel", True)
        sync = kwargs.get("sync", False)
        seed = kwargs.get("seed")
        offset = kwargs.get("offset")

        # Step 1: Generate seed/offset for dropout (if not provided)
        if seed is None or not seed.defined():
            seed = torch.empty([1], dtype=torch.int64, device=query.device)
        if offset is None or not offset.defined():
            offset = torch.empty([1], dtype=torch.int64, device=query.device)

        # Step 2: Generate mask using split interface (5.a)
        if keep_prob < 1.0 and func_gen_mask is not None:
            try:
                drop_mask = torch_npu.npu_flash_attention_score_grad_v3_gen_mask(
                    query, key, keep_prob, head_num, input_layout,
                    seed, offset, gen_mask_parallel, sync
                )
            except AttributeError:
                drop_mask = None
        else:
            drop_mask = None

        # Step 3: Get workspace using split interface (5.b)
        try:
            if func_get_workspace is not None:
                workspace = torch_npu.npu_flash_attention_score_grad_v3_get_max_workspace(
                    query, key, value, head_num, input_layout,
                    prefix, actual_seq_qlen, actual_seq_kvlen
                )
            else:
                workspace = torch.empty([1024 * 1024], dtype=torch.uint8, device=query.device)
        except AttributeError:
            workspace = torch.empty([1024 * 1024], dtype=torch.uint8, device=query.device)

        # Step 4: Pre-allocate outputs using split interface (5.c)
        try:
            if func_infer_output is not None:
                dq, dk, dv, dpse, dsink = torch_npu.npu_flash_attention_score_grad_v3_infer_output(
                    query, key, value, head_num, input_layout,
                    actual_seq_qlen, actual_seq_kvlen
                )
            else:
                dq = torch.empty_like(query)
                dk = torch.empty_like(key)
                dv = torch.empty_like(value)
                dpse = torch.empty([0], dtype=query.dtype, device=query.device)
                dsink = torch.empty([0], dtype=torch.float32, device=query.device)
        except AttributeError:
            dq = torch.empty_like(query)
            dk = torch.empty_like(key)
            dv = torch.empty_like(value)
            dpse = torch.empty([0], dtype=query.dtype, device=query.device)
            dsink = torch.empty([0], dtype=torch.float32, device=query.device)

        # Step 5: Prepare kwargs for split compute interface
        kwargs["workspace"] = workspace
        kwargs["out"] = [dq, dk, dv, dpse, dsink]

        # Add drop_mask to kwargs (split interface requirement)
        if drop_mask is not None:
            kwargs["drop_mask"] = drop_mask

        # Step 6: Return split compute interface
        return func_compute_out, args, kwargs

    @classmethod
    def _prepare_capture_unified(cls, func, args, kwargs):
        """Fallback to unified interface when split interfaces are not available."""
        query = args[0] if len(args) > 0 else kwargs.get("query")
        key = args[1] if len(args) > 1 else kwargs.get("key")
        value = args[2] if len(args) > 2 else kwargs.get("value")

        # Pre-allocate gradient outputs
        dq = torch.empty_like(query)
        dk = torch.empty_like(key)
        dv = torch.empty_like(value)

        pse = kwargs.get("pse")
        dpse = torch.empty([0], dtype=query.dtype, device=query.device) if pse is None else torch.empty_like(pse)
        dsink = torch.empty([0], dtype=torch.float32, device=query.device)

        kwargs["out"] = [dq, dk, dv, dpse, dsink]
        return func, args, kwargs

    @classmethod
    def postprocess_result(cls, result, kwargs):
        """Post-process FA v3 backward result.

        Result tuple: (dq, dk, dv, dpse, dsink)
        """
        return result


# Advanced: Handler for split compute interface (npu_flash_attention_score_v3)
# This handler follows fa.md Chapter 5 split pattern

@register_npu_graph_handler([
    "npu_flash_attention_score_v3",
    "npu_flash_attention_score_v3.out",
])
class FAv3ScoreOutHandler(NpuGraphOpHandler):
    """Handler for FA v3 split compute interface (fa.md Chapter 5).

    This handler is used when following the complete split pattern:
    1. npu_fa_v3_gen_mask (generates mask separately)
    2. npu_flash_attention_score_v3_get_max_workspace
    3. npu_flash_attention_score_v3_infer_output
    4. npu_flash_attention_score_v3.out (pure computation)

    Key difference from FAv3DefaultHandler:
    - This handler assumes mask is already generated (passed in kwargs)
    - It only handles the compute part (step 4)
    """

    @classmethod
    def prepare_capture(cls, func, args, kwargs):
        """Prepare for split compute interface.

        At this point, mask should already be generated by npu_fa_v3_gen_mask
        and passed in kwargs['drop_mask'].
        """
        # Check if already using .out variant
        func_out = getattr(torch.ops.npu, "npu_flash_attention_score_v3.out", None)
        if func_out and func == func_out:
            return func, args, kwargs

        # If .default is called, switch to .out variant
        if func_out is not None:
            query = args[0] if len(args) > 0 else kwargs.get("query")
            key = args[1] if len(args) > 1 else kwargs.get("key")
            value = args[2] if len(args) > 2 else kwargs.get("value")
            head_num = args[3] if len(args) > 3 else kwargs.get("head_num")
            input_layout = args[4] if len(args) > 4 else kwargs.get("input_layout", "BSH")
            prefix = kwargs.get("prefix")
            actual_seq_qlen = kwargs.get("actual_seq_qlen")
            actual_seq_kvlen = kwargs.get("actual_seq_kvlen")

            # Get workspace
            try:
                workspace = torch_npu.npu_flash_attention_score_v3_get_max_workspace(
                    query, key, value, head_num, input_layout,
                    prefix, actual_seq_qlen, actual_seq_kvlen
                )
            except AttributeError:
                workspace = torch.empty([1024 * 1024], dtype=torch.uint8, device=query.device)

            # Pre-allocate outputs
            try:
                attention_score, softmax_max, softmax_sum, softmax_out, seed, offset = \
                    torch_npu.npu_flash_attention_score_v3_infer_output(
                        query, key, value, head_num, input_layout,
                        actual_seq_qlen, actual_seq_kvlen
                    )
            except AttributeError:
                # Fallback: manually infer shapes
                B = query.size(0)
                N = head_num
                S0 = query.size(1) if input_layout.upper() == "BSH" else query.size(2)
                D2 = value.size(-1)

                if input_layout.upper() == "BNSD":
                    atten_score_shape = [B, N, S0, D2]
                    softmax_shape = [B, N, S0, 8]
                elif input_layout.upper() == "TND":
                    T = query.size(0)
                    atten_score_shape = [T, N, D2]
                    softmax_shape = [T, N, 8]
                else:
                    atten_score_shape = [B, S0, N * D2]
                    softmax_shape = [B, N, S0, 8]

                attention_score = torch.empty(atten_score_shape, dtype=query.dtype, device=query.device)
                softmax_max = torch.empty(softmax_shape, dtype=torch.float32, device=query.device)
                softmax_sum = torch.empty(softmax_shape, dtype=torch.float32, device=query.device)
                softmax_out = torch.empty([0], dtype=query.dtype, device=query.device)
                seed = torch.empty([1], dtype=torch.int64, device=query.device)
                offset = torch.empty([1], dtype=torch.int64, device=query.device)

            kwargs["workspace"] = workspace
            kwargs["out"] = [attention_score, softmax_max, softmax_sum, softmax_out, seed, offset]

            # drop_mask should already be in kwargs from gen_mask step
            return func_out, args, kwargs

        return func, args, kwargs

    @classmethod
    def update_args(cls, record, update_input):
        """Update actual_seq for TND layout.

        Note: mask is not updated because it's regenerated each forward pass.
        Only actual_seq (which affects compute but not mask generation for the
        split interface) is updated here.
        """
        if "actual_seq_qlen" in update_input:
            record.kwargs["actual_seq_qlen"] = update_input["actual_seq_qlen"]
        if "actual_seq_kvlen" in update_input:
            record.kwargs["actual_seq_kvlen"] = update_input["actual_seq_kvlen"]

    @classmethod
    def postprocess_result(cls, result, kwargs):
        """Post-process result from split compute interface."""
        return result
