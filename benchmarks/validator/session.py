from __future__ import annotations

import datetime
import os
import torch
import torch.fx as fx
from typing import Any, Callable, TYPE_CHECKING
from collections import defaultdict, deque

from .schema import Patcher, CompileSession, GraphContext, GlobalContext, _GLOBAL_CTX, \
    KernelInfo, ComparisonResult, ValidationReport, CaptureRecord
from .comparator import TensorComparator
from .report import ConsoleReporter

if TYPE_CHECKING:
    from .backends import BackendAdapter
    from .captors import IOCaptor
    from .report import Reporter


def _is_debug() -> bool:
    return os.environ.get("VALIDATOR_DEBUG", "0") in ("1", "true", "True", "yes")


def _dbg(*args, **kwargs):
    if _is_debug():
        print("[DEBUG]", *args, **kwargs)

    
def _tensor_summary(t: torch.Tensor) -> str:
    try:
        tf = t.float()
        return (
            f"shape={list(t.shape)}, dtype={t.dtype}, device={t.device}, "
            f"numel={t.numel()}, "
            f"min={tf.min().item():.6e}, max={tf.max().item():.6e}, "
            f"mean={tf.mean().item():.6e}"
        )
    except Exception:
        return f"shape={list(t.shape)}, dtype={t.dtype}, device={t.device}"
    

class PrecisionSession:
    """Orchestrates kernel-level precision validation.

    Usage::

        with PrecisionSession() as session:
            compiled_model = torch.compile(model, backend="inductor")
            compiled_model(x)

            report = session.validate(compiled_model, x)
    """
    def __init__(
            self,
            accelerator: str | BackendAdapter | None = None,
            reporters: list[Reporter] | None = None,
            atol: float = 1e-5,
            rtol: float = 1e-5,
            verbose: bool = False,
            cpu_offload: bool = False,
    ):
        self._accelerator_spec = accelerator
        self._reporters = reporters or [ConsoleReporter()]
        self.atol = atol
        self.rtol = rtol
        self.cpu_offload = cpu_offload

        if verbose:
            os.environ["VALIDATOR_DEBUG"] = "1"

        self._accelerator: BackendAdapter | None = None
        self._compile_session: CompileSession | None = None
        self._patcher = Patcher()
        self._comparator = TensorComparator(atol=atol, rtol=rtol)
    
    # ------------------------------------------------------------------
    # Context manager
    # ------------------------------------------------------------------

    def __enter__(self):
        self._accelerator = self._resolve_accelerator()
        self._compile_session = CompileSession()
        _GLOBAL_CTX.session = self._compile_session
        _GLOBAL_CTX.current_graph = None

        self._disable_inductor_cache()
        self._install_graph_hook()

        callback = self._build_define_kernel_callback()
        self._accelerator.install_scheduling_hook(
            self._patcher, self._compile_session, on_define_kernel=callback
        )
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self._patcher.restore()
        self._restore_inductor_cache()
        _GLOBAL_CTX.session = None
        _GLOBAL_CTX.current_graph = None
        _GLOBAL_CTX.capture_active = False

        if self._compile_session:
            self._print_compile_summary()

    # ------------------------------------------------------------------
    # Validation entry points
    # ------------------------------------------------------------------

    def validate(
        self,
        compiled_fn: Callable,
        *args: Any,
        loss_fn: Callable | None = None,
        **kwargs: Any,
    ) -> ValidationReport:
        """Run the compiled model, capture I/O, compare with eager references.

        Each kernel is validated in isolation: its inputs are replaced with
        clean eager reference values before re-execution, so precision errors
        from upstream kernels do not propagate.

        Args:
            compiled_fn: ``torch.compile``-d callable.
            *args, **kwargs: Inputs forwarded to ``compiled_fn``.
            loss_fn: Optional callable ``(output) -> scalar`` to trigger
                backward pass for backward kernel validation.
        """
        assert self._compile_session is not None, "Must be called inside PrecisionSession context"

        runtime_patcher = Patcher()
        captor = self._accelerator.create_io_captor(cpu_offload=self.cpu_offload)
        captor.reset()

        if not captor.install(runtime_patcher):
            print("[PrecisionSession] Failed to install I/O captor")
            return self._empty_report()

        captor.active = True
        _GLOBAL_CTX.capture_active = True
        try:
            compiled_output = compiled_fn(*args, **kwargs)
            if loss_fn is not None:
                loss = loss_fn(compiled_output)
                loss.backward()
        finally:
            captor.active = False
            _GLOBAL_CTX.capture_active = False
            runtime_patcher.restore()

        return self.validate_captures(captor)
    
    def validate_captures(self, captor: IOCaptor) -> ValidationReport:
        """Validate using pre-captured I/O data without re-running the model.

        This is the shared validation core used by both ``validate()`` (which
        captures I/O internally) and the ``validator.enable()`` / ``capture()``
        / ``report()`` auto API (which captures I/O externally).

        Args:
            captor: An ``IOCaptor`` instance whose ``captures`` list has been
                populated by a previous forward (and optionally backward) pass.
        """
        assert self._compile_session is not None, (
            "No compile session — call within PrecisionSession context "
            "or after validator.enable()"
        )

        self._run_deferred_eager()

        all_kernels = self._compile_session.all_kernels

        print(
            f"\n[Validator] Captured {len(captor.captures)} runtime kernel calls, "
            f"{len(all_kernels)} compile-time KernelInfo schemas"
        )

        kernel_results = self._match_and_validate(
            all_kernels, captor.captures, captor
        )

        report = ValidationReport(
            accelerator=self._accelerator.name,
            timestamp=datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            atol=self.atol,
            rtol=self.rtol,
            kernel_results=kernel_results,
        )
        report.update_summary()

        for reporter in self._reporters:
            reporter.report(report)

        return report
    
    # ------------------------------------------------------------------
    # Internal: hook installation
    # ------------------------------------------------------------------

    def _install_graph_hook(self):
        """Hook ``GraphLowering.__init__`` and ``run_node`` to:
        1. Create GraphContext with graph_type metadata
        2. Run eager Interpreter for forward/inference graphs
        3. Map new buffers to eager values via buffer_to_value_spec
        """
        try:
            from torch._inductor.graph import GraphLowering
        except ImportError:
            print("[PrecisionSession] Cannot import GraphLowering, graph hook skipped")
            return
        
        real_args_queue: deque[list] = deque()
        
        # --- Hook aot_module_simplified to capture real flat args ---
        try:
            import torch._functorch.aot_autograd as _aot_mod
            import torch._dynamo.backends.common as _dynamo_common
            original_ams = _dynamo_common.aot_module_simplified

            def patched_ams(mod, args, **kw):
                if _GLOBAL_CTX.session is not None:
                    real_args_queue.append(list(args))
                    _dbg(f"[aot_module_simplified] captured {len(args)} real_flat_args")
                return original_ams(mod, args, **kw)

            self._patcher.patch(_aot_mod, "aot_module_simplified", patched_ams)
            self._patcher.patch(_dynamo_common, "aot_module_simplified", patched_ams)
        except (ImportError, AttributeError):
            pass

        # --- Hook GraphLowering.__init__ ---
        original_init = GraphLowering.__init__

        def patched_init(gl_self, gm, *init_args, **init_kwargs):
            original_init(gl_self, gm, *init_args, **init_kwargs)
            session = _GLOBAL_CTX.session
            if session is None:
                return

            g_ctx = session.create_graph()
            _GLOBAL_CTX.current_graph = g_ctx
            g_ctx.graph_module = gm
            g_ctx.is_backward = gl_self.is_backward
            g_ctx.is_inference = getattr(gl_self, "is_inference", False)
            g_ctx.graph_type = gl_self.get_training_phase()

            _dbg(
                f"[GraphLowering.__init__] graph_id={g_ctx.graph_id}, "
                f"type={g_ctx.graph_type}, nodes={sum(1 for _ in gm.graph.nodes)}"
            )

            g_ctx.is_dynamic = self._detect_dynamic(gm)

            if real_args_queue:
                g_ctx.real_flat_args = real_args_queue.popleft()

            # Eager interpreter is deferred to validate_captures() to
            # reduce peak GPU memory and support dynamic shapes.

        self._patcher.patch(GraphLowering, "__init__", patched_init)

# --- Hook GraphLowering.run_node to build buffer mappings + extract eager values ---
        original_run_node = GraphLowering.run_node

        def patched_run_node(gl_self, node):
            g_ctx = _GLOBAL_CTX.current_graph
            buffers_before = (
                set(gl_self.name_to_buffer.keys()) if g_ctx else set()
            )
            result = original_run_node(gl_self, node)
            if g_ctx is not None:
                buffers_after = set(gl_self.name_to_buffer.keys())
                new_bufs = buffers_after - buffers_before

                mapper = g_ctx._buffer_mapper
                if mapper is None:
                    from .buffer_mapping import BufferFxMapper
                    mapper = BufferFxMapper()
                    g_ctx._buffer_mapper = mapper
                if new_bufs:
                    _dbg(f"[run_node] {node.op}:{node.name} → new buffers: {sorted(new_bufs)}")
                else:
                    _dbg(f"[run_node] {node.op}:{node.name} → no new buffers")

                # Collect buffer origins for auto-realized upstream buffers.
                # Each ComputedBuffer records which FX node(s) created the
                # original lazy IR — this may differ from the current node
                # when auto-realization materializes an upstream computation.
                buf_origins: dict[str, Any] = {}
                for buf_name in new_bufs:
                    buf = gl_self.name_to_buffer.get(buf_name)
                    if buf is not None and hasattr(buf, "origins"):
                        buf_origins[buf_name] = buf.origins

                mapper.on_run_node(node, result, new_bufs, buf_origins)
                g_ctx.buffer_to_fx_node = mapper.buffer_to_fx_node
                g_ctx.buffer_to_value_spec = mapper.buffer_to_value_spec

                # Extract eager values for new buffers
                if g_ctx._eager_env is not None and new_bufs:
                    for buf_name in new_bufs:
                        self._extract_buffer_eager_value(g_ctx, buf_name)
            return result
        
        self._patcher.patch(GraphLowering, "run_node", patched_run_node)

        # --- Hook GraphLowering.compile_to_module to capture runtime call args ---
        # For ALL graphs (forward, backward, inference): save the actual
        # call args at runtime so that the eager interpreter can run with
        # the correct (possibly dynamic-shaped) inputs at validation time.
        original_ctm = GraphLowering.compile_to_module
        offload_to_cpu = self.cpu_offload

        def patched_compile_to_module(gl_self):
            mod = original_ctm(gl_self)
            g_ctx = _GLOBAL_CTX.current_graph
            if g_ctx is None or g_ctx.graph_module is None:
                return mod

            target_ctx = g_ctx
            original_call = mod.call

            def wrapped_call(args):
                if _GLOBAL_CTX.capture_active:
                    if offload_to_cpu:
                        target_ctx._saved_call_args = [
                            a.detach().clone().to("cpu") if isinstance(a, torch.Tensor) else a
                            for a in args
                        ]
                    else:
                        target_ctx._saved_call_args = [
                            a.detach().clone() if isinstance(a, torch.Tensor) else a
                            for a in args
                        ]
                    _dbg(
                        f"[CallCapture] graph {target_ctx.graph_id} "
                        f"({target_ctx.graph_type}): saved {len(args)} call args"
                        f"{' (cpu offloaded)' if offload_to_cpu else ''}"
                    )
                return original_call(args)

            mod.call = wrapped_call
            return mod

        self._patcher.patch(GraphLowering, "compile_to_module", patched_compile_to_module)

    @staticmethod
    def _detect_dynamic(gm) -> bool:
        """Return True if *gm* was traced with symbolic (dynamic) shapes."""
        for node in gm.graph.nodes:
            if node.op == "placeholder":
                example = node.meta.get("val")
                if example is None:
                    example = node.meta.get("example_value")
                if isinstance(example, torch.Tensor):
                    if any(not isinstance(s, int) for s in example.shape):
                        return True
        return False

    @staticmethod
    def _store_buffer_value(g_ctx: GraphContext, buf_name: str, val: torch.Tensor):
        """Store a buffer's eager value, preserving original stride metadata."""
        g_ctx._buffer_orig_strides[buf_name] = tuple(val.stride())
        g_ctx.buffer_values[buf_name] = val.detach().clone()

    @staticmethod
    def _match_shape(src: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Reshape src to match target's shape, preserving strides if possible."""
        if src.shape == target.shape:
            return src
        return src.reshape(target.shape)

    @staticmethod
    def _debug_input_similarity(
        kernel_id: str,
        arg_name: str,
        buf_name: str | None,
        runtime_input: torch.Tensor,
        eager_replacement: torch.Tensor,
    ):
        """In debug mode, compare the runtime input tensor with the eager
        replacement tensor and print similarity metrics.  This helps verify
        that buffer mapping is correct and detect upstream error propagation."""
        if not _is_debug():
            return
        try:
            rt = runtime_input.float()
            eg = eager_replacement.float()

            if rt.shape != eg.shape:
                if rt.numel() == eg.numel():
                    eg = eg.reshape(rt.shape)
                else:
                    _dbg(
                        f"[InputSim] {kernel_id} {arg_name}({buf_name}): "
                        f"numel mismatch runtime={rt.numel()} eager={eg.numel()}"
                    )
                    return

            abs_diff = (rt - eg).abs()
            max_abs = abs_diff.max().item()
            mean_abs = abs_diff.mean().item()

            denom = eg.abs().clamp(min=1e-12)
            max_rel = (abs_diff / denom).max().item()

            cos_sim = torch.nn.functional.cosine_similarity(
                rt.flatten().unsqueeze(0),
                eg.flatten().unsqueeze(0),
            ).item()

            allclose = torch.allclose(rt, eg, atol=1e-5, rtol=1e-5)
            status = "MATCH" if allclose else "DIFF"

            _dbg(
                f"[InputSim] {kernel_id} {arg_name}({buf_name}): [{status}] "
                f"shape={list(rt.shape)}, "
                f"max_abs_diff={max_abs:.6e}, mean_abs_diff={mean_abs:.6e}, "
                f"max_rel_diff={max_rel:.6e}, cosine_sim={cos_sim:.6f}"
            )
        except Exception as e:
            _dbg(f"[InputSim] {kernel_id} {arg_name}({buf_name}): error: {e}")

    @staticmethod
    def _run_eager_interpreter(g_ctx: GraphContext):
        """Run the full G1 graph eagerly via fx.Interpreter, storing all
        node values in ``g_ctx._eager_env``.

        Stores placeholder values in two separate dicts:

        * ``_primals_input_values``: pre-mutation originals, used for
          input replacement during kernel re-execution.  These reflect
          the values that Inductor kernels *actually receive* at runtime.

        * ``buffer_values``: post-mutation values (after copy_ nodes),
          used as eager *output references* for comparison.  When a
          primals buffer is mutated by the graph (e.g. BatchNorm running
          stats updated via copy_), the post-mutation value is the correct
          reference for the kernel output that writes back to that primals.
        """
        gm = g_ctx.graph_module
        real_args = g_ctx.real_flat_args
        if gm is None or real_args is None:
            return

        cloned = [
            a.detach().clone() if isinstance(a, torch.Tensor) else a
            for a in real_args
        ]

        # Snapshot placeholder values BEFORE running the interpreter.
        # copy_ nodes in the FX graph will mutate the cloned tensors
        # in-place; _primals_input_values preserves the pre-mutation
        # originals for accurate kernel re-execution.
        placeholder_idx = 0
        for node in gm.graph.nodes:
            if node.op == "placeholder":
                if placeholder_idx < len(cloned):
                    val = cloned[placeholder_idx]
                    if isinstance(val, torch.Tensor):
                        g_ctx._buffer_orig_strides[node.name] = tuple(val.stride())
                        g_ctx._primals_input_values[node.name] = val.detach().clone()
                        _dbg(f"[EagerVal] {node.name} → primals_input (pre-interp)")
                placeholder_idx += 1

        try:
            interp = fx.Interpreter(gm, garbage_collect_values=False)
            with torch.no_grad():
                interp.run(*cloned)
            g_ctx._eager_env = dict(interp.env)

            # Store placeholder values AFTER the interpreter ran.
            # For mutated primals (e.g. running_mean after copy_), this
            # gives the post-mutation value — the correct eager reference
            # for output comparison.
            for node in gm.graph.nodes:
                if node.op == "placeholder":
                    val = g_ctx._eager_env.get(node)
                    if isinstance(val, torch.Tensor):
                        g_ctx.buffer_values[node.name] = val.detach().clone()
                        _dbg(f"[EagerVal] {node.name} → placeholder (post-interp)")

            _dbg(
                f"[EagerInterp] graph {g_ctx.graph_id}: "
                f"env has {len(g_ctx._eager_env)} entries, "
                f"{len(g_ctx.buffer_values)} buffer values (incl. primals)"
            )
        except Exception as e:
            print(f"[EagerInterp] Failed on graph {g_ctx.graph_id}: {e}")
            g_ctx._eager_env = None

    @staticmethod
    def _extract_buffer_eager_value(g_ctx: GraphContext, buf_name: str):
        """Look up the eager value for a buffer from ``_eager_env`` via
        ``buffer_to_value_spec`` and store it in ``buffer_values``.

        When ``buffer_to_value_spec`` has no entry for *buf_name* but
        ``buffer_to_fx_node`` does, the buffer might be an internal
        intermediate of a decomposed FX node (e.g. conv-without-bias
        from a convolution that was split into conv + bias-add).  In
        that case the FX node's eager value does NOT match the buffer's
        actual content, so we skip the extraction rather than store a
        wrong value.
        """
        eager_env = g_ctx._eager_env
        if eager_env is None:
            return
        
        spec = g_ctx.buffer_to_value_spec.get(buf_name)
        if spec is None:
            fx_node = g_ctx.buffer_to_fx_node.get(buf_name)
            if fx_node is not None:
                # Guard 1: buffer was flagged as an internal intermediate
                # during on_run_node (it was created during a run_node call
                # but did NOT appear in the return value — e.g. conv-without-
                # bias when Inductor decomposes aten.convolution on GPU).
                mapper = g_ctx._buffer_mapper
                if mapper and buf_name in mapper.internal_intermediates:
                    _dbg(
                        f"[EagerVal] {buf_name} → SKIP: internal intermediate "
                        f"(not in return value of {fx_node.name})"
                    )
                    return
                
                # Guard 2: if the same FX node already has OTHER buffers
                # registered in buffer_to_value_spec, then this buffer
                # is an internal intermediate whose value does NOT equal
                # the FX node's output.
                has_sibling_in_spec = any(
                    n is fx_node
                    for n, _ in g_ctx.buffer_to_value_spec.values()
                )
                if has_sibling_in_spec:
                    _dbg(
                        f"[EagerVal] {buf_name} → SKIP: sibling in spec "
                        f"for decomposed node {fx_node.name}"
                    )
                    return
                
                val = eager_env.get(fx_node)
                if isinstance(val, torch.Tensor):
                    g_ctx._buffer_orig_strides[buf_name] = tuple(val.stride())
                    g_ctx.buffer_values[buf_name] = val.detach().clone()
                    _dbg(f"[EagerVal] {buf_name} → direct fx_node {fx_node.name}")
            return

        node, path = spec
        val = eager_env.get(node)
        if val is None:
            return

        if path is not None:
            try:
                for idx in path:
                    val = val[idx]
            except (IndexError, TypeError, KeyError):
                return

        if isinstance(val, torch.Tensor):
            g_ctx._buffer_orig_strides[buf_name] = tuple(val.stride())
            g_ctx.buffer_values[buf_name] = val.detach().clone()
            _dbg(f"[EagerVal] {buf_name} → {node.name} path={path}")

    # ------------------------------------------------------------------
    # Deferred eager execution
    # ------------------------------------------------------------------

    def _run_deferred_eager(self):
        """Run eager interpreters for all graphs that have not been evaluated yet.

        Called from ``validate_captures`` AFTER model execution is complete, so
        GPU memory consumed by the model can be released first.  For each graph:

        1. Prefer runtime-captured ``_saved_call_args`` (supports dynamic shapes)
           over compile-time ``real_flat_args``.
        2. If args were CPU-offloaded, move them back to the original device.
        3. Run ``fx.Interpreter`` to produce all node values.
        4. Extract buffer-level eager reference values.
        5. Release ``_eager_env`` to free intermediate memory.
        """
        if self._compile_session is None:
            return

        for g_ctx in self._compile_session.graphs:
            if g_ctx._saved_call_args is not None:
                g_ctx.real_flat_args = g_ctx._saved_call_args
                g_ctx._saved_call_args = None
                g_ctx._reset_eager_state()

            if g_ctx.buffer_values:
                continue

            if g_ctx.real_flat_args is None:
                _dbg(f"[DeferredEager] graph {g_ctx.graph_id}: no args available, skipping")
                continue

            # Move CPU-offloaded args back to the device indicated by the
            # graph_module's parameter metadata (first tensor device found).
            if self.cpu_offload:
                target_device = self._infer_device(g_ctx)
                if target_device is not None:
                    g_ctx.real_flat_args = [
                        a.to(target_device) if isinstance(a, torch.Tensor) else a
                        for a in g_ctx.real_flat_args
                    ]

            _dbg(
                f"[DeferredEager] graph {g_ctx.graph_id} ({g_ctx.graph_type}): "
                f"running eager interpreter with {len(g_ctx.real_flat_args)} args"
            )

            self._run_eager_interpreter(g_ctx)

            if g_ctx._eager_env is not None:
                for buf_name in list(g_ctx.buffer_to_fx_node.keys()):
                    if buf_name not in g_ctx.buffer_values:
                        self._extract_buffer_eager_value(g_ctx, buf_name)

                _dbg(
                    f"[DeferredEager] graph {g_ctx.graph_id}: "
                    f"extracted {len(g_ctx.buffer_values)} buffer values"
                )

                g_ctx._eager_env = None

    @staticmethod
    def _infer_device(g_ctx: GraphContext):
        """Infer the target device from the graph module's placeholder metadata."""
        if g_ctx.graph_module is None:
            return None
        for node in g_ctx.graph_module.graph.nodes:
            if node.op == "placeholder":
                example = node.meta.get("val")
                if example is None:
                    example = node.meta.get("example_value")
                if isinstance(example, torch.Tensor):
                    return example.device
        return None

    @staticmethod
    def _migrate_capture_to_device(capture: CaptureRecord, g_ctx: GraphContext):
        """Move CPU-offloaded capture tensors back to the compute device."""
        target = PrecisionSession._infer_device(g_ctx)
        if target is None:
            return
        if capture._raw_args is not None:
            capture._raw_args = tuple(
                a.to(target) if isinstance(a, torch.Tensor) else a
                for a in capture._raw_args
            )
        capture.input_tensors = [
            t.to(target) if isinstance(t, torch.Tensor) else t
            for t in capture.input_tensors
        ]
        capture.output_tensors = [
            t.to(target) if isinstance(t, torch.Tensor) else t
            for t in capture.output_tensors
        ]

    # ------------------------------------------------------------------
    # define_kernel callback (metadata only, no subgraph extraction)
    # ------------------------------------------------------------------

    def _build_define_kernel_callback(self) -> Callable:
        """Create the callback for ``BackendAdapter.install_scheduling_hook``.

        Records kernel metadata (buffer names, arg_to_buffer) without
        performing any subgraph extraction or ref_func construction.
        """

        def on_define_kernel(node_schedule, kernel_name, graph_context,
                            arg_fx_mapping=None, triton_kernel=None,
                            arg_to_buffer=None):
            try:
                sched_nodes = [
                    item for item in node_schedule if hasattr(item, "node")
                ]
                if not sched_nodes:
                    return

                raw_output_buf_names = []
                for snode in sched_nodes:
                    if hasattr(snode, "get_outputs"):
                        for buf in snode.get_outputs():
                            raw_output_buf_names.append(buf.get_name())

                # Filter: keep only buffers that appear as values in
                # arg_to_buffer.  Scheduler nodes may list intermediate
                # buffers (e.g. buf1) that are physically reused by an
                # in-place alias (e.g. buf3 via reinterpret_tensor) and
                # therefore have no corresponding kernel argument.
                if arg_to_buffer:
                    mapped_bufs = set(arg_to_buffer.values())
                    output_buf_names = [
                        b for b in raw_output_buf_names if b in mapped_bufs
                    ]
                else:
                    output_buf_names = raw_output_buf_names

                input_buf_names = []
                output_set = set(output_buf_names)
                for item in node_schedule:
                    if not hasattr(item, "node"):
                        continue
                    rw = getattr(item, "read_writes", None)
                    if rw is None:
                        continue
                    for dep in getattr(rw, "reads", []):
                        dep_name = getattr(dep, "name", None)
                        if isinstance(dep_name, str) and dep_name not in output_set and dep_name not in input_buf_names:
                            input_buf_names.append(dep_name)

                inplace_input_map: dict[str, str] = {}
                if triton_kernel is not None:
                    from .backends import build_inplace_input_mapping
                    inplace_input_map = build_inplace_input_mapping(
                        triton_kernel, input_buf_names
                    )

                kernel = KernelInfo(
                    kernel_id=f"kernel_{graph_context.graph_id}_{graph_context.kernel_count}",
                    kernel_name=kernel_name,
                    graph_type=graph_context.graph_type,
                    _output_buffer_names=output_buf_names,
                    _input_buffer_names=input_buf_names,
                    _arg_to_buffer=arg_to_buffer or {},
                    _inplace_input_map=inplace_input_map,
                )

                graph_context.add_kernel(kernel)
                if _GLOBAL_CTX.session:
                    _GLOBAL_CTX.session.kernel_count += 1
                _dbg(
                    f"[DefineKernel] {kernel.kernel_id} (name={kernel_name}): "
                    f"in_bufs={input_buf_names}, out_bufs={output_buf_names}"
                )

            except Exception as e:
                print(f"[DefineKernel] Failed for {kernel_name}: {e}")
                import traceback
                traceback.print_exc()

        return on_define_kernel
    
    # ------------------------------------------------------------------
    # Kernel-level matching & validation
    # ------------------------------------------------------------------

    def _match_and_validate(
        self,
        all_kernels: list[KernelInfo],
        captures: list[CaptureRecord],
        captor: Any,
    ) -> list[ComparisonResult]:
        """Match runtime captures to compile-time KernelInfos by kernel_name,
        then validate each kernel in isolation via input replacement + re-execution.

        In dynamic mode a single compiled kernel may be invoked multiple times
        (with different shapes).  When the FIFO queue for a kernel name is
        exhausted, we refill it from the original list so the same KernelInfo
        can be reused for subsequent invocations.
        """

        kernel_queues: dict[str, deque[KernelInfo]] = defaultdict(deque)
        for kernel in all_kernels:
            name = kernel.kernel_name or ""
            kernel_queues[name].append(kernel)

        is_dynamic = any(
            g.is_dynamic
            for g in (self._compile_session.graphs if self._compile_session else [])
        )
        original_queues: dict[str, list[KernelInfo]] | None = None
        if is_dynamic:
            original_queues = {k: list(v) for k, v in kernel_queues.items()}

        results: list[ComparisonResult] = []
        matched_count = 0
        unmatched_captures: list[CaptureRecord] = []

        for capture in captures:
            name = capture.kernel_name
            queue = kernel_queues.get(name)

            if not queue and original_queues is not None and name in original_queues:
                kernel_queues[name] = deque(original_queues[name])
                queue = kernel_queues[name]

            if queue:
                kernel = queue.popleft()
                matched_count += 1
                _dbg(
                    f"[Match] capture '{name}' → {kernel.kernel_id} "
                    f"(in={len(capture.input_tensors)}, out={len(capture.output_tensors)})"
                )

                g_ctx = self._find_graph_context(kernel)
                kernel_cmp = self._validate_kernel(kernel, capture, g_ctx, captor)
                results.extend(kernel_cmp)
            else:
                unmatched_captures.append(capture)

        if unmatched_captures:
            seen: set[str] = set()
            for cap in unmatched_captures:
                if cap.kernel_name not in seen:
                    seen.add(cap.kernel_name)

        unmatched_kernels = [k for q in kernel_queues.values() for k in q]

        print(
            f"[PrecisionSession] Matched {matched_count}/{len(captures)} "
            f"runtime captures to {matched_count}/{len(all_kernels)} KernelInfos"
        )
        if unmatched_captures:
            print(f"  {len(unmatched_captures)} captures unmatched (template/extern kernels)")
        if unmatched_kernels:
            print(f"  {len(unmatched_kernels)} KernelInfos never executed")

        return results
    
    def _validate_kernel(
        self,
        kernel: KernelInfo,
        capture: CaptureRecord,
        g_ctx: GraphContext | None,
        captor: Any,
    ) -> list[ComparisonResult]:
        """Validate a single kernel via input replacement + re-execution.

        Supports partial input replacement: inputs with eager references are
        replaced with clean values; inputs without references keep their
        runtime captured values.  When partial replacement is used, a warning
        is attached to each comparison result.
        """
        kernel_name = kernel.kernel_name or ""
        graph_type = kernel.graph_type
        results: list[ComparisonResult] = []

        if g_ctx is None or not g_ctx.buffer_values:
            results.append(ComparisonResult(
                kernel_id=kernel.kernel_id, output_idx=0,
                ref_provider="eager_buffer", status="SKIP",
                kernel_name=kernel_name, graph_type=graph_type,
                reason="no buffer values available",
            ))
            return results

        arg_to_buffer = kernel._arg_to_buffer
        if not arg_to_buffer:
            results.append(ComparisonResult(
                kernel_id=kernel.kernel_id, output_idx=0,
                ref_provider="eager_buffer", status="SKIP",
                kernel_name=kernel_name, graph_type=graph_type,
                reason="no arg_to_buffer mapping",
            ))
            return results

        # Skip validation for pure initialization kernels (no input buffers).
        # These kernels produce deterministic constant outputs (typically
        # zeros for embedding_dense_backward fill) that are overwritten
        # by a subsequent in-place kernel.  Their eager references point
        # to the post-overwrite value, not the initialization constant.
        if not kernel._input_buffer_names:
            results.append(ComparisonResult(
                kernel_id=kernel.kernel_id, output_idx=0,
                ref_provider="eager_buffer", status="SKIP",
                kernel_name=kernel_name, graph_type=graph_type,
                reason="initialization kernel (no input buffers)",
            ))
            return results

        if self.cpu_offload:
            self._migrate_capture_to_device(capture, g_ctx)

        reexec_result = self._reexecute_with_eager_inputs(
            kernel, capture, g_ctx, captor
        )

        if reexec_result is not None:
            reexec_outputs, unreplaced_bufs, inout_output_bufs = reexec_result

            warning: str | None = None
            if unreplaced_bufs:
                warning = (
                    f"partial input replacement: buffers {unreplaced_bufs} "
                    f"kept runtime values (upstream error may propagate)"
                )

            for buf_name, reexec_tensor in reexec_outputs.items():
                if (
                    buf_name in inout_output_bufs
                    and "embedding_dense_backward" in (kernel_name or "")
                ):
                    results.append(ComparisonResult(
                        kernel_id=kernel.kernel_id,
                        output_idx=len(results),
                        ref_provider="eager_buffer",
                        status="SKIP",
                        kernel_name=kernel_name,
                        graph_type=graph_type,
                        reason=(
                            "skip in_out output for embedding_dense_backward-style "
                            "kernel (stateful in-place accumulation is not replay-stable)"
                        ),
                    ))
                    continue

                ref = g_ctx.buffer_values.get(buf_name)
                if ref is None:
                    results.append(ComparisonResult(
                        kernel_id=kernel.kernel_id,
                        output_idx=len(results),
                        ref_provider="eager_buffer", status="SKIP",
                        kernel_name=kernel_name, graph_type=graph_type,
                        reason=f"no eager ref for output buffer {buf_name}",
                    ))
                    continue

                actual = reexec_tensor
                orig_strides = g_ctx._buffer_orig_strides.get(buf_name)
                _dbg(
                    f"[OutputCmp] {kernel.kernel_id} {buf_name}: "
                    f"actual shape={list(actual.shape)} stride={list(actual.stride())} "
                    f"ref shape={list(ref.shape)} stride={list(ref.stride())} "
                    f"orig_strides={orig_strides}"
                )
                if ref.numel() != actual.numel():
                    results.append(ComparisonResult(
                        kernel_id=kernel.kernel_id,
                        output_idx=len(results),
                        ref_provider="eager_buffer", status="SKIP",
                        kernel_name=kernel_name, graph_type=graph_type,
                        reason=f"numel mismatch: ref={ref.numel()} actual={actual.numel()}",
                    ))
                    continue

                if ref.shape != actual.shape:
                    if ref.numel() == actual.numel():
                        # Both represent the same buffer data viewed with
                        # different shape/stride (reinterpret_tensor).
                        # Match actual to ref by copying raw storage into
                        # a tensor with ref's shape and stride.
                        matched = torch.empty_strided(
                            ref.shape, ref.stride(),
                            dtype=actual.dtype, device=actual.device,
                        )
                        matched.as_strided([matched.numel()], [1]).copy_(
                            actual.as_strided([actual.numel()], [1])
                        )
                        actual = matched

                cmp = self._comparator.compare(
                    ref, actual,
                    kernel.kernel_id, len(results),
                    ref_provider="eager_buffer",
                    kernel_name=kernel_name,
                )
                cmp.graph_type = graph_type
                cmp.warning = warning
                results.append(cmp)
        else:
            # Fallback: direct comparison without re-execution
            results.extend(
                self._direct_compare(kernel, capture, g_ctx)
            )

        if not results:
            results.append(ComparisonResult(
                kernel_id=kernel.kernel_id, output_idx=0,
                ref_provider="eager_buffer", status="SKIP",
                kernel_name=kernel_name, graph_type=graph_type,
                reason="no output buffers to compare",
            ))

        return results
    
    def _reexecute_with_eager_inputs(
        self,
        kernel: KernelInfo,
        capture: CaptureRecord,
        g_ctx: GraphContext,
        captor: Any,
    ) -> tuple[dict[str, torch.Tensor], list[str], set[str]] | None:
        """Re-execute a kernel with eager reference values as inputs.

        Supports **partial replacement**: inputs that have eager references
        are replaced; those without keep their original runtime values.

        Returns ``(output_dict, unreplaced_bufs, inout_output_bufs)`` on success, or ``None``
        if re-execution infrastructure is unavailable.
        ``unreplaced_bufs`` lists input buffer names that were NOT replaced.
        ``inout_output_bufs`` marks outputs originating from ``in_out_ptr*``
        arguments.
        """
        if (
            capture._raw_args is None
            or capture.input_indices is None
            or capture.output_indices is None
            or capture.input_arg_names is None
            or captor is None
            or captor._original_run_fn is None
        ):
            _dbg(f"[ReExec] {kernel.kernel_id}: missing capture data, skipping")
            return None

        arg_to_buffer = kernel._arg_to_buffer
        inplace_input_map = kernel._inplace_input_map
        buffer_values = g_ctx.buffer_values
        primals_input = g_ctx._primals_input_values

        def _storage_key(t: torch.Tensor) -> tuple | None:
            try:
                st = t.untyped_storage()
                return (str(t.device), st.data_ptr(), t.dtype)
            except Exception:
                return None

        def _collect_alias_groups(raw_args: tuple, candidate_indices: set[int]) -> list[list[int]]:
            groups: dict[tuple, list[int]] = {}
            for idx in sorted(candidate_indices):
                if idx >= len(raw_args):
                    continue
                arg = raw_args[idx]
                if not isinstance(arg, torch.Tensor):
                    continue
                key = _storage_key(arg)
                if key is None:
                    continue
                groups.setdefault(key, []).append(idx)
            return [g for g in groups.values() if len(g) > 1]

        def _make_alias_view(
            shared_base: torch.Tensor,
            raw_template: torch.Tensor,
        ) -> torch.Tensor:
            return shared_base.as_strided(
                raw_template.size(),
                raw_template.stride(),
                raw_template.storage_offset(),
            )

        def _apply_storage_aliases(
            new_args: list,
            raw_args: tuple,
            candidate_indices: set[int],
            idx_to_name: dict[int, str],
        ) -> None:
            alias_groups = _collect_alias_groups(raw_args, candidate_indices)
            for group in alias_groups:
                typed_group = [
                    i for i in group
                    if i < len(raw_args) and isinstance(raw_args[i], torch.Tensor)
                ]
                if not typed_group:
                    continue
                exemplar: torch.Tensor = raw_args[typed_group[0]]
                storage_elems = exemplar.untyped_storage().nbytes() // exemplar.element_size()
                shared_base = torch.empty(
                    storage_elems,
                    dtype=exemplar.dtype,
                    device=exemplar.device,
                )

                # Build a runtime-consistent baseline from captured tensors first.
                for idx in typed_group:
                    raw_t = raw_args[idx]
                    view = _make_alias_view(shared_base, raw_t)
                    view.copy_(raw_t)

                # If this alias group contains an in_out_ptr*, prioritize its
                # eager replacement as the canonical state for the shared storage.
                canonical_idx = None
                for idx in typed_group:
                    name = idx_to_name.get(idx, "")
                    if isinstance(name, str) and name.startswith("in_out_ptr"):
                        canonical_idx = idx
                        break
                if canonical_idx is None:
                    canonical_idx = typed_group[0]

                raw_canonical = raw_args[canonical_idx]
                canonical_view = _make_alias_view(shared_base, raw_canonical)
                src = (
                    new_args[canonical_idx]
                    if isinstance(new_args[canonical_idx], torch.Tensor)
                    else raw_canonical
                )
                if src.dtype == canonical_view.dtype and src.numel() == canonical_view.numel():
                    if src.shape != canonical_view.shape or src.stride() != canonical_view.stride():
                        adapted = torch.empty_strided(
                            canonical_view.size(),
                            canonical_view.stride(),
                            dtype=canonical_view.dtype,
                            device=canonical_view.device,
                        )
                        adapted.as_strided([adapted.numel()], [1]).copy_(
                            src.as_strided([src.numel()], [1])
                        )
                        src = adapted
                    canonical_view.copy_(src)

                for idx in typed_group:
                    raw_t = raw_args[idx]
                    view = _make_alias_view(shared_base, raw_t)
                    new_args[idx] = view

                _dbg(
                    f"[ReExec] {kernel.kernel_id}: preserved storage alias "
                    f"indices {typed_group}, canonical={canonical_idx}"
                )

        try:
            new_args = list(capture._raw_args)
            unreplaced_bufs: list[str] = []

            for j, arg_name in enumerate(capture.input_arg_names):
                # For in_out_ptr* args, use the inplace input mapping
                # (points to the INPUT buffer, not the output buffer)
                input_buf = inplace_input_map.get(arg_name)
                buf_name = input_buf if input_buf is not None else arg_to_buffer.get(arg_name)

                idx = capture.input_indices[j]
                raw_arg = capture._raw_args[idx]

                if not isinstance(raw_arg, torch.Tensor):
                    continue

                # For primals (model params), prefer pre-mutation values
                # from _primals_input_values — these are what the Inductor
                # kernels actually receive at runtime, before any copy_
                # mutations modify them.
                if buf_name is not None and buf_name in primals_input:
                    effective_values = primals_input
                else:
                    effective_values = buffer_values

                if buf_name is None or buf_name not in effective_values:
                    unreplaced_bufs.append(buf_name or f"?({arg_name})")
                    _dbg(
                        f"[ReExec] {kernel.kernel_id}: input {arg_name} "
                        f"→ buf={buf_name}, no eager ref, keeping runtime value"
                    )
                    # For in_out_ptr* args, _raw_args holds a reference
                    # to the tensor that was mutated IN-PLACE during the
                    # original kernel execution.  Cloning _raw_args would
                    # give the POST-mutation value, which is wrong.  Use
                    # the pre-mutation clone from input_tensors instead.
                    if j < len(capture.input_tensors):
                        new_args[idx] = capture.input_tensors[j].clone()
                    else:
                        new_args[idx] = raw_arg.clone()
                    continue

                eager_t = effective_values[buf_name]

                if eager_t.dtype != raw_arg.dtype:
                    unreplaced_bufs.append(buf_name)
                    _dbg(
                        f"[ReExec] {kernel.kernel_id}: input {arg_name} "
                        f"dtype mismatch eager={eager_t.dtype} raw={raw_arg.dtype}, keeping runtime"
                    )
                    new_args[idx] = raw_arg.clone()
                    continue

                if eager_t.numel() != raw_arg.numel():
                    unreplaced_bufs.append(buf_name)
                    _dbg(
                        f"[ReExec] {kernel.kernel_id}: input {arg_name} "
                        f"numel mismatch eager={eager_t.numel()} raw={raw_arg.numel()}, keeping runtime"
                    )
                    new_args[idx] = raw_arg.clone()
                    continue

                src = eager_t
                if src.shape != raw_arg.shape:
                    _dbg(
                        f"[ReExec] {kernel.kernel_id}: {arg_name} "
                        f"shape mismatch eager={list(src.shape)} "
                        f"raw={list(raw_arg.shape)} stride={list(raw_arg.stride())}"
                    )
                    # The eager value and kernel arg represent the same buffer
                    # viewed with different shape/stride (reinterpret_tensor).
                    # Copy the raw storage to preserve the data layout.
                    target = torch.empty_strided(
                        raw_arg.size(), raw_arg.stride(),
                        dtype=raw_arg.dtype, device=raw_arg.device,
                    )
                    target.as_strided([target.numel()], [1]).copy_(
                        src.as_strided([src.numel()], [1])
                    )
                else:
                    target = torch.empty_strided(
                        raw_arg.size(), raw_arg.stride(),
                        dtype=raw_arg.dtype, device=raw_arg.device,
                    )
                    target.copy_(src)

                self._debug_input_similarity(
                    kernel.kernel_id, arg_name, buf_name,
                    capture.input_tensors[j] if j < len(capture.input_tensors) else raw_arg,
                    target,
                )
                new_args[idx] = target

            # Create fresh output buffers (zero-initialized).
            # Zero initialization is required for scatter-type kernels
            # (e.g. embedding_dense_backward) that only write to a subset
            # of output positions — unwritten positions must be zero.
            input_idx_set = set(capture.input_indices)
            for k, out_idx in enumerate(capture.output_indices):
                if out_idx not in input_idx_set:
                    raw_out = capture._raw_args[out_idx]
                    if isinstance(raw_out, torch.Tensor):
                        _dbg(
                            f"[ReExec] {kernel.kernel_id}: output buf idx={out_idx} "
                            f"shape={list(raw_out.shape)} stride={list(raw_out.stride())}"
                        )
                        out_buf = torch.empty_strided(
                            raw_out.size(), raw_out.stride(),
                            dtype=raw_out.dtype, device=raw_out.device,
                        )
                        out_buf.zero_()
                        new_args[out_idx] = out_buf

            # Preserve runtime storage aliasing among Triton pointer arguments.
            # Some fused kernels rely on overlap between in_out_ptr* and in_ptr*
            # (Inductor memory reuse). Re-execution must keep the same alias
            # topology, otherwise kernel semantics diverge.
            idx_to_name = self._build_idx_to_arg_name(capture)
            pointer_arg_indices = set(idx_to_name.keys())
            _apply_storage_aliases(new_args, capture._raw_args, pointer_arg_indices, idx_to_name)

            # Re-execute the kernel
            reexec_kwargs = capture._raw_kwargs or {}
            with torch.no_grad():
                captor._original_run_fn(
                    capture.autotuner_ref, *new_args, **reexec_kwargs
                )

            # Collect output tensors by buffer name
            result: dict[str, torch.Tensor] = {}
            inout_output_bufs: set[str] = set()
            idx_to_arg_name = idx_to_name

            for out_idx in capture.output_indices:
                arg_name = idx_to_arg_name.get(out_idx)
                if arg_name:
                    buf_name = arg_to_buffer.get(arg_name)
                    if buf_name:
                        result[buf_name] = new_args[out_idx].detach().clone()
                        if isinstance(arg_name, str) and arg_name.startswith("in_out_ptr"):
                            inout_output_bufs.add(buf_name)

            if not result:
                return None

            if unreplaced_bufs:
                _dbg(
                    f"[ReExec] {kernel.kernel_id}: partial replacement, "
                    f"unreplaced={unreplaced_bufs}"
                )

            return result, unreplaced_bufs, inout_output_bufs

        except Exception as e:
            _dbg(f"[ReExec] {kernel.kernel_id}: failed: {e}")
            return None
        
    def _direct_compare(
        self,
        kernel: KernelInfo,
        capture: CaptureRecord,
        g_ctx: GraphContext,
    ) -> list[ComparisonResult]:
        """Fallback: compare captured outputs directly against eager refs
        (without input replacement). Used when re-execution infra is missing."""
        results: list[ComparisonResult] = []
        kernel_name = kernel.kernel_name or ""
        arg_to_buffer = kernel._arg_to_buffer

        captured_output_by_buf = self._map_captured_outputs(capture, arg_to_buffer)

        for buf_name in kernel._output_buffer_names:
            ref = g_ctx.buffer_values.get(buf_name)
            actual = captured_output_by_buf.get(buf_name)

            if ref is None or actual is None:
                continue

            if ref.numel() != actual.numel():
                continue

            if ref.shape != actual.shape:
                matched = torch.empty_strided(
                    ref.shape, ref.stride(),
                    dtype=actual.dtype, device=actual.device,
                )
                matched.as_strided([matched.numel()], [1]).copy_(
                    actual.as_strided([actual.numel()], [1])
                )
                actual = matched

            cmp = self._comparator.compare(
                ref, actual,
                kernel.kernel_id, len(results),
                ref_provider="eager_buffer",
                kernel_name=kernel_name,
            )
            cmp.warning = "no input replacement (re-execution unavailable), upstream errors may propagate"
            results.append(cmp)

        return results
    
    # ------------------------------------------------------------------
    # Output mapping helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _build_idx_to_arg_name(capture: CaptureRecord) -> dict[int, str]:
        """Build runtime_index → arg_name mapping from triton signature."""
        if capture.autotuner_ref is None:
            return {}

        triton_meta = getattr(capture.autotuner_ref, "triton_meta", None)
        if not triton_meta or "signature" not in triton_meta:
            return {}

        fn = getattr(capture.autotuner_ref, "fn", None)
        arg_names_list: list[str] | None = getattr(fn, "arg_names", None) if fn else None

        sig = triton_meta["signature"]
        result: dict[int, str] = {}
        runtime_idx = 0
        for param_key, param_type in sig.items():
            if param_type == "constexpr":
                continue
            if isinstance(param_key, str):
                pname = param_key
            elif arg_names_list and isinstance(param_key, int) and param_key < len(arg_names_list):
                pname = arg_names_list[param_key]
            else:
                pname = str(param_key)
            result[runtime_idx] = pname
            runtime_idx += 1
        return result
    
    @staticmethod
    def _map_captured_outputs(
        capture: CaptureRecord, arg_to_buffer: dict[str, str]
    ) -> dict[str, torch.Tensor]:
        """Map captured output tensors to buffer names."""
        result: dict[str, torch.Tensor] = {}
        if capture.output_indices is None or capture.autotuner_ref is None:
            return result

        idx_to_name = PrecisionSession._build_idx_to_arg_name(capture)
        for k, out_idx in enumerate(capture.output_indices):
            arg_name = idx_to_name.get(out_idx)
            if arg_name and k < len(capture.output_tensors):
                buf_name = arg_to_buffer.get(arg_name)
                if buf_name:
                    result[buf_name] = capture.output_tensors[k]
        return result

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _find_graph_context(self, kernel: KernelInfo) -> GraphContext | None:
        if self._compile_session is None:
            return None
        for g in self._compile_session.graphs:
            if kernel in g.kernels:
                return g
        return None
    
    def _resolve_accelerator(self) -> BackendAdapter:
        from .backends import BACKEND_REGISTRY

        if self._accelerator_spec is None:
            detection_order = ["gpu_triton", "npu_triton"]
            for name in detection_order:
                if name in BACKEND_REGISTRY:
                    adapter = BACKEND_REGISTRY[name]()
                    if adapter.is_available():
                        return adapter
            raise RuntimeError(
                "No available backend found. "
                f"Checked: {detection_order}"
            )

        if isinstance(self._accelerator_spec, str):
            if self._accelerator_spec not in BACKEND_REGISTRY:
                raise ValueError(
                    f"Unknown accelerator '{self._accelerator_spec}'. "
                    f"Available: {list(BACKEND_REGISTRY.keys())}"
                )
            return BACKEND_REGISTRY[self._accelerator_spec]()
        return self._accelerator_spec
    
    def _print_compile_summary(self):
        session = self._compile_session
        if session is None:
            return
        print("\n=== Compile-Time Analysis Complete ===")
        for g_ctx in session.graphs:
            buf_count = len(g_ctx.buffer_values)
            print(
                f"Graph {g_ctx.graph_id} ({g_ctx.graph_type}): "
                f"{len(g_ctx.kernels)} kernels, {buf_count} buffer values"
            )
            for kernel in g_ctx.kernels:
                print(
                    f"  - {kernel.kernel_id}: "
                    f"in_bufs={kernel._input_buffer_names} "
                    f"out_bufs={kernel._output_buffer_names}"
                )

    def _disable_inductor_cache(self):
        try:
            from torch._inductor import config as inductor_config
            self._saved_cache_cfg = {
                "force_disable_caches": getattr(inductor_config, "force_disable_caches", False),
            }
            inductor_config.force_disable_caches = True
        except ImportError:
            self._saved_cache_cfg = {}

    def _restore_inductor_cache(self):
        try:
            from torch._inductor import config as inductor_config
            for key, val in self._saved_cache_cfg.items():
                setattr(inductor_config, key, val)
        except ImportError:
            pass

    def _empty_report(self) -> ValidationReport:
        return ValidationReport(
            accelerator=self._accelerator.name if self._accelerator else "unknown",
            timestamp=datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            atol=self.atol,
            rtol=self.rtol,
        )
