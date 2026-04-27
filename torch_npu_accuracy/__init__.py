import os
import copy
from contextlib import AbstractContextManager
from typing import Any, Callable, Dict, Optional

import torch
from torch._inductor.compile_fx import clone_preserve_strides

_DEFAULT_TOLERANCES = {
    torch.float32: {"rtol": 1.3e-6, "atol": 1e-5},
    torch.float16: {"rtol": 1e-3, "atol": 1e-5},
    torch.bfloat16: {"rtol": 1.6e-2, "atol": 1e-5},
    "default": {"rtol": 1.3e-6, "atol": 1e-5},
}


def _tree_outputs(value):
    if isinstance(value, (tuple, list)):
        return tuple(value)
    return (value,)


def _clone_for_reference(value):
    if not isinstance(value, torch.Tensor):
        return value
    cloned = clone_preserve_strides(value)
    return cloned.float() if cloned.dtype == torch.bfloat16 else cloned


class OnlineAccuracyObserver:
    def __init__(
        self,
        *,
        rtol: Optional[float] = None,
        atol: Optional[float] = None,
        equal_nan: bool = True,
        fail_fast: bool = False,
        verbose: bool = False,
        kernel_filter: Optional[Callable[[Dict[str, Any]], bool]] = None,
    ):
        self.rtol = rtol
        self.atol = atol
        self.equal_nan = equal_nan
        self.fail_fast = fail_fast
        self.verbose = verbose
        self.kernel_filter = kernel_filter

    def wants_reference_graph(self, ctx: Dict[str, Any]) -> bool:
        return self._enabled_for(ctx)

    def on_reference_graph(self, ctx, reference):
        # Work on a private copy so the tool never changes compiler-owned graphs.
        reference["gm"] = copy.deepcopy(reference["gm"])
        self._modify_gm_for_acc_comp(reference["gm"])

    def run_kernel(self, ctx, reference, args, kwargs, run_actual):
        if not self._enabled_for(ctx):
            return run_actual(*args, **kwargs)

        try:
            expected = self._run_reference(ctx, reference, args)
        except Exception as exc:
            print(
                f"[ACC][REF-ERROR] {ctx.get('kernel_name')} "
                f"{type(exc).__name__}: {exc}",
                flush=True,
            )
            if self.fail_fast:
                raise
            return run_actual(*args, **kwargs)

        result = run_actual(*args, **kwargs)
        self._compare(ctx, reference, args, expected)
        return result

    def _enabled_for(self, ctx: Dict[str, Any]) -> bool:
        return self.kernel_filter is None or bool(self.kernel_filter(ctx))

    def _run_reference(self, ctx, reference, args):
        backend = ctx.get("backend")
        if backend == "triton":
            return self._run_triton_reference(reference, args)
        return self._run_fx_reference(reference, args)

    def _run_triton_reference(self, reference, args):
        gm = reference["gm"]
        num_inputs = reference["num_inputs"]
        num_outputs = reference["num_outputs"]
        call_args_mapping = reference["call_args_mapping"]
        non_contiguous = reference.get("non_contiguous_indices", {})
        mismatch_shapes = reference.get("mismatch_indices_shapes", {})

        fx_args = []
        for idx in call_args_mapping:
            arg = args[idx]
            if isinstance(arg, torch.Tensor):
                fx_args.append(_clone_for_reference(arg))

        fx_inputs = [
            fx_args[idx].contiguous()
            if idx in non_contiguous.get("inputs", [])
            else fx_args[idx]
            for idx in range(num_inputs)
        ]
        for idx, shape in mismatch_shapes.items():
            if idx >= num_inputs:
                break
            fx_inputs[idx] = fx_inputs[idx].reshape(shape)

        with torch.no_grad():
            model_outputs = _tree_outputs(gm.forward(*fx_inputs))

        fx_outputs = fx_args[num_inputs:(num_inputs + num_outputs)]
        for idx, (out_ref, out_buf) in enumerate(zip(model_outputs, fx_outputs)):
            out_ref = out_ref.reshape(out_buf.shape)
            if idx in non_contiguous.get("outputs", []):
                out_buf.copy_(out_ref)
            else:
                out_buf.data = out_ref.data
        return tuple(fx_outputs)

    def _run_fx_reference(self, reference, args):
        gm = reference["gm"]
        num_outputs = reference["num_outputs"]
        num_inputs = len(args) - num_outputs
        fx_inputs = [_clone_for_reference(arg) for arg in args[:num_inputs]]
        with torch.no_grad():
            return _tree_outputs(gm.forward(*fx_inputs))

    def _compare(self, ctx, reference, args, expected_outputs):
        num_outputs = reference["num_outputs"]
        if "call_args_mapping" in reference:
            output_indices = reference["call_args_mapping"][
                reference["num_inputs"]:(reference["num_inputs"] + num_outputs)
            ]
            actual_outputs = tuple(args[idx] for idx in output_indices)
        else:
            actual_outputs = args[-num_outputs:] if num_outputs else ()
        kernel_name = ctx.get("kernel_name", "<unknown>")

        all_passed = True
        for idx, (actual, expected) in enumerate(zip(actual_outputs, expected_outputs)):
            if not isinstance(actual, torch.Tensor) or not isinstance(expected, torch.Tensor):
                continue
            if actual.dtype != expected.dtype:
                expected = expected.to(actual.dtype)

            rtol, atol = self._tolerances(actual.dtype)
            matches = torch.isclose(
                actual,
                expected,
                rtol=rtol,
                atol=atol,
                equal_nan=self.equal_nan,
            )
            if matches.all():
                continue

            all_passed = False
            abs_diff = torch.abs(actual - expected)
            rel_diff = abs_diff / torch.clamp(torch.abs(expected), min=1e-20)
            rel_diff.masked_fill_(matches, 0)
            mismatches = matches.numel() - int(torch.sum(matches))
            print(
                f"[ACC][FAIL] {kernel_name} output={idx} "
                f"mismatched={mismatches}/{matches.numel()} "
                f"max_abs={abs_diff.max().item()} "
                f"max_rel={rel_diff.max().item()}",
                flush=True,
            )
            if self.fail_fast:
                raise AssertionError(f"Accuracy check failed for {kernel_name}")

        if all_passed and self.verbose:
            print(f"[ACC][PASS] {kernel_name}", flush=True)

    def _tolerances(self, dtype):
        if self.rtol is not None and self.atol is not None:
            return self.rtol, self.atol
        tol = _DEFAULT_TOLERANCES.get(dtype, _DEFAULT_TOLERANCES["default"])
        rtol = self.rtol if self.rtol is not None else tol["rtol"]
        atol = self.atol if self.atol is not None else tol["atol"]
        return rtol, atol

    @staticmethod
    def _modify_gm_for_acc_comp(gm):
        for node in gm.graph.nodes:
            if node.target in [
                torch.ops.npu.npu_dtype_cast.default,
                torch.ops.npu.npu_dtype_cast_backward.default,
                torch.ops.npu._npu_dtype_cast.default,
                torch.ops.npu._npu_dtype_cast_backward.default,
            ] and node.args[1] == torch.bfloat16:
                args = list(node.args)
                args[1] = torch.float32
                node.args = tuple(args)
        gm.recompile()


class _AccuracyContext(AbstractContextManager):
    def __init__(self, observer, previous):
        self.observer = observer
        self.previous = previous

    def __enter__(self):
        return self.observer

    def __exit__(self, exc_type, exc, tb):
        from torch_npu._inductor import accuracy_observer

        accuracy_observer.register_accuracy_observer(self.previous)
        return False


def enable(**kwargs):
    os.environ["TORCH_NPU_ACC_TOOL"] = "1"
    from torch_npu._inductor import accuracy_observer

    observer = OnlineAccuracyObserver(**kwargs)
    previous = accuracy_observer.register_accuracy_observer(observer)
    return _AccuracyContext(observer, previous)


def disable():
    from torch_npu._inductor import accuracy_observer

    return accuracy_observer.register_accuracy_observer(None)


if os.environ.get("TORCH_NPU_ACC_TOOL", "0") == "1":
    enable()
