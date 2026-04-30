import csv
import os
import time
import atexit
from dataclasses import dataclass
from functools import wraps
from typing import Callable, Dict, List, Optional, Tuple, Any

import torch


def _device_ordinal() -> int:
    try:
        return torch.npu.current_device()
    except Exception:
        return 0


def _insert_ordinal(filename: str) -> str:
    base, ext = os.path.splitext(filename)
    return f"{base}{_device_ordinal()}{ext or '.csv'}"


def _sync_npu() -> None:
    if hasattr(torch, "npu"):
        torch.npu.synchronize()


def _query_default_rotating_buffer_size_bytes() -> int:
    # Match TunableOp expectation: default rotating buffer size should be > 0,
    # typically the device L2 cache size.
    try:
        if hasattr(torch, "npu") and hasattr(torch.npu, "get_device_properties"):
            props = torch.npu.get_device_properties(torch.npu.current_device())
            for name in ("l2_cache_size", "l2CacheSize", "L2CacheSize"):
                v = getattr(props, name, None)
                if isinstance(v, int) and v > 0:
                    return v
    except Exception:
        pass
    # Stable positive fallback when property is unavailable.
    return 32 * 1024 * 1024


def _get_mm_bmm_nd_flag() -> bool:
    if hasattr(torch, "npu") and hasattr(torch.npu, "get_mm_bmm_format_nd"):
        try:
            return bool(torch.npu.get_mm_bmm_format_nd())
        except Exception:
            return True
    return True


def _set_mm_bmm_nd_flag(flag: bool) -> None:
    if hasattr(torch, "npu") and hasattr(torch.npu, "set_mm_bmm_format_nd"):
        torch.npu.set_mm_bmm_format_nd(bool(flag))


def _run_with_mm_bmm_nd(flag: bool, fn: Callable[[], torch.Tensor]) -> torch.Tensor:
    prev = _get_mm_bmm_nd_flag()
    try:
        _set_mm_bmm_nd_flag(flag)
        return fn()
    finally:
        _set_mm_bmm_nd_flag(prev)


def _get_hf32_flag() -> bool:
    try:
        if hasattr(torch, "npu") and hasattr(torch.npu, "matmul"):
            v = getattr(torch.npu.matmul, "allow_hf32")
            return bool(v) if v is not None else False
    except Exception:
        pass
    return False


def _set_hf32_flag(flag: bool) -> None:
    try:
        if hasattr(torch, "npu") and hasattr(torch.npu, "matmul"):
            setattr(torch.npu.matmul, "allow_hf32", bool(flag))
    except Exception:
        pass


def _run_with_backend_flags(nd_flag: bool, hf32_flag: Optional[bool], fn: Callable[[], torch.Tensor]) -> torch.Tensor:
    prev_nd = _get_mm_bmm_nd_flag()
    prev_hf32 = _get_hf32_flag()
    try:
        _set_mm_bmm_nd_flag(nd_flag)
        if hf32_flag is not None:
            _set_hf32_flag(hf32_flag)
        return fn()
    finally:
        _set_mm_bmm_nd_flag(prev_nd)
        _set_hf32_flag(prev_hf32)


@dataclass
class _TuneResult:
    op_sig: str
    key: str
    solution: str
    avg_ms: float


class _TuningContext:
    def __init__(self) -> None:
        self.enabled = False
        self.tuning_enabled = True
        self.record_untuned_enabled = True
        self.max_tuning_duration_ms = 30
        self.max_tuning_iterations = 100
        self.rotating_buffer_size = -1
        self.default_rotating_buffer_size_bytes = _query_default_rotating_buffer_size_bytes()
        self.filename = "npu_tunableop_results.csv"
        self.untuned_filename = _insert_ordinal(os.getenv("PYTORCH_TUNABLEOP_UNTUNED_FILENAME", "tunableop_untuned.csv"))
        self.write_file_on_exit_enabled = True
        self.auto_patch_on_enable = os.getenv("TORCH_NPU_TUNABLEOP_AUTO_PATCH", "1") == "1"
        self._results: Dict[Tuple[str, str], _TuneResult] = {}
        self._untuned: Dict[Tuple[str, str], None] = {}
        self._untuned_written: Dict[Tuple[str, str], None] = {}
        self._patched = False
        self._orig_mm = None
        self._orig_bmm = None
        self._orig_matmul = None
        self._orig_linear = None

    def _budget_iterations(self) -> int:
        return max(1, self.max_tuning_iterations)

    def _budget_duration_s(self) -> float:
        return max(0.0, self.max_tuning_duration_ms / 1000.0)

    def _record_untuned(self, op_sig: str, key: str) -> None:
        if not self.record_untuned_enabled:
            return
        item = (op_sig, key)
        self._untuned[item] = None
        # Keep behavior close to CUDA tunable tests:
        # once recording is enabled and an untuned op is seen, file should exist.
        _append_untuned_row_if_needed(item)

    def _measure_candidate(self, fn: Callable[[], None]) -> float:
        start = time.perf_counter()
        iters = 0
        max_iters = self._budget_iterations()
        max_dur = self._budget_duration_s()
        while iters < max_iters:
            fn()
            _sync_npu()
            iters += 1
            if max_dur > 0 and (time.perf_counter() - start) >= max_dur:
                break
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return elapsed_ms / max(1, iters)

    def _pick_solution(self, op_sig: str, key: str, candidates: Dict[str, Callable[[], None]]) -> str:
        if not self.enabled:
            return "Default"
        cached = self._results.get((op_sig, key))
        if cached is not None:
            return cached.solution
        self._record_untuned(op_sig, key)
        if not self.tuning_enabled:
            # Keep offline-flow semantics aligned with CUDA tests:
            # in record-only mode, do not populate tuned results.
            return "Default"

        best_name = "Default"
        best_ms = float("inf")
        for name, fn in candidates.items():
            try:
                ms = self._measure_candidate(fn)
            except Exception:
                # Skip invalid candidate for this problem shape/dtype.
                continue
            if ms < best_ms:
                best_name = name
                best_ms = ms
        self._results[(op_sig, key)] = _TuneResult(op_sig, key, best_name, best_ms)
        return best_name

    def _run(self, op_sig: str, key: str, candidates: Dict[str, Callable[[], torch.Tensor]]) -> torch.Tensor:
        solution = self._pick_solution(op_sig, key, {k: (lambda f=v: f()) for k, v in candidates.items()})
        fn = candidates.get(solution, candidates["Default"])
        return fn()


_CTX = _TuningContext()


def _atexit_dump_results() -> None:
    if not _CTX.write_file_on_exit_enabled:
        return
    if not _CTX._results:
        return
    try:
        write_file()
    except Exception:
        # Best-effort on process exit.
        pass


atexit.register(_atexit_dump_results)


def enable(val: bool = True) -> None:
    _CTX.enabled = bool(val)
    _refresh_untuned_filename_from_env()
    # Controlled auto patch behavior. Keep compatibility by default (env default=1).
    if _CTX.auto_patch_on_enable:
        if _CTX.enabled:
            patch_torch_ops()
        else:
            unpatch_torch_ops()


def is_enabled() -> bool:
    return _CTX.enabled


def tuning_enable(val: bool = True) -> None:
    _CTX.tuning_enabled = bool(val)


def tuning_is_enabled() -> bool:
    return _CTX.tuning_enabled


def record_untuned_enable(val: bool = True) -> None:
    prev = _CTX.record_untuned_enabled
    _CTX.record_untuned_enabled = bool(val)
    _refresh_untuned_filename_from_env()
    if _CTX.record_untuned_enabled:
        # Start a fresh recording session when toggling from disabled -> enabled.
        # This aligns with offline tunable tests expecting per-test untuned scope.
        if not prev:
            _CTX._untuned.clear()
            _CTX._untuned_written.clear()
            os.makedirs(os.path.dirname(os.path.abspath(_CTX.untuned_filename)), exist_ok=True)
            with open(_CTX.untuned_filename, "w", encoding="utf-8"):
                pass
        else:
            # Touch file to match tests that expect file presence after record mode.
            _ensure_file_exists(_CTX.untuned_filename)


def record_untuned_is_enabled() -> bool:
    return _CTX.record_untuned_enabled


def set_max_tuning_duration(duration: int) -> None:
    _CTX.max_tuning_duration_ms = int(duration)


def get_max_tuning_duration() -> int:
    return _CTX.max_tuning_duration_ms


def set_max_tuning_iterations(iterations: int) -> None:
    _CTX.max_tuning_iterations = int(iterations)


def get_max_tuning_iterations() -> int:
    return _CTX.max_tuning_iterations


def set_rotating_buffer_size(size_mb: int) -> None:
    _CTX.rotating_buffer_size = int(size_mb)


def get_rotating_buffer_size() -> int:
    if _CTX.rotating_buffer_size < 0:
        return _CTX.default_rotating_buffer_size_bytes
    return _CTX.rotating_buffer_size * 1024 * 1024


def set_filename(filename: str, insert_device_ordinal: bool = False) -> None:
    _CTX.filename = _insert_ordinal(filename) if insert_device_ordinal else filename


def get_filename() -> str:
    return _CTX.filename


def set_untuned_filename(filename: str, insert_device_ordinal: bool = False) -> None:
    _CTX.untuned_filename = _insert_ordinal(filename) if insert_device_ordinal else filename


def get_untuned_filename() -> str:
    return _CTX.untuned_filename


def get_results() -> List[Tuple[str, str, str, float]]:
    return [(v.op_sig, v.key, v.solution, v.avg_ms) for v in _CTX._results.values()]


def get_validators() -> List[Tuple[str, str]]:
    try:
        import torch_npu

        npu_ver = getattr(torch_npu, "__version__", "unknown")
    except Exception:
        npu_ver = "unknown"
    return [
        ("PT_BACKEND", "NPU_DEMO"),
        ("PT_VERSION", torch.__version__),
        ("TORCH_NPU_VERSION", str(npu_ver)),
        ("DEVICE_ORDINAL", str(_device_ordinal())),
        ("TUNABLE_FORMAT_VERSION", "1"),
    ]


def clear_results() -> None:
    _CTX._results.clear()


def clear_untuned() -> None:
    _CTX._untuned.clear()
    _CTX._untuned_written.clear()


def write_file_on_exit(val: bool = True) -> None:
    _CTX.write_file_on_exit_enabled = bool(val)


def is_write_file_on_exit_enabled() -> bool:
    return _CTX.write_file_on_exit_enabled


def set_auto_patch_on_enable(val: bool = True) -> None:
    _CTX.auto_patch_on_enable = bool(val)


def is_auto_patch_on_enable() -> bool:
    return _CTX.auto_patch_on_enable


def write_file(filename: Optional[str] = None) -> bool:
    out = filename or _CTX.filename
    return _write_results_to_path(out, get_results())


def _write_results_to_path(path: str, results: List[Tuple[str, str, str, float]]) -> bool:
    out = path
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    tmp_out = out + ".tmp"
    with open(tmp_out, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        for k, v in get_validators():
            writer.writerow(["Validator", k, v])
        for row in results:
            writer.writerow([row[0], row[1], row[2], f"{row[3]:.6f}"])
    os.replace(tmp_out, out)
    return True


def read_file(filename: Optional[str] = None) -> Dict[str, Any]:
    path = filename or _CTX.filename
    if not os.path.exists(path):
        return {"ok": False, "path": path, "rows_loaded": 0, "rows_skipped": 0}
    loaded = 0
    skipped = 0
    with open(path, "r", newline="", encoding="utf-8") as f:
        for row in csv.reader(f):
            if len(row) < 4:
                skipped += 1
                continue
            if row[0] == "Validator":
                continue
            op_sig, key, solution = row[0], row[1], row[2]
            try:
                avg_ms = float(row[3]) if row[3] else 0.0
            except ValueError:
                skipped += 1
                continue
            if (op_sig, key) in _CTX._results:
                skipped += 1
                continue
            _CTX._results[(op_sig, key)] = _TuneResult(op_sig, key, solution, avg_ms)
            loaded += 1
    return {"ok": True, "path": path, "rows_loaded": loaded, "rows_skipped": skipped}


def write_untuned_file(filename: Optional[str] = None) -> bool:
    out = filename or _CTX.untuned_filename
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    tmp_out = out + ".tmp"
    with open(tmp_out, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        for op_sig, key in _CTX._untuned.keys():
            writer.writerow([op_sig, key])
            _CTX._untuned_written[(op_sig, key)] = None
    os.replace(tmp_out, out)
    return True


def _ensure_file_exists(path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    if not os.path.exists(path):
        with open(path, "a", encoding="utf-8"):
            pass


def _append_untuned_row_if_needed(item: Tuple[str, str]) -> None:
    if item in _CTX._untuned_written:
        return
    out = _CTX.untuned_filename
    _ensure_file_exists(out)
    with open(out, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([item[0], item[1]])
    _CTX._untuned_written[item] = None


def _refresh_untuned_filename_from_env() -> None:
    env_name = os.getenv("PYTORCH_TUNABLEOP_UNTUNED_FILENAME")
    if not env_name:
        return
    _CTX.untuned_filename = _insert_ordinal(env_name)


def tune_gemm_in_file(filename: str) -> None:
    # Demo behavior: mark untuned entries as "Default" tuned entries if missing.
    if not os.path.exists(filename):
        raise FileNotFoundError(filename)
    with open(filename, "r", newline="", encoding="utf-8") as f:
        for row in csv.reader(f):
            if len(row) < 2:
                continue
            op_sig, key = row[0], row[1]
            _CTX._results.setdefault((op_sig, key), _TuneResult(op_sig, key, "Default", 0.0))


def mgpu_tune_gemm_in_file(filename_pattern: str, num_gpus: int) -> Dict[str, Any]:
    # Demo implementation: aggregate unique untuned entries, shard by round-robin,
    # and emit per-gpu + full result files.
    import glob

    if num_gpus < 1:
        raise ValueError("num_gpus must be >= 1")
    files = glob.glob(filename_pattern)
    if not files:
        raise FileNotFoundError(f"No files matched pattern: {filename_pattern}")
    unique_keys: Dict[Tuple[str, str], None] = {}
    input_rows = 0
    for f in files:
        with open(f, "r", newline="", encoding="utf-8") as fp:
            for row in csv.reader(fp):
                if len(row) < 2:
                    continue
                input_rows += 1
                unique_keys[(row[0], row[1])] = None

    all_rows: List[Tuple[str, str, str, float]] = []
    for op_sig, key in unique_keys.keys():
        _CTX._results.setdefault((op_sig, key), _TuneResult(op_sig, key, "Default", 0.0))
        r = _CTX._results[(op_sig, key)]
        all_rows.append((r.op_sig, r.key, r.solution, r.avg_ms))

    base, ext = os.path.splitext(_CTX.filename)
    if not ext:
        ext = ".csv"

    per_gpu_rows: List[List[Tuple[str, str, str, float]]] = [[] for _ in range(num_gpus)]
    for idx, row in enumerate(all_rows):
        per_gpu_rows[idx % num_gpus].append(row)

    for i in range(num_gpus):
        result_i = f"{base}{i}{ext}"
        full_i = f"{base}_full{i}{ext}"
        _write_results_to_path(result_i, per_gpu_rows[i])
        _write_results_to_path(full_i, all_rows)

    return {
        "num_input_files": len(files),
        "num_input_rows": input_rows,
        "num_unique_rows": len(unique_keys),
        "num_gpus": num_gpus,
        "per_gpu_rows": [len(x) for x in per_gpu_rows],
        "result_files": [f"{base}{i}{ext}" for i in range(num_gpus)],
        "full_result_files": [f"{base}_full{i}{ext}" for i in range(num_gpus)],
    }


def _mm_key(a: torch.Tensor, b: torch.Tensor) -> str:
    return (
        f"{tuple(a.shape)}x{tuple(b.shape)}_{str(a.dtype).replace('torch.', '')}"
        f"_nd={int(_get_mm_bmm_nd_flag())}_hf32={int(_get_hf32_flag())}"
    )


def _base_mm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    fn = _CTX._orig_mm if _CTX._orig_mm is not None else torch.mm
    return fn(a, b)


def _base_bmm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    fn = _CTX._orig_bmm if _CTX._orig_bmm is not None else torch.bmm
    return fn(a, b)


def _base_matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    fn = _CTX._orig_matmul if _CTX._orig_matmul is not None else torch.matmul
    return fn(a, b)


def _base_linear(x: torch.Tensor, w: torch.Tensor, bias: Optional[torch.Tensor] = None) -> torch.Tensor:
    if _CTX._orig_linear is not None:
        return _CTX._orig_linear(x, w, bias)
    return torch.nn.functional.linear(x, w, bias)


def tuned_mm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    key = _mm_key(a, b)
    current_nd = _get_mm_bmm_nd_flag()
    current_hf32 = _get_hf32_flag()
    enable_hf32_candidate = a.dtype == torch.float32 and b.dtype == torch.float32
    candidates = {
        "Default": lambda: _run_with_backend_flags(current_nd, current_hf32, lambda: _base_mm(a, b)),
        "ND_OFF": lambda: _run_with_backend_flags(False, current_hf32, lambda: _base_mm(a, b)),
        "ND_ON": lambda: _run_with_backend_flags(True, current_hf32, lambda: _base_mm(a, b)),
        "MATMUL_ND_MATCH": lambda: _run_with_backend_flags(current_nd, current_hf32, lambda: _base_matmul(a, b)),
    }
    if enable_hf32_candidate:
        candidates["HF32_OFF"] = lambda: _run_with_backend_flags(current_nd, False, lambda: _base_mm(a, b))
        candidates["HF32_ON"] = lambda: _run_with_backend_flags(current_nd, True, lambda: _base_mm(a, b))
    return _CTX._run("GemmTunableOp", key, candidates)


def tuned_bmm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    key = _mm_key(a, b)
    current_nd = _get_mm_bmm_nd_flag()
    current_hf32 = _get_hf32_flag()
    enable_hf32_candidate = a.dtype == torch.float32 and b.dtype == torch.float32
    candidates = {
        "Default": lambda: _run_with_backend_flags(current_nd, current_hf32, lambda: _base_bmm(a, b)),
        "ND_OFF": lambda: _run_with_backend_flags(False, current_hf32, lambda: _base_bmm(a, b)),
        "ND_ON": lambda: _run_with_backend_flags(True, current_hf32, lambda: _base_bmm(a, b)),
        "MATMUL_ND_MATCH": lambda: _run_with_backend_flags(current_nd, current_hf32, lambda: _base_matmul(a, b)),
    }
    if enable_hf32_candidate:
        candidates["HF32_OFF"] = lambda: _run_with_backend_flags(current_nd, False, lambda: _base_bmm(a, b))
        candidates["HF32_ON"] = lambda: _run_with_backend_flags(current_nd, True, lambda: _base_bmm(a, b))
    return _CTX._run("GemmStridedBatchedTunableOp", key, candidates)


def tuned_linear(x: torch.Tensor, w: torch.Tensor, bias: Optional[torch.Tensor] = None) -> torch.Tensor:
    key = (
        f"{tuple(x.shape)}x{tuple(w.shape)}_{str(x.dtype).replace('torch.', '')}"
        f"_bias={bias is not None}_nd={int(_get_mm_bmm_nd_flag())}_hf32={int(_get_hf32_flag())}"
    )
    current_nd = _get_mm_bmm_nd_flag()
    current_hf32 = _get_hf32_flag()
    enable_hf32_candidate = x.dtype == torch.float32 and w.dtype == torch.float32
    candidates = {
        "Default": lambda: _run_with_backend_flags(current_nd, current_hf32, lambda: _base_linear(x, w, bias)),
        "ND_OFF": lambda: _run_with_backend_flags(False, current_hf32, lambda: _base_linear(x, w, bias)),
        "ND_ON": lambda: _run_with_backend_flags(True, current_hf32, lambda: _base_linear(x, w, bias)),
        "MATMUL_ADD_ND_MATCH": lambda: _run_with_backend_flags(
            current_nd,
            current_hf32,
            lambda: _base_matmul(x, w.t()) if bias is None else _base_matmul(x, w.t()) + bias,
        ),
    }
    if enable_hf32_candidate:
        candidates["HF32_OFF"] = lambda: _run_with_backend_flags(current_nd, False, lambda: _base_linear(x, w, bias))
        candidates["HF32_ON"] = lambda: _run_with_backend_flags(current_nd, True, lambda: _base_linear(x, w, bias))
    return _CTX._run("GemmAndBiasTunableOp", key, candidates)


def patch_torch_ops() -> None:
    if _CTX._patched:
        return
    import torch.nn.functional as F

    _CTX._orig_mm = torch.mm
    _CTX._orig_bmm = torch.bmm
    _CTX._orig_matmul = torch.matmul
    _CTX._orig_linear = F.linear

    @wraps(_CTX._orig_mm)
    def _mm(a: torch.Tensor, b: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        # Keep full API compatibility first; if optional args/kwargs are used,
        # defer to original implementation.
        if args or kwargs:
            return _CTX._orig_mm(a, b, *args, **kwargs)
        if not is_enabled() or a.dim() != 2 or b.dim() != 2:
            return _CTX._orig_mm(a, b)
        return tuned_mm(a, b)

    @wraps(_CTX._orig_bmm)
    def _bmm(a: torch.Tensor, b: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        if args or kwargs:
            return _CTX._orig_bmm(a, b, *args, **kwargs)
        if not is_enabled() or a.dim() != 3 or b.dim() != 3:
            return _CTX._orig_bmm(a, b)
        return tuned_bmm(a, b)

    @wraps(_CTX._orig_matmul)
    def _matmul(a: torch.Tensor, b: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        # test_linalg uses out=... for matmul, which should bypass tunable path.
        if args or kwargs:
            return _CTX._orig_matmul(a, b, *args, **kwargs)
        if not is_enabled():
            return _CTX._orig_matmul(a, b)
        if a.dim() == 2 and b.dim() == 2:
            return tuned_mm(a, b)
        if a.dim() == 3 and b.dim() == 3:
            return tuned_bmm(a, b)
        return _CTX._orig_matmul(a, b)

    @wraps(_CTX._orig_linear)
    def _linear(x: torch.Tensor, w: torch.Tensor, bias: Optional[torch.Tensor] = None, *args, **kwargs) -> torch.Tensor:
        if args or kwargs:
            return _CTX._orig_linear(x, w, bias, *args, **kwargs)
        if not is_enabled():
            return _CTX._orig_linear(x, w, bias)
        return tuned_linear(x, w, bias)

    torch.mm = _mm
    torch.bmm = _bmm
    torch.matmul = _matmul
    F.linear = _linear
    _CTX._patched = True


def unpatch_torch_ops() -> None:
    if not _CTX._patched:
        return
    import torch.nn.functional as F

    torch.mm = _CTX._orig_mm
    torch.bmm = _CTX._orig_bmm
    torch.matmul = _CTX._orig_matmul
    F.linear = _CTX._orig_linear
    _CTX._patched = False


class _PatchContext:
    def __enter__(self):
        patch_torch_ops()
        return self

    def __exit__(self, exc_type, exc, tb):
        unpatch_torch_ops()
        return False


def patch():
    return _PatchContext()
