# Torch-NPU vs GPU (CUDA) Inductor Backend Comparison

## Executive Summary

This report compares the torch-npu inductor implementation with the PyTorch GPU (CUDA) backend, focusing on architectural differences, code generation patterns, optimization strategies, and **indexing handling**. The analysis reveals fundamental differences in how NPU manages iteration spaces through `tiling_axis`, `split_axis`, and `directions` concepts that are essential for AI Core tensor operations.

## 1. Backend Architecture Overview

### Directory Structure

**Torch-NPU Inductor:**
```
/root/inductor/torch-npu/torch_npu/_inductor/
├── codegen/
│   ├── catlass/          # CATLASS GEMM templates (NPU equivalent of CUTLASS)
│   │   ├── catlass_kernel.py
│   │   ├── catlass_scheduling.py
│   │   └── catlass_template.py
│   ├── triton.py         # NPU Triton kernel codegen
│   ├── scheduling.py     # NPUTritonScheduling
│   └── npu_combined_scheduling.py
├── ascend_npu_ir/        # Ascend NPU IR implementation
├── npu_triton_heuristics.py  # NPU-specific autotuning
├── lowering.py           # NPU operator lowering
└── npu_inductor_plugin.py
```

**PyTorch GPU Inductor:**
```
/root/inductor/pytorch/torch/_inductor/codegen/
├── cuda/
│   ├── cuda_cpp_scheduling.py
│   ├── cuda_kernel.py
│   └── cutlass_utils.py
├── cuda_combined_scheduling.py
├── triton.py             # GPU Triton kernel codegen
└── wrapper.py
```

### Key Integration Point

**Torch-NPU Plugin Entry Point:**
```python
# /root/inductor/torch-npu/torch_npu/_inductor/npu_inductor_plugin.py
def wrap_compiler(fn):
    @functools.wraps(fn)
    def npu_compiler(gm: torch.fx.GraphModule, example_inputs, *args, **kwargs):
        npu_optimize_fx_graph(gm)
        return fn(gm, example_inputs, *args, **kwargs)
    return npu_compiler
```

**NPU wraps the upstream inductor compiler** to apply NPU-specific optimizations before code generation.

---

## 2. Code Generation Patterns

### 2.1 Triton Kernel Code Generation

**GPU (CUDA) Triton Kernel:**
```python
# /root/inductor/pytorch/torch/_inductor/codegen/triton.py
class TritonKernel(SIMDKernel):
    """Generates Triton code for GPU"""
    
    def __init__(self, tiling, min_elem_per_thread=0, ...):
        super().__init__(...)
        self.index_dtype = "tl.int32"  # or tl.int64
```

**NPU Triton Kernel:**
```python
# /root/inductor/torch-npu/torch_npu/_inductor/codegen/triton.py
class NPUIndexTritonKernel(TritonKernel):
    """NPU-specific Triton kernel with custom indexing"""
    
    def __init__(self, tiling, min_elem_per_thread=0, ...):
        super().__init__(...)
        self.tiling_axis = []
        self.split_axis = []
        self.golden_var_list = None
        self.npu_kernel_type = NPUKernelType.SIMD
```

**Key Differences:**
1. **NPU adds tiling axis tracking** - `tiling_axis`, `split_axis`, `golden_var_list`
2. **NPU kernel types** - `NPUKernelType` enum (SIMD, SIMT_ONLY, SIMT_TEMPLATE, SIMD_SIMT_MIX)
3. **Custom indexing** - NPU uses `IterationRangesEntryNPUIndex` with direction-based indexing

### 2.2 Kernel Type Classification

**NPU Kernel Types:**
```python
# /root/inductor/torch-npu/torch_npu/_inductor/codegen/triton_utils.py
class NPUKernelType(Enum):
    SIMD = "simd"                    # Pure SIMD execution
    SIMT_ONLY = "simt_only"          # Pure SIMT execution
    SIMT_TEMPLATE = "simt_template"  # Template-based SIMT
    SIMD_SIMT_MIX = "simd_simt_mix"  # Mixed execution
```

**GPU uses a unified approach** - GPU Triton kernels handle all workloads through the same Triton framework.

---

## 3. Kernel Launch Mechanisms

### 3.1 Grid Configuration

**GPU Triton Grid:**
```python
# /root/inductor/pytorch/torch/_inductor/runtime/triton_heuristics.py
class FixedGrid(GridExpr):
    """Fixed grid configuration for GPU"""
    def __init__(self, grid: tuple[int, ...]):
        self.grid = grid
```

**NPU Grid with Direction Support:**
```python
# /root/inductor/torch-npu/torch_npu/_inductor/npu_triton_heuristics.py
class GridNpu(GridExpr):
    numels: List[str] = None
    mode: Literal["python", "cpp"] = "python"
    
    def generate(self, meta: dict[str, int]) -> None:
        split_axis = meta.get("split_axis", None)
        split_blocks = meta.get("split_blocks", None)
        
        def grid_fn(i):
            axis = split_axis[i]
            block = split_blocks[i]
            if block is None or block == 1:
                return self.numels[axis]
            return f"({self.numels[axis]} + {block} - 1) // {block}"
        
        self.x_grid = grid_fn(0)
        self.y_grid = grid_fn(1)
        self.z_grid = grid_fn(2)
```

### 3.2 Kernel Compilation

**GPU Compilation:**
```python
# async_compile.triton() - uses Triton JIT compiler
compile_wrapper.writeline("async_compile.triton(r'''")
compile_wrapper.splice(src_code, strip=True)
compile_wrapper.writeline("''', 'py', device_str='cuda')")
```

**NPU Compilation:**
```python
# /root/inductor/torch-npu/torch_npu/_inductor/codegen/scheduling.py
compile_wrapper.writeline("async_compile.mlir(r'''")
compile_wrapper.splice(src_code, strip=True)
compile_wrapper.writeline(f"''', device_str='{V.graph.scheduler.current_device.type}')")
```

**NPU uses MLIR compiler (bisheng)** for NPU-specific code generation.

---

## 4. Memory Management Strategies

### 4.1 Memory Alignment

**NPU 32-byte Alignment:**
```python
# /root/inductor/torch-npu/torch_npu/_inductor/codegen/triton_utils.py
byte_per_numel = {
    torch.float32: 4,
    torch.float64: 8,
    torch.float16: 2,
    torch.bfloat16: 2,
    torch.int32: 4,
    torch.int64: 8,
    # ...
}

def get_aligned_numel(dtype):
    """NPU requires 32-byte alignment"""
    if dtype in byte_per_numel:
        return 32 // byte_per_numel[dtype]
    else:
        return 1
```

**GPU** uses standard Triton memory management without explicit alignment requirements.

### 4.2 Indirect Memory Access

**NPU Indirect Memory Handling:**
```python
# /root/inductor/torch-npu/torch_npu/_inductor/codegen/triton_utils.py
def get_indirect_mem_var(node_name):
    """Handle indirect memory access for NPU"""
    indirect_mem_pattern = r'index_select|gather_template|indexput_template|scatter_template'
    match = re.compile(indirect_mem_pattern).search(node_name)
    if match is None:
        return None
    return node_name[match.start():]
```

NPU has special handling for operations like `index_select`, `gather`, `scatter` due to different memory access patterns.

---

## 5. Autotuning Approaches

### 5.1 Autotuning Architecture

**GPU Autotuning:**
```python
# /root/inductor/pytorch/torch/_inductor/runtime/triton_heuristics.py
class CachingAutotuner(KernelInterface):
    """
    GPU autotuner with cache-based optimization
    - Precompiles all configs
    - Uses coordinate descent tuning
    - Caches best config to disk
    """
```

**NPU Autotuning:**
```python
# /root/inductor/torch-npu/torch_npu/_inductor/npu_triton_heuristics.py
class NpuCachingAutotuner(CachingAutotuner):
    """
    NPU-specific autotuning with:
    - Thread pool for parallel compilation
    - NPU profiler integration
    - Bisheng compiler integration
    """
    
    def benchmark(self):
        # Uses NPU profiler for benchmarking
        with create_profiler(torch_path) as prof:
            for _ in range(rep + 10):
                fn()
                prof.step()
        times = read_device_time(torch_path)
```

### 5.2 NPU-Specific Autotuning Features

1. **Thread Pool Compilation:**
```python
class CompileThreadPool:
    def __init__(self):
        self.pool = ThreadPoolExecutor(
            max_workers=npu_config.max_precompiled_thread_num
        )
```

2. **NPU Profiler Integration:**
```python
def do_bench_using_profiling_npu(fn, warmup=2, rep=10):
    """Uses NPU's AI Core profiler for accurate timing"""
    with create_profiler(torch_path) as prof:
        for _ in range(rep + 10):
            fn()
            prof.step()
    return read_device_time(torch_path)
```

3. **FASTA Autotuning:**
```python
# /root/inductor/torch-npu/torch_npu/_inductor/fasta_autotune.py
class FASTA_Autotune:
    """Fast autotuning for NPU with:
    - Bucket-based filtering
    - Expert-config precompilation
    - Core number optimization
    """
```

---

## 6. Operator Implementations

### 6.1 Lowering Override

**NPU Lowering Pattern:**
```python
# /root/inductor/torch-npu/torch_npu/_inductor/lowering.py
def make_reduction(reduction_type: str, override_return_dtype=None):
    def inner(x, axis=None, keepdims=False, *, dtype=None):
        kwargs = _make_reduction_inner(...)
        if npu_config.dump_fx_graph:
            # Create traced graph for NPU
            node_name = f'reduction_{next(node_id)}'
            new_graph = merge_traced_graphs(...)
            result = Reduction.create(reduction_type=reduction_type,
                                      traced_graph=new_graph,
                                      **kwargs)
        return result
    return inner
```

**NPU creates traced graphs for operators** to enable verification and debugging.

### 6.2 CATLASS vs CUTLASS

**GPU uses CUTLASS (CUDA):**
```python
# /root/inductor/pytorch/torch/_inductor/codegen/cuda/gemm_template.py
GEMM_TEMPLATE_CUTLASS_3X = r"""
{{instance_definition}}
extern "C" {
PT_EXPORT {{kernel_call_signature}} {
  // CUTLASS GEMM kernel
  using ElementComputeEpilogue = {{instance_type}}::ElementAccumulator;
  {{instance_type}}::Arguments arguments;
  {{instance_type}} gemm_op;
  // ...
}
"""
```

**NPU uses CATLASS (Ascend):**
```python
# /root/inductor/torch-npu/torch_npu/_inductor/codegen/catlass/catlass_template.py
class CATLASSTemplate(KernelTemplate):
    def header(self) -> IndentedBuffer:
        res = IndentedBuffer()
        res.splice("""
            #include <acl/acl.h>
            #include <runtime/rt_ffts.h>
            #include <tiling/platform/platform_ascendc.h>
        """)
        return res
```

**Key Differences:**
- **CUTLASS**: Uses CUDA streams, CUTLASS library
- **CATLASS**: Uses Ascend C language, ACL (Ascend Computing Language)

---

## 7. Compilation Pipeline

### 7.1 GPU Pipeline

```
PyTorch FX Graph
    ↓
Inductor Decomposition
    ↓
Scheduler (Fusion)
    ↓
Codegen (Triton/CUDA C++)
    ↓
Triton JIT Compiler / NVCC
    ↓
Binary (.so)
```

### 7.2 NPU Pipeline

```
PyTorch FX Graph
    ↓
NPU Optimizations (FX Passes)
    ↓
NPU Lowering
    ↓
NPU Scheduler (NPUCombinedScheduling)
    ↓
Codegen (NPU Triton / CATLASS C++)
    ↓
Bisheng MLIR Compiler
    ↓
Binary (.so)
```

### 7.3 NPU FX Passes

**NPU-specific graph optimizations:**
```python
# /root/inductor/torch-npu/torch_npu/_inductor/fx_passes/ascend_custom_passes/
├── ascend_graph_pass.py
└── register_custom_pass.py
```

**NPU patches the scheduler:**
```python
# /root/inductor/torch-npu/torch_npu/_inductor/codegen/scheduling.py
def patch_scheduler():
    """Patches upstream scheduler for NPU-specific behavior"""
    def fuse_nodes_once(self, nodes):
        # NPU-specific fusion logic
        ...
    Scheduler.fuse_nodes_once = fuse_nodes_once
```

---

## 8. Parallelism Handling

### 8.1 NPU Tiling Axis

**NPU uses explicit tiling axis management:**
```python
# /root/inductor/torch-npu/torch_npu/_inductor/codegen/triton.py
class IterationRangesEntryNPUIndex(IterationRangesEntry):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.is_tiling_axis = False
        self.is_split_axis = False
        self.indexing_code = IndentedBuffer()
        self.directions = []  # ["None", ":", "None"] for each axis
    
    def get_axis_direction(self):
        """NPU-specific axis direction computation"""
        tiling_axis = [x.symbol() for x in self.kernel.tiling_axis]
        self.directions = ["None"] * len(tiling_axis)
        index = var_orders.index(self.symbol())
        self.directions[index] = ":"
        return f"[{','.join(self.directions)}]"
```

**GPU uses standard Triton iteration ranges** without explicit tiling axis tracking.

### 8.2 NPU Kernel Meta Information

```python
# /root/inductor/torch-npu/torch_npu/_inductor/codegen/triton.py
def create_inductor_meta(self):
    tiling_axis = [x.sorted_order for x in self.tiling_axis]
    no_loop_axis = [x.sorted_order for x in self.tiling_axis if x.is_no_loop_axis]
    split_axis = [x.sorted_order for x in self.split_axis]
    
    inductor_meta = {
        "grid_type": "GridNpu",
        "tiling_axis": tiling_axis,
        "split_axis": split_axis,
        "no_loop_axis": no_loop_axis,
        "npu_kernel_type": str(self.npu_kernel_type),
        "dual_reduction": self.numof_reduction_axis() > 1,
    }
```

---

## 9. Key Architectural Differences Summary

| Aspect | GPU (CUDA) | NPU (Ascend) |
|--------|------------|--------------|
| **Code Generation** | Triton + CUDA C++ | Triton + CATLASS (Ascend C) |
| **Compiler** | Triton JIT / NVCC | Bisheng MLIR |
| **Kernel Types** | Unified Triton | SIMD, SIMT, Mixed |
| **Tiling** | Standard Triton | Explicit tiling axis |
| **Alignment** | Standard | 32-byte aligned |
| **Autotuning** | CachingAutotuner | NPUProfiler + Thread Pool |
| **GEMM Library** | CUTLASS | CATLASS |
| **Scheduling** | CUDACombinedScheduling | NPUCombinedScheduling |

---

## 10. File Reference Summary

### Torch-NPU Inductor Files
- **Main Codegen**: `/root/inductor/torch-npu/torch_npu/_inductor/codegen/triton.py`
- **Scheduling**: `/root/inductor/torch-npu/torch_npu/_inductor/codegen/scheduling.py`
- **NPU Combined Scheduling**: `/root/inductor/torch-npu/torch_npu/_inductor/codegen/npu_combined_scheduling.py`
- **CATLASS Template**: `/root/inductor/torch-npu/torch_npu/_inductor/codegen/catlass/catlass_template.py`
- **Autotuning**: `/root/inductor/torch-npu/torch_npu/_inductor/npu_triton_heuristics.py`
- **Lowering**: `/root/inductor/torch-npu/torch_npu/_inductor/lowering.py`
- **Wrapper**: `/root/inductor/torch-npu/torch_npu/_inductor/codegen/wrapper.py`

### GPU Inductor Files
- **Main Codegen**: `/root/inductor/pytorch/torch/_inductor/codegen/triton.py`
- **CUDA Combined Scheduling**: `/root/inductor/pytorch/torch/_inductor/codegen/cuda_combined_scheduling.py`
- **CUDA C++ Scheduling**: `/root/inductor/pytorch/torch/_inductor/codegen/cuda/cuda_cpp_scheduling.py`
- **GEMM Template**: `/root/inductor/pytorch/torch/_inductor/codegen/cuda/gemm_template.py`
- **Autotuning**: `/root/inductor/pytorch/torch/_inductor/runtime/triton_heuristics.py`
- **Wrapper**: `/root/inductor/pytorch/torch/_inductor/codegen/wrapper.py`

---

## 11. Dynamic Shapes Handling

### 11.1 Core Architecture

Both backends use **Sympy** for symbolic shape representation, but with different management strategies:

**GPU Backend:**
```python
# /root/inductor/pytorch/torch/_inductor/sizevars.py
class SizeVarAllocator:
    """Manages all dynamic shape operations for GPU"""
    def __init__(self, shape_env=None) -> None:
        self.shape_env = shape_env
        self.var_to_val = self.shape_env.var_to_val
        self.replacements: dict[sympy.Symbol, Expr] = self.shape_env.replacements
        
        # Maps of dynamic sizes that have to be precomputed on the host to the kernel args
        self.precomputed_replacements: dict[Expr, sympy.Symbol] = {}
        self.inv_precomputed_replacements: dict[sympy.Symbol, Expr] = {}
```

**NPU Backend:**
```python
# /root/inductor/torch-npu/torch_npu/_inductor/shape_handling.py
class NPUShapeHandling(torch_npu._C._NPUShapeHandling):
    """Wrapper around NPU shape handling configuration with gear-based sizing"""
    
    def __init__(self, configs: List[Dict[str, Any]] = None, ...):
        self.shape_type_map = {
            "BATCHSIZE": torch_npu._C.ShapeType.BATCHSIZE,
            "SEQLEN": torch_npu._C.ShapeType.SEQLEN
        }
        self.policy_map = {
            "TIMES": torch_npu._C.ShapePolicy.TIMES,
            "CUSTOM": torch_npu._C.ShapePolicy.CUSTOM
        }
```

### 11.2 Dynamic Shape Detection

**GPU Detection:**
```python
# /root/inductor/pytorch/torch/_inductor/graph.py
def symbolic_sizes_strides(self, ex: torch.Tensor):
    """
    Support dynamic shapes and dynamic strides by assigning variables
    to each dimension. Uses duck-shaping: tensors with same size
    get assigned the same symbolic variable.
    """
    source = ConstantSource(f"__inductor_unknown_tensor_{len(self._shape_env.var_to_val)}")
    size, stride, _ = self._shape_env.create_symbolic_sizes_strides_storage_offset(
        ex, source
    )
    r_size = [i.node.expr if isinstance(i, torch.SymInt) else i for i in size]
    r_stride = [i.node.expr if isinstance(i, torch.SymFloat) else i for i in stride]
    return r_size, r_stride
```

**NPU Detection:**
```python
# /root/inductor/torch-npu/torch_npu/_inductor/lowering.py
def _is_dynamic(shape):
    return any((isinstance(s, (sympy.Symbol, sympy.Expr)) and len(s.free_symbols) > 0) 
               for s in shape)

is_dynamic = any(_is_dynamic(inp.get_size()) for inp in inputs)

if is_dynamic:
    return fallback_handler(aten.cat.default)(inputs, dim)
```

**Key Differences:**
- **GPU**: Uses `torch.SymInt` and `torch.SymFloat` with duck-shaping
- **NPU**: Checks for sympy expressions with free symbols; falls back to eager execution for unsupported operations

### 11.3 Guard-Based Recompilation

**GPU Guards:**
```python
# /root/inductor/pytorch/torch/_inductor/sizevars.py
def guard_equals(self, left: Expr, right: Expr) -> Expr:
    """
    Guard on equality between two expressions.
    If not statically known, defers a runtime assertion.
    """
    expr = sympy.Eq(left, right)
    static_expr = self.shape_env._maybe_evaluate_static(expr)

    if static_expr is not None:
        assert bool(static_expr)
        return left

    assert self.shape_env.defer_runtime_assert(expr, "guard_equals")
    return left

def evaluate_static_shape(self, left: Union[Expr, int]) -> int:
    """Evaluate a shape to a static integer, adding a guard."""
    if isinstance(left, int):
        return left
    right = self.size_hint(left)
    self.guard_equals(left, sympy.Integer(right))
    return int(right)
```

**NPU Guards:**
```python
# /root/inductor/torch-npu/torch_npu/_inductor/shape_handling.py
def patch_dynamo_context():
    """Patches TorchDynamoContext to enable shape handling"""
    def is_enable_shape_handling(callback: DynamoCallback, compiler_config=None):
        if compiler_config is None or not compiler_config.get("enable_shape_handling", False):
            return False
        # ... additional checks
        return True

    def new_call(self, fn):
        src_fn = src_call(self, fn)
        
        def new_fn(*args, **kwargs):
            if is_enable_shape_handling(self.callback, compiler_config=self.compiler_config):
                new_args, new_kwargs = self.shape_handling.transform_hook(*args, **kwargs)
                # ... transformation logic
                return self.shape_handling.recover_hook(res)
            return src_fn(*args, **kwargs)
        return new_fn
```

**Key Differences:**
- **GPU**: Deferred runtime assertions for guards that cannot be proven at compile time
- **NPU**: Config-driven with `enable_shape_handling` flag; uses transform/recover pipeline

### 11.4 Dynamic Tiling/Splitting

**GPU Block Pattern Matching:**
```python
# /root/inductor/pytorch/torch/_inductor/codegen/triton.py
def match_mod_div_block(index: sympy.Expr, range_tree: IterationRangesRoot) -> Optional[BlockParameters]:
    """
    Matches higher-dimensional blocks from FloorDiv and ModularIndexing.
    
    Example: sN * ((rindex//(d1 * ... * d(N-1)))) + s1 * ModularIndexing(rindex, 1, d1) + ...
    
    This iterates over a block of shape (dN, ..., d1) and stride (sN, ..., s1).
    """
    # Check for applicable iteration range sizes
    sizevars = V.graph.sizevars
    max_block = self.max_block(range_tree.prefix)
    if any(
        not sizevars.statically_known_multiple_of(numel, max_block)
        and not sizevars.statically_known_power_of_2(numel)
        for numel in slice_numels
    ):
        return None
```

**NPU Bound Checking:**
```python
# /root/inductor/torch-npu/torch_npu/_inductor/codegen/triton.py
def check_bounds(self, expr: sympy.Expr, size: sympy.Expr, lower: bool, upper: bool):
    """Explicit bound checking for dynamic shapes"""
    if not (lower or upper):
        return

    indexing = self.indexing(expr, block_ptr=False)
    index_str = indexing.index_str
    mask_str = indexing.mask_str if indexing.has_mask() else None
    size_str = texpr(self.rename_indexing(size)) if upper else None

    line = self.indirect_assert(
        index_str, "0" if lower else None, size_str, mask_str
    )
```

**Key Differences:**
- **GPU**: Uses `statically_known_multiple_of` and `statically_known_power_of_2` for block pattern matching
- **NPU**: Explicit bound checking with indirect assertions for dynamic shapes

### 11.5 Symbolic Code Generation

**GPU SymbolicCallArg:**
```python
# /root/inductor/pytorch/torch/_inductor/codegen/wrapper.py
@dataclasses.dataclass
class SymbolicCallArg:
    inner: str
    inner_expr: sympy.Expr  # the original symbolic expression

    def __str__(self):
        return str(self.inner)

def codegen_python_sizevar(self, x: Expr, *, simplify: bool = True) -> str:
    return pexpr(x, simplify=simplify)

def codegen_python_shape_tuple(self, shape: Sequence[Expr]) -> str:
    parts = [*map(self.codegen_python_sizevar, shape)]
    return f"({', '.join(parts)})"
```

**NPU Mask Filtering:**
```python
# /root/inductor/torch-npu/torch_npu/_inductor/codegen/triton.py
def filter_masks(self, mask_vars, index_vars=None):
    """Additional mask filtering for dynamic shapes"""
    variable_mask_vars = set(mask_var for mask_var in mask_vars 
                            if isinstance(mask_var, TritonCSEVariable))
    normal_mask_vars = mask_vars.copy() - variable_mask_vars
    # Only allowed to remove *axis* masks known to be redundant/invalid
    # for current kernel shape lowering
```

### 11.6 Dynamic Shapes Comparison Summary

| Feature | GPU Backend | NPU Backend |
|---------|-------------|-------------|
| **SizeVar Management** | `SizeVarAllocator` with ShapeEnv | `NPUShapeHandling` with gear-based sizing |
| **Dynamic Detection** | `torch.SymInt`/`SymFloat` with duck-shaping | Sympy expressions with free symbols |
| **Shape Guards** | Deferred runtime assertions | Config-driven transform/recover hooks |
| **Mask Handling** | Block pointer support | Additional mask filtering |
| **Codegen for Symbols** | `SymbolicCallArg` wrapper | Similar with NPU-specific constraints |
| **Fallback Strategy** | Fallback handlers for unsupported ops | More aggressive fallback for dynamic shapes |
| **Special Config** | `enable_size_hints` | `enable_shape_handling`, `shape_handling_configs` |
| **Tiling/Splitting** | Static knowledge checks | Explicit bound checking |

---

## 12. Indexing Handling: Deep Dive

### 11.1 Core Indexing Abstraction

Both backends use **Sympy** for symbolic index computation. The fundamental abstraction is `IterationRanges`, which represents iteration dimensions:

```python
class IterationRanges:
    prefix: str  # "x", "y", "z", "r0_", "r1_"
    numel: sympy.Expr  # Total number of elements
    var_list: list[sympy.Symbol]  # Iteration variables
    nodes: dict[sympy.Expr, IterationRangesEntry]  # Index -> Entry mapping
```

### 11.2 GPU Indexing Flow

```
Scheduler Node -> get_ranges() -> split_and_set_ranges() -> IterationRangesEntry
       |
       v
indexing() -> BlockPtrOptions/IndexingOptions -> tl.load/store()
```

**GPU Indexing Method:**
```python
# /root/inductor/pytorch/torch/_inductor/codegen/triton.py
def indexing(self, index: sympy.Expr, ...) -> IndexingOptions:
    # 1. Apply precomputed replacements
    index = sympy_subs(index, V.graph.sizevars.precomputed_replacements)
    
    # 2. Replace iteration variables with their expressions
    index = self.rename_indexing(index)
    
    # 3. Try to match block pointer patterns
    if block_ptr and can_use_block_ptr:
        return BlockPtrOptions.create(...)
    
    # 4. Generate index string
    index_str = self.index_to_str(index)
    
    # 5. Collect mask variables
    mask_vars = collect_masks(index)
    
    return IndexingOptions(index_str, mask_vars, expand_str, has_rindex, index)
```

**GPU Block Pointer Matching:**
```python
def match_block_pointer() -> Optional[BlockPtrOptions]:
    """
    Match expressions of the form: idx = s * xindex + t * rindex
    
    Pattern 1: Affine block (1D)
    idx = stride * xindex -> shape=(XBLOCK,), strides=(stride,)
    
    Pattern 2: Mod/div block (ND)
    idx = sN * (rindex // (d1 * d2)) + s1 * ModularIndexing(rindex, d1, d2)
    """
```

### 11.3 NPU Indexing: Additional Concepts

NPU introduces three key concepts that are absent in GPU:

#### 11.3.1 tiling_axis

`tiling_axis` determines which iteration dimensions are used for tile-based access patterns:

```python
# /root/inductor/torch-npu/torch_npu/_inductor/codegen/kernel_analysis.py
def select_tiling_axis(self):
    """
    Tiling principles:
    1. Load/store index expression low-dim axes must be tiling axes
    2. Reduction axes should be tiling axes
    3. Tiling axes should cover >= 80% of total numel
    """
    for axis in self.kernel.sorted_axis:
        if axis.sorted_order in self.kernel.low_dims:
            axis.is_tiling_axis = True
            self.kernel.tiling_axis.append(axis)
    
    for axis in self.kernel.sorted_axis:
        if axis.prefix == "r":  # Reduction axes
            axis.is_tiling_axis = True
            self.kernel.tiling_axis.append(axis)
```

#### 11.3.2 split_axis

`split_axis` determines how to split work across multiple AICores:

```python
def select_split_axis(self):
    """
    Split principles:
    1. Avoid reduction and low-dim axes as split axis
    2. Total split numel should exceed AICore count
    3. Split axis count should not exceed 3 (triton-ascend max)
    """
    while not meet_stop_condition():
        axis = select_one_split_axis(not_reduction=True, not_low_dims=True)
        if axis is not None:
            axis.is_split_axis = True
            self.kernel.split_axis.append(axis)
```

#### 11.3.3 directions - The Key NPU Innovation

`directions` defines the shape of each variable in the NPU tensor layout:

```python
# /root/inductor/torch-npu/torch_npu/_inductor/codegen/kernel_analysis.py
class IndexAnalysis:
    def analyze_var_direction(self, nddma=False):
        """
        Analyze how each variable contributes to the final tensor shape.
        
        For NPU, indices must be in a specific layout:
        - [None,:,None] means the variable is at position 1
        - [:,None,None] means the variable is at position 0
        """
        var_list = list(reversed(self.var_list))
        gold = list(reversed(self.gold))  # golden_var_list
        
        for i, x in enumerate(gold):
            index = var_list.index(x)
            if index == i:
                continue  # Variable already in correct position
            
            # Create direction specification
            direction = ["None"] * len(gold)
            direction[target_idx] = ":"  # Active dimension
            direction_str = f"[{','.join(direction)}]"
            
            # Create new variable with direction
            var_name = f"{x}_{index}"
            var_obj = sympy_index_symbol(var_name)
            self.var_replacements[x] = var_obj
            self.var_directions[var_obj] = direction_str
```

### 11.4 NPU Indexing Method

```python
# /root/inductor/torch-npu/torch_npu/_inductor/codegen/triton.py
def indexing(
    self,
    index: sympy.Expr,
    *,
    nddma=False,
    block_ptr=False,
    index_analyze=None,
    is_index_expr=False
) -> IndexingOptions:
    """
    NPU-specific indexing with direction analysis.
    """
    if not index_analyze:
        index_analyze = IndexAnalysis(self, index, is_index_expr=is_index_expr)
    
    index_analyze.analyze_index(nddma)
    
    # Prepare indexing with direction analysis
    index = self.prepare_indexing(index, index_analyze, is_index_expr, nddma=nddma)
    
    # Replace index variables based on direction analysis
    index = self.replace_index_vars(index, index_analyze)
    
    # Generate mask variables
    mask_vars = set()
    for var in index.free_symbols:
        if var.name.startswith("x") or var.name.startswith("y") or var.name.startswith("r"):
            mask_vars.add(f"{var.name}_mask")
    
    return IndexingOptions(index_str, mask_vars, expand_str, has_rindex, index)
```

### 11.5 Indexing Comparison

| Aspect | GPU (Triton) | NPU (Ascend) |
|--------|--------------|--------------|
| **Core abstraction** | `IterationRangesEntry` | `IterationRangesEntryNPUIndex` |
| **Index layout** | Linear (x0, x1, r0_0) | 2D with directions |
| **Tiling** | Block size (XBLOCK, YBLOCK) | `tiling_axis` + `split_axis` |
| **Mask generation** | Simple prefix-based | Direction-aware with `filter_masks` |
| **Block pointer** | `tl.make_block_ptr()` | Manual indexing with reshape/broadcast |
| **Reduction dim** | Always last | Varies based on layout |

### 11.6 Code Generation Examples

**GPU Load/Store:**
```python
# Generated GPU code
x0 = tl.program_id(0) * XBLOCK + tl.arange(0, XBLOCK)
x1 = tl.program_id(1) * YBLOCK + tl.arange(0, YBLOCK)

# Block pointer
block_ptr = tl.make_block_ptr(
    input_ptr,
    shape=(xnumel, ynumel),
    strides=(4, 1),
    offsets=(0, 0),
    block_shape=(XBLOCK, YBLOCK),
    order=(1, 0)
)
input_val = tl.load(block_ptr, boundary_check={0: xmask, 1: ymask})
```

**NPU Load/Store:**
```python
# Generated NPU code
# Split axis: x
x0 = tl.program_id(0) * XBLOCK_SUB

# Tiling axis: y
for loop_y in range(0, ynumel, YBLOCK_SUB):
    y0 = loop_y + tl.arange(0, YBLOCK_SUB)
    
    # Index with direction analysis
    x0_0 = x0  # [None,:,None]
    y0_1 = y0  # [:,None,None]
    
    # Manual indexing with direction
    index = x0_0 * 4 + y0_1
    input_val = tl.load(input_ptr + index, xmask & ymask)
    
    # Reshape and broadcast for NPU tensor ops
    input_val = input_val.reshape([XBLOCK_SUB, 1])
    input_val = input_val.broadcast_to([XBLOCK_SUB, YBLOCK_SUB])
```

### 11.7 Index Fusion and Optimization

**GPU Block Pointer Fusion:**
```python
def match_mod_div_block(index, range_tree):
    """
    Match: sN * (rindex // (d1 * d2)) + s1 * ModularIndexing(rindex, d1, d2)
    
    Creates block pointer with:
    - shape: (dN, d2, d1)
    - strides: (sN, s2, s1)
    - offsets: computed from block offsets
    """
```

**NPU Index Fusion:**
```python
def generate_statement(self):
    """Generate reshape/broadcast/permute chain"""
    statement = ""
    if self.need_reshape:
        reshape_sizes = f"[{','.join(self.reshape_sizes)}]"
        statement = f".reshape({reshape_sizes})"
    if self.need_broadcast:
        broadcast_sizes = f"[{','.join(self.broadcast_sizes)}]"
        statement = f"{statement}.broadcast_to({broadcast_sizes})"
    if self.need_permute:
        statement = f"{statement}.permute({self.permute_shape})"
    return statement
```

---

## 13. Key Architectural Differences Summary

| Aspect | GPU (CUDA) | NPU (Ascend) |
|--------|------------|--------------|
| **Code Generation** | Triton + CUDA C++ | Triton + CATLASS (Ascend C) |
| **Compiler** | Triton JIT / NVCC | Bisheng MLIR |
| **Kernel Types** | Unified Triton | SIMD, SIMT, Mixed |
| **Tiling** | Standard Triton | Explicit tiling axis |
| **Alignment** | Standard | 32-byte aligned |
| **Autotuning** | CachingAutotuner | NPUProfiler + Thread Pool |
| **GEMM Library** | CUTLASS | CATLASS |
| **Scheduling** | CUDACombinedScheduling | NPUCombinedScheduling |
| **Indexing** | Linear iteration ranges | 2D with directions |
| **Block Pointer** | `tl.make_block_ptr()` | Manual indexing + reshape/broadcast |
| **Dynamic Shapes** | SizeVarAllocator + guards | NPUShapeHandling + gears |

---

## 13. File Reference Summary

### Torch-NPU Inductor Files
- **Main Codegen**: `/root/inductor/torch-npu/torch_npu/_inductor/codegen/triton.py`
- **Scheduling**: `/root/inductor/torch-npu/torch_npu/_inductor/codegen/scheduling.py`
- **NPU Combined Scheduling**: `/root/inductor/torch-npu/torch_npu/_inductor/codegen/npu_combined_scheduling.py`
- **CATLASS Template**: `/root/inductor/torch-npu/torch_npu/_inductor/codegen/catlass/catlass_template.py`
- **Autotuning**: `/root/inductor/torch-npu/torch_npu/_inductor/npu_triton_heuristics.py`
- **Lowering**: `/root/inductor/torch-npu/torch_npu/_inductor/lowering.py`
- **Wrapper**: `/root/inductor/torch-npu/torch_npu/_inductor/codegen/wrapper.py`
- **Index Analysis**: `/root/inductor/torch-npu/torch_npu/_inductor/codegen/kernel_analysis.py`
- **Triton Utils**: `/root/inductor/torch-npu/torch_npu/_inductor/codegen/triton_utils.py`
- **Shape Handling**: `/root/inductor/torch-npu/torch_npu/_inductor/shape_handling.py`

### GPU Inductor Files
- **Main Codegen**: `/root/inductor/pytorch/torch/_inductor/codegen/triton.py`
- **SIMD Base**: `/root/inductor/pytorch/torch/_inductor/codegen/simd.py`
- **CUDA Combined Scheduling**: `/root/inductor/pytorch/torch/_inductor/codegen/cuda_combined_scheduling.py`
- **CUDA C++ Scheduling**: `/root/inductor/pytorch/torch/_inductor/codegen/cuda/cuda_cpp_scheduling.py`
- **GEMM Template**: `/root/inductor/pytorch/torch/_inductor/codegen/cuda/gemm_template.py`
- **Autotuning**: `/root/inductor/pytorch/torch/_inductor/runtime/triton_heuristics.py`
- **Wrapper**: `/root/inductor/pytorch/torch/_inductor/codegen/wrapper.py`
- **SizeVars**: `/root/inductor/pytorch/torch/_inductor/sizevars.py`
- **Graph**: `/root/inductor/pytorch/torch/_inductor/graph.py`

---

## 14. Conclusion

The torch-npu inductor backend is a sophisticated adaptation of PyTorch's inductor framework that:

1. **Maintains compatibility** with the upstream inductor IR and scheduler
2. **Adds NPU-specific code generation** through the NPUIndexTritonKernel
3. **Uses CATLASS instead of CUTLASS** for GEMM operations
4. **Implements custom tiling** with explicit axis management (`tiling_axis`, `split_axis`)
5. **Integrates with Bisheng MLIR** for NPU compilation
6. **Uses NPU profiler** for autotuning
7. **Requires 32-byte alignment** for memory access
8. **Uses direction-based indexing** for AI Core tensor operations
9. **Implements gear-based dynamic shape handling** with `NPUShapeHandling`

The architecture follows a plugin pattern, wrapping the upstream inductor compiler while providing NPU-specific implementations for scheduling, code generation, and compilation.

### Key Insights:

1. **Indexing**: The fundamental difference in indexing between GPU and NPU stems from their hardware architectures:
   - **GPU**: Uses linear iteration spaces with block pointers for efficient memory access
   - **NPU**: Requires 2D tiling with explicit dimension specifications to map PyTorch's linear memory layout to NPU's AI Core tensor operations

2. **Dynamic Shapes**: The backends use different strategies for handling dynamic shapes:
   - **GPU**: Uses `SizeVarAllocator` with deferred runtime assertions (guards) for dynamic shape conditions
   - **NPU**: Uses `NPUShapeHandling` with gear-based sizing and transform/recover hooks for shape handling

This additional complexity in NPU indexing (through `tiling_axis`, `split_axis`, and `directions`) and dynamic shape handling (through gears and transform hooks) is essential for leveraging the NPU's AI Core hardware efficiently.

---

## Appendix: Repomix Output Files

- **Torch-NPU Output**: `/root/inductor/torch-npu-inductor-output.xml` (383,706 tokens, 108 files)
- **GPU Output**: `/root/inductor/pytorch-gpu-codegen-output.xml` (369,847 tokens, 55 files)
