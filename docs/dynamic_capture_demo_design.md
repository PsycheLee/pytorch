# Dynamic Op-Dispatch Capture — Demo Design

## 目的

验证一个假设:在 NPU eager 模式下,**绕过 Python 解释器 + PyTorch dispatcher
+ codegen stub** ——并视模式可选地绕过 EXEC_NPU_CMD 的 host 准备工作—— 是否
能对算子下发耗时(host 部分)产生可观察的下降。

这对应这套讨论的"思路一"(在 dispatcher 层做 flat trace)在 NPU 上的 PoC,
用以判断:在 `NPUGraph` 不能用的 dynamic-shape / data-dependent 控制流场景下,
是否存在一条次优但有意义的兜底路径。

## 两种 capture 模式

demo 提供 **static** 与 **dynamic** 两种模式,通过 Python 上下文管理器的
`mode` 参数选择:

| 维度 | `mode="static"`(默认) | `mode="dynamic"` |
|---|---|---|
| capture 点 | 主路径:`EXEC_NPU_CMD_STATIC_CAPTURABLE`(独立宏,sibling of dynamic 的 `EXEC_NPU_CMD_CAPTURABLE`)<br>fallback:`OpCommand::RunOpApi*`(aclop 路径) | `EXEC_NPU_CMD_CAPTURABLE` 宏 |
| 录制对象 | 主路径:可重入 exec lambda + 一次性 cleanup hook;trace 持有 workspace_tensor 强引用<br>fallback:V1 single-shot lambda 原样 | replayer thunk(按值持有原 `at::Tensor`) |
| shape 是否冻结 | 是(冻结到 `aclTensor` + executor) | 否(`CopyTypeV2` 在每次 replay 时读最新 sizes/strides/data_ptr) |
| 单 trace 可 replay 次数 | 主路径:N 次(`is_replayable_multiple_times == True`)<br>fallback:1 次(整 trace 退化) | N 次 |
| host 节省幅度 | 大(ConvertTypes + GetWorkspaceSize 都在 capture 时做完) | 中(每次 replay 都重做 host 准备,但跳过 dispatcher / Python) |
| 适用场景 | OpAPI 推理 loop 重复回放、benchmark | KV cache 滑动、PD-decode 等 in-place mutation 场景 |

## 不在范围内

- **不**消除 ACL `aclnnXxx` 本身的 host 调用开销(每次 replay 仍要调一次)。
- **不**合并 launch(每个 op 仍是独立的 ACL 调用)。
- **不**支持"换一个新 tensor 后 replay"。dynamic 模式只支持原 `at::Tensor`
  对象的 in-place mutation;`x = torch.empty(new_shape)` 这种"换张量"操作
  需要更上层(dispatcher 入口 placeholder + bind)的机制,不在 demo 范围。

## 改动文件清单

```
torch_npu/csrc/framework/OpDispatchCapture.h          # 新增,公共 API + CaptureMode 枚举
torch_npu/csrc/framework/OpDispatchCapture.cpp        # 新增,实现 + Python 绑定 + Replay 副作用补充
torch_npu/csrc/framework/OpCommand.cpp                # 改,3 个入口的 hook 改成只对 Static 触发
torch_npu/csrc/InitNpuBindings.cpp                    # 改,注册 PyMethodDef
third_party/op-plugin/op_plugin/utils/op_api_common.h # 改,加 invoke_op_api_v2_impl 模板
                                                       #     + EXEC_NPU_CMD_CAPTURABLE 宏
                                                       #     + EXEC_NPU_CMD / EXEC_NPU_NO_FORMAT_CHECK_CMD 路由
torch_npu/npu/dynamic_capture.py                      # 新增,Python 包装 + mode 参数
torch_npu/npu/__init__.py                             # 改,导出 API
test/npu/test_dynamic_capture.py                      # 新增,功能 + benchmark
docs/dynamic_capture_demo_design.md                   # 本文
```

构建会自动 pick 起新的 `.cpp`(`csrc/framework/CMakeLists.txt` 用的是
`FILE(GLOB ... *.cpp)`)。op-plugin 子模块需要单独提交。

## 执行链路

### 现状(eager 路径)

```
Python: a.add(b)
  → PyTorch dispatcher → PrivateUse1 → autograd
  → codegen 生成的 stub (RegisterNPU.cpp)
  → op-plugin kernel (e.g. AddKernelNpuOpApi.cpp)
       EXEC_NPU_CMD(aclnnAdd, self, other, alpha, result)
         → 路由:dynamic capture? V2? V1?
         → V1: ConvertTypes / GetWorkspaceSize / 申请 workspace
                构造 lambda { aclnnAdd(...); ReleaseConvertTypes; }
         → V2: 构造 lambda(内部包含上述全部工作)
  → OpCommand::RunOpApiV2(op_name, lambda)
       → 同步: 立即调 lambda → ACL → device
       → 异步: 入 NPUQueue,worker 线程调用 lambda
```

### Static capture 路径

```
torch_npu._C._npu_op_capture_start(1)             # CaptureMode::Static
[Python 跑一遍 forward]
  → ... 所有路径同 eager,直到 EXEC_NPU_CMD 宏
       OpDispatchCapture::IsCapturingStatic() == true
         → 走 EXEC_NPU_CMD_STATIC_CAPTURABLE
           → capture_static_op_v1<...>(...)
              · 取当前 stream
              · ConvertTypes / GetWorkspaceSize / 申请 workspace_tensor
              · 构造 exec lambda(持有 workspace_tensor 强引用,不 release)
              · 构造 cleanup lambda(trace 销毁时释放 converted_params)
              · OpDispatchCapture::RecordStaticEntry(op_name, exec, cleanup)
torch_npu._C._npu_op_capture_end() → handle (int64_t)

[trace.replay() 时(可重入)]
  → 取出 trace(persistent → 留池;single-shot fallback → 移出池)
  → 对每个 entry: RECORD_FUNCTION + OOM 重试 + 调用 entry.func()
  → 不消耗 trace(persistent 的话);否则一次性消耗

[trace 销毁时]
  → 遍历 entries,调用每个 cleanup hook,释放 converted_params 与 HugeMem
```

aclop 路径(不走 EXEC_NPU_CMD)的 op 仍由 `OpCommand::RunOpApi*` hook 兜底,
录入的 entry 没有 cleanup → trace 内任意一个这种 entry 都会让整 trace 退化为
single-shot。

### Dynamic capture 路径

```
torch_npu._C._npu_op_capture_start(2)             # CaptureMode::Dynamic
[Python 跑一遍 forward]
  → ... 所有路径同 eager,直到 EXEC_NPU_CMD 宏
       OpDispatchCapture::IsCapturingDynamic() == true
         → 构造 thunk:lambda 按值捕获 op 参数(at::Tensor 副本 +1 引用计数)
         → RecordReplayer(op_name, std::move(thunk)) 入 trace
         → break,**不**做 ConvertTypes / 不进 OpCommand
torch_npu._C._npu_op_capture_end() → handle

[trace.replay() 多次]
  → 对每个 thunk:
       std::apply 解开元组 → invoke_op_api_v2_impl(...)
         (内部完整重做:CopyTypesV2 / hit_cache_v2 / ConvertTypesV2 /
          GetWorkspaceSize / alloc workspace / opApiFunc / ReleaseConvertTypes)
       → 因为 CopyTypeV2 每次都从 at::Tensor 读 sizes/strides/data_ptr,
         **当前 shape / data 自动生效**
  → trace 不消耗,可继续 replay
```

## API

### Python

```python
import torch_npu

# static — 默认,single-shot,host 节省最大
with torch_npu.npu.dynamic_capture() as trace:           # mode="static"
    out = a + b
    out = out * 2
trace.replay()              # 仅一次

# dynamic — 多次 replay,响应原 tensor 的 in-place 变化
with torch_npu.npu.dynamic_capture(mode="dynamic") as trace:
    torch.add(a, b, out=out)
trace.replay()              # 多次
trace.replay()
a.fill_(3.0); trace.replay()  # out 用 a 当前的 data 重新计算

# 其他
torch_npu.npu.dynamic_capture.is_capturing()    # bool
trace.size()                                     # int
trace.mode                                       # "static" | "dynamic"
trace.is_replayable_multiple_times               # bool
trace.discard()                                  # 不执行,丢弃
```

### C++

```cpp
namespace at_npu::native {

enum class CaptureMode : int { None = 0, Static = 1, Dynamic = 2 };

class OpDispatchCapture {
    static bool        IsCapturing();          // 任意模式
    static bool        IsCapturingStatic();    // OpCommand 层 hook 用
    static bool        IsCapturingDynamic();   // EXEC_NPU_CMD 层 hook 用
    static CaptureMode CurrentMode();

    static void    StartCapture(CaptureMode mode);
    static int64_t EndCapture();               // 0 表示空 trace

    static void RecordEntry   (const std::string&, const PROC_FUNC&);  // Static
    static void RecordReplayer(const std::string&, PROC_FUNC&&);       // Dynamic

    static bool   Replay(int64_t handle);      // 按 trace 自身的 mode 自动区分
    static void   Discard(int64_t handle);
    static size_t TraceSize(int64_t handle);
};
}
```

### 新宏 (`op_api_common.h`)

两个 capture 路径互为 sibling,与 V1/V2 eager 路径完全独立:

```cpp
// === 静态 capture 路径 ===
// 在 capture 时做完所有 host 准备(ConvertTypes / GetWorkspaceSize / 申请
// workspace),录制 re-entrant exec + 一次性 cleanup。每次 replay 仅触发
// opApiFunc,host 节省最大。
template <typename... Ts>
inline void capture_static_op_v1(
    const char *aclnn_api,
    void *getWorkspaceSizeFuncAddr,
    void *opApiFuncAddr,
    Ts &...args);

#define EXEC_NPU_CMD_STATIC_CAPTURABLE(aclnn_api, ...)


// === 动态 capture 路径 ===
// V2 风格的可重入完整调用。在模板内做 CopyTypesV2 / ConvertTypesV2 /
// GetWorkspaceSize / 调用 / ReleaseConvertTypes。每次 replay 都从 at::Tensor
// 读 sizes/strides/data_ptr,原 tensor 的 in-place 变化自动传播。
template <typename... Ts>
aclError invoke_op_api_v2_impl(
    const char *aclnn_api,
    void *getWorkspaceSizeFuncAddr,
    void *opApiFuncAddr,
    Ts &...args);

#define EXEC_NPU_CMD_CAPTURABLE(aclnn_api, ...)
```

`EXEC_NPU_CMD` / `EXEC_NPU_NO_FORMAT_CHECK_CMD` 顶部加两个分支:
- `IsCapturingDynamic()` → `EXEC_NPU_CMD_CAPTURABLE`
- `IsCapturingStatic()`  → `EXEC_NPU_CMD_STATIC_CAPTURABLE`
- 否则保持原来的 V1/V2 路由(完全不动)

**关键设计取舍**:之前的版本把 static 的录制逻辑塞进 `EXEC_NPU_CMD_V1`
内部(加 capture 分支 + 跳过 hit_cache)。这次重构把它独立成 sibling 宏,
好处:
1. eager 的 V1 路径恢复成原状,完全不被 capture 逻辑污染。
2. static / dynamic 两条 capture 路径都是独立模板函数,各自能继续优化(比如
   skip SetDeterministic、特化 stream 选择、自定义 logging)而不互相牵连。
3. 行为更易推理:capture 状态判断只在 `EXEC_NPU_CMD` 顶部一次,不会和 V1
   内部的 hit_cache / GetWorkspaceSize 混杂。

## Replay 时补齐的副作用

`OpCommand::RunOpApi*` 在调用 lambda 之前/之后会做一系列 host 副作用,
capture 模式下都被跳过了。`OpDispatchCapture::Replay` 在两种模式下都
统一补回这几条(对应"OpCommand 跳过清单"里 🔴/🟡 标记的那些):

| 副作用 | 来源 | 补齐位置 |
|---|---|---|
| `getRepoStopFlag()` 异常停止检查 | `OpParamMaker.cpp:277-280` | `RunTraceEntries` 开头 |
| `SetDeterministic()` 按当前状态 | `OpParamMaker.cpp:282` | `RunTraceEntries` 开头 |
| GIL 释放(`Py_BEGIN_ALLOW_THREADS`) | `OpParamMaker.cpp:160-168` | 包住整个 entries 循环 |
| `RECORD_FUNCTION` 进 PyTorch profiler | `OpCommand.cpp:243` & `OpParamMaker.cpp:159` | 每个 entry 调用前 |
| OOM 重试循环 | `OpParamMaker.cpp:284-288` | 每个 entry 的 do-while |
| `ASCEND_LAUNCH_BLOCKING` per-op sync | `OpCommand.cpp:215` | 每个 entry 调用后 |
| `CheckBlockingEnable` 检查 | 同上 | 同上 |

未补齐的 / 故意跳过的:

- **stream 切换感知**:V1 lambda 把 `acl_stream` 按值捕获,replay 时仍跑在
  capture 时的 stream。dynamic 模式因为 thunk 在每次调用时调
  `getCurrentNPUStream`,不存在这个问题——这是 dynamic 模式相对 static 的一
  个隐性优势。要让 static 模式也支持需改 op-plugin。
- **task queue 异步入队**:capture 模式下绕过,replay 强制同步——这是
  demo 想要的行为(测真实 host 耗时)。
- **NPU sanitizer / `ProfReportMarkDataToNpuProfiler`**:故意不进,避免它们
  的开销污染 benchmark。生产化前需评估。

## Static 模式为什么是 single-shot(根因分析)

> 之前的早期分析把 single-shot 简单归因为"V1 lambda 是 stack 局部变量,
> 出 EXEC_NPU_CMD 的 do-while 作用域就析构"。这个表述**不准确**——读了
> `OpParamMaker.cpp:569 CopyFunc` 和 `NPUDefine.cpp:50` 之后,真实情况是
> enqueue 路径已经通过 `std::move` 把 lambda 整体搬到 ringbuffer,lambda
> 完全可以脱离原 stack 独立存活。本节给出修正后的精确根因。

### enqueue 路径的实际生命周期保证

异步路径 (`TASK_QUEUE_ENABLE!=0`) 下,`OpCommand::RunOpApiV2` 调用 enqueue,
最终触发 `ExecuteParasOpApi::Copy(ExecuteParasOpApiV2&)` (`NPUDefine.cpp:50`):

```cpp
this->customHandler = std::move(*(other.customHandler));   // ← 真正的 std::move
```

`std::function::operator=(std::function&&)` 把 lambda 的所有 captures
(`converted_params` 元组、`workspace_addr`、`workspace_size`、`acl_stream`、
`executor`)整体搬到 ringbuffer 槽位的内存里。原 stack 上的 `acl_call`
进入 valid-but-empty 状态,析构无副作用。**lambda 跨 stack 边界存活的问题
已经被 enqueue 机制解决**,我们的 capture trace 用同样的 `std::move` 即可
拿到独立存活的副本。

异步路径同时依赖第二个机制——**stream-aware caching allocator 的延迟
free**——为 `workspace_addr` 提供生命期保护。时序为:

| 时刻 | 主线程 | NPUCachingAllocator | worker / device |
|---|---|---|---|
| t0 | `unsafe_empty_workspace(size)` 分配 workspace_tensor | 池中减少 | — |
| t1 | lambda 捕获 `workspace_addr = ws_tensor.storage().data()` | — | — |
| t2 | enqueue:`std::move` lambda 到 ringbuffer | — | — |
| t3 | EXEC_NPU_CMD do-while 退出,workspace_tensor 析构 | 接到 free,**延迟回池**——挂当前 stream 的未完成事件 | — |
| t4 | (跑别的代码) | — | worker 调 customHandler() → 提交 aclnnXxx + ReleaseConvertTypes |
| t5 | — | stream 上 t2 之前的任务完成,事件触发 | device 完成 op |
| t6 | — | **此时 workspace 内存才回池** | — |

stream-aware allocator 把 free 推迟到"stream 上 t2 之前提交的任务全部完成"。
lambda 第一次执行(t4 submit + t5 完成)给 workspace 提供了**单次**生命期保
护——这是异步路径能正确工作的根本原因。

### Single-shot 的真实两个根因

把 lambda 从 ringbuffer 改成放进 trace、试图多次 replay,会撞到两个仍然存在
的限制:

| # | 根因 | 现象 | 来源 |
|---|---|---|---|
| ① | lambda 末尾的 `ReleaseConvertTypes(converted_params)` | 第一次执行就 release;第二次执行 `opApiFunc(.., executor, ..)` 时 executor 内部仍引用已释放的 aclTensor → use-after-free | EXEC_NPU_CMD_V1 宏的 lambda 设计 |
| ② | `workspace_tensor` 的生命期保护**只够用一次** | trace 第一次 replay 触发的 stream 完成事件把"保护伞"用掉,allocator 把 workspace 内存回池;第二次 replay 时 `workspace_addr` 可能已经踩到别人的 tensor 数据 | EXEC_NPU_CMD_V1 宏的 lambda 不持有 `workspace_tensor`,只持有裸 `void* workspace_addr` |

注意根因 ② 在**同步路径**和**异步路径**下表现略有不同但本质一致:同步路径下
lambda 在 do-while 内执行完就析构,workspace_tensor 立刻析构(没有 stream
完成事件挂着);异步路径下 workspace 受单次 stream 完成事件保护——但都是
"第二次 replay 不再有保护"。

我们当前 demo 的 static 模式 Replay() 在主线程同步调用 entry.func(),无论
原本是哪条路径,**都会触发** stream 完成事件→保护伞收回→再 replay 不安全。

## Static 多次 replay(已实现)

按上面的根因分析,让 static 模式支持多次 replay 必须改 op-plugin 的
`EXEC_NPU_CMD_V1`。**这个扩展已经合入**(实施阶段 6)。两条修复一一对应两
个根因:

| 修复 | 解决根因 | 实现 |
|---|---|---|
| A | ① | capture 模式下,**lambda 不调 `ReleaseConvertTypes`**;trace 多带一个 cleanup hook,trace 析构时统一调 `ReleaseConvertTypes` |
| B | ② | capture 模式下,**lambda 按值捕获 `workspace_tensor`**(`at::Tensor` 引用计数 +1)。trace 持有 lambda 期间 workspace_tensor 不析构 → allocator 不会接到 free → 既不架"保护伞"也无所谓"撤伞",内存就一直归这个 tensor 所有 |

修复 B 利用的正是 caching allocator 的语义:**只要还有 `at::Tensor` 引用,
这块 storage 永不进 free 通道**;`workspace_addr` 在 trace 整个生命期内安全。

### 实现骨架

独立 sibling 宏 — `EXEC_NPU_CMD_V1` 和 `EXEC_NPU_NO_FORMAT_CHECK_CMD_V1`
的 eager 实现保持原样不动:

```cpp
// op_api_common.h
template <typename... Ts>
inline void capture_static_op_v1(const char *aclnn_api,
                                  void *getWorkspaceSizeFuncAddr,
                                  void *opApiFuncAddr,
                                  Ts &...args)
{
    /* ... ConvertTypes / GetWorkspaceSize / 申请 workspace_tensor ... */

    // 可重入 exec — 持有 workspace_tensor,不 release converted_params
    auto exec = [converted_params, workspace_tensor /* ← 关键 */,
                 workspace_addr, workspace_size, acl_stream, executor,
                 opApiFuncAddr]() -> int {
        OpApiFunc fn = reinterpret_cast<OpApiFunc>(opApiFuncAddr);
        return fn(workspace_addr, workspace_size, executor, acl_stream);
    };
    // 一次性 cleanup — trace 销毁时调用
    auto cleanup = [converted_params, unInitMemFunc]() {
        ReleaseConvertTypes(converted_params);
        if (auto f = reinterpret_cast<ReleaseHugeMem>(releaseMemAddr)) f(nullptr, false);
        if (unInitMemFunc) unInitMemFunc(nullptr, false);
    };
    OpDispatchCapture::RecordStaticEntry(aclnn_api, std::move(exec), std::move(cleanup));
}

#define EXEC_NPU_CMD_STATIC_CAPTURABLE(aclnn_api, ...)                              \
    do {                                                                              \
        static const auto getWorkspaceSizeFuncAddr_st = GetOpApiFuncAddr(             \
            #aclnn_api "GetWorkspaceSize");                                           \
        static const auto opApiFuncAddr_st = GetOpApiFuncAddr(#aclnn_api);            \
        TORCH_CHECK(...);                                                             \
        capture_static_op_v1(#aclnn_api,                                              \
                              getWorkspaceSizeFuncAddr_st,                             \
                              opApiFuncAddr_st,                                        \
                              __VA_ARGS__);                                            \
    } while (false)

// EXEC_NPU_CMD 顶部分发:
#define EXEC_NPU_CMD(aclnn_api, ...) do { \
    if (C10_UNLIKELY(IsCapturingDynamic())) { EXEC_NPU_CMD_CAPTURABLE(...); break; } \
    if (C10_UNLIKELY(IsCapturingStatic()))  { EXEC_NPU_CMD_STATIC_CAPTURABLE(...); break; } \
    /* 原 V1/V2 路由 */                                                                \
} while (false)
```

`OpDispatchCapture` 侧需要的扩展:

```cpp
struct OpTraceEntry {
    std::string           op_name;
    PROC_FUNC             func;     // 可重入
    std::function<void()> cleanup;  // trace 析构时调用,可空(aclop fallback)
};

struct OpTrace {
    CaptureMode mode;
    std::vector<OpTraceEntry> entries;
    ~OpTrace() {                    // 析构时统一 cleanup
        for (auto& e : entries) if (e.cleanup) e.cleanup();
    }
};

class OpDispatchCapture {
    // 新增 — 同时录 exec 和 cleanup
    static void RecordStaticEntry(const std::string&, PROC_FUNC&&,
                                   std::function<void()>&&);
    // 现有 — single-shot 兜底(OpCommand 层 hook 捕获 aclop 路径)
    static void RecordEntry(const std::string&, const PROC_FUNC&);
};
```

### 限制

1. **trace 持有 workspace 内存的强引用**——多个 trace 同时存在时 workspace
   不复用,memory pool 压力上升。生产化前需文档明确告知。
2. **shape 仍完全冻结**——这是 static 的 by-design,要响应变化用 dynamic。
3. **混合 OpAPI + aclop 时退化**——trace 里若有 op 走 OpCommand 层 hook
   (没经过 EXEC_NPU_CMD),整个 trace 退化为 single-shot;动态查询接口
   `is_replayable_multiple_times` 如实返回 False。
4. **executor 跨 replay 复用的 ACL 内部语义需要真机验证**。`hit_cache_v2`
   命中时会复用同一个 executor 多次,所以 ACL 语义上**应当**支持;但需要
   在 ~800 个 op 的实际负载下确认没有 op 内部 mutable state 导致跨调用问题。
   这条进入"真机验证 checklist"。

## 验证用例 (`test/npu/test_dynamic_capture.py`)

需要真实 Ascend 硬件;CPU 模拟模式下会 skip(`@SupportedDevices` 装饰器)。

所有用例默认采用 functional 风格(`out = a + b`)以贴近 PyTorch 用户的常用
写法。多 op 测试给所有中间结果起 Python 名字以保证 storage 活着;benchmark
用 in-place 链 (`buf.add_(b)`) 避开 functional 链在 static 模式下的 storage
生命期陷阱(详见前面"已知限制 #3")。

### `TestDynamicCaptureStatic`

- `test_is_capturing_flag` — 进入/退出时状态正确。
- `test_empty_capture_produces_zero_handle` — 空 capture 返回 handle == 0。
- `test_capture_records_ops` — `c = a + b; d = c * 2; e = torch.relu(d)`,
  trace.size ≥ 3,replay 后 `e` 与 eager 数值一致。
- `test_persistent_replay_multiple_times` — **OpAPI-only 的 trace 必须
  `is_replayable_multiple_times == True`,连续 5 次 replay 必须都成功**且每次
  结果正确。这是 static-persistent 模式的核心验证。
- `test_in_place_input_data_propagates_through_storage` — 文档化 static 的
  by-design 行为:即使 trace 可重入,shape/strides 仍冻结;但 data 通过
  storage 共享,in-place `fill_` 等数据写入**会**反映到 replay 结果中
  (因为 captured aclTensor 持有的是 storage 指针,storage 数据被改了)。
- `test_nested_capture_raises` — 同线程嵌套 capture 抛 RuntimeError。
- `test_discard_releases_handle` — discard 后 size==0、replay 返回 False。
- `test_unknown_mode_raises` — 非法 mode 字符串抛 ValueError。

### `TestDynamicCaptureDynamic`

- `test_basic_replay` — dynamic capture 一次,replay 一次,数值正确。
- `test_replay_multiple_times_same_inputs` — **同一 trace 连续 replay 5 次必
  须都成功**且每次结果正确(对 static 不可能)。
- `test_input_data_mutation_propagates` — 在 replay 之间 `a.fill_(3.0)` /
  `b.fill_(4.0)`,replay 必须用新值算出新结果(证明 CopyTypeV2 真的每次都
  读最新 data_ptr)。
- `test_in_place_resize_propagates` — 在 replay 之间 `a.resize_(16,16)` 等,
  replay 用新 shape 算(同步 resize input + output)。证明 CopyTypeV2 真的
  每次都读最新 sizes。
- `test_chain_of_ops_replay` — 多 op chain,反复 replay 数值正确。

### `TestDynamicCaptureBenchmark`

工作负载:64 个 8×8 add(纯 launch-bound,host 占比最大)。

输出:

```
[dynamic_capture benchmark] n_ops=64
  eager_med=Xus  static_med=Yus  dynamic_med=Zus
  static_speedup=A.AAx  dynamic_speedup=B.BBx
```

- `static_speedup` 应显著 > 1(static replay 跳过最多 host 工作)。
- `dynamic_speedup` 应 ≥ 1 但小于 static(thunk 内重做 ConvertTypes/
  GetWorkspaceSize)。
- 硬性 assert 仅对显著退化报错(static 不超过 eager × 1.5,dynamic 不超过
  eager × 1.8)。

### 推荐运行方式

```bash
# 同步路径(host 开销直接体现在 wall time)— static 模式下差距最明显
TASK_QUEUE_ENABLE=0 python test/run_test.py -i test_dynamic_capture

# 默认异步路径(主线程只 enQueue,host 开销大部分被 worker 吸收)
TASK_QUEUE_ENABLE=1 python test/run_test.py -i test_dynamic_capture
```

## 已知限制 / 后续工作

1. **dynamic 模式只支持 in-place mutation**。"换一个新 tensor 后 replay"不
   支持(原 thunk 持有的是旧 tensor 的副本)。要支持需在 dispatcher 入口
   做 placeholder + bind,等价于一个简化版 LazyTensor。
2. **输出 tensor shape 由用户保证**。aclnn op 通常不分配 output,而是写入
   caller 提供的 tensor;dynamic 模式 resize input 时也要 resize output。
3. **trace 与 tensor 生命期的两套模型,容易踩坑**。
   - **dynamic 模式**:trace 通过 thunk 内的 `std::tuple` 按值持有原
     `at::Tensor` (refcount +1)。trace 不释放 → tensor 的 storage 永不释放。
     生产化需要文档明确告知 + 提供显式 unbind。
   - **static 模式**:trace 通过 lambda 持有 `aclTensor*`(裸指针)+
     `workspace_tensor`(at::Tensor)。**input/output 的 `at::Tensor` 不被持
     有**——caller 必须自己保证 storage 在 trace 整个生命期内活着,否则
     `aclTensor` 的 `data_ptr` 会指向已被 NPUCachingAllocator 回收的内存,
     replay 时静默写脏数据。
   - **静默错误**的具体场景:functional 链 `x = x + b`(每次重赋值丢
     intermediate 的 Python 引用)在 static 模式下不安全。安全的写法:
     a) 给所有 intermediate 起 Python 名字;b) 用 caller 提供的 buffer 做
     in-place 操作。test_dynamic_capture.py 顶部对此有详细说明。
4. **与 NPUGraph 互斥**。capture 区域内进 `NPUGraph::capture_begin` 是
   未定义行为。
5. **静态 trace 的 stream 冻结问题**。V1 lambda 内的 `acl_stream` 是 capture
   时的;capture 后用户 `with torch.npu.stream(other):` 然后 replay,replay
   仍跑原 stream。dynamic 模式无此问题(thunk 内每次重取 stream)。
   要让 static 模式也能感知 stream 切换,必须随"Static 多次 replay"扩展
   一起改 op-plugin——见前面的"可选扩展:Static 多次 replay"章节,把
   `acl_stream` 从 lambda 捕获列表中移出,exec 内现取即可。
6. **task queue v2 模式下的开销节省较小**。若 `TASK_QUEUE_ENABLE=2`,默认
   走 V2 路径,主线程只入队,host 工作已经在 worker 线程做。dynamic capture
   绕过 task queue,replay 在主线程同步做完——比 V2 异步路径**慢**(主线
   程占用)但**省了 worker 线程**。需要按场景判断哪个更合适。
7. **编译期开销**。`invoke_op_api_v2_impl<...>` 每个 op 一份模板实例化,
   ~800 op × 几百行,编译时间会上升;若过分可改为类型擦除版本。

## 与已有机制的关系

| 方案 | dispatcher 开销 | host 端 op 准备 | per-launch driver | dynamic shape | 多次 replay |
|---|---|---|---|---|---|
| eager | 全付 | 全付 | 全付 | ✅ | n/a |
| **demo static**(纯 OpAPI,默认) | 几乎 0 | **几乎 0**(已 prepare 完) | 全付 | ❌ | ✅(persistent) |
| **demo static**(含 aclop 兜底) | 几乎 0 | **几乎 0** | 全付 | ❌ | ❌(整 trace 退化) |
| **demo dynamic** | 几乎 0 | 全付 | 全付 | ✅(in-place) | ✅ |
| PTACache(EXEC_NPU_CMD 内) | 全付 | 命中时 ~0 | 全付 | per-shape cache | n/a |
| NPUGraph (`aclmdlRI`) | 几乎 0 | 几乎 0 | 合并为 1 次 | ❌(按 shape 分桶) | ✅ |
| AOTInductor / torch.compile | 几乎 0 | 部分 | 全付 | ✅(SymInt) | ✅ |

demo 在表里占两格(已实现)+ 一格(规划):
- **static**:与 NPUGraph 同档的 host 节省,但 launch 仍是 N 次 → 适合纯
  benchmark 或一次性回放;single-shot 限制让它不适合做生产化推理 loop。
- **dynamic**:host 节省比 static 小,但能跟着原 tensor 的 in-place 变化跑
  → 填补"NPUGraph 不能用 + 想跳过 dispatcher" 这个空白格。
- **static-persistent**(规划中):合并 static 的 host 节省 + dynamic 的多
  次 replay。real-world 推理 loop 重复跑相同 forward 时,这是 demo 路径的
  性能上限——比 dynamic 更省 host(免 ConvertTypes/GetWorkspaceSize 重做),
  比 NPUGraph 更兼容(不需要 `aclmdlRI` 支持的算子集)。需要改 op-plugin
  让 lambda 持有 `workspace_tensor` + 把 `ReleaseConvertTypes` 移到 cleanup
  hook,具体方案见前文"可选扩展:Static 多次 replay"。

## 实施分阶段建议

| 阶段 | 内容 | 触及 op-plugin | 风险 | 状态 |
|---|---|---|---|---|
| 1 | OpDispatchCapture 升级 + Replay 副作用补齐 | 否 | 低 | ✅ 已合并 |
| 2 | Python `mode` 参数 + Static 模式测试不退化 | 否 | 低 | ✅ 已合并 |
| 3 | op-plugin 加 `invoke_op_api_v2_impl` + `EXEC_NPU_CMD_CAPTURABLE` + 路由 | **是** | 中(影响所有 OpAPI 算子的编译) | ✅ 已合并 |
| 4 | Dynamic 模式测试 + benchmark 三路对比 | 否 | 低 | ✅ 已合并 |
| 5 | 文档(本文) | 否 | 低 | ✅ 已合并 |
| 6 | **static-persistent**:op-plugin 加独立 sibling 宏 `EXEC_NPU_CMD_STATIC_CAPTURABLE` + `capture_static_op_v1<...>` 模板(lambda 持有 workspace_tensor + 不调 ReleaseConvertTypes);EXEC_NPU_CMD / EXEC_NPU_NO_FORMAT_CHECK_CMD 在 static 模式下走新宏(V1 / V2 eager 路径完全不动);OpDispatchCapture 加 cleanup hook + `IsPersistent` API + OpTrace 析构时统一 cleanup;Replay 按 trace 是否 persistent 区分 single-shot / 可重入 | **是** | 中(executor 跨调用复用需真机验证 — 但 PTACache 命中路径已验证过) | ✅ 已合并 |

## 验证完成的判断标准

- [ ] 编译通过(framework/CMakeLists 自动拾取新 .cpp;op_api_common.h 改动
      不破坏 op-plugin 编译)。
- [ ] `import torch_npu` 不报错,`torch_npu.npu.dynamic_capture` 可访问。
- [ ] `TestDynamicCaptureStatic` 全部通过。
- [ ] `TestDynamicCaptureDynamic` 全部通过——尤其 `test_input_data_mutation_propagates`
      和 `test_in_place_resize_propagates`(证明 dynamic 模式真的对 in-place
      mutation 起反应)。
- [ ] benchmark 输出 `static_speedup > 1.0` 且 `dynamic_speedup` 不显著退化
      (在 `TASK_QUEUE_ENABLE=0` 下)。
- [ ] benchmark 在 `TASK_QUEUE_ENABLE=1` 下不显著退化。
