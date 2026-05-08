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
| capture 点 | `OpCommand::RunOpApi*` | `EXEC_NPU_CMD` 宏内,`ConvertTypes` 之前 |
| 录制对象 | V1 lambda(已 prepared 完毕) | replayer thunk(按值持有原 `at::Tensor`) |
| shape 是否冻结 | 是(冻结到 `aclTensor` + executor) | 否(`CopyTypeV2` 在每次 replay 时读最新 sizes/strides/data_ptr) |
| 单 trace 可 replay 次数 | 1 次(lambda 末尾 `ReleaseConvertTypes`) | N 次 |
| host 节省幅度 | 大(ConvertTypes + GetWorkspaceSize 都在 capture 时做完) | 中(每次 replay 都重做 host 准备,但跳过 dispatcher / Python) |
| 适用场景 | benchmark,验证 dispatcher 开销有多大 | KV cache 滑动、PD-decode 等 in-place mutation 场景 |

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
  → ... 所有路径同 eager,直到 OpCommand::RunOpApiV2(op_name, lambda)
       OpDispatchCapture::IsCapturingStatic() == true
         → RecordEntry(op_name, std::function<int()> 拷贝) 入 trace
         → return,**不**调用 lambda
torch_npu._C._npu_op_capture_end() → handle (int64_t)

[trace.replay() 时]
  → 取出 trace
  → 对每个 entry: RECORD_FUNCTION + OOM 重试 + 调用 entry.func()
  → trace 标记为 consumed
```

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

```cpp
// 在 dynamic capture 模式下:录制 thunk;否则不应被调用。
#define EXEC_NPU_CMD_CAPTURABLE(aclnn_api, ...)

// V2 风格的可重入完整调用。在模板内做 CopyTypesV2 / ConvertTypesV2 /
// GetWorkspaceSize / 调用 / ReleaseConvertTypes。每次调用都从 at::Tensor
// 读 sizes/strides/data_ptr,所以原 tensor 的 in-place 变化自动传播。
template <typename... Ts>
aclError invoke_op_api_v2_impl(
    const char *aclnn_api,
    void *getWorkspaceSizeFuncAddr,
    void *opApiFuncAddr,
    Ts &...args);
```

`EXEC_NPU_CMD` / `EXEC_NPU_NO_FORMAT_CHECK_CMD` 顶部加了一个分支:dynamic capture 模式下走 capturable 路径,否则保持原来的 V1/V2 路由。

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

## 验证用例 (`test/npu/test_dynamic_capture.py`)

需要真实 Ascend 硬件;CPU 模拟模式下会 skip(`@SupportedDevices` 装饰器)。

### `TestDynamicCaptureStatic`

- `test_is_capturing_flag` — 进入/退出时状态正确。
- `test_empty_capture_produces_zero_handle` — 空 capture 返回 handle == 0。
- `test_capture_records_ops` — add → mul → relu,trace.size ≥ 3,replay 后
  output 与 eager 数值一致;**第二次 replay 必须返回 False**(single-shot)。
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
3. **trace 持有所有 capture 时 tensor 的强引用**。trace 不释放 → 这些
   tensor 的 storage 永不释放。生产化需要文档明确告知 + 提供显式 unbind。
4. **与 NPUGraph 互斥**。capture 区域内进 `NPUGraph::capture_begin` 是
   未定义行为。
5. **静态 trace 的 stream 冻结问题**。V1 lambda 内的 `acl_stream` 是 capture
   时的;capture 后用户 `with torch.npu.stream(other):` 然后 replay,replay
   仍跑原 stream。dynamic 模式无此问题(thunk 内每次重取 stream)。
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
| **demo static** | 几乎 0 | **几乎 0**(已 prepare 完) | 全付 | ❌ | ❌ |
| **demo dynamic** | 几乎 0 | 全付 | 全付 | ✅(in-place) | ✅ |
| PTACache(EXEC_NPU_CMD 内) | 全付 | 命中时 ~0 | 全付 | per-shape cache | n/a |
| NPUGraph (`aclmdlRI`) | 几乎 0 | 几乎 0 | 合并为 1 次 | ❌(按 shape 分桶) | ✅ |
| AOTInductor / torch.compile | 几乎 0 | 部分 | 全付 | ✅(SymInt) | ✅ |

demo 在表里占两格:
- **static**:与 NPUGraph 同档的 host 节省,但 launch 仍是 N 次 → 适合纯
  benchmark 或 NPUGraph 不可用的"shape 完全静态"场景。
- **dynamic**:host 节省比 static 小,但能跟着原 tensor 的 in-place 变化跑
  → 填补"NPUGraph 不能用 + 想跳过 dispatcher" 这个空白格。

## 实施分阶段建议(已合并完成)

| 阶段 | 内容 | 触及 op-plugin | 风险 |
|---|---|---|---|
| 1 | OpDispatchCapture 升级 + Replay 副作用补齐 | 否 | 低 |
| 2 | Python `mode` 参数 + Static 模式测试不退化 | 否 | 低 |
| 3 | op-plugin 加 `invoke_op_api_v2_impl` + `EXEC_NPU_CMD_CAPTURABLE` + 路由 | **是** | 中(影响所有 OpAPI 算子的编译) |
| 4 | Dynamic 模式测试 + benchmark 三路对比 | 否 | 低 |
| 5 | 文档(本文) | 否 | 低 |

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
