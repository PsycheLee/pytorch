# Dynamic Op-Dispatch Capture — Demo Design

## 目的

验证一个假设:在 NPU eager 模式下,**绕过 Python 解释器 + PyTorch dispatcher
+ codegen stub + EXEC_NPU_CMD 的 host 端准备**,直接在 C++ 一层顺序触发已经
prepared 好的 ACL lambda 序列,能否对算子下发耗时(host 部分)产生可观察的下降。

这对应这套讨论的"思路一"(在 dispatcher 层做 flat trace)在 NPU 上的 PoC,
用以判断:在 `NPUGraph` 不能用的 dynamic-shape / data-dependent 控制流场景下,
是否存在一条次优但有意义的兜底路径。

## 不在范围内

- **不**消除 ACL `aclnnXxx` 本身的 host 调用开销(每次 replay 仍要调一次)。
- **不**合并 launch(每个 op 仍是独立的 ACL 调用,等价于一次 stream submit)。
- **不**支持 trace 多次 replay。原 `EXEC_NPU_CMD_V1` 生成的 lambda 内部会
  `ReleaseConvertTypes(converted_params)`,replay 后 aclTensor pack 已释放,
  二次调用是 use-after-free。Demo 显式 single-shot,replay 后 handle 立即作废。
- **不**改 op-plugin 子模块。所有插桩集中在 torch_npu 自身的
  `csrc/framework/OpCommand.cpp`。

## 改动文件清单

```
torch_npu/csrc/framework/OpDispatchCapture.h         # 新增,公共 API
torch_npu/csrc/framework/OpDispatchCapture.cpp       # 新增,实现 + Python 绑定
torch_npu/csrc/framework/OpCommand.cpp               # 改,三个入口插桩
torch_npu/csrc/InitNpuBindings.cpp                   # 改,注册 PyMethodDef
torch_npu/npu/dynamic_capture.py                     # 新增,Python 包装
torch_npu/npu/__init__.py                            # 改,导出 API
test/test_dynamic_capture.py                         # 新增,功能 + benchmark
docs/dynamic_capture_demo_design.md                  # 本文
```

构建会自动 pick 起新的 `.cpp`,因为 `csrc/framework/CMakeLists.txt` 用的是
`FILE(GLOB ... *.cpp)`。

## 执行链路

### 现状(eager 路径)

```
Python: a.add(b)
  → PyTorch dispatcher → PrivateUse1 → autograd
  → codegen 生成的 stub (RegisterNPU.cpp)
  → op-plugin kernel (e.g. AddKernelNpuOpApi.cpp)
       ConvertTypes / GetWorkspaceSize / 申请 workspace
       构造 lambda { aclnnAdd(workspace, ws_size, executor, stream); ReleaseConvertTypes; }
  → OpCommand::RunOpApiV2(op_name, lambda)
       → 同步: 立即调用 lambda → ACL → device
       → 异步: 入 NPUQueue,worker 线程调用 lambda
```

### Capture 路径

```
torch_npu._C._npu_op_capture_start()           # 设置 thread_local g_is_capturing
[Python 跑一遍 forward]
  → ... 一切照常,直到 OpCommand::RunOpApiV2(op_name, lambda)
       OpDispatchCapture::IsCapturing() == true
         → RecordEntry(op_name, std::function 拷贝) 入 trace
         → 立即 return,不调用 lambda(关键!)
torch_npu._C._npu_op_capture_end() → handle (int64_t)
```

注意:capture 阶段算子并未实际执行,output tensor 内容是未定义的。这与
`torch.jit.trace` 不同——后者跑一遍真实 forward 顺便录 IR。我们这里是
"录单"+"按单顺序兑现"两步分开。

### Replay 路径

```
torch_npu._C._npu_op_capture_replay(handle)
  → 取出 trace
  → for entry in entries: entry.func()   # 直接进 ACL
  → 标记 trace 已 consumed,handle 失效
```

`entry.func()` 一行就触发 `aclnnXxx(workspace, ws_size, executor, stream)`,
之后 `ReleaseConvertTypes` 也在同一行内被调用——所以 trace 是单次有效。

## API

### Python

```python
import torch_npu

# 上下文管理器
with torch_npu.npu.dynamic_capture() as trace:
    out = a + b
    out = out * 2

trace.size()    # int,记录的算子数
trace.replay()  # 实际触发,返回 True/False
trace.discard() # 不执行,丢弃

# 查询
torch_npu.npu.dynamic_capture.is_capturing()  # bool
```

### C++

```cpp
namespace at_npu::native {
class OpDispatchCapture {
    static bool   IsCapturing();
    static void   StartCapture();
    static int64_t EndCapture();      // 返回 handle,0 表示空 trace
    static void   RecordEntry(const std::string&, const PROC_FUNC&);
    static bool   Replay(int64_t handle);
    static void   Discard(int64_t handle);
    static size_t TraceSize(int64_t handle);
};
}
```

## 验证用例 (`test/test_dynamic_capture.py`)

需要真实 Ascend 硬件;CPU 模拟模式下会 skip。

### 正确性测试 (`TestDynamicCaptureCorrectness`)

- `test_is_capturing_flag` — capture 进入/退出时 `is_capturing()` 状态正确。
- `test_empty_capture_produces_zero_handle` — 空 capture handle 为 0。
- `test_capture_records_ops` — 跑 add → mul → relu,验证 trace.size ≥ 3,
  replay 后 output tensor 与 eager 一致(numerical equality)。
- `test_nested_capture_raises` — 同一线程嵌套 capture 报错。
- `test_discard_releases_handle` — discard 后 size==0、replay 返回 False。

### 性能基准 (`TestDynamicCaptureBenchmark`)

工作负载:64 个 8×8 add(纯 launch-bound,host 开销占比最大的场景)。

测量两条 timeline:

1. **eager_med**:连续跑 N_OPS 个 op,sync,记 wall time(中位数)。
2. **replay_med**:先一次性 capture 50 个 trace,然后逐个 replay 并 sync。
   只对 replay 阶段计时——这就是"消除了 dispatcher/Python/codegen 之后剩下的耗时"。

输出形如:

```
[dynamic_capture benchmark] N_OPS=64 eager_med=1234.5us replay_med=812.0us speedup=1.52x
```

**判读规则**:

| 观察值 | 含义 |
|---|---|
| `replay_med < eager_med` | host 端 dispatch 开销被消除,demo 假设成立 |
| `replay_med ≈ eager_med` | host 开销不是当前瓶颈(可能 ACL/CANN 调用本身就是大头) |
| `replay_med > eager_med * 1.5` | 失败:capture 机制反而引入了开销,需要排查 |

测试只硬性 assert 第三种情况(`replay_med <= eager_med * 1.5`)失败,因为
具体的 speedup 数值取决于硬件、CANN 版本、op-plugin 状态。

### 推荐运行方式

```bash
# 同步路径(主线程下发,host 开销直接体现在 wall time)
TASK_QUEUE_ENABLE=0 python test/run_test.py -i test_dynamic_capture

# 默认异步路径作对比(主线程只 enQueue,host 开销大部分被掩盖)
TASK_QUEUE_ENABLE=1 python test/run_test.py -i test_dynamic_capture
```

两种模式对比可以反过来证明:**异步 task queue 已经吸收了多少 host 开销**。
如果 `TASK_QUEUE_ENABLE=1` 下 replay 与 eager 几乎无差,说明现有 task queue 已
经做了等价的工作;`TASK_QUEUE_ENABLE=0` 下显著差距就是 capture 机制能省的部分。

## 已知限制 / 后续工作

1. **单次 replay**。要做"capture 一次 replay N 次",必须修改 op-plugin 中
   `EXEC_NPU_CMD` 宏,把 `ReleaseConvertTypes` 延迟到 trace 销毁。这会引入
   per-trace 的 aclTensor 生命周期管理,工程量较大。
2. **不解决"地址变化"问题**。lambda 内部 `executor` 是当前 input/output
   tensor 数据指针的函数。下次跑相同的 forward 但 tensor 地址不同时
   replay 会得到错误结果——但因为本 demo 是 single-shot,这个问题不暴露。
   真正生产化需要走类似 PTACache 的 hash-and-rebuild 路径。
3. **shape 变化**。同上,本 demo 假设两次 forward 的 shape/dtype 完全一致。
   做 dynamic-shape demo 需要在 EXEC_NPU_CMD 层加 SymInt 感知。
4. **不与 NPUGraph 协作**。capture 模式下进入 `NPUGraph::capture_begin` 区
   域是未定义行为;这两套机制互斥,demo 文档应明确告知用户。
5. **task queue 异步路径**。`TASK_QUEUE_ENABLE=2` 走的是 `EXEC_NPU_CMD_V2`,
   lambda 内部还要重新 `ConvertTypesV2`/`hit_cache_v2`,replay 节省幅度会
   显著小于 V1。Demo 推荐 V1 模式或同步模式做基准测试。
6. **多 stream / 多线程**。capture 状态是 thread_local,多线程并发 capture
   互不干扰;但跨线程 replay 暂未测试,生产化前需明确所有权语义。

## 与已有机制的关系

| 机制 | 层次 | shape | replay 次数 | 节省的开销 |
|---|---|---|---|---|
| eager | 全栈 | dynamic | 不适用 | 无 |
| **本 demo** | OpCommand 层 | static(假定) | 1 次 | Python + dispatcher + codegen + EXEC_NPU_CMD 准备 |
| PTACache | EXEC_NPU_CMD 内 | static(per-op) | 多次 | ConvertTypes + GetWorkspaceSize |
| NPUGraph (`aclmdlRI`) | ACL stream 层 | static | 多次 | host 几乎全省 + per-launch 合并 |
| AOTInductor / torch.compile | FX 图层 | dynamic (SymInt) | 多次 | Python + dispatcher + 部分 host 准备 |

本 demo 占据的位置:**比 PTACache 高一层(消除整段 dispatcher/Python),
比 NPUGraph 灵活(不需要 ACL stream capture 支持的 op),但代价是单次 replay
+ 不合并 launch**。

## 验证完成的判断标准

- [ ] 编译通过(framework/CMakeLists 自动拾取新 .cpp)。
- [ ] `import torch_npu` 不报错,`torch_npu.npu.dynamic_capture` 可访问。
- [ ] `test_dynamic_capture.py` 全部正确性用例通过。
- [ ] benchmark 输出 `replay_med < eager_med` 且 speedup 数值 > 1.0(在
      `TASK_QUEUE_ENABLE=0` 下)。
- [ ] benchmark 在 `TASK_QUEUE_ENABLE=1` 下不显著退化。
