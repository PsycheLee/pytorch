# 主要进线程说明

本文档描述torch及torch\_npu组件在实际业务场景（训练/推理）中启动的进程和线程。基于CANN构建AI应用过程中CANN自身启动的进线程请参考《[CANN 环境变量参考](https://www.hiascend.com/document/detail/zh/canncommercial/850/maintenref/envvar/envref_07_0001.html)》。
本文档仅关注实际业务场景，CI、测试、编译构建等场景启动的进线程不在范围内。

## 进线程查询方式汇总

### OS级线程查询

```bash
# 查看指定进程的线程总数
ls /proc/<PID>/task/ | wc -l

# 列出所有线程名及数量（推荐，可直接看到各线程归属）
for tid in /proc/<PID>/task/*; do cat $tid/comm 2>/dev/null; done | sort | uniq -c | sort -rn

# 查看指定线程的线程名
cat /proc/<PID>/task/<TID>/comm
```

### 子进程查询

```bash
# 查看进程树（推荐，可直观看到父子关系）
pstree -p <PID>

# 查看指定进程的直接子进程
ps -ef --ppid <PID>

# 查看 torchrun 启动的所有训练子进程
pstree -p $(pgrep torchrun)
```

### Python级线程查询

```python
# 列出所有 Python 可见线程
import threading
for t in threading.enumerate():
    print(f"  {t.name} (daemon={t.daemon})")
```

> 说明：部分C++层创建的线程（如acl\_thread、AOE\_RTKB等）在Python `threading.enumerate()`中不可见，需通过`/proc/<PID>/task/<TID>/comm`查看。

### top工具查看线程

```bash
# 按线程模式查看指定进程的所有线程（按H键切换线程视图）
top -H -p <PID>
```

### npu-smi查看NPU上的进程

```bash
# 查看所有NPU上运行的进程
npu-smi info

# 查看指定设备上的进程详情
npu-smi info -t process -i 0
```

### PyTorch内置查询

```python
import torch

# 查看 intra-op 线程池大小
torch.get_num_threads()

# 查看 inter-op 线程池大小
torch.get_num_interop_threads()
```

### 线程名速查表

| OS线程名 | 归属 | 触发场景 | 生命周期 |
|--|--|--|--|
| python3 | torch | intra-op / inter-op 线程池 | 永久 |
| AtraceMonitor | CANN | import torch | 永久 |
| WatchdogMonitor | CANN | import torch | 永久 |
| PlogFlush | CANN | import torch | 永久 |
| adx\_data\_dump\_t | CANN | set\_device | 永久 |
| PlogReportRecv | CANN | set\_device | 永久 |
| TraceClientRecv | CANN | set\_device | 永久 |
| MONITOR\_0 | CANN | set\_device | 永久 |
| REPORT\_RAS | CANN | set\_device | 永久 |
| RT\_RECYCLE | CANN | set\_device | 永久 |
| acl\_thread | torch\_npu | 首次 NPU 计算 | 永久 |
| release\_thread | torch\_npu | 首次 NPU 计算 | 永久 |
| AOE\_RTKB | CANN | 首次算子编译 | 永久 |
| pt\_data\_worker | torch | DataLoader(num\_workers>0) | 随 DataLoader |
| pt\_data\_pin | torch | DataLoader(pin\_memory=True) | 随 DataLoader |
| hccl\_watchdog\_t | torch\_npu | HCCL init | 永久 |
| Hccl\_HeartBeat | torch\_npu | 首次集合通信 | 永久 |
| pt\_tcpstore\_uv | torch | 分布式 init | 永久 |
| hccp\_connect | CANN | HCCL 通信建立 | 短（连接建立后销毁） |
| HcclIntra\_0 | CANN | HCCL 节点内通信 | 永久 |
| hccp\_epoll | CANN | HCCL 通信 epoll | 永久 |
| Hccl\_TopoDetect | CANN | HCCL 超时 | 短（超时检测期间） |
| CaffeTaskThread | torch\_npu | Event 大量操作 / 集合通信 | 永久 |
| pt\_autograd\_0~7 | torch | 反向传播 / torch.compile | 永久 |
| NPUProfiler | torch\_npu | Profiling | 短（profiling 结束后回收） |
| MSVP\_\* | CANN (msprof) | Profiling | 短（profiling 结束后回收） |

---

## 主要进线程列表

**表 1**  必然启动的进线程

> 只要运行torch/torch\_npu程序即会出现，无需额外特性触发。

|进线程类型|进线程名称|归属|简介|
|--|--|--|--|
|Python主进程|python|用户/torch|用户Python脚本的主进程，承载所有PyTorch/torch\_npu运行时。|
|intra-op线程池|python3（与主线程同名）|torch|算子内部并行计算线程池（矩阵乘法、卷积等CPU后端操作），import torch时创建，可通过`torch.set_num_threads(n)`控制。torchrun场景下自动设置`OMP_NUM_THREADS=1`，线程池缩减为1。|
|CANN初始化线程|AtraceMonitor|CANN|Ascend Trace监控线程，管理ATrace数据采集生命周期。因torch\_npu通过`TORCH_DEVICE_BACKEND_AUTOLOAD`自动加载，import torch即触发CANN初始化。|
|CANN初始化线程|WatchdogMonitor|CANN|ACL Runtime看门狗线程，检测运行时异常（超时、hang），import torch时创建。|
|CANN初始化线程|PlogFlush|CANN|Plog日志异步刷盘线程，import torch时创建，可通过`ASCEND_GLOBAL_LOG_LEVEL`控制日志级别。|
|ACL Runtime线程|adx\_data\_dump\_t|CANN|调试数据dump线程，set\_device时创建。|
|ACL Runtime线程|PlogReportRecv|CANN|Plog日志上报接收线程，收集并分发各组件日志，set\_device时创建。|
|ACL Runtime线程|TraceClientRecv|CANN|Trace客户端接收线程，接收并处理设备侧trace数据，set\_device时创建。|
|ACL Runtime线程|MONITOR\_0|CANN|设备监控线程，监控设备健康状态、温度、功耗，set\_device时创建。线程名中数字对应设备编号，每个NPU一个。|
|ACL Runtime线程|REPORT\_RAS|CANN|RAS硬件可靠性事件上报线程，set\_device时创建。|
|ACL Runtime线程|RT\_RECYCLE|CANN|Runtime资源异步回收线程，set\_device时创建。|
|TaskQueue线程|acl\_thread|torch\_npu|二级流水TaskQueue的consumer线程，从host侧取task下发到NPU，每个设备一个，首次计算时创建。与环境变量`TASK_QUEUE_ENABLE`配合使用。|
|TaskQueue线程|release\_thread|torch\_npu|NPU资源异步释放线程，释放已完成的event/tensor资源，首次计算时创建。|
|算子编译线程|AOE\_RTKB|CANN|AOE Runtime Knowledge Base线程池，算子tiling策略搜索与缓存，首次算子编译时创建。|

**表 2**  条件触发的进线程

> 需使用特定API或启用特定功能才会出现。

| 功能场景 | 进线程名称 | 归属 | 简介 |
|--|--|--|--|
| DataLoader | pt\_data\_worker | torch | worker 子进程，数据预加载与预处理。`DataLoader(num_workers>0)` 时创建。 |
| DataLoader | pt\_data\_pin | torch (torch\_npu 适配) | pin\_memory 线程，锁定数据页到物理内存，加速 CPU→NPU 传输。`DataLoader(pin_memory=True)` 时创建，Python 线程名 `_pin_memory_loop`。 |
| 多卡训练 | torchrun 子进程 | torch | 每个 NPU 一个独立训练子进程。torchrun 自动设 `OMP_NUM_THREADS=1`，intra-op 线程池缩减。 |
| 多卡训练 | hccl\_watchdog\_t | torch\_npu | HCCL 通信看门狗，检测通信超时或进程挂起。`init_process_group(backend='hccl')` 时创建。 |
| 多卡训练 | Hccl\_HeartBeat | torch\_npu | HCCL 心跳监控，独立于 watchdog。首次集合通信时创建，每 rank 1 个。 |
| 多卡训练 | pt\_tcpstore\_uv | torch | TCPStore 后台通信（libuv），TCP 事件循环和进程间键值同步。分布式 init 时创建。 |
| 多卡训练 | hccp\_connect | CANN | HCCL 通信连接建立，首次集合通信时创建，连接建立后即刻销毁。 |
| 多卡训练 | HcclIntra\_0 | CANN | HCCL 节点内通信。首次集合通信时创建。 |
| 多卡训练 | hccp\_epoll | CANN | HCCL 通信 epoll 事件循环。首次集合通信时创建。 |
| 多卡训练 | Hccl\_TopoDetect | CANN | HCCL 拓扑检测线程，HCCL 通信超时期间创建，用于检测集群拓扑连接状态。短生命周期。 |
| 多卡训练 | CaffeTaskThread | torch\_npu | NPUEventManager 线程池，NPU Event 异步销毁和管理。大量 Event 操作或首次集合通信时触发。 |
| 反向传播 | pt\_autograd\_0~7 | torch | Autograd 反向传播引擎线程池。首次 `loss.backward()` 或 `torch.compile()` 时懒初始化，创建后永久驻留。 |
| torch.compile | AsyncCompile 子进程 + ThreadPoolExecutor | torch | Inductor 异步编译子进程和编译线程池，并行处理 kernel 编译。首次编译时创建，不回收。Dynamo 监控、Inductor 代码编译/缓存编译均合并在内，不产生独立子进程。 |
| torch.compile | TuningProcess | torch | Kernel 参数自动调优子进程，编译完成后不回收。 |
| 算子编译 | AOE\_RTKB | CANN | aclop 路径 TBE 算子编译复用此线程池，不启动独立 TBE 编译子进程。 |
| inter-op 线程池 | python3 | torch | 算子间并行执行线程池（懒初始化）。ONNX 导出、torch.compile 等首次触发 inter-op 并行时创建，创建后不回收。 |
| Profiling | NPUProfiler | torch\_npu | Profiler 主控线程，profiling 期间创建，结束后回收。 |
| Profiling | MSVP\_ProfTask / MSVP\_Dev\_\* / MSVP\_Upld\_\* / MSVP\_ChanPool\_0~7 等 | CANN (msprof) | msprof 数据采集线程组：设备数据采集、上传、通道管理。profiling 期间创建，结束后全部回收。 |
| Profiling | Profiling 解析子进程 | torch\_npu | profiling 结束后通过 `subprocess.run` 调用 `msprof --export` / `msprof --analyze` 解析数据。 |
| Profiling | DynamicProfilerMonitor 子进程 | torch\_npu | 动态 Profiler 后台监控，daemon 子进程（主监控 + 辅助）。设置 `DynamicProfilerUtils.CFG_CONFIG_PATH` 后启动。 |
| 异步 Checkpoint | torch DCP async\_save | torch | 分布式 checkpoint 异步保存，默认线程模式（生命周期极短）。需 `init_process_group` 同时启用 CPU 后端（`backend='cpu:gloo,npu:hccl'`）。 |
| 静默故障检测 | ASD 检测线程 | torch\_npu | daemon 线程：`_async_detect`（梯度异常检测）、`_tcp_comm_checksum_state`（分布式 checksum）。OS 级显示为 python3，需 Python `threading.enumerate()` 查看。 |
| 多进程 | torch.multiprocessing 子进程 | torch | PyTorch 多进程，每个子进程为独立 Python 进程，拥有完整 torch/CANN 线程结构。`mp.spawn()` 时创建。 |
| 图模式 | NPUGraph | torch\_npu / CANN | 图模式 capture/replay。GE 不创建独立命名线程，复用 ACL Runtime 线程。`make_graphed_callables` 会触发 `CaffeTaskThread` 和 `pt_autograd_*`，但非 GE 专属。 |
| 多设备并行 | data\_parallel worker | torch\_npu | 多设备并行推理 worker 线程（Python 名 `_worker`，OS 级 python3 无区分）。`_parallel_apply` 执行期间存在，执行完毕即 join 销毁。需 `threading.enumerate()` 高频采样捕获。 |
| 多设备并行 | DataParallelComm HCCL 通信线程 | torch\_npu | C++ 层多设备 broadcast 临时线程，操作完成即 join 销毁。 |

