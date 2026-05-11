# 主要进线程说明

本手册描述torch及torch\_npu组件在实际业务场景（训练/推理）中启动的进程和线程。基于CANN构建AI应用过程中CANN自身启动的进线程请参考《[CANN 环境变量参考](https://www.hiascend.com/document/detail/zh/canncommercial/850/maintenref/envvar/envref_07_0001.html)》。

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

|OS线程名|归属|场景|生命周期|
|--|--|--|--|
|python3|torch|intra-op/inter-op线程池|永久|
|AtraceMonitor|CANN|import torch|永久|
|WatchdogMonitor|CANN|import torch|永久|
|PlogFlush|CANN|import torch|永久|
|adx\_data\_dump\_t|CANN|set\_device|永久|
|PlogReportRecv|CANN|set\_device|永久|
|TraceClientRecv|CANN|set\_device|永久|
|MONITOR\_0|CANN|set\_device|永久|
|REPORT\_RAS|CANN|set\_device|永久|
|RT\_RECYCLE|CANN|set\_device|永久|
|acl\_thread|torch\_npu|首次计算|永久|
|release\_thread|torch\_npu|首次计算|永久|
|AOE\_RTKB|CANN|首次算子编译|永久|
|pt\_data\_worker|torch|DataLoader|随DataLoader|
|pt\_data\_pin|torch|DataLoader pin\_memory|随DataLoader|
|hccl\_watchdog\_t|torch\_npu|HCCL init|永久|
|pt\_tcpstore\_uv|torch|分布式init|永久|
|hccp\_connect|CANN|HCCL通信建立|短生命周期|
|CaffeTaskThread|torch\_npu|Event管理/集合通信|永久|
|pt\_autograd\_0~7|torch|torch.compile/反向传播|永久|
|NPUProfiler|torch\_npu|Profiling|短生命周期|
|MSVP\_\*|CANN (msprof)|Profiling|短生命周期|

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

|进线程类型|进线程名称|归属|简介|
|--|--|--|--|
|DataLoader|pt\_data\_worker|torch|DataLoader worker子进程，用于数据预加载与预处理，实现数据加载并行化。使用`DataLoader(num_workers>0)`时创建。|
|DataLoader|pt\_data\_pin|torch（torch\_npu有扩展适配）|pin\_memory线程，将数据页锁定到物理内存，加速CPU到NPU数据传输。使用`DataLoader(pin_memory=True)`时创建，Python线程名为`_pin_memory_loop`。|
|多卡训练|torchrun子进程|torch|Elastic多进程管理，每个NPU对应一个独立训练子进程。torchrun自动设置`OMP_NUM_THREADS=1`，每个rank的intra-op线程池缩减为1。|
|多卡训练|hccl\_watchdog\_t|torch\_npu|HCCL通信看门狗和心跳监控线程，检测通信超时或进程挂起。`init_process_group(backend='hccl')`时创建，可通过`TORCH_HCCL_ENABLE_MONITORING=1`启用增强监控。|
|多卡训练|pt\_tcpstore\_uv|torch|TCPStore后台通信线程（基于libuv），负责TCP事件循环和进程间键值同步。分布式训练初始化时创建。|
|多卡训练|hccp\_connect|CANN|HCCL通信连接建立线程，首次集合通信时创建，连接建立后即销毁（短生命周期）。|
|多卡训练|CaffeTaskThread|torch\_npu|NPUEventManager线程池，负责NPU Event异步销毁和管理。首次集合通信或大量Event操作时创建。|
|多卡训练|HCCL GIL检查/Traceback Dump|torch\_npu|GIL状态检查线程和Python traceback转储线程，仅在HCCL通信异常/超时时创建，正常通信路径不触发。|
|反向传播|pt\_autograd\_0~7|torch|Autograd反向传播引擎线程池（固定8个线程），首次执行`loss.backward()`或`torch.compile()`时懒初始化创建，创建后永久驻留。|
|torch.compile编译|AsyncCompile子进程 + ThreadPoolExecutor|torch|Inductor异步编译子进程和编译线程池，并行处理多个kernel编译任务。`torch.compile()`首次编译时创建，编译完成后不回收。|
|torch.compile编译|TuningProcess|torch|Inductor kernel参数自动调优子进程，在独立子进程中运行benchmark寻找最优配置。`torch.compile(mode='max-autotune')`时创建，编译完成后不回收。|
|torch.compile编译|inter-op线程池（python3）|torch|算子间并行执行线程池（懒初始化），首次触发inter-op并行执行时创建（torch.compile、ONNX导出等均可触发），可通过`torch.set_num_interop_threads(n)`控制，创建后不回收。|
|aclop路径TBE编译|AOE\_RTKB（复用）|CANN|aclop路径算子编译复用AOE\_RTKB线程池完成，**不启动独立TBE编译子进程**。|
|Profiling|NPUProfiler|torch\_npu|NPU Profiler主控线程，profiling期间创建，结束后回收（短生命周期）。|
|Profiling|MSVP系列（MSVP\_ProfTask、MSVP\_Dev\_\*、MSVP\_Upld\_\*、MSVP\_ChanPool\_0~7等）|CANN (msprof)|msprof性能数据采集线程组，包括设备数据采集、数据上传、通道管理等，profiling期间创建，结束后全部回收（短生命周期）。|
|Profiling|Profiling解析子进程|torch\_npu|Profiling数据解析和导出子进程，profiling结束后的数据解析阶段创建（短生命周期）。|
|Profiling|DynamicProfilerMonitor|torch\_npu|动态Profiler后台监控daemon子进程，按配置自动触发profiling采集。启用动态Profiler功能（配置`PROF_CONFIG_PATH`）时创建。|
|异步Checkpoint|torch\_npu save\_async|torch\_npu|异步checkpoint保存，调用`torch_npu.utils.serialization.save_async()`时触发，实测未观测到常驻线程。|
|异步Checkpoint|torch DCP async\_save|torch|分布式checkpoint异步保存，调用`torch.distributed.checkpoint.async_save()`时触发，默认线程模式，线程生命周期极短。需`init_process_group`时同时启用CPU后端（如`backend='cpu:gloo,npu:hccl'`）。|
|特征值检测|ASD检测线程（\_async\_detect、\_tcp\_comm\_checksum\_state）|torch\_npu|静默故障检测daemon线程：(1)异步检测梯度范数异常；(2)TCP通信分布式checksum状态。启用ASD功能（`NPU_ASD_ENABLE`或`NPU_ASD_CONFIG`）时创建，OS级显示为python3，需通过Python `threading.enumerate()`查看。|
|多进程|torch.multiprocessing子进程|torch|PyTorch多进程启动，每个子进程是完全独立的Python进程，拥有完整的torch/CANN线程结构。调用`torch.multiprocessing.spawn()`时创建。|
|ONNX导出|inter-op线程池（python3）|torch|ONNX导出触发inter-op线程池懒初始化，当前版本不使用隔离子进程。调用`torch.onnx.export()`时触发，创建后不回收。|
|图模式|NPUGraph|torch\_npu/CANN|图模式编译，实测最小NPUGraph capture/replay场景下线程增量为0。capture必须在非默认stream上执行。|
|多设备并行|data\_parallel worker|torch\_npu|多设备并行推理worker线程，调用`data_parallel_with_stream()`时创建（短生命周期）。|
|多设备并行|DataParallelComm HCCL通信线程|torch\_npu|C++层多设备broadcast通信时为每个设备创建的临时线程（`DataParallelComm.cpp`），操作完成即join销毁（短生命周期）。|
