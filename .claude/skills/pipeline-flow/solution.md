# DT 阶段流水线执行效率优化方案

> **分析基础**：Step1（日志量化现状）+ Step2（用例占卡规则）+ Step3（调度与执行逻辑分析）  
> **当前瓶颈**：DT 阶段总耗时 ~57 分钟（ARM A2 最慢节点）  
> **优化目标**：减少 50% 以上（目标 ≤28.5 分钟）

---

## 一、现状数字总结

### 1.1 各子任务耗时基线

| 子任务 | 容器数 | 最慢容器 | 非测试开销 | 测试执行（最慢容器） | 测试总工作量 |
|--------|--------|---------|-----------|-------------------|------------|
| Inductor | 4 | 31 min (Part_04) | ~6.1 min | ~24.9 min | ~67.6 min |
| ARM A2 | 3 | 57 min (Part_01) | ~11.4 min | ~45.6 min | ~69.8 min |
| **DT 总计** | — | **57 min** | — | — | — |

> DT 总耗时 = max(Inductor 最慢, ARM A2 最慢) = 57 min（两组并行，取最慢值）

### 1.2 ARM A2 非测试开销拆解（每容器）

| 环节 | 耗时 |
|------|------|
| Git clone + PR merge + submodule init | ~60 s |
| CI 工具仓库 clone | ~5 s |
| OBS 下载 triton-ascend（189 MB） | ~300 s（5 min） |
| OBS 下载 torch + torch_npu | ~90 s |
| pip install 全量依赖 | ~90 s |
| OBS sync 测试 fixture | ~20 s |
| 环境适配脚本 | ~120 s（2 min） |
| **合计** | **~685 s（11.4 min）** |

### 1.3 Inductor 非测试开销拆解（每容器）

| 环节 | 耗时 |
|------|------|
| Git clone + merge | ~8 s |
| CI 工具仓库 clone | ~14 s |
| 代码 diff 分析 | ~8 s |
| OBS 下载预构建包（~240 MB） | ~240 s（4 min） |
| pip install 全量依赖 | ~90 s（1.5 min） |
| 测试文件选择 | ~6 s |
| **合计** | **~366 s（6.1 min）** |

### 1.4 核心问题识别

1. **极度负载不均衡**：ARM A2 Part_01（57 min）vs Part_02（23 min），比值 2.47:1
   - 根因：`test_utils.py`（`utils` 目录映射到 `test/test_utils.py`）按字典序被分到 rank=1 容器，该文件极慢
   - 现有分配算法是**文件名字典序轮询（Round-Robin）**，完全不考虑执行耗时

2. **每次重建运行环境**：每个容器每次都从零下载并安装所有包（总计 ~500 MB），ARM A2 浪费 8 min，Inductor 浪费 5.5 min

3. **用例粒度粗（文件级）导致负载均衡上限受限**：单个慢文件无法被拆分到多容器，即使有更好的分配算法也无法突破慢文件本身的执行时间瓶颈

4. **单卡容器低效调度多卡用例**：调度层不感知卡数，多卡用例文件被分配到单卡容器后，逐条 SKIP，浪费了文件加载和 skip 检测的时间

5. **0 卡（CPU）用例串行执行**：9 个无需 NPU 硬件的文件（test/npu/test_sanitizer.py 等）占用容器时段，与 NPU 资源完全解耦却不并行

---

## 二、改进建议（按提升效果从高到低排序）

---

### 建议一：时间感知的动态负载均衡

**问题根因**：Round-Robin 按文件名字典序分配，完全不考虑执行耗时，导致 ARM A2 Part_01 的测试执行时间（45.6 min）是 Part_02（11.6 min）的 3.9 倍。

**改进方案**：

#### 方案 A：构建测试耗时数据库 + Bin-Packing 分配

1. 在每次 CI 运行结束后，将各文件的实际执行耗时写入仓库中的 `ci/test_timing.json`（格式：`{"test_file.py": 120.5, ...}`）
2. 修改 `split_test_files()` 逻辑，读取耗时数据，使用**贪心装箱（Greedy Bin-Packing）**算法：按耗时从大到小排序，每次将下一个文件分配到当前负载最轻的容器
3. 对首次出现（无历史数据）的测试文件，使用同目录下其他文件的平均耗时作为估算

```python
# 伪代码：替换 split_test_files 中的 ordered_split
def timing_balanced_split(files, world_size, timing_db):
    sorted_files = sorted(files, key=lambda f: timing_db.get(f, DEFAULT_TIME), reverse=True)
    buckets = [[] for _ in range(world_size)]
    bucket_times = [0.0] * world_size
    for f in sorted_files:
        min_idx = bucket_times.index(min(bucket_times))
        buckets[min_idx].append(f)
        bucket_times[min_idx] += timing_db.get(f, DEFAULT_TIME)
    return buckets  # 按 rank 取对应 bucket
```

#### 方案 B：扩展到类级别粒度（打破单文件瓶颈）

对耗时排名前 N 的慢文件（如 test_utils.py），进一步解析其包含的测试类，以类为粒度进行分配：

```python
# 针对慢文件，枚举测试类，通过 python -m pytest -k ClassName 分配
slow_files = [f for f in files if timing_db.get(f, 0) > SLOW_THRESHOLD]
for slow_file in slow_files:
    classes = extract_test_classes(slow_file)  # AST 解析
    # 将每个 class 作为独立调度单元进入 bin-packing
```

**提升效果计算**：

| 指标 | 当前 | 负载均衡后（文件级） | 负载均衡后（类级） |
|------|------|-------------------|-----------------|
| ARM A2 测试总工作量 | 69.8 min（3容器合计） | 69.8 min（不变） | 69.8 min（不变） |
| 理论最优 worst-case | — | min(max_file_time, 69.8/3)≈34 min | 69.8/3≈23.3 min |
| 实际 worst-case（含误差） | 45.6 min | ~28 min | ~25 min |
| 含开销 total（per 容器） | 57 min | 39.4 min | 36.4 min |
| **改进幅度** | — | **31%** | **36%** |

**实施难度**：★★☆☆☆（中等）  
- `ci/access_control/test_manager.py` 中修改 `split_test_files()`，约 50 行代码
- 新增 `ci/test_timing.json` 文件（CI 后自动更新）
- 类级分配需 AST 解析，约 100 行代码，可逐步演进

---

### 建议二：依赖包预装 Docker 镜像（消除运行时下载与安装）

**问题根因**：每个容器启动时都从 OBS 下载全量包并 pip install：
- ARM A2：triton-ascend（189 MB, 5 min）+ torch/torch_npu（~240 MB, 1.5 min）+ pip install（1.5 min）= **8 min 纯等待**
- Inductor：OBS 下载（4 min）+ pip install（1.5 min）= **5.5 min 纯等待**

**改进方案**：

1. **构建基础镜像**：在 torch/torch_npu/triton-ascend 发版时触发镜像 build，将所有依赖包预装到 Docker 镜像中
   - 镜像 tag 与包版本绑定（如 `pytorch_dt_v2.10.0:20260501`）
   - 镜像存储于内部 Harbor/镜像仓库

2. **分层镜像策略**：
   ```
   基础层：OS + Python + CANN 驱动（变化频率：月）
   依赖层：torch + torch_npu + triton-ascend（变化频率：发版）
   工具层：numpy/onnx/mypy 等（变化频率：季）
   ```

3. **PR 运行时只需**：
   - Git clone + merge（source code）
   - 若 PR 本身修改了依赖包版本，才执行增量 pip install

**提升效果计算**：

| 指标 | 当前 | 改进后 |
|------|------|--------|
| ARM A2 每容器开销 | 11.4 min | 11.4-8.0 = **3.4 min** |
| Inductor 每容器开销 | 6.1 min | 6.1-5.5 = **0.6 min** |
| ARM A2 worst-case（结合建议一） | 39.4 min | **28.4 min** |
| Inductor worst-case（结合建议一） | 26.1 min | **20.6 min** |
| **DT 总耗时提升**（相对基线 57 min） | — | **50%** ↓（57→28.4 min） |

**实施难度**：★★★☆☆（中等偏高）  
- 需要建立镜像 build 流水线（约 2 周工作量）
- 需要镜像版本管理机制
- 镜像拉取时间需评估（大镜像本身下载也有成本）

> **注意**：预装镜像方案是建议一（负载均衡）的**乘法效果叠加**，而非加法。两者叠加后 ARM A2 从 57 min 降至 28 min，正好达到 50% 目标。

---

### 建议三：增加并行容器数量（横向扩展）

**问题根因**：当前并行度（ARM A2: 3 容器，Inductor: 4 容器）相对测试工作量偏低，测试执行时间在 DT 总时长中占 84%（ARM A2），有大量可并行空间。

**改进方案**：

将 ARM A2 容器从 3 增加到 5，Inductor 从 4 增加到 6：
- 仅需修改 CI 脚本中的 `world_size` 参数
- 对应调整 Argo Workflow / 调度任务的 replicas 数量

**提升效果计算**（在建议一+二的基础上叠加）：

| 场景 | ARM A2 测试时间/容器 | ARM A2 total | Inductor 测试时间/容器 | DT 总耗时 |
|------|---------------------|-------------|----------------------|---------|
| 基线（3+4 容器） | 45.6 min | 57 min | 24.9 min | **57 min** |
| +建议一（负载均衡） | 25 min | 36.4 min | 17.7 min | **36.4 min** |
| +建议二（预装镜像） | 25 min | 28.4 min | 17.7 min | **28.4 min** |
| +建议三（5+6 容器） | 15 min | **18.4 min** | 11.9 min | **18.4 min** |

ARM A2 (3→5)：
- 总测试工作 69.8 min / 5 容器 = 13.96 min/容器（理论最优）
- 实际估算：~15 min（含分配误差）+ 3.4 min 开销 = **18.4 min**
- 相对基线 57 min 提升：**68%** ↓

**实施难度**：★☆☆☆☆（低）  
- 仅修改 `world_size` 参数（CI 脚本 1 行）
- 需额外的 NPU 卡资源（5 张 ARM A2 卡 vs 当前 3 张）

> **资源成本**：ARM A2 增加 2 容器，需额外 2 张 NPU 卡；Inductor 增加 2 容器，需额外 2 张卡。如资源受限，可先从 ARM A2 扩容（它是 DT 瓶颈）。

---

### 建议四：分配阶段预过滤多卡用例（利用 multi_rank.py）

**问题根因**：调度层（`split_test_files()`）完全不感知测试文件的卡数需求。当前所有容器均为单卡（1 张 NPU），但多卡测试文件（需要 2/4/8 张卡）仍被分配到容器，测试执行时所有方法都被 `@skipIf(not TEST_MULTINPU)` 跳过，浪费了：
- 进程启动时间
- Python 模块 import 时间（部分大文件 import 需 10-30 秒）
- Skip 检测时间

**改进方案**：

在 `split_test_files()` 之前，利用 Step2 产出的 `multi_rank.py` 对测试文件进行预分类：

```python
from ci.multi_rank import get_test_card_count

def prefilter_by_card_requirement(files, available_cards=1):
    """仅保留当前环境可以执行的用例文件"""
    runnable = []
    skipped_multi_card = []
    for f in files:
        required = get_test_card_count(f)
        if required <= available_cards:
            runnable.append(f)
        else:
            skipped_multi_card.append(f)
    return runnable, skipped_multi_card
```

注意：对于 skipped_multi_card 中的文件，应在 CI 报告中记录为"因卡数不足跳过"，而非静默丢弃，以便后续在多卡环境中补跑。

**提升效果计算**：

- `test/distributed/` 下约 50% 的文件需要 2+ 张卡（全跳过）
- `test/npu/` 下约 10-15% 的文件包含部分多卡 method
- 若 ARM A2 每容器有 3-5 个纯多卡文件（全跳过），每文件平均 import+skip 耗时约 20-30 秒
- 节省时间：3-5 个文件 × 25 秒 = 75-125 秒 ≈ **1-2 分钟**
- 相对基线 57 min 提升：**2-4%**

此外，预过滤后测试槽位空出，可将额外的单卡用例填入，提升容器利用率。

**实施难度**：★★☆☆☆（中等）  
- 集成 multi_rank.py 到调度层，约 30 行代码
- 需在 CI 报告中新增"跳过多卡用例"的展示

---

### 建议五：CPU（0 卡）用例并行化执行

**问题根因**：经 Step2 分析，`test/npu/` 目录下有 9 个无需 NPU 硬件的文件（test_sanitizer.py、test_kernel_check.py、test_stream_check.py 等），这些文件在单核 Python 进程中串行执行，但完全可以并行：
- 这些文件不占用 NPU 卡资源
- 并行不会造成硬件竞争

**改进方案**：

```python
import concurrent.futures
from ci.multi_rank import get_test_card_count

def exec_ut_with_cpu_parallel(test_files):
    cpu_files = [f for f in test_files if get_test_card_count(f) == 0]
    npu_files = [f for f in test_files if get_test_card_count(f) > 0]
    
    results = {}
    # CPU 用例并行执行
    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as executor:
        futures = {executor.submit(run_single_test, f): f for f in cpu_files}
        for future in concurrent.futures.as_completed(futures):
            f = futures[future]
            results[f] = future.result()
    
    # NPU 用例串行执行（硬件互斥）
    for f in npu_files:
        results[f] = run_single_test(f)
    
    return results
```

**提升效果计算**：

- 9 个 0 卡文件，假设总执行时间约 5 分钟（串行）
- 并行后：最慢单文件约 2 min（估算）
- 节省：5 - 2 = **3 分钟**
- 相对基线 57 min 提升：**5%**（如果 0 卡文件集中在同一容器中则更明显）

**实施难度**：★★★☆☆（中等）  
- 需修改 `exec_ut()` 逻辑，约 50 行代码
- 需处理多进程结果聚合和日志合并
- 需确保 0 卡文件分类准确（multi_rank.py 的正确性）

---

### 建议六：Git 仓库与子模块缓存

**问题根因**：ARM A2 容器每次都进行完整 git clone（含 2 个 submodule：third_party/op-plugin、third_party/torchair），耗时 ~60 秒。其中 submodule init 约 15-20 秒。

**改进方案**：

1. **Git 参考仓库（reference）**：在宿主机或共享存储上维护一个 git mirror，容器使用 `--reference` 参数加速 clone：
   ```bash
   git clone --reference /mnt/git-cache/pytorch.git ${REPO_URL}
   ```
   
2. **条件性 submodule init**：只有当 PR 实际修改了 `third_party/` 下的文件时才执行 submodule init，否则跳过：
   ```bash
   if git diff origin/master...HEAD -- third_party/ | grep -q .; then
       git submodule update --init --depth=1 third_party/op-plugin third_party/torchair
   fi
   ```

3. **Submodule 浅克隆**：使用 `--depth=1` 减少 submodule 历史下载量（可能已配置）。

**提升效果计算**：

- 条件跳过 submodule init：对多数 PR（非 third_party 改动）节省 ~20 秒
- git reference cache：节省约 30-40 秒（取决于宿主机存储速度）
- 合计节省：~50 秒
- 相对基线 57 min 提升：**1.5%**

**实施难度**：★☆☆☆☆（低）  
- 修改 CI bash 脚本几行，配置 git reference
- 不影响任何测试逻辑

---

## 三、各建议汇总对比

| 建议编号 | 建议名称 | 预期提升效果（相对基线 57 min） | 实施难度 | 额外资源需求 |
|---------|---------|-------------------------------|---------|------------|
| 建议一 | 时间感知负载均衡（含类级粒度） | **36%** ↓（57→36 min） | ★★☆☆☆ | 无 |
| 建议二 | 依赖包预装 Docker 镜像 | **50%** ↓（57→28 min，与建议一叠加） | ★★★☆☆ | 镜像存储 |
| 建议三 | 增加并行容器数量（3→5, 4→6） | **68%** ↓（57→18 min，与建议一二叠加） | ★☆☆☆☆ | +4 NPU 卡 |
| 建议四 | 分配阶段预过滤多卡用例 | **2-4%** ↓（独立效果） | ★★☆☆☆ | 无 |
| 建议五 | CPU 用例并行化 | **5%** ↓（独立效果） | ★★★☆☆ | 无 |
| 建议六 | Git/子模块缓存 | **1.5%** ↓（独立效果） | ★☆☆☆☆ | 共享存储 |

---

## 四、最优组合方案

### 方案一：保守组合（最小改造，达到 50% 目标）

**组合**：建议一 + 建议二 + 建议六

**改造内容**：
1. 修改 `split_test_files()` 引入 Bin-Packing 负载均衡（附耗时数据库）
2. 构建预装依赖的 Docker 镜像，替换运行时下载安装
3. 配置 git reference cache，条件性 submodule init

**效果推演**：

```
当前 ARM A2 最慢容器：57 min
 └─ 测试执行：45.6 min → 负载均衡后：25 min（▼45%）
 └─ 开销：11.4 min → 预装镜像后：3.4 min（▼70%）
 └─ git 开销：1 min → 缓存后：0.5 min（▼50%）
改进后 total：25 + 3.4 + 0.5 = 28.9 min

DT 总耗时：57 min → 28.9 min
改进幅度：(57-28.9)/57 = 49.3% ≈ 50% ✓
```

| 指标 | 当前 | 改进后 |
|------|------|--------|
| ARM A2 worst-case | 57 min | **29 min** |
| Inductor worst-case | 31 min | **20 min** |
| **DT 总耗时** | **57 min** | **29 min** |
| **改进幅度** | — | **≈ 49%** |

---

### 方案二：推荐组合（明显超出目标，推荐实施）

**组合**：建议一 + 建议二 + 建议三 + 建议六

**改造内容**（在方案一基础上加上）：
- ARM A2 容器数：3 → 5
- Inductor 容器数：4 → 6
- 额外需要：+2 ARM A2 卡，+2 Inductor 卡

**效果推演**：

```
ARM A2 总测试工作量：69.8 min
按 5 容器 Bin-Packing 分配：每容器约 14-15 min（含慢文件类级分配）
预装镜像开销：3.4 min
ARM A2 total：15 + 3.4 = 18.4 min

Inductor 总测试工作量：67.6 min
按 6 容器 Bin-Packing 分配：每容器约 11-12 min
预装镜像开销：0.6 min
Inductor total：12 + 0.6 = 12.6 min

DT 总耗时：max(18.4, 12.6) = 18.4 min
```

| 指标 | 当前 | 改进后 |
|------|------|--------|
| ARM A2 worst-case | 57 min | **18.4 min** |
| Inductor worst-case | 31 min | **12.6 min** |
| **DT 总耗时** | **57 min** | **18.4 min** |
| **改进幅度** | — | **68%** ✓✓✓ |

---

### 四阶段演进路线图

为降低改造风险，建议按如下顺序实施：

```
第一阶段（1~2 周，改造成本低，立竿见影）
  └─ 建议六：Git/submodule 缓存 + 条件性 submodule init
  └─ 建议三：增加容器数量（ARM A2: 3→4, Inductor: 4→5）
  └─ 预期效果：57 min → 38 min（降幅 33%）

第二阶段（2~4 周，负载均衡核心改造）
  └─ 建议一A：引入耗时数据库 + 文件级 Bin-Packing 分配
  └─ 建议四：接入 multi_rank.py 预过滤多卡文件
  └─ 预期效果：38 min → 26 min（降幅 54%，相对基线）

第三阶段（4~6 周，镜像改造）
  └─ 建议二：构建预装 Docker 镜像
  └─ 预期效果：26 min → 18 min（降幅 68%，相对基线）

第四阶段（持续优化）
  └─ 建议一B：类级粒度分配（打破慢文件瓶颈）
  └─ 建议五：CPU 用例并行化
  └─ 最终目标：15 min（降幅 74%）
```

---

## 五、架构师思考：为何不选择某些看似"简单"的方案

### Q: 为什么不直接把测试时间超过 N 分钟的文件拆分成多个子文件？

**答**：拆分测试文件涉及大量手工改造（修改 import、test class 等），且会影响测试的可读性和维护性。相比之下，类级调度（通过 `-k ClassName` 过滤）可以在不改动测试文件的前提下实现同等效果，是更优的工程实践。

### Q: 为什么不给所有容器配置多张 NPU 卡来运行多卡测试？

**答**：Step3 分析指出，当前所有容器都是单卡环境，多卡测试全部被 SKIP。如果为现有容器增加 NPU 卡，则多卡用例会从 SKIP 变为执行，总测试时间可能**增加**而非减少（因为原本跳过的用例现在要跑）。应将多卡用例放到专用的多卡容器中，与单卡用例流水线分开处理，保持各自效率。

### Q: 测试结果缓存（跨 PR 缓存）呢？

**答**：跨 PR 的测试缓存在这个场景中实现难度极高：缓存 key 需要包含 torch/torch_npu/triton 版本 + 测试文件 hash + 所有间接依赖的 hash。任何包升级都会导致大量缓存失效。Ascend/pytorch 项目本身更新频繁，实际缓存命中率可能很低。相比之下，建议一（负载均衡）和建议二（预装镜像）的投入产出比更高，优先实施。

---

## 六、最终效果预测

| 阶段 | 改进内容 | DT 总耗时 | 相对基线改善 |
|------|---------|---------|------------|
| 基线 | — | 57 min | — |
| 第一阶段 | 容器扩容 + git 缓存 | ~38 min | -33% |
| 第二阶段 | 负载均衡 + 多卡预过滤 | ~26 min | -54% |
| 第三阶段 | 预装镜像 | ~18 min | -68% |
| 第四阶段 | 类级分配 + CPU 并行 | ~15 min | -74% |

**最优组合（方案二：建议一+二+三+六）的最终预期效果：DT 阶段从 57 分钟降低至约 18 分钟，降幅 68%，满足"减少 50% 以上"的目标，且有充裕余量。**

---

*优化方案制定时间：2026-05-11*  
*分析数据来源：Step1（PR #34971 CI 日志）、Step2（test/ 目录用例占卡分析）、Step3（access_control_test.py 调度逻辑分析）*
