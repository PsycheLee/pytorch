# 改进建议一：时间感知的动态负载均衡 — 编码思路与代码讲解

> 对应 solution.md 中的建议一，分方案A（文件级 Bin-Packing）和方案B（类级拆分）两个演进阶段实现。

---

## 一、编码思路

### 1.1 问题重述

当前 `split_test_files()` 使用**字典序 Round-Robin**：  
`sorted(files)[rank-1::world_size]`

这完全不考虑各文件的执行耗时。根据 PR #34971 日志实测，`test_utils.py` 被分到 ARM A2 Part_01，导致该容器测试执行时间（45.6 min）是 Part_02（11.6 min）的 3.9 倍。

### 1.2 核心算法：贪心 Bin-Packing

替换 Round-Robin 为**贪心装箱（Greedy Bin-Packing）**：

```
1. 按估算耗时降序排列所有测试文件
2. 遍历每个文件，将其分配到当前负载（累计耗时）最轻的容器
3. 更新该容器负载
```

**示例**（3 容器，6 文件）：
```
文件：A(60) B(45) C(30) D(25) E(20) F(10)
→ 容器1：A(60), F(10)       = 70 min
→ 容器2：B(45), E(20)       = 65 min
→ 容器3：C(30), D(25)       = 55 min
最大负载：70 min（vs Round-Robin 约 90 min）
```

### 1.3 耗时数据来源与持久化

**冷启动**（数据库为空）：
- 无历史数据时退化到全局默认值（120s）
- 同目录文件平均耗时作为第二优先级估算

**持久化核心问题**：CI 容器每次从零 git clone 开始，运行结束后销毁，本地文件修改全部丢失，无法通过代码提交回传。

**解决方案：OBS 对象存储**（CI 基础设施已在使用）

```
OBS bucket 目录结构：
  ci-timing/master.json                        ← 主数据库（合并后的历史 EMA 数据）
  ci-timing/sessions/                          ← 各容器会话根目录
    <run_id>/                                  ← 每次流水线独占一个子目录（按运行 ID 隔离）
      session_<rank>.json                      ← 每个容器写唯一文件，无写竞争
      session_<rank>.json
    archived/                                  ← 已合并的旧会话（防重复计入）
      <run_id>/                                ← 归档时整个 run 子目录整体移入
        session_<rank>.json
```

**工作流**：

```
每次 CI 容器运行（PTA_CI_RUN_ID=<run_id>，PTA_CI_RANK=<rank>）：
  启动 → load()：从 OBS 下载 master.json → 加载为历史 DB
  运行 → record()：记录每个文件实测耗时到内存
  结束 → flush_session()：写本地唯一会话文件
            → 推送到 OBS sessions/<run_id>/session_<rank>.json

CI 汇总步骤（等待所有容器完成后触发，PTA_CI_RUN_ID=<run_id>）：
  python ci/update_timing.py
    → 仅列出 OBS sessions/<run_id>/ 中的文件（本次运行的容器数据）
    → 下载 + EMA 合并
    → 上传新的 master.json 到 OBS
    → 将 sessions/<run_id>/ 整体移入 archived/<run_id>/
```

**多容器无写竞争与并发流水线隔离**：同一次运行内，每个容器写 `sessions/<run_id>/session_<rank>.json`，rank 不同则文件名不同，不存在写竞争。不同流水线运行写不同的 `<run_id>` 子目录，并发流水线之间完全隔离——汇总节点通过 `PTA_CI_RUN_ID` 精准定位本次子目录，不会读到其他流水线或历史残留的数据。

**同一次 CI 运行内容器间的数据时序**：

```
Run N（run_id=1001）：
  t=0   Container 1、2、3 同时启动（PTA_CI_RUN_ID=1001）
        ↓ 各自从 OBS 下载同一份 master.json（Run N-1 遗留的历史数据）
        ↓ 基于历史数据 Bin-Packing，并行跑测试
        ↓
  t=T   Container 1、2、3 陆续结束
        ↓ 各自上传到 OBS sessions/1001/session_1.json
                              sessions/1001/session_2.json
                              sessions/1001/session_3.json

  t=T+  【必须新增】CI 汇总步骤：PTA_CI_RUN_ID=1001 python ci/access_control_test.py --merge-timing
        ↓ 仅下载 sessions/1001/ 中的 3 个文件 → EMA 合并 → 上传新 master.json
        ↓ 将 sessions/1001/ 整体移入 archived/1001/

Run N+1（run_id=1002）：
  t=0   所有容器下载新 master.json（含 Run N 全部容器的实测数据）
        Bin-Packing 精度提升
```

结论：同一次运行内，各容器下载的是同一份快照（Run N-1 数据），彼此数据不互通。这是正常的——Bin-Packing 基于历史均值预测，不需要同运行内实时同步。每次运行后通过汇总步骤将数据写回 OBS，**下一次**运行即可受益。汇总节点通过 `PTA_CI_RUN_ID` 精准定位 `sessions/<run_id>/` 子目录，历史残留和并发流水线的数据因 run_id 不同而完全隔离。

**超时数据处理**：超时时 `elapsed ≈ EXEC_TIMEOUT`，以此为上界写入数据库（悲观估算），EMA 衰减防止单次超时剧烈影响估算值。

### 1.4 方案B：类级拆分打破单文件瓶颈

对估算耗时超过 `SLOW_FILE_THRESHOLD`（默认 300s）的慢文件：
1. AST 解析提取所有测试类（类名以 `Test` 开头，或继承 `TestCase/TestBase/MultiProcess`）
2. 每个类作为独立调度单元参与 Bin-Packing
3. 命令生成时追加 `-- -k ClassName` 只跑该类

**执行命令格式**（类级）：
```
python run_test.py -v -i npu/test_utils --init_method=1 -- -k TestUtils
```
注意：`--init_method` 必须在 `--` 之前（属于 run_test.py 参数），`-k ClassName` 在 `--` 之后（属于 pytest 参数）。

### 1.5 向后兼容与灰度发布

- **`timing_manager=None`**：`split_test_files()` 行为与原始完全一致（Round-Robin）
- **环境变量 `PTA_TIMING_BALANCED`**：
  - `0`（默认）：原始 Round-Robin，不记录耗时
  - `1`：方案A，文件级 Bin-Packing + 耗时记录
  - `2`：方案B，方案A + 慢文件类级拆分
- Bin-Packing 内部异常时自动降级为 Round-Robin（`try/except` + `logger.error`）

---

## 二、文件改动清单

| 文件 | 类型 | 改动说明 |
|------|------|---------|
| `ci/access_control/timing_manager.py` | **新增** | 耗时数据库管理器（含 OBS 读写） |
| `ci/access_control/class_splitter.py` | **新增** | AST 类级拆分工具 |
| `ci/access_control/test_manager.py` | **修改** | `split_test_files()` 引入 Bin-Packing |
| `ci/access_control/__init__.py` | **修改** | 导出新模块 |
| `ci/access_control_test.py` | **修改** | 记录耗时，集成 TimingManager |
| `ci/update_timing.py` | **新增** | 会话数据合并脚本（OBS → 合并 → OBS） |
| `ci/test_timing.json` | **新增** | 占位空文件（实际数据存 OBS，此文件被 .gitignore） |
| `.gitignore` | **修改** | 忽略 ci/test_timing.json、ci/test_timing_session*.json |

---

## 三、代码讲解

### 3.1 `ci/access_control/timing_manager.py`

**核心职责**：读取/写入/更新测试耗时数据库。

```python
class TimingManager:
    def load(self) -> None
        # 从 ci/test_timing.json 加载历史耗时，失败时静默使用空数据库

    def get_estimated_time(self, test_file: str) -> float
        # 优先级：历史记录 > 同目录均值 > 全局默认(120s)

    def record(self, test_file: str, elapsed: float, timed_out: bool) -> None
        # 写入会话缓存；同一文件多次调用时累加（支持类级调度场景）

    def flush_session(self) -> None
        # 原子写盘（先写 .tmp 再 os.replace）
        # → 推送到 OBS sessions/<PTA_CI_RUN_ID>/session_<PTA_CI_RANK>.json
```

**关键设计**：

1. **`_normalize_key()`**：将绝对路径统一为 `test/npu/test_xxx.py` 格式作为 key，保证 Linux/Windows 容器一致性，同时去除 `::ClassName` 后缀。

2. **累加记录**：方案B 中同一文件的多个类会多次调用 `record()`，通过累加得到文件总耗时，保证下次 Bin-Packing 估算正确。

3. **原子写盘**：先写 `.tmp` 再 `os.replace()`，避免写入中途崩溃导致数据库损坏。

4. **EMA 参数**：`alpha=0.3`（新数据权重 30%），平滑防止单次异常运行剧烈改变估算值。超时数据（截断值）参与 EMA，驱使 Bin-Packing 对慢文件保留更多余量。

---

### 3.2 `ci/access_control/class_splitter.py`

**核心职责**：AST 解析慢文件，提取测试类，生成类级调度单元。

**调度单元格式**：
```
文件级："/path/to/test_xxx.py"
类级：  "/path/to/test_xxx.py::TestClassName"
```

**`split_slow_file_by_class(file, estimated_time, threshold)`**：
- 估算耗时 < threshold（默认 300s）：直接返回 `[file]`，不做拆分
- AST 解析失败：降级返回 `[file]`（保守设计）
- 解析出 N 个类：返回 `[file::Class1, file::Class2, ..., file::ClassN]`

**测试类判断标准**（`_is_test_class()`）：
- 类名以 `"Test"` 开头，**或**
- 基类名含 `TestCase` / `TestBase` / `MultiProcess` 关键字

**`parse_unit(unit)`**：
- 反向解析调度单元字符串 → `(file_path, class_name_or_None)`
- 被 `access_control_test.py` 的 `run_tests()` 和 `get_ut_cmd()` 调用

---

### 3.3 `ci/access_control/test_manager.py`（`split_test_files` 修改部分）

```python
def split_test_files(self, rank, world_size, timing_manager=None, enable_class_split=False):
```

新增两个可选参数，保持 `timing_manager=None` 时原始行为不变。

**`timing_balanced_split()` 内部逻辑**：

```
for 每个文件 f:
    est = timing_mgr.get_estimated_time(f)
    if do_class_split and est >= SLOW_FILE_THRESHOLD:
        # 方案B：尝试类级拆分
        expanded = split_slow_file_by_class(f, est)
        if 拆分成功（N>1个类）:
            每个类单元的估算耗时 = est / N（均分）
            将 N 个类单元加入 units
        else:
            将文件加入 units（降级）
    else:
        # 方案A：文件级
        将文件加入 units

units.sort(by estimated_time, reverse=True)  # 大件优先

for unit in units:
    min_idx = bucket_times.index(min(bucket_times))  # 负载最轻的容器
    buckets[min_idx].append(unit)
    bucket_times[min_idx] += est_time

return buckets[target_rank - 1]
```

**正确性断言**：
```python
assert sum(len(b) for b in buckets) == len(units)  # 无遗漏无重复
```

**降级保护**：
```python
try:
    self.test_files['ut_files'] = timing_balanced_split(...)
except Exception as exc:
    logger.error("降级为 Round-Robin: %s", exc)
    self.test_files['ut_files'] = ordered_split(...)  # 原始逻辑
```

---

### 3.4 `ci/access_control_test.py`（修改部分）

**`get_ut_cmd()` 职责收缩**：只生成基础命令（不含 `--init_method` 和 `-- -k ClassName`）：
```python
return cmd + ["-i", get_ut_name(ut_file)]  # 无论文件级还是类级
```

**命令组装顺序**（在 `run_tests()` 中）：
```python
cmd = get_ut_cmd(ut_type, ut_file)          # 基础命令
# ↓ 必须先加 --init_method（run_test.py 参数）
cmd = cmd + ["--init_method={}".format(init_method)]
# ↓ 再加 -- -k ClassName（pytest 参数，在 -- 之后）
if class_name:
    cmd = cmd + ["--", "-k", class_name]
```

这保证了 `--init_method` 始终在 `--` 之前，不会被误当成 pytest 参数。

**耗时记录**（在 `run_cmd_with_timeout()` 中）：
```python
start_ts = time.monotonic()
# ... 执行命令 ...
elapsed = time.monotonic() - start_ts
timing_info['elapsed'] = elapsed       # 回传给 run_tests
timing_info['timed_out'] = is_timed_out
```

超时时 `elapsed ≈ EXEC_TIMEOUT`，作为合理上界记录，不会因为超时而记录错误的 0 或负数。

**灰度控制**：
```python
_TIMING_BALANCED_MODE = int(os.getenv("PTA_TIMING_BALANCED", "0"))

timing_mgr = None
if _TIMING_BALANCED_MODE > 0:
    timing_mgr = TimingManager(BASE_DIR / 'ci')
    timing_mgr.load()

test_mgr.split_test_files(
    rank, world_size,
    timing_manager=timing_mgr,
    enable_class_split=(_TIMING_BALANCED_MODE >= 2)
)

ret_ut = exec_ut(cur_test_files, timing_manager=timing_mgr)
```

---

## 四、正确性校验

### 4.1 向后兼容性

| 场景 | 预期行为 |
|------|---------|
| `PTA_TIMING_BALANCED` 未设置 | `timing_mgr=None`，`split_test_files()` 走 Round-Robin，行为与改前完全一致 |
| `exec_ut()` 未传 `timing_manager` | `flush_session()` 不调用，不写任何文件 |
| `test_timing.json` 不存在 | 静默使用默认值 120s，不影响执行 |
| Bin-Packing 内部异常 | `except` 捕获，降级为 Round-Robin，打印 error 日志，CI 正常执行 |

### 4.2 功能正确性

| 验证点 | 验证方式 |
|--------|---------|
| Bin-Packing 无遗漏无重复 | `assert sum(len(b) for b in buckets) == len(units)` 内置断言 |
| 类级命令格式正确 | `--init_method` 在 `--` 之前，`-k ClassName` 在 `--` 之后 |
| 超时耗时合理 | `elapsed = time.monotonic() - start_ts`，超时时约等于 EXEC_TIMEOUT |
| 类级耗时累加正确 | `record()` 中对同 key 的多次调用做累加而非覆盖 |
| key 规范化跨平台 | `_normalize_key()` 统一路径分隔符，提取 `test/` 后的相对路径 |
| 原子写盘 | 先写 `.tmp` 再 `os.replace()`，中途失败不损坏原文件 |
| 并发流水线数据隔离 | 各容器写 `sessions/<run_id>/session_<rank>.json`，不同 run_id 子目录独立；汇总节点仅读本次 run_id 子目录 |

### 4.3 已知限制与注意事项

1. **需在流水线中新增汇总步骤**：这是落地本方案的**必要前提**。`update_timing.py` 必须在所有并行容器完成后执行，并通过 `PTA_CI_RUN_ID` 接收与各容器一致的运行 ID，仅处理 `sessions/<run_id>/` 子目录。多条流水线并发执行时，各自写入不同 `<run_id>` 子目录，汇总节点通过 run_id 精准隔离，不会混入历史残留或其他并发流水线的数据。若汇总步骤本身因故未执行（流水线提前失败等），残留的 `sessions/<run_id>/` 孤立目录不影响后续流水线（run_id 不同），但建议定期清理孤立目录（可在 `update_timing.py` 中加入超时清理逻辑）。

2. **数据生效有 1 次运行延迟**：Run N 产生的 session 文件在 Run N 末尾被合并进 master.json，Run N+1 才能读取到这批数据。这是不可避免的——容器是并行启动的，无法在启动时等待其他容器的结果。3~5 次运行后数据趋于稳定，延迟影响可忽略。

3. **类级耗时均分**：方案B 中将文件估算耗时均分给各类，实际各类耗时可能差异较大。随着历史数据积累（若以类为粒度记录），可逐步优化为类级精确估算。

4. **冷启动效果**：首次运行（OBS 上 master.json 不存在或为空）等价于 Round-Robin（所有文件估算耗时使用默认值 120s），经过 3~5 次 CI 运行并执行汇总后，耗时数据趋于稳定，Bin-Packing 效果逐步显现。

5. **汇总节点完整性校验**：`update_timing.py` 在读取 `sessions/<run_id>/` 时，可选择校验文件数是否等于预期的 `world_size`。若有容器在测试结束前崩溃而未能上传 session 文件，合并时将使用不完整数据，但因 EMA 仅做平滑更新，不会造成严重偏差——缺失容器的文件在下次运行中会正常补充。如需强校验，可在汇总节点启动时传入 `--expected-count <world_size>` 参数，文件数不符时打印告警并跳过合并（保留 master.json 不变）。

---

## 五、使用方式

### 第一步：配置 OBS 环境变量（在 CI 脚本中）

```bash
# OBS 主数据库路径（存放合并后的历史 EMA 数据）
export PTA_TIMING_OBS_MASTER=obs://your-bucket/ci-timing/master.json
# OBS 会话文件根目录（各容器按 run_id 子目录上传本次实测数据）
export PTA_TIMING_OBS_SESSION_DIR=obs://your-bucket/ci-timing/sessions/
# 流水线运行唯一 ID —— 根据实际 CI 系统选择对应变量：
#   Jenkins：        export PTA_CI_RUN_ID="${BUILD_ID}"
#   GitHub Actions： export PTA_CI_RUN_ID="${GITHUB_RUN_ID}"
#   Argo Workflows： export PTA_CI_RUN_ID="${ARGO_WORKFLOW_NAME}"
#   华为云 DevCloud：export PTA_CI_RUN_ID="${PIPELINE_RUN_ID}"
export PTA_CI_RUN_ID="${PIPELINE_RUN_ID}"   # 替换为实际 CI 系统的变量名
# 当前容器的 rank（与 --rank 参数保持一致）
export PTA_CI_RANK="${RANK}"
# 可选：自定义 OBS 命令工具（默认 obsutil）
# export PTA_TIMING_OBS_CMD=obsutil
```

### 第二步：启用方案A（文件级 Bin-Packing）

```bash
export PTA_TIMING_BALANCED=1
export PTA_CI_RUN_ID="${PIPELINE_RUN_ID}"   # 每次流水线唯一 ID
export PTA_CI_RANK="${RANK}"                # 当前容器 rank
python ci/access_control_test.py --all --rank $RANK --world_size $WORLD_SIZE
```

### 启用方案B（含类级拆分）

```bash
export PTA_TIMING_BALANCED=2
export PTA_CI_RUN_ID="${PIPELINE_RUN_ID}"
export PTA_CI_RANK="${RANK}"
python ci/access_control_test.py --all --rank $RANK --world_size $WORLD_SIZE
```

### 第三步：在流水线中新增合并步骤（必须）

> **⚠️ 此步骤是方案落地的必要条件。** 若不执行合并，session 文件只会积压在 OBS，
> master.json 不会更新，Bin-Packing 估算数据无法积累，方案将长期处于冷启动状态。

需在流水线"等待所有 DT 容器完成"之后，新增一个汇总节点，执行：

```bash
export PTA_TIMING_OBS_MASTER=obs://your-bucket/ci-timing/master.json
export PTA_TIMING_OBS_SESSION_DIR=obs://your-bucket/ci-timing/sessions/
export PTA_CI_RUN_ID="${PIPELINE_RUN_ID}"   # 与各容器保持同一个运行 ID
python ci/access_control_test.py --merge-timing
# → 仅下载 sessions/<run_id>/ 中的文件（本次运行容器数据，不含其他流水线）
# → EMA 合并进 master.json
# → 上传新的 master.json 到 OBS
# → 将 sessions/<run_id>/ 整体移入 archived/<run_id>/（防止下次重复计入）
```

**在流水线中的位置**（以 Argo Workflow / Jenkins 等为例）：

```
DT 阶段流水线结构（run_id=1001）：
  ┌──────────────────────────────────────────────────────────────────┐
  │  parallel（并行执行）                                             │
  │    ├── ARM A2 Container 1  → 测试 → 上传 sessions/1001/session_1.json │
  │    ├── ARM A2 Container 2  → 测试 → 上传 sessions/1001/session_2.json │
  │    ├── ARM A2 Container 3  → 测试 → 上传 sessions/1001/session_3.json │
  │    ├── Inductor Container 1 → 测试 → 上传 sessions/1001/session_4.json│
  │    └── ...                                                        │
  │                                                                   │
  │  【新增】sequential（等待所有并行容器完成后）                      │
  │    └── timing-merge 节点（PTA_CI_RUN_ID=1001）                   │
  │          python ci/access_control_test.py --merge-timing          │
  │          仅读 sessions/1001/ → 合并 → 归档 archived/1001/        │
  └──────────────────────────────────────────────────────────────────┘
```

合并节点对资源要求极低（仅需 Python 环境 + obsutil），运行时间约 10~30 秒，对 DT 总耗时几乎无影响。

### 调试：本地工作流（不依赖 OBS）

```bash
# 不设置 OBS 环境变量时，模式自动降级为 Round-Robin
export PTA_TIMING_BALANCED=1
# 此时 load() 读本地 ci/test_timing.json（若存在），flush_session() 只写本地不推 OBS
# 本地调试可任意指定 run_id（不影响 OBS 隔离，仅用于本地 session 文件命名）
export PTA_CI_RUN_ID="local-test-001"
export PTA_CI_RANK="1"
python ci/access_control_test.py --all --rank 1 --world_size 3

# 本地合并测试（将若干 session 文件合并）
python ci/update_timing.py --sessions-dir /tmp/sessions/local-test-001/ --output ci/test_timing.json
```

### 查看本次分配结果

运行日志中会打印（若启用了 logging）：
```
Bin-Packing 分配: rank=1/3, 分配 25 个单元, 预估总耗时 1820.5 s （各容器负载: [1820.5, 1798.2, 1810.0]）
```

---

*编写时间：2026-05-11，修订：2026-05-13（OBS 隔离方案：引入 PTA_CI_RUN_ID 实现运行级目录隔离，解决并发流水线数据污染与历史残留问题）*  
*对应优化方案：solution.md 建议一（时间感知的动态负载均衡）*
