# DT用例测试阶段：用例选择与执行逻辑分析

> 分析基于 `ci/access_control_test.py` 及其依赖模块（`ci/access_control/`下各文件）

---

## 一、入口文件确认

流水线 DT 用例测试阶段的入口是 `ci/access_control_test.py`，通过命令行参数控制运行模式：

```
python access_control_test.py [--all] [--distributed] [--inductor] [--network_ops]
                               [--rank RANK] [--world_size WORLD_SIZE]
```

---

## 二、全量用例范围

DT 阶段的"全量用例"因启动参数不同而不同，共 6 种模式：

| 模式 | 触发条件 | 扫描目录 | 约估文件数 |
|------|---------|---------|-----------|
| 全量模式 | `--all` | `test/` 下所有 `test_*.py`（排除 `distributed` 目录） | 200+ |
| 分布式模式 | `--distributed` | `test/distributed/` 下所有 `test_*.py` | ~105 |
| Inductor 模式 | `--inductor` | `test/_inductor/` 下所有 `test_*.py` | ~88 |
| op-plugin 模式 | `--network_ops` | `third_party/op-plugin/test/` 下特定版本目录的 `test_*.py` | 动态 |
| 精准测试模式 | 无以上参数 + `modify_files.txt` 存在 | 由策略分析决定 | 动态 |
| Core 模式 | 无以上参数 + 无 `modify_files.txt` | `test/npu/` 下所有 `test_*.py` | ~73 |

各模式的代码入口（`access_control_test.py:130-142`）：

```python
if options.all:
    test_mgr.load_all_ut(options.distributed, options.network_ops)
elif options.distributed:
    test_mgr.load_distributed_ut()
elif options.network_ops:
    test_mgr.load_op_plugin_ut()
elif options.inductor:
    test_mgr.load_inductor_ut()
elif os.path.exists(cur_modify_files):
    test_mgr.load(cur_modify_files, world_size=options.world_size)
    test_mgr.analyze()
else:
    test_mgr.load_core_ut()
```

---

## 三、从全量用例中筛选执行用例的过程

### 3.1 精准测试模式（有 modify_files.txt 时）

这是最复杂也最核心的筛选逻辑，分两步：

#### 第一步：加载变更文件（`TestMgr.load()`）

从 `modify_files.txt` 读取本次 PR 的变更文件列表。

特殊处理：当 `world_size != 0` 时，跳过 `test/_inductor/` 下的变更文件（避免与 `--inductor` 模式重复）。

#### 第二步：策略分析（`TestMgr.analyze()`）

对每个变更文件，依次应用 **5 种策略**识别关联的测试文件：

| 策略 | 类名 | 触发条件 | 关联测试来源 |
|------|------|---------|------------|
| 测试文件策略 | `TestFileStrategy` | 变更文件本身在 `test/` 下且命名为 `test_*.py` | 变更文件本身 |
| 非连续转连续策略 | `CopyOptStrategy` | 变更文件路径包含 `contiguous` | `find test/ -name '*contiguous*'` |
| 算子策略 | `OpStrategy` | 变更文件名含 `KernelNpu`（算子实现文件） | 驼峰解析文件名后通配符搜索 |
| 目录映射策略 | `DirectoryMappingStrategy` | 变更文件在 `torch_npu/` 目录下 | 按模块目录映射表查找 |
| 核心测试策略 | `CoreTestStrategy` | 变更文件不在 `test/` 或 `docs/` 目录下（即修改了源码） | `test/npu/` 下所有 `test_*.py` |

`OpStrategy` 的关键逻辑（`ci/access_control/strategy/op.py:11-25`）：

```python
# 例：BinaryCrossEntropyWithLogitsBackwardKernelNpu.cpp
# → 提取特征词：['Binary', 'Cross', 'Entropy', 'With', 'Logits', 'Backward']
# → 生成正则：*binary*cross*entropy*with*logits*backward*
# → find test/ -name <regex>
feature_line = filename.split('KernelNpu')[0]
features = re.findall('[A-Z][^A-Z]*', feature_line)
regex = '*' + '*'.join([f"{feature.lower()}" for feature in features]) + '*'
```

`DirectoryMappingStrategy` 的映射表（`ci/access_control/strategy/directory_mapping.py:9-22`）：

```python
mapping_list = {
    'contrib': 'test/contrib',
    'cpp_extension': 'test/cpp_extensions',
    'distributed': 'test/distributed',
    'fx': 'test/test_fx.py',
    'optim': 'test/optim',
    'profiler': 'test/profiler',
    'onnx': 'test/onnx',
    'utils': 'test/test_utils.py',
    'testing': 'test/test_testing.py',
    'jit': 'test/test_jit.py',
    'rpc': 'test/distributed/rpc',
    'meta': 'test/test_fake_tensor.py',
}
```

#### 第三步：去重与过滤

```python
unique_files = sorted(set(self.test_files['ut_files']))
exist_ut_file = [f for f in unique_files if Path(f).exists()]
self.test_files['ut_files'] = exist_ut_file
self.exclude_test_files(slow_files=SLOW_TEST_BLOCKLIST)
```

#### 第四步：排除慢测试（SLOW_TEST_BLOCKLIST）

以下 10 个文件被排除（`ci/access_control/constants.py:8-20`）：

```python
SLOW_TEST_BLOCKLIST = [
    'test_ops',
    'test_modules',
    'test_binary_ufuncs',
    'test_ops_fwd_gradients',
    'test_ops_gradients',
    'test_reductions',
    'test_unary_ufuncs',
    'test_ops_jit',
    'test_jit_fuser_te',
    "onnx/test_op_consistency",
    'onnx/test_pytorch_onnx_onnxruntime'
]
```

#### 第五步：排除非直接运行文件（NOT_RUN_DIRECTLY）

所有模式在加载完成后统一执行（`access_control_test.py:143`）：

```python
test_mgr.exclude_test_files(not_run_files=NOT_RUN_DIRECTLY, mode="not_run_directly")
```

`NOT_RUN_DIRECTLY = {"jit": "test_jit.py"}` — 将 `jit/` 目录下的文件替换为 `test_jit.py`，但 `jit/test_complexity.py` 保留（在 INCLUDE_FILES 中）。

---

## 四、筛选过程是否对卡数有规定

**筛选阶段完全不考虑用例所需占用的卡数。**

从全量加载到策略过滤，再到慢测试排除，整个筛选链路中**没有任何与卡数（NPU device count）相关的判断逻辑**。无论测试文件需要 1 张卡、2 张卡还是 8 张卡，在筛选阶段均无差别对待，全部进入候选集。

卡数相关的处理完全推迟到**执行阶段**（见第六节）。

---

## 五、筛选结果的分配粒度与分配规则

### 5.1 分配粒度：文件级别

筛选结果以**文件（.py 文件）为最小粒度**分配给不同容器，不拆分到类级或用例级。

`split_test_files()` 方法（`ci/access_control/test_manager.py:94-103`）操作的是文件路径列表：

```python
def split_test_files(self, rank, world_size):
    def ordered_split(files, start, step):
        return sorted(files)[start::step] if files else []

    # node rank starts from 1
    self.test_files['ut_files'] = ordered_split(self.test_files['ut_files'], rank - 1, world_size)
    self.test_files['op_ut_files'] = ordered_split(self.test_files['op_ut_files'], rank - 1, world_size)
```

### 5.2 分配规则：按文件名排序后轮询（Round-Robin）

分配逻辑等价于：将所有文件**按名称字典序排序**后，以步长 `world_size` 从偏移 `rank - 1` 开始取元素。

| 节点 rank | 分配到的文件索引（排序后） |
|-----------|------------------------|
| 1 | 0, world_size, 2×world_size, ... |
| 2 | 1, world_size+1, 2×world_size+1, ... |
| N | N-1, N-1+world_size, ... |

**示例**：8 个文件、2 个节点时：
- rank=1 节点获得：文件0、文件2、文件4、文件6
- rank=2 节点获得：文件1、文件3、文件5、文件7

**重要**：`op_ut_files`（算子测试）与 `ut_files`（普通测试）**独立进行轮询分配**，互不干扰。

### 5.3 分配时机

只有当 `rank > 0 AND world_size > 0` 时才触发分配，否则所有文件在单个容器中全部执行（`access_control_test.py:145-146`）：

```python
if options.rank > 0 and options.world_size > 0:
    test_mgr.split_test_files(options.rank, options.world_size)
```

---

## 六、执行过程中的卡数判断

执行阶段存在三层卡数判断，均在测试内部实现，与调度层解耦。

### 6.1 模块加载时：TEST_MULTINPU 标志

各测试文件在模块导入时通过 `device_count()` 设置多卡标志：

```python
# test/test_npu.py, test/npu/test_random_sampling.py 等
TEST_MULTINPU = TEST_PRIVATEUSE1 and torch_npu.npu.device_count() >= 2
```

### 6.2 用例级别：@skipIf 装饰器

多卡用例通过装饰器声明依赖，在单卡环境中被**跳过（SKIP）而非失败（FAIL）**：

```python
@unittest.skipIf(not TEST_MULTINPU, "requires multiple devices")
def test_multi_device_something(self):
    ...
```

### 6.3 分布式测试：WORLD_SIZE 动态计算

`test/run_test.py` 根据实际可用 NPU 数动态计算分布式测试的进程数：

```python
WORLD_SIZE = str(2**math.floor(math.log2(torch.npu.device_count())))
```

规则：取不超过实际卡数的最大 2 的幂次（如 6 卡 → WORLD_SIZE=4，8 卡 → WORLD_SIZE=8）。

### 6.4 分布式初始化：显式设备数校验

分布式测试在 `setUp` 或 `init_pg` 中显式校验，不满足则以退出码 75 退出：

```python
# test/distributed/test_distributed.py
if torch.npu.is_available() and torch.npu.device_count() < int(self.world_size):
    sys.exit(TEST_SKIPS['multi-npu'].exit_code)  # exit_code = 75
```

`TEST_SKIPS` 定义（`torch_npu/testing/common_distributed.py`）：

```python
TEST_SKIPS = {
    "multi-npu": TestSkip(75, "Multi-NPU condition not satisfied"),
    # ...
}
```

---

## 七、单卡容器中 CPU 用例与多卡用例的处理

### 7.1 调度层：无差别分配

在文件分配阶段（`split_test_files`），调度层**不区分** CPU 用例、单卡用例、多卡用例，所有文件均以相同的轮询规则分配到各容器。

### 7.2 CPU 用例

不依赖 NPU 设备的测试正常运行，无任何特殊处理。

### 7.3 多卡用例在单卡容器中的行为

| 层级 | 行为 |
|------|------|
| 文件仍会被分配到单卡容器 | 调度层无卡数判断 |
| 文件被正常执行 | `exec_ut()` 无卡数判断 |
| 多卡 test method 被 SKIP | `@skipIf(not TEST_MULTINPU)` 生效 |
| 分布式测试以退出码 75 退出 | `TEST_SKIPS["multi-npu"]` 生效 |
| `run_test.py` 将 75 视为 SKIP | 不计为 FAIL |

**结论**：在单卡容器中，多卡用例的相关 test method 被静默跳过，不影响整体测试结果的通过，但也意味着这些用例的逻辑在单卡环境中未被真正覆盖验证。

### 7.4 op_ut_files 的特殊执行方式

算子测试（`op_ut_files`）有独特的执行命令，不直接运行算子文件，而是通过 `test_ops` 入口用 `-k` 关键字过滤（`access_control_test.py:34-36`）：

```python
if ut_type == "op_ut_files":
    return cmd + ["-e"] + SLOW_TEST_BLOCKLIST[1:] + ["-i", "test_ops", "--", "-k", "_" + get_op_name(ut_file)]
```

等价于在 `test_ops` 中运行 `-k _<算子名>` 的子集，实现用例级（而非文件级）的算子测试精准覆盖。

---

## 八、执行命令构造

`exec_ut()` 中构造执行命令（`access_control_test.py:32-39`）：

| 用例类型 | 执行命令 |
|---------|---------|
| 普通用例（`ut_files`） | `python run_test.py -v -i <test_name> --init_method=<1\|2>` |
| op-plugin 用例 | `python op-plugin/test/run_test.py -v -i <test_name>` |
| 算子用例（`op_ut_files`） | `python run_test.py -v -e <slow_tests...> -i test_ops -- -k _<op_name>` |

`init_method` 在 1 和 2 之间交替（`access_control_test.py:91, 106`），对应不同的分布式初始化方式。

超时时间由环境变量 `PTA_UT_EXEC_TIMEOUT` 控制，默认 **2000 秒**。

---

## 九、完整数据流程图

```
modify_files.txt
      │
      ▼
TestMgr.load()  ──────────────────────────┐
(读取变更文件列表)                          │ 过滤 inductor 文件
      │                                    │ (world_size != 0 时)
      ▼
TestMgr.analyze()
      │
      ├── TestFileStrategy      → 变更的测试文件本身
      ├── CopyOptStrategy       → contiguous 相关测试
      ├── OpStrategy            → KernelNpu 算子对应测试 ──→ op_ut_files
      ├── DirectoryMappingStrategy → torch_npu 模块映射测试
      └── CoreTestStrategy      → test/npu/ 全量核心测试（非test/docs变更时）
              │
              ▼
         去重 + 过滤不存在文件
              │
              ▼
         排除 SLOW_TEST_BLOCKLIST（慢测试）
              │
              ▼
         排除 NOT_RUN_DIRECTLY（替换为代理文件）
              │
              ▼
     split_test_files(rank, world_size)
     按文件名字典序轮询分配到各容器
              │
              ▼
         exec_ut(cur_test_files)
              │
      ┌───────┴────────────────┐
      │                        │
  ut_files                op_ut_files
  python run_test.py       python run_test.py
  -i <test_name>           -i test_ops -k _<op_name>
      │                        │
      └──────────┬─────────────┘
                 │
        单个用例串行执行（无并发）
        超时 2000s 强制终止
                 │
                 ▼
         打印全量执行结果汇总
```

---

## 十、关键问题汇总

| 问题 | 结论 |
|------|------|
| DT 入口文件 | `ci/access_control_test.py` ✓ |
| 全量用例范围 | 由 `--all/--distributed/--inductor/--network_ops` 或目录扫描决定，无参数时为 `test/npu/`（~73个） |
| 筛选中是否考虑卡数 | **否**，筛选阶段完全不涉及卡数 |
| 分配粒度 | **文件级**，不到类级或用例级（op_ut_files 除外，其实质是用例级 `-k` 过滤） |
| 分配规则 | 按文件名字典序排序后**轮询（Round-Robin）** |
| 执行中是否判断卡数 | **是**，测试内部通过 `@skipIf`、`TEST_MULTINPU`、退出码 75 处理 |
| 单卡容器的多卡用例 | 多卡 method 被 SKIP，不报 FAIL；分布式测试以退出码 75 安全退出 |
| CPU 用例的特殊处理 | **无特殊处理**，正常运行 |
| 执行超时 | 默认 2000 秒/个，可通过 `PTA_UT_EXEC_TIMEOUT` 环境变量调整 |
| 用例执行方式 | **串行**，逐个执行，无进程间并发 |
