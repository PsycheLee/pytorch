# RFC: CANN版本信息注入方案重构

## 1. 背景描述

### 1.1 问题现状

在之前的实现中，torch_npu通过 `_add_collect_env_methods()` 函数直接修改PyTorch核心模块的命名空间，将CANN版本信息注入到 `torch.version.cann`：

```python
# 旧实现（已移除）
def _add_collect_env_methods():
    torch.version.cann = get_cann_version()
```

这种做法存在以下问题：

1. **命名空间污染**：直接修改上游PyTorch模块的命名空间，违反了模块隔离原则
2. **潜在冲突风险**：可能与PyTorch官方或其他扩展（如torch.cuda、torch.hip）产生命名冲突
3. **缺乏错误处理**：当版本检测失败时，没有明确的降级机制和用户提示
4. **语义混乱**：`torch.version` 应该只包含PyTorch核心相关的版本信息，而非扩展信息

### 1.2 目标

1. 将CANN版本信息从 `torch.version.cann` 迁移至 `torch_npu.version.cann`
2. 实现优雅的错误处理和降级机制
3. 确保向后兼容性，平滑过渡

---

## 2. 设计方案

### 2.1 架构设计

```
┌─────────────────────────────────────────────────────────────────┐
│                      torch_npu 模块加载                          │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│  torch_npu/__init__.py: _apply_class_patches()                   │
│                                                                  │
│  旧: _add_collect_env_methods()  → torch.version.cann            │
│  新: _inject_runtime_versions() → torch_npu.version.cann         │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│           torch_npu/_runtime_versions.py                         │
│                                                                  │
│  _inject_runtime_versions():                                     │
│    1. 调用 torch_npu.npu.utils.get_cann_version("CANN")          │
│    2. 成功: 设置 torch_npu.version.cann                          │
│    3. 失败: 发出 RuntimeWarning，设置为 None                     │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                    版本信息消费方                                 │
│                                                                  │
│  ┌─────────────────────┐  ┌──────────────────────────────────┐  │
│  │  codecache.py       │  │  collect_env.py                  │  │
│  │  get_system()       │  │  get_cann_version()              │  │
│  │                     │  │                                  │  │
│  │ 读取: torch_npu.    │  │ 1. 首选: torch_npu.version.cann  │  │
│  │       version.cann  │  │ 2. 回退: 文件系统扫描            │  │
│  └─────────────────────┘  └──────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
```

### 2.2 核心组件

#### 2.2.1 新增模块: `torch_npu/_runtime_versions.py`

```python
def _inject_runtime_versions():
    """
    运行时版本注入函数

    设计原则:
    1. 权威数据源: 通过pybind接口获取CANN版本
    2. 优雅降级: 检测失败时设置为None（与torch.version.cuda/hip一致）
    3. 明确提示: 发出RuntimeWarning而非静默失败
    """
```

#### 2.2.2 修改模块: `torch_npu/utils/collect_env.py`

```python
def get_cann_version():
    """
    两阶段获取机制:

    阶段1: torch_npu.version.cann (首选)
    - 已经由_runtime_versions.py注入
    - 快速、准确

    阶段2: 文件系统扫描 (回退)
    - 用于诊断场景（完整import前）
    - 扫描ASCEND_HOME_PATH下的install.info文件
    """
```

### 2.3 时序图

```
用户    torch_npu/__init__    _runtime_versions    pybind(_C)    torch_npu.version
 │              │                    │                  │                  │
 │ import       │                    │                  │                  │
 │ torch_npu    │                    │                  │                  │
 ├─────────────>│                    │                  │                  │
 │              │ _inject_runtime_   │                  │                  │
 │              │ versions()         │                  │                  │
 │              ├───────────────────>│                  │                  │
 │              │                    │ get_cann_       │                  │
 │              │                    │ version("CANN")  │                  │
 │              │                    │ ────────────────>│                  │
 │              │                    │                  │ 返回版本或      │
 │              │                    │ <──────────────── 抛出异常         │
 │              │                    │                  │                  │
 │              │                    │ setattr(         │                  │
 │              │                    │   version,       │                  │
 │              │                    │   "cann", val)   │                  │
 │              │                    │ ──────────────────────────────────>│
 │              │                    │                  │          torch_npu.
 │              │                    │                  │          version.cann
 │              │                    │                  │          = 版本/None
 │              │<───────────────────│                  │                  │
 │<─────────────│                    │                  │                  │
 │              │                    │                  │                  │
 │ torch_npu.   │                    │                  │                  │
 │ version.cann │                    │                  │                  │
 │ (读取)       │                    │                  │                  │
```

### 2.4 错误处理策略

| 场景 | 行为 | 用户可见性 |
|-----|------|-----------|
| pybind调用成功 | 设置 `torch_npu.version.cann = 版本字符串` | 无提示 |
| pybind调用失败 | 设置 `torch_npu.version.cann = None` | `RuntimeWarning` |
| 模块初始化异常 | 设置 `torch_npu.version.cann = None` | `RuntimeWarning` |

---

## 3. 使用说明

### 3.1 API使用

```python
import torch_npu

# 获取CANN版本
cann_version = torch_npu.version.cann

# 可能的返回值:
# - "8.0.RC3" (成功检测到CANN版本)
# - None (CANN未安装或检测失败)

# 示例: 打印环境信息
if torch_npu.version.cann:
    print(f"CANN version: {torch_npu.version.cann}")
else:
    print("CANN version not available")
```

### 3.2 使用约束与限制

1. **仅提供运行时版本**：`torch_npu.version.cann` 仅在运行时可用，不写入编译时静态信息

2. **依赖CANN安装**：需要正确安装并配置CANN环境（ASCEND_HOME_PATH等）

3. **None值处理**：调用方需处理返回None的情况
   ```python
   # 推荐写法
   cann_ver = getattr(torch_npu.version, "cann", None)
   if cann_ver:
       # 使用cann_ver
   ```

4. **向后兼容性**：旧代码中访问 `torch.version.cann` 将不再工作（AttributeError），需要迁移到 `torch_npu.version.cann`

### 3.3 迁移指南

| 旧API | 新API |
|------|------|
| `torch.version.cann` | `torch_npu.version.cann` |

---

## 4. 测试方案

### 4.1 单元测试用例设计

#### 4.1.1 版本注入测试

```python
def test_cann_version_injection():
    """验证CANN版本正确注入到torch_npu.version"""
    import torch_npu

    # 验证属性存在
    assert hasattr(torch_npu.version, "cann")

    # 验证值类型（str或None）
    cann = torch_npu.version.cann
    assert cann is None or isinstance(cann, str)
```

#### 4.1.2 错误处理测试

```python
def test_cann_version_injection_failure():
    """验证pybind调用失败时的降级行为"""
    with unittest.mock.patch('torch_npu.npu.utils.get_cann_version') as mock:
        mock.side_effect = RuntimeError("Mock failure")

        # 重新加载模块（需隔离环境）
        # 验证: torch_npu.version.cann == None
        # 验证: 发出RuntimeWarning
```

#### 4.1.3 集成测试

```python
def test_codecache_system_info():
    """验证codecache正确读取CANN版本"""
    from torch_npu._inductor.codecache import CacheBase

    system = CacheBase.get_system()
    assert "version" in system
    assert "cann" in system["version"]
    assert system["version"]["cann"] == torch_npu.version.cann
```

### 4.2 测试覆盖范围

| 测试类型 | 覆盖场景 | 位置 |
|---------|---------|------|
| 单元测试 | 版本注入、错误处理 | `test/_inductor/test_codecache.py` |
| 集成测试 | codecache集成 | `test/_inductor/test_codecache.py` |
| 回归测试 | 环境信息收集 | `test/utils/test_collect_env.py` |

### 4.3 测试文件变更

```diff
diff --git a/test/_inductor/test_codecache.py b/test/_inductor/test_codecache.py
-        self.assertEqual(system1["version"]["cann"], torch.version.cann)
+        self.assertEqual(system1["version"]["cann"], torch_npu.version.cann)
```

---

## 5. 影响范围

### 5.1 修改文件清单

| 文件 | 变更类型 | 说明 |
|-----|---------|------|
| `torch_npu/_runtime_versions.py` | 新增 | 版本注入核心模块 |
| `torch_npu/__init__.py` | 修改 | 调用新的注入函数 |
| `torch_npu/utils/__init__.py` | 修改 | 移除旧的导出 |
| `torch_npu/utils/collect_env.py` | 修改 | 更新get_cann_version() |
| `torch_npu/_inductor/codecache.py` | 修改 | 更新版本读取路径 |
| `test/_inductor/test_codecache.py` | 修改 | 更新测试断言 |

### 5.2 API兼容性

> **破坏性变更**: `torch.version.cann` 已移除，请使用 `torch_npu.version.cann`

---

*RFC版本: 1.0*
*Commit: db96fe0df*
*日期: 2026-02-27*
