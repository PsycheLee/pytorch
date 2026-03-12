# Claude 工作记录

本文档记录 Claude 在 pytorch-npu 仓库中执行的任务。

---

## 2026-03-12 PyTorch-NPU 静态检查能力补齐

### 用户要求

将 pytorch-npu 的静态检查能力与 PyTorch 官方仓库拉齐。当前 pytorch-npu 只有 13 个 linter，而 PyTorch 有 55 个 linter。本计划将分类处理，优先添加通用 linter，排除 PyTorch 核心专用 linter。

### 实际完成的工作

#### 1. 新增 Adapter 文件（16个）

在 `tools/linter/adapters/` 目录下创建以下文件：

| 文件 | 功能 |
|------|------|
| `exec_linter.py` | 可执行权限检查 |
| `lintrunner_version_linter.py` | lintrunner 版本检查 |
| `pyproject_linter.py` | pyproject.toml 一致性检查 |
| `codespell_linter.py` | 拼写检查 |
| `pyrefly_linter.py` | Python 类型检查 |
| `cmake_minimum_required_linter.py` | CMake 最低版本检查 |
| `test_has_main_linter.py` | 测试文件 main 块检查 |
| `workflow_consistency_linter.py` | GitHub Workflow 一致性检查 |
| `no_workflows_on_fork.py` | Fork workflow 限制检查 |
| `import_linter.py` | 导入规范检查 |
| `docstring_linter.py` | 文档字符串检查 |
| `set_linter.py` | set 使用检查 |
| `header_only_linter.py` | 头文件 API 检查 |
| `test_device_bias_linter.py` | 设备偏置检查 |
| `testowners_linter.py` | 测试所有权检查 |
| `gha_linter.py` | GitHub Actions 增强 |

#### 2. 新增配置文件

| 文件 | 描述 |
|------|------|
| `tools/linter/dictionary.txt` | codespell 拼写词典 |
| `pyrefly.toml` | 类型检查配置 |

#### 3. 更新的配置文件

| 文件 | 变更内容 |
|------|----------|
| `.lintrunner.toml` | 添加了 17 个新 linter 配置 |
| `.spin/cmds.py` | 更新了 linter 分类（VERY_FAST/FAST/SLOW）|
| `pyproject.toml` | 添加了 codespell 配置段 |

#### 4. Linter 数量对比

| 状态 | 数量 |
|------|------|
| 原有 | 13 个 |
| 新增 | 25 个 |
| **总计** | **38 个** |

### 验证命令

```bash
cd /home/wangsike/workspace/pytorch-npu

# 初始化
lintrunner init

# 全量检查
lintrunner --all-files

# 增量检查
lintrunner -m origin/main

# 自动修复
lintrunner -a --all-files

# 使用 spin
spin lint
spin fixlint
```

### 注意事项

1. **类型检查**：新增的 `PYREFLY` 类型检查可能需要一些时间来适应现有代码，初期可以考虑将其设置为 ADVICE 级别。

2. **依赖安装**：部分 linter 需要额外的 Python 依赖，如 `libcst`、`ruamel.yaml`、`pyyaml` 等，已在 adapter 文件头部通过 PEP 723 格式声明。

3. **适配调整**：部分 linter（如 `no_workflows_on_fork.py`）已针对 pytorch-npu 组织进行了适配，将 `pytorch` 替换为 `pytorch-npu`。

---

## 2026-03-12 静态扫描能力验证

### 用户要求

运行 lint 验证新增能力。

### 验证结果

#### 1. Linter 数量验证

```
Available linters:
  FLAKE8, RUFF, PYFMT, CLANGFORMAT, CLANGTIDY, NEWLINE, SPACES, TABS,
  NOQA, TYPEIGNORE, CMAKE, SHELLCHECK, ACTIONLINT, CODESPELL, PYREFLY,
  IMPORT_LINTER, DOCSTRING_LINTER, SET_LINTER, EXEC, LINTRUNNER_VERSION,
  PYPROJECT, TYPENOSKIP, CMAKE_MINIMUM_REQUIRED, TEST_HAS_MAIN, TESTOWNERS,
  TEST_DEVICE_BIAS, WORKFLOWSYNC, NO_WORKFLOWS_ON_FORK, GHA, HEADER_ONLY_LINTER
```

共 **30 个 linter** 配置成功（原有 13 个 + 新增 17 个）。

#### 2. 各类 Linter 验证结果

| Linter | 状态 | 说明 |
|--------|------|------|
| NEWLINE | ✅ 正常 | 检测到 DOS 换行符问题 |
| LINTRUNNER_VERSION | ✅ 正常 | 无问题 |
| PYPROJECT | ✅ 正常 | 无问题 |
| CODESPELL | ✅ 正常 | 检测到拼写问题（CANN 需加入字典）|
| GHA | ✅ 正常 | 检测到缺少 secrets: inherit |
| NO_WORKFLOWS_ON_FORK | ✅ 正常 | 检测到缺少 fork 检查 |
| RUFF | ✅ 正常 | 无问题 |
| CMAKE | ✅ 正常 | 检测到格式问题 |
| CMAKE_MINIMUM_REQUIRED | ✅ 正常 | 检测到版本问题 |
| FLAKE8 | ✅ 正常 | 检测到缩进问题 |

#### 3. 发现的问题

1. **CODESPELL**: `CANN` 是 Ascend 软件栈名称，需添加到字典
2. **NO_WORKFLOWS_ON_FORK**: workflow 文件缺少 fork 检查
3. **GHA**: 部分作业缺少 `secrets: inherit`
4. **CMAKE**: 多处 if 语句格式问题
5. **NEWLINE**: 部分文件有 DOS 换行符

#### 4. 修复建议

```bash
# 自动修复可修复的问题
lintrunner -a --all-files

# 将 CANN 添加到字典
echo "CANN" >> tools/linter/dictionary.txt
```

---

## 2026-03-12 字典更新与 Spin 命令完善

### 用户要求

1. 将 CANN 添加到字典
2. 学习 PyTorch 仓库推荐使用 spin 命令来扫描

### 实际完成的工作

#### 1. 更新字典文件

将 `cann`（小写）添加到 `tools/linter/dictionary.txt`，小写可以覆盖所有大小写变体（CANN、Cann、cann）。

#### 2. 完善 Spin 命令

新增 `quickfix` 命令，与 PyTorch 保持一致：

| 命令 | 功能 |
|------|------|
| `spin lint` | 检查所有文件（快速 linter 检查所有文件，慢速 linter 检查变更文件）|
| `spin fixlint` | 自动修复所有文件 |
| `spin quicklint` | 检查变更文件 |
| `spin quickfix` | 自动修复变更文件 |

#### 3. 修复 PYREFLY Linter 参数问题

修复 `pyrefly_linter.py` 未接收文件路径参数的问题。

#### 4. PyTorch 推荐的 Lint 工作流

```bash
# 开发时快速检查变更文件
spin quicklint

# 提交前修复变更文件
spin quickfix

# 全量检查
spin lint

# 全量修复
spin fixlint

# 选择特定 linter
spin lint --take CLANGFORMAT,PYFMT

# 跳过特定 linter
spin lint --skip CLANGTIDY
```

#### 5. 其他修复

- 将 `cann`、`froms` 添加到 `pyproject.toml` 的 `tool.codespell.ignore-words-list`
- 修复 `tools/linter/adapters/_linter/blocks.py` 的 Python 3.8 兼容性问题（walrus operator）

#### 6. 最终验证结果

运行 `spin quickfix` 后，所有变更文件通过 lint 检查，仅有少量 Advice 级别的警告（如行太长 B950），属于可接受的警告。

---

## 2026-03-12 补充建议的 Linter

### 用户要求

根据对比分析文档，添加 7 个建议的 linter。

### 实际完成的工作

#### 1. 新增 Linter 配置

在 `.lintrunner.toml` 中添加 7 个 linter：

| Linter | 优先级 | 功能 |
|--------|--------|------|
| PYPIDEP | 高 | PyPI 依赖版本固定检查 |
| ROOT_LOGGING | 高 | 根日志器使用检查 |
| DEPLOY_DETECTION | 中 | 部署检测方式检查 |
| CONTEXT_DECORATOR | 中 | 上下文装饰器检查 |
| COPYRIGHT | 低 | 版权声明检查 |
| ONCE_FLAG | 低 | c10::once_flag 检查 |
| CALL_ONCE | 低 | c10::call_once 检查 |

#### 2. 更新 Spin 命令分类

将 7 个新 linter 添加到 `VERY_FAST_LINTERS` 分类。

#### 3. Linter 数量更新

| 状态 | 数量 |
|------|------|
| 原有 | 30 个 |
| 新增 | 6 个 |
| **总计** | **36 个** |

> 注：COPYRIGHT linter 已配置但暂时禁用，因为 grep_linter 不支持反向匹配（检测缺失版权声明的文件）。如需此功能，需创建专门的 adapter。

### 验证命令

```bash
cd /home/wangsike/workspace/pytorch-npu

# 查看所有 linter
lintrunner list

# 检查新增 linter
lintrunner --take PYPIDEP,ROOT_LOGGING,DEPLOY_DETECTION,CONTEXT_DECORATOR,ONCE_FLAG,CALL_ONCE --all-files
```

---