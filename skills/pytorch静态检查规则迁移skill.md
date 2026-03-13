# PyTorch 静态检查规则迁移 Skill

本文档描述将 PyTorch 官方的 Linter 规则迁移到 pytorch-npu 项目的完整流程。

## 适用场景

当需要将 PyTorch 官方的某个 Linter 规则迁移到 pytorch-npu 项目时，按照本文档的流程执行。

## 前置条件

- 已克隆 PyTorch 官方仓库（通常位于 `~/workspace/pytorch/pytorch`）
- 已克隆 pytorch-npu 仓库（通常位于 `~/workspace/pytorch-npu`）
- 已安装 lintrunner 工具

## 完整流程

### 阶段一：分析 PyTorch 源码中的规则

#### 1.1 定位规则配置

在 PyTorch 仓库中查找目标规则的配置：

```bash
# 在 .lintrunner.toml 中搜索规则定义
grep -A 20 "code = '<RULE_NAME>'" /path/to/pytorch/.lintrunner.toml
```

**输出示例**：
```toml
[[linter]]
code = 'C10_NODISCARD'
include_patterns = ['**/*.cpp', '**/*.h']
exclude_patterns = ['torch/headeronly/macros/Macros.h']
command = [
    'python3',
    'tools/linter/adapters/grep_linter.py',
    '--pattern=C10_NODISCARD',
    '--linter-name=C10_NODISCARD',
    '--error-name=deprecated C10_NODISCARD macro',
    '--replace-pattern=s/C10_NODISCARD/[[nodiscard]]/',
    '--error-description=Deprecated macro, use [[nodiscard]] directly',
    '--',
    '@{{PATHSFILE}}'
]
```

#### 1.2 分析规则原理

**需要确认的信息**：

| 维度 | 说明 | 查找方法 |
|------|------|----------|
| 规则目的 | 规则要检测什么问题 | 阅读 `--error-description` 和相关文档 |
| 检测模式 | grep 正则表达式 | `--pattern` 参数 |
| 自动修复 | 是否支持自动修复 | `--replace-pattern` 参数 |
| 文件范围 | 检查哪些文件 | `include_patterns` 和 `exclude_patterns` |
| 适配器实现 | linter 的实现代码 | `tools/linter/adapters/` 目录 |

#### 1.3 查找相关源码定义

```bash
# 查找宏定义或相关代码
grep -rn "define C10_NODISCARD" /path/to/pytorch/

# 查找标准替代方案的使用
grep -rn "\[\[nodiscard\]\]" /path/to/pytorch/ --include="*.h" --include="*.cpp" | head -20
```

**关键文件**：
- `torch/headeronly/macros/Macros.h` - 宏定义位置
- `c10/macros/Macros.h` - c10 核心宏定义

#### 1.4 阅读 PyTorch 官方文档

```bash
# 查找相关文档
cat /path/to/pytorch/doc/CODE_STATIC_ANALYSIS.md | grep -A 10 "<RULE_NAME>"
```

---

### 阶段二：分析 pytorch-npu 源码现状

#### 2.1 检查规则是否已存在

```bash
# 检查 .lintrunner.toml 中是否已有该规则
grep "code = '<RULE_NAME>'" /path/to/pytorch-npu/.lintrunner.toml
```

**判断逻辑**：
- 如果已存在 → 分析是否需要更新，否则跳过迁移
- 如果不存在 → 继续分析是否需要迁移

#### 2.2 检查适配器是否存在

```bash
# 检查 linter 适配器目录
ls /path/to/pytorch-npu/tools/linter/adapters/

# 如果规则使用 grep_linter，确认适配器存在
ls /path/to/pytorch-npu/tools/linter/adapters/grep_linter.py
```

#### 2.3 分析源码中的使用情况

```bash
# 搜索目标模式在 pytorch-npu 源码中的使用
grep -rn "<PATTERN>" /path/to/pytorch-npu/torch_npu/ --include="*.cpp" --include="*.h"

# 示例：搜索 C10_NODISCARD 使用
grep -rn "C10_NODISCARD" /path/to/pytorch-npu/ --include="*.cpp" --include="*.h"

# 搜索标准替代方案的使用（了解现状）
grep -rn "\[\[nodiscard\]\]" /path/to/pytorch-npu/ --include="*.cpp" --include="*.h"
```

#### 2.4 统计使用数量

```bash
# 统计使用次数
grep -r "<PATTERN>" /path/to/pytorch-npu/torch_npu/csrc --include="*.cpp" --include="*.h" | wc -l

# 列出使用文件
grep -rl "<PATTERN>" /path/to/pytorch-npu/torch_npu/ --include="*.cpp" --include="*.h"
```

#### 2.5 分析依赖关系

```bash
# 检查 pytorch-npu 对相关库的依赖
grep -rn "#include.*c10/" /path/to/pytorch-npu/torch_npu/ --include="*.cpp" --include="*.h" | head -30
```

---

### 阶段三：给出迁移决策

#### 3.1 决策矩阵

基于阶段一和阶段二的分析，填写以下决策矩阵：

| 维度 | 分析结果 | 说明 |
|------|----------|------|
| PyTorch 规则目的 | | 规则要解决什么问题 |
| pytorch-npu 是否有类似问题 | 是/否 | 是否存在相同的代码问题 |
| 源码使用情况 | 数量 + 文件列表 | 目标模式的使用情况 |
| 标准替代方案使用 | 数量 + 文件列表 | 是否已开始使用标准方案 |
| 依赖关系 | 依赖程度 | pytorch-npu 是否依赖相关库 |

#### 3.2 决策结论模板

**情况 A：推荐迁移**

> 虽然原文档（lint-comparison.md）认为 pytorch-npu 不独立维护相关库，但项目中存在使用 `<PATTERN>` 的代码，应推动使用 C++标准属性，提升代码现代化水平。

**情况 B：不推荐迁移**

> 该规则是 PyTorch 核心专用，pytorch-npu 没有相关代码路径，不需要添加。

**情况 C：需要定制**

> 该规则需要适配 pytorch-npu 的特定场景，修改检测模式和错误描述后迁移。

---

### 阶段四：执行迁移适配

#### 4.1 修复源码中的问题

对于支持自动修复的规则，直接修复源码：

```bash
# 方法一：手动编辑（推荐，更精确）
# 编辑目标文件，将旧模式替换为新模式

# 方法二：使用 sed 批量替换（谨慎使用）
sed -i 's/C10_NODISCARD/[[nodiscard]]/g' /path/to/pytorch-npu/torch_npu/csrc/**/*.cpp
```

#### 4.2 添加 Linter 规则配置

编辑 `/path/to/pytorch-npu/.lintrunner.toml`，添加规则配置：

```toml
# =============================================================================
# <规则类别> Linters
# =============================================================================

# <优先级> Priority: <规则说明>
[[linter]]
code = '<RULE_NAME>'
include_patterns = [
    'torch_npu/csrc/**/*.cpp',
    'torch_npu/csrc/**/*.h',
]
exclude_patterns = [
    'third_party/**',
]
command = [
    'python3',
    'tools/linter/adapters/grep_linter.py',
    '--pattern=<PATTERN>',
    '--linter-name=<RULE_NAME>',
    '--error-name=<ERROR_NAME>',
    '--replace-pattern=s/<PATTERN>/<REPLACEMENT>/g',
    '--error-description=<DESCRIPTION>',
    '--',
    '@{{PATHSFILE}}'
]
is_formatter = true  # 如果支持自动修复
```

#### 4.3 更新 lint-comparison.md 文档

编辑 `/path/to/pytorch-npu/docs/lint-comparison.md`：

1. 更新统计数据（Linter 数量）
2. 从"不建议添加"列表中移除已迁移的规则（如有）
3. 添加规则说明

#### 4.4 验证规则生效

```bash
cd /path/to/pytorch-npu

# 初始化 linter（如需要）
lintrunner init

# 测试规则
lintrunner --take <RULE_NAME>

# 如果有发现问题，确认能正确检测
# 创建测试文件验证
echo "<PATTERN> int test_function();" > /tmp/test_rule.cpp
lintrunner --take <RULE_NAME> /tmp/test_rule.cpp
```

---

### 阶段五：创建规则文档

#### 5.1 文档模板

创建 `/path/to/pytorch-npu/docs/lint-rules/<RULE_NAME>.md`：

```markdown
# <RULE_NAME> 规则详解

## 1. 规则概述

| 属性 | 值 |
|------|-----|
| 规则代码 | `<RULE_NAME>` |
| 优先级 | <High/Medium/Low> Priority |
| 规则类型 | <规则类型> |
| 来源 | PyTorch 官方规则，pytorch-npu 迁移 |
| 支持自动修复 | 是/否 |

**规则目的**：<规则目的描述>

## 2. 规则原理

### 2.1 <相关背景知识>

<解释规则相关的技术背景>

### 2.2 为什么需要这个规则

| 原因 | 说明 |
|------|------|
| <原因1> | <说明> |
| <原因2> | <说明> |

## 3. pytorch-npu 迁移分析

### 3.1 迁移前的代码现状

| 文件 | 使用方式 |
|------|----------|
| <文件路径:行号> | <具体使用> |

### 3.2 迁移决策依据

<解释为什么决定迁移或不迁移>

### 3.3 执行的迁移

```cpp
// 迁移前
<OLD_CODE>

// 迁移后
<NEW_CODE>
```

## 4. 架构图

```
<ASCII 架构图说明检测流程>
```

## 5. 正确用法示例

### 5.1 错误用法

```cpp
// ❌ 错误：<错误说明>
<ERROR_CODE>
```

### 5.2 正确用法

```cpp
// ✅ 正确：<正确说明>
<CORRECT_CODE>
```

## 6. 与 PyTorch 官方规则对比

| 维度 | PyTorch 官方 | pytorch-npu |
|------|-------------|-------------|
| 规则代码 | `<RULE_NAME>` | `<RULE_NAME>` |
| 检查范围 | <范围> | <范围> |
| 排除文件 | <排除列表> | <排除列表> |
| 自动修复 | 是/否 | 是/否 |

## 7. 配置位置

规则定义在 `.lintrunner.toml` 文件中：

```toml
<规则配置>
```

## 8. 本地使用

```bash
# 初始化 linter
lintrunner init

# 只检查本规则
lintrunner --take <RULE_NAME>

# 自动修复
lintrunner -a --take <RULE_NAME>

# 增量检查
lintrunner -m origin/main --take <RULE_NAME>
```

## 9. 相关规则

| 规则 | 说明 |
|------|------|
| <RELATED_RULE> | <说明> |

## 10. 参考资料

- <相关文档链接>
```

#### 5.2 更新规则索引

编辑 `/path/to/pytorch-npu/docs/lint-rules/README.md`，添加新规则到列表：

```markdown
### <规则类别>

| 规则 | 说明 | 优先级 |
|------|------|--------|
| [<RULE_NAME>](./<RULE_NAME>.md) | <说明> | <优先级> |
```

---

### 阶段六：提交到远端

#### 6.1 检查变更

```bash
cd /path/to/pytorch-npu

# 查看变更文件
git status

# 查看变更详情
git diff --stat
```

#### 6.2 暂存文件

```bash
# 暂存所有相关文件
git add .lintrunner.toml
git add docs/lint-comparison.md
git add docs/lint-rules/README.md
git add docs/lint-rules/<RULE_NAME>.md
git add <修改的源码文件>
```

#### 6.3 创建提交

```bash
git commit -m "$(cat <<'EOF'
feat(lint): 添加 <RULE_NAME> 规则，<简要说明>

- 添加 <RULE_NAME> linter 规则，检测并自动修复 <PATTERN> 使用
- 将源码中的 <PATTERN> 替换为 <REPLACEMENT>
- 添加 docs/lint-rules/<RULE_NAME>.md 规则详解文档
- 更新 lint-comparison.md 和 lint-rules/README.md 文档

Co-Authored-By: Claude Opus 4.6 <noreply@anthropic.com>
EOF
)"
```

#### 6.4 推送到远端

```bash
# 推送到远端
git push origin master

# 验证推送状态
git status
git log --oneline -3
```

---

## 完整示例：C10_NODISCARD 规则迁移

### 阶段一：PyTorch 源码分析

```bash
# 1. 查找规则配置
grep -A 20 "code = 'C10_NODISCARD'" ~/workspace/pytorch/pytorch/.lintrunner.toml

# 2. 查找宏定义
grep -rn "define C10_NODISCARD" ~/workspace/pytorch/pytorch/
# 输出：torch/headeronly/macros/Macros.h:128:#define C10_NODISCARD [[nodiscard]]

# 3. 分析规则目的
# C10_NODISCARD 是兼容性宏，推荐直接使用 C++17 标准属性 [[nodiscard]]
```

### 阶段二：pytorch-npu 源码分析

```bash
# 1. 检查规则是否存在
grep "code = 'C10_NODISCARD'" ~/workspace/pytorch-npu/.lintrunner.toml
# 输出：无（规则不存在）

# 2. 检查适配器
ls ~/workspace/pytorch-npu/tools/linter/adapters/grep_linter.py
# 输出：文件存在

# 3. 搜索使用情况
grep -rn "C10_NODISCARD" ~/workspace/pytorch-npu/ --include="*.cpp" --include="*.h"
# 输出：torch_npu/csrc/distributed/Init.cpp:66:    C10_NODISCARD T* get() const noexcept {

# 4. 搜索标准方案使用
grep -rn "\[\[nodiscard\]\]" ~/workspace/pytorch-npu/ --include="*.cpp" --include="*.h"
# 输出：torch_npu/csrc/core/npu/CachingHostAllocator.cpp:552:    [[nodiscard]] size_t size() const
```

### 阶段三：迁移决策

**决策矩阵**：

| 维度 | 分析结果 |
|------|----------|
| PyTorch 规则目的 | 推动使用 C++17 标准 [[nodiscard]] |
| pytorch-npu 是否有类似问题 | 是，存在 1 处使用 |
| 源码使用情况 | 1 处（Init.cpp:66） |
| 标准替代方案使用 | 1 处（CachingHostAllocator.cpp:552） |
| 依赖关系 | 深度依赖 c10 库 |

**结论**：推荐迁移。虽然不独立维护 c10，但项目中存在使用，应推动使用标准属性。

### 阶段四：执行迁移

```bash
# 1. 修复源码
# 编辑 torch_npu/csrc/distributed/Init.cpp
# 将 C10_NODISCARD 替换为 [[nodiscard]]

# 2. 添加规则配置到 .lintrunner.toml

# 3. 更新 lint-comparison.md

# 4. 验证规则
lintrunner --take C10_NODISCARD
```

### 阶段五：创建文档

创建 `docs/lint-rules/C10_NODISCARD.md`，更新 `docs/lint-rules/README.md`。

### 阶段六：提交推送

```bash
git add .lintrunner.toml docs/lint-comparison.md docs/lint-rules/README.md \
        docs/lint-rules/C10_NODISCARD.md torch_npu/csrc/distributed/Init.cpp

git commit -m "$(cat <<'EOF'
feat(lint): 添加 C10_NODISCARD 规则，推动使用 C++17 标准属性

- 添加 C10_NODISCARD linter 规则，检测并自动修复 C10_NODISCARD 宏使用
- 将源码中的 C10_NODISCARD 替换为 [[nodiscard]] 标准属性
- 添加 docs/lint-rules/C10_NODISCARD.md 规则详解文档
- 更新 lint-comparison.md 和 lint-rules/README.md 文档

Co-Authored-By: Claude Opus 4.6 <noreply@anthropic.com>
EOF
)"

git push origin master
```

---

## 附录

### A. 常用命令速查

| 命令 | 说明 |
|------|------|
| `lintrunner init` | 初始化 linter |
| `lintrunner` | 运行所有检查 |
| `lintrunner --take <RULE>` | 只运行指定规则 |
| `lintrunner -a` | 自动修复 |
| `lintrunner -m origin/main` | 增量检查 |

### B. PyTorch Linter 规则分类

| 分类 | 规则示例 |
|------|----------|
| Python 代码检查 | FLAKE8, RUFF, PYFMT, PYREFLY |
| C/C++ 代码检查 | CLANGFORMAT, CLANGTIDY |
| C++ 现代化检查 | C10_NODISCARD, C10_UNUSED |
| CUDA API 检查 | RAWCUDA, RAWCUDADEVICE |
| PyTorch 核心专用 | NATIVEFUNCTIONS, PYBIND11_INCLUDE |
| 通用检查 | NEWLINE, SHELLCHECK, ACTIONLINT |

### C. 迁移优先级判断

| 优先级 | 判断标准 |
|--------|----------|
| 高 | pytorch-npu 存在相关问题，影响代码质量 |
| 中 | 可以提升代码规范性，但非必须 |
| 低 | PyTorch 核心专用，pytorch-npu 不需要 |

### D. 相关文档

- [PyTorch 代码静态检查能力详解](../doc/CODE_STATIC_ANALYSIS.md)
- [pytorch-npu 代码静态检查指南](./docs/code_linting_guide.md)
- [PyTorch 与 pytorch-npu Linter 规则对比](./docs/lint-comparison.md)
- [lintrunner 官方文档](https://github.com/suo/lintrunner)