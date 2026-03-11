# 代码静态检查使用指南

本文档面向所有开发者，包括新手。我们将从零开始，一步步教你如何使用代码静态检查工具。

## 目录

- [快速开始（新手必读）](#快速开始新手必读)
- [输出解读](#输出解读)
- [常见问题修复](#常见问题修复)
- [高级用法](#高级用法)
- [常见问题 FAQ](#常见问题-faq)

---

## 快速开始（新手必读）

### 第一步：安装工具

打开终端，在项目根目录执行：

```bash
pip install spin uv
```

### 第二步：运行检查

```bash
spin lint
```

首次运行会自动下载必要的工具（需要几分钟），下载完成后会显示检查结果。

### 第三步：理解结果

检查完成后，你会看到类似这样的输出：

```
>>> Lint for torch_npu/__init__.py:

  Warning (RUFF) W291
    Trailing whitespace.
```

这表示：
- **文件**：`torch_npu/__init__.py`
- **问题类型**：`W291`（尾随空格）
- **严重程度**：警告（Warning）

### 第四步：自动修复

大多数格式问题可以自动修复：

```bash
spin fixlint
```

修复后再次运行 `spin lint` 确认问题已解决。

---

## 常用命令速查

### 检查单个文件

```bash
spin lint -- 文件路径

# 示例
spin lint -- torch_npu/__init__.py
```

### 修复单个文件

```bash
spin fixlint -- 文件路径

# 示例
spin fixlint -- torch_npu/__init__.py
```

### 命令说明

| 命令 | 含义 |
|------|------|
| `spin lint` | 检查所有文件 |
| `spin lint -- 文件路径` | 只检查指定文件 |
| `spin fixlint` | 修复所有文件 |
| `spin fixlint -- 文件路径` | 只修复指定文件 |
| `--` | 分隔符，表示后面是文件路径 |

### 完整流程示例

```bash
# 1. 检查单个文件
spin lint -- torch_npu/__init__.py

# 2. 自动修复
spin fixlint -- torch_npu/__init__.py

# 3. 验证修复成功
spin lint -- torch_npu/__init__.py
# 输出 "ok No lint issues." 表示修复成功
```

---

## 输出解读

### 输出格式说明

```
>>> Lint for 文件路径:

  类型 (Linter名称) 错误代码
    错误描述

    >>> 行号  | 原始内容
         修复后 | 修复内容
```

### 示例解读

```
>>> Lint for torch_npu/__init__.py:

  Warning (RUFF) W291
    Trailing whitespace.
    See https://beta.ruff.rs/docs/rules/

         59  |    + pta_error(ErrCode.NOT_FOUND)
    >>> 60  |raise
```

**解读：**
| 字段 | 含义 |
|------|------|
| `torch_npu/__init__.py` | 有问题的文件 |
| `Warning` | 这是一个警告（不影响运行，但建议修复） |
| `RUFF` | 检测工具名称 |
| `W291` | 错误代码（可在网上搜索具体含义） |
| `Trailing whitespace` | 行尾有多余的空格 |
| 第 59 行 | 问题所在行（箭头指向） |

### 严重程度说明

| 级别 | 含义 | 建议 |
|------|------|------|
| **Error** | 错误，可能导致问题 | 必须修复 |
| **Warning** | 警告，代码可运行但不规范 | 建议修复 |

---

## 常见问题修复

### 1. 换行符问题 (NEWLINE)

**错误信息：**
```
Error (NEWLINE) DOS newline
DOS newline found.
```

**原因：** 文件使用了 Windows 换行符（CRLF），应该使用 Unix 换行符（LF）。

**修复方法：**
```bash
# 自动修复
spin fixlint -- --take NEWLINE

# 或使用 git 配置自动转换
git config --global core.autocrlf input
```

---

### 2. 尾随空格 (W291)

**错误信息：**
```
Warning (RUFF) W291
Trailing whitespace.
```

**原因：** 行末尾有多余的空格。

**示例：**
```python
# 错误：行末有空格
print("hello")

# 正确：行末无空格
print("hello")
```

**修复方法：**
```bash
spin fixlint
```

---

### 3. 行太长 (E501)

**错误信息：**
```
Error (RUFF) E501
Line too long
```

**原因：** 一行代码超过了 88 个字符。

**修复方法：**
```python
# 错误：一行太长
result = some_function(arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9, arg10)

# 正确：分成多行
result = some_function(
    arg1, arg2, arg3, arg4, arg5,
    arg6, arg7, arg8, arg9, arg10
)
```

---

### 4. 未使用的导入 (F401)

**错误信息：**
```
Error (RUFF) F401
`import os` imported but unused
```

**原因：** 导入了模块但没有使用。

**修复方法：**
```python
# 错误
import os  # 没有使用

def hello():
    print("hello")

# 正确：删除未使用的导入
def hello():
    print("hello")
```

---

### 5. 缺少空行 (E302 / E305)

**错误信息：**
```
Error (RUFF) E302
Expected 2 blank lines
```

**原因：** 函数或类之间缺少空行。

**修复方法：**
```python
# 错误
def func1():
    pass
def func2():
    pass

# 正确：函数之间有 2 个空行
def func1():
    pass


def func2():
    pass
```

---

### 6. Tab 和空格混用 (TABS)

**错误信息：**
```
Error (TABS)
This line has tabs; please replace them with spaces.
```

**原因：** 代码中混用了 Tab 和空格，应该统一使用空格（4个空格为一级缩进）。

**修复方法：**
```bash
spin fixlint -- --take TABS
```

---

## 高级用法

### 只检查特定文件

```bash
spin lint -- -- torch_npu/__init__.py
```

### 只运行特定检查器

```bash
# 只检查 Python 格式问题
spin lint -- --take RUFF

# 只检查换行符
spin lint -- --take NEWLINE
```

### 跳过某些检查

```bash
# 跳过较慢的 CLANGTIDY 检查
spin lint -- --skip CLANGTIDY
```

### 只检查修改的文件

```bash
# 检查相对于 main 分支的变更
spin quicklint
```

---

## 常见问题 FAQ

### Q1: `spin lint` 报错 "Missing linters"，怎么办？

**答：** 这只是警告，不影响使用。表示配置文件和实际 linter 不完全匹配，可以忽略。

---

### Q2: 工具下载很慢或失败，怎么办？

**答：** 需要从国外服务器下载工具，可能需要代理：

```bash
# 设置代理
export HTTPS_PROXY=http://your-proxy:port

# 重新运行
spin lint
```

---

### Q3: 自动修复后代码出问题了，怎么恢复？

**答：** 使用 git 恢复：

```bash
# 查看改动
git diff

# 恢复所有改动
git checkout -- .

# 恢复特定文件
git checkout -- torch_npu/__init__.py
```

---

### Q4: 检查通过后还需要做什么？

**答：**
1. 确保代码能正常运行
2. 提交代码前再次运行 `spin lint`
3. 解决所有 Error，Warning 也尽量修复

---

### Q5: 我只想检查 Python 文件，怎么跳过 C++ 检查？

**答：**
```bash
spin lint -- --take RUFF,FLAKE8,PYFMT
```

---

## 速查表

```bash
# === 安装 ===
pip install spin uv

# === 日常使用 ===
spin lint          # 检查代码
spin fixlint       # 自动修复
spin quicklint     # 只检查变更文件

# === 指定文件/检查器 ===
spin lint -- --take RUFF                    # 只检查 Python 格式
spin lint -- -- file.py                     # 检查特定文件
spin lint -- --skip CLANGTIDY               # 跳过 C++ 检查
spin fixlint -- --take NEWLINE              # 只修复换行符问题

# === 恢复修改 ===
git checkout -- .                           # 恢复所有文件
```

---

## 遇到问题？

如果本指南没有解决你的问题：

1. 查看错误信息中的链接（如 `See https://beta.ruff.rs/docs/rules/`）
2. 搜索错误代码（如 `RUFF W291`）
3. 提交 Issue 或询问项目维护者