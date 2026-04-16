# Ascend PyTorch

> [English](./OVERVIEW.md) | 中文

## 快速参考

- PTA 由 [Ascend PyTorch community](https://www.hiascend.com/developer/software/ai-frameworks/pytorch) 维护

- 从哪里获取帮助

   - [AscendHub 镜像仓库](https://www.hiascend.com/developer/ascendhub)
   - [PTA 文档](https://www.hiascend.com/document/detail/zh/Pytorch/730/index/index.html)
   - [昇腾开发者社区](https://www.hiascend.com/developer)
   - [问题反馈](https://gitcode.com/Ascend/pytorch/issues)

---

## Ascend PyTorch

Ascend Extension for PyTorch插件是基于昇腾的深度学习适配框架，使昇腾NPU可以支持PyTorch框架，为PyTorch框架的使用者提供昇腾AI处理器的超强算力。

---

## 支持的Tags 及 Dockerfile 使用方法

### Tag规范

Tag 遵循以下格式：

```
<PTA版本号>-<硬件信息（芯片）>-<操作系统>-<Python版本>-<系统架构>
```

### 构建参数选择参考地址

1. torch_npu 官方发布版本 / 补丁版本查询

    https://gitcode.com/Ascend/pytorch/releases

2. CANN 基础镜像仓库（镜像标签、版本、系统查询）

    https://quay.io/repository/ascend/cann?tab=tags

### 构建参数

| 参数                    | 说明                               | 必填 | 参考来源              | 示例值                                                |
|-----------------------|----------------------------------|----|-------------------|----------------------------------------------------|
| CANN_VERSION          | 昇腾 CANN 工具包版本                    | 是  | CANN 基础镜像仓库       | 8.5.1                                              |
| CHIP_ARCH             | 昇腾芯片架构标识                         | 是  | CANN 镜像标签规则       | 910b / 310p / a3                                   |
| OS                    | 基础镜像操作系统                         | 是  | CANN 镜像标签规则       | ubuntu / openeuler                                 |
| OS_VERSION            | 操作系统版本                           | 是  | CANN 镜像标签规则       | 22.04 / 24.03                                      |
| PY_VERSION            | 基础镜像内置 Python 版本                 | 是  | CANN 镜像标签规则       | 3.11                                               |
| ARCH                  | 宿主机硬件架构                          | 是  | 环境硬件              | arm / x86                                          |
| PY_TAG                | Python 包 ABI 标签（cp + 版本号）        | 是  | 与 PY_VERSION 严格匹配 | cp311 (PY3.11) / cp310 (PY3.10)                    |
| TORCH_NPU_RELEASE_TAG | torch_npu 官方发布 Tag（含 pytorch 版本） | 是  | PTA 仓库发行版         | v26.0.0-beta.1-pytorch2.10.0 / v7.3.1-pytorch2.8.0 |
| TORCH_NPU_PATCH_TAG   | torch_npu 完整版本号                  | 是  | PTA 仓库发行版         | 2.10.0rc1 / 2.8.0.post3                            |
| MANYLINUX_VER         | PyPI 包兼容系统版本                     | 否  | torch 官方 whl 规范   | manylinux_2_28                                     |
| PIP_MIRROR_URL        | pip 安装源地址（默认清华源）                 | 否  | PyPI 镜像源          | https://pypi.tuna.tsinghua.edu.cn/simple           |

## 快速开始

### 构建PTA镜像

```bash
docker build \
  --build-arg CANN_VERSION=xxx \
  --build-arg CHIP_ARCH=xxx \
  --build-arg OS=xxx \
  --build-arg OS_VERSION=xxx \
  --build-arg PY_VERSION=xxx \
  --build-arg TORCH_VERSION=xxx \
  --build-arg ARCH=xxx \
  --build-arg PY_TAG=xxx \
  --build-arg TORCH_NPU_RELEASE_TAG=xxx \
  --build-arg TORCH_NPU_PATCH_TAG=xxx \
  -t 镜像名:标签 \
  -f Dockerfile .
```
