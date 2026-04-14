# PTA仓库Dockerfile使用说明

## 简介

该 Dockerfile 基于昇腾官方 CANN 基础镜像，一键构建预装指定版本 torch / torch_npu 的容器环境，支持 x86_64 / arm64 架构、Ubuntu / openEuler 系统，适配不同昇腾芯片与 CANN 版本。

## 构建参数选择参考地址

1. torch_npu 官方发布版本 / 补丁版本查询

    https://gitcode.com/Ascend/pytorch/releases

2. CANN 基础镜像仓库（镜像标签、版本、系统查询）

    https://quay.io/repository/ascend/cann?tab=tags

## 构建参数

| 参数                    | 说明                         | 必填 | 参考来源              | 示例值                                      |
|-----------------------|----------------------------|----|-------------------|------------------------------------------|
| CANN_VERSION          | 昇腾 CANN 工具包版本              | 是  | CANN 基础镜像仓库       | 8.5.1                                    |
| CHIP_ARCH             | 昇腾芯片架构标识                   | 是  | CANN 镜像标签规则       | 910b / 310p / a3                         |
| OS                    | 基础镜像操作系统                   | 是  | CANN 镜像标签规则       | ubuntu / openeuler                       |
| OS_VERSION            | 操作系统版本                     | 是  | CANN 镜像标签规则       | 22.04 / 24.03                            |
| PY_VERSION            | 基础镜像内置 Python 版本           | 是  | CANN 镜像标签规则       | 3.11                                     |
| TORCH_VERSION         | torch_npu 绑定的 PyTorch 基线版本 | 是  | PTA 仓库发行版         | 2.7.1 / 2.8.0 / 2.9.0 / 2.10.0           |
| TORCH_RC              | PyTorch 预发布版本后缀（无则留空）      | 否  | 官方预发布包            | rc1 / rc2 / rc3 / 空                      |
| ARCH                  | 宿主机硬件架构                    | 是  | 环境硬件              | arm / x86                                |
| PY_TAG                | Python 包 ABI 标签（cp + 版本号）  | 是  | 与 PY_VERSION 严格匹配 | cp311 (PY3.11) / cp310 (PY3.10)          |
| TORCH_NPU_RELEASE_TAG | torch_npu 官方发布 Tag         | 是  | PTA 仓库发行版         | v7.3.0                                   |
| TORCH_NPU_PATCH_TAG   | torch_npu 补丁后缀（无补丁则留空）     | 否  | PTA 仓库发行版         | post1 / post2 / 空                        |
| MANYLINUX_VER         | PyPI 包兼容系统版本               | 否  | torch 官方 whl 规范   | manylinux_2_28                           |
| PIP_MIRROR_URL        | pip 安装源地址（默认清华源）           | 否  | PyPI 镜像源          | https://pypi.tuna.tsinghua.edu.cn/simple |

## 构建命令示例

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
