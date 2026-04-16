# Ascend PyTorch

> English | [中文](./OVERVIEW.zh.md)

## Quick Reference

- PTA is maintained by the [Ascend PyTorch community](https://www.hiascend.com/developer/software/ai-frameworks/pytorch)

- Where to get help

   - [AscendHub Image Repository](https://www.hiascend.com/developer/ascendhub)
   - [PTA Documentation](https://www.hiascend.com/document/detail/zh/Pytorch/730/index/index.html)
   - [Ascend Developer Community](https://www.hiascend.com/developer)
   - [Issue Feedback](https://gitcode.com/Ascend/pytorch/issues)

---

## Ascend PyTorch

Ascend Extension for PyTorch is a deep learning adaptation framework built for Ascend AI Processors. It enables PyTorch to support Ascend NPUs and provides users of the PyTorch framework with the powerful computing capabilities of Ascend AI processors.

---

## Supported Tags and Dockerfile Usage

### Tag Specification

Tags follow the format:

```
<PTA version>-<chip>-<OS>-<Python version>-<system architecture>
```

### Reference Links for Build Arguments

1. Query official releases and patch versions of torch_npu  
   https://gitcode.com/Ascend/pytorch/releases

2. CANN base image repository (query image tags, versions, and OS)  
   https://quay.io/repository/ascend/cann?tab=tags

### Build Arguments

| Argument              | Description                                               | Required | Reference Source            | Example Values                                     |
|-----------------------|-----------------------------------------------------------|----------|-----------------------------|----------------------------------------------------|
| CANN_VERSION          | Ascend CANN Toolkit version                               | Yes      | CANN base image repo        | 8.5.1                                              |
| CHIP_ARCH             | Ascend chip architecture identifier                       | Yes      | CANN image tag rules        | 910b / 310p / a3                                   |
| OS                    | Operating system of base image                            | Yes      | CANN image tag rules        | ubuntu / openeuler                                 |
| OS_VERSION            | Operating system version                                  | Yes      | CANN image tag rules        | 22.04 / 24.03                                      |
| PY_VERSION            | Python version included in base image                     | Yes      | CANN image tag rules        | 3.11                                               |
| ARCH                  | Host hardware architecture                                | Yes      | Host environment            | arm / x86                                          |
| PY_TAG                | Python package ABI tag (cp + version number)              | Yes      | Strictly matches PY_VERSION | cp311  / cp310                                     |
| TORCH_NPU_RELEASE_TAG | Official torch_npu release tag (includes PyTorch version) | Yes      | PTA repository releases     | v26.0.0-beta.1-pytorch2.10.0 / v7.3.1-pytorch2.8.0 |
| TORCH_NPU_PATCH_TAG   | Full version string for torch_npu                         | Yes      | PTA repository releases     | 2.10.0rc1 / 2.8.0.post3                            |
| MANYLINUX_VER         | Compatible system version for PyPI packages               | No       | torch official WHL spec     | manylinux_2_28                                     |
| PIP_MIRROR_URL        | pip installation source (Tsinghua mirror by default)      | No       | PyPI mirror                 | https://pypi.tuna.tsinghua.edu.cn/simple           |

## Quick Start

### Build PTA Image

```bash
docker build \
  --build-arg CANN_VERSION=xxx \
  --build-arg CHIP_ARCH=xxx \
  --build-arg OS=xxx \
  --build-arg OS_VERSION=xxx \
  --build-arg PY_VERSION=xxx \
  --build-arg ARCH=xxx \
  --build-arg PY_TAG=xxx \
  --build-arg TORCH_NPU_RELEASE_TAG=xxx \
  --build-arg TORCH_NPU_PATCH_TAG=xxx \
  -t image_name:tag \
  -f Dockerfile .
```
