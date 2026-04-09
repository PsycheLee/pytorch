# ===================== 构建参数 =====================
ARG CANN_VERSION
ARG CHIP_ARCH
ARG OS=ubuntu
ARG OS_VERSION=22.04
ARG PY_VERSION
ARG TORCH_VERSION
ARG ARCH
ARG PY_TAG

# ===================== CANN 官方基础镜像 =====================
FROM quay.io/ascend/cann:${CANN_VERSION}-${CHIP_ARCH}-${OS}${OS_VERSION}-py${PY_VERSION} AS base

# ===================== 安装阶段 =====================
ARG TORCH_VERSION
ARG ARCH
ARG PY_TAG

RUN if [ "${ARCH}" = "arm" ]; then \
        wget https://download.pytorch.org/whl/cpu/torch-${TORCH_VERSION}%2Bcpu-${PY_TAG}-${PY_TAG}-manylinux_2_28_aarch64.whl \
        && pip3 install --no-cache-dir --progress-bar off torch-${TORCH_VERSION}+cpu-${PY_TAG}-${PY_TAG}-manylinux_2_28_aarch64.whl \
        && rm -f torch-${TORCH_VERSION}+cpu-${PY_TAG}-${PY_TAG}-manylinux_2_28_aarch64.whl \
        && wget https://gitcode.com/Ascend/pytorch/releases/download/v7.3.0-pytorch${TORCH_VERSION}/torch_npu-${TORCH_VERSION}-${PY_TAG}-${PY_TAG}-manylinux_2_28_aarch64.whl \
        && pip3 install --no-cache-dir --progress-bar off torch_npu-${TORCH_VERSION}-${PY_TAG}-${PY_TAG}-manylinux_2_28_aarch64.whl \
        && rm -f torch_npu-${TORCH_VERSION}-${PY_TAG}-${PY_TAG}-manylinux_2_28_aarch64.whl; \
    else \
        wget https://download.pytorch.org/whl/cpu/torch-${TORCH_VERSION}%2Bcpu-${PY_TAG}-${PY_TAG}-manylinux_2_28_x86_64.whl \
        && pip3 install --no-cache-dir --progress-bar off torch-${TORCH_VERSION}+cpu-${PY_TAG}-${PY_TAG}-manylinux_2_28_x86_64.whl \
        && rm -f torch-${TORCH_VERSION}+cpu-${PY_TAG}-${PY_TAG}-manylinux_2_28_x86_64.whl \
        && wget https://gitcode.com/Ascend/pytorch/releases/download/v7.3.0-pytorch${TORCH_VERSION}/torch_npu-${TORCH_VERSION}-${PY_TAG}-${PY_TAG}-manylinux_2_28_x86_64.whl \
        && pip3 install --no-cache-dir --progress-bar off torch_npu-${TORCH_VERSION}-${PY_TAG}-${PY_TAG}-manylinux_2_28_x86_64.whl \
        && rm -f torch_npu-${TORCH_VERSION}-${PY_TAG}-${PY_TAG}-manylinux_2_28_x86_64.whl; \
    fi \
    && pip3 install --no-cache-dir --progress-bar off pyyaml numpy

# ===================== 成品镜像 =====================
ENV PYTHONUNBUFFERED=1

CMD ["python3"]