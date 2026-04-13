ARG CANN_VERSION
ARG CHIP_ARCH
ARG OS=ubuntu
ARG OS_VERSION=22.04
ARG PY_VERSION

FROM quay.io/ascend/cann:${CANN_VERSION}-${CHIP_ARCH}-${OS}${OS_VERSION}-py${PY_VERSION} AS base

ARG TORCH_VERSION
ARG ARCH
ARG PY_TAG
ARG TORCH_NPU_PATCH_TAG
ARG TORCH_NPU_RELEASE_TAG="v7.3.0"

RUN if [ -n "${TORCH_NPU_PATCH_TAG}" ]; then \
        TORCH_FILE_VER="${TORCH_VERSION}.${TORCH_NPU_PATCH_TAG}"; \
    else \
        TORCH_FILE_VER="${TORCH_VERSION}"; \
    fi \
    && if [ "${ARCH}" = "arm" ]; then \
        wget https://download.pytorch.org/whl/cpu/torch-${TORCH_VERSION}%2Bcpu-${PY_TAG}-${PY_TAG}-manylinux_2_28_aarch64.whl \
        && pip3 install --no-cache-dir --progress-bar off torch-${TORCH_VERSION}+cpu-${PY_TAG}-${PY_TAG}-manylinux_2_28_aarch64.whl \
        && rm -f torch-${TORCH_VERSION}+cpu-${PY_TAG}-${PY_TAG}-manylinux_2_28_aarch64.whl \
        && wget https://gitcode.com/Ascend/pytorch/releases/download/${TORCH_NPU_RELEASE_TAG}-pytorch${TORCH_VERSION}/torch_npu-${TORCH_FILE_VER}-${PY_TAG}-${PY_TAG}-manylinux_2_28_aarch64.whl \
        && pip3 install --no-cache-dir --progress-bar off torch_npu-${TORCH_FILE_VER}-${PY_TAG}-${PY_TAG}-manylinux_2_28_aarch64.whl \
        && rm -f torch_npu-${TORCH_FILE_VER}-${PY_TAG}-${PY_TAG}-manylinux_2_28_aarch64.whl; \
    else \
        wget https://download.pytorch.org/whl/cpu/torch-${TORCH_VERSION}%2Bcpu-${PY_TAG}-${PY_TAG}-manylinux_2_28_x86_64.whl \
        && pip3 install --no-cache-dir --progress-bar off torch-${TORCH_VERSION}+cpu-${PY_TAG}-${PY_TAG}-manylinux_2_28_x86_64.whl \
        && rm -f torch-${TORCH_VERSION}+cpu-${PY_TAG}-${PY_TAG}-manylinux_2_28_x86_64.whl \
        && wget https://gitcode.com/Ascend/pytorch/releases/download/${TORCH_NPU_RELEASE_TAG}-pytorch${TORCH_VERSION}/torch_npu-${TORCH_FILE_VER}-${PY_TAG}-${PY_TAG}-manylinux_2_28_x86_64.whl \
        && pip3 install --no-cache-dir --progress-bar off torch_npu-${TORCH_FILE_VER}-${PY_TAG}-${PY_TAG}-manylinux_2_28_x86_64.whl \
        && rm -f torch_npu-${TORCH_FILE_VER}-${PY_TAG}-${PY_TAG}-manylinux_2_28_x86_64.whl; \
    fi \
    && pip3 install --no-cache-dir --progress-bar off pyyaml numpy