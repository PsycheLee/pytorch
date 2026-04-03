# ===================== 构建参数 =====================
ARG CANN_VERSION
ARG CHIP_ARCH
ARG OS=ubuntu
ARG OS_VERSION=22.04
ARG PY_VERSION=3.11

# ===================== CANN 官方基础镜像 =====================
FROM quay.io/ascend/cann:${CANN_VERSION}-${CHIP_ARCH}-${OS}${OS_VERSION}-py${PY_VERSION} AS base

# ===================== 安装阶段 =====================
FROM base AS builder
ARG PY_VERSION

RUN wget https://download.pytorch.org/whl/cpu/torch-2.9.0%2Bcpu-cp311-cp311-manylinux_2_28_aarch64.whl \
 && pip3 install --no-cache-dir --progress-bar torch-2.9.0+cpu-cp311-cp311-manylinux_2_28_aarch64.whl \
 && rm -f torch-2.9.0+cpu-cp311-cp311-manylinux_2_28_aarch64.whl \
 && wget https://gitcode.com/Ascend/pytorch/releases/download/v7.3.0-pytorch2.9.0/torch_npu-2.9.0-cp311-cp311-manylinux_2_28_aarch64.whl \
 && pip3 --no-cache-dir --progress-bar install torch_npu-2.9.0-cp311-cp311-manylinux_2_28_aarch64.whl \
 && rm -f torch_npu-2.9.0-cp311-cp311-manylinux_2_28_aarch64.whl \
 && pip3 install pyyaml numpy

# ===================== 成品镜像 =====================
FROM base
ARG PY_VERSION

COPY --from=builder /usr/local/python3.11.14/lib/python3.11/site-packages /usr/local/python3.11.14/lib/python3.11/site-packages
COPY --from=builder /usr/local/python3.11.14/bin /usr/local/python3.11.14/bin

ENV PYTHONUNBUFFERED=1
ENV PATH=/usr/local/python3.11.14/bin:$PATH
ENV PYTHONPATH=/usr/local/python3.11.14/lib/python3.11/site-packages

CMD ["python3"]