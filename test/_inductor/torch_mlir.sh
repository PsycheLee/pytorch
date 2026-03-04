#!/bin/bash

URL="https://https://repo.oepkgs.net/openeuler/ascend/pytorch/vllm/torch/Torch-MLIR/aarch64/Python310/torch_mlir-0.0.1-cp310-cp310-linux_aarch64.whl"
FILE="torch_mlir-0.0.1-cp310-cp310-linux_aarch64.whl"

# 下载
wget -O $FILE $URL

# 安装
pip install $FILE