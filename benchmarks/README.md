# Torchbenchmark

## 简介

为了评测图模式能力，pytorch社区在CI HUD中提供了图模式应用在torchbench仓库的多个模型的加速效果。参考社区的实现，benchmarks提供了对部分指定模型的支持，兼容NPU和GPU。用户可按照此README进行NPU/GPU图模式测试。

## Torchbench

## 准备环境
0. 部分模型需要安装transformers库，建议安装4.36.0
    ```
    pip install transformers==4.36.0
    ```

1. 下载pytorch/benchmark源码，并切换至指定commit id
    ```
    git clone  https://github.com/pytorch/benchmark.git --depth=1
    cd benchmark
    git remote set-branches origin '9910b31cc17d175a781412fd9ca6f18a4ee04610'
    git fetch --depth 1 origin 9910b31cc17d175a781412fd9ca6f18a4ee04610
    git checkout 9910b31cc17d175a781412fd9ca6f18a4ee04610
    cd ..
    ```

## 准备数据集
1. 部分模型需要少量数据集，下载与准备详情参考./benchmark/torchbenchmark/data/README.md
    ```
    INPUT_TARBALLS:
        # index file for S3 storage of the input data
        - speech_transformer_inputs.tar.gz
    MODEL_PKLS:
        - drq/obs.pkl
        - maml_omniglot/batch.pt
    ```
2. 下载数据集使用下方URL
    ```
    https://ossci-datasets.s3.amazonaws.com/torchbench/data/<TARBALL_NAME>
    ```
    例如，下载speech_transformer数据集，可以使用
    ```
    https://ossci-datasets.s3.amazonaws.com/torchbench/data/speech_transformer_inputs.tar.gz
    ```
    下载后的数据集放到指定目录下./benchmarks/dynamo/benchmark/torchbenchmark/data/.data/


## 运行测试
1. 在./benchmarks目录中运行模型
    ```
    # 使能--only，运行指定模型
    python3 torchbench.py --accuracy --cold-start-latency --train --float32 --backend inductor --only BERT_pytorch --iterations 50


    # 不使能--only，默认运行torchbench_models_list.txt目录下的所有模型
    python3 torchbench.py --accuracy --cold-start-latency --train --float32 --backend inductor --iterations 50
    ```
    --accuracy同时对图模式的精度、E2E时间进行测试。

    --backend参数指定图模式后端，inductor后端目前指定为mlir。

    --enable-profiler参数指定开启profile工具，兼容NPU/GPU的profiler。

    --prof-output-path参数指定profile的输出路径，默认路径在`./profile`。