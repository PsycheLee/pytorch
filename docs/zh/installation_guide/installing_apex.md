# 安装APEX模块

APEX混合精度模块是一个集优化性能、精度收敛于一身的综合优化库，可以支持不同场景下的混合精度训练。

混合精度训练是在训练时混合使用单精度（float32）与半精度（float16）数据类型，将两者结合在一起，并使用相同的超参数实现了与float32几乎相同的精度。在迁移完成、训练开始之前，基于NPU硬件的架构特性，用户可以选择开启混合精度，用以提升模型的性能。

推荐用户通过编译源码包安装APEX模块。

## 方式一（推荐）：容器场景

1.  下载APEX源码。

    ```
    git clone -b master https://gitcode.com/Ascend/apex.git
    ```

2.  构建镜像。

    ```
    git clone https://gitcode.com/Ascend/pytorch.git -b v2.7.1-7.3.0 --depth 1 
    cd pytorch/ci/docker/{arch} 
    docker build -t manylinux-builder:v1 .
    ```

    > [!NOTE]  
    > -   以v2.7.1-7.3.0为例，下载对应的Ascend Extension for PyTorch分支代码。请参见《版本说明》中的“相关产品版本配套说明”章节下载Ascend Extension for PyTorch其他版本的分支代码。
    > -   _{arch}_表示CPU架构（X86或ARM）。
    > -   注意不要遗漏命令结尾的“.“。

3.  进入Docker容器，并将APEX源代码挂载至容器内。

    ```
    docker run -it -v /{code_path}/apex:/home/apex manylinux-builder:v1 bash
    ```

    _{code_path}_表示APEX源代码路径，请根据实际情况进行替换。

4.  安装torch。

    ```
    pip3.10 install torch==2.7.1
    ```

    以Python3.10、PyTorch 2.7.1为例，其他Python及torch版本请根据实际场景修改命令再执行。

    > [!NOTE]  
    > 容器中预置了torch和torch\_npu插件，编译APEX需要依赖实际使用的torch以及torch\_npu版本。如果容器内的版本不满足要求，可参见[安装PyTorch](installing_PyTorch.md)安装指定版本的torch和torch\_npu插件。

5.  编译生成二进制安装包。

    ```
    cd /home/apex
    bash scripts/build.sh --python=3.10
    ```

    如需指定其他Python版本请使用--python=3.9、--python=3.11或--python=3.12。

    命令完成后进入apex/dist/目录，可获取wheel格式的二进制安装包。

    > [!NOTE]  
    > 如果返回类似如下回显信息：
    > ```
    > fatal: unable to access 'https://gitcode.com/Ascend/samples.git/': Peer's certificate issuer has been marked as not trusted by the user.
    > ```
    > 则执行git config --global http.sslVerify "false"命令关闭证书检验，再执行编译命令。

6.  在运行环境中如下命令进行安装。如果使用非root用户进行安装，需要在命令后加`--user`。

    ```
    pip3 uninstall apex      # 可选，若当前未安装apex，可不执行
    pip3 install apex-0.1+ascend-cp3x-cp3x-arch.whl     # x指Python版本尾号，arch指CPU架构
    ```

## 方式二：物理机及虚拟机场景

1.  安装依赖。

    选择编译安装方式安装时需要安装系统依赖，根据不同类型的操作系统，选择对应的命令安装所需依赖。

    -   openEuler、CentOS、Kylin、BCLinux、UOS V20、AntOS、AliOS、CTyunOS、CULinux、Tlinux、MTOS、vesselOS：
        1.  安装依赖（除gcc和cmake以外）。

            ```
            yum install -y patch libjpeg-turbo-devel dos2unix openblas git
            ```

        2.  安装gcc和cmake。

            根据实际情况，安装对应gcc和cmake版本，版本信息及安装指导请参见[表1](#gcc_cmake)。

    -   Debian、Ubuntu、veLinux：
        1.  安装依赖（除gcc和cmake以外）。

            ```
            apt-get install -y patch build-essential libbz2-dev libreadline-dev wget curl llvm libncurses5-dev libncursesw5-dev xz-utils tk-dev liblzma-dev m4 dos2unix libopenblas-dev git
            ```

        2.  安装gcc和cmake。

            根据实际情况，安装对应gcc和cmake版本，版本信息及安装指导请参见[表1](#gcc_cmake)。

    <a id="gcc_cmake"></a>
    **表 1**  gcc和cmake版本要求

    |PyTorch版本|系统架构|gcc版本|cmake版本|
    |--|--|--|--|
    |2.6.0|X86_64|9.4.0|3.18.0版本及以上|
    |2.6.0|AArch64|11.2.0|3.31.0版本及以上|
    |2.7.1|X86_64|11.2.0|3.18.0版本及以上|
    |2.7.1|AArch64|11.2.0|3.31.0版本及以上|
    |2.8.0|X86_64|13.3.0|3.18.0版本及以上|
    |2.8.0|AArch64|13.3.0|3.31.0版本及以上|
    |2.9.0|X86_64|13.3.0|3.18.0版本及以上|
    |2.9.0|AArch64|13.3.0|3.31.0版本及以上|

    > [!NOTE]  
    > 安装指导可参见[安装11.2.0版本gcc](installing_gcc_11-2-0.md)完和[安装3.18.0版本cmake](installing_cmake_3-18-0.md)。


2.  请确保已安装PyTorch框架且setuptools版本小于等于65.7.0，若版本不符合条件，可使用以下命令安装。

    ```
    pip3 install setuptools==65.7.0
    ```

3.  获取昇腾适配的APEX源码。

    ```
    git clone -b master https://gitcode.com/Ascend/apex.git
    ```

4.  进入昇腾适配的APEX源码目录，执行命令编译生成二进制安装包。

    ```
    cd apex
    bash scripts/build.sh --python=3.10
    ```

    > [!NOTE]  
    > 支持3.9、3.10、3.11及3.12，并请确保NPU版本的PyTorch可以正常使用，否则会影响APEX的编译。
    > 命令执行过程中会自动拉取APEX官方源码，请保证网络畅通，完成后将在apex/dist目录下生成二进制安装包。

5.  执行如下命令进行安装。如果使用非root用户安装，需要在命令后加`--user`。

    ```
    cd apex/dist/ 
    pip3 uninstall apex      # 可选，若当前未安装apex，可不执行
    pip3 install apex-0.1+ascend-cp3x-cp3x-arch.whl     # x指Python版本尾号，arch指CPU架构
    ```

    命令示例：

    ```
    # 若用户在x86架构下安装，请将命令中文件包名中的“aarch64”改为“x86_64”。 
    pip3 install apex-0.1+ascend-cp310-cp310-linux_aarch64.whl
    ```

> [!NOTE]  
> APEX模块的使用介绍可单击[Link](https://gitcode.com/Ascend/apex/blob/master/README.zh.md)进行参考。

