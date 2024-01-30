# custom_demo

#### 介绍
custom_demo

#### 安装教程

##### 下载代码
`git clone https://gitee.com/aahehe/custom_demo.git`

##### 编译代码

  安装torch和torch_npu包

  进入代码根目录

  `cd custom_demo`

  先设置cann包的环境变量，根据环境上的cann包安装路径，这里假设安装在默认路径

  `source /usr/local/Ascend/ascend-toolkit/set_env.sh`

  执行编译脚本

  `bash build.sh --python=3.7`

##### 编译完以后生成的wheel包在dist目录下，安装wheel包

  `pip3 install dist/xxx.whl`

#### 使用说明
1.  使用custom_demo包之前需要先source环境变量，其中xxx是环境上python的安装路径

```
source env.sh
```

2.  执行tests目录下的custom_add.py

```
cd tests
python3 custom_add.py
```

#### 注

库中的kernel代码只用于提供调用示例，只适用于用例里的shape，其他shape不能保证精度和功能正常
