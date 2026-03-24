## 测试用例贡献
### 组织形式
    ```ColdFusion
    test/
    ├── autograd/                  # 自动微分功能测试
    ├── distributed/               # 分布式训练全场景测试
    ├── jit/                       # JIT编译/TorchScript脚本化测试
    ├── nn/                        # 神经网络模块全量测试
    ├── npu/                       # 昇腾NPU设备适配专属测试
    ├── unsupported_test_cases/    # 存储需跳过的测试用例配置文件
    ├── testing/                   # 测试框架公共工具/断言/辅助逻辑
    │
    ├── get_synchronized_files.sh  # 联网补齐缺失的测试文件/文件夹
    ├── run_test.py                # 统一运行单个/批量测试用例
    ```
### 执行示例 
#### 前置配置
1. 安装依赖

`pip3 install -r requirements.txt`

2. 补全脚本
该操作需要联网
```
cd test
bash get_synchronized_files.sh
```
通过以上操作，会自动补齐testfiles_synchronized.txt和testfolder_synchronized.txt中的文件或文件夹。
3. 跳过失败用例
`export DISABLED_TESTS_FILE=./unsupported_test_cases/.pytorch-disabled-tests.json`

如果不是在test目录下运行测试用例，需要传入.pytorch-disabled-tests.json的绝对路径。
#### 执行测试脚本
1. 执行单个测试脚本
运行以test开头的文件。以test_autocast.py为例：

方式一：

`python test_autocast.py`


方式二：

`python run_test.py -i test_autocast`

说明：部分以test开头的脚本不是直接运行的脚本，比如jit中的测试脚本是通过test_jit.py执行的。

2. 执行具体的用例
通过-k参数传入具体的用例名。以test_autocast.py为例：

方式一：

`python test_autocast.py -v -k test_autocast_nn_fp32`

方式二：

`python run_test.py -v -i test_autocast -- -k test_autocast_nn_fp32`

3. 执行全量UT
```
# 进入到test目录的上一级
cd ../
```

运行非分布式全量用例：

```
python ci/access_control_test.py --all
```

运行分布式全量用例：

```
python ci/access_control_test.py --distributed
```
### 用例示例
1. 编写测试脚本

以add运算为例，在“pytorch/test/test_network_ops“路径下编写测试脚本文件： test_add.py。

以下示例仅为一个简单的用例实现，供用户参考。具体测试用例的实现，需要根据运算定义进行完整的覆盖才能保证功能的基本正确。
    ```python
    # 引入依赖库
    import sys
    import torch
    import torch_npu
    import numpy as np
    
    from torch_npu.testing.testcase import TestCase, run_tests
    from torch_npu.testing.common_utils import create_common_tensor
    
    
    # 定义add测试用例类
    class TestAdd(TestCase):
    
        # 定义CPU的add执行函数
        def cpu_op_exec(self, input1, input2):
            output = torch.add(input1, input2, alpha = 1)
            output = output.numpy()
            return output
    
        # 定义NPU的add执行函数
        def npu_op_exec_new(self, input1, input2):
            output = torch.add(input1, input2, alpha = 1)
            output = output.to("cpu")
            output = output.numpy()
            return output
    
        # 定义add对应场景通用函数，该函数中负责场景对应输入数据和对比CPU和NPU返回结果
        def add_result(self, shape_format):
            for item in shape_format:
                cpu_input1, npu_input1 = create_common_tensor(item, 0, 100)
                cpu_input2, npu_input2 = create_common_tensor(item, 0, 100)
                if cpu_input1.dtype == torch.float16:
                    cpu_input1 = cpu_input1.to(torch.float32)
                    cpu_input2 = cpu_input2.to(torch.float32)                
                cpu_output = self.cpu_op_exec(cpu_input1, cpu_input2)
                npu_output = self.npu_op_exec_new(npu_input1, npu_input2)
                cpu_output = cpu_output.astype(npu_output.dtype)            
                self.assertRtolEqual(cpu_output, npu_output)
    
        # 定义具体add场景的测试用例，用例函数需要以test_开头
        def test_add_shape_format_fp32_2d(self):
            format_list = [0, 3, 29]
            shape_format = [
                [np.float32, i, [5, 256]]  for i in format_list 
            ]        
            self.add_result(shape_format)
    
    if __name__ == "__main__":
        run_tests()
    ```
2. 设置环境变量

进入"pytorch"根目录，并执行env.sh脚本。

`bash env.sh`
3. 执行测试用例脚本
### 注意事项
1. 报错："dictionary changed size during interation".  

    如果python 环境是3.8.1版本，报错在unitest/case.py中，可考虑是sys.modules被修改导致的。第三方包可能会有对sys.modules的修改，比如beartype。 
    此问题为python 3.8.1版本/3.9.0版本的已知bug，可按照 https://github.com/python/cpython/issues/73806 中修改方式修改，将
    `for v in sys.modules.values()` 
    改为
    `for v in list(sys.modules.values())`

    可用于复现问题的用例：
    `python test_jit.py -v -k test_annotated_empty_dict`

2. test_public_bindings.py 用例的功能

    该用例是为了校验接口的公开规范性，如果该用例报错，请确认报错的接口是否要公开，并按照报错的提示进行修改。
