# 使用方式
MLIR使用方式有三种, 任选一种即可调用

1. config导入（torch.compile之前导入）
```
torch._inductor.config.npu_backend == "mlir"
torch.compile(op_calc)(x)
```

2. 环境变量导入（torch.compile之前导入）

```
import os
os.environ['TORCHINDUCTOR_NPU_BACKEND'] = 'mlir'
torch.compile(op_calc)(x)
```
3. options导入
```
torch.compile(op_calc,options={"npu_backend":"mlir"})(x)
```
示例：

```
import torch
import torch_npu

model = ...
compiled = torch.compile(model, backend='inductor, options={"npu_backend":"mlir"})
out = compiled(*inputs)
```