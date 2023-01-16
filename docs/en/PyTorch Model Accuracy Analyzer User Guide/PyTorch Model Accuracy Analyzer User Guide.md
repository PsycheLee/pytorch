# **PyTorch Model Accuracy Analyzer User Guide**

- [**PyTorch Model Accuracy Analyzer User Guide**](#pytorch-model-accuracy-analyzer-user-guide)
  - [**Application Scenarios**](#application-scenarios)
  - [**Prerequisites**](#prerequisites)
  - [**Basic Principles**](#basic-principles)
    - [**Operator Matching Conditions**](#operator-matching-conditions)
    - [**Computation Accuracy Evaluation Metrics**](#computation-accuracy-evaluation-metrics)
  - [**Quick Start Samples**](#quick-start-samples)

## **Application Scenarios**

It is time- and labor-consuming to locate an operator accuracy issue occurred during the debugging of a model or an operator. To simply the process, the Model Accuracy Analyzer tool is developed.

Model Accuracy Analyzer injects hooks into PyTorch models to trace the inputs and outputs of forward and backward propagation of operators in computational graphs to check for computation accuracy errors, thereby accurately locating accuracy issues.

The main application scenarios are as follows:

- The accuracy of a model decreases when it is ported from the GPU (or CPU) to the NPU. Model Accuracy Analyzer can compare the operator computation values on the NPU with those on the GPU (or CPU) to locate the issue.
- The accuracy of a model decreases after the model, operator, or device iteration. Model Accuracy Analyzer can compare the operator computation values before and after the iteration to locate the issue.

## **Prerequisites**

The PyTorch Adapter plugin has been compiled and installed. For details, see the [Ascend PyTorch Installation Guide](https://gitee.com/ascend/pytorch/blob/v1.8.1-3.0.rc3/docs/en/PyTorch%20Installation%20Guide/PyTorch%20Installation%20Guide.md).

## **Basic Principles**

A commonly applicable method is to mount hooks to a model. When the model is propagated forward on the CPU (or GPU), the hooks can trace and dump the input and output values of each layer. When the model is propagated backward, the hooks can trace and dump the gradient input and output values of each layer. Similarly, when the model is computed on the NPU, the corresponding data is recorded in the same way. By comparing the dumped values, Model Accuracy Analyzer can calculate the cosine similarity and root mean squared error (RMSE) to locate and check the accuracy issues of NPU operators.  

![Figure 1: Accuracy analysis logic diagram](figures/module_compare.png)

Figure 1 shows the basic logic of accuracy analysis, which is simple and clear but has many problems.

1. A large number of variables need to be controlled to ensure that the model structure parameters are consistent.
2. The same model computation process on different hardware devices may call different bottom-layer operators. As a result, the NPU operators may not match.
3. The computation errors between the NPU and CPU/GPU may accumulate with model execution. As a result, the computation accuracies of the same operator cannot be matched for comparison due to the large input data difference.

The following figure shows the possible symptom of problem 2.

![Figure 2: Operator mapping matching](figures/op_compare.png)

Because operators may be fused, problems of incorrect matching or matching failure may occur when operators are matched one by one. For example, in figure 2, NPU operators **npu_op_1** and **npu_op_2** cannot match **cpu_op_k**, so they are skipped and the matching starts from **npu_op_3** and **cpu_op_3**.

### **Operator Matching Conditions**

Check whether two operators running on the CPU and NPU are the same.

1. The names of the two operators are the same.  
1. The number of input and output tensors of the two operators and the shape of each tensor are the same. 

If the preceding two conditions are met, the operators are considered as the same operator and can be successfully matched for accuracy comparison.

### **Computation Accuracy Evaluation Metrics**

During computation accuracy matching, the computation results of the CPU or GPU operators must be accurate by default. The generated result .csv file contains the following attributes:  
| Name  | Npu Tensor Dtype | Bench Tensor Dtype | Npu Tensor Shape | Bench Tensor Shape | Cosine | RMSE  | MAPE  |
| :---: | :--------------: | :----------------: | :--------------: | :----------------: | :----: | :---: | :---: |

**Name**, **Dtype**, and **Shape** describe the basic features of an operator. **Cosine** (cosine similarity), **RMSE** (root mean square error), and **MAPE** (mean absolute percentage error) are main accuracy evaluation metrics.

1. Cosine similarity (determines the similarity by calculating the cosine values of two vectors):

$$
   \Large
   cos(\theta) = \frac{\sum_{i=1}^{n} (\hat{y_{i}} \times y_{i})}
   {\sqrt{\sum_{i=1}^{n}\hat{y_{i}}} \times \sqrt{\sum_{i=1}^{n}y_{i}^{2}}}
$$
When the cosine angle is closer to 1, the two calculated tensors are more similar. In this process, NAN may exist because one of the vectors may be 0.

2. RMSE:

$$
    \Large
    RMSE = \sqrt{\frac{1}{n} \sum_{i=1}^{n} (\hat{y_{i}} - y_{i})^{2}}
$$
When the RMSE is closer to 0, the calculated mean error is smaller.

3. MAPE:

$$
    \Large 
    MAPE = \frac{1}{n} \sum_{i=1}^{n}|\frac{\hat{y_{i}} - y_{i}}{y_{i}}|
$$
MAPE measures the percentage of the computation error. The closer to 0, the better. However, if the actual computation result contains 0, the computation cannot be performed.

## **Quick Start Samples**

Use Model Accuracy Analyzer to compare the model accuracies. The sample code is as follows:

```python
# Import packages as required.
import os
import torch
import torch.nn as nn

from torch_npu.hooks import set_dump_path, seed_all, register_acc_cmp_hook
from torch_npu.hooks.tools import compare


# Define a simple network.
class ModuleOP(nn.Module):

    def __init__(self) -> None:
        super().__init__()
        self.linear_1 = nn.Linear(in_features=2, out_features=2)
        self.linear_2 = nn.Linear(in_features=2, out_features=1)
        self.relu = nn.ReLU()

    def forward(self, x):
        x1 = self.linear_1(x)
        x2 = self.linear_2(x1)
        r1 = self.relu(x2)
        return r1


# Inject hooks and dump data on the network.
module = ModuleOP()
register_acc_cmp_hook(module) # Inject forward and backward hooks to the model.
seed_all()
x = torch.randn(2, 2)

# Compute and dump data on the CPU.
set_dump_path("./cpu_module_op.pkl")
out = module(x)
loss = out.sum()
loss.backward()
set_dump_path("./npu_module_op.pkl")

# Compute and dump data on the NPU.
module.npu()
x = x.npu()
out = module(x)
loss = out.sum()
loss.backward()

# Compare the accuracies of the dumped data and generate a .csv file.
compare("./npu_module_op.pkl", "./cpu_module_op.pkl", "./module_result.csv")

```


Use Model Accuracy Analyzer to compare the computation accuracies of existing models in torchvision. The method of comparing accuracies on the CPU/GPU and NPU is the same as that on the NPU and NPU. The following uses the ResNet-50 model as an example:  
```python
import os
import copy
import torch
import torch.nn as nn
from torchvision import models, datasets, transforms

from torch_npu.hooks import set_dump_path, seed_all, register_acc_cmp_hook
from torch_npu.hooks.tools import compare


# Select the required model.
model_cpu = models.resnet50()
model_cpu.eval()
model_npu = copy.deepcopy(model_cpu)
model_npu.eval()

# Inject hooks and dump data in the computation process.
register_acc_cmp_hook(model_cpu)
register_acc_cmp_hook(model_npu)
seed_all()

# Generate tensors (or read actual data) and loss functions based on different model inputs and labels. If labels are randomly generated, ensure the data validity.  
inputs = torch.randn(1, 3, 244, 244)
labels = torch.randn(1).long()
criterion = nn.CrossEntropyLoss()

# CPU. If GPU or NPU is required for comparison, use model_gpu = model.to("cuda:0") or model_npu = model.to("npu:0").
set_dump_path("./cpu_resnet50_op.pkl")
output = model_cpu(inputs)
loss = criterion(output, labels)
loss.backward()

# NPU
set_dump_path("./npu_resnet50_op.pkl")
model_npu.npu()
inputs = inputs.npu()
labels = labels.npu()
output = model_npu(inputs)
loss = criterion(output, labels)
loss.backward()

# Compare the accuracies of the dumped data and generate a .csv file.
compare("./npu_resnet50_op.pkl", "./cpu_resnet50_op.pkl", "./resnet50_result.csv")
```
