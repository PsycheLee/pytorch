# 构建自定义算子wheel包工程

## 简介

本样例介绍自定义API样例打包工程，包括如何编写自定义API，绑定正反向自动求导，编译生成wheel包。

[样例工程代码](https://gitee.com/ascend/samples/tree/master/operator/AddCustomSample/FrameworkLaunch/CppExtensions)

[使用说明](https://gitee.com/ascend/samples/blob/master/operator/AddCustomSample/FrameworkLaunch/README.md#%E4%BD%BF%E7%94%A8%E7%BC%96%E8%AF%91wheel%E5%8C%85%E7%9A%84%E6%96%B9%E5%BC%8F%E8%B0%83%E7%94%A8)

**使用该样例工程之前需要先编译并部署底层的自定义算子包** [编译部署自定义算子包](https://gitee.com/ascend/samples/blob/master/operator/AddCustomSample/FrameworkLaunch/README.md#%E7%BC%96%E8%AF%91%E7%AE%97%E5%AD%90%E5%B7%A5%E7%A8%8B%E9%83%A8%E7%BD%B2%E7%AE%97%E5%AD%90%E5%8C%85)

## 代码介绍

### 适配层kernel编写

以add算子为例，编写自定义add的kernel，通过aclnn方式调用底层npu算子实现。

```c++
// 为NPU设备注册前向实现
at::Tensor my_op_impl_npu(const at::Tensor& self, const at::Tensor& other) {
    // 创建输出内存
    at::Tensor result = at::Tensor(self);

    // 调用底层aclnn接口计算
    EXEC_NPU_CMD(aclnnAddCustom, self, other, result);
    return result;
}

// 为NPU设备注册反向实现
std::tuple<at::Tensor, at::Tensor> my_op_backward_impl_npu(const at::Tensor& self) {
    // 创建输出内存
    at::Tensor result = at::Tensor(self);

    return {result, result};
}
```

### 注册schema

```c++
TORCH_LIBRARY(myops, m) {
    m.def("my_op(Tensor self, Tensor other) -> Tensor");
    m.def("my_op_backward(Tensor self) -> (Tensor, Tensor)");
}
```

Pytorch提供`TORCH_LIBRARY`用于注册schema，该操作会默认注册到所有后端上，这里将`my_op`和`my_op_backward`两个schema注册到了`myops`命名空间里，用户可以在python侧通过`torch.ops.myops.my_op(a,b)`来调用这个方法。

### 给NPU设备绑定前向和反向的对应实现

```c++
TORCH_LIBRARY_IMPL(myops, PrivateUse1, m) {
    m.impl("my_op", &my_op_impl_npu);
    m.impl("my_op_backward", &my_op_backward_impl_npu);
}
```

给新注册的schema添加了PrivateUse1设备的前反向对应实现，npu在torch2.1及以上版本用的dispatch key是`PrivateUse1`，2.1以下是`XLA`。

### 添加前反向自动求导

```c++
// 寻找注册在my_op上的不同设备的实现
at::Tensor my_op_impl(const at::Tensor& self, const at::Tensor& other) {
    static auto op = torch::Dispatcher::singleton()
        .findSchemaOrThrow("myops::my_op", "")
        .typed<decltype(my_op_impl)>();
    return op.call(self, other);
}
// 寻找注册my_op_backward上的不同设备的实现
std::tuple<at::Tensor, at::Tensor> my_op_backward_impl(const at::Tensor& self) {
    static auto op = torch::Dispatcher::singleton()
        .findSchemaOrThrow("myops::my_op_backward", "")
        .typed<decltype(my_op_backward_impl)>();
    return op.call(self);
}
```

调用my_op的时候通过注册的schema和对应的disptach key来找到对应的实现。

```c++
class MyAddFunction : public torch::autograd::Function<MyAddFunction> {
    public:
        static at::Tensor forward(AutogradContext *ctx, at::Tensor self, at::Tensor other) {
            at::AutoDispatchBelowADInplaceOrView guard;
            return my_op_impl(self, other);
        }

        static tensor_list backward(AutogradContext *ctx, tensor_list grad_outputs) {
            auto grad_output = grad_outputs[0];
            auto result = my_op_backward_impl(grad_output);
            return {std::get<0>(result), std::get<1>(result)};
        }
};

at::Tensor my_op_impl_autograd(const at::Tensor& self, const at::Tensor& other) {
    return MyAddFunction::apply(self, other);
}

// 给op绑定NPU的自动求导实现
// 如果是pytorch 2.1以下的版本，AutogradPrivateUse1需要改成AutogradXLA
TORCH_LIBRARY_IMPL(myops, AutogradPrivateUse1, m) {
    m.impl("my_op", &my_op_impl_autograd);
}
```

Pytorch提供了`torch::autograd::Function`方法实现前反向绑定，在里面定义`forward`和`backward`函数，通过`apply`方法调用，同时把自动求导的方法实现注册到`AutogradPrivateUse1`，实现自动求导，如果pytorch版本是2.1以下，需要换成`AutogradXLA`。这里需要注意前面绑定的`TORCH_LIBRARY_IMPL(myops, PrivateUse1, m)`前反向实现需要保留。

### 通过pybind11绑定

```c++
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("add_custom", &my_op_impl_autograd, "x + y");
}
```

在cpp文件里面通过pybind将C++侧接口和Python侧接口绑定，在python可以用`add_custom`调用。

`add_custom`为python侧调用的接口名，可以自定义名称。

`my_op_impl_autograd`为c++侧的接口名，需要是上面已经定义的函数。

`"x + y"`是接口描述，无实际用途，可选参数。

### 添加meta设备的实现

meta tensor用于图模式中的infershape，是一种没有具体值的tensor，只有形状，数据类型，内存结构等信息，如果不需要图模式这步可以省略。

```c++
// 为Meta设备注册前向实现
at::Tensor my_op_impl_meta(const at::Tensor& self, const at::Tensor& other) {
    return empty_like(self);
}

// 为Meta设备注册反向实现
std::tuple<at::Tensor, at::Tensor> my_op_backward_impl_meta(const at::Tensor& self) {
    auto result = empty_like(self);
    return std::make_tuple(result, result);
}

TORCH_LIBRARY_IMPL(myops, Meta, m) {
    m.impl("my_op", &my_op_impl_meta);
    m.impl("my_op_backward", &my_op_backward_impl_meta);
}
```

增加meta设备的前反向实现，并通过`TORCH_LIBRARY_IMPL`注册到`Meta`设备上。
