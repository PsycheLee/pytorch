import inspect
import sys
import warnings
from typing import Dict, List

import torch
from torch._dynamo.utils import tensortype_to_dtype
from torch._dynamo.variables.torch import TorchCtxManagerClassVariable, TorchInGraphFunctionVariable
from torch._dynamo.variables.base import VariableTracker
from torch._dynamo.variables.ctx_manager import AutocastModeVariable
from torch._dynamo.variables.user_defined import UserDefinedClassVariable
from torch._dynamo.variables.functions import SkipFunctionVariable
from torch._dynamo.variables.constant import ConstantVariable
from torch._dynamo.variables.tensor import TensorVariable
from torch._dynamo.variables.lists import TupleVariable
from torch._dynamo import optimize
from torch import _TorchCompileWrapper
import torch_npu
from torch_npu.dynamo import _get_global_npu_backend
from torch_npu.utils._triton import patch_triton_for_dynamo


class NPUTorchCtxManagerClassVariable(TorchCtxManagerClassVariable):
    def call_function(self, tx, args, kwargs):
        return NPUAutocastModeVariable.create(self.value, args, kwargs)      


class NPUAutocastModeVariable(AutocastModeVariable):
    @staticmethod
    def create(func, args, kwargs):
        bound_args = inspect.signature(func).bind(*args, **kwargs)
        bound_args.apply_defaults()
        target_values = []
        kwargs.clear()

        for key in ["device_type", "dtype", "enabled", "cache_enabled"]:
            if key == "device_type" and func in [
                torch_npu.npu.amp.autocast,
            ]:
                arg = "npu" if func is torch_npu.npu.amp.autocast else "cpu"
            else:
                arg = bound_args.arguments[key]
            if isinstance(arg, VariableTracker):
                target_values.append(arg.as_python_constant())
            else:
                target_values.append(arg)

        var = AutocastModeVariable(
            target_values, initial_values=None, **kwargs)
        return var


def UserDefinedClassVariable__new__(cls, value, **kwargs):
    if value in [
        torch.npu.amp.autocast,
        torch_npu.npu.amp.autocast,
        torch.npu.amp.autocast_mode.autocast,
        torch_npu.npu.amp.autocast_mode.autocast,
    ]:
        return NPUTorchCtxManagerClassVariable(value, **kwargs)
    elif value in [
        torch.npu.Stream,
        torch_npu.npu.Stream,
        torch.npu.streams.Stream,
        torch_npu.npu.streams.Stream,
        torch_npu.npu.BoolTensor,
        torch_npu.npu.ByteTensor,
        torch_npu.npu.CharTensor,
        torch_npu.npu.DoubleTensor,
        torch_npu.npu.FloatTensor,
        torch_npu.npu.HalfTensor,
        torch_npu.npu.IntTensor,
        torch_npu.npu.LongTensor,
        torch_npu.npu.ShortTensor,
        torch_npu.npu.BFloat16Tensor,
        torch.device,
    ]:
        return TorchInGraphFunctionVariable(value, **kwargs)
    return cls.__new__raw(cls)


def SkipFunctionVariable__new__(cls, value, reason=None, **kwargs):
    if value in [
        torch.npu.stream,
        torch_npu.npu.stream,
        torch_npu.npu.utils.stream,
    ]:
        return TorchInGraphFunctionVariable(value, **kwargs)
    return cls.__new__raw(cls)


def TensorVariable_call_method(self, tx, name, args, kwargs):
    if (
        name == 'type'
        and self.dtype is not None
        and len(args) == 0
        and isinstance(self.device, torch.device)
        and self.device.type == 'npu'
    ):
        tensortype = next(k for k, v in tensortype_to_dtype.items() if self.dtype in v)
        constant_result = ConstantVariable.create(f"torch.npu.{tensortype.__name__}")
        
        if len(args) == 1:
            return constant_result.getitem_const(args[0])
        elif args:
            return TupleVariable([constant_result.getitem_const(a) for a in args])
        return constant_result
    else:
        return TensorVariable.call_method_raw(self, tx, name, args, kwargs)


class _InductorNpuRegistry:
    _disabled_register = False
    _has_inited = False

    @classmethod
    def register_inductor_npu(cls):
        if cls.has_initialized() or cls._disabled_register:
            return
        from torch_npu import _inductor
        cls._has_inited = True
    
    @classmethod
    def disable_register(cls):
        cls._disabled_register = True

    @classmethod
    def enable_register(cls):
        cls._disabled_register = False
    
    @classmethod
    def has_initialized(cls):
        if cls._has_inited:
            return True
        # Maybe initialized by call `import torch_npu._inductor` manually.
        if 'torch_npu._inductor' in sys.modules:
            cls._has_inited = True
        return cls._has_inited


def is_inductor_npu_initialized():
    return _InductorNpuRegistry.has_initialized()


def disable_register_inductor_npu():
    _InductorNpuRegistry.disable_register()


def enable_register_inductor_npu():
    _InductorNpuRegistry.enable_register()


def register_inductor_npu():
    _InductorNpuRegistry.register_inductor_npu()


def _detect_non_cpu_tensor(graph):
    nodes = graph.nodes
    for node in nodes:
        if not hasattr(node, "meta"):
            continue
        example_value = node.meta.get("example_value", None)
        if isinstance(example_value, torch.Tensor):
            device_type = example_value.device.type
            if device_type != "cpu":
                return True
    return False


def patch_inductor_wrapper():
    from torch import _TorchCompileInductorWrapper
    src_call = _TorchCompileInductorWrapper.__call__
    
    def new_call(self, model_, inputs_):
        if not is_inductor_npu_initialized():
            # For each model_, detect at most once.
            try:
                has_non_cpu_tensor = _detect_non_cpu_tensor(model_.graph)
                if has_non_cpu_tensor:
                    register_inductor_npu()
            except Exception as e:
                warnings.warn(f"Detect non cpu tensor from graph failed. Reason: {e}. "
                              "Do register inductor_npu default.")
                register_inductor_npu()
        return src_call(self, model_, inputs_)
    _TorchCompileInductorWrapper.__call__ = new_call


def patch_dynamo_context():
    import contextlib
    from torch._dynamo.eval_frame import _TorchDynamoContext
    from torch._dynamo.types import DynamoCallback
    from torch._dynamo.convert_frame import CatchErrorsWrapper, ConvertFrame
    from torch._dynamo.repro.after_dynamo import WrapBackendDebug
    src_call = _TorchDynamoContext.__call__
    src_init = _TorchDynamoContext.__init__
    null_context = contextlib.nullcontext

    def is_enable_shape_handling(callback: DynamoCallback, compiler_config=None):
        """
        The shape handling feature is only available when enable_shape_handling is True and the backend is inductor
        """
        if compiler_config is None or not compiler_config.get("enable_shape_handling", False):
            return False
        
        if not isinstance(callback, CatchErrorsWrapper):
            return False
        
        orig_callable = callback._torchdynamo_orig_callable
        if not isinstance(orig_callable, ConvertFrame):
            return False
        
        deep_callable = orig_callable._torchdynamo_orig_callable
        if not isinstance(deep_callable, WrapBackendDebug):
            return False
        
        if getattr(deep_callable, "_compiler_name", None) != "inductor":
            return False
        
        return True

    def nothing():
        pass

    def new_init(self,
                 callback: DynamoCallback,
                 on_enter=nothing,
                 backend_ctx_ctor=null_context,
                 patch_fn=nothing,
                 first_ctx=False,
                 *,
                 export=False,
                 dynamic=None,
                 compiler_config=None,
        ) -> None:
        src_init(
            self,
            callback,
            on_enter=on_enter,
            backend_ctx_ctor=backend_ctx_ctor,
            patch_fn=patch_fn,
            first_ctx=first_ctx,
            export=export,
            dynamic=dynamic,
            compiler_config=compiler_config
        )
        if (is_enable_shape_handling(callback, compiler_config=compiler_config)):
            trans_pre_fn = None
            trans_post_fn = None
            re_pre_fn = None
            re_post_fn = None
            function_dict = compiler_config.get("shape_handling_dict")
            if function_dict is not None:
                trans_pre_fn = function_dict['trans_pre_fn']
                trans_post_fn = function_dict['trans_post_fn']
                re_pre_fn = function_dict['re_pre_fn']
                re_post_fn = function_dict['re_post_fn']

            if not is_inductor_npu_initialized():
                register_inductor_npu()
            self.shape_handling = torch_npu._inductor.NPUShapeHandling(
                min_size=compiler_config.get("shape_handling_min_size", 1),
                max_size=compiler_config.get("shape_handling_max_size", 256),
                policy=compiler_config.get("shape_handling_policy", "TIMES"),
                sizes=compiler_config.get("shape_handling_sizes"),
                indexs=compiler_config.get("shape_handling_indexs"),
                dim=compiler_config.get("shape_handling_dim"),
                value=compiler_config.get("shape_handling_value"),
                transform_pre_fn=trans_pre_fn,
                transform_post_fn=trans_post_fn,
                recover_pre_fn=re_pre_fn,
                recover_post_fn=re_post_fn,
            )

    def new_call(self, fn):
        src_fn = src_call(self, fn)
        if isinstance(fn, torch.nn.Module) or inspect.isclass(fn):
            return src_fn
        
        def new_fn(*args, **kwargs):
            if (is_enable_shape_handling(self.callback, compiler_config=self.compiler_config)):
                new_args, new_kwargs = self.shape_handling.transform_hook(*args, **kwargs)
                args_is_split = len(args) != 0 and len(new_args) > 1
                kwargs_is_split = len(kwargs) != 0 and len(new_kwargs) > 1
                zipped_params = zip(new_args, new_kwargs)
                res = [
                    src_fn(*arg, **kwargs).clone() if args_is_split or kwargs_is_split
                    else src_fn(*arg, **kwargs)
                    for arg, kwargs in zipped_params
                ]
                return self.shape_handling.recover_hook(res)
            return src_fn(*args, **kwargs)
        return new_fn
    _TorchDynamoContext.__call__ = new_call
    _TorchDynamoContext.__init__ = new_init


def patch_inductor_get_config_copy():
    from torch.utils._config_module import Config, ConfigModule, _ConfigEntry
    from typing import Any

    src_get_config_copy = ConfigModule.get_config_copy

    def new_get_config_copy(self) -> Dict[str, Any]:
        ori_dict = src_get_config_copy(self)
        if "triton.cudagraphs" not in ori_dict:
            return ori_dict
        if "enable_shape_handling" in ori_dict:
            return ori_dict
        
        ori_dict["enable_shape_handling"] = False
        ori_dict["shape_handling_min_size"] = 1
        ori_dict["shape_handling_max_size"] = 256
        ori_dict["shape_handling_policy"] = "TIMES"
        ori_dict["shape_handling_sizes"] = None
        ori_dict["shape_handling_indexs"] = None
        ori_dict["shape_handling_dim"] = 0
        ori_dict["shape_handling_value"] = 0
        ori_dict["shape_handling_dict"] = None
        self._config["enable_shape_handling"] = _ConfigEntry(
            Config(default=False, value_type=bool)
        )
        self._config["shape_handling_min_size"] = _ConfigEntry(
            Config(default=1, value_type=int)
        )
        self._config["shape_handling_max_size"] = _ConfigEntry(
            Config(default=256, value_type=int)
        )
        self._config["shape_handling_policy"] = _ConfigEntry(
            Config(default="TIMES", value_type=str)
        )
        self._config["shape_handling_sizes"] = _ConfigEntry(
            Config(default=None, value_type=list)
        )
        self._config["shape_handling_indexs"] = _ConfigEntry(
            Config(default=None, value_type=list)
        )
        self._config["shape_handling_dim"] = _ConfigEntry(
            Config(default=0, value_type=int)
        )
        self._config["shape_handling_value"] = _ConfigEntry(
            Config(default=0.0, value_type=float)
        )
        self._config["shape_handling_dict"] = _ConfigEntry(
            Config(default=None, value_type=dict)
        )
        return ori_dict
    ConfigModule.get_config_copy = new_get_config_copy


def patch_compile_wrapper():
    patch_dynamo_context()
    patch_inductor_get_config_copy()


def patch_dynamo_optimize():
    src_optimize = optimize

    def npu_optimize(*args, **kwargs):
        backend = None
        if 'backend' in kwargs.keys():
            backend = kwargs['backend']
        elif len(args) == 1:
            backend = args[0]

        backend_name = None
        if isinstance(backend, str):
            backend_name = backend
        elif isinstance(backend, _TorchCompileWrapper):
            backend_name = backend.compiler_name

        if backend_name == 'npu':
            # Init torchair ahead of running model.
            _get_global_npu_backend()

        return src_optimize(*args, **kwargs)
    torch._dynamo.optimize = npu_optimize


def patch__aoti_compile_and_package_inner():
    from torch._inductor import _aoti_compile_and_package_inner
    src_fn = _aoti_compile_and_package_inner

    def wrap__aoti_compile_and_package_inner(*args, **kwargs):
        register_inductor_npu()
        return src_fn(*args, **kwargs)
    torch._inductor._aoti_compile_and_package_inner = wrap__aoti_compile_and_package_inner


def add_dynamo_methods():
    UserDefinedClassVariable.__new__raw = UserDefinedClassVariable.__new__
    UserDefinedClassVariable.__new__ = UserDefinedClassVariable__new__
    SkipFunctionVariable.__new__raw = SkipFunctionVariable.__new__
    SkipFunctionVariable.__new__ = SkipFunctionVariable__new__
    TensorVariable.call_method_raw = TensorVariable.call_method
    TensorVariable.call_method = TensorVariable_call_method
    patch_dynamo_optimize()
    patch__aoti_compile_and_package_inner()
    patch_inductor_wrapper()
    patch_triton_for_dynamo()
    patch_compile_wrapper()

