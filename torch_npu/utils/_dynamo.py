import inspect
from typing import Dict, List

import torch
from torch._dynamo.variables.torch import TorchVariable
from torch._dynamo.variables.base import VariableTracker
from torch._dynamo.variables.ctx_manager import AutocastModeVariable
from torch._dynamo.variables.user_defined import UserDefinedClassVariable
import torch_npu


class NPUTorchVariable(TorchVariable):
    def call_function(
        self, tx, args: "List[VariableTracker]", kwargs: "Dict[str, VariableTracker]"
    ) -> "VariableTracker":
        if self.value in [
            torch_npu.npu.amp.autocast,
            torch_npu.npu.amp.autocast_mode.autocast
        ]:
            return NPUAutocastModeVariable.create(self.value, args, kwargs)
        else:
            return super().call_function(self, tx, args, kwargs)


class NPUAutocastModeVariable(AutocastModeVariable):
    @staticmethod
    def create(func, args, kwargs):
        if func in [
            torch_npu.npu.amp.autocast,
            torch_npu.npu.amp.autocast_mode.autocast
        ]:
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
        else:
            return super().create(func, args, kwargs)


def UserDefinedClassVariable__new__(cls, value, **kwargs):
    if value in [
        torch_npu.npu.amp.autocast,
        torch_npu.npu.amp.autocast_mode.autocast
    ]:
        return NPUTorchVariable(value, **kwargs)
    return cls.__new__(value, **kwargs)


def add_dynamo_methods():
    UserDefinedClassVariable.__new__ = UserDefinedClassVariable__new__
