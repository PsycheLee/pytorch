from torch_npu._internal._init_state import (
    mark_dynamo_backends_registered,
    mark_dynamo_device_interface_registered,
)


def _dynamo_register_interface_for_device():
    from torch._dynamo.device_interface import register_interface_for_device
    from torch_npu.utils._dynamo_device import NpuInterface

    register_interface_for_device("npu", NpuInterface)
    for i in range(32):
        register_interface_for_device(f"npu:{i}", NpuInterface)


def register_dynamo_backends():
    import torch_npu.dynamo as dynamo
    dynamo.register_backends()
    mark_dynamo_backends_registered()


def register_dynamo_device_interface():
    _dynamo_register_interface_for_device()
    mark_dynamo_device_interface_registered()
