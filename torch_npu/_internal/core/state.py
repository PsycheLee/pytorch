from dataclasses import dataclass


@dataclass
class InitState:
    registry_initialized: bool = False

    # Runtime Support
    profiler_initialized: bool = False
    logging_initialized: bool = False
    distributed_initialized: bool = False
    extension_initialized: bool = False
    side_effect_submodule_initialized: bool = False

    # Integration for Dynamo
    dynamo_backends_registered: bool = False
    dynamo_device_interface_registered: bool = False
    dynamo_trace_rules_registered: bool = False
    
    # Integration for distribute / rpc / dtensor / inductor / gradient device type
    distributed_backend_registered: bool = False
    rpc_registered: bool = False
    dtensor_registered: bool = False
    inductor_registered: bool = False
    gradient_device_type_registered: bool = False

    # Integration for NPU backend 
    privateuse1_backend_registered: bool = False
    npu_backend_capabilities_initialized: bool = False


_STATE = InitState()
