from torch.utils.checkpoint import DefaultDeviceType
from torch_npu._internal.core.state import _STATE
from torch_npu._internal.core.validator import validate_npu_extension_state, validate_distributed_state


class RegistryManager:
    @staticmethod
    def register_all():
        """
        Register torch_npu backend and integration capabilities.

        Order matters:
        1. NPU backend is the base capability.
        2. Distributed and Dynamo depend on NPU backend / _C children.
        3. RPC, dtensor and inductor are Python-side framework integrations.
        4. DefaultDeviceType is set after NPU backend is registered.
        """
        RegistryManager.register_npu_backend()
        RegistryManager.register_distributed()
        RegistryManager.register_dynamo()
        RegistryManager.register_rpc()
        RegistryManager.register_dtensor()
        RegistryManager.register_inductor()
        RegistryManager.register_default_gradient_device_type()

        validate_npu_extension_state()
        validate_distributed_state()

        _STATE.registry_initialized = True

    @staticmethod
    def register_npu_backend():
        """
        Register core NPU backend capability:
        - privateuse1 backend
        - torch.npu device module
        - Tensor / Module / Storage npu methods
        - CANN package / environment check
        
        Note:
        This function must not initialize NPU runtime.
        NPU runtime initialization is ownde by torch_npu.npu._lazy_init().
        """
        if _STATE.npu_backend_capabilities_initialized:
            return

        from torch_npu._internal.registry.backend import register_privateuse1_backend
        from torch_npu.utils.npu_intercept import _cann_package_check

        register_privateuse1_backend()
        _STATE.privateuse1_backend_registered = True

        _cann_package_check()
        _STATE.npu_backend_capabilities_initialized = True

    @staticmethod
    def register_distributed():
        """
        Register distributed backend for NPU.

        Dependency:
        - _C._distributed_c10d must be ready.
        - distributed runtime should have been initialized by ModuleLoader.
        """
        if _STATE.distributed_backend_registered:
            return

        from torch_npu._internal.registry.distributed import register_distributed_backend_for_npu
        # init and register distributed backend
        register_distributed_backend_for_npu()
        _STATE.distributed_backend_registered = True

    @staticmethod
    def register_dynamo():
        """
        Register Dynamo integration:
        - Dynamo backend
        - Dynamo device interface
        - NPU trace rules for Dynamo
        """
        if (_STATE.dynamo_backends_registered and 
            _STATE.dynamo_device_interface_registered and
            _STATE.dynamo_trace_rules_registered):
            return

        from torch_npu._internal.registry.dynamo import (
            register_dynamo_backends,
            register_dynamo_device_interface,
            register_dynamo_trace_rules
        )

        register_dynamo_backends()
        _STATE.dynamo_backends_registered = True

        register_dynamo_device_interface()
        _STATE.dynamo_device_interface_registered = True

        # Do not repeat this call for register_dynamo_trace_rules appends rules into
        # Dynamo's global rules maps.
        register_dynamo_trace_rules()
        _STATE.dynamo_trace_rules_registered = True

    @staticmethod
    def register_rpc():
        """
        Register and init RPC NPU backend.
        """
        if _STATE.rpc_registered:
            return

        from torch_npu.distributed.rpc.backend_registry import _rpc_backend_registry
        _rpc_backend_registry()
        _STATE.rpc_registered = True

    @staticmethod
    def register_dtensor():
        """
        Register rules for ops in dtensor
        """
        if _STATE.dtensor_registered:
            return

        from torch_npu.utils.dtensor import _register_ops_under_dtensor_rules
        _register_ops_under_dtensor_rules()
        _STATE.dtensor_registered = True

    @staticmethod
    def register_inductor():
        """
        Register lightweight NPU device op overrides for Inductor.
        Do not import toch_npu._inductor here: toch_npu._inductor performs full NPU
        Inductor backend loading and heavy global patches lazily when torch.compile
        and Inductor path is actually used.
        """
        if _STATE.inductor_registered:
            return

        from torch_npu.utils._inductor import _inductor_register_device_op_overrides
        _inductor_register_device_op_overrides()
        _STATE.inductor_registered = True

    @staticmethod
    def register_default_gradient_device_type():
        """
        Set default device type for gradient checkpointing.
        """
        if _STATE.gradient_device_type_registered:
            return

        # set default device type for gradient checkpointing
        DefaultDeviceType.set_device_type("npu")
        _STATE.gradient_device_type_registered = True
