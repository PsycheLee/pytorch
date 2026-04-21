from dataclasses import dataclass


BOOTSTRAP = "BOOTSTRAP"
PRE_INIT = "PRE_INIT"
CORE_IMPORTS = "CORE_IMPORTS"
PRE_EXTENSION_REGISTRATION = "PRE_EXTENSION_REGISTRATION"
EXTENSION_INIT = "EXTENSION_INIT"
POST_EXTENSION_REGISTRATION = "POST_EXTENSION_REGISTRATION"
RUNTIME_OPTIONAL = "RUNTIME_OPTIONAL"
SHUTDOWN = "SHUTDOWN"


@dataclass
class InitState:
    current_barrier: str = ""
    privateuse1_backend_registered: bool = False
    dynamo_backends_registered: bool = False
    dynamo_device_interface_registered: bool = False
    extension_initialized: bool = False
    distributed_backend_registered: bool = False
    distributed_initialized: bool = False


_STATE = InitState()


def get_init_state() -> InitState:
    return _STATE


def set_current_barrier(barrier: str):
    _STATE.current_barrier = barrier


def mark_privateuse1_backend_registered():
    _STATE.privateuse1_backend_registered = True


def mark_dynamo_backends_registered():
    _STATE.dynamo_backends_registered = True


def mark_dynamo_device_interface_registered():
    _STATE.dynamo_device_interface_registered = True


def mark_extension_initialized():
    _STATE.extension_initialized = True


def mark_distributed_backend_registered():
    _STATE.distributed_backend_registered = True


def mark_distributed_initialized():
    _STATE.distributed_initialized = True
