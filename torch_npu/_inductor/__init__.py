
import torch
from torch._inductor.codegen.common import register_backend_for_device, register_device_op_overrides
from torch._dynamo.device_interface import register_interface_for_device, get_interface_for_device
from torch._inductor import lowering as inductor_lowering
from torch._inductor.choices import InductorChoices
from torch._inductor.runtime import autotune_cache
from torch_npu.utils._inductor import NPUDeviceOpOverrides
from torch_npu.utils._dynamo_device import NpuInterface, current_device, set_device
from torch_npu.npu.utils import device_count

from .lowering import _register_npu_inductor_fallbacks, make_reduction
from .decomposition import _register_npu_inductor_decompositons
from .utils import get_current_raw_stream
from .config import log as npulog
from .config import aggresive_autotune, num_vector_core
from .npu_choices import should_use_persistent_reduction
from . import config as npu_config
#register fx_pass should be put behind of _register_npu_inductor_decompositons
from . import codegen
from . import npu_fusion_attention_graph
from . import dynamo_embedding_backward_dispatch
from .runtime import _load_cached_autotuning


npulog.info("perform torch_npu._inductor patch")


def _inductor_register_backend_for_device():
    from .codegen.schduling import NPUTritonScheduling
    from .codegen.wrapper import NPUWrapperCodeGen
    register_backend_for_device('npu', NPUTritonScheduling, NPUWrapperCodeGen)

_inductor_register_backend_for_device()


## Override original inductor device overrides in torch_npu
class NewNPUDeviceOpOverrides(NPUDeviceOpOverrides):
    def import_get_raw_stream_as(self, name):
        return f"from torch_npu._inductor import get_current_raw_stream as {name}"



def _inductor_register_device_op_overrides():
    register_device_op_overrides('npu', NewNPUDeviceOpOverrides())

_inductor_register_device_op_overrides()


## Override original dynamo device interface in torch_npu
class NewNpuInterface(NpuInterface):

    @staticmethod
    def is_available() -> bool:
        return device_count() > 0

    @staticmethod
    def get_compute_capability(mydevice=None):
        # npu has no concept of cc. triton-npu compiler depends on subarch instead
        return torch.npu.get_device_name(mydevice)
    
    @staticmethod
    def exchange_device(device_id: int) -> int:
        curr_device = current_device()
        set_device(device_id)
        return curr_device
    
    @staticmethod
    def maybe_exchange_device(device_id: int) -> int:
        return device_id

    @staticmethod
    def is_bf16_supported(including_emulation: bool = False):
        return True 
    

register_interface_for_device("npu", NewNpuInterface)
for i in range(16) :
    register_interface_for_device(f"npu:{i}", NewNpuInterface)
device = get_interface_for_device("npu")

inductor_lowering.make_reduction = make_reduction


if npu_config.check_accuracy:
    from .codegen.ir_fx import _patch_npu_inductor_ir
    _patch_npu_inductor_ir()

if npu_config.check_accuracy:
    from .lowering_fx import _register_npu_inductor_fallbacks
else:
    from .lowering import _register_npu_inductor_fallbacks
    
_register_npu_inductor_fallbacks()
_register_npu_inductor_decompositons()


def _replace_benchmark_all_configs():
    from torch._inductor.triton_heuristics import CachingAutotuner
    from .npu_triton_heuristics import benchmark_all_configs
    CachingAutotuner.benchmark_all_configs = benchmark_all_configs


if (aggresive_autotune):
    _replace_benchmark_all_configs()
    import os
    os.environ["TRITON_BENCH_METHOD"] = "npu"

InductorChoices.should_use_persistent_reduction = should_use_persistent_reduction
autotune_cache._load_cached_autotuning = _load_cached_autotuning