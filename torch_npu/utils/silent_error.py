import threading
import torch
import torch.distributed as dist
import torch_npu
from torch_npu.hook_module.hook_module import HOOKModule
from torch_npu.hook_module.SilentFaultDetectionAlgorithm import IndicatorType


def run_sfda_and_check(grad_list, loss_scale):
    is_check_error = False
    for item in grad_list:
        indicator_type = item[0]
        idx = item[1]
        grad = item[2]
        ret = HOOKModule.sfda.run(indicator_type=indicator_type, layer_num=idx, current_value=grad.item() * loss_scale, step=HOOKModule.global_step)
        if ret:
            global_rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else None
            err_msg = "NPUCheckEvent:AICore Numerical error happen, retValue=False," \
                      f"localrank={torch_npu.npu.current_device()}, globalrank={global_rank}," \
                      f"layerinfo={indicator_type.name}:{idx}, detailinfo=step:{HOOKModule.global_step}, grad:{grad}"
            torch_npu.npu.print_error_plog(err_msg)
            is_check_error = True

    return is_check_error


def clear_hookmodule_list():
    HOOKModule.embedding_list.clear()
    HOOKModule.layernorm_list.clear()


def silent_fault_check(loss_scale = 1.0):
    if (HOOKModule.sfda_stream == None):
        HOOKModule.sfda_stream = torch.npu.Stream()
    HOOKModule.global_step += 1
    layernorm_tuple_list = [(IndicatorType.INPUT_LAYERNORM, index, grad) for index, grad in enumerate(HOOKModule.layernorm_list)]
    embedding_tuple_list = [(IndicatorType.WORD_EMBEDDING, index, grad) for index, grad in enumerate(HOOKModule.embedding_list)]
    total_list = layernorm_tuple_list + embedding_tuple_list
    total_list_list_len = len(total_list) // 2
    total_list_list_1 = total_list[:total_list_list_len]
    total_list_list_2 = total_list[total_list_list_len:]

    HOOKModule.sfda_stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(HOOKModule.sfda_stream):
        check_error_1 = run_sfda_and_check(total_list_list_1, loss_scale)
    check_error_2 = run_sfda_and_check(total_list_list_2, loss_scale)
    torch.npu.current_stream().wait_stream(HOOKModule.sfda_stream)
    
    clear_hookmodule_list()

    return check_error_1 or check_error_2
