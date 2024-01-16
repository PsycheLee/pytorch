import threading
import torch
import torch_npu
from torch_npu.hook_module.hook_module import HOOKModule
from torch_npu.hook_module.SilentFaultDetectionAlgorithm import IndicatorType


def run_sfda_and_check(grad_list, indicator_type):
    is_check_error = False
    for idx, grad in enumerate(grad_list):
        ret = HOOKModule.sfda.run(indicator_type=indicator_type, layer_num=idx, current_value=grad.item(), step=HOOKModule.global_step)
        if ret:
            global_rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else None
            err_msg = "NPUCheckEvent:AICore Numerical error happen, retValue=False," \
                      f"localrank={torch_npu.npu.current_device()}, globalrank={global_rank}," \
                      f"layerinfo={indicator_type.name}:{idx}, detailinfo={grad}"
            torch_npu.npu.print_error_plog(err_msg)
            is_check_error = True

    return is_check_error


def silent_fault_check():
    if (HOOKModule.sfda_stream == None):
        HOOKModule.sfda_stream = torch.npu.Stream()
    HOOKModule.global_step += 1
    # is_check_error = False
    with torch.npu.stream(HOOKModule.sfda_stream):
        linear_check_error = run_sfda_and_check(HOOKModule.linear_list, IndicatorType.MLP)
    embedding_check_error = run_sfda_and_check(HOOKModule.embedding_list, IndicatorType.WORD_EMBEDDING)

    torch.npu.current_stream().wait_stream(HOOKModule.sfda_stream)
    HOOKModule.linear_list.clear()
    HOOKModule.embedding_list.clear()
    # is_check_error = run_sfda_and_check(HOOKModule.linear_list, IndicatorType.MLP) or \
    #                  run_sfda_and_check(HOOKModule.embedding_list, IndicatorType.WORD_EMBEDDING)
                    #  run_sfda_and_check(HOOKModule.layernorm_list, IndicatorType.INPUT_LAYERNORM) or \

    return linear_check_error or embedding_check_error
