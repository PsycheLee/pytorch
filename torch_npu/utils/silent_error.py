import os
import threading
import torch
import torch.distributed as dist

import torch_npu
from torch_npu.hook_module.hook_module import HOOKModule
from torch_npu.hook_module.SilentFaultDetectionAlgorithm import IndicatorType, AlarmLevel
from torch_npu.hook_module.SilentFaultDetectionAlgorithm import SilentFaultDetectionIndicator as sfdIndicator


def run_sfda_and_check(grad_list, loss_scale):
    warning_flag = True
    for item in grad_list:
        indicator_type = item[0]
        idx = item[1]
        grad = item[2].item() * loss_scale
        time_stamp = item[3]
        ret = HOOKModule.sfda.run(indicator_type=indicator_type, layer_num=idx, current_value=grad, step=HOOKModule.global_step)
        if ret[0] != AlarmLevel.LEVEL_NONE:
            global_rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else None
            if ret[0] == AlarmLevel.LEVEL_1ST:
                err_msg = "NPUCheckEvent:AICore Numerical error happen, retValue=AlarmLevel.LEVEL_1ST," \
                          f"time_stamp={time_stamp}, local_rank={torch_npu.npu.current_device()}, global_rank={global_rank}," \
                          f"global_step={HOOKModule.global_step}, layer_info={indicator_type.name}:{idx}," \
                          f"detail_info:Thresh={sfdIndicator.NPU_UPPER_THRESH[0]}, {sfdIndicator.NPU_SIGMA_THRESH[0]}," \
                          f"sigma={ret[1]}, delta_value={ret[2]}, grad={grad}."
                torch_npu.npu.print_error_plog(err_msg)
                return True
            
            elif ret[0] == AlarmLevel.LEVEL_2ND and warning_flag:
                warning_flag = False
                warning_msg = "NPUCheckEvent:AICore Numerical warning happen, retValue=AlarmLevel.LEVEL_2ND," \
                              f"time_stamp={time_stamp}, local_rank={torch_npu.npu.current_device()}, global_rank={global_rank}," \
                              f"global_step={HOOKModule.global_step}, layer_info={indicator_type.name}:{idx}," \
                              f"detail_info:Thresh={sfdIndicator.NPU_UPPER_THRESH[1]}, {sfdIndicator.NPU_SIGMA_THRESH[1]}," \
                              f"sigma={ret[1]}, delta_value={ret[2]}, grad={grad}."
                torch_npu.npu.print_error_plog(warning_msg)

    return False


def is_hookmodule_list_empty():
    return not HOOKModule.embedding_list and not HOOKModule.layernorm_list


def set_silent_check(check_result):
    HOOKModule.silent_check_result = bool(check_result)


def get_silent_check():
    return HOOKModule.silent_check_result


def clear_hookmodule_list():
    HOOKModule.embedding_list.clear()
    HOOKModule.layernorm_list.clear()
    HOOKModule.silent_check_result = False


def silent_fault_check(loss_scale=1.0):
    if HOOKModule.sfda_stream is None:
        HOOKModule.sfda_stream = torch.npu.Stream()
        HOOKModule.collect_flag = True
        NPU_DETECT = int(os.getenv("NPU_DETECT", "0"))
        NPU_RECOVERY = int(os.getenv("NPU_RECOVERY", "0"))
        thresh_msg = f"NPU_DETECT:{NPU_DETECT}, NPU_RECOVERY:{NPU_RECOVERY}," \
                     f"NPU_UPPER_THRESH:{sfdIndicator.NPU_UPPER_THRESH}, NPU_SIGMA_THRESH:{sfdIndicator.NPU_SIGMA_THRESH}"
        torch_npu.npu.print_error_plog(thresh_msg)
        

    HOOKModule.global_step += 1
    layernorm_tuple_list = [(IndicatorType.INPUT_LAYERNORM, index, grad[0], grad[1]) for index, grad in enumerate(HOOKModule.layernorm_list)]
    embedding_tuple_list = [(IndicatorType.WORD_EMBEDDING, index, grad[0], grad[1]) for index, grad in enumerate(HOOKModule.embedding_list)]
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
    set_silent_check(check_error_1 or check_error_2)

    return check_error_1 or check_error_2
