from torch_npu.hook_module.hook_module import HOOKModule
from torch_npu.hook_module.SilentFaultDetectionAlgorithm import IndicatorType


def silent_fault_check(layer_type, check_list):
    is_check_error = False
    for idx, grad in enumerate(HOOKModule.linear_list):
        ret = HOOKModule.sfda.run(indicator_type = IndicatorType.MLP, layer_num = idx, current_value = grad.item())
        if ret:
            is_check_error = True

    for idx, grad in enumerate(HOOKModule.layernorm_list):
        ret = HOOKModule.sfda.run(indicator_type = IndicatorType.INPUT_LAYERNORM, layer_num = idx, current_value = grad.item())
        if ret:
            is_check_error = True

    for idx, grad in enumerate(HOOKModule.embedding_list):
        ret = HOOKModule.sfda.run(indicator_type = IndicatorType.WORD_EMBEDDING, layer_num = idx, current_value = grad.item())
        if ret:
            is_check_error = True
    
    HOOKModule.linear_list.clear()
    HOOKModule.layernorm_list.clear()
    HOOKModule.embedding_list.clear()
    return is_check_error
    # is_check_error = False
    # for idx, grad in enumerate(check_list):
    #     ret = HOOKModule.sfda.run(indicator_type = layer_type, layer_num = idx, current_value = grad.item())
    #     if ret:
    #         is_check_error = True
    
    # check_list.clear()
    # return is_check_error

silent_flag = False
def set_silent_flag(flag):
    global silent_flag
    silent_flag = flag

def get_silent_flag():
    return silent_flag
