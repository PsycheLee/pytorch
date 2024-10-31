from torch_npu._C._profiler import _mspti_enable, _mspti_disable

class mspti:
    def __init__(self):
        pass

    def start(self):
        print("_mspti_enable")
        _mspti_enable()

    def stop(self):
        print("_mspti_disable")
        _mspti_disable()
