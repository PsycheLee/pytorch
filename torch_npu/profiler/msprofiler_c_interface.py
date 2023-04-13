import torch_npu._C

class ProfilerActivity:
    CPU = torch_npu._C._profiler.ProfilerActivity.CPU
    CANN = torch_npu._C._profiler.ProfilerActivity.CANN
    NPU = torch_npu._C._profiler.ProfilerActivity.NPU

class MsProfilerInterface:
    def __init__(self: any, config: list, activities: set) -> None:
        self.config = config
        self.activities = activities
        self.path = None
        self.msprof_config = None

    def set_config(self: any, path: str) -> None:
        self.path = path
        self.config[0] = path
        self.msprof_config = torch_npu._C._profiler.NpuProfilerConfig(*tuple(self.config))

    def init_profiler(self):
        torch_npu._C._profiler._init_profiler(self.path, self.activities)
        print("init profiler")

    def start_profiler(self):
        torch_npu._C._profiler._start_profiler(self.msprof_config, self.activities)
        print("start profiler")

    def stop_profiler(self):
        torch_npu._C._profiler._stop_profiler()
        print("stop profiler")

    def finalize_profiler(self):
        torch_npu._C._profiler._finalize_profiler()
        print("finalize profiler")

    @staticmethod
    def supported_ms_activities() -> set:
        return torch_npu._C._profiler._supported_npu_activities()