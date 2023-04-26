from torch_npu.profiler.analysis.prof_common_func.constant import Constant
from torch_npu.profiler.analysis.prof_parse.tb_view.pytorch.kernel_view_parser import KernelViewParser
from torch_npu.profiler.analysis.prof_parse.tb_view.pytorch.trace_view_parser import TraceViewParser
from torch_npu.profiler.analysis.prof_parse.tb_view.pytorch.memory_view_parser import MemoryViewParser


class ViewParserConfig:
    CONFIG_DICT = {
        Constant.TENSORBOARD_TRACE_HABDLER: [TraceViewParser, KernelViewParser, MemoryViewParser],
        Constant.EXPORT_CHROME_TRACE: [TraceViewParser]
    }
