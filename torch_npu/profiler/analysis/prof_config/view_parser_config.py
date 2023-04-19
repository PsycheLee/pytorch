from prof_common_func.constant import Constant
from prof_parse.tb_view.pytorch.kernel_view_parser import KernelViewParser
from prof_parse.tb_view.pytorch.trace_view_parser import TraceViewParser
from prof_parse.tb_view.pytorch.memory_view_parser import MemoryViewParser


class ViewParserConfig:
    CONFIG_DICT = {
        Constant.PYTORCH: [TraceViewParser, KernelViewParser, MemoryViewParser],
        Constant.MINDSPORE: []
    }
