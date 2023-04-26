from torch_npu.profiler.analysis.prof_common_func.constant import Constant
from torch_npu.profiler.analysis.prof_config.view_parser_config import ViewParserConfig
from torch_npu.profiler.analysis.prof_parse.origin_file_parse.cann_file_parser import CANNFileParser


class ViewParserFactory:

    @classmethod
    def create_view_parser_and_run(cls, profiler_path: str, output_path: str):
        CANNFileParser(profiler_path).export_cann_profiling()
        if output_path:
            for parser in ViewParserConfig.CONFIG_DICT.get(Constant.EXPORT_CHROME_TRACE):
                parser(profiler_path).generate_view(output_path)
        else:
            for parser in ViewParserConfig.CONFIG_DICT.get(Constant.TENSORBOARD_TRACE_HABDLER):
                parser(profiler_path).generate_view()
